//! Many small draws in one render pass, as a layer that draws WebGL over Metal encodes them: one
//! pipeline state, one set of vertex streams and one index buffer, and before each indexed draw
//! the uniforms of that draw alone, at the next place in an upload buffer, or as bytes.
//!
//! The unit's claims, on every device:
//!   - in one encoder, draws whose uniforms, vertex streams, textures, sampler states, pipeline
//!     states and index buffers change in every mix, by a new offset, another buffer or bytes, each
//!     draw with what was bound at its call: each of 64 draws colours its own pixel from its own
//!     blocks and textures, in Shared buffers and in Managed ones, whose device copies hold what
//!     the host wrote;
//!   - draws whose textures change between ordinary ones and one of every kind a draw reads in a way
//!     of its own ([`on_device::Kinds`]) each read the texture bound at the draw, at either slot;
//!   - a commit that only declares a Managed buffer takes its copy-in, and draws of the next
//!     commit read the bytes and take none;
//!   - a draw behind a state that reads what the last one did, whatever else of it differs, takes
//!     the facts and the push bytes the last draw left, with what was bound between, and one
//!     behind a state that reads anything else, or the same elsewhere, finds its own;
//!   - what a draw retires on the encoding thread, in user-space instructions, stays within a bar
//!     for each way its arguments change ([`on_device::Change`]), its buffers Shared and Managed,
//!     its own arguments direct or in a buffer; and a draw that reads through an address looks at
//!     none of its encoder's read declarations while no copy of theirs can be owed.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::device::lock;
    use crate::floor::DriverBug;
    use crate::render_encoder::INLINE_BARRIERS;
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{
        each_device, each_device_in_both_forms, on_each_device,
    };
    use crate::tests::copy_over::on_device::{copied, copied_at, over_at, own_pitch};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, put, read, readable, state, target, texels,
        vertices, Buffers, SIDE,
    };
    use crate::{
        BlockId, Buffer, ColorAttachmentDescriptor, CommandBuffer, CommandBufferError, CullMode,
        Device, DeviceOptions, DispatchType, Error, FunctionDescriptor, HeapRange, IndexBuffer,
        IndexClass, IndexType, Library, MemoryClass, PixelFormat, PrimitiveType, Refusal,
        RenderCommandEncoder, RenderPipelineDescriptor, RenderPipelineState, Resource,
        ResourceUsage, SamplerDescriptor, SamplerState, ScissorRect, StageSource, StorageMode,
        Texture, TextureDescriptor, TextureSwizzle, TextureSwizzleChannels, TextureType,
        TextureUsage, Viewport, YCbCrMatrix, YCbCrRange,
    };
    use metal2vulkan::metal::{BlendFactor, ColorWriteMask, SamplerMipFilter, VertexFormat};
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan_devtools::fixtures_dir;

    /// The slot of the vertex function's uniform block, and of the fragment function's.
    pub(crate) const PLACEMENT: u32 = 3;
    pub(crate) const LIGHT: u32 = 0;
    /// The bytes from one uniform block to the next in an upload buffer, and its length.
    pub(crate) const STEP: u64 = 256;
    const UPLOAD: u64 = 64 * 1024;
    /// The bytes of the vertex function's block as `set_vertex_bytes` takes it: the block and the
    /// rest a layer uploads with it.
    const BLOCK_BYTES: usize = 208;

    /// The device test's fixture.
    pub(crate) fn functions() -> Library {
        library(&fixtures_dir().join("examples/small_draws.ll"))
    }

    /// The state the draws take: a vertex stream for each attribute, and the fragment function's
    /// colour blended by `blended` as it is (one, zero) or not at all, which makes two states that
    /// draw alike.
    pub(crate) fn small_descriptor(library: &Library, blended: bool) -> RenderPipelineDescriptor {
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("placed_vertex"));
        d.fragment = Some(function("lit_fragment"));
        let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        color.blending_enabled = blended;
        d.color_attachments[0] = Some(color);
        let mut vertex = VertexDescriptor::new();
        let streams = [
            (VertexFormat::Float4, 16),
            (VertexFormat::Float3, 12),
            (VertexFormat::Float2, 8),
        ];
        for (stream, (format, stride)) in (0u32..).zip(streams) {
            let attribute = VertexAttributeDescriptor::new(format, 0, stream);
            vertex.attributes.insert(stream, attribute);
            let layout = VertexBufferLayoutDescriptor::new(Some(stride));
            vertex.layouts.insert(stream, layout);
        }
        d.vertex_descriptor = Some(vertex);
        d
    }

    /// Where a test's buffers lie: Shared ones, or Managed ones, each with a device copy where the
    /// device keeps one.
    struct Memory<'a> {
        device: &'a Device,
        shared: Buffers,
        /// The device copies' block and the next one's offset, where the device keeps them.
        copies: Option<(crate::Block, u64)>,
        managed: bool,
    }

    impl Memory<'_> {
        fn new(device: &Device, managed: bool) -> Memory<'_> {
            const BYTES: u64 = 64 * UPLOAD;
            let copies = (managed && !device.has_unified_memory()).then(|| {
                let block = device.take_block(MemoryClass::Private, BYTES);
                (block.expect("a Private block"), 0)
            });
            Memory {
                device,
                shared: Buffers::sized(device, BYTES),
                copies,
                managed,
            }
        }

        /// A buffer of `bytes`.
        fn of(&mut self, bytes: &[u8]) -> Buffer {
            let shared = self.shared.of(self.device, bytes);
            if !self.managed {
                return shared;
            }
            let length = bytes.len() as u64;
            let copy = self.copies.as_mut().map(|(block, next)| -> (BlockId, u64) {
                let at = *next;
                *next += length.next_multiple_of(STEP);
                (block.id, at)
            });
            let bytes = (shared.block(), shared.offset());
            (self.device.new_managed_buffer(bytes, copy, length, length)).expect("a Managed buffer")
        }
    }

    /// The vertex function's block that places the streams' triangle over pixel `pixel` alone.
    pub(crate) fn placement(pixel: u32) -> Vec<u8> {
        let step = 2.0 / SIDE as f32;
        let (x, y) = ((pixel % SIDE) as f32, (pixel / SIDE) as f32);
        // The triangle's corners, (-1, -1), (3, -1) and (-1, 3), to the pixel's bottom left corner
        // and one and a half pixels right and up of it: only the pixel's centre is inside.
        let scale = 1.5 * step / 4.0;
        let (left, bottom) = (x * step - 1.0, 1.0 - (y + 1.0) * step);
        let mut block = [0.0; 32];
        (block[0], block[5], block[10], block[15]) = (scale, scale, 1.0, 1.0);
        (block[12], block[13]) = (left + scale, bottom + scale);
        for at in [16, 21, 26, 31] {
            block[at] = 1.0;
        }
        let mut bytes = floats(&block);
        bytes.resize(BLOCK_BYTES, 0);
        bytes
    }

    /// The fragment function's block of light `light`, of red `light`, green and blue.
    pub(crate) fn light(light: u8) -> Vec<u8> {
        let red = f32::from(light) / 255.0;
        floats(&[red, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    }

    /// `blocks`, one every [`STEP`] bytes.
    pub(crate) fn spaced(blocks: impl IntoIterator<Item = Vec<u8>>) -> Vec<u8> {
        (blocks.into_iter())
            .flat_map(|mut block| {
                block.resize(STEP as usize, 0);
                block
            })
            .collect()
    }

    /// What the draws take, two of each object that a draw may change, and the upload buffers.
    struct Resources {
        /// The streams of one triangle over the whole target, facing the light, each buffer's at
        /// its first byte.
        streams: [[Buffer; 3]; 2],
        /// The vertex function's blocks, [`STEP`] apart: block `at` of each buffer is pixel `at`'s,
        /// around again past the target's.
        uploads: Vec<Buffer>,
        /// The fragment function's, of light `at`.
        lights: [Buffer; 2],
        indices: [Buffer; 2],
        /// The arguments of an indirect draw as [`draw`](Self::draw)'s.
        arguments: Buffer,
        /// Of white and of green, then of black.
        textures: [Texture; 3],
        samplers: [SamplerState; 2],
    }

    impl Resources {
        fn new(name: &str, device: &Device, managed: bool, uploads: usize) -> Resources {
            for (class, first, count) in
                [(IndexClass::Texture, 4096, 3), (IndexClass::Sampler, 1, 2)]
            {
                (device.grant_indices(class, first, count))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            let mut memory = Memory::new(device, managed);
            let streams = [(); 2].map(|()| {
                let positions = [
                    [-1.0, -1.0, 0.0, 1.0],
                    [3.0, -1.0, 0.0, 1.0],
                    [-1.0, 3.0, 0.0, 1.0],
                ];
                [
                    memory.of(&floats(&positions.concat())),
                    memory.of(&floats(&[0.0, 0.0, 1.0].repeat(3))),
                    memory.of(&floats(&[0.0, 0.0, 2.0, 0.0, 0.0, 2.0])),
                ]
            });
            let blocks = (UPLOAD / STEP) as u32;
            let placements = spaced((0..blocks).map(|at| placement(at % (SIDE * SIDE))));
            let uploads = (0..uploads).map(|_| memory.of(&placements)).collect();
            let lights = [(); 2].map(|()| memory.of(&spaced((0..=u8::MAX).map(light))));
            let indices: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
            let indices = [(); 2].map(|()| memory.of(&indices));
            let arguments = [3u32, 1, 0, 0, 0].map(u32::to_le_bytes).concat();
            let arguments = memory.of(&arguments);
            let texel = [[255, 255, 255, 255], [0, 255, 0, 255], [0, 0, 0, 0]];
            let mut index = 4096..;
            let textures = texel.map(|texel: [u8; 4]| {
                let mut t =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
                t.usage = TextureUsage::SHADER_READ;
                let texture = (device.new_texture(&t, index.next()))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                put(&texture, 0, 0, &texel.repeat(16)[..]);
                texture
            });
            let samplers = [1, 2].map(|index| {
                (device.new_sampler_state(&SamplerDescriptor::new(), index))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            Resources {
                streams,
                uploads,
                lights,
                indices,
                arguments,
                textures,
                samplers,
            }
        }

        /// Every buffer.
        fn buffers(&self) -> impl Iterator<Item = &Buffer> {
            (self.streams.iter().flatten())
                .chain(&self.uploads)
                .chain(&self.lights)
                .chain(&self.indices)
                .chain([&self.arguments])
        }

        /// Binds the first of everything a draw takes.
        fn bind(&self, encoder: &mut RenderCommandEncoder) -> Result<(), Error> {
            self.bind_streams(encoder, 0)?;
            encoder.set_vertex_buffer(Some(&self.uploads[0]), 0, PLACEMENT)?;
            encoder.set_fragment_buffer(Some(&self.lights[0]), 0, LIGHT)?;
            for (slot, texture) in [(0, 0), (1, 2)] {
                encoder.set_fragment_texture(Some(&self.textures[texture]), slot)?;
                encoder.set_fragment_sampler_state(Some(&self.samplers[0]), slot)?;
            }
            Ok(())
        }

        /// Writes the upload buffers over, pixel `at`'s block at place `at + turn` of the target's
        /// pixels, as the host writes a buffer no pending work reads, and names the bytes.
        fn turn(&self, turn: u32) {
            let pixels = SIDE * SIDE;
            let blocks = spaced((0..pixels).map(|at| placement((at + pixels - turn) % pixels)));
            for upload in &self.uploads {
                let contents = upload.contents().expect("bytes the runtime maps");
                // SAFETY: the blocks lie in the buffer, which is alive and longer, and every
                // command buffer that read it has completed.
                unsafe {
                    std::ptr::copy_nonoverlapping(blocks.as_ptr(), contents.as_ptr(), blocks.len())
                };
                (upload.did_modify_range(0, blocks.len() as u64)).expect("the range named");
            }
        }

        fn bind_streams(&self, encoder: &mut RenderCommandEncoder, of: usize) -> Result<(), Error> {
            for (stream, buffer) in (0u32..).zip(&self.streams[of]) {
                encoder.set_vertex_buffer(Some(buffer), 0, stream)?;
            }
            Ok(())
        }

        /// An indexed draw of the triangle, its indices those of buffer `of`.
        fn draw(&self, encoder: &mut RenderCommandEncoder, of: usize) -> Result<(), Error> {
            let indices = IndexBuffer {
                buffer: &self.indices[of],
                offset: 0,
                index_type: IndexType::UInt16,
            };
            encoder.draw_indexed_primitives(PrimitiveType::Triangle, 3, indices, 1, 0, 0)
        }

        /// The same draw, its arguments in a buffer.
        fn draw_indirect(&self, encoder: &mut RenderCommandEncoder) -> Result<(), Error> {
            let indices = IndexBuffer {
                buffer: &self.indices[0],
                offset: 0,
                index_type: IndexType::UInt16,
            };
            let triangle = PrimitiveType::Triangle;
            encoder.draw_indexed_primitives_indirect(triangle, indices, &self.arguments, 0)
        }
    }

    /// A pseudo-random sequence (xorshift64).
    pub(crate) struct Random(pub(crate) u64);

    impl Random {
        /// A number below `below`.
        pub(crate) fn below(&mut self, below: u64) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % below) as usize
        }
    }

    /// Sixty-four draws of one encoder, each over a pixel of its own, in 32 encoders: before each
    /// draw a pseudo-random mix of the calls that change what it reads, its placement always, by a
    /// new offset, another buffer or bytes. Each pixel holds the light and the texel bound at its
    /// draw. Between some draws another pipeline state or a draw of no index comes in. Before each
    /// encoder the host writes the upload buffers over, so each draws from what the host last wrote.
    #[test]
    fn every_device_draws_each_small_draw_with_its_own_arguments() {
        let library = functions();
        let descriptors = [false, true].map(|blended| small_descriptor(&library, blended));
        each_device_in_both_forms(|name, _, device| {
            let states = (descriptors.each_ref()).map(|d| state(name, &device, d));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let resources = Resources::new(name, &device, true, 2);
            let mut random = Random(0x9e37_79b9_7f4a_7c15);
            for round in 0..32 {
                resources.turn(round);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let drawn = mixed_draws(&mut encoder, (&resources, round), &states, &mut random);
                encoder.end_encoding();
                let expected = drawn.unwrap_or_else(|error| panic!("{name}: {error}"));
                ran(name, &command_buffer);
                assert_eq!(read(&color, 4), expected, "{name}: encoder {round}");
            }
            println!("{name}: each of 64 draws in 32 encoders with its own arguments");
        });
    }

    /// One encoder's draws of [`every_device_draws_each_small_draw_with_its_own_arguments`], and
    /// the texels they leave.
    fn mixed_draws(
        encoder: &mut RenderCommandEncoder,
        (resources, turn): (&Resources, u32),
        states: &[RenderPipelineState; 2],
        random: &mut Random,
    ) -> Result<Vec<u8>, Error> {
        encoder.set_render_pipeline_state(&states[0])?;
        resources.bind(encoder)?;
        let (mut red, mut texture, mut buffer, mut lit) = (0u8, 0, 0, 0);
        let mut texels = Vec::new();
        for pixel in 0..SIDE * SIDE {
            let place = u64::from((pixel + turn) % (SIDE * SIDE)) * STEP;
            // The upload buffer the slot holds, or none where it holds bytes.
            match random.below(4) {
                0 => {
                    encoder.set_vertex_bytes(&placement(pixel), PLACEMENT)?;
                    buffer = usize::MAX;
                }
                1 if buffer != usize::MAX => {
                    encoder.set_vertex_buffer_offset(place, PLACEMENT)?;
                }
                _ => {
                    buffer = random.below(2);
                    let upload = &resources.uploads[buffer];
                    encoder.set_vertex_buffer(Some(upload), place, PLACEMENT)?;
                }
            }
            match random.below(5) {
                0 => {
                    red = random.below(256) as u8;
                    encoder.set_fragment_bytes(&light(red), LIGHT)?;
                    lit = usize::MAX;
                }
                1 if lit != usize::MAX => {
                    red = random.below(256) as u8;
                    encoder.set_fragment_buffer_offset(u64::from(red) * STEP, LIGHT)?;
                }
                2 => {
                    red = random.below(256) as u8;
                    lit = random.below(2);
                    let lights = &resources.lights[lit];
                    encoder.set_fragment_buffer(Some(lights), u64::from(red) * STEP, LIGHT)?;
                }
                _ => {}
            }
            if random.below(3) == 0 {
                texture = random.below(3);
                encoder.set_fragment_texture(Some(&resources.textures[texture]), 0)?;
            }
            if random.below(4) == 0 {
                let sampler = &resources.samplers[random.below(2)];
                encoder.set_fragment_sampler_state(Some(sampler), random.below(2) as u32)?;
            }
            if random.below(6) == 0 {
                resources.bind_streams(encoder, random.below(2))?;
            }
            if random.below(8) == 0 {
                encoder.set_render_pipeline_state(&states[random.below(2)])?;
            }
            if random.below(8) == 0 {
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 0, 1, 0)?;
            }
            match random.below(8) {
                0 => encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?,
                1..=3 => resources.draw_indirect(encoder)?,
                _ => resources.draw(encoder, random.below(2))?,
            }
            texels.extend(match texture {
                0 => [red, 255, 255, 255],
                1 => [0, 255, 0, 255],
                _ => [0, 0, 0, 0],
            });
        }
        Ok(texels)
    }

    /// The textures of [`every_device_draws_each_small_draw_after_a_change_of_its_textures_kinds`],
    /// each of one colour over its whole level: what a draw samples there, by the sampler state
    /// that samples it ([`Kinds::samplers`]).
    pub(crate) struct Kinds {
        /// The first [`Kinds::ORDINARY`] are ordinary: a draw reads each through its resource ID
        /// alone. Every other is read, or bound, in a way of its own.
        pub(crate) textures: Vec<(&'static str, Texture, [[u8; 4]; 2])>,
        /// The second samples from level 1 on.
        pub(crate) samplers: [SamplerState; 2],
    }

    impl Kinds {
        pub(crate) const ORDINARY: usize = 6;
        /// The last textures, the pass's own target and a view of it.
        pub(crate) const OWN: usize = 2;

        /// The textures, at indices from 4096, the last the pass's own `target`, which holds
        /// opaque black where no draw reached it.
        pub(crate) fn new(name: &str, device: &Device, buffers: &mut Buffers) -> (Kinds, Texture) {
            use PixelFormat as P;
            const READ: TextureUsage = TextureUsage::SHADER_READ;
            (device.grant_indices(IndexClass::Texture, 4096, 32))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (device.grant_indices(IndexClass::Sampler, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut index = 4096..;
            let mut next = || index.next().expect("an index");
            let described = |format, usage| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, 4, 4);
                d.usage = usage;
                d
            };
            let made = |d: &TextureDescriptor, index| {
                (device.new_texture(d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {:?}: {error}", d.pixel_format))
            };
            // Level `level` of `texture`, every texel `texel`.
            let filled = |texture: Texture, level: u32, texel: &[u8]| {
                let side = 4 >> level;
                let bytes = texel.repeat((side * side) as usize);
                put(&texture, level, 0, &bytes);
                texture
            };
            // The three fields of 0 or 1 an extended-range format's 10 bits hold, blue lowest.
            let words = |[r, g, b]: [bool; 3]| {
                let code = |one| if one { 894u32 } else { 384 };
                code(b) | code(g) << 10 | code(r) << 20
            };
            let mut textures = Vec::new();
            let mut hold = |what, texture, colors: [[u8; 4]; 2]| {
                textures.push((what, texture, colors));
            };

            let white = made(&described(P::RGBA8Unorm, READ), next());
            hold("white", filled(white, 0, &[255; 4]), [[255; 4]; 2]);
            let green = made(&described(P::BGRA8Unorm, READ), next());
            let green = filled(green, 0, &[0, 255, 0, 255]);
            hold("green", green, [[0, 255, 0, 255]; 2]);
            let mut d = described(P::RGBA8Unorm, READ);
            d.mipmap_level_count = 2;
            let levels = filled(made(&d, next()), 0, &[255, 255, 0, 0]);
            let levels = filled(levels, 1, &[0, 0, 255, 0]);
            let of_levels = [[255, 255, 0, 0], [0, 0, 255, 0]];
            let view =
                (levels.new_texture_view(d.pixel_format, d.texture_type, 1..2, 0..1, Some(next())))
                    .unwrap_or_else(|error| panic!("{name}: a view of a level: {error}"));
            hold("two levels", levels, of_levels);
            hold("a view of level 1", view, [[0, 0, 255, 0]; 2]);
            let mut d = described(P::RGBA8Unorm, READ);
            let swizzle = TextureSwizzleChannels {
                red: TextureSwizzle::Green,
                green: TextureSwizzle::Red,
                blue: TextureSwizzle::Blue,
                alpha: TextureSwizzle::Zero,
            };
            d.swizzle = swizzle;
            let swizzled = filled(made(&d, next()), 0, &[0, 255, 0, 255]);
            hold("a swizzle", swizzled, [[255, 0, 0, 0]; 2]);
            let stored = described(P::RGBA8Unorm, READ | TextureUsage::SHADER_WRITE);
            let stored = filled(made(&stored, next()), 0, &[0, 0, 255, 255]);
            let (kind, index) = (TextureType::Type2D, Some(next()));
            let view = stored
                .new_texture_view_with_swizzle(P::RGBA8Unorm, kind, 0..1, 0..1, swizzle, index)
                .unwrap_or_else(|error| panic!("{name}: a swizzled view: {error}"));
            hold("a swizzle a shader may write", view, [[0, 0, 255, 0]; 2]);
            assert_eq!(Kinds::ORDINARY, 6);
            // Y0 Cb Y1 Cr.
            let pairs = filled(made(&described(P::GBGR422, READ), next()), 0, &[0, 255]);
            hold("4:2:2 pairs", pairs, [[255, 0, 255, 255]; 2]);
            let field = |one: bool| (if one { 894u16 } else { 384 }) << 6;
            let codes: Vec<u8> = [field(false), field(true), field(true), field(true)]
                .iter()
                .flat_map(|field| field.to_le_bytes())
                .collect();
            let codes = filled(made(&described(P::BGRA10XR, READ), next()), 0, &codes);
            hold("extended-range codes", codes, [[255, 255, 0, 255]; 2]);
            let coded = words([false, true, true]).to_le_bytes();
            let coded = filled(made(&described(P::BGR10XRSRGB, READ), next()), 0, &coded);
            hold("extended-range sRGB", coded, [[0, 255, 255, 255]; 2]);
            let padded = made(&described(P::RG10UnormX12, READ), next());
            let padded = filled(padded, 0, &[255, 255, 0, 0]);
            hold("a padded plane", padded, [[255, 0, 0, 255]; 2]);
            let stored = READ | TextureUsage::SHADER_WRITE;
            let stored = made(&described(P::RGBA8UnormSRGB, stored), next());
            let stored = filled(stored, 0, &[0, 255, 255, 0]);
            hold("a storage alias", stored, [[0, 255, 255, 0]; 2]);
            // Rows 256 bytes apart: the colour words, then an alpha byte a texel.
            let mut bytes = vec![0; 2048];
            for row in bytes[..1024].chunks_mut(256) {
                row[..16].copy_from_slice(&words([true, false, true]).to_le_bytes().repeat(4));
            }
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let two = described(P::RGB10A82PXR10, READ);
            let planes = [(0, 256), (1024, 256)];
            let planes = (buffers.of(device, &bytes))
                .new_ycbcr_texture(&two, Some(next()), planes, conversion)
                .unwrap_or_else(|error| panic!("{name}: two planes: {error}"));
            hold("two planes", planes, [[255, 0, 255, 0]; 2]);
            let mut bytes = vec![0; 1024];
            for row in bytes.chunks_mut(256) {
                row[..16].copy_from_slice(&[0, 0, 255, 255].repeat(4));
            }
            let mut d = described(P::RGBA8Unorm, READ);
            d.storage_mode = StorageMode::Shared;
            let over = (buffers.of(device, &bytes))
                .new_texture(&d, Some(next()), 0, 256)
                .unwrap_or_else(|error| panic!("{name}: over a buffer: {error}"));
            hold("over a buffer", over, [[0, 0, 255, 255]; 2]);
            // Made for no shader's reads: a pass clears it.
            let target = made(
                &described(P::RGBA8Unorm, TextureUsage::RENDER_TARGET),
                next(),
            );
            let mut clear = pass(&target, None);
            clear.color_attachments[0].clear_color = crate::ClearColor::new(1.0, 1.0, 0.0, 1.0);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.render_command_encoder(&clear))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            ran(name, &command_buffer);
            hold("a render target alone", target, [[255, 255, 0, 255]; 2]);
            let own = readable(device, P::RGBA8Unorm, 1, next());
            let (kind, index) = (TextureType::Type2D, Some(next()));
            let view =
                own.new_texture_view_with_swizzle(P::RGBA8Unorm, kind, 0..1, 0..1, swizzle, index);
            let view = view.unwrap_or_else(|error| panic!("{name}: a view of the target: {error}"));
            hold("a swizzle of the pass's own target", view, [[0; 4]; 2]);
            hold("the pass's own target", own.clone(), [[0, 0, 0, 255]; 2]);

            let mut second = SamplerDescriptor::new();
            second.mip_filter = SamplerMipFilter::Nearest;
            second.lod_min_clamp = 1.0;
            let samplers = [(1, SamplerDescriptor::new()), (2, second)].map(|(index, d)| {
                (device.new_sampler_state(&d, index))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            (Kinds { textures, samplers }, own)
        }
    }

    /// The pixel whose texel of a target every draw of the small state's samples: the fragment
    /// function's position is two thirds of the texture along both axes at its triangle's one
    /// pixel.
    const SAMPLED: u32 = 5 * SIDE + 5;

    /// Draws of one encoder, each over a pixel of its own, that change between ordinary textures and
    /// one of each kind of [`Kinds`], at either slot, or none, and their sampler states, with the
    /// light and the placement moved between some of them: each pixel holds what the textures and the
    /// states bound at its draw answer. Textures of every kind and sampler states change at a slot
    /// the functions do not name too, and move no draw; and before some draws the textures change
    /// under a state that names no texture slot, drawn through once, which the draw's own state then
    /// reads. The one texture that a draw reads of the pass's own target is at a pixel no draw
    /// reaches. Then a texture made for shader writes alone, bound after an ordinary one, has its
    /// draw refused, and one of `Memoryless` storage fails its command buffer.
    #[test]
    fn every_device_draws_each_small_draw_after_a_change_of_its_textures_kinds() {
        let library = functions();
        let d = small_descriptor(&library, false);
        each_device_in_both_forms(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let unnamed = {
                let mut d = small_descriptor(&library, false);
                (d.fragment, d.rasterization_enabled) = (None, false);
                state(name, &device, &d)
            };
            let state = state(name, &device, &d);
            let mut buffers = Buffers::sized(&device, 4 * UPLOAD);
            let (kinds, color) = Kinds::new(name, &device, &mut buffers);
            let placements = spaced((0..SIDE * SIDE).map(placement));
            let placements = buffers.of(&device, &placements);
            let lights = buffers.of(&device, &spaced([light(255), light(0)]));
            let streams = [
                floats(&[
                    -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
                ]),
                floats(&[0.0, 0.0, 1.0].repeat(3)),
                floats(&[0.0, 0.0, 2.0, 0.0, 0.0, 2.0]),
            ]
            .map(|bytes| buffers.of(&device, &bytes));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut random = Random(0xd1b5_4a32_d192_ed03);
            let all = kinds.textures.len();
            let mut changes = vec![[0u32; 2]; all];
            let bound = |encoder: &mut RenderCommandEncoder, textures: [Option<usize>; 2]| {
                ok(encoder.set_render_pipeline_state(&state));
                for (stream, buffer) in (0u32..).zip(&streams) {
                    ok(encoder.set_vertex_buffer(Some(buffer), 0, stream));
                }
                ok(encoder.set_vertex_buffer(Some(&placements), 0, PLACEMENT));
                ok(encoder.set_fragment_buffer(Some(&lights), 0, LIGHT));
                for (slot, texture) in (0u32..).zip(textures) {
                    let texture = texture.map(|at| &kinds.textures[at].1);
                    ok(encoder.set_fragment_texture(texture, slot));
                    ok(encoder.set_fragment_sampler_state(Some(&kinds.samplers[0]), slot));
                }
            };
            for round in 0..24 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let (held, _) = encoder.tables_for_test();
                assert_eq!(held, 0, "{name}: encoder {round} opens with nothing bound");
                let (mut textures, mut samplers) = ([Some(0), None], [0, 0]);
                bound(&mut encoder, textures);
                let mut red = 255;
                let mut want = Vec::new();
                let mut shown = Vec::new();
                for pixel in 0..SIDE * SIDE {
                    if pixel == SAMPLED {
                        want.extend([0, 0, 0, 255]);
                        shown.push("no draw".into());
                        continue;
                    }
                    // A slot past the functions' two holds any kind, and nothing reads it.
                    if random.below(2) == 0 {
                        let any = &kinds.textures[random.below(all as u64)].1;
                        ok(encoder.set_fragment_texture(Some(any), 2));
                        let sampler = &kinds.samplers[random.below(2)];
                        ok(encoder.set_fragment_sampler_state(Some(sampler), 2));
                    }
                    let elsewhere = random.below(8) == 0;
                    if elsewhere {
                        ok(encoder.set_render_pipeline_state(&unnamed));
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    }
                    for slot in 0..2 {
                        // Half the time an ordinary texture, so that most changes to and from
                        // another kind are of an ordinary one's place.
                        let to = match random.below(6) {
                            0..=2 => Some(random.below(Kinds::ORDINARY as u64)),
                            3 => Some(random.below(all as u64)),
                            4 if slot == 1 => None,
                            _ => textures[slot],
                        };
                        if to != textures[slot] {
                            let texture = to.map(|at| &kinds.textures[at].1);
                            ok(encoder.set_fragment_texture(texture, slot as u32));
                            for (at, into) in [(textures[slot], 0), (to, 1)] {
                                if let Some(at) = at {
                                    changes[at][into] += 1;
                                }
                            }
                            textures[slot] = to;
                        }
                        if random.below(4) == 0 {
                            samplers[slot] = random.below(2);
                            let sampler = &kinds.samplers[samplers[slot]];
                            ok(encoder.set_fragment_sampler_state(Some(sampler), slot as u32));
                        }
                    }
                    if elsewhere {
                        ok(encoder.set_render_pipeline_state(&state));
                    }
                    let place = u64::from(pixel) * STEP;
                    ok(encoder.set_vertex_buffer_offset(place, PLACEMENT));
                    if random.below(3) == 0 {
                        red = [255, 0][random.below(2)];
                        let place = STEP * u64::from(red == 0);
                        ok(encoder.set_fragment_buffer_offset(place, LIGHT));
                    }
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    let [mut base, glow] = [0, 1].map(|slot| {
                        textures[slot].map_or([0; 4], |at| kinds.textures[at].2[samplers[slot]])
                    });
                    base[0] = base[0].min(red);
                    want.extend([0, 1, 2, 3].map(|c| base[c].saturating_add(glow[c])));
                    let named = textures.map(|at| at.map_or("nothing", |at| kinds.textures[at].0));
                    shown.push(format!("{named:?} through {samplers:?}, red {red}"));
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let got = read(&color, 4);
                for (pixel, shown) in shown.iter().enumerate() {
                    let at = 4 * pixel..4 * pixel + 4;
                    assert_eq!(
                        got[at.clone()],
                        want[at],
                        "{name}: encoder {round}, pixel {pixel}: {shown}"
                    );
                }
            }
            for ((kind, ..), [from, to]) in kinds.textures.iter().zip(&changes) {
                assert!(*from > 0 && *to > 0, "{name}: no change from or to {kind}");
            }

            // A texture its draw may not read, in an ordinary one's place, and an ordinary one in
            // its place.
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::SHADER_WRITE;
            let unread = (device.new_texture(&d, Some(4120)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Memoryless;
            let memoryless = (device.new_texture(&d, Some(4121)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            bound(&mut encoder, [Some(0), None]);
            let draw = |encoder: &mut RenderCommandEncoder| {
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
            };
            ok(draw(&mut encoder));
            ok(encoder.set_fragment_texture(Some(&unread), 0));
            let refused = draw(&mut encoder);
            assert!(
                matches!(
                    refused,
                    Err(Error::Refused(Refusal::TextureUsageAtSlot { index: 0, .. }))
                ),
                "{name}: a draw that reads a texture of shader writes alone: {refused:?}"
            );
            ok(encoder.set_vertex_buffer_offset(STEP, PLACEMENT));
            ok(encoder.set_fragment_texture(Some(&kinds.textures[1].1), 0));
            ok(draw(&mut encoder));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let texels = read(&color, 4);
            assert_eq!(
                texels[..12],
                [255, 255, 255, 255, 0, 255, 0, 255, 0, 0, 0, 255],
                "{name}: the draws around the refused one"
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            bound(&mut encoder, [Some(0), None]);
            ok(draw(&mut encoder));
            ok(encoder.set_fragment_texture(Some(&memoryless), 0));
            ok(draw(&mut encoder));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            (command_buffer.wait_until_completed()).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                command_buffer.error(),
                Some(CommandBufferError::InvalidResource),
                "{name}: a draw that reads a memoryless texture"
            );
            println!(
                "{name}: {all} kinds of texture changed between draws at two slots, 63 draws in \
                 each of 24 encoders, each with its own"
            );
        });
    }

    /// A command buffer whose one compute encoder declares a Managed buffer and dispatches nothing
    /// takes the buffer's copy-in at its commit, and one committed behind it, with no wait between
    /// them, draws from the bytes and takes none. So a program starts its uploads ahead of the pass
    /// that reads them. In 32 turns, each over the bytes the host wrote last: the bytes captured
    /// at each of the two commits, and the pixels.
    #[test]
    fn every_device_draws_from_a_copy_in_an_earlier_commit_only_declared() {
        let library = functions();
        let d = small_descriptor(&library, false);
        each_device_in_both_forms(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let state = state(name, &device, &d);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let resources = Resources::new(name, &device, true, 1);
            let counters = device.counters();
            let captured = || counters.metrics().managed_bytes_captured;
            // Every buffer's first bytes, taken at the first commit that names it.
            let first = queue.command_buffer().expect("a command buffer");
            let mut encoder = (first.compute_command_encoder(DispatchType::Serial))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for buffer in resources.buffers() {
                ok(encoder.use_resource(Resource::Buffer(buffer), ResourceUsage::READ));
            }
            encoder.end_encoding();
            ran(name, &first);
            let pixels = u64::from(SIDE * SIDE);
            let copied = match device.has_unified_memory() {
                true => 0,
                false => UPLOAD,
            };
            for turn in 0..32 {
                resources.turn(turn);
                let ahead = queue.command_buffer().expect("a command buffer");
                let mut encoder = (ahead.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let upload = Resource::Buffer(&resources.uploads[0]);
                ok(encoder.use_resource(upload, ResourceUsage::READ));
                encoder.end_encoding();
                let before = captured();
                ahead.commit().expect("a commit");
                assert_eq!(captured() - before, copied, "{name}: the declaring commit");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(resources.bind(&mut encoder));
                let mut expected = Vec::new();
                for pixel in 0..pixels {
                    let place = (pixel + u64::from(turn)) % pixels * STEP;
                    let upload = &resources.uploads[0];
                    ok(encoder.set_vertex_buffer(Some(upload), place, PLACEMENT));
                    ok(encoder.set_fragment_buffer_offset(pixel * STEP, LIGHT));
                    ok(resources.draw(&mut encoder, 0));
                    expected.extend([pixel as u8, 255, 255, 255]);
                }
                encoder.end_encoding();
                let before = captured();
                ran(name, &command_buffer);
                assert_eq!(captured(), before, "{name}: the drawing commit");
                assert_eq!(read(&color, 4), expected, "{name}: turn {turn}");
            }
            println!("{name}: {copied} bytes a turn taken at the declaring commit alone");
        });
    }

    /// What changes before each draw of a pass.
    #[derive(Clone, Copy, Debug)]
    enum Change {
        /// Nothing.
        Nothing,
        /// The vertex function's block, by `set_vertex_buffer` of the upload buffer at the next
        /// place in it, and of the next buffer where the last is full, once in 256 draws.
        Upload,
        /// The same, while two heap textures no draw reaches lie over the same bytes
        /// (`crate::alias`).
        Aliased,
        /// Both functions' blocks, each by its slot's offset.
        Offsets,
        /// The same, in a pass that renders into a texture over a buffer in an image of its own
        /// (`crate::over`).
        OffsetsOver,
        /// The vertex function's block, by [`BLOCK_BYTES`] of `set_vertex_bytes`.
        Bytes,
        /// The vertex function's block, by `set_vertex_buffer` of another buffer at each draw.
        Buffer,
        /// The three vertex streams, each by `set_vertex_buffer` of another buffer.
        Streams,
        /// A fragment texture and its sampler state.
        Texture,
        /// The same, in a pass that began beside the most targets of earlier ones that a command
        /// buffer keeps apart, and reads as many textures as it does (`crate::unordered`).
        TextureBeside,
        /// A texture and a sampler state at a slot the functions do not name.
        Unnamed,
        /// Nothing but a `useResource:` that reads a buffer the draw has bound.
        Declared,
        /// Nothing but a `useResource:` that writes a buffer the draw does not bind, the same at
        /// each draw.
        DeclaredWrite,
        /// Nothing but `set_vertex_buffer` of no buffer at a slot that holds none.
        Empty,
        /// Nothing but the viewport, the scissor rectangle and the cull mode set to what they are.
        Repeated,
        /// The scissor rectangle, one of two in turn.
        Scissor,
        /// The render pipeline state, one of two in turn.
        State,
        /// The same, while the fragment function samples a texture over a buffer in an image of its
        /// own.
        StateOver,
        /// The same, while it samples one in place.
        StateInPlace,
        /// The same, on a driver that mixes up words of a buffer and texels over it
        /// (`crate::beside`).
        StateMixed,
        /// [`Change::Offsets`], beside such a texture on such a driver.
        OffsetsMixed,
    }

    /// Each change, with the most instructions a draw after it may retire, its calls included, in
    /// the least of [`CHILDREN`](crate::tests::budget::CHILDREN) processes' counts: its buffers
    /// Shared, then Managed. Each is lavapipe's count in the lavapipe image (llvmpipe, LLVM 23.1.1,
    /// 128 bits, on an AMD Zen 4) plus 50, the higher count of the two. One process's count may
    /// stand above another's: a command buffer finds the objects it keeps in sets hashed by their
    /// addresses, and one whose place another took costs a longer look at every use
    /// ([`Change::DeclaredWrite`] retired 643 to 707). A change that adds more than 50 to a draw
    /// goes over its bar.
    const CHANGES: [(Change, [u64; 2]); 21] = [
        (Change::Nothing, [401, 401]),
        (Change::Upload, [899, 899]),
        (Change::Aliased, [972, 972]),
        (Change::Offsets, [1_014, 1_014]),
        (Change::OffsetsOver, [1_137, 1_137]),
        (Change::Bytes, [950, 950]),
        (Change::Buffer, [923, 923]),
        (Change::Streams, [1_435, 1_435]),
        (Change::Texture, [1_049, 1_049]),
        (Change::TextureBeside, [1_073, 1_073]),
        (Change::Unnamed, [659, 659]),
        (Change::Declared, [692, 692]),
        (Change::DeclaredWrite, [695, 695]),
        (Change::Empty, [404, 404]),
        (Change::Repeated, [510, 510]),
        (Change::Scissor, [780, 780]),
        (Change::State, [2_533, 2_533]),
        (Change::StateOver, [3_920, 3_920]),
        (Change::StateInPlace, [3_454, 3_454]),
        (Change::StateMixed, [3_903, 3_903]),
        (Change::OffsetsMixed, [1_275, 1_275]),
    ];

    /// The changes before an indexed draw whose own arguments are in a buffer, with their bars, as
    /// [`CHANGES`]'.
    const INDIRECT: [(Change, [u64; 2]); 4] = [
        (Change::Nothing, [464, 464]),
        (Change::Offsets, [1_072, 1_072]),
        (Change::Bytes, [1_008, 1_008]),
        (Change::Buffer, [981, 981]),
    ];

    impl Change {
        /// The calls before draw `at`.
        fn record(
            self,
            encoder: &mut RenderCommandEncoder,
            (states, resources): (&[RenderPipelineState; 2], &Resources),
            at: u64,
        ) -> Result<(), Error> {
            let turn = (at % 2) as usize;
            let offset = at * STEP % UPLOAD;
            match self {
                Change::Nothing => Ok(()),
                Change::Upload | Change::Aliased => {
                    let upload = (at * STEP / UPLOAD) as usize % resources.uploads.len();
                    encoder.set_vertex_buffer(Some(&resources.uploads[upload]), offset, PLACEMENT)
                }
                Change::Offsets | Change::OffsetsOver | Change::OffsetsMixed => {
                    encoder.set_vertex_buffer_offset(offset, PLACEMENT)?;
                    encoder.set_fragment_buffer_offset(offset, LIGHT)
                }
                Change::Bytes => {
                    let mut block = [0; BLOCK_BYTES];
                    block[0] = at as u8;
                    encoder.set_vertex_bytes(&block, PLACEMENT)
                }
                Change::Buffer => {
                    encoder.set_vertex_buffer(Some(&resources.uploads[turn]), offset, PLACEMENT)
                }
                Change::Streams => resources.bind_streams(encoder, turn),
                Change::Texture | Change::TextureBeside => {
                    encoder.set_fragment_texture(Some(&resources.textures[turn]), 0)?;
                    encoder.set_fragment_sampler_state(Some(&resources.samplers[turn]), 0)
                }
                Change::Unnamed => {
                    encoder.set_fragment_texture(Some(&resources.textures[turn]), 2)?;
                    encoder.set_fragment_sampler_state(Some(&resources.samplers[turn]), 2)
                }
                Change::Declared => encoder
                    .use_resource(Resource::Buffer(&resources.uploads[0]), ResourceUsage::READ),
                Change::DeclaredWrite => encoder.use_resource(
                    Resource::Buffer(&resources.uploads[1]),
                    ResourceUsage::WRITE,
                ),
                Change::Empty => encoder.set_vertex_buffer(None, 0, PLACEMENT + 1),
                Change::Repeated => {
                    let side = f64::from(SIDE);
                    let whole = Viewport {
                        origin_x: 0.0,
                        origin_y: 0.0,
                        width: side,
                        height: side,
                        znear: 0.0,
                        zfar: 1.0,
                    };
                    encoder.set_viewport(whole)?;
                    encoder.set_scissor_rect(scissor(SIDE.into()));
                    encoder.set_cull_mode(CullMode::None);
                    Ok(())
                }
                Change::Scissor => {
                    encoder.set_scissor_rect(scissor(u64::from(SIDE) - at % 2));
                    Ok(())
                }
                Change::State | Change::StateOver | Change::StateInPlace | Change::StateMixed => {
                    encoder.set_render_pipeline_state(&states[turn])
                }
            }
        }
    }

    /// The scissor rectangle of `side` pixels a side at the target's origin.
    fn scissor(side: u64) -> ScissorRect {
        ScissorRect {
            x: 0,
            y: 0,
            width: side,
            height: side,
        }
    }

    /// What [`Change::TextureBeside`] stands beside. Its calls are kept out of the loop that counts,
    /// which every row runs.
    struct Beside {
        /// The targets of the earlier passes.
        targets: Vec<Texture>,
        /// The textures its own pass reads before the two in turn.
        read: Vec<Texture>,
    }

    impl Beside {
        #[inline(never)]
        fn new(name: &str, device: &Device) -> Beside {
            const FIRST: u32 = 4200;
            let textures = 32 - 3;
            (device.grant_indices(IndexClass::Texture, FIRST, textures))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            let targets = (0..INLINE_BARRIERS).map(|_| device.new_texture_for_views(&d));
            let targets = targets.collect::<Result<_, _>>();
            d.usage = TextureUsage::SHADER_READ;
            let read = (FIRST..FIRST + textures).map(|index| device.new_texture(&d, Some(index)));
            let read = read.collect::<Result<_, _>>();
            let made = |error| panic!("{name}: {error}");
            Beside {
                targets: targets.unwrap_or_else(made),
                read: read.unwrap_or_else(made),
            }
        }

        /// The earlier passes, one draw each.
        #[inline(never)]
        fn earlier(
            &self,
            command_buffer: &CommandBuffer,
            state: &RenderPipelineState,
            resources: &Resources,
        ) -> Result<(), Error> {
            for target in &self.targets {
                let mut encoder = command_buffer.render_command_encoder(&pass(target, None))?;
                encoder.set_render_pipeline_state(state)?;
                resources.bind(&mut encoder)?;
                resources.draw(&mut encoder, 0)?;
                encoder.end_encoding();
            }
            Ok(())
        }

        /// A draw behind each texture its pass reads.
        #[inline(never)]
        fn read(
            &self,
            encoder: &mut RenderCommandEncoder,
            resources: &Resources,
        ) -> Result<(), Error> {
            for texture in &self.read {
                encoder.set_fragment_texture(Some(texture), 0)?;
                resources.draw(encoder, 0)?;
            }
            Ok(())
        }

        /// After the command buffer: each earlier pass but the first waited for nothing, and so did
        /// the pass itself. `before` is [`passes_apart`] ahead of it.
        #[inline(never)]
        fn waited_for_none(&self, name: &str, device: &Device, before: u64) {
            if device.core().capabilities.unified_layouts {
                assert_eq!(
                    passes_apart(device) - before,
                    self.targets.len() as u64,
                    "{name}: passes that waited for nothing"
                );
            }
        }
    }

    #[inline(never)]
    fn passes_apart(device: &Device) -> u64 {
        device.counters().metrics().passes_apart
    }

    /// Two textures at the start of one heap, over the same bytes, and the heap's block.
    pub(crate) fn aliased(device: &Device) -> Result<([Texture; 2], crate::Block), Error> {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Private;
        let len = device.heap_texture_size_and_align(&d)?.size;
        let block = device.take_block(MemoryClass::Private, len)?;
        let heap = HeapRange {
            block: block.id,
            offset: 0,
            len,
        };
        device.grant_indices(IndexClass::Texture, 4099, 2)?;
        let first = device.new_heap_texture(&d, Some(4099), heap, 0)?;
        let second = device.new_heap_texture(&d, Some(4100), heap, 0)?;
        assert!(device.core().heap_ids.any_linked(), "an overlapping pair");
        Ok(([first, second], block))
    }

    /// `count` buffers of 256 bytes in one heap, each apart, and the heap's block.
    fn placed(device: &Device, count: u64) -> Result<(Vec<Buffer>, crate::Block), Error> {
        const BYTES: u64 = 256;
        let len = count * BYTES;
        let block = device.take_block(MemoryClass::Private, len)?;
        let heap = HeapRange {
            block: block.id,
            offset: 0,
            len,
        };
        let buffers = (0..count).map(|at| device.new_heap_buffer(heap, at * BYTES, BYTES));
        Ok((buffers.collect::<Result<_, _>>()?, block))
    }

    /// Whether `device`'s type is a CPU's, whose counts the bars hold.
    pub(crate) fn a_cpu(instance: &crate::Instance, device: &Device) -> bool {
        let (_, vk_instance) = instance.raw();
        // SAFETY: the device's physical device is one of the instance's.
        let properties =
            unsafe { vk_instance.get_physical_device_properties(device.core().physical) };
        properties.device_type == ash::vk::PhysicalDeviceType::CPU
    }

    /// The user-space instructions an indexed draw and the calls before it retire on the encoding
    /// thread, for each [`Change`], and for each of [`INDIRECT`] with the draw's arguments in a
    /// buffer, its buffers Managed where `managed` and else Shared: the least of
    /// [`small_draws_child`]'s counts in [`CHILDREN`](crate::tests::budget::CHILDREN) processes of
    /// their own (`crate::tests::budget::rows_in_children`), at most the change's bar where the
    /// device's type is a CPU's (lavapipe's). Printed with each process's count on every device,
    /// in an optimised build where the kernel offers the counter (Linux; `crate::tests::budget`).
    fn count_small_draws(managed: bool) {
        let instance = crate::tests::validation::unlayered();
        let storage = if managed { "Managed" } else { "Shared" };
        on_each_device(&instance, |name, instance, device| {
            if crate::tests::budget::counter(name).is_none() {
                return;
            }
            let counts = crate::tests::budget::rows_in_children(
                "tests::small_draws::on_device::small_draws_child",
                &[(DRAWS_DEVICE, name), (DRAWS_STORAGE, storage)],
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(counts.len(), rows().count(), "{name}: a count for each row");
            let mut over = Vec::new();
            let held = a_cpu(instance, &device);
            for (((change, bars), indirect), counts) in rows().zip(counts) {
                let bar = bars[usize::from(managed)];
                let count = counts.into_iter().min().unwrap_or(u64::MAX);
                println!(
                    "{name}: user-space instructions a small {}draw, its buffers {storage}, \
                     {change:?} changed before it: {count} (the bar {bar}), the least of {} \
                     processes' {counts:?}{}",
                    if indirect { "indirect " } else { "" },
                    crate::tests::budget::CHILDREN,
                    if held { "" } else { "; no bar on this device" }
                );
                if held && count > bar {
                    let of = if indirect { "Indirect" } else { "" };
                    over.push(format!("{of}{change:?} {count} over {bar}"));
                }
            }
            crate::tests::budget::measured(name);
            assert!(over.is_empty(), "{name}: {over:?}");
        });
    }

    /// Each row of the budget: a change with its bars, and whether the draw's arguments are in a
    /// buffer.
    fn rows() -> impl Iterator<Item = ((Change, [u64; 2]), bool)> {
        (CHANGES.map(|row| (row, false)).into_iter()).chain(INDIRECT.map(|row| (row, true)))
    }

    /// The variables that name the device a [`small_draws_child`] measures on, and its buffers'
    /// storage: `Managed` or `Shared`.
    const DRAWS_DEVICE: &str = "M2V_TEST_DEVICE";
    const DRAWS_STORAGE: &str = "M2V_TEST_STORAGE";

    /// Run only by [`count_small_draws`], in a process of its own: on the device [`DRAWS_DEVICE`]
    /// names, the user-space instructions each of [`rows`]' draws retires with the calls before
    /// it, in one encoder of 4,096 draws, reported (`crate::tests::budget::report_rows`). As many
    /// are recorded and run first, so the counted ones find their facts made and their command
    /// buffer's pools grown. The device is opened without the validation layer.
    #[test]
    #[ignore = "a child of the two tests of small draws within the instruction budget"]
    fn small_draws_child() {
        const DRAWS: u64 = 4096;
        let wanted = std::env::var(DRAWS_DEVICE).expect("the device");
        let managed = std::env::var(DRAWS_STORAGE).expect("the storage") == "Managed";
        let library = functions();
        let d = small_descriptor(&library, false);
        let instance = crate::tests::validation::unlayered();
        let devices = crate::tests::devices_of_the_cfgs_kind(&instance);
        let (name, physical) = (devices.iter())
            .find(|(name, _)| *name == wanted)
            .expect("the calling test's device");
        let name = name.as_str();
        // A Managed buffer keeps its device copy on every device, as on a discrete GPU.
        let options = DeviceOptions {
            two_copies: managed,
            ..DeviceOptions::default()
        };
        let device =
            Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
        let Some(mut counter) = crate::tests::budget::counter(name) else {
            return;
        };
        assert!(
            !managed || !device.has_unified_memory(),
            "{name}: two copies"
        );
        let resources = Resources::new(name, &device, managed, 16);
        let states = [(); 2].map(|()| state(name, &device, &d));
        let color = target(
            &device,
            PixelFormat::RGBA8Unorm,
            TextureUsage::RENDER_TARGET,
        );
        let queue = device.new_command_queue(4).expect("a queue");
        let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut counts = Vec::new();
        // The indices of the textures over a buffer ([`Change::OffsetsOver`], [`Change::StateOver`],
        // [`Change::StateInPlace`] and what is measured beside one), once for the device.
        (device.grant_indices(IndexClass::Texture, 4101, 2)).expect("a grant");
        for ((change, _), indirect) in rows() {
            let draw = |encoder: &mut RenderCommandEncoder| match indirect {
                true => resources.draw_indirect(encoder),
                false => resources.draw(encoder, 0),
            };
            let _pair = matches!(change, Change::Aliased)
                .then(|| aliased(&device).unwrap_or_else(|error| panic!("{name}: {error}")));
            let over = matches!(change, Change::OffsetsOver)
                .then(|| copied_at(name, &device, (TextureUsage::RENDER_TARGET, false), 4101));
            let color = over.as_ref().map_or(&color, |(.., texture)| texture);
            let read = (TextureUsage::SHADER_READ, false);
            let sampled = match change {
                Change::StateOver => Some(copied_at(name, &device, read, 4102)),
                Change::StateInPlace | Change::StateMixed | Change::OffsetsMixed => {
                    Some(over_at(name, &device, read, 4102, own_pitch(&device)))
                }
                _ => None,
            };
            let beside =
                matches!(change, Change::TextureBeside).then(|| Beside::new(name, &device));
            let mixed = matches!(change, Change::StateMixed | Change::OffsetsMixed);
            if mixed {
                lock(&device.core().stands.driver_bugs).push(DriverBug::WordsBesideTexels);
            }
            let mut count = 0;
            for _ in 0..2 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let apart = passes_apart(&device);
                if let Some(beside) = &beside {
                    ok(beside.earlier(&command_buffer, &states[0], &resources));
                }
                let mut encoder = (command_buffer.render_command_encoder(&pass(color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&states[0]));
                ok(resources.bind(&mut encoder));
                if let Some((.., texture)) = &sampled {
                    ok(encoder.set_fragment_texture(Some(texture), 0));
                }
                ok(draw(&mut encoder));
                if let Some(beside) = &beside {
                    ok(beside.read(&mut encoder, &resources));
                }
                let ((), counted) = (counter.measure(|| {
                    for at in 1..=DRAWS {
                        ok(change.record(&mut encoder, (&states, &resources), at));
                        ok(draw(&mut encoder));
                    }
                }))
                .expect("a count");
                count = counted / DRAWS;
                encoder.end_encoding();
                ran(name, &command_buffer);
                if let Some(beside) = &beside {
                    beside.waited_for_none(name, &device, apart);
                }
            }
            if mixed {
                lock(&device.core().stands.driver_bugs).pop();
            }
            counts.push(count);
        }
        crate::tests::budget::report_rows(&counts);
    }

    #[test]
    fn every_device_draws_small_draws_within_the_instruction_budget() {
        count_small_draws(false);
    }

    #[test]
    fn every_device_draws_small_draws_of_managed_buffers_within_the_instruction_budget() {
        count_small_draws(true);
    }

    /// An encoder opens with the room the push bytes and the vertex buffers of a whole one's draws
    /// took before it, in its own command buffer and in one made after that one retired, so its
    /// first draw allocates neither. A device without unified memory, whose vertex function fetches
    /// every attribute, lists no vertex buffer.
    #[test]
    fn every_device_opens_an_encoder_with_the_room_of_an_earlier_one_s_draws() {
        let library = functions();
        let d = small_descriptor(&library, false);
        each_device(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let state = state(name, &device, &d);
            let resources = Resources::new(name, &device, false, 1);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(1).expect("a queue");
            let pulls = !device.has_unified_memory();
            let mut first = None;
            for of in 0..3 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                for at in 0..3 {
                    let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let opened = encoder.draw_room_for_test();
                    ok(encoder.set_render_pipeline_state(&state));
                    ok(resources.bind(&mut encoder));
                    ok(resources.draw(&mut encoder, 0));
                    let drawn = encoder.draw_room_for_test();
                    let [buffers, push] = drawn;
                    assert!(
                        push > 0 && (buffers > 0) != pulls,
                        "{name}: a draw with push bytes and vertex buffers: {drawn:?}"
                    );
                    let first = *first.get_or_insert(drawn);
                    if (of, at) != (0, 0) {
                        assert_eq!(
                            opened, first,
                            "{name}: command buffer {of}, encoder {at}: the room it opens with"
                        );
                    }
                    encoder.end_encoding();
                }
                ran(name, &command_buffer);
            }
            println!("{name}: eight encoders opened with the room of an earlier one's draws");
        });
    }

    /// The most a draw may retire with 256 buffers declared read, in tenths of what it retires
    /// with 16.
    const DECLARED_TENTHS: u64 = 11;

    /// A draw whose fragment function reads through an address, after one of the same state and
    /// bindings, while a texture over a buffer in an image of its own lives that no draw binds and
    /// none declares: it looks at none of the buffers its encoder declared read, as no copy of
    /// such a texture can be owed. On every device, what the segment keeps of its commands'
    /// writes over buffers is as the draw before left it (`crate::over::Overs::changes`);
    /// and in an optimised build a draw retires no more past 256 declared buffers than past 16,
    /// within a tenth (`crate::tests::budget`). So it does while two heap textures no draw reaches
    /// lie over the same bytes (`crate::alias`), and where the buffers declared lie in a heap too,
    /// apart: it looks at none of them again. And so does a draw behind a change to another state
    /// and back, as the declarations, all reads, can add nothing to what the draw's facts say.
    #[test]
    fn every_device_draws_through_an_address_past_many_declarations_at_no_cost() {
        const DRAWS: u64 = 1024;
        let library = library(&fixtures_dir().join("examples/heap_draws.ll"));
        let function = |name| {
            let function = library.function(name).expect("the function");
            StageSource::Function(FunctionDescriptor::new(function))
        };
        let mut d = RenderPipelineDescriptor::new(function("cover_vertex"));
        d.fragment = Some(function("read_argument_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let instance = crate::tests::validation::unlayered();
        on_each_device(&instance, |name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let states = [(); 2].map(|()| state(name, &device, &d));
            let alive = copied(name, &device, TextureUsage::SHADER_READ);
            let mut buffers = Buffers::new(&device);
            let declared: Vec<Buffer> = (0..256).map(|_| buffers.of(&device, &[0; 16])).collect();
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let mut counter = crate::tests::budget::counter(name);
            let (placed, room) = placed(&device, 256)
                .unwrap_or_else(|error| panic!("{name}: buffers in a heap: {error}"));
            let mut pair = None;
            let mut slow = Vec::new();
            for (what, declared, aliasing, switched) in [
                ("", &declared, false, false),
                (", its state another each time", &declared, false, true),
                (
                    " beside heap textures over the same bytes",
                    &declared,
                    true,
                    false,
                ),
                (
                    ", each in a heap, beside such textures",
                    &placed,
                    true,
                    false,
                ),
            ] {
                if aliasing && pair.is_none() {
                    pair = Some(aliased(&device).unwrap_or_else(|e| panic!("{name}: {e}")));
                }
                let mut counts = Vec::new();
                for of in [16, 16, 256] {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    ok(encoder.set_render_pipeline_state(&states[0]));
                    // A nil resource ID, which reads zero.
                    ok(encoder.set_fragment_bytes(&[0; 8], 0));
                    for buffer in &declared[..of] {
                        ok(encoder.use_resource(Resource::Buffer(buffer), ResourceUsage::READ));
                    }
                    let mut turn = 0;
                    let mut draw = |encoder: &mut RenderCommandEncoder| {
                        if switched {
                            turn = 1 - turn;
                            ok(encoder.set_render_pipeline_state(&states[turn]));
                        }
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                    };
                    draw(&mut encoder);
                    let left = encoder.overs_left_for_test();
                    assert!(left.is_some(), "{name}: the first draw keeps its writes");
                    for _ in 0..8 {
                        draw(&mut encoder);
                    }
                    let looked = encoder.overs_left_for_test() != left;
                    assert_eq!(
                        looked, switched,
                        "{name}: a look at what the segment wrote over buffers past {of} buffers"
                    );
                    if let Some(counter) = &mut counter {
                        let ((), counted) = (counter
                            .measure(|| (0..DRAWS).for_each(|_| draw(&mut encoder))))
                        .expect("a count");
                        counts.push(counted / DRAWS);
                    }
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                }
                // The first encoder's draws grew what the command buffer records into.
                if let [_, few, many] = counts[..] {
                    println!(
                        "{name}: user-space instructions a draw that reads through an address, 16 \
                         buffers declared{what}: {few}, 256: {many}"
                    );
                    if many * 10 > few * DECLARED_TENTHS {
                        slow.push(format!(
                            "{many} past 256 declared buffers{what}, {few} past 16"
                        ));
                    }
                }
            }
            if counter.is_some() {
                crate::tests::budget::measured(name);
            }
            assert!(slow.is_empty(), "{name}: instructions a draw: {slow:?}");
            drop((placed, pair));
            let (block, buffer, texture) = alive;
            drop((buffer, texture));
            for block in [block, room] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// The user-space instructions a `useResource:` retires on the encoding thread where the
    /// encoder declares 256 heap buffers, each twice in a row of all, and where it declares 2,048:
    /// no more for the many than for the few, within a half, which holds what the lists' growth
    /// moves. The second row's last declaration writes its buffer: it joins the one there, so
    /// each buffer is declared once and one written, on every device. Printed, and
    /// held, in an optimised build where the kernel offers the counter (Linux;
    /// `crate::tests::budget`).
    #[test]
    fn every_device_declares_many_resources_at_the_cost_of_few() {
        const MANY: usize = 2048;
        let instance = crate::tests::validation::unlayered();
        on_each_device(&instance, |name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let (buffers, room) = placed(&device, MANY as u64)
                .unwrap_or_else(|error| panic!("{name}: buffers in a heap: {error}"));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let mut counter = crate::tests::budget::counter(name);
            let mut counts = Vec::new();
            for of in [MANY, 256, MANY] {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut declare = || {
                    for turn in 0..2 {
                        for (at, buffer) in buffers[..of].iter().enumerate() {
                            let usage = match turn == 1 && at == of - 1 {
                                true => ResourceUsage::WRITE,
                                false => ResourceUsage::READ,
                            };
                            ok(encoder.use_resource(Resource::Buffer(buffer), usage));
                        }
                    }
                };
                match &mut counter {
                    Some(counter) => {
                        let ((), counted) = counter.measure(declare).expect("a count");
                        counts.push(counted / (2 * of as u64));
                    }
                    None => declare(),
                }
                assert_eq!(
                    encoder.declared_for_test(),
                    (of, 1),
                    "{name}: resources declared, and those written"
                );
                encoder.end_encoding();
                ran(name, &command_buffer);
            }
            // The first encoder's declarations grew what the command buffer keeps them in.
            if let [_, few, many] = counts[..] {
                println!(
                    "{name}: user-space instructions a declaration: {few} of 256 buffers, {many} \
                     of {MANY}"
                );
                crate::tests::budget::measured(name);
                assert!(
                    many * 2 <= few * 3,
                    "{name}: {many} instructions a declaration of {MANY} buffers, {few} of 256"
                );
            }
            drop(buffers);
            (device.release_block(room)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A module of `cover_vertex`, one triangle over the whole target, and `read_fragment`, the sum
    /// of the texel under the fragment of each of its `count` textures.
    fn reads(count: usize) -> String {
        use std::fmt::Write as _;
        let mut args = String::new();
        let mut body = String::new();
        let (mut list, mut nodes) = (String::from("!8"), String::new());
        for at in 0..count {
            write!(args, ", ptr addrspace(1) %t{at}").unwrap();
            write!(
                body,
                "  %r{at} = call {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1) %t{at}, ptr addrspace(2) %s, <2 x i32> %c, <2 x i32> zeroinitializer, i32 0, i32 1)\n  %v{at} = extractvalue {{ <4 x float>, i8 }} %r{at}, 0\n  %a{} = fadd <4 x float> %a{at}, %v{at}\n",
                at + 1
            )
            .unwrap();
            write!(list, ", !{}", 20 + at).unwrap();
            writeln!(
                nodes,
                "!{} = !{{i32 {}, !\"air.texture\", !\"air.location_index\", i32 {at}, i32 1, !\"air.read\", !\"air.arg_type_name\", !\"texture2d<float, read>\", !\"air.arg_name\", !\"t{at}\"}}",
                20 + at,
                at + 1
            )
            .unwrap();
        }
        format!(
            "; Owned synthetic vertex and fragment functions.
source_filename = \"reads.metal\"
target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"
target triple = \"air64_v28-apple-macosx26.0.0\"

define <{{ <4 x float> }}> @cover_vertex(i32 %id) {{
  %1 = shl i32 %id, 1
  %2 = and i32 %1, 2
  %x = call float @air.convert.f.f32.u.i32(i32 %2)
  %3 = and i32 %id, 2
  %y = call float @air.convert.f.f32.u.i32(i32 %3)
  %4 = fmul float %x, 2.0
  %5 = fadd float %4, -1.0
  %6 = fmul float %y, 2.0
  %7 = fadd float %6, -1.0
  %8 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %5, i64 0
  %9 = insertelement <4 x float> %8, float %7, i64 1
  %10 = insertvalue <{{ <4 x float> }}> undef, <4 x float> %9, 0
  ret <{{ <4 x float> }}> %10
}}

define <4 x float> @read_fragment(<4 x float> %position{args}) {{
  %p = shufflevector <4 x float> %position, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %c = call <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float> %p)
  %s = call ptr addrspace(2) @air.get_read_sampler()
  %a0 = fadd <4 x float> zeroinitializer, zeroinitializer
{body}  ret <4 x float> %a{count}
}}

declare float @air.convert.f.f32.u.i32(i32)
declare <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float>)
declare ptr addrspace(2) @air.get_read_sampler()
declare {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.vertex = !{{!0}}
!air.fragment = !{{!5}}
!air.version = !{{!10}}
!air.language_version = !{{!11}}
!0 = !{{ptr @cover_vertex, !1, !3}}
!1 = !{{!2}}
!2 = !{{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}}
!3 = !{{!4}}
!4 = !{{i32 0, !\"air.vertex_id\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"id\"}}
!5 = !{{ptr @read_fragment, !6, !9}}
!6 = !{{!7}}
!7 = !{{!\"air.render_target\", i32 0, i32 0, !\"air.arg_type_name\", !\"float4\"}}
!8 = !{{i32 0, !\"air.position\", !\"air.center\", !\"air.no_perspective\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}}
!9 = !{{{list}}}
!10 = !{{i32 2, i32 8, i32 0}}
!11 = !{{!\"Metal\", i32 4, i32 0, i32 0}}
{nodes}"
        )
    }

    /// States of one pair of functions that differ in what they write (all, the red alone, added
    /// to the target) are set in turn, a draw of two rows behind each, and another buffer, offset
    /// or both bound before some: each draw takes the facts and the push bytes of the draw before,
    /// which a debug build holds to what it would find (`RenderCommandEncoder::check_patched`), and
    /// colours its rows from what is bound at it. One whose functions read a texture and no buffer
    /// finds its own, and so does the next of the first ones behind it.
    #[test]
    fn every_device_keeps_a_draw_s_facts_behind_a_state_that_reads_alike() {
        const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
        const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
        const WHITE: [f32; 4] = [1.0; 4];
        const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let examples = examples();
        let covering = Library::from_air(&metal2vulkan_devtools::llvm_assemble_text(&reads(1)));
        let covering = covering.expect("the library");
        each_device_in_both_forms(|name, _, device| {
            let of = |change: fn(&mut ColorAttachmentDescriptor)| {
                let mut d = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
                change(d.color_attachments[0].as_mut().expect("a colour"));
                state(name, &device, &d)
            };
            let all = of(|_| {});
            let red = of(|c| c.write_mask = ColorWriteMask::RED);
            let added = of(|c| {
                c.blending_enabled = true;
                c.destination_rgb_blend_factor = BlendFactor::One;
            });
            let reading = {
                let function = |name| {
                    let function = covering.function(name).expect("the function");
                    StageSource::Function(FunctionDescriptor::new(function))
                };
                let mut d = RenderPipelineDescriptor::new(function("cover_vertex"));
                d.fragment = Some(function("read_fragment"));
                d.color_attachments[0] =
                    Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
                state(name, &device, &d)
            };
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let greens = buffers.of(&device, &floats(&[GREEN; 12].concat()));
            let mut t =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            t.usage = TextureUsage::SHADER_READ;
            t.storage_mode = StorageMode::Shared;
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let texture = device.new_texture(&t, Some(4096)).expect("a texture");
            put(&texture, 0, 0, &texels(|_, _| BLUE));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // White from vertex 6, blue from vertex 3, of a whole target each.
            let (white, blue) = (6, 3);
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(encoder.set_fragment_texture(Some(&texture), 0));
            let draw = |encoder: &mut RenderCommandEncoder, row: u64, first: u32| {
                encoder.set_scissor_rect(ScissorRect {
                    x: 0,
                    y: row,
                    width: SIDE.into(),
                    height: 1,
                });
                ok(encoder.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0));
            };
            let set = |encoder: &mut RenderCommandEncoder, state: &RenderPipelineState, alike| {
                ok(encoder.set_render_pipeline_state(state));
                let stand = encoder.facts_stand_for_test();
                assert_eq!(stand, alike, "{name}: the facts behind the state set");
            };
            set(&mut encoder, &all, false);
            draw(&mut encoder, 0, blue);
            draw(&mut encoder, 1, blue);
            // The red alone over black, then white's over the blue of row 1.
            set(&mut encoder, &red, true);
            draw(&mut encoder, 2, white);
            draw(&mut encoder, 1, white);
            // Another buffer bound behind the last draw, and a state set behind that.
            ok(encoder.set_vertex_buffer(Some(&greens), 0, 1));
            set(&mut encoder, &added, true);
            draw(&mut encoder, 0, white);
            draw(&mut encoder, 3, white);
            // The first one again, a buffer bound behind it at an offset, which puts its white
            // three vertices before.
            set(&mut encoder, &all, true);
            ok(encoder.set_vertex_buffer(Some(&colors), 48, 1));
            draw(&mut encoder, 4, blue);
            // A state that reads something else, then one of the first again.
            set(&mut encoder, &reading, false);
            draw(&mut encoder, 5, 0);
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            set(&mut encoder, &added, false);
            draw(&mut encoder, 6, blue);
            set(&mut encoder, &red, true);
            draw(&mut encoder, 7, blue);
            encoder.end_encoding();
            ran(name, &command_buffer);
            let sum =
                |a: [f32; 4], b: [f32; 4]| std::array::from_fn(|i| f32::min(a[i] + b[i], 1.0));
            let want = texels(|_, y| match y {
                0 => sum(BLUE, GREEN),
                1 => sum(BLUE, RED),
                2 => RED,
                3 => GREEN,
                4 => WHITE,
                5 | 6 => BLUE,
                _ => [0.0, 0.0, 0.0, 1.0],
            });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
        });
    }

    /// The most user-space instructions a draw and the pipeline state set before it may retire, two
    /// states in turn whose fragment function reads so many textures, in the least of
    /// [`CHILDREN`](crate::tests::budget::CHILDREN) processes' counts: lavapipe's count in the
    /// lavapipe image, as [`CHANGES`]' bars.
    const STATES: [(usize, u64); 2] = [(1, 1_520), (16, 2_251)];

    /// The user-space instructions a draw and the pipeline state set before it retire on the
    /// encoding thread, two states of one layout in turn, the textures bound once and ordinary: the
    /// least of [`two_states_child`]'s counts in [`CHILDREN`](crate::tests::budget::CHILDREN)
    /// processes, at most its bar of [`STATES`] where the device's type is a CPU's. Printed as
    /// [`count_small_draws`] prints.
    ///
    /// A process keeps one of two counts, four apart, of the same program and the same calls: 9 of
    /// 72 rows had the higher one in the lavapipe image. What brings it is not known. The least is
    /// the draws' own: work added to a draw stands in every process's count, and so in the least.
    #[test]
    fn every_device_draws_with_two_states_in_turn_within_the_instruction_budget() {
        let instance = crate::tests::validation::unlayered();
        on_each_device(&instance, |name, instance, device| {
            if crate::tests::budget::counter(name).is_none() {
                return;
            }
            let counts = crate::tests::budget::rows_in_children(
                "tests::small_draws::on_device::two_states_child",
                &[(DRAWS_DEVICE, name)],
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(counts.len(), STATES.len(), "{name}: a count for each row");
            let mut over = Vec::new();
            let held = a_cpu(instance, &device);
            for ((textures, bar), counts) in STATES.into_iter().zip(counts) {
                let count = counts.into_iter().min().unwrap_or(u64::MAX);
                println!(
                    "{name}: user-space instructions a draw, 2 states in turn, {textures} \
                     textures: {count} (the bar {bar}), the least of {} processes' {counts:?}{}",
                    crate::tests::budget::CHILDREN,
                    if held { "" } else { "; no bar on this device" }
                );
                if held && count > bar {
                    over.push(format!("{textures} textures: {count} over {bar}"));
                }
            }
            crate::tests::budget::measured(name);
            assert!(over.is_empty(), "{name}: {over:?}");
        });
    }

    /// Run only by the test above, in a process of its own: on the device [`DRAWS_DEVICE`] names,
    /// the user-space instructions a draw of each row of [`STATES`] retires with the state set
    /// before it, in the second of two encoders of 4,096 draws, reported
    /// (`crate::tests::budget::report_rows`). The device is opened without the validation layer.
    #[test]
    #[ignore = "a child of the test of two states in turn within the instruction budget"]
    fn two_states_child() {
        const DRAWS: u64 = 4096;
        let wanted = std::env::var(DRAWS_DEVICE).expect("the device");
        let instance = crate::tests::validation::unlayered();
        let devices = crate::tests::devices_of_the_cfgs_kind(&instance);
        let (name, physical) = (devices.iter())
            .find(|(name, _)| *name == wanted)
            .expect("the calling test's device");
        let name = name.as_str();
        let device = Device::new(physical, DeviceOptions::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let Some(mut counter) = crate::tests::budget::counter(name) else {
            return;
        };
        let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        (device.grant_indices(IndexClass::Texture, 4096, 16)).expect("a grant");
        let textures: Vec<Texture> = (0..16)
            .map(|at| {
                let mut t =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
                t.usage = TextureUsage::SHADER_READ;
                device.new_texture(&t, Some(4096 + at)).expect("a texture")
            })
            .collect();
        let color = target(
            &device,
            PixelFormat::RGBA8Unorm,
            TextureUsage::RENDER_TARGET,
        );
        let queue = device.new_command_queue(4).expect("a queue");
        let mut counts = Vec::new();
        for (count, _) in STATES {
            let bitcode = metal2vulkan_devtools::llvm_assemble_text(&reads(count));
            let library = Library::from_air(&bitcode).expect("the library");
            let states = [false, true].map(|blended| {
                let function = |name| {
                    let function = library.function(name).expect("the function");
                    StageSource::Function(FunctionDescriptor::new(function))
                };
                let mut d = RenderPipelineDescriptor::new(function("cover_vertex"));
                d.fragment = Some(function("read_fragment"));
                let mut c = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
                c.blending_enabled = blended;
                d.color_attachments[0] = Some(c);
                state(name, &device, &d)
            });
            let mut counted = 0;
            for _ in 0..2 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                for (slot, texture) in (0u32..).zip(&textures[..count]) {
                    ok(encoder.set_fragment_texture(Some(texture), slot));
                }
                let ((), all) = (counter.measure(|| {
                    for at in 0..DRAWS as usize {
                        ok(encoder.set_render_pipeline_state(&states[at % 2]));
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    }
                }))
                .expect("a count");
                counted = all / DRAWS;
                encoder.end_encoding();
                ran(name, &command_buffer);
            }
            counts.push(counted);
        }
        crate::tests::budget::report_rows(&counts);
    }
}

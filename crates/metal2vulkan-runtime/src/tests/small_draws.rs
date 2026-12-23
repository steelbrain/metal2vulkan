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
//!   - a commit that only declares a Managed buffer takes its copy-in, and draws of the next
//!     commit read the bytes and take none;
//!   - what a draw retires on the encoding thread, in user-space instructions, stays within a bar
//!     for each way its arguments change ([`on_device::Change`]), its buffers Shared and Managed.
//!
//! `llvm-as` assembles the fixture; without it a device test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device_in_both_forms, open_each_device};
    use crate::tests::draw::on_device::{
        floats, library, pass, read, run, state, target, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::{
        BlockId, Buffer, ColorAttachmentDescriptor, Device, DeviceOptions, DispatchType, Error,
        FunctionDescriptor, HeapRange, HostBytes, IndexBuffer, IndexClass, IndexType, Library,
        MemoryClass, PixelFormat, PrimitiveType, Region, RenderCommandEncoder,
        RenderPipelineDescriptor, RenderPipelineState, Resource, ResourceUsage, SamplerDescriptor,
        SamplerState, StageSource, StorageMode, Texture, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use metal2vulkan::metal::VertexFormat;
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan_devtools::fixtures_dir;

    /// The slot of the vertex function's uniform block, and of the fragment function's.
    const PLACEMENT: u32 = 3;
    const LIGHT: u32 = 0;
    /// The bytes from one uniform block to the next in an upload buffer, and its length.
    const STEP: u64 = 256;
    const UPLOAD: u64 = 64 * 1024;
    /// The bytes of the vertex function's block as `set_vertex_bytes` takes it: the block and the
    /// rest a layer uploads with it.
    const BLOCK_BYTES: usize = 208;

    /// The device test's fixture.
    fn functions() -> Option<Library> {
        library(&fixtures_dir().join("examples/small_draws.ll"))
    }

    /// The state the draws take: a vertex stream for each attribute, and the fragment function's
    /// colour blended by `blended` as it is (one, zero) or not at all, which makes two states that
    /// draw alike.
    fn small_descriptor(library: &Library, blended: bool) -> RenderPipelineDescriptor {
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
    fn placement(pixel: u32) -> Vec<u8> {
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
    fn light(light: u8) -> Vec<u8> {
        let red = f32::from(light) / 255.0;
        floats(&[red, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    }

    /// `blocks`, one every [`STEP`] bytes.
    fn spaced(blocks: impl IntoIterator<Item = Vec<u8>>) -> Vec<u8> {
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
            let texel = [[255, 255, 255, 255], [0, 255, 0, 255], [0, 0, 0, 0]];
            let mut index = 4096..;
            let textures = texel.map(|texel: [u8; 4]| {
                let mut t =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
                t.usage = TextureUsage::SHADER_READ;
                let texture = (device.new_texture(&t, index.next()))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let region = Region {
                    origin: [0; 3],
                    size: [4, 4, 1],
                };
                (texture.replace_region(
                    region,
                    0,
                    0,
                    HostBytes::from(&texel.repeat(16)[..]),
                    16,
                    64,
                ))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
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
                textures,
                samplers,
            }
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
    }

    /// A pseudo-random sequence (xorshift64).
    struct Random(u64);

    impl Random {
        /// A number below `below`.
        fn below(&mut self, below: u64) -> usize {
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
        let Some(library) = functions() else {
            return;
        };
        let descriptors = [false, true].map(|blended| small_descriptor(&library, blended));
        each_device_in_both_forms(Label::SmallDrawArguments, |name, _, device| {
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
                run(name, &command_buffer);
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

    /// A command buffer whose one compute encoder declares a Managed buffer and dispatches nothing
    /// takes the buffer's copy-in at its commit, and one committed behind it, with no wait between
    /// them, draws from the bytes and takes none. So a program starts its uploads ahead of the pass
    /// that reads them. In 32 turns, each over the bytes the host wrote last: the bytes captured
    /// at each of the two commits, and the pixels.
    #[test]
    fn every_device_draws_from_a_copy_in_an_earlier_commit_only_declared() {
        let Some(library) = functions() else {
            return;
        };
        let d = small_descriptor(&library, false);
        each_device_in_both_forms(Label::SmallDrawDeclared, |name, _, device| {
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
            // The other buffers' first bytes, taken at the next commit whatever it names.
            run(name, &queue.command_buffer().expect("a command buffer"));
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
                run(name, &command_buffer);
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
        /// The vertex function's block, by [`BLOCK_BYTES`] of `set_vertex_bytes`.
        Bytes,
        /// The vertex function's block, by `set_vertex_buffer` of another buffer at each draw.
        Buffer,
        /// The three vertex streams, each by `set_vertex_buffer` of another buffer.
        Streams,
        /// A fragment texture and its sampler state.
        Texture,
        /// Nothing but a `useResource:` that reads a buffer the draw has bound.
        Declared,
    }

    /// Each change, with the most instructions a draw after it may retire, its calls included: its
    /// buffers Shared, then Managed. Each is lavapipe's count in the lavapipe image (llvmpipe, LLVM
    /// 23.1.1, 128 bits, on an AMD Zen 4) plus a tenth, rounded up.
    const CHANGES: [(Change, [u64; 2]); 9] = [
        (Change::Nothing, [1_556, 1_556]),
        (Change::Upload, [2_136, 2_137]),
        (Change::Aliased, [2_417, 2_418]),
        (Change::Offsets, [2_192, 2_194]),
        (Change::Bytes, [2_301, 2_301]),
        (Change::Buffer, [2_207, 2_208]),
        (Change::Streams, [3_248, 3_276]),
        (Change::Texture, [4_702, 4_607]),
        (Change::Declared, [1_708, 1_708]),
    ];

    impl Change {
        /// The calls before draw `at`.
        fn record(
            self,
            encoder: &mut RenderCommandEncoder,
            resources: &Resources,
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
                Change::Offsets => {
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
                Change::Texture => {
                    encoder.set_fragment_texture(Some(&resources.textures[turn]), 0)?;
                    encoder.set_fragment_sampler_state(Some(&resources.samplers[turn]), 0)
                }
                Change::Declared => encoder
                    .use_resource(Resource::Buffer(&resources.uploads[0]), ResourceUsage::READ),
            }
        }
    }

    /// Two textures at the start of one heap, over the same bytes, and the heap's block.
    fn aliased(device: &Device) -> Result<([Texture; 2], crate::Block), Error> {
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

    /// The user-space instructions an indexed draw and the calls before it retire on the encoding
    /// thread, for each [`Change`], in one encoder of 4,096 draws, its buffers Managed where
    /// `managed` and else Shared, at most the bar of [`CHANGES`] where the device's type is a
    /// CPU's (lavapipe's). As many are recorded and run first, so the counted ones find their
    /// facts made and their command buffer's pools grown. Printed on every device, on one opened
    /// without the validation layer, in an optimised build where the kernel offers the counter
    /// (Linux; `crate::tests::budget`).
    fn count_small_draws(test: Label, managed: bool) {
        const DRAWS: u64 = 4096;
        let Some(library) = functions() else {
            return;
        };
        let d = small_descriptor(&library, false);
        let instance = crate::tests::validation::unlayered(test.name());
        // A Managed buffer keeps its device copy on every device, as on a discrete GPU.
        let options = || DeviceOptions {
            two_copies: managed,
            ..DeviceOptions::default()
        };
        open_each_device(test, &instance, options, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            assert!(
                !managed || !device.has_unified_memory(),
                "{name}: two copies"
            );
            let resources = Resources::new(name, &device, managed, 16);
            let state = state(name, &device, &d);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut over = Vec::new();
            let (_, vk_instance) = instance.raw();
            // SAFETY: the device's physical device is one of the instance's.
            let properties =
                unsafe { vk_instance.get_physical_device_properties(device.core().physical) };
            let held = properties.device_type == ash::vk::PhysicalDeviceType::CPU;
            for (change, bars) in CHANGES {
                let bar = bars[usize::from(managed)];
                let _pair = matches!(change, Change::Aliased)
                    .then(|| aliased(&device).unwrap_or_else(|error| panic!("{name}: {error}")));
                let mut count = 0;
                for _ in 0..2 {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    ok(encoder.set_render_pipeline_state(&state));
                    ok(resources.bind(&mut encoder));
                    ok(resources.draw(&mut encoder, 0));
                    let ((), counted) = (counter.measure(|| {
                        for at in 1..=DRAWS {
                            ok(change.record(&mut encoder, &resources, at));
                            ok(resources.draw(&mut encoder, 0));
                        }
                    }))
                    .expect("a count");
                    count = counted / DRAWS;
                    encoder.end_encoding();
                    run(name, &command_buffer);
                }
                println!(
                    "{name}: user-space instructions a small draw, its buffers {}, {change:?} \
                     changed before it: {count} (the bar {bar}){}",
                    if managed { "Managed" } else { "Shared" },
                    if held { "" } else { "; no bar on this device" }
                );
                if held && count > bar {
                    over.push(format!("{change:?} {count} over {bar}"));
                }
            }
            crate::tests::budget::measured(test.name(), name);
            assert!(over.is_empty(), "{name}: {over:?}");
        });
    }

    #[test]
    fn every_device_draws_small_draws_within_the_instruction_budget() {
        count_small_draws(Label::SmallDrawInstructions, false);
    }

    #[test]
    fn every_device_draws_small_draws_of_managed_buffers_within_the_instruction_budget() {
        count_small_draws(Label::SmallDrawManagedInstructions, true);
    }
}

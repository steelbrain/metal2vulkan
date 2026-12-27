//! A render target made without `ShaderRead` usage that functions sample, and a texture made
//! without `RenderTarget` usage that a pass renders into: Metal does both, its validation alone
//! stops them (measured on an Apple M3 Max, macOS 27.0.1), and so does the runtime for a colour
//! texture of one sample (`crate::away`, `Refusal::AttachmentUsage`).
//!
//! Under a device cfg, on every device of the cfg's kind:
//!
//! - A Private `BGRA8Unorm` texture of `RenderTarget` usage alone is cleared by a pass, then
//!   sampled, in one command buffer, at a fragment slot, at a kernel's slot, through an argument
//!   buffer by a fragment function (`rd_entry_fragment`) and by a kernel (`a4_heap_textures`),
//!   each with a `use_resource` read, and once more by a draw in the middle of a pass; then a pass
//!   loads it, draws, and a function samples it again. Each reads the texels rendered last. The
//!   first draw's destination is a `BGRA8Unorm` texture of `ShaderRead` usage alone, which takes
//!   the pass's clear and the draw. No declaration counts in `Metrics::unread_texture_declarations`.
//!   Under unified image layouts none of it moves the target from home; elsewhere each encoder
//!   that samples it does once, there and back (`Metrics::home_moves`), however often it samples
//!   it, and none that does not.
//! - The pass Metal's GPU capture saves a layer's picture with, a draw into a `BGRA8Unorm` texture
//!   of `ShaderRead` usage that samples a drawable of `RenderTarget` usage, reads what the frame's
//!   passes drew, in each shape a consumer holds a drawable in: a texture, and a view at an index
//!   of an image that has none of its own (`Device::new_texture_for_views`), of one placed in a
//!   heap and of one in place over a buffer. The frame's next pass draws over what it held.
//! - A drawable of each extended-range format the runtime renders (`BGR10_XR`, `BGR10_XR_sRGB`,
//!   `BGRA10_XR` and `RGB10A8_2P_XR10`), of `RenderTarget` usage alone, in each of those shapes,
//!   holds a colour and an alpha a row, and reads, at a kernel's and a fragment
//!   function's slot and through an argument buffer, bit for bit what the same texture made with
//!   `ShaderRead` usage too reads at every texel, the second plane's alpha among them. Until an
//!   encoder declares a read of it, no other work runs a content lowered for its format.
//! - One in a heap where another texture is placed over its bytes goes home before the encoder's
//!   next command, declared read or bound, and is refused at a slot from there on a device that
//!   would move it, by a dispatch and by a draw, whatever was set since the last: of two slots, the
//!   first. One made with `ShaderRead` usage reads on.
//! - A target a draw of its own pass samples is moved by the feedback loop alone: bound at the
//!   slot and declared read, it is moved once, and no other move is recorded.
//! - Two command buffers that sample and render into one target, encoded in one order and
//!   committed in the other, read it as the commits order it.
//! - A draw that samples one while its pass's visibility result cannot be split around the move
//!   fails, and the pass's next draw samples it where that move left it: the encoder moves it there
//!   and back once, as one whose result was split does. On the device's view without unified image
//!   layouts.
//! - A pass cut (`RenderCommandEncoder::continue_in`) behind a draw that samples one draws on with
//!   nothing set again, each piece moving what the whole pass moves, there and back once. On the
//!   same view.
//! - A pass into a depth texture, a multisample texture and a 3D texture made without
//!   `RenderTarget` usage is refused, naming which.
//!
//! The validation layer's messages, where it runs, fail the tests.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::away;
    use crate::counters::Gauge;
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, each_device_with, private_heap, ran};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, state, Buffers, SIDE,
    };
    use crate::tests::extended_range::on_device::Readers;
    use crate::tests::indirect::on_device::{commands, each_form};
    use crate::tests::no_constexpr_samplers;
    use crate::tests::slot_usage::on_device::kernel;
    use crate::texture::TextureObject;
    use crate::{
        AttachmentUsageCause, Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer,
        ComputePipelineState, Device, DeviceOptions, DispatchType, Error, FunctionDescriptor,
        HeapRange, IndexClass, IndirectCommandBufferDescriptor, IndirectCommandType, LoadAction,
        PassCut, PixelFormat, PrimitiveType, Refusal, Region, RenderCommandEncoder,
        RenderPassDescriptor, RenderPipelineDescriptor, RenderPipelineState, Resource,
        ResourceUsage, SamplerDescriptor, StageSource, StorageMode, Texture, TextureDescriptor,
        TextureType, TextureUsage, VisibilityResultMode,
    };
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::atomic::Ordering::Relaxed;

    const FORMAT: PixelFormat = PixelFormat::BGRA8Unorm;
    const TARGET: TextureUsage = TextureUsage::RENDER_TARGET;
    const READ: TextureUsage = TextureUsage::SHADER_READ;

    /// Two colours of whole codes, as a pass clears to them and as a texel's bytes hold them.
    const CLEARS: [([u8; 4], [u8; 4]); 2] = [
        ([64, 128, 192, 255], [192, 128, 64, 255]),
        ([10, 200, 30, 255], [30, 200, 10, 255]),
    ];

    /// The states and buffers the tests draw and dispatch with.
    struct Tools {
        first_texel: RenderPipelineState,
        own_pixel: RenderPipelineState,
        entry: RenderPipelineState,
        texels_out: ComputePipelineState,
        heap: ComputePipelineState,
        sampler: crate::SamplerState,
        buffers: Buffers,
        /// A triangle over a whole target, and no colour added.
        whole: Buffer,
        colors: Buffer,
        width: Buffer,
        /// What [`index`](Self::index) answers next.
        next: Cell<u32>,
    }

    /// The functions' libraries.
    fn libraries() -> [crate::Library; 4] {
        [
            examples(),
            library(&engine_dir().join("resident_draws.ll")),
            library(&engine_dir().join("a4_heap_textures.ll")),
            library(&fixtures_dir().join("harness/workloads.ll")),
        ]
    }

    fn ok<T>(result: Result<T, Error>) -> T {
        result.unwrap_or_else(|error| panic!("{error}"))
    }

    impl Tools {
        fn new(
            name: &str,
            device: &Device,
            [examples, resident, heap, workloads]: &[crate::Library; 4],
        ) -> Tools {
            let first = IndexClass::Texture.range().start;
            ok(device.grant_indices(IndexClass::Texture, first, 32));
            ok(device.grant_indices(IndexClass::Sampler, 7, 1));
            let function = |name| {
                StageSource::Function(FunctionDescriptor::new(
                    resident.function(name).expect("the function"),
                ))
            };
            let mut entry = RenderPipelineDescriptor::new(function("rd_entry_vertex"));
            entry.fragment = Some(function("rd_entry_fragment"));
            entry.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
            let compute =
                |library, name| {
                    ok(device
                        .new_compute_pipeline_state(&kernel(library, name), no_constexpr_samplers))
                };
            let mut buffers = Buffers::new(device);
            Tools {
                first_texel: state(
                    name,
                    device,
                    &descriptor(examples, "first_texel_fragment", FORMAT),
                ),
                own_pixel: state(
                    name,
                    device,
                    &descriptor(examples, "own_pixel_fragment", FORMAT),
                ),
                entry: state(name, device, &entry),
                texels_out: compute(workloads, "texels_out"),
                heap: compute(heap, "a4_heap_textures"),
                sampler: ok(device.new_sampler_state(&SamplerDescriptor::new(), 7)),
                whole: buffers.of(device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0])),
                colors: buffers.of(device, &floats(&[0.0; 12])),
                width: buffers.of(device, &SIDE.to_le_bytes()),
                buffers,
                next: Cell::new(first),
            }
        }

        /// A 2D texture of `format`, `SIDE` a side, of `usage`, Shared where `shared`, else Private.
        fn made(
            &self,
            device: &Device,
            format: PixelFormat,
            usage: TextureUsage,
            shared: bool,
        ) -> Texture {
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            d.usage = usage;
            d.storage_mode = match shared {
                true => StorageMode::Shared,
                false => StorageMode::Private,
            };
            ok(device.new_texture(&d, Some(self.index())))
        }

        /// The next texture's index.
        fn index(&self) -> u32 {
            self.next.replace(self.next.get() + 1)
        }

        /// A buffer of `len` bytes, zeros.
        fn zeros(&mut self, device: &Device, len: usize) -> Buffer {
            self.buffers.of(device, &vec![0; len])
        }

        /// Draws the whole target, each pixel `texture`'s first texel at slot 0, or its texel at
        /// the pixel where `own`.
        fn draw(&self, encoder: &mut RenderCommandEncoder, texture: &Texture, own: bool) {
            ok(encoder.set_vertex_buffer(Some(&self.whole), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&self.colors), 0, 1));
            ok(encoder.set_fragment_texture(Some(texture), 0));
            ok(encoder.set_render_pipeline_state(match own {
                true => &self.own_pixel,
                false => &self.first_texel,
            }));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        }

        /// Reads `texture`, bound at a kernel's slot, into `out`, four floats a texel.
        fn dispatch(&self, command_buffer: &CommandBuffer, texture: &Texture, out: &Buffer) {
            let mut encoder = ok(command_buffer.compute_command_encoder(DispatchType::Serial));
            ok(encoder.set_compute_pipeline_state(&self.texels_out));
            ok(encoder.set_texture(Some(texture), 0));
            ok(encoder.set_buffer(Some(out), 0, 0));
            ok(encoder.set_buffer(Some(&self.width), 0, 1));
            // Twice: the second finds the image where the first moved it.
            for _ in 0..2 {
                ok(encoder.dispatch_threads([SIDE, SIDE, 1], [8, 8, 1]));
            }
            encoder.end_encoding();
        }
    }

    /// A pass that clears `texture` to `CLEARS[clear]`.
    fn clears(texture: &Texture, clear: usize) -> RenderPassDescriptor {
        let mut d = pass(texture, None);
        let [r, g, b, a] = CLEARS[clear].0.map(|code| f64::from(code) / 255.0);
        d.color_attachments[0].clear_color = ClearColor::new(r, g, b, a);
        d
    }

    /// A pass that clears `texture` to `CLEARS[clear]`, encoded alone.
    fn cleared(command_buffer: &CommandBuffer, texture: &Texture, clear: usize) {
        ok(command_buffer.render_command_encoder(&clears(texture, clear))).end_encoding();
    }

    /// Every texel of `texture` is `CLEARS[clear]`.
    fn holds(what: &str, texture: &Texture, clear: usize) {
        let want = CLEARS[clear].1.repeat((SIDE * SIDE) as usize);
        assert_eq!(read(texture, 4), want, "{what}");
    }

    /// The texels a kernel wrote to `buffer`, whose work completed.
    fn texels_of(buffer: &Buffer) -> Vec<[f32; 4]> {
        let contents = buffer.contents().expect("a Shared buffer");
        let len = (SIDE * SIDE) as usize;
        // SAFETY: the buffer is alive, `len` texels long, and its work completed.
        unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<[f32; 4]>(), len) }.to_vec()
    }

    /// Every four floats of `buffer` are `CLEARS[clear]`'s codes.
    fn floats_hold(what: &str, buffer: &Buffer, clear: usize) {
        for texel in texels_of(buffer) {
            let codes = texel.map(|c| (c * 255.0).round() as u8);
            assert_eq!(codes, CLEARS[clear].0, "{what}");
        }
    }

    #[test]
    fn every_device_samples_a_render_target_made_without_shader_reads() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let mut tools = Tools::new(name, &device, &libraries);
            let source = tools.made(&device, FORMAT, TARGET, false);
            let [slot, middle, again] =
                [READ, READ | TARGET, READ].map(|u| tools.made(&device, FORMAT, u, true));
            let handle = tools.made(&device, FORMAT, TARGET, true);
            let written = tools.made(
                &device,
                PixelFormat::RGBA32Float,
                TextureUsage::SHADER_WRITE,
                true,
            );
            let texel_bytes = (SIDE * SIDE * 16) as usize;
            let out = tools.zeros(&device, texel_bytes);
            // The entry's triangle covers the centre of the target's first pixel.
            let centre = 1.0 - 1.0 / SIDE as f32;
            let at = [-centre - 0.005, centre - 0.005, 0.0, 1.0];
            let position = tools.buffers.of(&device, &floats(&at));
            let words = |words: &[u64]| -> Vec<u8> {
                words.iter().flat_map(|word| word.to_le_bytes()).collect()
            };
            let entry = tools.buffers.of(
                &device,
                &words(&[
                    position.gpu_address(),
                    source.gpu_resource_id().to_bits(),
                    tools.sampler.gpu_resource_id().to_bits(),
                ]),
            );
            let resources = tools.buffers.of(
                &device,
                &words(&[
                    source.gpu_resource_id().to_bits(),
                    written.gpu_resource_id().to_bits(),
                ]),
            );
            let queue = ok(device.new_command_queue(4));
            let moves = source.sampled_away().is_some();
            assert!(
                !(moves && device.core().capabilities.unified_layouts),
                "{name}: under unified layouts the target stays at home"
            );
            let counts = || {
                let metrics = device.counters().metrics();
                (metrics.home_moves, metrics.unread_texture_declarations)
            };
            settled(&device);

            // Every texture's first moves go in the first command buffer's upload.
            let blank = tools.made(&device, FORMAT, READ, true);
            let command_buffer = ok(queue.command_buffer());
            cleared(&command_buffer, &source, 1);
            ran(name, &command_buffer);
            let before = counts();
            let command_buffer = ok(queue.command_buffer());
            cleared(&command_buffer, &source, 1);
            cleared(&command_buffer, &source, 0);
            ran(name, &command_buffer);
            assert_eq!(counts(), before, "{name}: a target nothing samples");

            let command_buffer = ok(queue.command_buffer());
            // A slot of a draw, the first of its pass; a second draw samples it where it is.
            let mut encoder = ok(command_buffer.render_command_encoder(&clears(&slot, 1)));
            tools.draw(&mut encoder, &source, false);
            tools.draw(&mut encoder, &source, false);
            encoder.end_encoding();
            tools.dispatch(&command_buffer, &source, &out);
            // An argument buffer's texture, read by a fragment function and by a kernel.
            let mut encoder = ok(command_buffer.render_command_encoder(&clears(&handle, 1)));
            ok(encoder.use_resource(Resource::Texture(&source), ResourceUsage::READ));
            ok(encoder.use_resource(Resource::Buffer(&position), ResourceUsage::READ));
            ok(encoder.set_vertex_buffer(Some(&entry), 0, 0));
            ok(encoder.set_fragment_buffer(Some(&entry), 0, 0));
            ok(encoder.set_render_pipeline_state(&tools.entry));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let mut encoder = ok(command_buffer.compute_command_encoder(DispatchType::Serial));
            ok(encoder.use_resource(Resource::Texture(&source), ResourceUsage::READ));
            ok(encoder.use_resource(Resource::Texture(&written), ResourceUsage::WRITE));
            ok(encoder.set_compute_pipeline_state(&tools.heap));
            ok(encoder.set_buffer(Some(&resources), 0, 0));
            ok(encoder.dispatch_threads([SIDE, 1, 1], [SIDE, 1, 1]));
            encoder.end_encoding();
            // A draw in the middle of a pass: what the pass drew before it stays where it does
            // not draw, its scissor the target's left half.
            let mut encoder = ok(command_buffer.render_command_encoder(&clears(&middle, 1)));
            tools.draw(&mut encoder, &blank, false);
            encoder.set_scissor_rect(crate::ScissorRect {
                x: 0,
                y: 0,
                width: u64::from(SIDE / 2),
                height: u64::from(SIDE),
            });
            tools.draw(&mut encoder, &source, false);
            encoder.end_encoding();
            // Rendered again, over what it held, and sampled again.
            let mut load = clears(&source, 1);
            load.color_attachments[0].load_action = LoadAction::Load;
            let mut encoder = ok(command_buffer.render_command_encoder(&load));
            encoder.set_scissor_rect(crate::ScissorRect {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            });
            tools.draw(&mut encoder, &blank, false);
            encoder.end_encoding();
            let mut encoder = ok(command_buffer.render_command_encoder(&clears(&again, 0)));
            tools.draw(&mut encoder, &source, true);
            encoder.end_encoding();
            ran(name, &command_buffer);
            // Before the host's reads, which move images of their own.
            let after = counts();

            holds("a fragment slot", &slot, 0);
            floats_hold("a kernel's slot", &out, 0);
            assert_eq!(
                read(&handle, 4)[..4],
                CLEARS[0].1,
                "{name}: a fragment's handle"
            );
            let row = u64::from(SIDE) * 16;
            let mut texels = vec![0u8; row as usize];
            let first_row = Region {
                origin: [0; 3],
                size: [SIDE, 1, 1],
            };
            ok(written.get_bytes(&mut texels, row, row, first_row, 0, 0));
            let want = CLEARS[0].0.map(|code| f32::from(code) / 255.0);
            for texel in texels.as_chunks::<16>().0 {
                let got: Vec<f32> = (texel.as_chunks::<4>().0.iter())
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                // The kernel adds the texture's width, and whether it is null.
                let near = |at: usize, add: f32| (got[at] - want[at] - add).abs() < 1.0e-4;
                assert!(
                    near(0, SIDE as f32) && near(1, 0.0) && near(2, 0.0) && near(3, 0.0),
                    "{name}: a kernel's handle read {got:?}, want {want:?}"
                );
            }
            // The left half is the target's, the rest the blank texture's zeros, drawn before.
            let half = (SIDE / 2) as usize;
            let line = [CLEARS[0].1.repeat(half), vec![0; 4 * half]].concat();
            assert!(
                read(&middle, 4) == line.repeat(SIDE as usize),
                "{name}: the middle of a pass"
            );
            // The one pixel of the second rendering is the blank texture's zero, the rest the first's.
            let mut want = CLEARS[0].1.repeat((SIDE * SIDE) as usize);
            want[..4].copy_from_slice(&[0; 4]);
            assert!(
                read(&again, 4) == want,
                "{name}: sampled after a second pass"
            );
            assert_eq!(
                after.1, before.1,
                "{name}: no declaration finds a null element"
            );
            // Six encoders sample it, each there and back once. The passes into `slot`, `middle`
            // and `again` take each of them from its home and back once.
            let sampled = if moves { 2 * 6 } else { 0 };
            let passes = if device.core().capabilities.unified_layouts {
                0
            } else {
                6
            };
            assert_eq!(after.0 - before.0, sampled + passes, "{name}: the moves");
            println!(
                "{name}: a target of RenderTarget usage read as it was rendered, moves {moves}"
            );
        });
    }

    /// A drawable's descriptor: `SIDE` a side, of `RenderTarget` usage alone.
    fn drawable() -> TextureDescriptor {
        drawable_of(FORMAT)
    }

    fn drawable_of(format: PixelFormat) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = TARGET;
        d.storage_mode = StorageMode::Private;
        d
    }

    #[test]
    fn every_device_saves_a_layers_picture_as_metals_gpu_capture_does() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let mut tools = Tools::new(name, &device, &libraries);
            let under = tools.zeros(&device, 16384);
            let (_block, heap) = private_heap(name, &device);
            let index = || tools.index();
            let shapes = shapes(name, &device, &drawable(), (&under, heap), &index);
            let blank = tools.made(&device, FORMAT, READ, true);
            let queue = ok(device.new_command_queue(2));
            for (what, layer) in &shapes {
                let [saved, after] = [0, 1].map(|_| tools.made(&device, FORMAT, READ, true));
                // The frame, its drawable cleared and drawn over in a second command buffer that
                // loads it, each pass followed by the capture's.
                let command_buffer = ok(queue.command_buffer());
                cleared(&command_buffer, layer, 0);
                let mut encoder = ok(command_buffer.render_command_encoder(&clears(&saved, 1)));
                tools.draw(&mut encoder, layer, false);
                encoder.end_encoding();
                ran(name, &command_buffer);
                let command_buffer = ok(queue.command_buffer());
                let mut load = clears(layer, 1);
                load.color_attachments[0].load_action = LoadAction::Load;
                let mut encoder = ok(command_buffer.render_command_encoder(&load));
                encoder.set_scissor_rect(crate::ScissorRect {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                });
                tools.draw(&mut encoder, &blank, false);
                encoder.end_encoding();
                let mut encoder = ok(command_buffer.render_command_encoder(&clears(&after, 1)));
                tools.draw(&mut encoder, layer, true);
                encoder.end_encoding();
                ran(name, &command_buffer);
                holds(&format!("{name}: {what}"), &saved, 0);
                let mut want = CLEARS[0].1.repeat((SIDE * SIDE) as usize);
                want[..4].copy_from_slice(&[0; 4]);
                assert!(read(&after, 4) == want, "{name}: {what}, drawn over");
                println!("{name}: {what} saved");
            }
        });
    }

    /// The shapes a consumer holds a drawable of `d` in, each by its name: a texture, a view of an
    /// image with no index of its own, a view of one in the heap `heap`, and, of a format held in
    /// one plane, a view of one in place over `under`, where the device makes one. `index` answers
    /// each its index.
    fn shapes(
        name: &str,
        device: &Device,
        d: &TextureDescriptor,
        (under, heap): (&Buffer, HeapRange),
        index: &dyn Fn() -> u32,
    ) -> Vec<(&'static str, Texture)> {
        let format = d.pixel_format;
        let viewed = |image: Result<Texture, Error>| {
            ok(ok(image).new_texture_view(format, TextureType::Type2D, 0..1, 0..1, Some(index())))
        };
        let mut shapes = vec![
            ("a texture", ok(device.new_texture(d, Some(index())))),
            ("a view", viewed(device.new_texture_for_views(d))),
            (
                "a view in a heap",
                viewed(device.new_heap_texture_for_views(d, heap, 0)),
            ),
        ];
        if format != PixelFormat::RGB10A82PXR10 {
            let align = ok(device.minimum_linear_texture_alignment(format));
            let row = u64::from(SIDE * 8).next_multiple_of(align);
            let mut shared = *d;
            shared.storage_mode = StorageMode::Shared;
            match under.new_texture_in_place(&shared, None, 0, row) {
                Err(Error::Refused(Refusal::TextureNotInPlace { cause })) => {
                    println!("{name}: no {format:?} in place over a buffer: {cause:?}")
                }
                image => shapes.push(("a view over a buffer", viewed(image))),
            }
        }
        shapes
    }

    #[test]
    fn every_device_reads_an_extended_range_target_as_one_made_for_shader_reads() {
        let libraries = libraries();
        let readers = Readers::libraries();
        each_device(|name, _, device| {
            let mut tools = Tools::new(name, &device, &libraries);
            ok(device.grant_indices(IndexClass::Sampler, 1, 2));
            let readers = Readers::new(name, &device, &readers, false);
            // One heap's textures are placed over each other's bytes one after the other: each
            // goes before the next is made.
            let (_block, heap) = private_heap(name, &device);
            let under = tools.zeros(&device, 16384);
            // A colour a row, its three vertices' alike.
            let colors: Vec<f32> = (0..SIDE)
                .flat_map(|row| {
                    let at = row as f32 / (SIDE - 1) as f32;
                    [0.9 - at, 1.5 * at - 0.3, 0.2 + at, 1.0 - 0.75 * at].repeat(3)
                })
                .collect();
            let colors = tools.buffers.of(&device, &floats(&colors));
            let outs = [0, 1].map(|_| tools.zeros(&device, (SIDE * SIDE * 16) as usize));
            let other = tools.made(&device, FORMAT, READ, true);
            readers.read(name, &device, &other);
            let queue = ok(device.new_command_queue(2));
            let first = tools.next.get();
            let live = || {
                let gauges = [
                    Gauge::TwoPlaneTextures,
                    Gauge::XrSrgbTextures,
                    Gauge::CodedTextures,
                ];
                gauges.map(|gauge| device.core().counters.live(gauge))
            };
            let lowered = || {
                let metrics = device.counters().metrics();
                (metrics.translations_at_encode, metrics.two_plane_launches)
            };
            for format in [
                PixelFormat::BGR10XR,
                PixelFormat::BGR10XRSRGB,
                PixelFormat::BGRA10XR,
                PixelFormat::RGB10A82PXR10,
            ] {
                let colored = state(
                    name,
                    &device,
                    &descriptor(&libraries[0], "colored_fragment", format),
                );
                let drawn = |texture: &Texture, out: &Buffer| {
                    let command_buffer = ok(queue.command_buffer());
                    let mut encoder =
                        ok(command_buffer.render_command_encoder(&clears(texture, 0)));
                    ok(encoder.set_vertex_buffer(Some(&tools.whole), 0, 0));
                    ok(encoder.set_render_pipeline_state(&colored));
                    for row in 0..u64::from(SIDE) {
                        ok(encoder.set_vertex_buffer(Some(&colors), 48 * row, 1));
                        encoder.set_scissor_rect(crate::ScissorRect {
                            x: 0,
                            y: row,
                            width: u64::from(SIDE),
                            height: 1,
                        });
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    }
                    encoder.end_encoding();
                    if !texture.uses().contains(READ) {
                        panic!("{name}: {format:?}: no function reads it");
                    }
                    tools.dispatch(&command_buffer, texture, out);
                    ran(name, &command_buffer);
                };
                let index = || {
                    // Two of each shape's live at once, of four shapes.
                    let at = tools.index();
                    tools.next.set(first + (at + 1 - first) % 8);
                    at
                };
                let of = |usage: TextureUsage, at: usize| {
                    let mut d = drawable_of(format);
                    d.usage = usage;
                    let mut shapes = shapes(name, &device, &d, (&under, heap), &index);
                    (at < shapes.len()).then(|| shapes.swap_remove(at))
                };
                for at in 0..4 {
                    let before = live();
                    let Some((what, target)) = of(TARGET, at) else {
                        continue;
                    };
                    let what = format!("{name}: {format:?}: {what}");
                    drawn(&target, &outs[0]);
                    assert_eq!(live(), before, "{what}: until a read of it is declared");
                    let was = lowered();
                    readers.read(name, &device, &other);
                    assert_eq!(lowered(), was, "{what}: another texture's reads");
                    let got = readers.read(name, &device, &target);
                    let counted = live().iter().sum::<u64>() - before.iter().sum::<u64>();
                    assert_eq!(counted, 1, "{what}: once a read of it is declared");
                    drop(target);
                    assert_eq!(live(), before, "{what}: once it is gone");
                    let (_, asked) = of(READ | TARGET, at).expect("the same shapes");
                    drawn(&asked, &outs[1]);
                    let want = readers.read(name, &device, &asked);
                    let bits = |read: [[f32; 4]; 4]| read.map(|texel| texel.map(f32::to_bits));
                    assert_eq!(bits(got), bits(want), "{what}: {got:?} for {want:?}");
                    let [got, want] = [0, 1].map(|of| texels_of(&outs[of]));
                    assert!(got == want, "{what}: {got:?} for {want:?}");
                    // The draws' colours and alphas, from the first row to the last.
                    let last = got.len() - 1;
                    assert!(
                        (0..3).all(|c| (got[0][c] - got[last][c]).abs() > 0.05),
                        "{what}: {:?} to {:?}",
                        got[0],
                        got[last]
                    );
                    let alphas = [PixelFormat::BGRA10XR, PixelFormat::RGB10A82PXR10];
                    let spread = (got[0][3] - got[last][3]).abs();
                    assert_eq!(spread > 0.05, alphas.contains(&format), "{what}: alphas");
                    println!("{what} read as one of ShaderRead usage");
                }
            }
        });
    }

    #[test]
    fn every_device_brings_a_heaps_target_home_as_another_is_placed_over_it() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let mut tools = Tools::new(name, &device, &libraries);
            let (_block, heap) = private_heap(name, &device);
            let target = ok(device.new_heap_texture(&drawable(), Some(tools.index()), heap, 0));
            let blank = tools.made(&device, FORMAT, READ, true);
            let bytes = (SIDE * SIDE * 16) as usize;
            let outs = [0, 1].map(|_| tools.zeros(&device, bytes));
            let queue = ok(device.new_command_queue(2));
            let command_buffer = ok(queue.command_buffer());
            cleared(&command_buffer, &target, 0);
            tools.dispatch(&command_buffer, &blank, &outs[1]);
            ran(name, &command_buffer);
            let moves = target.sampled_away().is_some();
            let before = device.counters().metrics().home_moves;
            let command_buffer = ok(queue.command_buffer());
            let mut encoder = ok(command_buffer.compute_command_encoder(DispatchType::Serial));
            ok(encoder.set_compute_pipeline_state(&tools.texels_out));
            ok(encoder.set_texture(Some(&target), 0));
            ok(encoder.set_buffer(Some(&outs[0]), 0, 0));
            ok(encoder.set_buffer(Some(&tools.width), 0, 1));
            let dispatch = |encoder: &mut crate::ComputeCommandEncoder| {
                encoder.dispatch_threads([SIDE, SIDE, 1], [8, 8, 1])
            };
            ok(dispatch(&mut encoder));
            let _over = ok(device.new_heap_texture(&drawable(), Some(tools.index()), heap, 0));
            ok(encoder.set_buffer(Some(&outs[1]), 0, 0));
            match (moves, dispatch(&mut encoder)) {
                (true, Err(Error::Refused(Refusal::TextureUsageAtSlot { index: 0, .. }))) => {}
                (false, Ok(())) => {}
                (_, answer) => panic!("{name}: moves {moves}, answered {answer:?}"),
            }
            ok(encoder.set_texture(Some(&blank), 0));
            ok(dispatch(&mut encoder));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics().home_moves;
            assert_eq!(
                after - before,
                if moves { 2 } else { 0 },
                "{name}: there and back once"
            );
            floats_hold("read before another was placed", &outs[0], 0);
        });
    }

    /// A target another texture is placed over between two commands of one encoder lies home from
    /// then on, where no slot reads it: the second is refused whatever was set since the first, a
    /// buffer's offset, bytes, another buffer or nothing, as the first command of an encoder is.
    /// So is one that another thread places it over behind that command's checks. One made with
    /// `ShaderRead` usage reads on.
    #[test]
    fn every_device_asks_a_targets_reads_again_once_another_is_placed_over_it() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let mut tools = Tools::new(name, &device, &libraries);
            let bytes = (SIDE * SIDE * 16) as usize;
            let outs = [0, 1].map(|_| tools.zeros(&device, 2 * bytes));
            let into = tools.made(&device, FORMAT, TARGET, true);
            let queue = ok(device.new_command_queue(2));
            let width = SIDE.to_le_bytes();
            let next = tools.next.get();
            let mut wrong = Vec::new();
            let mut check = |since: &str, draws: bool, usage: TextureUsage| {
                let what = format!("{name}: {usage:?}: {since} set since, by a draw {draws}");
                // The last one's textures are gone, and their work with them.
                tools.next.set(next);
                let (_block, heap) = private_heap(name, &device);
                let mut d = drawable();
                d.usage = usage;
                let target = ok(device.new_heap_texture(&d, Some(tools.index()), heap, 0));
                let over = Rc::new(RefCell::new(None));
                // Places the second here, or behind the next command's checks.
                let place = || {
                    let (over, d, index) = (Rc::clone(&over), d, tools.index());
                    let device = device.clone();
                    let placed = move || {
                        let texture = ok(device.new_heap_texture(&d, Some(index), heap, 0));
                        *over.borrow_mut() = Some(texture);
                    };
                    match since {
                        "the state, behind the checks" => {
                            away::BETWEEN.set(Some(Box::new(placed)));
                        }
                        _ => placed(),
                    }
                };
                let command_buffer = ok(queue.command_buffer());
                cleared(&command_buffer, &target, 0);
                ran(name, &command_buffer);
                let moves = target.sampled_away().is_some();
                assert!(!(moves && usage.contains(READ)), "{what}: read where it is");
                let command_buffer = ok(queue.command_buffer());
                let (answer, stage) = if draws {
                    let mut encoder = ok(command_buffer.render_command_encoder(&clears(&into, 1)));
                    tools.draw(&mut encoder, &target, false);
                    let zeros = [0; 48];
                    ok(encoder.set_vertex_bytes(&zeros, 1));
                    let draw = |encoder: &mut RenderCommandEncoder| {
                        encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    };
                    ok(draw(&mut encoder));
                    ok(draw(&mut encoder));
                    place();
                    match since {
                        "an offset" => ok(encoder.set_vertex_buffer_offset(4, 0)),
                        "bytes" => ok(encoder.set_vertex_bytes(&zeros, 1)),
                        "another buffer" => {
                            ok(encoder.set_vertex_buffer(Some(&tools.colors), 0, 0));
                        }
                        // A draw behind nothing set samples the image where the last one did.
                        "the state, behind the checks" => {
                            ok(encoder.set_render_pipeline_state(&tools.own_pixel));
                        }
                        _ => {}
                    }
                    let answer = draw(&mut encoder);
                    encoder.end_encoding();
                    (answer, crate::Stage::Fragment)
                } else {
                    let mut encoder =
                        ok(command_buffer.compute_command_encoder(DispatchType::Serial));
                    ok(encoder.set_compute_pipeline_state(&tools.texels_out));
                    ok(encoder.set_texture(Some(&target), 0));
                    ok(encoder.set_buffer(Some(&outs[0]), 0, 0));
                    ok(encoder.set_bytes(&width, 1));
                    let dispatch = |encoder: &mut crate::ComputeCommandEncoder| {
                        encoder.dispatch_threads([SIDE, SIDE, 1], [8, 8, 1])
                    };
                    ok(dispatch(&mut encoder));
                    place();
                    match since {
                        "an offset" => ok(encoder.set_buffer_offset(bytes as u64, 0)),
                        "bytes" => ok(encoder.set_bytes(&width, 1)),
                        "another buffer" => ok(encoder.set_buffer(Some(&outs[1]), 0, 0)),
                        "the state, behind the checks" => {
                            ok(encoder.set_compute_pipeline_state(&tools.texels_out));
                        }
                        _ => {}
                    }
                    let answer = dispatch(&mut encoder);
                    encoder.end_encoding();
                    (answer, crate::Stage::Kernel)
                };
                ran(name, &command_buffer);
                // Where nothing moves no command looks, and the second is placed nowhere.
                assert_eq!(
                    away::BETWEEN.take().is_none(),
                    over.borrow().is_some(),
                    "{what}"
                );
                assert!(!moves || over.borrow().is_some(), "{what}: placed");
                match (moves, answer) {
                    (
                        true,
                        Err(Error::Refused(Refusal::TextureUsageAtSlot {
                            stage: at,
                            index: 0,
                            usage: named,
                        })),
                    ) if at == stage && named == usage => {}
                    (false, Ok(())) => {}
                    (_, answer) => {
                        wrong.push(format!("{what}: moves {moves}, answered {answer:?}"))
                    }
                }
                if !draws {
                    floats_hold(&what, &outs[0], 0);
                }
            };
            for since in [
                "nothing",
                "an offset",
                "bytes",
                "another buffer",
                "the state, behind the checks",
            ] {
                for draws in [false, true] {
                    for usage in [TARGET, TARGET | READ] {
                        check(since, draws, usage);
                    }
                }
            }
            assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        });
    }

    /// Of two such targets at two slots of a kernel or a fragment function, the refusal names the
    /// first another texture was placed over.
    #[test]
    fn every_device_names_the_first_target_another_was_placed_over() {
        let libraries = libraries();
        let selects = ["a4_select_is_null", "a4_fragment_select_sample"]
            .map(|name| (library(&engine_dir().join(format!("{name}.ll"))), name));
        each_device(|name, _, device| {
            let mut tools = Tools::new(name, &device, &libraries);
            let [(of_kernel, kernel_name), (of_fragment, fragment)] = &selects;
            let compute = ok(device.new_compute_pipeline_state(
                &kernel(of_kernel, kernel_name),
                no_constexpr_samplers,
            ));
            let mut d = descriptor(&libraries[0], "first_texel_fragment", FORMAT);
            d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
                of_fragment.function(fragment).expect("the function"),
            )));
            let render = state(name, &device, &d);
            let out = tools.zeros(&device, SIDE as usize * 16);
            let pick = tools.zeros(&device, 4);
            let into = tools.made(&device, FORMAT, TARGET, true);
            let queue = ok(device.new_command_queue(2));
            let next = tools.next.get();
            for (draws, both) in [(false, false), (false, true), (true, false), (true, true)] {
                let what = format!("{name}: by a draw {draws}, over both {both}");
                tools.next.set(next);
                let (_block, heap) = private_heap(name, &device);
                let placed =
                    |at| ok(device.new_heap_texture(&drawable(), Some(tools.index()), heap, at));
                // Farther apart than either is long.
                let places = [0, 1 << 20];
                let targets = places.map(placed);
                let command_buffer = ok(queue.command_buffer());
                for target in &targets {
                    cleared(&command_buffer, target, 0);
                }
                ran(name, &command_buffer);
                let moves = targets[0].sampled_away().is_some();
                let over = || {
                    places[usize::from(!both)..]
                        .iter()
                        .map(|&at| placed(at))
                        .collect()
                };
                let command_buffer = ok(queue.command_buffer());
                let (_over, answer): (Vec<Texture>, _) = if draws {
                    let mut encoder = ok(command_buffer.render_command_encoder(&clears(&into, 1)));
                    ok(encoder.set_vertex_buffer(Some(&tools.whole), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&tools.colors), 0, 1));
                    ok(encoder.set_fragment_sampler_state(Some(&tools.sampler), 0));
                    ok(encoder.set_render_pipeline_state(&render));
                    for (slot, target) in (0..).zip(&targets) {
                        ok(encoder.set_fragment_texture(Some(target), slot));
                    }
                    let draw = |encoder: &mut RenderCommandEncoder| {
                        encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    };
                    ok(draw(&mut encoder));
                    let over = over();
                    let answer = draw(&mut encoder);
                    encoder.end_encoding();
                    (over, answer)
                } else {
                    let mut encoder =
                        ok(command_buffer.compute_command_encoder(DispatchType::Serial));
                    ok(encoder.set_compute_pipeline_state(&compute));
                    for (slot, target) in (0..).zip(&targets) {
                        ok(encoder.set_texture(Some(target), slot));
                    }
                    ok(encoder.set_buffer(Some(&out), 0, 0));
                    ok(encoder.set_buffer(Some(&pick), 0, 1));
                    let dispatch = |encoder: &mut crate::ComputeCommandEncoder| {
                        encoder.dispatch_threads([SIDE, 1, 1], [8, 1, 1])
                    };
                    ok(dispatch(&mut encoder));
                    let over = over();
                    let answer = dispatch(&mut encoder);
                    encoder.end_encoding();
                    (over, answer)
                };
                ran(name, &command_buffer);
                match (moves, &answer) {
                    (true, Err(Error::Refused(Refusal::TextureUsageAtSlot { index, .. })))
                        if *index == u32::from(!both) => {}
                    (false, Ok(())) => {}
                    _ => panic!("{what}: moves {moves}, answered {answer:?}"),
                }
            }
        });
    }

    /// A target a read declaration names, which a kernel, a fragment function or the commands of
    /// an indirect command buffer reach through a handle, goes home before the encoder's next
    /// command once another texture is placed over it, and is moved from there by none after it.
    #[test]
    fn every_device_brings_a_declared_target_home_as_another_is_placed_over_it() {
        let libraries = libraries();
        each_form(|name, _, device| {
            let mut tools = Tools::new(name, &device, &libraries);
            let bytes = (SIDE * SIDE * 16) as usize;
            let out = tools.zeros(&device, bytes);
            let into = tools.made(&device, FORMAT, TARGET, true);
            let blank = tools.made(&device, FORMAT, READ, true);
            let mut d = descriptor(&libraries[0], "colored_fragment", FORMAT);
            d.support_indirect_command_buffers = true;
            let flagged = state(name, &device, &d);
            let mut d = IndirectCommandBufferDescriptor::new();
            d.command_types = IndirectCommandType::DRAW;
            d.inherit_pipeline_state = true;
            d.inherit_buffers = true;
            // One command, which no function encodes: its execution draws nothing.
            let commands = commands(name, &device, &d, 1);
            let queue = ok(device.new_command_queue(2));
            settled(&device);
            let command_buffer = ok(queue.command_buffer());
            cleared(&command_buffer, &into, 1);
            tools.dispatch(&command_buffer, &blank, &out);
            ran(name, &command_buffer);
            let next = tools.next.get();
            for by in ["a dispatch", "a draw", "an execution"] {
                let commands = match (by, &commands) {
                    ("an execution", None) => continue,
                    (_, commands) => commands.as_ref(),
                };
                tools.next.set(next);
                let (_block, heap) = private_heap(name, &device);
                let placed =
                    || ok(device.new_heap_texture(&drawable(), Some(tools.index()), heap, 0));
                let target = placed();
                let command_buffer = ok(queue.command_buffer());
                cleared(&command_buffer, &target, 0);
                ran(name, &command_buffer);
                let moves = target.sampled_away().is_some();
                let before = device.counters().metrics().home_moves;
                let command_buffer = ok(queue.command_buffer());
                let mut over = Vec::new();
                if by == "a dispatch" {
                    let mut encoder =
                        ok(command_buffer.compute_command_encoder(DispatchType::Serial));
                    ok(encoder.use_resource(Resource::Texture(&target), ResourceUsage::READ));
                    ok(encoder.set_compute_pipeline_state(&tools.texels_out));
                    ok(encoder.set_texture(Some(&blank), 0));
                    ok(encoder.set_buffer(Some(&out), 0, 0));
                    ok(encoder.set_buffer(Some(&tools.width), 0, 1));
                    for _ in 0..3 {
                        ok(encoder.dispatch_threads([SIDE, SIDE, 1], [8, 8, 1]));
                        if over.is_empty() {
                            over.push(placed());
                        }
                    }
                    encoder.end_encoding();
                } else {
                    let mut encoder = ok(command_buffer.render_command_encoder(&clears(&into, 1)));
                    ok(encoder.use_resource(Resource::Texture(&target), ResourceUsage::READ));
                    ok(encoder.set_vertex_buffer(Some(&tools.whole), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&tools.colors), 0, 1));
                    ok(encoder.set_render_pipeline_state(&flagged));
                    for _ in 0..3 {
                        match commands.filter(|_| by == "an execution") {
                            Some(commands) => {
                                ok(encoder.execute_commands_in_buffer(commands, 0..1));
                            }
                            None => {
                                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                            }
                        }
                        if over.is_empty() {
                            over.push(placed());
                        }
                    }
                    encoder.end_encoding();
                }
                ran(name, &command_buffer);
                let after = device.counters().metrics().home_moves;
                assert_eq!(
                    after - before,
                    if moves { 2 } else { 0 },
                    "{name}: {by}: there and back once"
                );
            }
        });
    }

    #[test]
    fn every_device_samples_its_own_attachment_made_without_shader_reads_once_moved() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let tools = Tools::new(name, &device, &libraries);
            let target = tools.made(&device, FORMAT, TARGET, true);
            let queue = ok(device.new_command_queue(1));
            settled(&device);
            // The target's first moves go in the first command buffer's upload.
            let command_buffer = ok(queue.command_buffer());
            cleared(&command_buffer, &target, 1);
            ran(name, &command_buffer);
            let before = device.counters().metrics();
            let command_buffer = ok(queue.command_buffer());
            let mut encoder = ok(command_buffer.render_command_encoder(&clears(&target, 0)));
            ok(encoder.use_resource(Resource::Texture(&target), ResourceUsage::READ));
            for _ in 0..2 {
                tools.draw(&mut encoder, &target, true);
                ok(encoder.memory_barrier());
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            // Before the host's read, which moves the image of its own.
            let after = device.counters().metrics();
            holds("its own pixels", &target, 0);
            if device.core().capabilities.feedback_loop {
                assert_eq!(
                    after.home_moves, before.home_moves,
                    "{name}: the loop's moves alone"
                );
            }
        });
    }

    #[test]
    fn every_device_moves_a_sampled_target_once_past_a_count_that_cannot_split() {
        let libraries = libraries();
        let options = || DeviceOptions {
            without: crate::floor::UNIFIED_LAYOUT_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            let mut tools = Tools::new(name, &device, &libraries);
            let source = tools.made(&device, FORMAT, TARGET, false);
            let color = tools.made(&device, FORMAT, READ | TARGET, true);
            let blank = tools.made(&device, FORMAT, READ, true);
            let visibility = tools.zeros(&device, 16);
            let queue = ok(device.new_command_queue(2));
            settled(&device);
            // Every texture's first moves go in the first command buffer's upload.
            let command_buffer = ok(queue.command_buffer());
            cleared(&command_buffer, &source, 0);
            cleared(&command_buffer, &color, 1);
            ran(name, &command_buffer);
            let moves = source.sampled_away().is_some();
            let ring = &device.core().ring;
            // The encoder's moves where the count is split, then where the draw that would split
            // it finds no memory.
            let counts = [false, true].map(|fails| {
                let before = device.counters().metrics().home_moves;
                let command_buffer = ok(queue.command_buffer());
                let mut d = clears(&color, 1);
                d.visibility_result_buffer = Some(visibility.clone());
                let mut encoder = ok(command_buffer.render_command_encoder(&d));
                ok(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
                tools.draw(&mut encoder, &blank, false);
                // Without a move nothing ends the rendering, and nothing splits.
                if fails && moves {
                    ok(encoder.set_fragment_texture(Some(&source), 0));
                    ring.fail.store(1, Relaxed);
                    let failed = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                    assert_eq!(ring.fail.load(Relaxed), 0, "{name}: the ring was asked");
                    assert!(
                        matches!(failed, Err(Error::Vulkan { .. })),
                        "{name}: the draw whose split has no memory: {failed:?}"
                    );
                }
                tools.draw(&mut encoder, &source, false);
                encoder.end_encoding();
                ran(name, &command_buffer);
                // Before the host's read, which moves the image of its own.
                let after = device.counters().metrics().home_moves;
                holds(name, &color, 0);
                after - before
            });
            assert!(!moves || counts[0] >= 2, "{name}: {counts:?}");
            assert_eq!(counts[1], counts[0], "{name}: there and back once");
            println!("{name}: the target moves {moves}, the encoder's moves {counts:?}");
        });
    }

    #[test]
    fn every_device_moves_a_sampled_target_in_each_piece_of_a_cut_pass() {
        let libraries = libraries();
        let options = || DeviceOptions {
            without: crate::floor::UNIFIED_LAYOUT_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            let tools = Tools::new(name, &device, &libraries);
            let source = tools.made(&device, FORMAT, TARGET, false);
            let color = tools.made(&device, FORMAT, READ | TARGET, true);
            let queue = ok(device.new_command_queue(2));
            settled(&device);
            // Every texture's first moves go in the first command buffer's upload.
            let command_buffer = ok(queue.command_buffer());
            cleared(&command_buffer, &source, 0);
            cleared(&command_buffer, &color, 1);
            ran(name, &command_buffer);
            let moves = source.sampled_away().is_some();
            // The pass's moves whole, then cut between its two draws.
            let counts = [false, true].map(|cut| {
                let before = device.counters().metrics().home_moves;
                let [first, next] = [0, 1].map(|_| ok(queue.command_buffer()));
                let mut encoder = ok(first.render_command_encoder(&clears(&color, 1)));
                tools.draw(&mut encoder, &source, false);
                if cut {
                    assert_eq!(ok(encoder.continue_in(&next)), PassCut::Cut, "{name}");
                }
                // With nothing set since the first draw.
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                ran(name, &first);
                ran(name, &next);
                // Before the host's read, which moves the image of its own.
                let after = device.counters().metrics().home_moves;
                holds(name, &color, 0);
                after - before
            });
            assert!(!moves || counts[0] >= 2, "{name}: {counts:?}");
            assert_eq!(counts[1], 2 * counts[0], "{name}: each piece's, as whole");
            println!("{name}: the target moves {moves}, whole and cut {counts:?}");
        });
    }

    #[test]
    fn every_device_reads_a_target_as_its_command_buffers_commit() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let mut tools = Tools::new(name, &device, &libraries);
            let target = tools.made(&device, FORMAT, TARGET, false);
            let queue = ok(device.new_command_queue(4));
            let command_buffer = ok(queue.command_buffer());
            cleared(&command_buffer, &target, 0);
            ran(name, &command_buffer);
            let bytes = (SIDE * SIDE * 16) as usize;
            let outs = [0, 1].map(|_| tools.zeros(&device, bytes));
            let drawn = tools.made(&device, FORMAT, READ, true);
            // Encoded first and committed last: it renders into the target, then samples it.
            let last = ok(queue.command_buffer());
            cleared(&last, &target, 1);
            tools.dispatch(&last, &target, &outs[1]);
            // Encoded last and committed first: it samples it at a kernel's slot and at a draw's.
            let first = ok(queue.command_buffer());
            tools.dispatch(&first, &target, &outs[0]);
            let mut encoder = ok(first.render_command_encoder(&clears(&drawn, 1)));
            tools.draw(&mut encoder, &target, false);
            encoder.end_encoding();
            ok(first.commit());
            ran(name, &last);
            floats_hold("the first commit's kernel", &outs[0], 0);
            holds("the first commit's draw", &drawn, 0);
            floats_hold("the last commit's kernel", &outs[1], 1);
        });
    }

    #[test]
    fn every_device_refuses_the_textures_no_pass_renders_into_by_cause() {
        each_device(|name, _, device| {
            let first = IndexClass::Texture.range().start;
            ok(device.grant_indices(IndexClass::Texture, first, 4));
            let queue = ok(device.new_command_queue(1));
            let command_buffer = ok(queue.command_buffer());
            let mut volume = TextureDescriptor::new(TextureType::Type3D, FORMAT, 8, 8);
            volume.depth = 4;
            let mut samples = TextureDescriptor::new(TextureType::Type2DMultisample, FORMAT, 8, 8);
            samples.sample_count = 4;
            let depth =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::Depth32Float, 8, 8);
            let cases = [
                (volume, AttachmentUsageCause::Image),
                (samples, AttachmentUsageCause::Samples),
                (depth, AttachmentUsageCause::DepthStencil),
            ];
            for (at, (mut d, cause)) in cases.into_iter().enumerate() {
                d.usage = READ;
                d.storage_mode = StorageMode::Private;
                let texture = ok(device.new_texture(&d, Some(first + at as u32)));
                let mut pass = RenderPassDescriptor::default();
                match cause {
                    AttachmentUsageCause::DepthStencil => {
                        pass.depth_attachment.texture = Some(texture)
                    }
                    _ => pass.color_attachments[0].texture = Some(texture),
                }
                let want = Refusal::AttachmentUsage {
                    pixel_format: d.pixel_format,
                    cause,
                };
                match command_buffer.render_command_encoder(&pass) {
                    Err(Error::Refused(refusal)) => assert_eq!(refusal, want, "{name}"),
                    Err(error) => panic!("{name}: {cause:?}: {error}"),
                    Ok(_) => panic!("{name}: {cause:?}: the pass began"),
                }
            }
        });
    }
}

//! Framebuffer fetch (`[[color(n)]]`) on every device of the cfg's kind: a pass of N draws of one
//! triangle over the whole target, each reading the colour under it and writing a function of
//! it, which Metal orders draw after draw, so the target holds that function applied N times.
//! The fetch reads the attachment's texture at the fragment's own pixel: through the attachment
//! feedback loop, one by-region barrier inside the rendering before each fetching draw after the
//! first, the rendering not ended; on a device without it, in place through the attachment's
//! input attachment, one in-pass barrier before each, where the image takes the input attachment
//! usage; or through the image's shadow, one copy before each, the rendering ended and begun
//! again around it. Every form is counted.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::floor::{DriverBug, ATTACHMENT_READ_EXTENSIONS};
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{
        each_device, each_device_and_without, each_device_with, within, Without,
    };
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, put, read, readable, state, texels_of, Buffers, SIDE,
    };
    use crate::tests::indirect::on_device::{commands, each_form, ok};
    use crate::tests::skips::skipped;
    use crate::tests::surface::on_device::{exports_for, OPAQUE};
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, ClearColor, CommandQueue, Device, DeviceOptions, DrawKind, Error,
        ExportHandle, FunctionDescriptor, Gap, IndexClass, IndirectCommandBufferDescriptor,
        IndirectCommandType, Instance, Library, LoadAction, MemoryClass, PixelFormat, PlaneSpec,
        PrimitiveType, Refusal, Region, RenderPassDescriptor, RenderPipelineDescriptor,
        StageSource, SurfaceForm, SurfaceSpec, Texture, TextureDescriptor, TexturePlace,
        TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::engine_dir;

    /// The draw counts of the passes, each over a target of its own.
    const DRAWS: [u32; 2] = [1, 4];

    /// The handles a surface plane is made over, where the device exports them.
    #[cfg(unix)]
    const HANDLES: [ExportHandle; 2] = [OPAQUE, ExportHandle::DmaBuf];
    #[cfg(not(unix))]
    const HANDLES: [ExportHandle; 1] = [OPAQUE];

    /// `colored_vertex` with `fragment` of the owned fixture `engine/<fixture>.ll`, into one colour
    /// attachment of `format`.
    pub(crate) fn fetching(
        fixture: &str,
        fragment: &str,
        format: PixelFormat,
    ) -> RenderPipelineDescriptor {
        let vertex: Library = examples();
        let engine = library(&engine_dir().join(format!("{fixture}.ll")));
        let mut d = descriptor(&vertex, "colored_fragment", format);
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            (engine.function(fragment)).expect("the function"),
        )));
        d
    }

    /// What a pass of draws changed: barriers, draws through the loop, copies into shadows and
    /// their bytes, barriers inside the rendering, and renderings ended and begun again.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Counted {
        barriers: u64,
        loop_reads: u64,
        in_place_reads: u64,
        copies: u64,
        copy_bytes: u64,
        in_pass_barriers: u64,
        interrupts: u64,
    }

    /// How a fetching draw reads its attachment.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Form {
        /// Through the attachment feedback loop.
        Loop,
        /// In place, through the attachment's input attachment.
        InPlace,
        /// The same, by a pipeline whose fragments Vulkan orders after the colour writes of every
        /// earlier fragment at the pixel (`floor::Capabilities::raster_order`).
        Ordered,
        /// In place, through coherent `VK_EXT_shader_tile_image` reads.
        TileImage,
        /// Through a copy into the image's shadow.
        Copy,
    }

    impl Form {
        fn name(self) -> &'static str {
            match self {
                Form::Loop => "the feedback loop",
                Form::InPlace => "the input attachment, in place",
                Form::Ordered => "the input attachment, in place and ordered",
                Form::TileImage => "shader tile image, in place",
                Form::Copy => "copies into the shadow",
            }
        }
    }

    /// The form of a fetch of a target whose image takes the feedback usage (`looped`), or, on a
    /// device without the loop, the input attachment usage, where the read may go in place
    /// (`inputs`).
    fn form(device: &Device, looped: bool, inputs: bool) -> Form {
        match (
            device.core().capabilities.tile_image_color_read,
            looped,
            inputs,
        ) {
            (true, _, true) => Form::TileImage,
            (_, true, _) => Form::Loop,
            (_, false, true) if device.core().capabilities.raster_order => Form::Ordered,
            (_, false, true) => Form::InPlace,
            (_, false, false) => Form::Copy,
        }
    }

    /// Whether a fetch of `color` on `device` reads in place where the function's read may:
    /// through coherent tile-image reads on a feedback-loop device, or through input attachments
    /// on a device without the feedback loop.
    fn inputs(device: &Device, color: &Texture) -> bool {
        device.core().capabilities.tile_image_color_read
            || (!device.core().capabilities.feedback_loop && color.takes_input())
    }

    /// A pass over `color`, cleared to `clear`, of `draws` draws of the triangle over the whole
    /// target through `state`: its result, and what it counted. The new target's move home is
    /// recorded first, in a submission of its own.
    fn pass_of(
        at: (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        color: &Texture,
        clear: ClearColor,
        draws: u32,
    ) -> (Result<(), Error>, Counted) {
        pass_at(at, state, (color, [0, 0]), clear, draws, 1)
    }

    /// [`pass_of`] over `color` from its slice `place[0]`, the pass's
    /// `render_target_array_length` `place[1]`, with `instances` overlapping triangles per draw.
    fn pass_at(
        at: (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        place: (&Texture, [u32; 2]),
        clear: ClearColor,
        draws: u32,
        instances: u32,
    ) -> (Result<(), Error>, Counted) {
        pass_with_red(at, state, place, clear, draws, instances, &[0.0])
    }

    /// All three vertices have the same red value, one for the pass or one per draw.
    fn pass_with_red(
        at: (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        place: (&Texture, [u32; 2]),
        clear: ClearColor,
        draws: u32,
        instances: u32,
        red: &[f32],
    ) -> (Result<(), Error>, Counted) {
        let colors: Vec<_> = red.iter().map(|&x| [x, 0.0, 0.0, 0.0]).collect();
        pass_with_colors(at, state, place, clear, draws, instances, &colors)
    }

    /// All three vertices have the same RGBA value, one for the pass or one per draw.
    fn pass_with_colors(
        (name, device, queue): (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        (color, [slice, layers]): (&Texture, [u32; 2]),
        clear: ClearColor,
        draws: u32,
        instances: u32,
        rgba: &[[f32; 4]],
    ) -> (Result<(), Error>, Counted) {
        let mut buffers = Buffers::new(device);
        let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let positions = buffers.of(device, &floats(&whole));
        assert!(rgba.len() == 1 || rgba.len() == draws as usize);
        let values: Vec<_> = rgba.iter().flat_map(|&c| [c; 3]).collect();
        let colors = buffers.of(device, &floats(values.as_flattened()));
        let upload = queue.command_buffer().expect("a command buffer");
        (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
        ran(name, &upload);
        let counters = device.counters();
        settled(device);
        let before = counters.metrics();
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(color.clone());
        c.slice = slice;
        c.load_action = LoadAction::Clear;
        c.clear_color = clear;
        d.render_target_array_length = layers;
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let set = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        set(encoder.set_vertex_buffer(Some(&positions), 0, 0));
        set(encoder.set_vertex_buffer(Some(&colors), 0, 1));
        set(encoder.set_render_pipeline_state(state));
        let mut drew = Ok(());
        for draw in 0..draws {
            if rgba.len() > 1 && draw != 0 {
                let offset = u64::from(draw) * size_of::<[[f32; 4]; 3]>() as u64;
                set(encoder.set_vertex_buffer_offset(offset, 1));
            }
            drew = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, instances, 0);
            if drew.is_err() {
                break;
            }
        }
        encoder.end_encoding();
        ran(name, &command_buffer);
        let after = counters.metrics();
        let counted = Counted {
            barriers: after.barriers - before.barriers,
            loop_reads: after.attachment_loop_reads - before.attachment_loop_reads,
            in_place_reads: after.attachment_in_place_reads - before.attachment_in_place_reads,
            copies: after.attachment_read_copies - before.attachment_read_copies,
            copy_bytes: after.attachment_read_copy_bytes - before.attachment_read_copy_bytes,
            in_pass_barriers: after.in_pass_barriers - before.in_pass_barriers,
            interrupts: after.rendering_interrupts - before.rendering_interrupts,
        };
        (drew, counted)
    }

    /// What a pass of `draws` fetching draws counts beyond a pass of one, in `form`, copies of
    /// `texel` bytes a texel, and the loop reads it counts itself.
    fn more(form: Form, draws: u32, texel: u64) -> (Counted, u64) {
        let later = u64::from(draws - 1);
        let bytes = u64::from(SIDE * SIDE) * texel;
        let none = Counted {
            barriers: 0,
            loop_reads: 0,
            in_place_reads: 0,
            copies: 0,
            copy_bytes: 0,
            in_pass_barriers: 0,
            interrupts: 0,
        };
        match form {
            // One by-region barrier inside the rendering before each fetching draw after the
            // first, which it does not end; every draw through the loop.
            Form::Loop => (
                Counted {
                    barriers: later,
                    loop_reads: later,
                    in_pass_barriers: later,
                    ..none
                },
                u64::from(draws),
            ),
            // One in-pass barrier before each fetching draw after the first; every draw in place.
            Form::InPlace => (
                Counted {
                    barriers: later,
                    in_place_reads: later,
                    in_pass_barriers: later,
                    ..none
                },
                0,
            ),
            // Reads Vulkan orders after every earlier fragment's colour writes need no barriers;
            // every draw in place.
            Form::Ordered | Form::TileImage => (
                Counted {
                    in_place_reads: later,
                    ..none
                },
                0,
            ),
            // One copy of the whole target before each, between two barriers of its own, the
            // rendering ended and begun again around it.
            Form::Copy => (
                Counted {
                    barriers: 2 * later,
                    copies: later,
                    copy_bytes: later * bytes,
                    interrupts: later,
                    ..none
                },
                0,
            ),
        }
    }

    /// The texels of `texture`, `texel` bytes each, through a blit into a Shared buffer: a
    /// surface plane's bytes, which the host reads no other way.
    fn blitted(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        texture: &Texture,
        texel: u64,
    ) -> Vec<u8> {
        let len = u64::from(SIDE * SIDE) * texel;
        let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
        let out = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(SIDE) * texel,
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [SIDE, SIDE, 1],
            &out,
            layout,
        ))
        .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, `len` bytes long, and no GPU work uses it.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) }.to_vec()
    }

    /// The `half` of `2^e`, a normal number: its exponent field alone.
    fn half_power(e: i32) -> u16 {
        ((e + 15) as u16) << 10
    }

    /// The difference of two passes' counts.
    fn less(a: Counted, b: Counted) -> Counted {
        Counted {
            barriers: a.barriers - b.barriers,
            loop_reads: a.loop_reads - b.loop_reads,
            in_place_reads: a.in_place_reads - b.in_place_reads,
            copies: a.copies - b.copies,
            copy_bytes: a.copy_bytes - b.copy_bytes,
            in_pass_barriers: a.in_pass_barriers - b.in_pass_barriers,
            interrupts: a.interrupts - b.interrupts,
        }
    }

    /// `exf_fetch_count` reads its `RGBA32Uint` attachment and writes `count * 3 + (1, 2, 3, 4)`:
    /// after N draws over a target cleared to `(0, 0, 0, 1)` every texel holds
    /// `c * 3^N + (k + 1)(3^N - 1) / 2` in channel `k`, exact only where each draw read what the
    /// one before it wrote. Through the loop, a pass of N draws records N - 1 barriers more than
    /// a pass of one, each by region inside the rendering, which none ends, and counts N draws
    /// through the loop; through the shadow, N - 1 copies of the target more, each between two
    /// barriers, the rendering ended and begun again around each.
    #[test]
    fn every_device_orders_each_fetching_draw_after_the_draws_before_it() {
        let d = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        );
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, DRAWS.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let looped = device.core().capabilities.feedback_loop;
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let mut counts = Vec::new();
            let mut reads = false;
            for (at, &draws) in DRAWS.iter().enumerate() {
                let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4096 + at as u32);
                reads = inputs(&device, &color);
                let (drew, counted) =
                    pass_of((name, &device, &queue), &state, &color, clear, draws);
                drew.unwrap_or_else(|error| panic!("{name}: {draws} draws: {error}"));
                let three = 3u32.pow(draws);
                let want: Vec<u8> = (0..SIDE * SIDE)
                    .flat_map(|_| {
                        [0u32, 0, 0, 1]
                            .into_iter()
                            .enumerate()
                            .map(move |(k, c)| c * three + (k as u32 + 1) * (three - 1) / 2)
                    })
                    .flat_map(u32::to_le_bytes)
                    .collect();
                assert_eq!(read(&color, 16), want, "{name}: {draws} draws, every texel");
                counts.push(counted);
            }
            let draws = DRAWS[1];
            let form = form(&device, looped, reads);
            let (want, loop_reads) = more(form, draws, 16);
            assert_eq!(
                less(counts[1], counts[0]),
                want,
                "{name}: {draws} draws against 1"
            );
            assert_eq!(
                counts[1].loop_reads, loop_reads,
                "{name}: {draws} draws through the loop"
            );
            println!(
                "{name}: {draws} fetching draws exact, {form:?}: {:?} against one draw's {:?}",
                counts[1], counts[0],
            );
        });
    }

    /// Whether `device`'s physical device lists `VK_EXT_rasterization_order_attachment_access` and
    /// reports its colour feature, read apart from the runtime's floor check: where it does and
    /// the device lacks the attachment feedback loop, the runtime orders an input attachment read
    /// within a draw (`floor::Capabilities::raster_order`).
    pub(crate) fn offers_raster_order(instance: &Instance, device: &Device) -> bool {
        use ash::vk;

        let physical = device.core().physical;
        // SAFETY: `physical` is a physical device of this instance.
        let extensions = unsafe {
            instance
                .vk()
                .enumerate_device_extension_properties(physical)
        }
        .expect("the device extensions");
        let extension = ash::ext::rasterization_order_attachment_access::NAME;
        if !(extensions.iter()).any(|p| p.extension_name_as_c_str() == Ok(extension)) {
            return false;
        }
        let mut order = vk::PhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT::default();
        let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut order);
        // SAFETY: the device lists the extension, and the structures live through the call.
        unsafe {
            instance
                .vk()
                .get_physical_device_features2(physical, &mut query)
        };
        order.rasterization_order_color_attachment_access == vk::TRUE
    }

    /// Each instance covers the whole target. No barrier separates the instances of a draw,
    /// so only the ordered input attachment lets every instance see the preceding one's write.
    /// In the view of a device without the attachment feedback loop's extensions
    /// (`DeviceOptions::without`), where the fetch reads in place through an input attachment:
    /// the runtime orders it within a draw on a device that offers raster order, and on no
    /// other ([`offers_raster_order`]). Lavapipe offers it, so under `m2v_cpu_icd` the test
    /// asserts that it runs; elsewhere a device without it, or whose target takes no input
    /// attachment usage, skips visibly.
    #[test]
    fn ordered_input_attachments_fetch_earlier_instances_of_the_same_draw() {
        let d = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        );
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, instance, device| {
            assert!(
                !device.core().capabilities.feedback_loop,
                "{name}: the view without the loop's extensions has the loop"
            );
            let offered = offers_raster_order(instance, &device);
            assert_eq!(
                device.core().capabilities.raster_order,
                offered,
                "{name}: raster order where the device offers it, and nowhere else"
            );
            #[cfg(m2v_cpu_icd)]
            assert!(offered, "{name}: lavapipe offers raster order");
            if !offered {
                skipped(name, "offers no raster order (VK_EXT_rasterization_order_attachment_access with its colour feature)");
                return;
            }
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let color = readable(&device, PixelFormat::RGBA32Uint, 1, 4096);
            if !color.takes_input() {
                skipped(name, "an RGBA32Uint target takes no input attachment usage");
                return;
            }
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            for (draws, instances) in [(1, 2), (1, 4), (2, 2), (1, 8)] {
                let (drew, counted) = pass_at(
                    (name, &device, &queue),
                    &state,
                    (&color, [0, 0]),
                    clear,
                    draws,
                    instances,
                );
                drew.unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(counted.in_place_reads, u64::from(draws), "{name}");
                assert_eq!(counted.copies, 0, "{name}");
                assert_eq!(
                    read(&color, 16),
                    counted_texels(draws * instances),
                    "{name}: {draws} draws of {instances} instances"
                );
                println!("{name}: {draws} draws of {instances} instances exact, {counted:?}");
            }
        });
    }

    /// An execution of indirect commands over a range a buffer holds fetches the colour as the draws
    /// before it left it, as the same commands over a range the CPU gives do, and as Metal orders a
    /// colour's read after every earlier fragment of the pass: a draw, an execution of one command
    /// and a draw, each a fetch of the whole target, count three. In the view of a device without
    /// the attachment feedback loop's extensions, over a target laid in a buffer whose image takes
    /// no input attachment usage (`Stands::linear_inputs_refused`), each fetch reads a copy of the
    /// colour, which the execution's own draw has to make again: the kernel that counts its
    /// commands runs between the draw before it and it.
    #[test]
    fn an_execution_of_a_held_range_fetches_what_the_draw_before_it_drew() {
        let fragment = "exf_fetch_count";
        let mut d = fetching(fragment, fragment, PixelFormat::RGBA32Uint);
        d.support_indirect_command_buffers = true;
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            let mut one = IndirectCommandBufferDescriptor::new();
            one.command_types = IndirectCommandType::DRAW;
            one.inherit_pipeline_state = true;
            one.inherit_buffers = true;
            let Some(commands) = commands(name, &device, &one, 1) else {
                return;
            };
            let command = ok(name, commands.indirect_render_command(0));
            ok(
                name,
                command.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
            );
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&whole));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let range = buffers.of(&device, &[0, 1u32].map(u32::to_le_bytes).concat());
            let refused = &device.core().stands.linear_inputs_refused;
            refused.store(true, std::sync::atomic::Ordering::Relaxed);
            let Some(color) = laid(name, &device) else {
                return;
            };
            assert!(!color.takes_input(), "{name}: the input usage was refused");
            let queue = device.new_command_queue(4).expect("a queue");
            let counted = |held: bool| {
                let before = device.counters().metrics().attachment_read_copies;
                let mut p = RenderPassDescriptor::default();
                let c = &mut p.color_attachments[0];
                c.texture = Some(color.clone());
                c.load_action = LoadAction::Clear;
                c.clear_color = ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(name, command_buffer.render_command_encoder(&p));
                ok(name, e.set_vertex_buffer(Some(&positions), 0, 0));
                ok(name, e.set_vertex_buffer(Some(&colors), 0, 1));
                ok(name, e.set_render_pipeline_state(&state));
                ok(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                ok(
                    name,
                    match held {
                        true => e.execute_commands_in_buffer_with_range(&commands, &range, 0),
                        false => e.execute_commands_in_buffer(&commands, 0..1),
                    },
                );
                ok(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                e.end_encoding();
                ran(name, &command_buffer);
                let copies = device.counters().metrics().attachment_read_copies - before;
                assert!(copies > 0, "{name}: no fetch read a copy");
                read(&color, 16)
            };
            assert_eq!(counted(false), counted_texels(3), "{name}: the CPU's range");
            assert_eq!(counted(true), counted_texels(3), "{name}: a held range");
        });
    }

    /// An `RGBA32Uint` target laid in a Shared buffer, its index granted, or `None` (printed) on a
    /// device that renders none in place. On a device without the feedback loop whose linear images
    /// are refused the input attachment usage (`Stands::linear_inputs_refused`), a fetch of it reads a
    /// copy.
    fn laid(name: &str, device: &Device) -> Option<Texture> {
        let format = PixelFormat::RGBA32Uint;
        let answer = ok(name, device.minimum_linear_texture_alignment(format));
        let pitch = (u64::from(SIDE) * 16).next_multiple_of(answer.max(1));
        let (at, bytes) = (65_536, u64::from(SIDE) * pitch + 65_536);
        let block = ok(name, device.take_block(MemoryClass::Shared, at + bytes));
        let laid = ok(name, device.new_buffer(block.id, at, bytes, None));
        let mut t = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        t.storage_mode = crate::StorageMode::Shared;
        ok(name, device.grant_indices(IndexClass::Texture, 4096, 1));
        match laid.new_texture_in_place(&t, Some(4096), 0, pitch) {
            Err(Error::Refused(Refusal::TextureNotInPlace { .. })) => {
                skipped(name, "renders no RGBA32Uint texture in a buffer");
                None
            }
            color => Some(ok(name, color)),
        }
    }

    /// On a device without the feedback loop a content that fetches a colour has its fragment
    /// function lowered twice, to read an input attachment and without one, and its vertex function
    /// once for both forms (`RenderCompiled::bare`): under every fold and every kind of override a
    /// content is made for, the vertex function's lowering for the one form is that for the other,
    /// by its key, while the fragment function's are two.
    ///
    /// Then a content made at a draw for its bindings, `colored_vertex`'s buffers bound at a
    /// multiple of 4 below their alignment, counts four over a target of its own image, in place,
    /// and over one laid in a buffer whose image takes no input attachment usage, through copies,
    /// after three lowerings: the vertex function's and the fragment function's two.
    #[test]
    fn every_device_without_the_loop_lowers_one_vertex_function_for_both_forms() {
        use crate::kernel_map::{Aliases, Chroma, Kinds, MadeFor, SlotForm};
        use crate::render::{lowered_content, Fold};
        use crate::texture::AliasForm;
        use metal2vulkan::metal::format::ExtendedRange;

        let fragment = "exf_fetch_count";
        let format = PixelFormat::RGBA32Uint;
        let (d, sampling, storing) = (
            fetching(fragment, fragment, format),
            library(&engine_dir().join("var_reads.ll")),
            library(&engine_dir().join("fpv_srgb_draw_storage.ll")),
        );
        let behind = |library: &Library, vertex| {
            let mut d = d.clone();
            d.vertex = StageSource::Function(FunctionDescriptor::new(
                library.function(vertex).expect("the function"),
            ));
            d
        };
        let sampled = behind(&sampling, "var_probe_sample");
        let stored = behind(&storing, "fpv_srgb_vertex_write");
        let slot = |slots, planes| {
            MadeFor::of(Chroma {
                slots,
                planes,
                ..Chroma::default()
            })
        };
        let handles = |a, b, c, d| {
            MadeFor::of(Chroma {
                kinds: Kinds::of(a, b, c, d),
                ..Chroma::default()
            })
        };
        let mut alias = Aliases::default();
        alias.slots[0] = vec![SlotForm {
            slot: 0,
            alias: Some(AliasForm::Codes(ExtendedRange::Rg10X12)),
            swizzle: None,
        }];
        let plain = MadeFor::default();
        let words = MadeFor {
            words: 0b11,
            ..plain.clone()
        };
        let alias = MadeFor {
            aliases: alias,
            ..plain.clone()
        };
        let cases: [(&str, &RenderPipelineDescriptor, MadeFor); 10] = [
            ("its own", &d, plain.clone()),
            ("words", &d, words),
            ("its own, a texture", &sampled, plain),
            ("an alias", &stored, alias),
            ("4:2:2", &sampled, slot([1, 0], [0; 2])),
            ("two planes", &sampled, slot([0; 2], [1, 0])),
            ("pairs", &sampled, handles(true, false, false, false)),
            ("planes", &sampled, handles(false, true, false, false)),
            ("sRGB", &sampled, handles(false, false, true, false)),
            ("padded", &sampled, handles(false, false, false, true)),
        ];
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            let core = device.core();
            assert!(
                !core.capabilities.feedback_loop,
                "{name}: the view without the loop"
            );
            let key = |stage: &StageSource| match stage {
                StageSource::Compiled(function) => *function.key().digest(),
                other => panic!("{name}: a stage not lowered: {other:?}"),
            };
            for (what, d, bound) in &cases {
                for bits in 0..4u8 {
                    let fold = Fold::new(bits & 1 != 0, bits & 2 != 0, false);
                    let made_for = MadeFor {
                        fold,
                        ..bound.clone()
                    };
                    let [own, bare] = [true, false].map(|inputs| {
                        let (lowered, _) = lowered_content(core, d, &made_for, inputs)
                            .unwrap_or_else(|error| panic!("{name}: {what}, {fold:?}: {error}"));
                        let fragment = lowered.fragment.as_ref().expect("a fragment function");
                        (key(&lowered.vertex), key(fragment))
                    });
                    assert_eq!(
                        own.0, bare.0,
                        "{name}: {what}, {fold:?}: the vertex function"
                    );
                    assert_ne!(own.1, bare.1, "{name}: {what}, {fold:?}: the fragment's");
                }
            }

            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            // `values` `at` bytes into a buffer of their own.
            let mut placed = |at: usize, values: &[f32]| {
                let mut bytes = vec![0; at];
                bytes.extend(floats(values));
                buffers.of(&device, &bytes)
            };
            let positions = placed(20, &[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]);
            let colors = placed(24, &[0.0; 12]);
            let queue = device.new_command_queue(4).expect("a queue");
            // `laid` grants 4096.
            ok(name, device.grant_indices(IndexClass::Texture, 4097, 1));
            let own = readable(&device, format, 1, 4097);
            let refused = &core.stands.linear_inputs_refused;
            refused.store(true, std::sync::atomic::Ordering::Relaxed);
            let laid = laid(name, &device);
            let lowerings = || device.counters().metrics().translations;
            for (color, made) in std::iter::once((own, 3)).chain(laid.map(|laid| (laid, 0))) {
                let in_place = color.takes_input();
                assert!(
                    in_place || made == 0,
                    "{name}: an image of its own takes inputs"
                );
                let (start, before) = (lowerings(), device.counters().metrics());
                let mut p = RenderPassDescriptor::default();
                let c = &mut p.color_attachments[0];
                c.texture = Some(color.clone());
                c.load_action = LoadAction::Clear;
                c.clear_color = ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(name, command_buffer.render_command_encoder(&p));
                ok(name, e.set_vertex_buffer(Some(&positions), 20, 0));
                ok(name, e.set_vertex_buffer(Some(&colors), 24, 1));
                ok(name, e.set_render_pipeline_state(&state));
                for _ in 0..4 {
                    ok(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
                e.end_encoding();
                assert_eq!(lowerings() - start, made, "{name}: lowerings at the draws");
                ran(name, &command_buffer);
                let after = device.counters().metrics();
                let copies = after.attachment_read_copies - before.attachment_read_copies;
                let reads = after.attachment_in_place_reads - before.attachment_in_place_reads;
                assert_eq!(
                    (copies == 0, reads != 0),
                    (in_place, in_place),
                    "{name}: its form"
                );
                assert_eq!(read(&color, 16), counted_texels(4), "{name}: the texels");
                println!("fetch-vertex-once: {name}: in place {in_place}: {copies} copies, {reads} reads in place");
            }
        });
    }

    /// The draws of a pass of [`check_commands`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Drawing {
        /// So many direct draws.
        Direct(u32),
        /// One execution of so many commands, the range the CPU's.
        Execution(u32),
        /// One over the range a buffer holds: its first command and their count.
        Held([u32; 2]),
    }

    /// The commands of one execution of an indirect command buffer that fetch the colour are
    /// ordered as as many direct draws are: each covers the whole target and reads what the one
    /// before it wrote, so four count four, over the range the CPU gives and over one a buffer
    /// holds. On an image of its own, and on one laid in a buffer, which a device without the
    /// feedback loop fetches through a copy. An execution over the CPU's range records what orders
    /// the direct draws, and no more: the same barriers inside the rendering, copies and renderings
    /// ended; and where the device orders such a fetch itself (`floor::Capabilities::raster_order`,
    /// `floor::Capabilities::tile_image_color_read`) the commands stay one multi-draw.
    fn check_commands(name: &str, device: &Device, d: &RenderPipelineDescriptor) {
        const COMMANDS: u32 = 4;
        let mut one = IndirectCommandBufferDescriptor::new();
        one.command_types = IndirectCommandType::DRAW;
        one.inherit_pipeline_state = true;
        one.inherit_buffers = true;
        let Some(commands) = commands(name, device, &one, COMMANDS) else {
            return;
        };
        for at in 0..COMMANDS {
            let command = ok(name, commands.indirect_render_command(at));
            ok(
                name,
                command.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
            );
        }
        let state = state(name, device, d);
        let mut buffers = Buffers::new(device);
        let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let positions = buffers.of(device, &floats(&whole));
        let colors = buffers.of(device, &floats(&[0.0; 12]));
        let queue = device.new_command_queue(4).expect("a queue");
        // `laid` grants 4096.
        ok(name, device.grant_indices(IndexClass::Texture, 4097, 1));
        let own = readable(device, PixelFormat::RGBA32Uint, 1, 4097);
        let refused = &device.core().stands.linear_inputs_refused;
        refused.store(true, std::sync::atomic::Ordering::Relaxed);
        for color in [Some(own), laid(name, device)].into_iter().flatten() {
            let mut drew = |drawing: Drawing| {
                let range = match drawing {
                    Drawing::Held(range) => range,
                    _ => [0; 2],
                };
                let range = buffers.of(device, &range.map(u32::to_le_bytes).concat());
                let mut p = RenderPassDescriptor::default();
                let c = &mut p.color_attachments[0];
                c.texture = Some(color.clone());
                c.load_action = LoadAction::Clear;
                c.clear_color = ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
                settled(device);
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(name, command_buffer.render_command_encoder(&p));
                ok(name, e.set_vertex_buffer(Some(&positions), 0, 0));
                ok(name, e.set_vertex_buffer(Some(&colors), 0, 1));
                ok(name, e.set_render_pipeline_state(&state));
                match drawing {
                    Drawing::Direct(draws) => (0..draws).for_each(|_| {
                        ok(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    }),
                    Drawing::Execution(count) => {
                        ok(name, e.execute_commands_in_buffer(&commands, 0..count));
                    }
                    Drawing::Held(_) => ok(
                        name,
                        e.execute_commands_in_buffer_with_range(&commands, &range, 0),
                    ),
                }
                e.end_encoding();
                ran(name, &command_buffer);
                let after = device.counters().metrics();
                let ordering = [
                    after.in_pass_barriers - before.in_pass_barriers,
                    after.attachment_read_copies - before.attachment_read_copies,
                    after.rendering_interrupts - before.rendering_interrupts,
                ];
                let multi = after.indirect_record_draws - before.indirect_record_draws;
                (read(&color, 16), ordering, multi)
            };
            let form = form(device, color.looped(), inputs(device, &color));
            let (want, ordering, _) = drew(Drawing::Direct(COMMANDS));
            assert_eq!(want, counted_texels(COMMANDS), "{name}: {form:?}: direct");
            for (drawing, count) in [
                (Drawing::Execution(COMMANDS), COMMANDS),
                (Drawing::Execution(1), 1),
                (Drawing::Held([0, COMMANDS]), COMMANDS),
                (Drawing::Held([1, 2]), 2),
            ] {
                let (texels, ordered, multi) = drew(drawing);
                println!(
                    "{name}: {form:?}: {drawing:?}: barriers inside the rendering, copies, \
                     renderings ended {ordered:?}, multi-draws {multi}, exact {}",
                    texels == counted_texels(count)
                );
                assert_eq!(
                    texels,
                    counted_texels(count),
                    "{name}: {form:?}: {drawing:?}"
                );
                if drawing == Drawing::Execution(COMMANDS) {
                    assert_eq!(ordered, ordering, "{name}: {form:?}: what orders them");
                    if matches!(form, Form::Ordered | Form::TileImage) && multi != 0 {
                        assert_eq!(multi, 1, "{name}: {form:?}: one multi-draw");
                    }
                }
            }
        }
    }

    /// The state of [`check_commands`]: `exf_fetch_count`, which execution of commands takes.
    fn fetching_commands() -> RenderPipelineDescriptor {
        let fragment = "exf_fetch_count";
        let mut d = fetching(fragment, fragment, PixelFormat::RGBA32Uint);
        d.support_indirect_command_buffers = true;
        d
    }

    /// [`check_commands`] in each device's own form, and with its commands drawn from their records.
    #[test]
    fn every_device_orders_the_fetching_commands_of_an_execution() {
        let d = fetching_commands();
        each_form(|name, _, device| {
            check_commands(name, &device, &d);
        });
    }

    /// [`check_commands`] in the view of a device without the feedback loop's extensions.
    #[test]
    fn every_device_without_the_loop_orders_the_fetching_commands_of_an_execution() {
        let d = fetching_commands();
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            check_commands(name, &device, &d);
        });
    }

    /// [`check_commands`] in the view of a device with neither the feedback loop's extensions nor
    /// generated commands.
    #[test]
    fn every_device_without_the_loop_orders_the_fetching_commands_it_draws_from_records() {
        const WITHOUT: &[&std::ffi::CStr] = &[
            ATTACHMENT_READ_EXTENSIONS[0],
            ATTACHMENT_READ_EXTENSIONS[1],
            ATTACHMENT_READ_EXTENSIONS[2],
            crate::dgc::NAME,
        ];
        let d = fetching_commands();
        let options = || DeviceOptions {
            without: WITHOUT,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| check_commands(name, &device, &d));
    }

    /// Overlapping instances accumulate exactly, including terms too small to change
    /// a half at 1.0 and negative terms that take the final sum below zero.
    fn check_r32_add(name: &str, device: &Device, library: &Library, ordered: bool) {
        use metal2vulkan::metal::{BlendFactor, ColorWriteMask};
        let mut d = descriptor(library, "colored_fragment", PixelFormat::R32Float);
        let c = d.color_attachments[0].as_mut().unwrap();
        c.write_mask = ColorWriteMask::RED;
        c.blending_enabled = true;
        c.destination_rgb_blend_factor = BlendFactor::One;
        device.grant_indices(IndexClass::Texture, 4096, 1).unwrap();
        let color = readable(device, PixelFormat::R32Float, 1, 4096);
        #[cfg(m2v_cpu_icd)]
        assert!(
            !ordered || color.takes_input(),
            "{name}: lavapipe takes an R32Float input"
        );
        if ordered && !color.takes_input() {
            skipped(name, "R32Float takes no input attachment usage");
            return;
        }
        let state = state(name, device, &d);
        if ordered {
            let bare = state.inner.compiled.pipeline(
                ash::vk::PrimitiveTopology::TRIANGLE_LIST,
                crate::render::Raster::default(),
                false,
                false,
            );
            assert!(
                matches!(
                    bare,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::FetchedAttachment,
                    }))
                ),
                "{name}: no ordered input in a bare pass"
            );
        }
        let queue = device.new_command_queue(4).unwrap();
        let clear = ClearColor {
            red: 1.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };
        let small = 1.0f32 / 16384.0;
        // Eight cancelling pairs, one more small edge and the negative of the clear.
        let mut cancel = [small; 18];
        for pair in cancel[..16].as_chunks_mut::<2>().0 {
            pair[1] = -small;
        }
        cancel[17] = -1.0;
        for (draws, instances, red, expected) in [
            (1, 8, &[small][..], 1.0 + 8.0 * small),
            (2, 3, &[-0.25], -0.5),
            (18, 1, &cancel, small),
        ] {
            let (drew, counted) = pass_with_red(
                (name, device, &queue),
                &state,
                (&color, [0, 0]),
                clear,
                draws,
                instances,
                red,
            );
            drew.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                counted.in_place_reads,
                if ordered { u64::from(draws) } else { 0 },
                "{name}"
            );
            assert_eq!(counted.copies, 0, "{name}");
            assert_eq!(counted.interrupts, 0, "{name}");
            // The clear's alone: no fragment wrote it, so the pipeline's order does not reach it.
            assert_eq!(
                counted.in_pass_barriers,
                u64::from(ordered),
                "{name}: {draws} draws' barriers inside the rendering"
            );
            let bytes = read(&color, 4);
            assert_eq!(bytes.len(), (SIDE * SIDE * 4) as usize);
            assert!(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|pixel| *pixel == expected.to_le_bytes()),
                "{name}: {draws} draws of {instances} instances, expected {expected}"
            );
            println!("{name}: R32Float addition, ordered input {ordered}, {draws} × {instances} exact, {counted:?}");
        }
    }

    #[test]
    fn a_device_that_blends_r32_keeps_the_native_addition() {
        let library = examples();
        each_device(|name, _, device| {
            if !device.core().translator.profile().supports_format(
                metal2vulkan::vk::Format::R32_SFLOAT,
                metal2vulkan::device::FormatUsage::ColorAttachmentBlend,
            ) {
                skipped(name, "no native R32Float blending");
                return;
            }
            check_r32_add(name, &device, &library, false);
        });
    }

    /// Hide the feedback loop and 32-bit float native blending, keeping the
    /// device's rasterization order feature and its actual attachment formats.
    fn no_native_float_blend() -> DeviceOptions {
        use metal2vulkan::vk::{Format, FormatFeatureFlags2};
        DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            described: Some(|mut d| {
                for fmt in [
                    Format::R32_SFLOAT,
                    Format::R32G32_SFLOAT,
                    Format::R32G32B32A32_SFLOAT,
                ] {
                    if let Some(format) = d.formats.formats.get_mut(&fmt) {
                        format.optimal_tiling = format
                            .optimal_tiling
                            .difference(FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND);
                    }
                }
                d
            }),
            ..DeviceOptions::default()
        }
    }

    /// A blend the fragment function computes over its input attachment, in a 2D array target:
    /// each fragment reads the slice it renders, as Vulkan reads an input attachment at the
    /// fragment's own layer. `n` instances of one draw into a slice leave what they leave on a 2D
    /// texture, every texel, in a one-slice array of a layered pass, in slice 1 of two that a pass
    /// renders alone, and in both slices of one pass, whose vertex function sends three instances
    /// to slice 1 and one to slice 0. Each draw reads in place, and each state draws with its own
    /// content, a `BGR10_XR` one's, whose destination is a pushed fetch too, among them.
    #[test]
    fn ordered_inputs_blend_each_fragments_own_slice_of_a_2d_array() {
        use metal2vulkan::metal::{BlendFactor as F, ColorWriteMask as M, PrimitiveTopologyClass};
        let of = |stem: &str| library(&engine_dir().join(format!("{stem}.ll")));
        let (plain, layered, solid) = (
            of("cfb_rate_layers"),
            of("rt6_layered"),
            of("var_slot_reads"),
        );
        let options = no_native_float_blend;
        each_device_with(options, |name, _, device| {
            #[cfg(m2v_cpu_icd)]
            assert!(
                device.core().capabilities.raster_order,
                "{name}: lavapipe offers raster order"
            );
            if !device.core().capabilities.raster_order {
                skipped(name, "no rasterization-order colour attachment reads");
                return;
            }
            device.grant_indices(IndexClass::Texture, 4096, 64).unwrap();
            let mut indices = 4096..;
            let queue = device.new_command_queue(4).unwrap();
            let counters = device.counters();
            for (format, unit, source) in [
                (PixelFormat::R32Float, 4, F::One),
                (PixelFormat::RG32Float, 8, F::One),
                (PixelFormat::RGBA32Float, 16, F::One),
                (PixelFormat::BGR10XR, 4, F::DestinationColor),
            ] {
                let what = format!("{name}: {format:?}");
                let made = |vertex: &Library, entry: &str| {
                    let stage = |library: &Library, entry: &str| {
                        let function = library.function(entry).expect("the function");
                        StageSource::Function(FunctionDescriptor::new(function))
                    };
                    let mut d = RenderPipelineDescriptor::new(stage(vertex, entry));
                    d.fragment = Some(stage(&solid, "vsr_solid"));
                    d.input_primitive_topology = PrimitiveTopologyClass::Triangle;
                    let mut c = crate::ColorAttachmentDescriptor::new(format);
                    c.blending_enabled = true;
                    c.source_rgb_blend_factor = source;
                    c.destination_rgb_blend_factor = F::One;
                    c.write_mask = M::RED | M::GREEN | M::BLUE;
                    d.color_attachments[0] = Some(c);
                    state(name, &device, &d)
                };
                let mut target = |kind, slices| {
                    let mut t = TextureDescriptor::new(kind, format, SIDE, SIDE);
                    t.array_length = slices;
                    t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    t.storage_mode = crate::StorageMode::Shared;
                    let made = device.new_texture(&t, indices.next());
                    made.unwrap_or_else(|error| panic!("{what}: {error}"))
                };
                let texels = |color: &Texture, slice: u32| {
                    let row = u64::from(SIDE) * unit;
                    let whole = crate::Region {
                        origin: [0; 3],
                        size: [SIDE, SIDE, 1],
                    };
                    let mut bytes = vec![0; (row * u64::from(SIDE)) as usize];
                    (color.get_bytes(&mut bytes, row, row * u64::from(SIDE), whole, 0, slice))
                        .unwrap_or_else(|error| panic!("{what}: slice {slice}: {error}"));
                    bytes
                };
                let draw = |state: &crate::RenderPipelineState,
                            (color, slice, layers): (&Texture, u32, u32),
                            to: &[u32]| {
                    let mut d = RenderPassDescriptor::default();
                    let c = &mut d.color_attachments[0];
                    c.texture = Some(color.clone());
                    c.slice = slice;
                    c.load_action = LoadAction::Clear;
                    c.clear_color = ClearColor {
                        red: 0.5,
                        green: 0.25,
                        blue: 0.125,
                        alpha: 1.0,
                    };
                    d.render_target_array_length = layers;
                    let before = counters.metrics().attachment_in_place_reads;
                    let commands = queue.command_buffer().expect("a command buffer");
                    let mut e = commands.render_command_encoder(&d).expect("an encoder");
                    let layers: Vec<u8> = to.iter().flat_map(|l| l.to_le_bytes()).collect();
                    e.set_vertex_bytes(&layers, 0).expect("the layers");
                    e.set_fragment_bytes(&floats(&[0.25, 0.125, 0.5, 1.0]), 0)
                        .expect("the colour");
                    (e.set_render_pipeline_state(state))
                        .unwrap_or_else(|error| panic!("{what}: the state: {error}"));
                    (e.draw_primitives(PrimitiveType::Triangle, 0, 3, to.len() as u32, 0))
                        .unwrap_or_else(|error| panic!("{what}: the draw: {error}"));
                    e.end_encoding();
                    ran(name, &commands);
                    let reads = counters.metrics().attachment_in_place_reads - before;
                    assert_eq!(reads, 1, "{what}: the draw reads in place");
                };
                let takes = target(TextureType::Type2DArray, 2).takes_input();
                #[cfg(m2v_cpu_icd)]
                assert!(takes, "{what}: lavapipe takes such an input");
                if !takes {
                    skipped(
                        name,
                        format_args!("{format:?} takes no input attachment usage"),
                    );
                    continue;
                }
                let whole = made(&plain, "cfb_rl_full");
                let flat: Vec<Vec<u8>> = [1, 3]
                    .iter()
                    .map(|&n| {
                        let color = target(TextureType::Type2D, 1);
                        draw(&whole, (&color, 0, 0), &vec![0; n]);
                        texels(&color, 0)
                    })
                    .collect();
                assert_ne!(flat[0], flat[1], "{what}: one instance and three");
                let lowered = counters.metrics().translations;
                let one = target(TextureType::Type2DArray, 1);
                draw(&whole, (&one, 0, 1), &[0; 3]);
                let own = counters.metrics().translations - lowered;
                assert!(texels(&one, 0) == flat[1], "{what}: one slice, layered");
                assert_eq!(own, 0, "{what}: lowerings for the layered pass");
                let two = target(TextureType::Type2DArray, 2);
                draw(&whole, (&two, 1, 0), &[0; 3]);
                assert!(texels(&two, 1) == flat[1], "{what}: slice 1 of two alone");
                let two = target(TextureType::Type2DArray, 2);
                let sent = made(&layered, "rt6_layered_vertex");
                if device.core().has_bug(DriverBug::LayeredInputReads) {
                    // The driver reads layer 0 for both, so such a pass has no inputs to blend over.
                    let mut d = RenderPassDescriptor::default();
                    d.color_attachments[0].texture = Some(two.clone());
                    d.render_target_array_length = 2;
                    let commands = queue.command_buffer().expect("a command buffer");
                    let mut e = commands.render_command_encoder(&d).expect("an encoder");
                    let set = e.set_render_pipeline_state(&sent);
                    e.end_encoding();
                    let error = set.expect_err("a blend over an input the pass has not");
                    println!("{what}: both slices of one pass refused: {error}");
                    continue;
                }
                draw(&sent, (&two, 0, 2), &[1, 1, 0, 1]);
                assert!(texels(&two, 0) == flat[0], "{what}: slice 0 of both");
                assert!(texels(&two, 1) == flat[1], "{what}: slice 1 of both");
                println!("{what}: a blend over the ordered input reads its own slice");
            }
        });
    }

    /// The shader's blend for a 32-bit float target a device cannot blend natively
    /// ([`no_native_float_blend`]), over an input attachment read in raster order. No lab GPU
    /// offers that order, and lavapipe does, so the test runs under `m2v_cpu_icd`, asserts that it
    /// does, and skips visibly elsewhere.
    #[test]
    fn ordered_inputs_accumulate_r32_when_its_format_cannot_blend() {
        use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
        let library = examples();
        let options = no_native_float_blend;
        each_device_with(options, |name, _, device| {
            assert!(!device.core().capabilities.feedback_loop, "{name}");
            #[cfg(m2v_cpu_icd)]
            assert!(
                device.core().capabilities.raster_order,
                "{name}: lavapipe offers raster order"
            );
            if !device.core().capabilities.raster_order {
                skipped(name, "no rasterization-order colour attachment reads");
                return;
            }
            check_r32_add(name, &device, &library, true);

            let queue = device.new_command_queue(4).unwrap();
            device.grant_indices(IndexClass::Texture, 4097, 2).unwrap();

            // RG32Float premultiplied over (`One + OneMinusSourceAlpha`, `Add`), 2 draws x 2 instances.
            let rg = readable(&device, PixelFormat::RG32Float, 1, 4097);
            #[cfg(m2v_cpu_icd)]
            assert!(
                rg.takes_input(),
                "{name}: lavapipe takes an RG32Float input"
            );
            if rg.takes_input() {
                let mut d = descriptor(&library, "colored_fragment", PixelFormat::RG32Float);
                let c = d.color_attachments[0].as_mut().unwrap();
                c.write_mask = M::ALL;
                c.blending_enabled = true;
                c.source_rgb_blend_factor = F::One;
                c.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                let st = state(name, &device, &d);
                let clear = ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
                let (drew, counted) = pass_with_colors(
                    (name, &device, &queue),
                    &st,
                    (&rg, [0, 0]),
                    clear,
                    2,
                    2,
                    &[[0.5, 0.25, 0.0, 0.5]],
                );
                drew.unwrap_or_else(|e| panic!("{name} RG32Float: {e}"));
                assert_eq!(counted.in_place_reads, 2, "{name} RG32Float");
                assert_eq!(counted.copies, 0, "{name} RG32Float");
                assert_eq!(counted.interrupts, 0, "{name} RG32Float");
                let bytes = read(&rg, 8);
                let want = [0.9375f32.to_le_bytes(), 0.46875f32.to_le_bytes()].concat();
                assert!(
                    bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .all(|px| px.as_slice() == want.as_slice()),
                    "{name}: RG32Float One + OneMinusSourceAlpha exact"
                );
                println!("{name}: RG32Float shader blend exact, {counted:?}");
            } else {
                skipped(name, "RG32Float takes no input attachment usage");
            }

            // RGBA32Float source-over (`SourceAlpha + OneMinusSourceAlpha` RGB, `One + OneMinusSourceAlpha` A)
            // and `Max` blend op.
            let rgba = readable(&device, PixelFormat::RGBA32Float, 1, 4098);
            #[cfg(m2v_cpu_icd)]
            assert!(
                rgba.takes_input(),
                "{name}: lavapipe takes an RGBA32Float input"
            );
            if rgba.takes_input() {
                let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA32Float);
                let c = d.color_attachments[0].as_mut().unwrap();
                c.write_mask = M::ALL;
                c.blending_enabled = true;
                c.source_rgb_blend_factor = F::SourceAlpha;
                c.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                c.source_alpha_blend_factor = F::One;
                c.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
                let st = state(name, &device, &d);
                let clear = ClearColor {
                    red: 1.0,
                    green: 0.0,
                    blue: 0.5,
                    alpha: 0.5,
                };
                let (drew, counted) = pass_with_colors(
                    (name, &device, &queue),
                    &st,
                    (&rgba, [0, 0]),
                    clear,
                    2,
                    1,
                    &[[0.0, 1.0, 0.5, 0.5]],
                );
                drew.unwrap_or_else(|e| panic!("{name} RGBA32Float over: {e}"));
                assert_eq!(counted.in_place_reads, 2, "{name} RGBA32Float over");
                assert_eq!(counted.copies, 0, "{name} RGBA32Float over");
                let bytes = read(&rgba, 16);
                let want: Vec<u8> = [0.25f32, 0.75, 0.5, 0.875]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                assert!(
                    bytes
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .all(|px| px.as_slice() == want.as_slice()),
                    "{name}: RGBA32Float source-over exact"
                );

                let c = d.color_attachments[0].as_mut().unwrap();
                c.rgb_blend_operation = O::Max;
                c.alpha_blend_operation = O::Max;
                let st_max = state(name, &device, &d);
                let clear_max = ClearColor {
                    red: 0.25,
                    green: 0.75,
                    blue: -1.0,
                    alpha: 0.5,
                };
                let (drew, counted) = pass_with_colors(
                    (name, &device, &queue),
                    &st_max,
                    (&rgba, [0, 0]),
                    clear_max,
                    1,
                    1,
                    &[[0.5, 0.25, -0.5, 0.75]],
                );
                drew.unwrap_or_else(|e| panic!("{name} RGBA32Float max: {e}"));
                assert_eq!(counted.in_place_reads, 1, "{name} RGBA32Float max");
                let bytes = read(&rgba, 16);
                let want_max: Vec<u8> = [0.5f32, 0.75, -0.5, 0.75]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                assert!(
                    bytes
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .all(|px| px.as_slice() == want_max.as_slice()),
                    "{name}: RGBA32Float Max exact"
                );
                println!("{name}: RGBA32Float shader blend + Max exact, {counted:?}");
            } else {
                skipped(name, "RGBA32Float takes no input attachment usage");
            }
        });
    }

    /// The texels `exf_fetch_count` leaves after `draws` draws over a target cleared to
    /// `(0, 0, 0, 1)`: `c * 3^N + (k + 1)(3^N - 1) / 2` in channel `k`, every texel.
    fn counted_texels(draws: u32) -> Vec<u8> {
        let three = 3u32.pow(draws);
        (0..SIDE * SIDE)
            .flat_map(|_| {
                [0u32, 0, 0, 1]
                    .into_iter()
                    .enumerate()
                    .map(move |(k, c)| c * three + (k as u32 + 1) * (three - 1) / 2)
            })
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    /// A 2D array texture whose first slice the pass renders, one layer, is fetched as a 2D
    /// texture is: `exf_fetch_count` over N draws, exact, in place, through the feedback loop or
    /// the image's shadow, counted as on a 2D texture, into a one-slice array of a layered pass
    /// (`render_target_array_length` 1), and into slice 0 of a two-slice array in a pass of one
    /// layer, whose slice 1 keeps its bytes. A read in place is at the fragment's own layer, so
    /// the state's own content draws there, in slice 1 alone too. Any other
    /// such pass draws through a content of the state's
    /// whose fragment function fetches an arrayed element (`LoweringInputs::arrayed_fetches`),
    /// lowered at the first such pass's `set_render_pipeline_state` and kept in the device's
    /// bounded map of contents: lowered once over the passes, the map at a cap of 1 holding 1. A
    /// pass that renders both slices reads the one each draw renders, through a copy where the
    /// driver's row says an input is read at layer 0 (`DriverBug::LayeredInputReads`). One that
    /// renders slice 1 alone reads it in place or through the feedback loop, by a view of its own,
    /// and through a shadow is `Gap::Draw { FetchedAttachment }`. Every device runs it again without
    /// the feedback loop, in place, or through the shadow, one copy of each layer the pass renders.
    #[test]
    fn every_device_fetches_the_first_slice_of_a_2d_array_rendering_one_layer() {
        let d = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        );
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 8))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            device.core().kernels.set_cap(1);
            let counters = device.counters();
            let lowered = || counters.metrics().translations;
            let entries = || counters.gauges().kernel_entries;
            let state = state(name, &device, &d);
            assert_eq!(entries(), 1, "{name}: the state's content");
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let mut indices = 4096..;
            let mut array = |slices: u32| {
                let mut t = TextureDescriptor::new(
                    TextureType::Type2DArray,
                    PixelFormat::RGBA32Uint,
                    SIDE,
                    SIDE,
                );
                t.array_length = slices;
                t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                t.storage_mode = crate::StorageMode::Shared;
                (device.new_texture(&t, indices.next()))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let refused = |drew: &Result<(), Error>| {
                matches!(
                    drew,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::FetchedAttachment
                    }))
                )
            };
            let start = lowered();
            let mut counts = Vec::new();
            let mut lowerings = Vec::new();
            let (mut looped, mut in_place) = (false, false);
            for &draws in &DRAWS {
                let color = array(1);
                (looped, in_place) = (color.looped(), inputs(&device, &color));
                let (drew, counted) = pass_at(
                    (name, &device, &queue),
                    &state,
                    (&color, [0, 1]),
                    clear,
                    draws,
                    1,
                );
                drew.unwrap_or_else(|error| {
                    panic!("{name}: one slice, layered, {draws} draws: {error}")
                });
                assert_eq!(
                    read(&color, 16),
                    counted_texels(draws),
                    "{name}: one slice, layered, {draws} draws, every texel"
                );
                counts.push(counted);
                lowerings.push(lowered() - start);
            }
            assert_eq!(
                lowerings[0] > 0,
                !in_place,
                "{name}: the arrayed content lowered at its first pass, in place none"
            );
            assert_eq!(
                lowerings[1], lowerings[0],
                "{name}: the arrayed content kept for the second pass"
            );
            assert_eq!(entries(), 1, "{name}: the map holds its cap");
            let draws = DRAWS[1];
            let form = form(&device, looped, in_place);
            let (want, loop_reads) = more(form, draws, 16);
            assert_eq!(
                less(counts[1], counts[0]),
                want,
                "{name}: {draws} draws against 1"
            );
            assert_eq!(
                counts[1].loop_reads, loop_reads,
                "{name}: {draws} draws through the loop"
            );

            // Slice 0 of two in a pass of one layer; slice 1 keeps the bytes written to it.
            let two = array(2);
            let kept: Vec<u8> = (0..SIDE * SIDE * 16).map(|at| at as u8).collect();
            put(&two, 0, 1, &kept);
            let (drew, _) = pass_at(
                (name, &device, &queue),
                &state,
                (&two, [0, 0]),
                clear,
                draws,
                1,
            );
            drew.unwrap_or_else(|error| panic!("{name}: slice 0 of two: {error}"));
            assert_eq!(
                read(&two, 16),
                counted_texels(draws),
                "{name}: slice 0 of two, {draws} draws, every texel"
            );
            let second = texels_of(&two, 0, 1, kept.len());
            assert_eq!(second, kept, "{name}: slice 1 of two keeps its bytes");
            assert_eq!(
                lowered() - start,
                lowerings[0],
                "{name}: no lowering past the first"
            );

            // Both slices of two: the vertex function names no layer, so every draw renders and
            // reads slice 0, and slice 1 holds the pass's clear.
            let two = array(2);
            let at = (name, &device, &queue);
            let (drew, counted) = pass_at(at, &state, (&two, [0, 2]), clear, draws, 1);
            drew.unwrap_or_else(|error| panic!("{name}: both slices of two: {error}"));
            let slices = if looped { 1 } else { 2 };
            // A driver of the layered input reads row reads such a pass through copies.
            let layer_zero = device.core().has_bug(DriverBug::LayeredInputReads);
            let one = match form {
                Form::InPlace | Form::Ordered if layer_zero => more(Form::Copy, draws, 16).0,
                _ => counts[1],
            };
            assert_eq!(
                (counted.in_pass_barriers, counted.interrupts, counted.copies),
                (one.in_pass_barriers, one.interrupts, one.copies * slices),
                "{name}: both slices of two, {draws} draws order as in a pass of one layer"
            );
            assert_eq!(
                read(&two, 16),
                counted_texels(draws),
                "{name}: both slices of two, {draws} draws, slice 0"
            );
            assert_eq!(
                texels_of(&two, 0, 1, kept.len()),
                counted_texels(0),
                "{name}: both slices of two, slice 1 as cleared"
            );

            // Slice 1 alone: in place as slice 0 is, through the loop by a view of its own, else
            // refused.
            let exact = in_place || looped;
            let two = array(2);
            let (drew, _) = pass_at(at, &state, (&two, [1, 0]), clear, draws, 1);
            if exact {
                drew.unwrap_or_else(|error| panic!("{name}: slice 1 of two: {error}"));
                assert_eq!(
                    texels_of(&two, 0, 1, kept.len()),
                    counted_texels(draws),
                    "{name}: slice 1 of two alone"
                );
            } else {
                assert!(refused(&drew), "{name}: slice 1 of two: {drew:?}");
            }
            println!(
                "fetch-array: {name}: {draws} fetching draws into a one-slice array exact through \
                 {}: {:?} against one draw's {:?}; slice 0 of two exact, slice 1 kept; both \
                 slices exact; slice 1 alone {}; {} lowerings for the arrayed content, once",
                form.name(),
                counts[1],
                counts[0],
                if exact { "exact" } else { "refused" },
                lowerings[0],
            );
        });
    }

    /// The parts a pass renders past its texture's first level and slice, and of a cube: the type,
    /// the levels and slices of the texture, then the level, the first slice and the pass's length.
    const PARTS: [(&str, TextureType, [u32; 2], [u32; 3]); 6] = [
        ("level 1", TextureType::Type2D, [2, 1], [1, 0, 0]),
        (
            "level 1 of slice 1",
            TextureType::Type2DArray,
            [2, 2],
            [1, 1, 0],
        ),
        (
            "slices 1 and 2 of four",
            TextureType::Type2DArray,
            [1, 4],
            [0, 1, 2],
        ),
        ("a cube's first face", TextureType::Cube, [1, 1], [0, 0, 0]),
        ("a cube's last face", TextureType::Cube, [1, 1], [0, 5, 0]),
        (
            "faces 2 and 3 of a cube",
            TextureType::Cube,
            [1, 1],
            [0, 2, 2],
        ),
    ];

    /// A pass of `draws` draws of `state` into `part` of a new texture at `index`, which the level it
    /// renders is [`SIDE`] texels a side of: what the last draw answered, and the texture.
    fn pass_into_part(
        (name, device, queue): (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        (ty, [levels, slices], [level, slice, layers]): (TextureType, [u32; 2], [u32; 3]),
        (index, draws): (u32, u32),
    ) -> (Result<(), Error>, Texture) {
        let side = SIDE << level;
        let mut t = TextureDescriptor::new(ty, PixelFormat::RGBA32Uint, side, side);
        (t.mipmap_level_count, t.array_length) = (levels, slices);
        pass_into(
            (name, device, queue),
            state,
            (&t, [level, slice, 0, layers]),
            (index, draws),
        )
    }

    /// [`pass_into_part`] into a render target of `made` at `index`: its level, slice and depth
    /// plane, and the pass's length.
    fn pass_into(
        (name, device, queue): (&str, &Device, &CommandQueue),
        state: &crate::RenderPipelineState,
        (made, [level, slice, plane, layers]): (&TextureDescriptor, [u32; 4]),
        (index, draws): (u32, u32),
    ) -> (Result<(), Error>, Texture) {
        let mut t = *made;
        t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        t.storage_mode = crate::StorageMode::Shared;
        let color =
            (device.new_texture(&t, Some(index))).unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut buffers = Buffers::new(device);
        let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let positions = buffers.of(device, &floats(&whole));
        let colors = buffers.of(device, &floats(&[0.0; 12]));
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(color.clone());
        (c.level, c.slice, c.depth_plane) = (level, slice, plane);
        c.load_action = LoadAction::Clear;
        c.clear_color = ClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };
        d.render_target_array_length = layers;
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let set = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        set(encoder.set_vertex_buffer(Some(&positions), 0, 0));
        set(encoder.set_vertex_buffer(Some(&colors), 0, 1));
        set(encoder.set_render_pipeline_state(state));
        let drew = (0..draws)
            .try_for_each(|_| encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        encoder.end_encoding();
        ran(name, &command_buffer);
        (drew, color)
    }

    /// A draw reads the part of its attachment the pass renders where that is another level or first
    /// slice than the texture's first, or a cube's faces ([`PARTS`]): `exf_fetch_count` over four
    /// draws, exact there, and the texture's other parts as made. In place it takes nothing;
    /// through the feedback loop each reads a view of its own in one element of set 1's fetch tail,
    /// given back with the texture; and through a shadow it is `Gap::Draw { FetchedAttachment }`.
    #[test]
    fn every_device_fetches_the_part_its_pass_renders() {
        let d = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        );
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, PARTS.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let free = || device.core().arrays.free_fetches();
            let draws = DRAWS[1];
            for (index, (what, ty, held, part)) in (4096..).zip(PARTS) {
                let label = format!("{name}: {what}");
                let before = free();
                let at = (label.as_str(), &device, &queue);
                let (drew, color) = pass_into_part(at, &state, (ty, held, part), (index, draws));
                let [level, slice, layers] = part;
                // A driver that reads an input of the layer before runs no pass of several with
                // its own inputs (`DriverBug::LayeredInputReads`).
                let layered = layers < 2
                    || device.core().capabilities.tile_image_color_read
                    || !device.core().has_bug(DriverBug::LayeredInputReads);
                let (in_place, looped) = (inputs(&device, &color) && layered, color.looped());
                let length = (SIDE * SIDE * 16) as usize;
                if in_place || looped {
                    drew.unwrap_or_else(|error| panic!("{label}: {error}"));
                    assert_eq!(
                        texels_of(&color, level, slice, length),
                        counted_texels(draws),
                        "{label}: every texel"
                    );
                    let faces = if ty == TextureType::Cube { 6 } else { held[1] };
                    for other in (0..faces).filter(|&other| other != slice) {
                        // The vertex function names no layer, so the pass's other layers hold its
                        // clear.
                        let cleared = (slice..slice + layers).contains(&other);
                        let want = match cleared {
                            true => counted_texels(0),
                            false => vec![0; length],
                        };
                        assert_eq!(
                            texels_of(&color, level, other, length),
                            want,
                            "{label}: slice {other}"
                        );
                    }
                } else {
                    let refused: Result<(), Error> = Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::FetchedAttachment,
                    }));
                    assert_eq!(
                        format!("{drew:?}"),
                        format!("{refused:?}"),
                        "{label}: through a shadow"
                    );
                }
                let taken = before - free();
                assert_eq!(
                    taken,
                    usize::from(looped && !in_place),
                    "{label}: elements of the fetch tail"
                );
                drop(color);
                within("the part's element given back", || free() == before);
                println!(
                    "fetch-part: {label}: {}",
                    match (in_place, looped) {
                        (true, _) => "exact in place",
                        (_, true) => "exact through the loop",
                        _ => "refused",
                    }
                );
            }
        });
    }

    /// With a fetch tail of one element, the second part a draw reads through the feedback loop
    /// while the first texture lives is `Gap::Draw { FetchedAttachment }`, and is read once it is
    /// gone.
    #[test]
    fn a_part_past_the_fetch_tail_is_refused_until_an_element_is_free() {
        let d = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        );
        let options = || DeviceOptions {
            without: crate::floor::TILE_IMAGE_EXTENSIONS,
            fetch_elements_cap: Some(1),
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            let core = device.core();
            if !core.capabilities.feedback_loop || core.arrays.fetch_elements == 0 {
                skipped(name, "no part read through the feedback loop");
                return;
            }
            (device.grant_indices(IndexClass::Texture, 4096, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let at = (name, &device, &queue);
            let (_, ty, held, part) = PARTS[0];
            let pass = |index| pass_into_part(at, &state, (ty, held, part), (index, 2));
            let (drew, first) = pass(4096);
            drew.unwrap_or_else(|error| panic!("{name}: the first: {error}"));
            let (drew, _second) = pass(4097);
            assert!(
                matches!(
                    drew,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::FetchedAttachment
                    }))
                ),
                "{name}: past the tail: {drew:?}"
            );
            drop(first);
            within("the only element given back", || {
                device.core().arrays.free_fetches() == 1
            });
            let (drew, third) = pass(4098);
            drew.unwrap_or_else(|error| panic!("{name}: the third: {error}"));
            assert_eq!(
                texels_of(&third, 1, 0, (SIDE * SIDE * 16) as usize),
                counted_texels(2),
                "{name}: every texel of the third"
            );
        });
    }

    /// A depth plane of a 3D texture is no input attachment, which Vulkan forbids
    /// (`VUID-VkDescriptorImageInfo-imageView-07795`): a fetch of one is `Gap::Draw {
    /// FetchedAttachment }` without the feedback loop. With it the function reads a 3D view of the
    /// level at the pass's first plane and the fragment's layer past it, and coherent tile images
    /// take no descriptor of the plane: exact both ways, of the first plane, of the second of level
    /// 1 and of planes 1 and 2 of four, the other planes as made or cleared.
    #[test]
    fn every_device_fetches_a_depth_plane_through_the_feedback_loop() {
        let d = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        );
        // The texture's depth and levels, then the level, the first plane and the pass's length.
        let planes = [
            ("plane 0 of two", [2, 1], [0, 0, 0]),
            ("plane 1 of two of level 1", [4, 2], [1, 1, 0]),
            ("planes 1 and 2 of four", [4, 1], [0, 1, 2]),
        ];
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, planes.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let draws = DRAWS[1];
            let core = device.core();
            let tiles = core.capabilities.tile_image_color_read;
            for (index, (what, [depth, levels], [level, plane, layers])) in (4096..).zip(planes) {
                let label = format!("{name}: {what}");
                let side = SIDE << level;
                let mut t = TextureDescriptor::new(
                    TextureType::Type3D,
                    PixelFormat::RGBA32Uint,
                    side,
                    side,
                );
                (t.depth, t.mipmap_level_count) = (depth, levels);
                let part = (&t, [level, 0, plane, layers]);
                let at = (label.as_str(), &device, &queue);
                let (drew, color) = pass_into(at, &state, part, (index, draws));
                let length = (SIDE * SIDE * 16) as usize;
                if !tiles && !color.looped() {
                    assert!(
                        matches!(
                            drew,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::FetchedAttachment
                            }))
                        ),
                        "{label}: {drew:?}"
                    );
                    println!("fetch-plane: {label}: refused");
                    continue;
                }
                drew.unwrap_or_else(|error| panic!("{label}: {error}"));
                let texels = planes_of(&color, level, [SIDE, SIDE, depth >> level], 16);
                for (at, texels) in (0..).zip(texels.chunks(length)) {
                    let want = match at {
                        at if at == plane => counted_texels(draws),
                        // The vertex function names no layer, so the pass's others hold its clear.
                        at if (plane..plane + layers).contains(&at) => counted_texels(0),
                        _ => vec![0; length],
                    };
                    assert_eq!(texels, want, "{label}: plane {at}");
                }
                println!(
                    "fetch-plane: {label}: exact {}",
                    if tiles {
                        "in place"
                    } else {
                        "through the loop"
                    }
                );
            }
        });
    }

    /// The bytes of every plane of `level` of the 3D texture `color`, `size` texels of `texel` bytes,
    /// packed.
    fn planes_of(color: &Texture, level: u32, size: [u32; 3], texel: u32) -> Vec<u8> {
        let row = u64::from(size[0] * texel);
        let image = row * u64::from(size[1]);
        let mut bytes = vec![0; (image * u64::from(size[2])) as usize];
        let region = Region {
            origin: [0; 3],
            size,
        };
        (color.get_bytes(&mut bytes, row, image, region, level, 0)).expect("get_bytes");
        bytes
    }

    /// A target over a Shared buffer laid in place, a linear image on the buffer's memory, is
    /// fetched as a texture of an image of its own is: `exf_fetch_count` over N draws, exact in the
    /// buffer at its pitch, through the feedback loop where its linear image took the feedback
    /// usage, in place where, on a device without the loop, it took the input attachment usage,
    /// else through its shadow, counted as on a texture of its own image. The `RGBA32Uint`
    /// target is `SIDE` a side, its rows the texels rounded up to the device's linear alignment
    /// answer; each device prints whether it lies in place and its form.
    #[test]
    fn every_device_fetches_a_target_over_a_buffer_in_place() {
        const AT: u64 = 65_536;
        let d = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        );
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, DRAWS.len() as u32))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA32Uint))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let row = u64::from(SIDE) * 16;
            let pitch = row.next_multiple_of(answer);
            let rows = u64::from(SIDE) * pitch;
            let mut counts = Vec::new();
            let (mut looped, mut in_place, mut reads) = (false, false, false);
            for (at, &draws) in DRAWS.iter().enumerate() {
                let block = (device.take_block(MemoryClass::Shared, AT + rows))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let buffer = (device.new_buffer(block.id, AT, rows, None))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut t = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA32Uint,
                    SIDE,
                    SIDE,
                );
                t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                t.storage_mode = crate::StorageMode::Shared;
                let color = (buffer.new_texture(&t, Some(4096 + at as u32), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (looped, in_place) = (color.looped(), color.copied_over().is_none());
                reads = inputs(&device, &color);
                let (drew, counted) =
                    pass_of((name, &device, &queue), &state, &color, clear, draws);
                drew.unwrap_or_else(|error| panic!("{name}: {draws} draws: {error}"));
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, `rows` bytes long, and no GPU work uses it.
                let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), rows as usize) };
                let texels: Vec<u8> = (bytes.chunks(pitch as usize))
                    .flat_map(|line| &line[..row as usize])
                    .copied()
                    .collect();
                assert_eq!(
                    texels,
                    counted_texels(draws),
                    "{name}: {draws} draws, every texel in the buffer"
                );
                counts.push(counted);
                drop((color, buffer));
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            let draws = DRAWS[1];
            let (want, loop_reads) = more(form(&device, looped, reads), draws, 16);
            assert_eq!(
                less(counts[1], counts[0]),
                want,
                "{name}: {draws} draws against 1"
            );
            assert_eq!(
                counts[1].loop_reads, loop_reads,
                "{name}: {draws} draws through the loop"
            );
            assert!(
                looped || !device.core().capabilities.feedback_loop || in_place,
                "{name}: an image of its own on a device with the loop reads through it"
            );
            println!(
                "fetch-over: {name}: {SIDE}x{SIDE} RGBA32Uint at pitch {pitch}, {}: {draws} \
                 fetching draws exact through {}: {:?} against one draw's {:?}",
                match in_place {
                    true => "in place",
                    false => "copied",
                },
                form(&device, looped, reads).name(),
                counts[1],
                counts[0],
            );
        });
    }

    /// A surface plane fetched as a texture of an image of its own is: for each handle the device
    /// exports and each format the compositor's fetches carry (`RGBA16Float`, `BGRA8Unorm` and
    /// `RGBA8Unorm`), a one-plane surface of a shader-read render target, whose image takes the
    /// feedback usage where the device has the loop and the handle's query offers it, or the input
    /// attachment usage where the device has no loop and the query offers that (printed with its
    /// form and pitch). On the `RGBA16Float` plane, `fetch_ordered` halves the colour
    /// under it in each of N draws over a target cleared to `(1, 0.5, 0.25, 1)`: every texel
    /// `2^-N` of it, exact in `half`, through the loop or the plane's shadow, counted as on a
    /// texture of its own image.
    #[test]
    fn every_device_fetches_a_surface_plane_through_the_loop_or_its_shadow() {
        let d = fetching("fragment_fetch", "fetch_ordered", PixelFormat::RGBA16Float);
        each_device(|name, _, device| {
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 1.0,
                green: 0.5,
                blue: 0.25,
                alpha: 1.0,
            };
            for handle in HANDLES {
                if !exports_for(name, &device, "a surface as", handle) {
                    continue;
                }
                for format in [
                    PixelFormat::RGBA16Float,
                    PixelFormat::BGRA8Unorm,
                    PixelFormat::RGBA8Unorm,
                ] {
                    let label = format!("{name}: {handle:?} {format:?}");
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
                    descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    let planes = [PlaneSpec {
                        descriptor,
                        index: Some(first),
                        rows_below: 0,
                    }];
                    let spec = SurfaceSpec {
                        handle,
                        pitch_multiple: 4,
                        start_multiple: 1,
                        planes: &planes,
                        modifiers: &[],
                    };
                    let (surface, export) = (device.new_exported_surface(&spec))
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    let plane = &surface.planes()[0];
                    // In place, the plane's image took the feedback usage where it reads through
                    // the loop; in the copy form the plane is a texture over a buffer.
                    let in_place = export.form == SurfaceForm::InPlace;
                    let looped = plane.looped();
                    let reads = inputs(&device, plane);
                    let readable = plane.attachment_reads() || reads;
                    println!(
                        "fetch-surface: {label}: form {:?}, pitch {}, the feedback usage in place \
                         {}, read through {}",
                        export.form,
                        export.planes[0].row_pitch,
                        in_place && looped,
                        match readable {
                            false => "nothing (refused)",
                            true => form(&device, looped, reads).name(),
                        },
                    );
                    if format != PixelFormat::RGBA16Float {
                        continue;
                    }
                    // Both counted passes draw into this one plane. Where it reads through its
                    // shadow, its first read makes the shadow, whose move home the next
                    // submission's upload records with barriers of its own: one uncounted pass
                    // first, so the counted ones differ only by their draws.
                    if readable {
                        let (drew, _) =
                            pass_of((label.as_str(), &device, &queue), &state, plane, clear, 1);
                        drew.unwrap_or_else(|error| panic!("{label}: the first pass: {error}"));
                    }
                    let mut counts = Vec::new();
                    for draws in DRAWS {
                        let (drew, counted) = pass_of(
                            (label.as_str(), &device, &queue),
                            &state,
                            plane,
                            clear,
                            draws,
                        );
                        if !readable {
                            assert!(
                                matches!(
                                    drew,
                                    Err(Error::Unsupported(Gap::Draw {
                                        kind: DrawKind::FetchedAttachment
                                    }))
                                ),
                                "{label}: a plane the draw cannot read through: {drew:?}"
                            );
                            break;
                        }
                        drew.unwrap_or_else(|error| panic!("{label}: {draws} draws: {error}"));
                        // The clear's channels are 2^0, 2^-1, 2^-2 and 2^0, each halved per draw.
                        let n = draws as i32;
                        let texel: Vec<u8> = [0, -1, -2, 0]
                            .into_iter()
                            .flat_map(|e| half_power(e - n).to_le_bytes())
                            .collect();
                        let want = texel.repeat((SIDE * SIDE) as usize);
                        assert_eq!(
                            blitted(&label, &device, &queue, plane, 8),
                            want,
                            "{label}: {draws} draws, every texel"
                        );
                        counts.push(counted);
                    }
                    if !readable {
                        continue;
                    }
                    let draws = DRAWS[1];
                    let (want, loop_reads) = more(form(&device, looped, reads), draws, 8);
                    assert_eq!(
                        less(counts[1], counts[0]),
                        want,
                        "{label}: {draws} draws against 1"
                    );
                    assert_eq!(
                        counts[1].loop_reads, loop_reads,
                        "{label}: through the loop"
                    );
                    println!(
                        "fetch-surface: {label}: {draws} fetching draws exact: {:?} against one \
                         draw's {:?}",
                        counts[1], counts[0],
                    );
                }
            }
        });
    }

    /// A dma-buf plane of the device's own DRM format modifiers (`SurfaceSpec::modifiers`) is
    /// fetched as a plane of none is: a one-plane `RGBA16Float` shader-read render target, the
    /// device's list for the format standing in for a compositor's (`DRM_FORMAT_MOD_LINEAR` left
    /// out where it lists another), printed with its form, the driver's modifier and how a draw
    /// reads it. `fetch_ordered` halves the colour under it in each of N draws over a target
    /// cleared to `(1, 0.5, 0.25, 1)`: every texel `2^-N` of it, exact in `half`, through the loop
    /// where the modifier's image took the feedback usage, counted as on a texture of its own
    /// image. A device that cannot make the plane in place leaves it the form it takes with no
    /// modifier, which the surface test above reads.
    #[cfg(unix)]
    #[test]
    fn every_device_fetches_a_modifier_plane_through_the_loop_or_its_shadow() {
        use crate::tests::surface_modifiers::on_device::{asked, listed, offers};
        let d = fetching("fragment_fetch", "fetch_ordered", PixelFormat::RGBA16Float);
        each_device(|name, _, device| {
            if !offers(&device) {
                skipped(name, "no dma-buf of a modifier");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 1.0,
                green: 0.5,
                blue: 0.25,
                alpha: 1.0,
            };
            let asked = asked(&listed(&device, ash::vk::Format::R16G16B16A16_SFLOAT));
            let mut descriptor =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA16Float, SIDE, SIDE);
            descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let planes = [PlaneSpec {
                descriptor,
                index: Some(first),
                rows_below: 0,
            }];
            let mut spec = SurfaceSpec::new(ExportHandle::DmaBuf, &planes);
            spec.modifiers = &asked;
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plane = &surface.planes()[0];
            let looped = plane.looped();
            let reads = inputs(&device, plane);
            let readable = plane.attachment_reads() || reads;
            println!(
                "fetch-modifier-plane: {name}: asked {} modifiers; form {:?}, modifier {:#018x}, \
                 the feedback usage {looped}, read through {}",
                asked.len(),
                export.form,
                export.modifier.expect("a dma-buf's modifier"),
                match readable {
                    false => "nothing (refused)",
                    true => form(&device, looped, reads).name(),
                },
            );
            let chosen = export.modifier.expect("a dma-buf's modifier");
            if export.form != SurfaceForm::InPlace || !asked.contains(&chosen) {
                skipped(name, "no plane of an asked modifier");
                return;
            }
            if readable {
                let (drew, _) = pass_of((name, &device, &queue), &state, plane, clear, 1);
                drew.unwrap_or_else(|error| panic!("{name}: the first pass: {error}"));
            }
            let mut counts = Vec::new();
            for draws in DRAWS {
                let (drew, counted) = pass_of((name, &device, &queue), &state, plane, clear, draws);
                if !readable {
                    assert!(
                        matches!(
                            drew,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::FetchedAttachment
                            }))
                        ),
                        "{name}: a plane the draw cannot read through: {drew:?}"
                    );
                    return;
                }
                drew.unwrap_or_else(|error| panic!("{name}: {draws} draws: {error}"));
                let n = draws as i32;
                let texel: Vec<u8> = [0, -1, -2, 0]
                    .into_iter()
                    .flat_map(|e| half_power(e - n).to_le_bytes())
                    .collect();
                let want = texel.repeat((SIDE * SIDE) as usize);
                assert_eq!(
                    blitted(name, &device, &queue, plane, 8),
                    want,
                    "{name}: {draws} draws, every texel"
                );
                counts.push(counted);
            }
            let draws = DRAWS[1];
            let (want, loop_reads) = more(form(&device, looped, reads), draws, 8);
            assert_eq!(
                less(counts[1], counts[0]),
                want,
                "{name}: {draws} draws against 1"
            );
            assert_eq!(counts[1].loop_reads, loop_reads, "{name}: through the loop");
            println!(
                "fetch-modifier-plane: {name}: {draws} fetching draws exact: {:?} against one \
                 draw's {:?}",
                counts[1], counts[0],
            );
        });
    }

    /// A target made for nothing but rendering (`RenderTarget` alone), for shader writes
    /// (`ShaderRead | ShaderWrite | RenderTarget`) or of an unknown usage is fetched as a
    /// shader-read target is: `exf_fetch_count` over N draws, exact, through the feedback loop
    /// where the device's image format query offers the feedback usage beside the image's other
    /// usages (printed), else through the image's shadow, counted as on a shader-read target. The
    /// image of the last two has a storage view where the device stores `RGBA32Uint` through a
    /// storage image without a format, its home general; the first's home is the attachment
    /// layout. A device whose query offers no such image refuses the first draw,
    /// `Gap::Draw { FetchedAttachment }`.
    #[test]
    fn every_device_fetches_a_target_of_every_usage() {
        use ash::vk;
        let d = fetching(
            "exf_fetch_count",
            "exf_fetch_count",
            PixelFormat::RGBA32Uint,
        );
        // Whether the image takes the storage usage.
        let usages = [
            ("rendering alone", TextureUsage::RENDER_TARGET, false),
            (
                "shader writes",
                TextureUsage::SHADER_READ
                    | TextureUsage::SHADER_WRITE
                    | TextureUsage::RENDER_TARGET,
                true,
            ),
            ("an unknown usage", TextureUsage::empty(), true),
        ];
        each_device(|name, _, device| {
            let count = (usages.len() * DRAWS.len()) as u32;
            (device.grant_indices(IndexClass::Texture, 4096, count))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let feedback = device.core().capabilities.feedback_loop;
            let state = state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let mut index = 4096;
            for (what, made, stored) in usages {
                let label = format!("{name}: {what}");
                // The feedback usage is the loop's extension's, so only a device with the loop is
                // asked it (`VUID-VkPhysicalDeviceImageFormatInfo2-usage-parameter`); the answer is
                // read only there.
                let mut usage = vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::COLOR_ATTACHMENT;
                if stored {
                    usage |= vk::ImageUsageFlags::STORAGE;
                }
                if feedback {
                    usage |= vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
                }
                let info = crate::facts::ImageQuery {
                    format: vk::Format::R32G32B32A32_UINT,
                    ty: vk::ImageType::TYPE_2D,
                    tiling: vk::ImageTiling::OPTIMAL,
                    usage,
                    flags: vk::ImageCreateFlags::empty(),
                    view_formats: Vec::new(),
                };
                let offered = device.core().image_format_properties(&info).is_some();
                println!(
                    "fetch-usage: {label}: feedback loop {feedback}; R32G32B32A32_UINT optimal 2D with \
                     usage {:#x}: {}",
                    usage.as_raw(),
                    if offered { "offered" } else { "refused" },
                );
                let mut counts = Vec::new();
                let (mut looped, mut reads) = (false, false);
                let mut readable = false;
                for &draws in &DRAWS {
                    let mut t = TextureDescriptor::new(
                        TextureType::Type2D,
                        PixelFormat::RGBA32Uint,
                        SIDE,
                        SIDE,
                    );
                    t.usage = made;
                    t.storage_mode = crate::StorageMode::Shared;
                    let color = (device.new_texture(&t, Some(index)))
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    assert_eq!(
                        color.object().has_storage_view(),
                        stored,
                        "{label}: whether the image has a storage view, its home general"
                    );
                    assert_eq!(color.gpu_resource_id().index, index, "{label}: its index");
                    index += 1;
                    looped = color.looped();
                    reads = inputs(&device, &color);
                    readable = color.attachment_reads() || reads;
                    if feedback && offered {
                        // Through the loop where the query offers the feedback usage beside the
                        // storage usage (an unknown usage's image also lists its view formats).
                        assert!(looped, "{label}: the image takes the feedback usage");
                    }
                    let (drew, counted) = pass_of(
                        (label.as_str(), &device, &queue),
                        &state,
                        &color,
                        clear,
                        draws,
                    );
                    if !readable {
                        assert!(
                            matches!(
                                drew,
                                Err(Error::Unsupported(Gap::Draw {
                                    kind: DrawKind::FetchedAttachment
                                }))
                            ),
                            "{label}: a target the draw cannot read through: {drew:?}"
                        );
                        break;
                    }
                    drew.unwrap_or_else(|error| panic!("{label}: {draws} draws: {error}"));
                    assert_eq!(
                        read(&color, 16),
                        counted_texels(draws),
                        "{label}: {draws} draws, every texel"
                    );
                    counts.push(counted);
                }
                if !readable {
                    println!("fetch-usage: {label}: the fetching draw refused");
                    continue;
                }
                let draws = DRAWS[1];
                let (want, loop_reads) = more(form(&device, looped, reads), draws, 16);
                assert_eq!(
                    less(counts[1], counts[0]),
                    want,
                    "{label}: {draws} draws against 1"
                );
                assert_eq!(
                    counts[1].loop_reads, loop_reads,
                    "{label}: {draws} draws through the loop"
                );
                println!(
                    "fetch-usage: {label}: {draws} fetching draws exact through {}: {:?} \
                     against one draw's {:?}",
                    form(&device, looped, reads).name(),
                    counts[1],
                    counts[0],
                );
            }
        });
    }

    /// `a8r_targets`' `a8r_fetch` reads its `A8Unorm` attachment at its own pixel and stores the
    /// colour it read in buffer 1: Metal's `(0, 0, 0, a)`, the attachment's alpha. The pass clears
    /// the attachment to alpha 51/255, `a8r_fill` writes alpha 204/255 over the lower left half
    /// (`a8r_half_vertex`, its edge through the texel centres of the diagonal), and the fetching
    /// draw covers the target: each texel below the diagonal reads alpha 204/255, each above it
    /// 51/255, one on it either, and red, green and blue 0. A device that holds the format's alpha
    /// in red (no `A8_UNORM` image) reads the attachment through the texture's element, whose view
    /// presents Metal's channels; the line names how the device holds the format.
    #[test]
    fn every_device_fetches_an_a8unorm_attachment_as_metals_alpha() {
        use crate::ColorAttachmentDescriptor;
        use metal2vulkan::metal::format as formats;
        let library = library(&engine_dir().join("a8r_targets.ll"));
        let function = |name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let pipeline = |vertex: &str, fragment: &str| {
            let mut d = RenderPipelineDescriptor::new(function(vertex));
            d.fragment = Some(function(fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::A8Unorm));
            d
        };
        let (fill, fetch) = (
            pipeline("a8r_half_vertex", "a8r_fill"),
            pipeline("a8r_vertex", "a8r_fetch"),
        );
        let (cleared, filled) = (51u32, 204u32);
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let held = formats::vk_format(
                PixelFormat::A8Unorm,
                &formats::texture_usages(PixelFormat::A8Unorm, usage),
                device.core().translator.profile(),
            )
            .map(|mapping| mapping.emulation);
            let (fill, fetch) = (state(name, &device, &fill), state(name, &device, &fetch));
            let queue = device.new_command_queue(4).expect("a queue");
            let color = readable(&device, PixelFormat::A8Unorm, 1, 4096);
            let mut buffers = Buffers::new(&device);
            let alpha = filled as f32 / 255.0;
            let fill_color = buffers.of(&device, &floats(&[0.0, 0.0, 0.0, alpha]));
            let fetch_color = buffers.of(&device, &floats(&[0.0; 4]));
            let texels = (SIDE * SIDE) as usize;
            let out = buffers.of(&device, &vec![0xab; 16 * texels]);
            let mut d = RenderPassDescriptor::default();
            let c = &mut d.color_attachments[0];
            c.texture = Some(color.clone());
            c.load_action = LoadAction::Clear;
            c.clear_color = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: f64::from(cleared) / 255.0,
            };
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let set = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            set(encoder.set_render_pipeline_state(&fill));
            set(encoder.set_fragment_buffer(Some(&fill_color), 0, 0));
            set(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            set(encoder.set_render_pipeline_state(&fetch));
            set(encoder.set_fragment_buffer(Some(&fetch_color), 0, 0));
            set(encoder.set_fragment_buffer(Some(&out), 0, 1));
            let drew = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
            encoder.end_encoding();
            ran(name, &command_buffer);
            drew.unwrap_or_else(|error| panic!("{name}: the fetching draw: {error}"));
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, `16 * texels` bytes long, and no GPU work uses it.
            let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 16 * texels) };
            let lanes: Vec<f32> = (bytes.as_chunks::<4>().0.iter())
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let near = |x: f32, code: u32| (x - code as f32 / 255.0).abs() <= 1.0 / 1024.0;
            for (n, texel) in lanes.as_chunks::<4>().0.iter().enumerate() {
                let (x, y) = (n as u32 % SIDE, n as u32 / SIDE);
                let codes: &[u32] = match x.cmp(&y) {
                    std::cmp::Ordering::Less => &[filled],
                    std::cmp::Ordering::Greater => &[cleared],
                    std::cmp::Ordering::Equal => &[cleared, filled],
                };
                assert!(
                    texel[..3] == [0.0; 3] && codes.iter().any(|&c| near(texel[3], c)),
                    "{name}: A8Unorm held as {held:?}: texel ({x}, {y}) read {texel:?}, \
                     where Metal reads (0, 0, 0, a) of alpha codes {codes:?} / 255"
                );
            }
            println!(
                "fetch-a8: {name}: A8Unorm held as {held:?}; every texel's fetch read Metal's \
                 (0, 0, 0, a)"
            );
        });
    }
}

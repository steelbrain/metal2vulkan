//! A draw that reads, through a texture, the colour target its own pass renders, an image of its
//! own: through the attachment feedback loop where the device has it, a read at the fragment's own
//! pixel ordered after earlier draws by a by-region barrier inside the rendering and any other by
//! the rendering ended and begun again; on a device without it, at the fragment's own pixel
//! through the target's input attachment, in place, where the texture is the target itself and
//! the pass is of the own inputs form (`crate::render_pass`), and through a copy into the image's
//! shadow where the read is not at the fragment's own pixel or the pass is of the no inputs form,
//! as a pass is where another of its colours takes no input attachment usage. Every form leaves
//! the texels Metal leaves.
//!
//! `examples/runtime_examples`' `own_pixel_fragment` reads its texture at the fragment's own pixel,
//! `first_texel_fragment` at the first texel, and `colored_fragment` writes the vertices' colour;
//! `own_pixel_tail/own_pixel_short`'s `ops_read_short` reads at the fragment's own pixel through
//! 16-bit coordinates.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::floor::DriverBug;
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{
        each_device, each_device_and_without, each_device_with, Without,
    };
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, put, read, readable, state, texels_of, two_slices,
        Buffers, BLUE, SIDE,
    };
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        ClearColor, ColorAttachmentDescriptor, Device, DeviceOptions, Error, FunctionDescriptor,
        IndexClass, LoadAction, MemoryClass, PassCut, PixelFormat, PrimitiveType, Region,
        RenderPassDescriptor, RenderPipelineDescriptor, StageSource, StorageMode, StoreAction,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::{BlendFactor, ColorWriteMask};
    use metal2vulkan_devtools::fixtures_dir;

    /// Whether a read in place on `device`, without the feedback loop, needs no barrier after the
    /// draws before it, whatever their pipelines (`floor::Capabilities::raster_order`, on a driver
    /// that keeps it).
    fn orders(device: &Device) -> bool {
        let core = device.core();
        core.capabilities.raster_order && !core.has_bug(DriverBug::RasterOrderWrites)
    }

    /// Runs `body`, told whether a read in place needs no barrier ([`orders`]), as `device`'s driver
    /// is and then, where that is so, under the driver-bug row
    /// `floor::DriverBug::RasterOrderWrites` (`Stands::driver_bugs`).
    fn under_both(device: &Device, mut body: impl FnMut(bool)) {
        let ordered = orders(device);
        body(ordered);
        if ordered {
            let rows = &device.core().stands.driver_bugs;
            crate::device::lock(rows).push(DriverBug::RasterOrderWrites);
            body(orders(device));
            crate::device::lock(rows).clear();
        }
    }

    /// Every texel at the pass's end: blue read through the texture, plus green.
    const READ_PLUS_GREEN: [u8; 4] = [0, 255, 255, 255];

    /// In a small pass a draw writes blue, then another reads the attachment at its own
    /// pixel and adds green. Move the scissor a pixel at a time. On an Adreno 840 the read
    /// in a single subpass can miss blue even with a by-region barrier before every read.
    /// Exercise the input attachment reads row on every device. A plain draw takes one
    /// subpass. The first read changes the rendering's form once, and the next 1,023 stay
    /// in the same rendering. Check every pixel, the restart and the empty final subpass.
    #[test]
    fn each_pixel_reads_the_colour_drawn_inside_its_scissor() {
        const WIDTH: u32 = 32;
        let library = examples();
        let format = PixelFormat::RGBA8Unorm;
        let plain = descriptor(&library, "colored_fragment", format);
        let own = descriptor(&library, "own_pixel_fragment", format);
        crate::tests::command::on_device::each_device_with(
            || crate::DeviceOptions {
                without: &[ash::ext::attachment_feedback_loop_layout::NAME],
                driver_bugs: &[DriverBug::InputAttachmentReads],
                ..crate::DeviceOptions::default()
            },
            |name, _, device| {
                assert!(!device.core().capabilities.feedback_loop);
                (device.grant_indices(IndexClass::Texture, 4096, 1))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, WIDTH);
                d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Shared;
                let color = (device.new_texture(&d, Some(4096)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                if !color.takes_input() {
                    skipped(name, "the colour does not take input attachment reads");
                    return;
                }
                let (blue, add) = (state(name, &device, &plain), state(name, &device, &own));
                let mut buffers = Buffers::new(&device);
                let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
                let positions = buffers.of(&device, &floats(&[whole; 2].concat()));
                let colors = [BLUE, [0.0, 1.0, 0.0, 0.0]].map(|c| [c; 3].concat());
                let colors = buffers.of(&device, &floats(&colors.concat()));
                let mut pass = crate::tests::draw::on_device::pass(&color, None);
                pass.color_attachments[0].store_action = StoreAction::Store;
                let queue = device.new_command_queue(4).expect("a queue");
                let command = queue.command_buffer().expect("a command buffer");
                let before = device.counters().metrics();
                let stores_before = crate::render_pass::STORE_SUBPASSES.get();
                let mut encoder = (command.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let draw = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.set_fragment_texture(Some(&color), 0));
                for y in 0..u64::from(WIDTH) {
                    for x in 0..u64::from(WIDTH) {
                        encoder.set_scissor_rect(crate::ScissorRect {
                            x,
                            y,
                            width: 1,
                            height: 1,
                        });
                        draw(encoder.set_render_pipeline_state(&blue));
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        draw(encoder.memory_barrier());
                        draw(encoder.set_render_pipeline_state(&add));
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                    }
                }
                encoder.end_encoding();
                ran(name, &command);
                let after = device.counters().metrics();
                let reads = after.attachment_in_place_reads - before.attachment_in_place_reads;
                let barriers = after.in_pass_barriers - before.in_pass_barriers;
                let bytes = texels_of(&color, 0, 0, (WIDTH * WIDTH * 4) as usize);
                let wrong = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|t| **t != READ_PLUS_GREEN)
                    .count();
                let stores = crate::render_pass::STORE_SUBPASSES.get() - stores_before;
                let restarts = after.rendering_interrupts - before.rendering_interrupts;
                assert_eq!([stores, restarts], [1, 1], "{name}");
                assert_eq!(
                    after.attachment_read_copies, before.attachment_read_copies,
                    "{name}"
                );
                println!(
                    "scissored_input: {name}: reads {reads}, in-pass barriers {barriers}, \
                     store subpasses {stores}, restarts {restarts}, {wrong} pixels differ"
                );
                assert_eq!(reads, u64::from(WIDTH * WIDTH), "{name}");
                assert_eq!(
                    barriers,
                    if orders(&device) { 0 } else { reads - 1 },
                    "{name}"
                );
                assert_eq!(wrong, 0, "{name}: the read after the write at each pixel");
            },
        );
    }

    /// A pass over a shader-read `RGBA8Unorm` render target, cleared to black, draws reading the
    /// target through a texture (at the fragment's own pixel, through coordinates of 32 bits or of
    /// 16, or at its first texel), then blue over it, then, after a memory barrier, each pixel read
    /// plus green: every texel is then blue plus green, on every device. With the loop both reading draws read through it: the first
    /// moves the image to the feedback layout, the rendering ended and begun again around the move,
    /// as the move orders the pass's clear before the read; the read after the barrier, at the
    /// fragment's own pixel, waits on one by-region barrier inside the rendering
    /// (`Metrics::in_pass_barriers` 1, `Metrics::rendering_interrupts` 1), and at the first texel
    /// on the rendering ended and begun again (`Metrics::rendering_interrupts` 2). Without it,
    /// where the target's image takes the input attachment usage, the own-pixel reads go in place:
    /// `Metrics::attachment_in_place_reads` grows by 2, the read of the clear and the read after
    /// the barrier each wait on one in-pass barrier (`Metrics::in_pass_barriers` 2; 1, the clear's,
    /// where the reading pipeline orders its reads after earlier draws,
    /// `floor::Capabilities::raster_order`), and nothing is
    /// copied or ends the rendering; the first-texel reads go through the shadow (the first draw
    /// clears it before the rendering begins, the one after the barrier copies the target into it,
    /// the rendering ended and begun again around the copy: one copy, one interrupt) and read
    /// nothing in place. In every form the draws make no pipeline and wait on none
    /// (`Metrics::pipelines_created`,
    /// `Metrics::first_use_waits`): the states' pipelines, made before the pass, serve the read in
    /// place and not. Each device prints its form.
    #[test]
    fn every_device_reads_its_own_target_in_place_where_the_read_is_its_pixels() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let first = descriptor(&library, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        let short = self::library(&fixtures_dir().join("own_pixel_tail/own_pixel_short.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                short.function(name).expect("the function"),
            ))
        };
        let mut narrow = RenderPipelineDescriptor::new(function("ops_vertex"));
        narrow.fragment = Some(function("ops_read_short"));
        narrow.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(|name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            (device.grant_indices(IndexClass::Texture, 4096, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            // Three triangles over the whole target, their colours none, blue and green.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 3].concat()));
            let colors: Vec<f32> = [[0.0; 4], BLUE, [0.0, 1.0, 0.0, 0.0]]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let queue = device.new_command_queue(4).expect("a queue");
            for (case, (reading, index, own_pixel)) in [
                ("own pixel", (&own, 4096, true)),
                ("own pixel at 16 bits", (&narrow, 4097, true)),
                ("first texel", (&first, 4098, false)),
            ] {
                let reading = state(name, &device, reading);
                let color = readable(&device, PixelFormat::RGBA8Unorm, 1, index);
                let inputs = !looped && color.takes_input();
                // The upload that moves the new target to its home layout, in a submission apart.
                let upload = queue.command_buffer().expect("a command buffer");
                (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
                ran(name, &upload);
                let counters = device.counters();
                settled(&device);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut pass = RenderPassDescriptor::default();
                let c = &mut pass.color_attachments[0];
                c.texture = Some(color.clone());
                c.load_action = LoadAction::Clear;
                c.store_action = StoreAction::Store;
                let mut encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name} {case}: {error}"));
                let draw = |result: Result<(), Error>| {
                    result.unwrap_or_else(|e| panic!("{name} {case}: {e}"))
                };
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.set_fragment_texture(Some(&color), 0));
                draw(encoder.set_render_pipeline_state(&reading));
                // The pass's first read of its target: the clear's black, and none added.
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                // Blue over every pixel, then the barrier, then each pixel read plus green.
                draw(encoder.set_render_pipeline_state(&plain));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                draw(encoder.memory_barrier());
                draw(encoder.set_render_pipeline_state(&reading));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                encoder.end_encoding();
                ran(name, &command_buffer);
                let after = counters.metrics();
                let counted = [
                    after.attachment_loop_reads - before.attachment_loop_reads,
                    after.attachment_in_place_reads - before.attachment_in_place_reads,
                    after.in_pass_barriers - before.in_pass_barriers,
                    after.attachment_read_copies - before.attachment_read_copies,
                    after.pipelines_created - before.pipelines_created,
                    after.first_use_waits - before.first_use_waits,
                    after.rendering_interrupts - before.rendering_interrupts,
                ];
                let (form, want) = match (looped, own_pixel, inputs && own_pixel) {
                    (true, true, _) => (
                        "the feedback loop, ordered at its pixels",
                        [2, 0, 1, 0, 0, 0, 1],
                    ),
                    (true, false, _) => ("the feedback loop", [2, 0, 0, 0, 0, 0, 2]),
                    (false, _, true) => (
                        "the input attachment, in place",
                        [0, 2, 2 - u64::from(orders(&device)), 0, 0, 0, 0],
                    ),
                    (false, _, false) => ("its shadow", [0, 0, 0, 1, 0, 0, 1]),
                };
                assert_eq!(
                    counted, want,
                    "{name} {case}: loop reads, in-place reads, in-pass barriers, copies, \
                     pipelines made, first-use waits and renderings ended and begun again \
                     through {form}"
                );
                let texels = READ_PLUS_GREEN.repeat((SIDE * SIDE) as usize);
                assert_eq!(read(&color, 4), texels, "{name} {case}: every texel");
                println!(
                    "in_place_reads: {name} {case}: input usage {inputs}, read through {form} \
                     (loop reads, in-place reads, in-pass barriers, copies, pipelines made, \
                     first-use waits, interrupts {counted:?}); every texel blue read plus green"
                );
            }
        });
    }

    /// A pass of two `RGBA8Unorm` colours of one sample: colour 0 a render target whose image
    /// takes the input attachment usage where the device's query gives it, colour 1 a texture over
    /// a Shared buffer laid in place as a linear image whose linear query refuses that usage (the
    /// tests' stand-in, `Stands::linear_inputs_refused`), so it takes none. Its draws are those of
    /// `every_device_reads_its_own_target_in_place_where_the_read_is_its_pixels`'s own-pixel case,
    /// colour 1 written by none (its write mask none). With the loop both reading draws read
    /// through it, the one after the barrier ordered by one by-region barrier inside the
    /// rendering, which ends and begins again only around the first's move. Without it the pass
    /// is of the no inputs form, as colour 1 is not its own input
    /// (`crate::render_pass::own_inputs`), though colour 0 takes the input usage: its draws take
    /// their states' pipelines of that form, which the first draw of each of the two makes and
    /// waits for where the states' `finish_pipeline` made the other form's alone, and read colour 0
    /// through its shadow (one copy, around which the rendering ends and begins again), nothing in
    /// place and no in-pass barrier. Every texel of colour 0 is the one the in-place form leaves.
    /// Each device prints its form.
    #[test]
    fn every_device_reads_by_copy_in_a_pass_whose_other_colour_takes_no_input() {
        let library = examples();
        let second = |mut d: crate::RenderPipelineDescriptor| {
            let mut c = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
            c.write_mask = ColorWriteMask::NONE;
            d.color_attachments[1] = Some(c);
            d
        };
        let plain = second(descriptor(
            &library,
            "colored_fragment",
            PixelFormat::RGBA8Unorm,
        ));
        let own = second(descriptor(
            &library,
            "own_pixel_fragment",
            PixelFormat::RGBA8Unorm,
        ));
        each_device(|name, _, device| {
            let core = device.core();
            let looped = core.capabilities.feedback_loop;
            (core.stands.linear_inputs_refused).store(true, std::sync::atomic::Ordering::Relaxed);
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let reading = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 3].concat()));
            let colors: Vec<f32> = [[0.0; 4], BLUE, [0.0, 1.0, 0.0, 0.0]]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            // Colour 1: its rows at a pitch of the device's linear alignment, and room past them
            // for a linear image's own padding, at an offset in the block that is a multiple of
            // every answer and memory alignment, as `over_reads` lays its target.
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = (u64::from(SIDE) * 4).next_multiple_of(answer.max(1));
            let (at, bytes) = (65_536, u64::from(SIDE) * pitch + 65_536);
            let block = (device.take_block(MemoryClass::Shared, at + bytes))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, at, bytes, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut t =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            t.storage_mode = StorageMode::Shared;
            let other = (buffer.new_texture(&t, Some(4097), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: colour 1: {error}"));
            let mixed = !looped && color.takes_input() && !other.takes_input();
            if !looped && !mixed {
                skipped(name, format_args!("colour 0 input usage {}, colour 1 laid in a copy {}, its input usage {}: no mixed pass", color.takes_input(),
                    other.copied_over().is_some(),
                    other.takes_input()));
                return;
            }
            let queue = device.new_command_queue(4).expect("a queue");
            let upload = queue.command_buffer().expect("a command buffer");
            (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            ran(name, &upload);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            for (c, texture) in pass.color_attachments.iter_mut().zip([&color, &other]) {
                c.texture = Some(texture.clone());
                c.load_action = LoadAction::Clear;
                c.store_action = StoreAction::Store;
            }
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_fragment_texture(Some(&color), 0));
            draw(encoder.set_render_pipeline_state(&reading));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            draw(encoder.memory_barrier());
            draw(encoder.set_render_pipeline_state(&reading));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            let counted = [
                after.attachment_loop_reads - before.attachment_loop_reads,
                after.attachment_in_place_reads - before.attachment_in_place_reads,
                after.in_pass_barriers - before.in_pass_barriers,
                after.attachment_read_copies - before.attachment_read_copies,
                after.pipelines_created - before.pipelines_created,
                after.first_use_waits - before.first_use_waits,
                after.rendering_interrupts - before.rendering_interrupts,
            ];
            let (form, want) = match looped {
                true => (
                    "the feedback loop, ordered at its pixels",
                    [2, 0, 1, 0, 0, 0, 1],
                ),
                // The states' `finish_pipeline` made the own inputs form's alone, so each state's
                // first draw here makes its own; on a device with the bug it made both.
                false => {
                    let bug = crate::floor::DriverBug::InputAttachmentReads;
                    let made = 2 * u64::from(!device.core().has_bug(bug));
                    (
                        "the no inputs form, its shadow",
                        [0, 0, 0, 1, made, made, 1],
                    )
                }
            };
            assert_eq!(
                counted, want,
                "{name}: loop reads, in-place reads, in-pass barriers, copies, pipelines made, \
                 first-use waits and renderings ended and begun again through {form}"
            );
            let texels = READ_PLUS_GREEN.repeat((SIDE * SIDE) as usize);
            assert_eq!(read(&color, 4), texels, "{name}: every texel of colour 0");
            println!(
                "mixed_inputs: {name}: colour 0 input usage {}, colour 1 {}, read through {form} \
                 {counted:?}; every texel of colour 0 blue read plus green",
                color.takes_input(),
                other.takes_input()
            );
            drop((command_buffer, upload, queue, pass, other, buffer, block));
        });
    }

    /// A read of a target at the fragment's own pixel, after an interruption that ordered the
    /// pass's clear with everything else, waits on no barrier of its own. A pass over a shader-read
    /// `RGBA8Unorm` render target, cleared to red, of a draw that writes blue but in every fourth
    /// column from the first, whose fragments it discards, and counts its runs in a buffer, then,
    /// after a memory barrier, a read of each pixel plus green. The barrier ends the rendering, as
    /// the draw wrote memory, records one global barrier and begins it again, and no by-region
    /// barrier follows inside the rendering (`Metrics::in_pass_barriers` 0) in any form: through
    /// the feedback loop the read moves the image, and in place, through the input attachment, it
    /// needs none.
    #[test]
    fn every_device_reads_in_place_after_an_interruption_with_no_barrier_of_its_own() {
        let (library, writers) = (
            examples(),
            crate::tests::draw::on_device::library(
                &metal2vulkan_devtools::engine_dir().join("smw_writers.ll"),
            ),
        );
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                writers.function(name).expect("the function"),
            ))
        };
        let mut writer = RenderPipelineDescriptor::new(function("smw_full"));
        writer.fragment = Some(function("smw_store"));
        writer.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (writer, own) = (state(name, &device, &writer), state(name, &device, &own));
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let greens = buffers.of(&device, &floats(&[[0.0, 1.0, 0.0, 0.0]; 3].concat()));
            let runs = buffers.of(&device, &[0; 4]);
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let in_place = !device.core().capabilities.feedback_loop && color.takes_input();
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = crate::tests::draw::on_device::pass(&color, None);
            let c = &mut pass.color_attachments[0];
            c.load_action = LoadAction::Clear;
            c.clear_color = ClearColor {
                red: 1.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            c.store_action = StoreAction::Store;
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.set_vertex_bytes(&0f32.to_le_bytes(), 0));
            // Blue, four halves.
            ok(encoder.set_fragment_bytes(&[0, 0, 0, 0, 0, 0x3c, 0, 0x3c], 0));
            ok(encoder.set_fragment_buffer(Some(&runs), 0, 1));
            ok(encoder.set_render_pipeline_state(&writer));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            ok(encoder.memory_barrier());
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&greens), 0, 1));
            ok(encoder.set_fragment_texture(Some(&color), 0));
            ok(encoder.set_render_pipeline_state(&own));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            let texel = |x: u32| match x % 4 {
                0 => [255, 255, 0, 255],
                _ => READ_PLUS_GREEN,
            };
            let row: Vec<u8> = (0..SIDE).flat_map(texel).collect();
            assert_eq!(
                read(&color, 4),
                row.repeat(SIDE as usize),
                "{name}: every texel plus green"
            );
            let counted = [
                after.attachment_in_place_reads - before.attachment_in_place_reads,
                after.in_pass_barriers - before.in_pass_barriers,
            ];
            assert_eq!(
                counted,
                [u64::from(in_place), 0],
                "{name}: reads in place, and barriers inside the rendering"
            );
            println!(
                "in_place_reads: {name}: {} read in place after an interruption",
                counted[0]
            );
        });
    }

    /// A read beyond the fragment's own pixel after a memory barrier is ordered after every draw
    /// before the barrier, though a read at the own pixel paid the barrier first. A pass over a
    /// shader-read `RGBA8Unorm` render target, cleared to black, of four draws over the whole
    /// target: a read at the fragment's own pixel that writes nothing (its write mask none), blue,
    /// a memory barrier, the same read again, then a read of the first texel plus green, so every
    /// texel is blue plus green on every device. With the loop all three reads go through it: the
    /// first moves the image, the rendering ended and begun again around the move; the second waits
    /// on one by-region barrier inside the rendering, which orders its own pixels alone
    /// (`Metrics::in_pass_barriers` 1); the third reads another pixel, so the barrier it is still
    /// owed ends the rendering, records one barrier and begins it again
    /// (`Metrics::rendering_interrupts` 2). Without the loop, where the target's image takes the
    /// input attachment usage, the own-pixel reads go in place, each after one in-pass barrier (the
    /// first's orders the clear before it; the second records none where the reading pipeline
    /// orders its reads after earlier draws), and the first-texel read copies the target into its
    /// shadow, the rendering ended and begun again around the copy; where it takes none, every read
    /// goes through the shadow: the first clears it before the rendering begins, the second copies
    /// the target into it, the rendering ended and begun again around the copy, and the third finds
    /// it up to date. Each device prints its form.
    #[test]
    fn every_device_orders_a_read_beyond_its_pixel_after_a_barrier_an_own_pixel_read_paid() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        (own.color_attachments[0].as_mut())
            .expect("colour 0")
            .write_mask = ColorWriteMask::NONE;
        let first = descriptor(&library, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let own = state(name, &device, &own);
            let first = state(name, &device, &first);
            let mut buffers = Buffers::new(&device);
            // Four triangles over the whole target, their colours none, blue, none and green.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 4].concat()));
            let colors: Vec<f32> = [[0.0; 4], BLUE, [0.0; 4], [0.0, 1.0, 0.0, 0.0]]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let queue = device.new_command_queue(4).expect("a queue");
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let inputs = !looped && color.takes_input();
            // The upload that moves the new target to its home layout, in a submission apart.
            let upload = queue.command_buffer().expect("a command buffer");
            (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            ran(name, &upload);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let c = &mut pass.color_attachments[0];
            c.texture = Some(color.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::Store;
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_fragment_texture(Some(&color), 0));
            draw(encoder.set_render_pipeline_state(&own));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            draw(encoder.memory_barrier());
            draw(encoder.set_render_pipeline_state(&own));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            draw(encoder.set_render_pipeline_state(&first));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 9, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            let counted = [
                after.attachment_loop_reads - before.attachment_loop_reads,
                after.attachment_in_place_reads - before.attachment_in_place_reads,
                after.in_pass_barriers - before.in_pass_barriers,
                after.attachment_read_copies - before.attachment_read_copies,
                after.rendering_interrupts - before.rendering_interrupts,
            ];
            let (form, want) = match (looped, inputs) {
                (true, _) => ("the feedback loop", [3, 0, 1, 0, 2]),
                (false, true) => (
                    "the input attachment, then its shadow",
                    [0, 2, 2 - u64::from(orders(&device)), 1, 1],
                ),
                (false, false) => ("its shadow", [0, 0, 0, 1, 1]),
            };
            assert_eq!(
                counted, want,
                "{name}: loop reads, in-place reads, in-pass barriers, copies and renderings ended \
                 and begun again through {form}"
            );
            let texels = READ_PLUS_GREEN.repeat((SIDE * SIDE) as usize);
            assert_eq!(read(&color, 4), texels, "{name}: every texel");
            println!(
                "in_place_reads_beyond: {name}: input usage {inputs}, read through {form} (loop \
                 reads, in-place reads, in-pass barriers, copies, interrupts {counted:?}); every \
                 texel blue read plus green"
            );
        });
    }

    /// Three draws add one by native blending, then a draw reads the same attachment through a
    /// texture at its own pixel and adds one. Only that last draw reads an input attachment on
    /// the own inputs form. Repeat in a small pass of two colours, where an Adreno 840 lost the
    /// blended writes after the first read. Check every pixel, and the barrier before each read; but
    /// where the reading pipeline orders its reads (`floor::Capabilities::raster_order`) a pass
    /// records the clear's alone, and one before each read again under the driver-bug row
    /// `floor::DriverBug::RasterOrderWrites`, which each such device runs too. Where the first
    /// read switches the form, one global barrier takes the place of its in-pass one.
    #[test]
    fn every_device_reads_in_place_what_the_blended_draws_before_wrote() {
        const ROUNDS: u32 = 40;
        const WIDE: u32 = 48;
        let library = examples();
        let mut adding = descriptor(&library, "colored_fragment", PixelFormat::R32Float);
        let c = (adding.color_attachments[0].as_mut()).expect("the colour");
        c.blending_enabled = true;
        (c.source_rgb_blend_factor, c.destination_rgb_blend_factor) =
            (BlendFactor::One, BlendFactor::One);
        (
            c.source_alpha_blend_factor,
            c.destination_alpha_blend_factor,
        ) = (BlendFactor::One, BlendFactor::One);
        let mut own = descriptor(&library, "own_pixel_fragment", PixelFormat::R32Float);
        for d in [&mut adding, &mut own] {
            let mut c = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
            c.write_mask = ColorWriteMask::NONE;
            d.color_attachments[1] = Some(c);
        }
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            if !device.core().translator.profile().supports_format(
                metal2vulkan::vk::Format::R32_SFLOAT,
                metal2vulkan::device::FormatUsage::ColorAttachmentBlend,
            ) {
                skipped(name, "no native R32Float blending");
                return;
            }
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (adding, reading) = (state(name, &device, &adding), state(name, &device, &own));
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 2].concat()));
            let colors = buffers.of(&device, &floats(&[1.0; 6 * 4]));
            let [color, other] = [
                (PixelFormat::R32Float, 4096),
                (PixelFormat::RGBA8Unorm, 4097),
            ]
            .map(|(format, index)| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDE, WIDE);
                d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Shared;
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
            });
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let mut pass = RenderPassDescriptor::default();
            for (c, texture) in pass.color_attachments.iter_mut().zip([&color, &other]) {
                c.texture = Some(texture.clone());
                c.load_action = LoadAction::Clear;
                c.store_action = StoreAction::Store;
            }
            let in_place = !device.core().capabilities.feedback_loop
                && color.takes_input()
                && other.takes_input();
            let mut bytes = vec![0; (WIDE * WIDE * 4) as usize];
            let region = Region {
                origin: [0; 3],
                size: [WIDE, WIDE, 1],
            };
            let (row, image) = (u64::from(WIDE) * 4, bytes.len() as u64);
            under_both(&device, |ordered| {
                for round in 0..20 {
                    let before = counters.metrics();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&pass))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let draw = |result: Result<(), Error>| {
                        result.unwrap_or_else(|e| panic!("{name}: {e}"))
                    };
                    draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    draw(encoder.set_fragment_texture(Some(&color), 0));
                    for _ in 0..ROUNDS {
                        draw(encoder.set_render_pipeline_state(&adding));
                        for _ in 0..3 {
                            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        }
                        draw(encoder.memory_barrier());
                        draw(encoder.set_render_pipeline_state(&reading));
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                        draw(encoder.memory_barrier());
                    }
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    let after = counters.metrics();
                    (color.get_bytes(&mut bytes, row, image, region, 0, 0)).expect("get_bytes");
                    let want = (4 * ROUNDS) as f32;
                    let wrong = (bytes.as_chunks::<4>().0.iter())
                        .filter(|t| f32::from_le_bytes(**t) != want)
                        .count();
                    assert_eq!(wrong, 0, "{name}: pass {round}: texels that are not {want}");
                    if in_place {
                        let reads =
                            after.attachment_in_place_reads - before.attachment_in_place_reads;
                        assert_eq!(reads, u64::from(ROUNDS), "{name}: pass {round}");
                        let switch =
                            u64::from(device.core().has_bug(DriverBug::InputAttachmentReads));
                        let barriers = if ordered { 1 } else { reads };
                        let ends = after.rendering_interrupts - before.rendering_interrupts;
                        let within = after.in_pass_barriers - before.in_pass_barriers;
                        assert_eq!(
                            [ends, within],
                            [switch, barriers - switch],
                            "{name}: pass {round}: switches and barriers"
                        );
                    }
                }
            });
            println!(
                "in_place_reads_blended: {name}: two colours of {WIDE}x{WIDE}, 20 passes of \
                 {ROUNDS} rounds, in place {in_place}, every texel exact"
            );
        });
    }

    /// The driver-bug row `floor::DriverBug::RasterOrderWrites` costs a barrier where a read in
    /// place meets the write its pipeline's order would miss, and nowhere else. A pass over two
    /// `R32Float` colours loaded at 0 and 10, a memory barrier after each draw: one draw adds one to
    /// colour 0 through a pipeline that reads nothing; one reads colour 1 at its own pixel, plus one
    /// into colour 0 (11); two read colour 0 so (13); the first again (14); a draw that writes
    /// nothing reads colour 0's first texel through its shadow, the rendering ended and begun again
    /// around the copy; and a last one reads colour 0 at its own pixel (15). Under the row the first
    /// read of colour 0 alone records a barrier: the read of colour 1 leaves it owed, the next read
    /// follows a pipeline with the flag, and the last a new rendering. Where the pipeline orders
    /// every read the pass records none, and where none does, one before each of the four.
    /// A switch of form after the first draw orders it before the reads of both colours.
    #[test]
    fn every_device_orders_the_colour_a_read_in_place_meets_unordered() {
        let library = examples();
        let with = |fragment: &str, writes: bool| {
            let mut d = descriptor(&library, fragment, PixelFormat::R32Float);
            let mut other = ColorAttachmentDescriptor::new(PixelFormat::R32Float);
            other.write_mask = ColorWriteMask::NONE;
            if !writes {
                d.color_attachments[0] = Some(other);
            }
            d.color_attachments[1] = Some(other);
            d
        };
        let mut adding = with("colored_fragment", true);
        let c = (adding.color_attachments[0].as_mut()).expect("the colour");
        c.blending_enabled = true;
        c.source_rgb_blend_factor = BlendFactor::One;
        c.destination_rgb_blend_factor = BlendFactor::One;
        let own = with("own_pixel_fragment", true);
        let first = with("first_texel_fragment", false);
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            if !device.core().translator.profile().supports_format(
                metal2vulkan::vk::Format::R32_SFLOAT,
                metal2vulkan::device::FormatUsage::ColorAttachmentBlend,
            ) {
                skipped(name, "no native R32Float blending");
                return;
            }
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let [adding, own, first] = [&adding, &own, &first].map(|d| state(name, &device, d));
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let ones = buffers.of(&device, &floats(&[1.0; 3 * 4]));
            let colors = [4096, 4097].map(|i| readable(&device, PixelFormat::R32Float, 1, i));
            let filled = |value: f32| floats(&[value; (SIDE * SIDE) as usize]);
            let mut pass = RenderPassDescriptor::default();
            for (c, texture) in pass.color_attachments.iter_mut().zip(&colors) {
                c.texture = Some(texture.clone());
                c.load_action = LoadAction::Load;
                c.store_action = StoreAction::Store;
            }
            let inputs = colors.iter().all(|color| color.takes_input());
            let in_place = !device.core().capabilities.feedback_loop && inputs;
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let draw = |result: Result<(), Error>| {
                result.unwrap_or_else(|e| panic!("{name}: {e}"));
            };
            under_both(&device, |ordered| {
                let row_applies = device.core().capabilities.raster_order && !ordered;
                for (texture, value) in colors.iter().zip([0.0, 10.0]) {
                    let bytes = filled(value);
                    put(texture, 0, 0, &bytes);
                }
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&ones), 0, 1));
                for (state, read) in [
                    (&adding, 0),
                    (&own, 1),
                    (&own, 0),
                    (&own, 0),
                    (&adding, 0),
                    (&first, 0),
                    (&own, 0),
                ] {
                    draw(encoder.set_fragment_texture(Some(&colors[read]), 0));
                    draw(encoder.set_render_pipeline_state(state));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    draw(encoder.memory_barrier());
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let after = counters.metrics();
                assert_eq!(read(&colors[0], 4), filled(15.0), "{name}: every texel");
                if !in_place {
                    skipped(name, "the colour is not read in place: no barrier to count");
                    return;
                }
                let switch = u64::from(device.core().has_bug(DriverBug::InputAttachmentReads));
                let barriers = match (ordered, row_applies) {
                    (true, _) => 0,
                    (false, true) => 1 - switch,
                    (false, false) => 4 - switch,
                };
                assert_eq!(
                    [
                        after.attachment_in_place_reads - before.attachment_in_place_reads,
                        after.rendering_interrupts - before.rendering_interrupts,
                        after.in_pass_barriers - before.in_pass_barriers,
                    ],
                    [4, 1 + switch, barriers],
                    "{name}: in-place reads, renderings ended and begun again and in-pass \
                         barriers, ordered {ordered}, under the row {row_applies}"
                );
                println!(
                    "in_place_reads_unordered: {name}: ordered {ordered}, under the row \
                         {row_applies}, {barriers} in-pass barriers"
                );
            });
        });
    }

    /// The vertex targets the other layer. Both slices must end up with the sampled
    /// slice's colour, regardless of the layer the fragment renders into.
    #[test]
    fn layered_draws_read_the_slice_of_the_bound_view() {
        use crate::tests::draw::on_device::library;
        use crate::{FunctionDescriptor, RenderPipelineDescriptor, StageSource};
        use metal2vulkan_devtools::engine_dir;
        let v = library(&engine_dir().join("rt6_layered.ll"));
        let f = library(&engine_dir().join("tob_renders.ll"));
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            v.function("rt6_layered_vertex").unwrap(),
        )));
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            f.function("tob_read").unwrap(),
        )));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.input_primitive_topology = metal2vulkan::metal::PrimitiveTopologyClass::Triangle;
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let (root, [left, right]) = two_slices(&device);
            let pipeline = state(name, &device, &d);
            let counters = device.counters();
            let queue = device.new_command_queue(4).unwrap();
            for (index, source, pixel) in [
                (1u32, &left, [255, 0, 0, 255]),
                (0u32, &right, [0, 0, 255, 255]),
            ] {
                let command = queue.command_buffer().unwrap();
                let mut pass = RenderPassDescriptor::default();
                for (tex, red, blue) in [(&left, 1., 0.), (&right, 0., 1.)] {
                    let c = &mut pass.color_attachments[0];
                    c.texture = Some(tex.clone());
                    c.load_action = LoadAction::Clear;
                    c.store_action = StoreAction::Store;
                    c.clear_color = crate::ClearColor::new(red, 0., blue, 1.);
                    command
                        .render_command_encoder(&pass)
                        .unwrap()
                        .end_encoding();
                }
                pass.color_attachments[0].texture = Some(root.clone());
                pass.color_attachments[0].load_action = LoadAction::Load;
                pass.render_target_array_length = 2;
                let before = command.metrics_for_test();
                let mut enc = command.render_command_encoder(&pass).unwrap();
                enc.set_vertex_bytes(&index.to_le_bytes(), 0).unwrap();
                enc.set_fragment_texture(Some(source), 0).unwrap();
                enc.set_render_pipeline_state(&pipeline).unwrap();
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .unwrap();
                enc.end_encoding();
                ran(name, &command);
                let after = counters.metrics();
                let copies = u64::from(!source.looped());
                let counts = (
                    after.attachment_loop_reads - before.attachment_loop_reads,
                    after.attachment_in_place_reads - before.attachment_in_place_reads,
                    after.attachment_read_copies - before.attachment_read_copies,
                    after.attachment_read_copy_bytes - before.attachment_read_copy_bytes,
                );
                for tex in [&left, &right] {
                    assert_eq!(read(tex, 4), pixel.repeat((SIDE * SIDE) as usize), "{name}");
                }
                assert_eq!(
                    counts,
                    (1 - copies, 0, copies, copies * u64::from(SIDE * SIDE * 4)),
                    "{name}"
                );
                println!("{name}: draw to layer {index}: loop, input, copies, bytes {counts:?}");
            }
        });
    }

    /// Read each slice at the fragment's pixel and at a fixed texel. Through the feedback loop
    /// every draw reads its slice there, both attachments moved with their image.
    #[test]
    fn two_attachment_slices_read_the_addressed_colour() {
        let library = examples();
        let format = PixelFormat::RGBA8Unorm;
        let pipelines = ["own_pixel_fragment", "first_texel_fragment"].map(|shader| {
            let mut d = descriptor(&library, shader, format);
            let mut c = ColorAttachmentDescriptor::new(format);
            c.write_mask = ColorWriteMask::NONE;
            d.color_attachments[1] = Some(c);
            d
        });
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let (_, [left, right]) = two_slices(&device);
            let [own, first] = pipelines.each_ref().map(|d| state(name, &device, d));
            let mut buffers = Buffers::new(&device);
            let pos = buffers.of(&device, &floats(&[-1., -1., 3., -1., -1., 3.]));
            let tint = buffers.of(&device, &floats(&[[0., 1., 0., 0.]; 3].concat()));
            let queue = device.new_command_queue(4).unwrap();
            let inputs = !device.core().capabilities.feedback_loop
                && left.takes_input()
                && right.takes_input();
            let counters = device.counters();
            // Load the two colours and read the second. Then exercise the
            // runtime's ordering across barriers. Cache yellow from slice 0,
            // turn it cyan by reading slice 1, then read slice 0 again.
            // Reusing the first copy would restore yellow.
            let a = (&own, &left);
            let b = (&first, &left);
            let c = (&own, &right);
            let d = (&first, &right);
            for (load, draws, expected) in [
                (true, &[c][..], (1, 0)),
                (true, &[d][..], (0, 1)),
                (false, &[a, b, c, b][..], (2, 2)),
                (false, &[a, b, d, b][..], (1, 3)),
            ] {
                let before = counters.metrics();
                let command = queue.command_buffer().unwrap();
                let mut pass = RenderPassDescriptor::default();
                for (i, tex, red, blue) in [(0, &left, 1., 0.), (1, &right, 0., 1.)] {
                    let c = &mut pass.color_attachments[i];
                    c.texture = Some(tex.clone());
                    c.load_action = LoadAction::Clear;
                    c.store_action = StoreAction::Store;
                    c.clear_color = crate::ClearColor::new(red, 0., blue, 1.);
                }
                if load {
                    command
                        .render_command_encoder(&pass)
                        .unwrap()
                        .end_encoding();
                    // Between two passes of one set of attachments, so the second loads them
                    // (`crate::joined`).
                    command
                        .compute_command_encoder(crate::DispatchType::Serial)
                        .unwrap()
                        .end_encoding();
                    for c in &mut pass.color_attachments[..2] {
                        c.load_action = LoadAction::Load;
                    }
                }
                let mut enc = command.render_command_encoder(&pass).unwrap();
                enc.set_vertex_buffer(Some(&pos), 0, 0).unwrap();
                enc.set_vertex_buffer(Some(&tint), 0, 1).unwrap();
                for &(shader, view) in draws {
                    enc.set_fragment_texture(Some(view), 0).unwrap();
                    enc.set_render_pipeline_state(shader).unwrap();
                    enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    enc.memory_barrier().unwrap();
                }
                enc.end_encoding();
                ran(name, &command);
                let after = counters.metrics();
                let counts = (
                    after.attachment_in_place_reads - before.attachment_in_place_reads,
                    after.attachment_read_copies - before.attachment_read_copies,
                );
                let looped = after.attachment_loop_reads - before.attachment_loop_reads;
                let reads = if left.looped() { draws.len() as u64 } else { 0 };
                assert_eq!(looped, reads, "{name}: reads through the loop");
                // Without inputs the first read uses the clear colour without a copy.
                let want = if left.looped() {
                    (0, 0)
                } else if inputs {
                    expected
                } else if load {
                    (0, 1)
                } else {
                    (0, 3)
                };
                assert_eq!(counts, want, "{name}: in-place reads and shadow copies");
                assert_eq!(
                    after.attachment_read_copy_bytes - before.attachment_read_copy_bytes,
                    want.1 * u64::from(SIDE * SIDE * 4),
                    "{name}"
                );
                println!("slice_reads: {name}: in-place reads and shadow copies {counts:?}");
                let n = (SIDE * SIDE) as usize;
                assert_eq!(read(&left, 4), READ_PLUS_GREEN.repeat(n), "{name}");
                assert_eq!(read(&right, 4), [0, 0, 255, 255].repeat(n), "{name}");
            }
        });
    }
    /// A draw of [`every_device_waits_for_the_draws_that_wrote_the_colour_it_reads`]: a function of
    /// the owned fixture `forms/chained_reads` with its word, or what stands between two draws.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Chain {
        /// Colour 0, or 1, set to the word.
        Set(usize),
        /// Colour 0, or 1, from itself.
        Step(usize),
        /// Colour 0 from colour 1, or, its write mask none, colour 1 read and nothing written.
        Cross,
        CrossMasked,
        /// Both from both.
        Both,
        /// Colour 1 from colour 0's texture, at the fragment's own pixel.
        Texture,
        Barrier,
        /// The pass goes on in a second command buffer (`RenderCommandEncoder::continue_in`).
        Cut,
        /// The encoder ends, and one over the same colours, loaded, goes on in its rendering
        /// (`crate::joined`).
        Join,
    }

    /// A read in place waits on a barrier where a draw before it wrote a colour it reads, and
    /// nowhere else. Each pass draws over the whole of two `R32Uint` colours, loaded, through
    /// functions whose words tell what they read, on each device as it is, without the feedback
    /// loop, without the loop and the order Vulkan can give such reads
    /// (`floor::Capabilities::raster_order`), and without the loop under the driver-bug row whose
    /// ordered reads miss what a pipeline without the order's flag wrote
    /// (`floor::DriverBug::RasterOrderWrites`). On the last two a read of a colour no draw wrote
    /// records none, and leaves what the draws wrote waiting: the read of that colour that follows
    /// records one, for every colour. Under the row, a draw that reads in place owes none for what
    /// it wrote. The barrier a write after a read waits on orders no read; a memory barrier owes
    /// every read one, whatever was written, where the device orders none; and a draw that takes
    /// the encoder's short path through another state (`draw_again`) counts among the draws that
    /// wrote. A pass cut in two owes nothing behind the cut, whose rendering loads what the first
    /// piece stored, and one that goes on in the rendering before it owes what that one did. The
    /// barriers of the last two forms are counted; every form's words are those of the draws in
    /// order.
    #[test]
    fn every_device_waits_for_the_draws_that_wrote_the_colour_it_reads() {
        use Chain::{Barrier, Both, Cross, CrossMasked, Cut, Join, Set, Step, Texture};
        const LOOP: &std::ffi::CStr = ash::ext::attachment_feedback_loop_layout::NAME;
        const ORDER: &std::ffi::CStr = ash::ext::rasterization_order_attachment_access::NAME;
        // The draws, and the barriers inside the rendering where a read waits on one: with no order
        // given, and under the driver-bug row.
        const PASSES: [(&[Chain], [u64; 2]); 19] = [
            // Another colour's writes, and the same colour's.
            (&[Set(0), Step(1)], [0, 0]),
            (&[Set(0), Step(0)], [1, 1]),
            (&[Set(1), Step(1)], [1, 1]),
            (&[Set(1), Cross], [1, 1]),
            // A read that waits on nothing leaves what the draw before it wrote waiting.
            (&[Set(0), Step(1), Step(0)], [1, 1]),
            (&[Set(0), Step(1), Step(1), Step(0)], [1, 1]),
            // One barrier orders both colours, and nothing after it.
            (&[Set(0), Set(1), Step(0), Step(1)], [1, 1]),
            (&[Set(0), Step(0), Step(0)], [2, 1]),
            (&[Set(0), Both, Both], [2, 1]),
            (&[Set(1), Cross, Step(1), Both], [2, 1]),
            // The barrier before a write of a colour an earlier draw read orders no later read.
            (&[Set(0), CrossMasked, Set(1), Step(0)], [2, 2]),
            // A memory barrier owes a colour's read one, and a texture's read waits on it alone.
            (&[Set(0), Barrier, Step(1)], [1, 0]),
            (&[Set(0), Barrier, Texture, Step(1)], [2, 1]),
            // The third draw and the fourth take the short path, the fourth with another state.
            (&[Set(0), Set(0), Set(0), Set(1), Step(1)], [1, 1]),
            // Behind a cut nothing is owed but what the draws there wrote.
            (&[Set(0), Cut, Step(0)], [0, 0]),
            (&[Set(0), Cut, Set(1), Step(0), Step(1)], [1, 1]),
            // An encoder that goes on in a rendering owes what its draws wrote, and reads as after a
            // memory barrier.
            (&[Set(0), Join, Step(0)], [1, 1]),
            (&[Set(0), Join, Step(1)], [1, 0]),
            (&[Set(0), Step(1), Join, Step(1), Step(0)], [1, 1]),
        ];
        let fixture = crate::tests::draw::on_device::library(
            &fixtures_dir().join("forms").join("chained_reads.ll"),
        );
        let made = |fragment: &str, masked: bool| {
            let function = |name: &str| {
                StageSource::Function(FunctionDescriptor::new(
                    fixture.function(name).expect("the function"),
                ))
            };
            let mut d = RenderPipelineDescriptor::new(function("chain_whole"));
            d.fragment = Some(function(fragment));
            for color in d.color_attachments.iter_mut().take(2) {
                let mut c = ColorAttachmentDescriptor::new(PixelFormat::R32Uint);
                if masked {
                    c.write_mask = ColorWriteMask::NONE;
                }
                *color = Some(c);
            }
            d
        };
        let views: [fn() -> DeviceOptions; 4] = [
            DeviceOptions::default,
            || DeviceOptions {
                without: &[LOOP],
                ..DeviceOptions::default()
            },
            || DeviceOptions {
                without: &[LOOP, ORDER],
                ..DeviceOptions::default()
            },
            || DeviceOptions {
                without: &[LOOP],
                driver_bugs: &[DriverBug::RasterOrderWrites],
                ..DeviceOptions::default()
            },
        ];
        for view in views {
            each_device_with(view, |name, _, device| {
                (device.grant_indices(IndexClass::Texture, 4096, 2))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let of = |fragment, masked| state(name, &device, &made(fragment, masked));
                let sets = ["chain_set_zero", "chain_set_one"].map(|name| of(name, false));
                let steps = ["chain_step_zero", "chain_step_one"].map(|name| of(name, false));
                let [cross, masked] = [false, true].map(|masked| of("chain_cross", masked));
                let [both, texture] = ["chain_both", "chain_texture"].map(|name| of(name, false));
                let colors = [4096, 4097].map(|i| readable(&device, PixelFormat::R32Uint, 1, i));
                let queue = device.new_command_queue(4).expect("a queue");
                let has = &device.core().capabilities;
                let row = device.core().has_bug(DriverBug::RasterOrderWrites);
                let waits = !has.feedback_loop
                    && (!has.raster_order || row)
                    && colors.iter().all(|color| color.takes_input());
                let switch = u64::from(device.core().has_bug(DriverBug::InputAttachmentReads));
                let filled = |word: u32| word.to_le_bytes().repeat((SIDE * SIDE) as usize);
                for (draws, barriers) in PASSES {
                    let mut held = [1, 2];
                    for (color, word) in colors.iter().zip(held) {
                        put(color, 0, 0, &filled(word));
                    }
                    let before = device.counters().metrics();
                    let mut command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut d = RenderPassDescriptor::default();
                    for (c, color) in d.color_attachments.iter_mut().zip(&colors) {
                        c.texture = Some(color.clone());
                        c.load_action = LoadAction::Load;
                        c.store_action = StoreAction::Store;
                    }
                    let mut encoder = (command_buffer.render_command_encoder(&d))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let ok = |result: Result<(), Error>| {
                        result.unwrap_or_else(|e| panic!("{name}: {draws:?}: {e}"));
                    };
                    // A texture of the pass that is bound takes each draw off the short path.
                    if draws.contains(&Texture) {
                        ok(encoder.set_fragment_texture(Some(&colors[0]), 0));
                    }
                    for (draw, word) in draws.iter().zip(11_u32..) {
                        let [zero, one] = held;
                        let step = |under: u32, by: u32| under * by + word;
                        let drawn = match *draw {
                            Set(color) => {
                                held[color] = word;
                                &sets[color]
                            }
                            Step(color) => {
                                held[color] = step(held[color], 5);
                                &steps[color]
                            }
                            Cross => {
                                held[0] = step(one, 3);
                                &cross
                            }
                            CrossMasked => &masked,
                            Both => {
                                held = [step(zero, 5) + one, one * 7 + zero];
                                &both
                            }
                            Texture => {
                                held[1] = step(zero, 9);
                                &texture
                            }
                            Barrier => {
                                ok(encoder.memory_barrier());
                                continue;
                            }
                            Cut => {
                                let next = queue.command_buffer().expect("a command buffer");
                                let cut = matches!(encoder.continue_in(&next), Ok(PassCut::Cut));
                                assert!(cut, "{name}: {draws:?}: not cut");
                                ok(std::mem::replace(&mut command_buffer, next).commit());
                                continue;
                            }
                            Join => {
                                encoder.end_encoding();
                                encoder = (command_buffer.render_command_encoder(&d))
                                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                                continue;
                            }
                        };
                        ok(encoder.set_render_pipeline_state(drawn));
                        ok(encoder.set_fragment_bytes(&word.to_le_bytes(), 0));
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    }
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    let after = device.counters().metrics();
                    for (color, word) in colors.iter().zip(held) {
                        assert_eq!(read(color, 4), filled(word), "{name}: {draws:?}");
                    }
                    if waits {
                        // Where the first read switches the pass's form, a global barrier around
                        // the rendering's end takes the place of its own.
                        let ends = after.rendering_interrupts - before.rendering_interrupts;
                        let within = after.in_pass_barriers - before.in_pass_barriers;
                        let barriers = barriers[usize::from(has.raster_order)];
                        assert!(
                            ends <= 2 * switch,
                            "{name}: {draws:?}: {ends} renderings ended"
                        );
                        assert!(
                            within <= barriers && within + ends >= barriers,
                            "{name}: {draws:?}: {within} barriers inside the rendering, not \
                             {barriers}"
                        );
                    }
                }
                println!(
                    "in_place_reads_by_colour: {name}: loop {}, ordered {}, row {row}, barriers counted \
                     {waits}",
                    has.feedback_loop, has.raster_order
                );
            });
        }
    }
}

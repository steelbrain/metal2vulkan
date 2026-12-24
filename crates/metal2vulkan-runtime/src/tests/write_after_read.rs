//! A draw writes a colour that the draw before it read at its fragments' own pixels, under a
//! device cfg, on every device of the cfg's kind and, where it has the attachment feedback loop,
//! again through the view without it: the earlier draw reads what lay there before the later one's
//! colour, as Metal orders a colour read (`[[color(n)]]`) and, across a memory barrier, a texture's
//! read before a later draw's fragments.
//!
//! The reading draw stores what it read in another colour, or in a buffer with no colour written.
//! Vulkan's rasterization order holds the "blending, logic operations, and color writes" of a
//! sample, not the reads of a fragment shader (vkspec 1.4.366, 34.3 and Fragment Shading), so the
//! runtime records one by-region barrier before the later draw where the reading one wrote no
//! colour, and none where it wrote one, whose own colour write its read goes before. The functions,
//! of the owned fixture `engine/slow_reads`, read after a loop whose length a buffer gives, so the
//! later draw's short one has the time to overtake them where a device lets it.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{each_device_and_without, Without};
    use crate::tests::draw::on_device::{floats, library, state};
    use crate::tests::labels::Label;
    use crate::tests::skips::skipped;
    use crate::{
        ColorAttachmentDescriptor, Device, Error, FunctionDescriptor, IndexClass, Library,
        LoadAction, MemoryClass, PixelFormat, PrimitiveType, Region, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, StageSource, StorageMode, StoreAction,
        Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::engine_dir;

    /// The targets' side, in pixels: a draw over the whole target fills a GPU with fragments.
    const WIDTH: u32 = 256;
    /// The reading functions' loop length.
    const ROUNDS: u32 = 2048;
    /// The passes of one reading function, each pair of draws in one.
    const PASSES: u32 = 32;
    /// `rasterSampleCount` of the multisampled pass.
    const SAMPLES: u32 = 4;

    /// How a reading function reads colour 0 and where it stores what it read.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Reads {
        /// `[[color(0)]]`, into colour 1.
        FetchBeside,
        /// The same, its tests before the function.
        FetchBesideEarly,
        /// `[[color(0)]]`, into a buffer, no colour written.
        FetchStored,
        /// The same, its tests before the function.
        FetchStoredEarly,
        /// `[[color(0)]]`, into a buffer and into colour 1, whose write mask is none.
        FetchMasked,
        /// Through a texture at its own pixel, into colour 1, a memory barrier after the draw.
        TextureBeside,
    }

    impl Reads {
        const ALL: [Reads; 6] = [
            Reads::FetchBeside,
            Reads::FetchBesideEarly,
            Reads::FetchStored,
            Reads::FetchStoredEarly,
            Reads::FetchMasked,
            Reads::TextureBeside,
        ];

        /// Whether it stores what it read in the buffer.
        fn stores(self) -> bool {
            use Reads::{FetchMasked, FetchStored, FetchStoredEarly};
            matches!(self, FetchStored | FetchStoredEarly | FetchMasked)
        }

        fn function(self) -> &'static str {
            match self {
                Reads::FetchBeside => "slow_fetch_beside",
                Reads::FetchBesideEarly => "slow_fetch_beside_early",
                Reads::FetchStored => "slow_fetch_stored",
                Reads::FetchStoredEarly => "slow_fetch_stored_early",
                Reads::FetchMasked => "slow_fetch_both",
                Reads::TextureBeside => "slow_read_beside",
            }
        }
    }

    /// `slow_whole` with `fragment`, into two `RGBA8Unorm` colours.
    fn descriptor(library: &Library, fragment: &str) -> RenderPipelineDescriptor {
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("slow_whole"));
        d.fragment = Some(function(fragment));
        for color in d.color_attachments.iter_mut().take(2) {
            *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        }
        d
    }

    /// A `WIDTH` by `WIDTH` `RGBA8Unorm` target shaders read, at `index`.
    fn target(name: &str, device: &Device, index: u32) -> Texture {
        let format = PixelFormat::RGBA8Unorm;
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, WIDTH);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture(&d, Some(index))).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The colour pass `at`'s solid draw writes, its two low bytes `at`'s, so no two passes in a
    /// row write one colour.
    fn written(at: u32) -> [u8; 4] {
        [(at * 37 % 256) as u8, (at % 256) as u8, 255, 255]
    }

    #[test]
    fn every_device_reads_a_colour_in_place_before_a_later_draw_writes_it() {
        let library = library(&engine_dir().join("slow_reads.ll"));
        let test = Label::WriteAfterRead;
        each_device_and_without(test, Without::FeedbackLoop, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let looped = device.core().capabilities.feedback_loop;
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let solid = state(name, &device, &descriptor(&library, "slow_solid"));
            let color = target(name, &device, 4096);
            let beside = target(name, &device, 4097);
            let bytes = u64::from(WIDTH * WIDTH * 4);
            let block = device
                .take_block(MemoryClass::Shared, bytes)
                .expect("a block");
            let stored = (device.new_buffer(block.id, 0, bytes, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let row = u64::from(WIDTH * 4);
            let whole = Region {
                origin: [0; 3],
                size: [WIDTH, WIDTH, 1],
            };
            let rounds: Vec<u8> = [ROUNDS, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
            // Every reading function's passes run before the first fault is told: the pixels that
            // read the later draw's colour, and those that read any other wrong one.
            let mut faults = Vec::new();
            for reads in Reads::ALL {
                let mut reading = descriptor(&library, reads.function());
                if reads == Reads::FetchMasked {
                    let beside = reading.color_attachments[1].as_mut().expect("colour 1");
                    beside.write_mask = ColorWriteMask::NONE;
                }
                let reading = state(name, &device, &reading);
                let (mut later, mut other) = (0u64, 0u64);
                let before = device.counters().metrics();
                for at in 0..=PASSES {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut d = RenderPassDescriptor::default();
                    for (c, texture) in d.color_attachments.iter_mut().zip([&color, &beside]) {
                        c.texture = Some(texture.clone());
                        c.load_action = LoadAction::Load;
                        c.store_action = StoreAction::Store;
                    }
                    let mut encoder = (command_buffer.render_command_encoder(&d))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    // Pass 0 writes the first colour alone.
                    if at > 0 {
                        ok(encoder.set_render_pipeline_state(&reading));
                        ok(encoder.set_fragment_bytes(&rounds, 0));
                        if reads.stores() {
                            ok(encoder.set_fragment_bytes(&WIDTH.to_le_bytes(), 1));
                            ok(encoder.set_fragment_buffer(Some(&stored), 0, 2));
                        }
                        if reads == Reads::TextureBeside {
                            ok(encoder.set_fragment_texture(Some(&color), 0));
                        }
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        if reads == Reads::TextureBeside {
                            ok(encoder.memory_barrier());
                        }
                    }
                    let solid_color = written(at).map(|byte| f32::from(byte) / 255.0);
                    ok(encoder.set_render_pipeline_state(&solid));
                    ok(encoder.set_fragment_bytes(&floats(&solid_color), 0));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    if at == 0 {
                        continue;
                    }
                    let mut seen = vec![0; bytes as usize];
                    if reads.stores() {
                        let contents = stored.contents().expect("a Shared buffer");
                        // SAFETY: the buffer is alive, `bytes` long, and no GPU work uses it.
                        seen.copy_from_slice(unsafe {
                            std::slice::from_raw_parts(contents.as_ptr(), bytes as usize)
                        });
                    } else {
                        ok(beside.get_bytes(&mut seen, row, bytes, whole, 0, 0));
                    }
                    for &texel in seen.as_chunks::<4>().0 {
                        match texel {
                            _ if texel == written(at - 1) => {}
                            _ if texel == written(at) => later += 1,
                            _ => other += 1,
                        }
                    }
                }
                let after = device.counters().metrics();
                println!(
                    "write_after_read: {name}: {}, the loop {looped}: {PASSES} passes of {} \
                     pixels: {later} read the later draw's colour, {other} another; {} reads \
                     through the loop, {} in place, {} barriers inside the rendering",
                    reads.function(),
                    WIDTH * WIDTH,
                    after.attachment_loop_reads - before.attachment_loop_reads,
                    after.attachment_in_place_reads - before.attachment_in_place_reads,
                    after.in_pass_barriers - before.in_pass_barriers,
                );
                // One before the later draw of each pass whose reading draw wrote no colour. A tile
                // image's read is in rasterization order with the attachment's writes.
                let owes = reads.stores() && !device.core().capabilities.tile_image_color_read;
                assert_eq!(
                    after.in_pass_barriers - before.in_pass_barriers,
                    if owes { u64::from(PASSES) } else { 0 },
                    "{name}: barriers inside the rendering, {}",
                    reads.function(),
                );
                assert_eq!(
                    after.colorless_attachment_reads - before.colorless_attachment_reads,
                    if reads.stores() { u64::from(PASSES) } else { 0 },
                    "{name}: reads by draws that write no colour, {}",
                    reads.function(),
                );
                if later + other > 0 {
                    faults.push((reads.function(), later, other));
                }
            }
            assert!(
                faults.is_empty(),
                "{name}: pixels that read the later draw's colour, or another: {faults:?}"
            );
        });
    }

    /// The barriers of a pass, counted: which draw pays for a colour read by a draw that wrote
    /// none.
    #[test]
    fn every_device_orders_a_colour_read_before_the_first_draw_that_writes_that_colour() {
        let library = library(&engine_dir().join("slow_reads.ll"));
        let test = Label::WriteAfterReadBarriers;
        each_device_and_without(test, Without::FeedbackLoop, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let tiled = device.core().capabilities.tile_image_color_read;
            // The state of `function` over colours of `samples` samples, colour 1's write mask none
            // where `masked`.
            let made = |function, masked, samples| {
                let mut d = descriptor(&library, function);
                d.raster_sample_count = samples;
                if masked {
                    let beside = d.color_attachments[1].as_mut().expect("colour 1");
                    beside.write_mask = ColorWriteMask::NONE;
                }
                state(name, &device, &d)
            };
            let [stored, beside, solid] = ["slow_fetch_stored", "slow_fetch_beside", "slow_solid"]
                .map(|function| made(function, false, 1));
            let sampled = made("slow_read_beside", true, 1);
            let colors = [4096, 4097].map(|index| target(name, &device, index));
            let bytes = u64::from(WIDTH * WIDTH * 4);
            let block = device
                .take_block(MemoryClass::Shared, bytes)
                .expect("a block");
            let buffer = (device.new_buffer(block.id, 0, bytes, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            // The barriers of a pass over `colors` that draws each of `draws`, a memory barrier
            // where one is `None`: those inside its rendering, and all.
            let barriers = |colors: &[Texture; 2], draws: &[Option<&RenderPipelineState>]| {
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut d = RenderPassDescriptor::default();
                for (c, texture) in d.color_attachments.iter_mut().zip(colors) {
                    c.texture = Some(texture.clone());
                    c.load_action = LoadAction::Load;
                    c.store_action = StoreAction::Store;
                }
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_fragment_bytes(&[0; 16], 0));
                ok(encoder.set_fragment_bytes(&WIDTH.to_le_bytes(), 1));
                ok(encoder.set_fragment_buffer(Some(&buffer), 0, 2));
                ok(encoder.set_fragment_texture(Some(&colors[0]), 0));
                for draw in draws {
                    match draw {
                        Some(state) => {
                            ok(encoder.set_render_pipeline_state(state));
                            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        }
                        None => ok(encoder.memory_barrier()),
                    }
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let after = device.counters().metrics();
                [
                    after.in_pass_barriers - before.in_pass_barriers,
                    after.barriers - before.barriers,
                ]
            };
            let inside = |draws: &[Option<&RenderPipelineState>]| barriers(&colors, draws)[0];
            let fetches = u64::from(!tiled);
            // The next draw that writes the colour pays, once.
            assert_eq!(
                inside(&[Some(&stored), Some(&solid), Some(&solid)]),
                fetches,
                "{name}: two draws of the colour after its read"
            );
            // A draw that writes the other colour alone pays nothing for it. This one fetches the
            // colour itself, after an earlier draw, and records the barrier that read owes, where
            // its pipeline does not order the read after that draw.
            let ordered = !device.core().capabilities.feedback_loop
                && device.core().capabilities.raster_order;
            let fetched = u64::from(!tiled && !ordered);
            assert_eq!(
                inside(&[Some(&stored), Some(&beside)]),
                fetched,
                "{name}: a draw of the other colour after the read"
            );
            assert_eq!(
                inside(&[Some(&stored), Some(&beside), Some(&solid)]),
                fetched + fetches,
                "{name}: a draw of the other colour, then one of the colour"
            );
            // A texture's read is ordered by a memory barrier alone.
            assert_eq!(
                inside(&[Some(&sampled), Some(&solid)]),
                0,
                "{name}: a texture's read, with no memory barrier"
            );
            assert_eq!(
                inside(&[Some(&sampled), None, Some(&solid)]),
                1,
                "{name}: a texture's read, a memory barrier and a draw of the colour"
            );
            // In a multisampled pass, whose regions order no read of a pixel, through the loop:
            // the rendering ended around a global barrier.
            if !device.core().capabilities.feedback_loop || tiled {
                skipped(name, "reads no colour through the feedback loop");
                return;
            }
            let colors = [4098, 4099].map(|index| {
                let format = PixelFormat::RGBA8Unorm;
                let mut d =
                    TextureDescriptor::new(TextureType::Type2DMultisample, format, WIDTH, WIDTH);
                d.sample_count = SAMPLES;
                d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Private;
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            let [stored, solid] =
                ["slow_fetch_stored", "slow_solid"].map(|function| made(function, false, SAMPLES));
            // The colours' first pass alone waits on their upload.
            barriers(&colors, &[Some(&solid)]);
            let [none, read] = barriers(&colors, &[Some(&stored)]);
            let [inside, written] = barriers(&colors, &[Some(&stored), Some(&solid)]);
            assert_eq!(
                (none, inside, written),
                (0, 0, read + 1),
                "{name}: the barriers of a multisampled pass"
            );
        });
    }
}

//! A draw that reads, through a texture, the colour target its own pass renders, where that target
//! is a texture over a Shared buffer laid in place: a linear image on the buffer's memory, at the
//! buffer's pitch (rule 3's form). Metal reads any render target so. On a device that reads
//! attachments, the draw reads it through the attachment feedback loop where the device has the
//! loop and its linear image query takes the feedback usage; on a device without the loop, at the
//! fragment's own pixel, through the pass's input attachment where its linear image query takes
//! the input usage; else through a copy into its shadow, as it reads a texture of an image of its
//! own.
//!
//! `examples/runtime_examples`' `own_pixel_fragment` reads the attachment at the fragment's own
//! pixel, `first_texel_fragment` at the first texel, and `colored_fragment` writes the vertices'
//! colour. `llvm-as` assembles them; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{descriptor, examples, floats, run, state, Buffers, BLUE};
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, Error, IndexClass, LoadAction, MemoryClass, PixelFormat, PrimitiveType,
        RenderPassDescriptor, StorageMode, StoreAction, TextureDescriptor, TextureType,
        TextureUsage,
    };

    /// The target's rows.
    const HEIGHT: u32 = 8;
    /// The buffer's offset in its block: a multiple of every answer and memory alignment.
    const AT: u64 = 65_536;
    /// The bytes the buffer holds past the target's rows, which no texel reaches.
    const TAIL: u64 = 65_536;
    /// What the bytes past each row and past the rows hold: the host's, kept.
    const SENTINEL: u8 = 0xC3;
    /// Every texel at the pass's end: blue read through the texture, plus green.
    const READ_PLUS_GREEN: [u8; 4] = [0, 255, 255, 255];

    /// The buffer's bytes.
    fn held(buffer: &Buffer) -> Vec<u8> {
        let contents = buffer.contents().expect("Shared");
        // SAFETY: the buffer's bytes, which no command writes while the test reads them.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }.to_vec()
    }

    /// For a shader-read render target over a Shared buffer, of a width whose rows are a whole
    /// number of the device's linear alignment answer (8 texels at least), `HEIGHT` rows at that
    /// pitch, the rest of the buffer the sentinel: a pass that clears it to black draws, reading
    /// the target at its own pixel and at the first texel, then blue over it, then, after a
    /// memory barrier, each pixel read plus green. Each texel is then blue plus green in the
    /// buffer at its pitch, and every other byte of the buffer the sentinel. In place, both
    /// reading draws read it through the feedback loop
    /// (`Metrics::attachment_loop_reads` grows by 2, nothing copied) or through its shadow (the
    /// first draw clears the shadow, the one after the barrier copies the target into it:
    /// `Metrics::attachment_read_copies` grows by 1); a device without the loop reads the own
    /// pixel in place through the pass's input attachment where the linear image took the input
    /// usage (`Metrics::attachment_in_place_reads` grows by 2, nothing copied), and through the
    /// shadow else. Where the device lays the target in a copy, the target reads as any texture of
    /// an image of its own. Each device prints which.
    #[test]
    fn every_device_reads_its_target_over_a_buffer_in_place_through_a_texture() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let first = descriptor(&library, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::OverReads, |name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let width = u32::try_from((answer / 4).max(8)).expect("a width");
            let pitch = u64::from(width) * 4;
            let rows = u64::from(HEIGHT) * pitch;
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
            for (case, (reading, index)) in
                [("own pixel", (&own, 4096)), ("first texel", (&first, 4097))]
            {
                let reading = state(name, &device, reading);
                let block = (device.take_block(MemoryClass::Shared, AT + rows + TAIL))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let buffer = (device.new_buffer(block.id, AT, rows + TAIL, None))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let contents = buffer.contents().expect("Shared");
                // SAFETY: the buffer holds `rows + TAIL` bytes, and no command reads them yet.
                unsafe {
                    contents
                        .as_ptr()
                        .write_bytes(SENTINEL, (rows + TAIL) as usize)
                };
                let mut d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    width,
                    HEIGHT,
                );
                d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Shared;
                let color = (buffer.new_texture(&d, Some(index), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name} {case}: {error}"));
                let in_place = color.copied_over().is_none();
                // The upload that moves the new target to its home layout, in a submission apart.
                let upload = queue.command_buffer().expect("a command buffer");
                (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
                run(name, &upload);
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
                run(name, &command_buffer);
                let after = counters.metrics();
                let loop_reads = after.attachment_loop_reads - before.attachment_loop_reads;
                let copies = after.attachment_read_copies - before.attachment_read_copies;
                let in_place_reads =
                    after.attachment_in_place_reads - before.attachment_in_place_reads;
                let form = match (loop_reads, in_place_reads, copies) {
                    (2, 0, 0) => "the feedback loop",
                    (0, 2, 0) => "its input attachment",
                    (0, 0, 1) => "its shadow",
                    counts => panic!("{name} {case}: loop, in-place reads and copies {counts:?}"),
                };
                // Without the loop, the read at the fragment's own pixel goes in place where the
                // target's image took the input usage, its linear image's included; every other
                // read through the shadow.
                let inputs = !looped && case == "own pixel" && color.takes_input();
                assert_eq!(
                    (in_place_reads == 2, looped || inputs || copies == 1),
                    (inputs, true),
                    "{name} {case}: a device without the loop reads in place where the target \
                     takes the input usage, else through the shadow"
                );
                assert_eq!(
                    color.looped(),
                    loop_reads == 2,
                    "{name} {case}: the texture's form, its draws'"
                );
                let mut want = vec![SENTINEL; (rows + TAIL) as usize];
                for y in 0..u64::from(HEIGHT) {
                    let at = (y * pitch) as usize;
                    let (texels, _) = want[at..at + width as usize * 4].as_chunks_mut::<4>();
                    texels.fill(READ_PLUS_GREEN);
                }
                let bytes = held(&buffer);
                let wrong = (bytes.iter().zip(&want)).filter(|(a, b)| a != b).count();
                assert!(
                    wrong == 0,
                    "{name} {case}: {wrong} bytes of the buffer differ; first texels {:?}, want \
                     {:?}",
                    &bytes[..8],
                    &want[..8]
                );
                println!(
                    "over_reads: {name} {case}: {width}x{HEIGHT} at pitch {pitch}, {}, read \
                     through {form} (loop reads {loop_reads}, in place {in_place_reads}, copies \
                     {copies}); every texel blue read plus green, every other byte kept",
                    match in_place {
                        true => "in place",
                        false => "copied",
                    }
                );
                drop((color, command_buffer, buffer));
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            drop(queue);
        });
    }
}

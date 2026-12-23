//! A draw that reads, through a texture view of another format than its texture's, the attachment
//! its own pass renders through that view: an `RGBA8Unorm` render target shaders read, made for
//! views of other formats (`PixelFormatView`), and its `RGBA8Unorm_sRGB` view at an index, the
//! pass's colour attachment and the draw's texture. On a device with the attachment feedback loop
//! the draw reads it in the feedback layout, through the pass's attachment view of the view's
//! format, which Vulkan asks to carry the feedback usage, an attachment usage, and the sampled or
//! input attachment usage (`VUID-VkRenderingAttachmentInfo-imageView-10780`); on one without it,
//! in place, through the pass's input attachment of the view, as the view is both the texture and
//! the attachment and its read is the fragment's own pixel, where the image takes the input
//! usage, else through the image's shadow.
//!
//! Under a device cfg, on every device of the cfg's kind: a pass that clears the view to black
//! draws, reading it at its own pixel, then blue over it, then, after a memory barrier, each pixel
//! read plus green. Both reading draws read through the loop where the device has it
//! (`Metrics::attachment_loop_reads` grows by 2, nothing copied), else in place
//! (`Metrics::attachment_in_place_reads` grows by 2, nothing copied), else through the shadow,
//! whose image keeps the texture's format: clearing the `RGBA8Unorm_sRGB` view to black writes the
//! exact same zero RGB / opaque alpha bytes as clearing the `RGBA8Unorm` shadow directly, so only
//! the draw after the barrier copies (`Metrics::attachment_read_copies` grows by 1), and every
//! texel is blue plus green. The Khronos
//! validation layer, under which every device test runs, reports an attachment view in the
//! feedback layout made without the sampled usage.
//!
//! `examples/runtime_examples`' `own_pixel_fragment` reads the attachment at the fragment's own
//! pixel and `colored_fragment` writes the vertices' colour. `llvm-as` assembles them; without it
//! the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, read, run, state, target, Buffers, BLUE,
    };
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Error, IndexClass, LoadAction, PixelFormat, PrimitiveType, RenderPassDescriptor,
        StoreAction, TextureType, TextureUsage,
    };

    /// What each pixel read adds after the barrier: green, no alpha.
    const PLUS_GREEN: [f32; 4] = [0.0, 1.0, 0.0, 0.0];
    /// Every texel at the pass's end: blue read through the view, plus green.
    const READ_PLUS_GREEN: [u8; 4] = [0, 255, 255, 255];

    /// For a shader-read `RGBA8Unorm` render target made for views of other formats and its
    /// `RGBA8Unorm_sRGB` view at an index: a pass over the view that clears it to black draws,
    /// reading the view at its own pixel, then blue over it, then, after a memory barrier, each
    /// pixel read plus green. Both reading draws read through the feedback loop
    /// (`Metrics::attachment_loop_reads` grows by 2, nothing copied) or through the shadow, which
    /// keeps the `RGBA8Unorm` format: the black clear clears the shadow directly, so only the draw
    /// after the barrier copies into it (`Metrics::attachment_read_copies` grows by 1); a device
    /// without the loop takes the shadow.
    /// Every texel is then blue plus green. Each device prints which.
    #[test]
    fn every_device_reads_its_attachment_through_a_view_of_another_format() {
        let Some(library) = examples() else {
            return;
        };
        let format = PixelFormat::RGBA8UnormSRGB;
        let plain = descriptor(&library, "colored_fragment", format);
        let own = descriptor(&library, "own_pixel_fragment", format);
        each_device(Label::ViewLoopReads, |name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let reading = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            // Three triangles over the whole target, their colours none, blue and green.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 3].concat()));
            let colors: Vec<f32> = [[0.0; 4], BLUE, PLUS_GREEN]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let texture = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::SHADER_READ
                    | TextureUsage::RENDER_TARGET
                    | TextureUsage::PIXEL_FORMAT_VIEW,
            );
            let view =
                (texture.new_texture_view(format, TextureType::Type2D, 0..1, 0..1, Some(4096)))
                    .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let c = &mut pass.color_attachments[0];
            c.texture = Some(view.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::Store;
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_fragment_texture(Some(&view), 0));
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
            let in_place = after.attachment_in_place_reads - before.attachment_in_place_reads;
            let form = match (loop_reads, in_place, copies) {
                (2, 0, 0) => "the feedback loop",
                (0, 2, 0) => "its input attachment",
                (0, 0, 1) => "its shadow",
                counts => panic!("{name}: loop, in-place reads and copies {counts:?}"),
            };
            assert_eq!(
                in_place == 2,
                !looped && texture.takes_input(),
                "{name}: a device without the loop reads in place where the image takes the input \
                 usage, else through the shadow"
            );
            assert_eq!(
                view.looped(),
                loop_reads == 2,
                "{name}: the view's form, its draws'"
            );
            let texels = read(&texture, 4);
            let wrong = (texels.chunks(4))
                .filter(|texel| *texel != READ_PLUS_GREEN)
                .count();
            assert!(
                wrong == 0,
                "{name}: {wrong} texels are not {READ_PLUS_GREEN:?}; the first {:?}",
                &texels[..4]
            );
            println!(
                "view_loop_reads: {name}: an RGBA8Unorm_sRGB view of an RGBA8Unorm target read \
                 through {form} (the device has the loop: {looped}; loop reads {loop_reads}, \
                 in place {in_place}, copies {copies}); every texel blue read plus green"
            );
            drop((view, texture, command_buffer, queue));
        });
    }
}

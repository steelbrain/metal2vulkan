//! A draw that reads, through a view, a level of an image that its pass renders at its second
//! attachment of that image and not at its first: an 8 by 8 `RGBA8Unorm` pyramid of four levels,
//! its view of levels 2 and 3, and a pass that renders level 1 as colour attachment 0 and level 2
//! as colour attachment 1, which the state's write mask keeps the draw from writing.
//!
//! Under a device cfg, on every device of the cfg's kind: the draw, which samples the view's first
//! level (the image's level 2), is refused as a read of a texture whose image two attachments of
//! its pass render (`AttachmentReadCause::SharedImage`), as a read that reaches the first of them
//! is; and a pass that renders level 1 alone draws through the same view, which reaches none of
//! its attachments, and reads level 2 as it was before the pass.
//!
//! `examples/runtime_examples`' `first_level_fragment` samples the first level of its texture.
//! `llvm-as` assembles it; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, pass, run, vertices, Buffers, CONSTEXPR, GREEN,
    };
    use crate::tests::labels::Label;
    use crate::{
        AttachmentReadCause, ColorAttachmentDescriptor, DrawKind, Error, Gap, IndexClass,
        LoadAction, PixelFormat, PrimitiveType, Region, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, StorageMode, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use metal2vulkan::metal::ColorWriteMask;

    /// The draw that samples level 2 through a view while the pass renders levels 1 and 2 is
    /// refused; the one while it renders level 1 alone draws level 2's texels.
    #[test]
    fn every_device_refuses_a_view_that_reaches_a_later_attachment_of_its_image() {
        let Some(library) = examples() else {
            return;
        };
        const LEVELS: u32 = 4;
        const WIDTH: u32 = 1 << (LEVELS - 1);
        let format = PixelFormat::RGBA8Unorm;
        let alone = descriptor(&library, "first_level_fragment", format);
        let mut beside = descriptor(&library, "first_level_fragment", format);
        let mut masked = ColorAttachmentDescriptor::new(format);
        masked.write_mask = ColorWriteMask::NONE;
        beside.color_attachments[1] = Some(masked);
        each_device(Label::LaterAttachmentReads, |name, _, device| {
            for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
                device.grant_indices(class, first, 4).expect("a grant");
            }
            let make = |d: &RenderPipelineDescriptor| {
                (device.new_render_pipeline_state(d, |_| Ok(vec![CONSTEXPR]))).expect("a pipeline")
            };
            let (alone, beside) = (make(&alone), make(&beside));
            let mut td = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, WIDTH);
            td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            td.storage_mode = StorageMode::Shared;
            td.mipmap_level_count = LEVELS;
            let chain = device.new_texture(&td, Some(4096)).expect("a pyramid");
            let view =
                (chain.new_texture_view(format, TextureType::Type2D, 2..LEVELS, 0..1, Some(4097)))
                    .expect("a view of levels 2 and 3");
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            // Level 2 green, every other level black.
            for level in 0..LEVELS {
                let mut clear = pass(&chain, None);
                clear.color_attachments[0].level = level;
                if level == 2 {
                    let [r, g, b, a] = GREEN.map(f64::from);
                    clear.color_attachments[0].clear_color = crate::ClearColor::new(r, g, b, a);
                }
                cb.render_command_encoder(&clear)
                    .expect("a clear")
                    .end_encoding();
            }
            // A pass of one draw of the white triangle over the whole target, sampling the view.
            let draw = |at: &RenderPassDescriptor, pipeline: &RenderPipelineState| {
                let mut e = cb.render_command_encoder(at).expect("a pass");
                e.set_render_pipeline_state(pipeline).expect("pipeline");
                e.set_vertex_buffer(Some(&positions), 0, 0)
                    .expect("positions");
                e.set_vertex_buffer(Some(&colors), 0, 1).expect("colours");
                e.set_fragment_texture(Some(&view), 0).expect("the view");
                let drawn = e.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0);
                e.end_encoding();
                drawn
            };
            let counters = device.counters();
            // Level 1 as colour 0, cleared, and level 2 as colour 1, loaded.
            let mut both = pass(&chain, None);
            both.color_attachments[0].level = 1;
            both.color_attachments[1] = both.color_attachments[0].clone();
            both.color_attachments[1].level = 2;
            both.color_attachments[1].load_action = LoadAction::Load;
            let before = counters.metrics();
            let beside_drawn = draw(&both, &beside);
            let after = counters.metrics();
            println!(
                "{name}: feedback loop {}: the draw beside level 2's attachment {beside_drawn:?}, \
                 reads through the loop {}, copies into a shadow {}",
                device.core().feedback_loop,
                after.attachment_loop_reads - before.attachment_loop_reads,
                after.attachment_read_copies - before.attachment_read_copies,
            );
            // Level 1 alone: the view reaches no attachment of the pass.
            let mut one = pass(&chain, None);
            one.color_attachments[0].level = 1;
            let alone_drawn = draw(&one, &alone);
            run(name, &cb);
            assert!(
                matches!(
                    beside_drawn,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::AttachmentRead {
                            cause: AttachmentReadCause::SharedImage
                        }
                    }))
                ),
                "{name}: a draw that reads level 2 while colour attachment 1 renders it: \
                 {beside_drawn:?}"
            );
            alone_drawn.unwrap_or_else(|error| panic!("{name}: the draw beside level 1: {error}"));
            let side = WIDTH >> 1;
            let mut got = vec![0; (side * side * 4) as usize];
            let region = Region {
                origin: [0; 3],
                size: [side, side, 1],
            };
            (chain.get_bytes(
                &mut got,
                u64::from(side * 4),
                u64::from(side * side * 4),
                region,
                1,
                0,
            ))
            .expect("read level 1");
            assert!(
                got.as_chunks::<4>()
                    .0
                    .iter()
                    .all(|&texel| texel == [0, 255, 0, 255]),
                "{name}: level 1 {got:?}"
            );
        });
    }
}

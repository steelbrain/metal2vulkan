//! A draw that reads, through a view, a level of an image that its pass renders at its second
//! attachment of that image and not at its first: an 8 by 8 `RGBA8Unorm` pyramid of four levels,
//! its view of levels 2 and 3, and a pass that renders level 1 as colour attachment 0 and level 2
//! as colour attachment 1, which the state's write mask keeps the draw from writing.
//!
//! Under a device cfg, on every device of the cfg's kind: the draw, which samples the view's first
//! level (the image's level 2), draws through the feedback loop, and without it is refused as a
//! read through two levels of an image two attachments of its pass render
//! (`AttachmentReadCause::SharedImage`); and a pass that renders level 1 alone draws through the same view, which reaches none of
//! its attachments, and reads level 2 as it was before the pass.
//!
//! And three passes over the whole pyramid, on each device with the attachment feedback loop and
//! without it: the first renders level 1 and samples level 0; the second renders level 1 and clears
//! level 0 as colour attachment 1, and its draw that samples the pyramid draws level 0's cleared
//! texels through the loop and is refused without it; the third
//! renders level 2 and samples level 0 as the second left it. Without the loop a pass may keep the
//! levels the pass before it copied (`crate::shadow`), which a level only a later attachment
//! renders must not be among.
//!
//! And two passes over a pyramid in a heap, without the loop: the first renders a texture placed
//! over the pyramid's bytes as colour attachment 0 and the pyramid's level 1 as colour attachment 1,
//! and samples the pyramid; the second renders level 2 and samples it. The second copies every
//! level it samples again, as the first's draws wrote over them after its own copies.
//!
//! `examples/runtime_examples`' `first_level_fragment` samples the first level of its texture.
//! `llvm-as` assembles it; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, each_device_and_without, Without};
    use crate::tests::draw::on_device::{
        descriptor, examples, pass, run, vertices, Buffers, BLUE, CONSTEXPR, GREEN,
    };
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        AttachmentReadCause, ColorAttachmentDescriptor, DrawKind, Error, Gap, HeapRange,
        IndexClass, LoadAction, MemoryClass, PixelFormat, PrimitiveType, Region,
        RenderPassDescriptor, RenderPipelineDescriptor, RenderPipelineState, StorageMode,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::ColorWriteMask;

    /// The draw that samples level 2 through a view while the pass renders levels 1 and 2 draws
    /// through the feedback loop and is refused without it; the one while it renders level 1 alone
    /// draws level 2's texels.
    #[test]
    fn every_device_reads_a_later_attachment_of_its_image_through_the_loop_alone() {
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
                device.core().capabilities.feedback_loop,
                after.attachment_loop_reads - before.attachment_loop_reads,
                after.attachment_read_copies - before.attachment_read_copies,
            );
            // Level 1 alone: the view reaches no attachment of the pass.
            let mut one = pass(&chain, None);
            one.color_attachments[0].level = 1;
            let alone_drawn = draw(&one, &alone);
            run(name, &cb);
            assert!(
                (chain.looped() && beside_drawn.is_ok())
                    || matches!(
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

    /// The whole pyramid, sampled by a pass before and a pass after one that clears level 0 as its
    /// second attachment: the later pass reads the cleared texels, and a draw reads the pyramid
    /// while two attachments render it through the feedback loop alone.
    #[test]
    fn every_device_reads_a_level_the_pass_before_cleared_as_its_later_attachment() {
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
        each_device_and_without(
            Label::LaterAttachmentCleared,
            Without::FeedbackLoop,
            |name, _, device| {
                for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
                    device.grant_indices(class, first, 4).expect("a grant");
                }
                let make = |d: &RenderPipelineDescriptor| {
                    (device.new_render_pipeline_state(d, |_| Ok(vec![CONSTEXPR])))
                        .expect("a pipeline")
                };
                let (alone, beside) = (make(&alone), make(&beside));
                let mut td = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, WIDTH);
                td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                td.storage_mode = StorageMode::Shared;
                td.mipmap_level_count = LEVELS;
                let chain = device.new_texture(&td, Some(4096)).expect("a pyramid");
                let mut buffers = Buffers::new(&device);
                let (positions, colors) = vertices(&device, &mut buffers);
                let queue = device.new_command_queue(4).expect("a queue");
                let cb = queue.command_buffer().expect("a command buffer");
                let cleared = |level: u32, color: [f32; 4]| {
                    let mut at = pass(&chain, None);
                    let [r, g, b, a] = color.map(f64::from);
                    at.color_attachments[0].level = level;
                    at.color_attachments[0].clear_color = crate::ClearColor::new(r, g, b, a);
                    at
                };
                for level in 0..LEVELS {
                    cb.render_command_encoder(&cleared(level, BLUE))
                        .expect("a clear")
                        .end_encoding();
                }
                // A pass of one draw over the whole target, sampling level 0 of the pyramid.
                let draw = |at: &RenderPassDescriptor, pipeline: &RenderPipelineState| {
                    let mut e = cb.render_command_encoder(at).expect("a pass");
                    e.set_render_pipeline_state(pipeline).expect("pipeline");
                    e.set_vertex_buffer(Some(&positions), 0, 0)
                        .expect("positions");
                    e.set_vertex_buffer(Some(&colors), 0, 1).expect("colours");
                    e.set_fragment_texture(Some(&chain), 0)
                        .expect("the pyramid");
                    let drawn = e.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0);
                    e.end_encoding();
                    drawn
                };
                let before = draw(&cleared(1, [0.0; 4]), &alone);
                // Level 1 as colour 0 and level 0 as colour 1. The pass renders level 1's 4 by 4
                // pixels, which hold every texel of level 0 the third pass's draw samples.
                let mut both = cleared(1, [0.0; 4]);
                both.color_attachments[1] = cleared(0, GREEN).color_attachments[0].clone();
                let shared = draw(&both, &beside);
                let after = draw(&cleared(2, [0.0; 4]), &alone);
                run(name, &cb);
                println!(
                    "{name}: feedback loop {}: the draw beside level 0's attachment {shared:?}",
                    device.core().capabilities.feedback_loop
                );
                before.unwrap_or_else(|error| panic!("{name}: the draw before: {error}"));
                after.unwrap_or_else(|error| panic!("{name}: the draw after: {error}"));
                let side = WIDTH >> 2;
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
                    2,
                    0,
                ))
                .expect("read level 2");
                assert!(
                    (got.as_chunks::<4>().0.iter()).all(|&texel| texel == [0, 255, 0, 255]),
                    "{name}: level 0 as the pass before cleared it, sampled into level 2: {got:?}"
                );
                assert!(
                    (chain.looped() && shared.is_ok())
                        || matches!(
                            shared,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::AttachmentRead {
                                    cause: AttachmentReadCause::SharedImage
                                }
                            }))
                        ),
                    "{name}: a draw that samples the pyramid while the pass renders two of its \
                     levels: {shared:?}"
                );
            },
        );
    }
    /// A pass that renders over the bytes of the pyramid its draw samples keeps no level for the
    /// next pass, whichever attachment it is: the one placed over the bytes is colour attachment 0,
    /// before the pyramid's level.
    #[test]
    fn every_device_copies_a_heap_pyramid_again_after_a_pass_that_renders_over_its_bytes() {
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
        each_device_and_without(
            Label::LaterAttachmentOverHeap,
            Without::FeedbackLoop,
            |name, _, device| {
                for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
                    device.grant_indices(class, first, 4).expect("a grant");
                }
                let make = |d: &RenderPipelineDescriptor| {
                    (device.new_render_pipeline_state(d, |_| Ok(vec![CONSTEXPR])))
                        .expect("a pipeline")
                };
                let (alone, beside) = (make(&alone), make(&beside));
                let len = MemoryClass::Private.block_len();
                let block = (device.take_block(MemoryClass::Private, len)).expect("a block");
                let heap = HeapRange {
                    block: block.id,
                    offset: 0,
                    len,
                };
                let mut td = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, WIDTH);
                td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                td.storage_mode = StorageMode::Private;
                td.mipmap_level_count = LEVELS;
                let chain = (device.new_heap_texture(&td, Some(4096), heap, 0)).expect("a pyramid");
                td.mipmap_level_count = 1;
                let over = (device.new_heap_texture(&td, Some(4097), heap, 0))
                    .expect("a texture over its bytes");
                let mut buffers = Buffers::new(&device);
                let (positions, colors) = vertices(&device, &mut buffers);
                let queue = device.new_command_queue(4).expect("a queue");
                let cb = queue.command_buffer().expect("a command buffer");
                let counters = device.counters();
                // One draw over the whole target, sampling the pyramid; its copies into a shadow.
                let copies = |at: &RenderPassDescriptor, pipeline: &RenderPipelineState| {
                    let before = counters.metrics().attachment_read_copies;
                    let mut e = cb.render_command_encoder(at).expect("a pass");
                    e.set_render_pipeline_state(pipeline).expect("pipeline");
                    e.set_vertex_buffer(Some(&positions), 0, 0)
                        .expect("positions");
                    e.set_vertex_buffer(Some(&colors), 0, 1).expect("colours");
                    e.set_fragment_texture(Some(&chain), 0)
                        .expect("the pyramid");
                    (e.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0)).expect("a draw");
                    e.end_encoding();
                    counters.metrics().attachment_read_copies - before
                };
                let level = |level: u32| {
                    let mut at = pass(&chain, None);
                    at.color_attachments[0].level = level;
                    at
                };
                let mut both = pass(&over, None);
                both.color_attachments[1] = level(1).color_attachments[0].clone();
                // The rendered level is cleared in the shadow, not copied, so a full copy is of the
                // three others; one that kept the levels is of the level the pass before rendered.
                let kept = [copies(&level(1), &alone), copies(&level(2), &alone)];
                let over_it = [copies(&both, &beside), copies(&level(2), &alone)];
                run(name, &cb);
                println!(
                    "{name}: copies into the shadow, two passes over the pyramid {kept:?}, the \
                     first rendering over its bytes {over_it:?}"
                );
                let want = match device.core().capabilities.feedback_loop {
                    true => [[0, 0], [0, 0]],
                    false => [[3, 1], [3, 3]],
                };
                assert_eq!([kept, over_it], want, "{name}: the copies of each pass");
                drop((chain, over, buffers, queue));
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            },
        );
    }
}

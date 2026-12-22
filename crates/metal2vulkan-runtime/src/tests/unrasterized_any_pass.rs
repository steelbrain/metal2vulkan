//! A pipeline state whose rasterization is disabled draws in a pass of any attachments
//! (`RenderPipelineState::unrasterized`), under a device cfg on every device of the cfg's kind.
//!
//! A state of one colour, `RGBA8Unorm_sRGB`, at one sample, over `draw_bases_in_a_vertex_function`
//! (engine `rvc_draw_bases`), which stores four words a vertex and returns nothing. It draws in a
//! pass of that colour, in one of `RGBA8Unorm` and `Depth32Float` at four samples, in one with no
//! attachment at four samples, and in one of `RGBA8Unorm` and `R32Float`, between a draw of the
//! pass's own state over the whole pass and one over its top half, as the Metal probe
//! `unrasterized_draw_in_any_pass` draws it.
//!
//! - Every vertex's words are stored, and the attachment holds the two rasterized draws' colours.
//! - The state's own pass makes no content at encode. Each other shape makes one, at the state's
//!   first set, and none at a later pass of the last two shapes, which keys no descriptor and makes
//!   no `VkPipeline`.
//! - A state of the same colour that rasterizes is refused in each of the three other passes,
//!   `DrawKind::AttachmentFormats`.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        examples, library, read, run, state, target, vertices, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::{
        ColorAttachmentDescriptor, Device, DrawKind, Error, FunctionDescriptor, Gap, Library,
        LoadAction, PixelFormat, PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor,
        StageSource, StorageMode, StoreAction, Texture, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use metal2vulkan::metal::PrimitiveTopologyClass;
    use metal2vulkan_devtools::engine_dir;

    /// The points a pass's storing draw draws, a slot of four words each.
    const POINTS: u32 = 8;

    /// The passes: what each attaches, the colours and the depth, and its samples.
    const PASSES: [(&str, &[PixelFormat], Option<PixelFormat>, u32); 4] = [
        ("the state's own", &[PixelFormat::RGBA8UnormSRGB], None, 1),
        (
            "another colour format, a depth and four samples",
            &[PixelFormat::RGBA8Unorm],
            Some(PixelFormat::Depth32Float),
            4,
        ),
        ("no attachment", &[], None, 4),
        (
            "two colours",
            &[PixelFormat::RGBA8Unorm, PixelFormat::R32Float],
            None,
            1,
        ),
    ];

    fn function(library: &Library, name: &str) -> StageSource {
        let function = library.function(name).expect("the function");
        StageSource::Function(FunctionDescriptor::new(function))
    }

    /// The example's state over `colors` and `depth` at `samples`.
    fn colored(
        library: &Library,
        colors: &[PixelFormat],
        depth: Option<PixelFormat>,
        samples: u32,
    ) -> RenderPipelineDescriptor {
        let mut d = RenderPipelineDescriptor::new(function(library, "colored_vertex"));
        d.fragment = Some(function(library, "colored_fragment"));
        for (at, format) in colors.iter().enumerate() {
            d.color_attachments[at] = Some(ColorAttachmentDescriptor::new(*format));
        }
        d.depth_format = depth;
        d.raster_sample_count = samples;
        d
    }

    /// The pass of `colors` and `depth` at `samples`, each cleared, and the single-sample texture
    /// its first colour ends in.
    fn pass(
        device: &Device,
        (colors, depth, samples): (&[PixelFormat], Option<PixelFormat>, u32),
    ) -> (RenderPassDescriptor, Option<Texture>) {
        let multisampled = |format| {
            let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
            d.sample_count = samples;
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{format:?}: {error}"))
        };
        let mut d = RenderPassDescriptor::default();
        let mut shown = None;
        for (at, format) in colors.iter().enumerate() {
            let single = target(device, *format, TextureUsage::RENDER_TARGET);
            let c = &mut d.color_attachments[at];
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::Store;
            c.texture = Some(single.clone());
            if samples > 1 {
                c.store_action = StoreAction::MultisampleResolve;
                c.texture = Some(multisampled(*format));
                c.resolve_texture = Some(single.clone());
            }
            shown.get_or_insert(single);
        }
        if let Some(format) = depth {
            d.depth_attachment.load_action = LoadAction::Clear;
            d.depth_attachment.texture = Some(multisampled(format));
        }
        if colors.is_empty() {
            d.render_target_width = SIDE;
            d.render_target_height = SIDE;
            d.default_raster_sample_count = samples;
        }
        (d, shown)
    }

    #[test]
    fn every_device_draws_an_unrasterized_state_in_a_pass_of_any_attachments() {
        let (Some(engine), Some(examples)) =
            (library(&engine_dir().join("rvc_draw_bases.ll")), examples())
        else {
            return;
        };
        let own = PASSES[0].1;
        let mut storing =
            RenderPipelineDescriptor::new(function(&engine, "draw_bases_in_a_vertex_function"));
        storing.color_attachments[0] = Some(ColorAttachmentDescriptor::new(own[0]));
        storing.rasterization_enabled = false;
        storing.input_primitive_topology = PrimitiveTopologyClass::Point;
        let rasterized = colored(&examples, own, None, 1);
        each_device(Label::UnrasterizedAnyPass, |name, _, device| {
            let [storing, rasterized] = [&storing, &rasterized].map(|d| state(name, &device, d));
            let beside = PASSES.map(|(_, colors, depth, samples)| {
                (!colors.is_empty())
                    .then(|| state(name, &device, &colored(&examples, colors, depth, samples)))
            });
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let fail = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // Each pass, then the last two again.
            let mut made = Vec::new();
            for at in [0, 1, 2, 3, 2, 3] {
                let (case, formats, depth, samples) = PASSES[at];
                let (descriptor, shown) = pass(&device, (formats, depth, samples));
                let out = buffers.of(&device, &[0u8; POINTS as usize * 16]);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&descriptor))
                    .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                if let Some(beside) = &beside[at] {
                    fail(encoder.set_render_pipeline_state(beside));
                    fail(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    fail(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    // The whole pass, blue.
                    fail(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                }
                fail(encoder.set_render_pipeline_state(&storing));
                fail(encoder.set_vertex_buffer(Some(&out), 0, 0));
                fail(encoder.draw_primitives(PrimitiveType::Point, 0, POINTS, 1, 0));
                fail(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                fail(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                if let Some(beside) = &beside[at] {
                    // The top half, green.
                    fail(encoder.set_render_pipeline_state(beside));
                    fail(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
                if at != 0 {
                    fail(encoder.set_render_pipeline_state(&rasterized));
                    let drawn = encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0);
                    assert!(
                        matches!(
                            drawn,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::AttachmentFormats
                            }))
                        ),
                        "{name}: {case}: the rasterized state: {drawn:?}"
                    );
                }
                encoder.end_encoding();
                run(name, &command_buffer);
                let after = counters.metrics();
                made.push((
                    after.translations_at_encode - before.translations_at_encode,
                    after.content_lookups_at_encode - before.content_lookups_at_encode,
                    after.pipelines_created > before.pipelines_created,
                ));
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds a slot of four words a point, which the finished draw
                // wrote and whose writes reach the host.
                let words = unsafe {
                    std::slice::from_raw_parts(
                        contents.as_ptr().cast::<[u32; 4]>(),
                        POINTS as usize,
                    )
                };
                let want: Vec<[u32; 4]> = (0..POINTS).map(|vid| [vid, 0, 0, 0]).collect();
                assert_eq!(words, want, "{name}: {case}: the words the vertices stored");
                if let Some(shown) = shown {
                    let want: Vec<u8> = (0..SIDE * SIDE)
                        .flat_map(|texel| match texel < SIDE * SIDE / 2 {
                            true => [0, 255, 0, 255],
                            false => [0, 0, 255, 255],
                        })
                        .collect();
                    assert_eq!(read(&shown, 4), want, "{name}: {case}: the first colour");
                }
            }
            assert_eq!(
                made,
                [
                    (0, 0, false),
                    (1, 1, true),
                    (1, 1, true),
                    (1, 1, true),
                    (0, 0, false),
                    (0, 0, false),
                ],
                "{name}: each pass: contents made at encode, contents looked up at encode, whether \
                 a VkPipeline was made"
            );
            println!(
                "{name}: an unrasterized state drawn in {} shapes of pass, a content a shape past \
                 its own; the one that rasterizes refused in three",
                PASSES.len()
            );
        });
    }
}

//! Several viewports and scissor rectangles (`setViewports:count:`, `setScissorRects:count:`), and
//! a vertex function's `[[viewport_array_index]]`, under a device cfg on every device of the cfg's
//! kind. `rt6_select` (engine `rt6_viewports`) draws Metal's fullscreen triangle through the
//! viewport of its instance, and `rt6_viewport_read` colours red the index it reads, green 1.
//!
//! Two viewports, the target's left and right halves, and two scissors, the whole target and its
//! top half: instance 0 fills the left half, instance 1 the right half's top, cut by its scissor,
//! and instance 2, past the count, draws through viewport 0 as Metal does, its fragment function
//! reading the 2 its vertex function wrote. No pipeline is made for the count, and none or 17
//! viewports or rectangles are `DrawKind::Viewports`.
//!
//! Then draws through viewports Vulkan takes no form of: mirrored ones, and one wider than any
//! target.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{floats, library, pass, read, run, state, target, SIDE};
    use crate::tests::labels::Label;
    use crate::{
        ColorAttachmentDescriptor, DrawKind, Error, FunctionDescriptor, Gap, PixelFormat,
        PrimitiveType, RenderPipelineDescriptor, ScissorRect, StageSource, TextureUsage, Viewport,
    };
    use metal2vulkan_devtools::engine_dir;

    /// The viewport over columns `[x, x + width)` of the target, every row, depth `[0, 1]`.
    fn columns(x: u32, width: u32) -> Viewport {
        Viewport {
            origin_x: f64::from(x),
            origin_y: 0.0,
            width: f64::from(width),
            height: f64::from(SIDE),
            znear: 0.0,
            zfar: 1.0,
        }
    }

    #[test]
    fn every_device_selects_a_viewport_and_its_scissor_per_primitive() {
        let Some(library) = library(&engine_dir().join("rt6_viewports.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("rt6_select"));
        d.fragment = Some(function("rt6_viewport_read"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(Label::Viewports, |name, _, device| {
            let state = state(name, &device, &d);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            // The upload that moves the new target to its home layout, in a submission apart.
            let first = queue.command_buffer().expect("a command buffer");
            (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            run(name, &first);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let refused = |result: Result<(), Error>, what: &str| match result {
                Err(Error::Unsupported(Gap::Draw {
                    kind: DrawKind::Viewports,
                })) => {}
                other => panic!("{name}: {what}: {other:?}"),
            };
            let half = SIDE / 2;
            refused(encoder.set_viewports(&[]), "no viewport");
            refused(
                encoder.set_viewports(&[columns(0, half); 17]),
                "17 viewports",
            );
            refused(encoder.set_scissor_rects(&[]), "no scissor rectangle");
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_bytes(&floats(&[0.5, 0.0]), 0));
            draw(encoder.set_viewports(&[columns(0, half), columns(half, half)]));
            let whole = ScissorRect {
                x: 0,
                y: 0,
                width: u64::from(SIDE),
                height: u64::from(SIDE),
            };
            let top = ScissorRect {
                height: u64::from(half),
                ..whole
            };
            draw(encoder.set_scissor_rects(&[whole, top]));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 3, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                after.pipelines_created - before.pipelines_created,
                0,
                "{name}: pipelines made"
            );
            let want: Vec<u8> = (0..SIDE)
                .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
                .flat_map(|(x, y)| match (x < half, y < half) {
                    (true, _) => [2, 255, 0, 255],
                    (false, true) => [1, 255, 0, 255],
                    (false, false) => [0, 0, 0, 255],
                })
                .collect();
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!(
                "{name}: instance 0 and 2 through viewport 0, instance 1 through viewport 1 cut by \
                 its scissor; no pipeline made"
            );
        });
    }

    /// The same draw into a depth attachment, its viewports' depth ranges past `[0, 1]`: where
    /// they differ, the second `[-1, 1]` and the first `[0, 1]`, the draw is refused
    /// (`DrawKind::Viewport`), as the depth range twin folds one range for every viewport; where
    /// both are `[-1, 1]`, it draws through the twin, made once
    /// (`Metrics::depth_range_twins`), each instance where its viewport puts it. A draw whose make
    /// of the twin passes the translator's deadline answers that error, and the next draw makes the
    /// twin: an error of the host's state is not the content's for its life.
    #[test]
    fn every_device_draws_a_function_that_selects_its_viewport_through_one_depth_range_alone() {
        let Some(library) = library(&engine_dir().join("rt6_viewports.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("rt6_select"));
        d.fragment = Some(function("rt6_viewport_read"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.depth_format = Some(PixelFormat::Depth32Float);
        each_device(Label::ViewportDepths, |name, _, device| {
            let state = state(name, &device, &d);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let depth = target(
                &device,
                PixelFormat::Depth32Float,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut p = pass(&color, None);
            p.depth_attachment.texture = Some(depth.clone());
            p.depth_attachment.load_action = crate::LoadAction::Clear;
            p.depth_attachment.clear_depth = 0.5;
            let mut encoder = (command_buffer.render_command_encoder(&p))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let half = SIDE / 2;
            let past = |v: Viewport| Viewport {
                znear: -1.0,
                zfar: 1.0,
                ..v
            };
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_bytes(&floats(&[0.5, 0.0]), 0));
            draw(encoder.set_viewports(&[columns(0, half), past(columns(half, half))]));
            match encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 3, 0) {
                Err(Error::Unsupported(Gap::Draw {
                    kind: DrawKind::Viewport,
                })) => {}
                other => {
                    panic!("{name}: viewports of two depth ranges, one past [0, 1]: {other:?}")
                }
            }
            draw(encoder.set_viewports(&[past(columns(0, half)), past(columns(half, half))]));
            crate::pipeline::HOST.set(crate::pipeline::Host::Late(0));
            match encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 3, 0) {
                Err(Error::Translation { error, .. }) if crate::pipeline::passes(&error) => {}
                other => panic!("{name}: a twin made past the deadline: {other:?}"),
            }
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 3, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                after.depth_range_twins - before.depth_range_twins,
                1,
                "{name}: twins made"
            );
            let want: Vec<u8> = (0..SIDE)
                .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
                .flat_map(|(x, _)| match x < half {
                    true => [2, 255, 0, 255],
                    false => [1, 255, 0, 255],
                })
                .collect();
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!(
                "{name}: viewports of two depth ranges refused, of one past [0, 1] drawn through \
                 the twin"
            );
        });
    }

    /// Two threads that each make a state's first draw through a depth range past `[0, 1]` at once
    /// make its depth range twin once between them, each function lowered once: the second waits
    /// for the first's make. Each call into the translator is held a moment as it begins, so both
    /// have asked before either could answer.
    #[test]
    fn two_threads_first_draws_through_a_depth_range_make_the_twin_once() {
        use crate::pipeline::{Host, HOST};
        use crate::render::Fold;
        use std::time::Duration;

        let Some(library) = library(&engine_dir().join("rt6_viewports.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("rt6_select"));
        d.fragment = Some(function("rt6_viewport_read"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.depth_format = Some(PixelFormat::Depth32Float);
        each_device(Label::ViewportFoldsAtOnce, |name, _, device| {
            let state = state(name, &device, &d);
            let counters = device.counters();
            let before = counters.metrics();
            let start = std::sync::Barrier::new(2);
            let [first, second] = std::thread::scope(|scope| {
                let draws = [(); 2].map(|()| {
                    scope.spawn(|| {
                        HOST.set(Host::Slow(
                            Duration::from_secs(20),
                            Duration::from_millis(300),
                        ));
                        start.wait();
                        let twin = state.folded(Fold::new(true, false, false));
                        HOST.set(Host::Idle);
                        twin.unwrap_or_else(|error| panic!("{name}: {error}"))
                    })
                });
                draws.map(|draw| draw.join().expect("a draw's thread"))
            });
            assert!(std::sync::Arc::ptr_eq(&first.inner, &second.inner));
            let after = counters.metrics();
            let made = (
                after.depth_range_twins - before.depth_range_twins,
                after.translations_at_encode - before.translations_at_encode,
            );
            assert_eq!(made, (1, 1), "{name}: twins made, stalls of a draw on one");
            println!("{name}: two first draws at once, one twin made");
        });
    }

    /// A vertex function of seven clip distances behind a fragment function that reads its
    /// position, under a depth range past `[0, 1]`: the depth range twin's two more pass a device's
    /// `maxClipDistances` of 8, so the translator refuses the twin at its vertex function, at the
    /// state's first such draw. The state keeps the refusal: its second such draw answers the same
    /// and lowers nothing.
    #[test]
    fn every_device_keeps_a_twins_refusal_for_the_states_later_draws() {
        use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

        let path = engine_dir().join("fan_clip_distances.ll");
        let six = std::fs::read_to_string(&path).expect("the vertex function");
        let seven = (six.replace("[6 x float]", "[7 x float]"))
            .replace("[7 x float] poison", "[7 x float] zeroinitializer")
            .replace(
                "clip_distance_array_size\", i32 6",
                "clip_distance_array_size\", i32 7",
            );
        let clips = match llvm_assemble_text(&seven) {
            Ok(bitcode) => metal2vulkan::library::Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("seven clip distances: {error:?}"),
        };
        let Some(maps) = library(&engine_dir().join("rfb_viewports.ll")) else {
            return;
        };
        let function = |library: &metal2vulkan::library::Library, name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(&clips, "fan_clip_triangle"));
        d.fragment = Some(function(&maps, "rfb_position"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        each_device(Label::ViewportClipsRefused, |name, _, device| {
            let limits = device.core().translator.profile().limits();
            if limits.max_clip_distances > 8 {
                println!(
                    "{name}: SKIPPED: {} clip distances",
                    limits.max_clip_distances
                );
                return;
            }
            let state = state(name, &device, &d);
            let color = target(
                &device,
                PixelFormat::RGBA32Float,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            let positions = floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]);
            draw(encoder.set_vertex_bytes(&positions, 0));
            draw(encoder.set_viewport(Viewport {
                znear: -1.0,
                ..columns(0, SIDE)
            }));
            let [first, second] = [(); 2].map(|()| {
                let before = device.counters().metrics().translations;
                match encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0) {
                    Err(Error::Translation { error, .. }) if !crate::pipeline::passes(&error) => {}
                    other => panic!("{name}: a twin of nine clip distances: {other:?}"),
                }
                device.counters().metrics().translations - before
            });
            encoder.end_encoding();
            assert_eq!((first, second), (1, 0), "{name}: functions lowered");
            println!("{name}: a refused twin lowered {first} function, then {second}");
        });
    }

    /// Draws through viewports Vulkan takes no form of (`RenderCommandEncoder::set_viewport`),
    /// each fragment storing its position and facing (`rfb_position`):
    ///
    /// - a span over clip space's left half through a mirrored viewport lands in the target's
    ///   right half and faces front, where the same span through its unmirrored one faces back;
    ///   a span of 4 pixels through a viewport 40,000 wide lands on those pixels. The two draws
    ///   take one viewport twin (`Metrics::viewport_twins`);
    /// - a mirrored viewport of depth range `[-1, 1]` takes the twin of both folds, and its
    ///   fragments read the unclamped depth Metal's read.
    ///
    /// Then `rt6_select`, which writes `[[viewport_array_index]]`, through two viewports: refused
    /// (`DrawKind::Viewport`) where they need different maps, and drawn where both are mirrored.
    #[test]
    fn every_device_draws_through_viewports_vulkan_takes_no_form_of() {
        let (Some(maps), Some(selects)) = (
            library(&engine_dir().join("rfb_viewports.ll")),
            library(&engine_dir().join("rt6_viewports.ll")),
        ) else {
            return;
        };
        let descriptor = |library: &metal2vulkan::library::Library, vertex, fragment, format| {
            let function = |name| {
                StageSource::Function(FunctionDescriptor::new(
                    library.function(name).expect("the function"),
                ))
            };
            let mut d = RenderPipelineDescriptor::new(function(vertex));
            d.fragment = Some(function(fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
            d
        };
        let position = descriptor(&maps, "rfb_span", "rfb_position", PixelFormat::RGBA32Float);
        let select = descriptor(
            &selects,
            "rt6_select",
            "rt6_viewport_read",
            PixelFormat::RGBA8Unorm,
        );
        each_device(Label::ViewportMaps, |name, _, device| {
            let position = state(name, &device, &position);
            let select = state(name, &device, &select);
            let format = |format| target(&device, format, TextureUsage::RENDER_TARGET);
            let positions = format(PixelFormat::RGBA32Float);
            let halves = format(PixelFormat::RGBA8Unorm);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let side = f64::from(SIDE);
            let half = SIDE / 2;
            let mirrored = Viewport {
                origin_x: side,
                width: -side,
                ..columns(0, SIDE)
            };
            let wide = Viewport {
                origin_x: side / 2.0 - 20_000.0,
                width: 40_000.0,
                ..columns(0, SIDE)
            };
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&positions, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&position));
            let shots = [
                (mirrored, [-1.0, 0.0], 0),
                (wide, [-(side / 2.0 / 20_000.0) as f32, 0.0], 0),
                (
                    Viewport {
                        znear: -1.0,
                        ..mirrored
                    },
                    [-1.0, 0.0],
                    half,
                ),
            ];
            for (viewport, [from, to], row) in shots {
                draw(encoder.set_viewport(viewport));
                encoder.set_scissor_rect(ScissorRect {
                    x: 0,
                    y: u64::from(row),
                    width: u64::from(SIDE),
                    height: u64::from(SIDE - row),
                });
                draw(encoder.set_vertex_bytes(&floats(&[from, to, 0.25, 0.25]), 0));
                draw(encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, 0));
            }
            encoder.end_encoding();
            let mut encoder = (command_buffer.render_command_encoder(&pass(&halves, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&select));
            draw(encoder.set_vertex_bytes(&floats(&[0.5, 0.0]), 0));
            let mirror = |v: Viewport| Viewport {
                origin_x: v.origin_x + v.width,
                width: -v.width,
                ..v
            };
            let [left, right] = [columns(0, half), columns(half, half)];
            draw(encoder.set_viewports(&[left, mirror(right)]));
            match encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 2, 0) {
                Err(Error::Unsupported(Gap::Draw {
                    kind: DrawKind::Viewport,
                })) => {}
                other => panic!("{name}: viewports of two maps: {other:?}"),
            }
            draw(encoder.set_viewports(&[mirror(left), mirror(right)]));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 2, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.viewport_twins - before.viewport_twins,
                    after.depth_range_twins - before.depth_range_twins,
                ),
                (3, 1),
                "{name}: the twins made: the map's, both folds' and the selecting function's"
            );
            let texels = || (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (x, y)));
            let want: Vec<f32> = texels()
                .flat_map(|(x, y)| {
                    let (depth, facing) = match (x < half, y < half) {
                        (true, _) => (0.25, -1.0),
                        (false, true) => (0.25, 1.0),
                        (false, false) => (-0.5, 1.0),
                    };
                    [x as f32 + 0.5, y as f32 + 0.5, depth, facing]
                })
                .collect();
            assert_eq!(
                read(&positions, 16),
                floats(&want),
                "{name}: the positions and facings"
            );
            let want: Vec<u8> = texels()
                .flat_map(|(x, _)| [u8::from(x >= half), 255, 0, 255])
                .collect();
            assert_eq!(read(&halves, 4), want, "{name}: the selected halves");
            println!(
                "{name}: drew through a mirrored viewport, one 40,000 wide and one of both folds, \
                 and through two mirrored ones selected by index"
            );
        });
    }
}

//! The render encoder's depth clip mode and triangle fill mode (`render::Raster`), each a
//! `VkPipeline` of the draw's class that the content's first draw under it makes, under a device
//! cfg on every device of the cfg's kind. `cfb_depth_vertex` (engine `cfb_sample_depth`) returns
//! the `float4` of its buffer 0 for each vertex, and `cfb_depth_white` colours white.
//!
//! - A triangle over the whole target in front of the near plane (z -0.5) draws nothing under
//!   `Clip` and every texel under `Clamp`, which keeps it at the near plane (the conformance case
//!   `render-state-depth-clip`).
//! - Under `Lines`, where the device has `fillModeNonSolid`, a triangle at z 0.5 whose left and
//!   bottom edges lie inside the target, at x 1.4 and y 6.7, and strictly inside the clip volume
//!   and the viewport, draws those two edges and nothing inside them; without the feature the mode
//!   is `DrawKind::FillMode`, the encoder's mode stays `Fill`, and the triangle over the whole
//!   target fills it. Each edge crosses its pixels' diamonds off their centers and corners (a line
//!   through texel centers ties at each diamond's corners, where lavapipe drew such a row not at
//!   all), so the diamond-exit rule, Metal's, draws column 1 and row 6, and the test holds exactly
//!   those, printing the target where a device draws otherwise. The corner where the edges meet is
//!   not read: there the two lines' ends are each the device's.
//! - Under the fill mode of raw value 2 a triangle draws its vertices as points of one pixel where
//!   the device has `fillModeNonSolid`, whatever `[[point_size]]` its function writes (`psp_point`,
//!   engine `primitive_sizes_and_positions`), and fills where it does not.
//! - A raster state is one word, on any host.
//! - The first draw under each raster state makes one pipeline, a first-use wait of the raster
//!   site; a later encoder's draw under the same state makes none.

/// Every set of a pipeline state and every draw under a new one compares and copies a `Raster`: in
/// four bytes it is one word, in five it is five fields, which took
/// `every_device_sets_and_draws_with_a_four_two_two_texture_alive_within_the_instruction_budget`
/// over its bar.
#[test]
fn a_raster_state_is_one_word() {
    assert_eq!(std::mem::size_of::<crate::render::Raster>(), 4);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, each_device_and_without, ran, Without};
    use crate::tests::draw::on_device::{
        floats, forms, library, pass, read, state, target, texels, Buffers, BLACK, SIDE,
    };
    use crate::{
        Buffer, ColorAttachmentDescriptor, CullMode, DepthClipMode, DrawKind, Error,
        FunctionDescriptor, Gap, PixelFormat, PrimitiveType, RenderPipelineDescriptor, StageSource,
        TextureUsage, TriangleFillMode, Winding,
    };
    use metal2vulkan::device::VkFeature;
    use metal2vulkan_devtools::engine_dir;

    const WHITE: [f32; 4] = [1.0; 4];

    /// Holds that the Lines pass's two edges in `texels` (the target's RGBA8 bytes) are the
    /// diamond-exit rule's, Metal's: column 1 white in every row above row 5, row 6 white in every
    /// column from 3, and nothing else white outside the corner where they meet. Panics naming
    /// `name`, with the target drawn, otherwise.
    fn lines_at(name: &str, texels: &[u8]) {
        let white = |x: u32, y: u32| {
            let i = ((y * SIDE + x) * 4) as usize;
            match texels[i..i + 4] {
                [255, 255, 255, 255] => true,
                [0, 0, 0, 255] => false,
                ref other => panic!("{name}: ({x}, {y}) reads {other:?}"),
            }
        };
        // The target's rows top first, `#` drawn, for a failure's message.
        let drawn: Vec<String> = (0..SIDE)
            .map(|y| {
                (0..SIDE)
                    .map(|x| if white(x, y) { '#' } else { '.' })
                    .collect()
            })
            .collect();
        for y in 0..SIDE {
            for x in 0..SIDE {
                let corner = x < 3 && y >= 5;
                let edge = (x == 1 && y < 5) || (y == 6 && x >= 3);
                assert!(
                    corner || edge == white(x, y),
                    "{name}: ({x}, {y}) {}; the diamond-exit rule draws column 1 above row 5 and \
                     row 6 from column 3: {drawn:?}",
                    if edge { "not drawn" } else { "drawn" }
                );
            }
        }
    }

    /// The triangle `(-1, -1)`, `(3, -1)`, `(-1, 3)` of clip space, which covers the clip square,
    /// at depth `z`: `cfb_depth_vertex`'s positions.
    fn triangle(z: f32) -> Vec<u8> {
        floats(&[-1.0, -1.0, z, 1.0, 3.0, -1.0, z, 1.0, -1.0, 3.0, z, 1.0])
    }

    /// The triangle `(-0.65, -0.675)`, `(3, -0.675)`, `(-0.65, 3)` of clip space at depth `z`:
    /// through the target's viewport, its left edge at x 1.4 and its bottom edge at y 6.7, each
    /// inside the clip volume, and its third edge past the target's top left.
    fn edge_triangle(z: f32) -> Vec<u8> {
        floats(&[
            -0.65, -0.675, z, 1.0, 3.0, -0.675, z, 1.0, -0.65, 3.0, z, 1.0,
        ])
    }

    #[test]
    fn every_device_draws_clamped_and_edge_triangles_through_pipelines_made_at_first_use() {
        let library = library(&engine_dir().join("cfb_sample_depth.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("cfb_depth_vertex"));
        d.fragment = Some(function("cfb_depth_white"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let near = buffers.of(&device, &triangle(-0.5));
            let non_solid = (device.core().translator.profile().enabled().features)
                .contains(&VkFeature::FillModeNonSolid);
            // The edges where the device draws them; the whole target where it fills instead.
            let inside = match non_solid {
                true => buffers.of(&device, &edge_triangle(0.5)),
                false => buffers.of(&device, &triangle(0.5)),
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // Each pass in an encoder of its own, so each sets its modes from Metal's defaults.
            let passes: [(DepthClipMode, TriangleFillMode, &Buffer); 4] = [
                (DepthClipMode::Clip, TriangleFillMode::Fill, &near),
                (DepthClipMode::Clamp, TriangleFillMode::Fill, &near),
                (DepthClipMode::Clamp, TriangleFillMode::Fill, &near),
                (DepthClipMode::Clip, TriangleFillMode::Lines, &inside),
            ];
            let colors: Vec<_> = (passes.iter())
                .map(|_| {
                    target(
                        &device,
                        PixelFormat::RGBA8Unorm,
                        TextureUsage::RENDER_TARGET,
                    )
                })
                .collect();
            // The upload that moves the new targets to their home layout, in a submission apart.
            let first = queue.command_buffer().expect("a command buffer");
            (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            ran(name, &first);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            for ((clip, fill, positions), color) in passes.iter().zip(&colors) {
                let mut encoder = (command_buffer.render_command_encoder(&pass(color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(*positions), 0, 0));
                draw(encoder.set_depth_clip_mode(*clip));
                let lines = *fill == TriangleFillMode::Lines;
                match (encoder.set_triangle_fill_mode(*fill), lines && !non_solid) {
                    (Ok(()), false) => {}
                    (Err(Error::Unsupported(Gap::Draw { kind })), true) => {
                        assert_eq!(kind, DrawKind::FillMode, "{name}");
                    }
                    (other, _) => panic!("{name}: {fill:?}: {other:?}"),
                }
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
            }
            ran(name, &command_buffer);
            let after = counters.metrics();
            let made = 1 + u64::from(non_solid);
            assert_eq!(
                (
                    after.pipelines_created - before.pipelines_created,
                    after.first_use_raster_waits - before.first_use_raster_waits,
                    after.first_use_waits - before.first_use_waits,
                ),
                (made * forms(&device), made, made),
                "{name}: pipelines made, raster first-use waits, first-use waits"
            );
            let all = |c| texels(|_, _| c);
            assert_eq!(read(&colors[0], 4), all(BLACK), "{name}: clipped");
            assert_eq!(read(&colors[1], 4), all(WHITE), "{name}: clamped");
            assert_eq!(read(&colors[2], 4), all(WHITE), "{name}: clamped again");
            let edges = read(&colors[3], 4);
            let drawn = match non_solid {
                true => {
                    lines_at(name, &edges);
                    "its two edges drawn, column 1 and row 6 (the diamond-exit rule's), 1 pipeline \
                     more"
                        .to_owned()
                }
                false => {
                    // The mode refused, the triangle fills the target through the whole viewport.
                    assert_eq!(edges, all(WHITE), "{name}: filled");
                    "refused (FillMode), filled".to_owned()
                }
            };
            println!(
                "{name}: a near triangle clipped, then clamped through 1 pipeline made at first \
                 use; fillModeNonSolid {non_solid}: {drawn} under Lines"
            );
        });
    }

    /// The fill mode of raw value 2 (`TriangleFillMode::Points`), which no SDK header declares,
    /// draws one pixel at each of a triangle's vertices where the device answers it
    /// (`Device::supports_triangle_fill_mode`), whatever the size its vertex function writes (5
    /// here) and its points still take, through one pipeline its first draw makes; a triangle the
    /// cull mode drops draws none. On a view without `fillModeNonSolid` it is taken all the same
    /// and draws what `Fill` does, with no pipeline made and no wait.
    #[test]
    fn every_device_draws_a_triangle_s_vertices_or_fills_it_under_raw_value_2() {
        let library = library(&engine_dir().join("primitive_sizes_and_positions.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("psp_point"));
        d.fragment = Some(function("psp_white"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device_and_without(Without::NonSolid, |name, _, device| {
            let points = device.supports_triangle_fill_mode(TriangleFillMode::Points);
            let lines = device.supports_triangle_fill_mode(TriangleFillMode::Lines);
            assert!(device.supports_triangle_fill_mode(TriangleFillMode::Fill));
            assert!(lines || !points, "{name}: one feature answers both");
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            // The centres of pixels (1, 1), (5, 1) and (1, 5), clockwise on the target.
            let at = |pixel: f32| (pixel + 0.5) / (SIDE as f32 / 2.0) - 1.0;
            let corner = |x, y| [at(x), -at(y), 0.5, 1.0];
            let corners = [corner(1.0, 1.0), corner(5.0, 1.0), corner(1.0, 5.0)];
            let positions = buffers.of(&device, &floats(corners.as_flattened()));
            let size = buffers.of(&device, &floats(&[5.0]));
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let (triangle, point) = (PrimitiveType::Triangle, PrimitiveType::Point);
            let passes = [
                (TriangleFillMode::Fill, triangle, CullMode::None),
                (TriangleFillMode::Points, triangle, CullMode::None),
                (TriangleFillMode::Points, triangle, CullMode::Back),
                (TriangleFillMode::Points, triangle, CullMode::Front),
                (TriangleFillMode::Points, point, CullMode::None),
            ];
            let colors = passes.map(|_| {
                target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                )
            });
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let counters = device.counters();
            let mut made = Vec::new();
            for ((fill, primitive, cull), color) in passes.iter().zip(&colors) {
                let before = counters.metrics();
                let mut encoder = (command_buffer.render_command_encoder(&pass(color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&size), 0, 1));
                encoder.set_front_facing_winding(Winding::Clockwise);
                encoder.set_cull_mode(*cull);
                draw(encoder.set_triangle_fill_mode(*fill));
                draw(encoder.draw_primitives(*primitive, 0, 3, 1, 0));
                encoder.end_encoding();
                let after = counters.metrics();
                made.push((
                    after.pipelines_created - before.pipelines_created,
                    after.first_use_raster_waits - before.first_use_raster_waits,
                ));
            }
            let once = (forms(&device), 1);
            assert_eq!(
                made[1..4],
                [if points { once } else { (0, 0) }, (0, 0), (0, 0)],
                "{name}: pipelines made and raster first-use waits of each triangle under the mode"
            );
            ran(name, &command_buffer);
            let filled = read(&colors[0], 4);
            let dots = texels(|x, y| match (x, y) {
                (1, 1) | (5, 1) | (1, 5) => WHITE,
                _ => BLACK,
            });
            let none = texels(|_, _| BLACK);
            assert_ne!(filled, dots, "{name}: Fill");
            let triangle = if points { &dots } else { &filled };
            assert_eq!(&read(&colors[1], 4), triangle, "{name}: raw value 2");
            assert_eq!(&read(&colors[2], 4), triangle, "{name}: back faces culled");
            assert_eq!(read(&colors[3], 4), none, "{name}: front faces culled");
            let sized = texels(|x, y| {
                let near = |px: u32, py: u32| x.abs_diff(px) <= 2 && y.abs_diff(py) <= 2;
                match near(1, 1) || near(5, 1) || near(1, 5) {
                    true => WHITE,
                    false => BLACK,
                }
            });
            assert_eq!(read(&colors[4], 4), sized, "{name}: points of size 5");
            println!(
                "{name}: the fill mode of raw value 2 drawn as {}, pipelines and waits {made:?}",
                if points {
                    "points of one pixel"
                } else {
                    "Fill"
                }
            );
        });
    }
}

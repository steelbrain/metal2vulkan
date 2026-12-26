//! The width lines draw at (`RenderCommandEncoder::set_line_width`, Apple's `setLineWidth:`).
//!
//! - The width a device draws one of Metal's at: a whole number of sixteenths rounded down, from 1
//!   to 16, at most the device's widest.
//! - Under a device cfg, on every device of the cfg's kind, with `wideLines` where the device has
//!   it and on a view of it without, with the owned fixture `examples/runtime_examples.ll`'s
//!   `colored_vertex` and `colored_fragment` into 32 by 32 pixels:
//!   - a horizontal and a vertical line, a list's and a strip's, along the edge between two pixels
//!     cover four rows or columns at width 4, the most the device or Metal draws at width 100, and one
//!     at width 1 and at those Metal draws narrower; without `wideLines` one at each.
//!   - widths set, set back and set again in an encoder, a filled triangle's draw between, each
//!     draw their own lines, and the next encoder starts at 1; the command buffer records a width
//!     where it changes and after the triangle's pipeline, which leaves it undefined.
//!   - a triangle's edges in fill mode `Lines` draw at the width, and a filled triangle covers the
//!     same pixels at width 4 as at 1.
//!   - an execution of an indirect command buffer that inherits the pipeline state draws its lines
//!     at the encoder's width, a filled triangle among them, by generated commands where the device
//!     has them and as multi-draws over the commands' records.
//!   - of a content's pipelines, those of the line class and of the fill mode `Lines` take the line
//!     width as dynamic state, on a device with `wideLines` alone, one stage list each; those of
//!     triangles and points, and one that rasterizes nothing, name no such state.
//!
//! `patch` holds the same of a tessellated patch's edges, `mesh_state` of a mesh function's lines.

use crate::dynamic::line_width;

/// Metal's widths (`crates/metal2vulkan-conformance/probes/line_widths.m`) from 1, up to a
/// device's widest.
#[test]
fn a_line_draws_at_metal_s_width_within_the_device_s() {
    for (asked, drawn) in [
        (1.0, 1.0),
        (1.06, 1.0),
        (1.0625, 1.0625),
        (2.5, 2.5),
        (3.99, 3.9375),
        (16.0, 16.0),
        (40.0, 16.0),
        (f32::INFINITY, 16.0),
        (0.5, 1.0),
        (0.0, 1.0),
        (-3.0, 1.0),
        (f32::NEG_INFINITY, 1.0),
        (f32::NAN, 1.0),
    ] {
        assert_eq!(line_width(asked, 64.0), drawn, "{asked}");
        assert_eq!(line_width(asked, 8.0), drawn.min(8.0), "{asked}");
        // A device without `wideLines` (`EncoderLimits::widest_line`).
        assert_eq!(line_width(asked, 1.0), 1.0, "{asked}");
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::render::{PipelineCall, Polygon, Raster};
    use crate::tests::command::on_device::{each_device_and_without, ran, Without};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, pass, state, texels_of, Buffers,
    };
    use crate::tests::indirect::on_device::each_form;
    use crate::tests::skips::skipped;
    use crate::{
        Buffer, CommandBuffer, Device, Error, Gap, IndirectCommandBufferDescriptor,
        IndirectCommandType, IndirectCommandsKind, LoadAction, PixelFormat, PrimitiveType,
        RenderCommandEncoder, RenderPipelineState, StorageMode, Texture, TextureDescriptor,
        TextureType, TextureUsage, TriangleFillMode,
    };
    use ash::vk;

    const WHITE: [f32; 4] = [1.0; 4];
    /// The side of the target.
    const SIDE: u32 = 32;

    fn ok<T>(name: &str, result: Result<T, Error>) -> T {
        result.unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// Clip-space positions (Metal's y up) of points in pixels, y down.
    fn positions(points: &[[f32; 2]]) -> Vec<u8> {
        let half = SIDE as f32 / 2.0;
        let clip: Vec<f32> = (points.iter())
            .flat_map(|[x, y]| [x / half - 1.0, 1.0 - y / half])
            .collect();
        floats(&clip)
    }

    struct Rig {
        state: RenderPipelineState,
        positions: Buffer,
        colors: Buffer,
        color: Texture,
    }

    impl Rig {
        fn new(name: &str, device: &Device, points: &[[f32; 2]]) -> Rig {
            let mut d = descriptor(&examples(), "colored_fragment", PixelFormat::RGBA8Unorm);
            d.support_indirect_command_buffers = true;
            let mut buffers = Buffers::new(device);
            let positions = buffers.of(device, &positions(points));
            let colors = buffers.of(device, &floats(&vec![WHITE; points.len()].concat()));
            let mut t =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            t.usage = TextureUsage::RENDER_TARGET;
            t.storage_mode = StorageMode::Shared;
            Rig {
                state: state(name, device, &d),
                positions,
                colors,
                color: ok(name, device.new_texture_for_views(&t)),
            }
        }

        /// An encoder of `command_buffer` that draws the points into the target, cleared where
        /// `clear`.
        fn encoder(
            &self,
            name: &str,
            command_buffer: &CommandBuffer,
            clear: bool,
        ) -> RenderCommandEncoder {
            let mut into = pass(&self.color, None);
            if !clear {
                into.color_attachments[0].load_action = LoadAction::Load;
            }
            let mut e = ok(name, command_buffer.render_command_encoder(&into));
            ok(name, e.set_render_pipeline_state(&self.state));
            ok(name, e.set_vertex_buffer(Some(&self.positions), 0, 0));
            ok(name, e.set_vertex_buffer(Some(&self.colors), 0, 1));
            e
        }

        /// Whether each pixel is drawn, row by row, after a pass `body` records.
        fn drawn(
            &self,
            name: &str,
            device: &Device,
            body: impl FnOnce(&mut RenderCommandEncoder),
        ) -> Drawn {
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = self.encoder(name, &command_buffer, true);
            body(&mut e);
            e.end_encoding();
            ran(name, &command_buffer);
            self.read()
        }

        fn read(&self) -> Drawn {
            let texels = texels_of(&self.color, 0, 0, (SIDE * SIDE * 4) as usize);
            Drawn(texels.chunks(4).map(|texel| texel[0] != 0).collect())
        }
    }

    #[derive(PartialEq, Eq)]
    struct Drawn(Vec<bool>);

    impl Drawn {
        /// The rows drawn in column `x`.
        fn rows(&self, x: u32) -> Vec<u32> {
            (0..SIDE)
                .filter(|y| self.0[(y * SIDE + x) as usize])
                .collect()
        }

        /// The columns drawn in row `y`.
        fn columns(&self, y: u32) -> Vec<u32> {
            (0..SIDE)
                .filter(|x| self.0[(y * SIDE + x) as usize])
                .collect()
        }
    }

    /// Whether `got` is what a line along the edge before pixel `edge` covers across itself at
    /// `width`, a whole number: `width` pixels centred on it, or, at 1, either of the two.
    fn covers(got: &[u32], edge: u32, width: u32) -> bool {
        match width {
            1 => got == [edge - 1] || got == [edge],
            _ => got.iter().copied().eq(edge - width / 2..edge + width / 2),
        }
    }

    #[test]
    fn every_device_draws_lines_at_the_width_set() {
        let points = [
            // A horizontal line along y 16 and a vertical one along x 16, then a strip of two
            // segments along each.
            [2.0, 16.0],
            [30.0, 16.0],
            [16.0, 2.0],
            [16.0, 30.0],
            [2.0, 16.0],
            [15.0, 16.0],
            [30.0, 16.0],
            [16.0, 2.0],
            [16.0, 15.0],
            [16.0, 30.0],
        ];
        each_device_and_without(Without::WideLines, |name, _, device| {
            let rig = Rig::new(name, &device, &points);
            let wide = device.core().capabilities.wide_lines;
            // The whole pixels the widest line covers: Bresenham lines round their width to the
            // nearest ("wideLines", Rasterization). Even, so that it lies alike on both sides of
            // the edge, or 1. A UHD Graphics 630's widest is below 8 and draws 8.
            let widest = device.core().limits.widest_line;
            println!("wide_lines: {name}: the widest line {widest}");
            let most = match widest.min(16.0).round() as u32 {
                1 => 1,
                most => most / 2 * 2,
            };
            for (kind, first, count, horizontal) in [
                (PrimitiveType::Line, 0, 2, true),
                (PrimitiveType::Line, 2, 2, false),
                (PrimitiveType::LineStrip, 4, 3, true),
                (PrimitiveType::LineStrip, 7, 3, false),
            ] {
                for (width, want) in [
                    (4.0, if wide { 4 } else { 1 }),
                    (1.0, 1),
                    (100.0, most),
                    (0.5, 1),
                    (0.0, 1),
                    (-2.0, 1),
                    (f32::NAN, 1),
                ] {
                    let drawn = rig.drawn(name, &device, |e| {
                        e.set_line_width(width);
                        ok(name, e.draw_primitives(kind, first, count, 1, 0));
                    });
                    let case = format!("{name}: {kind:?}, horizontal {horizontal}, width {width}");
                    for along in 5..27 {
                        let got = match horizontal {
                            true => drawn.rows(along),
                            false => drawn.columns(along),
                        };
                        if along == 5 {
                            println!("wide_lines: {case}: {got:?}");
                        }
                        assert!(
                            covers(&got, 16, want),
                            "{case}: at {along}: {got:?}, not {want} at 16"
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn every_device_draws_each_line_at_the_width_set_before_it() {
        let line = |y: f32| [[2.0, y], [30.0, y]];
        let points = [
            line(4.0),
            line(12.0),
            [[2.0, 15.0], [2.0, 21.0]],
            [[12.0, 15.0], [0.0; 2]],
            line(26.0),
            line(30.0),
        ]
        .concat();
        each_device_and_without(Without::WideLines, |name, _, device| {
            let rig = Rig::new(name, &device, &points);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = rig.encoder(name, &command_buffer, true);
            let draw = |e: &mut RenderCommandEncoder, first| {
                ok(name, e.draw_primitives(PrimitiveType::Line, first, 2, 1, 0));
            };
            let triangle = |e: &mut RenderCommandEncoder| {
                ok(name, e.draw_primitives(PrimitiveType::Triangle, 4, 3, 1, 0));
            };
            e.set_line_width(4.0);
            draw(&mut e, 0);
            draw(&mut e, 0);
            // The bind of a pipeline that takes no width leaves none.
            triangle(&mut e);
            draw(&mut e, 0);
            e.set_line_width(1.0);
            draw(&mut e, 2);
            e.set_line_width(4.0);
            triangle(&mut e);
            draw(&mut e, 8);
            // Set and set back between two draws: nothing to record.
            e.set_line_width(2.0);
            e.set_line_width(4.0);
            draw(&mut e, 8);
            e.end_encoding();
            let mut e = rig.encoder(name, &command_buffer, false);
            draw(&mut e, 10);
            e.end_encoding();
            let recorded = command_buffer.line_widths_for_test();
            ran(name, &command_buffer);
            let (drawn, wide) = (rig.read(), device.core().capabilities.wide_lines);
            let thick = if wide { 4 } else { 1 };
            let rows = drawn.rows(20);
            println!("wide_lines: {name}: rows {rows:?}, widths recorded {recorded:?}");
            let within = |from, to| -> Vec<u32> {
                (rows.iter().copied())
                    .filter(|row| (from..to).contains(row))
                    .collect()
            };
            for (from, to, edge, width) in [
                (0, 9, 4, thick),
                (9, 15, 12, 1),
                (21, 28, 26, thick),
                (28, 32, 30, 1),
            ] {
                let got = within(from, to);
                assert!(covers(&got, edge, width), "{name}: at {edge}: {got:?}");
            }
            assert!(within(15, 21).is_empty(), "{name}: {rows:?}");
            assert!(drawn.rows(4).contains(&18), "{name}: the filled triangle");
            let want: &[f32] = match wide {
                true => &[4.0, 4.0, 1.0, 4.0, 1.0],
                false => &[],
            };
            assert_eq!(recorded, want, "{name}: the widths recorded");
        });
    }

    #[test]
    fn every_device_draws_triangles_edges_at_the_width_and_fills_alike() {
        let points = [[4.0, 24.0], [28.0, 24.0], [16.0, 6.0]];
        each_device_and_without(Without::WideLines, |name, _, device| {
            let rig = Rig::new(name, &device, &points);
            let drawn = |mode, width| {
                rig.drawn(name, &device, |e| {
                    ok(name, e.set_triangle_fill_mode(mode));
                    e.set_line_width(width);
                    ok(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                })
            };
            let filled = drawn(TriangleFillMode::Fill, 1.0);
            assert!(filled.rows(16).len() > 14, "{name}: a filled triangle");
            assert!(
                filled == drawn(TriangleFillMode::Fill, 4.0),
                "{name}: a filled triangle at width 4 covers what it covers at 1"
            );
            let profile = device.translator().profile();
            let mode = metal2vulkan::metal::state::polygon_mode(TriangleFillMode::Lines, profile);
            if mode.is_err() {
                skipped(name, "no triangles drawn as their edges");
                return;
            }
            let thick = if device.core().capabilities.wide_lines {
                4
            } else {
                1
            };
            for (width, want) in [(4.0, thick), (1.0, 1)] {
                let edges = drawn(TriangleFillMode::Lines, width);
                // The lower edge, away from the other two.
                for x in 14..19 {
                    let mut rows = edges.rows(x);
                    rows.retain(|&row| row > 16);
                    assert!(
                        covers(&rows, 24, want),
                        "{name}: width {width}: column {x}: {rows:?}"
                    );
                }
                println!(
                    "wide_lines: {name}: edges at width {width}: {:?}",
                    edges.rows(16)
                );
            }
        });
    }

    /// Three commands that inherit the encoder's pipeline state and buffers, a line, a filled
    /// triangle and a line, executed at width 4, then at the next encoder's 1.
    fn executes_lines(name: &str, device: &Device) {
        let points = [
            [2.0, 6.0],
            [30.0, 6.0],
            [2.0, 12.0],
            [2.0, 20.0],
            [12.0, 12.0],
            [2.0, 26.0],
            [30.0, 26.0],
        ];
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types = IndirectCommandType::DRAW;
        d.inherit_pipeline_state = true;
        d.inherit_buffers = true;
        let commands = match device.new_indirect_command_buffer(&d, 3) {
            Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::Extension,
            })) => {
                skipped(name, "no form of indirect command buffers");
                return;
            }
            made => ok(name, made),
        };
        for (at, kind, first, count) in [
            (0, PrimitiveType::Line, 0, 2),
            (1, PrimitiveType::Triangle, 2, 3),
            (2, PrimitiveType::Line, 5, 2),
        ] {
            let command = ok(name, commands.indirect_render_command(at));
            ok(name, command.draw_primitives(kind, first, count, 1, 0));
        }
        let rig = Rig::new(name, device, &points);
        let thick = if device.core().capabilities.wide_lines {
            4
        } else {
            1
        };
        for (width, want) in [(4.0, thick), (1.0, 1)] {
            let drawn = rig.drawn(name, device, |e| {
                e.set_line_width(width);
                ok(name, e.execute_commands_in_buffer(&commands, 0..3));
            });
            let rows = drawn.rows(20);
            println!("wide_lines: {name}: executed at width {width}: rows {rows:?}");
            let (above, below): (Vec<u32>, Vec<u32>) = rows.iter().partition(|&&row| row < 16);
            assert!(covers(&above, 6, want), "{name}: width {width}: {rows:?}");
            assert!(covers(&below, 26, want), "{name}: width {width}: {rows:?}");
            assert!(drawn.rows(4).contains(&15), "{name}: the filled triangle");
        }
    }

    #[test]
    fn every_device_executes_lines_at_the_encoder_s_width() {
        each_device_and_without(Without::WideLines, |name, _, device| {
            executes_lines(name, &device)
        });
        each_form(|name, _, device| executes_lines(name, &device));
    }

    #[test]
    fn a_pipeline_that_draws_no_lines_names_no_line_width() {
        use vk::PrimitiveTopology as T;
        each_device_and_without(Without::WideLines, |name, _, device| {
            let library = examples();
            let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
            let mut discards = plain.clone();
            discards.fragment = None;
            discards.rasterization_enabled = false;
            let wide = device.core().capabilities.wide_lines;
            // The pipelines and libraries `make` hands the driver that take the line width, of
            // those that hold the vertex stage, and of the others.
            let taken = |compiled: &crate::render::RenderCompiled, before: usize| {
                let calls = lock(&compiled.passes)[before..].to_vec();
                let vertex = vk::ShaderStageFlags::VERTEX.as_raw();
                let (fronts, others): (Vec<PipelineCall>, Vec<_>) =
                    (calls.into_iter()).partition(|call| call.stages & vertex != 0);
                let widths =
                    |calls: Vec<PipelineCall>| calls.iter().map(|call| call.line_width).collect();
                let widths: [Vec<bool>; 2] = [fronts, others].map(widths);
                widths
            };
            let polygon = metal2vulkan::metal::state::polygon_mode(
                TriangleFillMode::Lines,
                device.translator().profile(),
            );
            for (what, d) in [("rasterizes", &plain), ("discards", &discards)] {
                let state = state(name, &device, d);
                let compiled = &*state.inner.compiled;
                let [fronts, others] = taken(compiled, 0);
                assert!(!fronts.is_empty(), "{name}: {what}");
                assert!(
                    !fronts.iter().chain(&others).any(|&takes| takes),
                    "{name}: {what}: the triangle class's"
                );
                for (class, lines) in [
                    (T::LINE_LIST, false),
                    (T::POINT_LIST, false),
                    (T::TRIANGLE_LIST, true),
                ] {
                    if lines && polygon.is_err() {
                        continue;
                    }
                    let raster = Raster {
                        polygon: match lines {
                            true => Polygon::Edges,
                            false => Polygon::Fill,
                        },
                        ..Raster::default()
                    };
                    let before = lock(&compiled.passes).len();
                    ok(name, compiled.pipeline(class, raster, false, true));
                    let [fronts, others] = taken(compiled, before);
                    let want = wide && what == "rasterizes" && class != T::POINT_LIST;
                    let case = format!(
                        "{name}: {what}: {}, fill mode Lines {lines}",
                        class.as_raw()
                    );
                    println!("wide_lines: {case}: {fronts:?} {others:?}");
                    assert!(!fronts.is_empty(), "{case}");
                    assert!(fronts.iter().all(|&takes| takes == want), "{case}");
                    assert!(!others.iter().any(|&takes| takes), "{case}");
                }
            }
        });
    }
}

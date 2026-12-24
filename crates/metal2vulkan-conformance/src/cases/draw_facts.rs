//! `draw-facts-*`: what one draw's primitives, fragments and results hold, each asked of draws whose
//! pixels every device's rules agree on.
//!
//! - `draw-facts-facing`: `[[front_facing]]` of points, lines and line strips, true under either
//!   winding, and drawn under every cull mode, beside a triangle's own.
//! - `draw-facts-inputs`: `[[amplification_count]]` where no amplification is set; the barycentric
//!   weights, the flat inputs and the primitive ID of a triangle; and buffers bound at offsets of
//!   four bytes below their arguments' alignment.
//! - `draw-facts-sample-coverage`: the coverage and the samples the runs of a sample-rate
//!   fragment function read, in a pass without attachments.
//! - `draw-facts-visibility`: a counting visibility result over two draws a memory barrier parts.
//! - `draw-facts-patch-ids`: the fragments' `[[primitive_id]]` of patches drawn from a patch start,
//!   through a patch index buffer and as more than one instance; and the one element a constant
//!   vertex layout gives every control point.
//! - `draw-facts-raster-order`: a buffer's word read and written by every overlapping fragment of one
//!   draw, in the primitives' order.
//! - `draw-facts-float-atomics`: the sums of a fragment function that adds to and subtracts from two
//!   `atomic_float`s, over triangles whose edges cut quads: one a covered pixel and none a helper,
//!   which goes on to its derivative.
//! - `draw-facts-covered-line`: a line of a 4-sample state that covers by its fragments' alpha.
//! - `draw-facts-mesh-layers`: the layer each primitive of a mesh function names, in a pass of
//!   four, which every device's `maxMeshOutputLayers` holds.
//! - `draw-facts-indirect-commands`: an indirect command buffer whose commands each draw their own
//!   primitive type, whose indexed strips restart at their own index type's largest value alone, and
//!   whose commands of no vertices, indices or instances draw nothing; and the execution's
//!   visibility result.
//!
//! The rules are the probes' (`front_facing_lines_points.m`, `misaligned_buffer_binds.m`). No edge
//! passes through a pixel's centre, every line runs forward along a row of centres, and a weight is
//! compared as a count of 32nds, which every weight here is. Nothing here can fault a GPU: small
//! targets, every fetch inside its buffer, and no loop but the exchange a float atomic is where a
//! device has no such operation, which a helper must not enter: without that rule one could run on
//! for ever.

use crate::case::{Abort, Case, Handle, MeshFunctions};
use crate::degradation::Degradation;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, StageFunction, TargetShape, TargetSpec, TessellationState, VertexAttribute,
    VertexBufferLayout, VertexLayout, VertexStride, ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::VisibilityResultMode;
use metal2vulkan::metal::{
    BarrierScope, CullMode, IndexType, IndirectCommandType, PixelFormat, PrimitiveType,
    RenderStages, TessellationPartitionMode, VertexFormat, VertexStepFunction, Winding,
};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(
            Scene::new("draw-facts-facing", facing).announcing(&[Degradation::DevicePointSize]),
        ),
        Box::new(
            Scene::new("draw-facts-inputs", inputs).announcing(&[Degradation::DeviceInterpolation]),
        ),
        Box::new(
            Scene::new("draw-facts-sample-coverage", sample_coverage).announcing(&[
                Degradation::ClippedCoverageSplit,
                Degradation::DeviceFragmentRuns,
            ]),
        ),
        Box::new(Scene::new("draw-facts-visibility", visibility)),
        Box::new(Scene::new("draw-facts-patch-ids", patch_ids).announcing(&[
            Degradation::TessellationWinding,
            Degradation::TessellationFactorEdgeCases,
            Degradation::TessellationTriangleOrder,
        ])),
        Box::new(Scene::new("draw-facts-raster-order", raster_order)),
        Box::new(
            Scene::new("draw-facts-float-atomics", float_atomics)
                .announcing(&[Degradation::DeviceInterpolation]),
        ),
        Box::new(Scene::new("draw-facts-covered-line", covered_line)),
        Box::new(Scene::new("draw-facts-mesh-layers", mesh_layers)),
        Box::new(Scene::new(
            "draw-facts-indirect-commands",
            indirect_commands,
        )),
    ]
}

/// The fixture that places vertices at pixel positions and writes each fragment's primitive.
const PLACED: &str = "primitive_ids";

/// Its frame argument for a target of `size`.
fn frame(b: &mut Bench<'_>, size: [u32; 2]) -> Result<Handle, Abort> {
    b.floats(&[size[0] as f32, size[1] as f32, 0.0, 0.0])
}

/// The steps before a draw of `buffers`' vertices: the state, the positions and the frame.
fn placed(pipeline: Handle, [points, frame]: [Handle; 2]) -> [RenderStep; 3] {
    [
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(points, 0),
        RenderStep::vertex_buffer(frame, 1),
    ]
}

/// The steps that count a draw's samples into the pass's visibility buffer at `offset`.
fn counting(offset: u64) -> RenderStep {
    RenderStep::VisibilityResultMode {
        mode: VisibilityResultMode::Counting,
        offset,
    }
}

// ---- The facing ----------------------------------------------------------------------------------

fn facing(b: &mut Bench<'_>) {
    const TILE: u32 = 8;
    let format = PixelFormat::R8Unorm;
    let shapes: [(&str, &str, PrimitiveType, &[f32]); 4] = [
        (
            "points",
            "pi_points",
            PrimitiveType::Point,
            &[2.5, 2.5, 5.5, 5.5],
        ),
        (
            "lines",
            "pi_place",
            PrimitiveType::Line,
            &[1.0625, 1.5, 6.0625, 1.5, 1.0625, 4.5, 6.0625, 4.5],
        ),
        (
            "line-strip",
            "pi_place",
            PrimitiveType::LineStrip,
            &[1.0625, 1.5, 4.0625, 1.5, 6.0625, 1.5],
        ),
        (
            "triangle",
            "pi_place",
            PrimitiveType::Triangle,
            &[1.0, 1.0, 7.25, 1.0, 1.0, 7.25],
        ),
    ];
    for (name, vertex, primitive, points) in shapes {
        b.row(name, |b| {
            // Tile `x` of the target draws under its own winding and cull mode.
            let size = [6 * TILE, TILE];
            let of = b.library("a2_front_facing")?;
            let colors = [Some(ColorState::new(format))];
            let fragment = StageFunction::of(of, "a2_front_facing");
            let spec =
                RenderPipelineSpec::of(StageFunction::named(vertex), Some(fragment), &colors);
            let pipeline = b.pipeline(PLACED, &spec)?;
            let target = b.target(&TargetSpec::plain(format, size))?;
            let held = [b.floats(points)?, frame(b, [TILE, TILE])?];
            // A front face draws 1, a back face the code 51.
            let faces = b.floats(&[1.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 1.0])?;
            let mut steps = placed(pipeline, held).to_vec();
            steps.push(RenderStep::fragment_buffer(faces, 0));
            let mut at = 0.0;
            for winding in [Winding::Clockwise, Winding::CounterClockwise] {
                for cull in [CullMode::None, CullMode::Front, CullMode::Back] {
                    steps.extend([
                        RenderStep::Viewport(ViewportRect::new(
                            [at, 0.0],
                            [f64::from(TILE), f64::from(TILE)],
                        )),
                        RenderStep::FrontFacing(winding),
                        RenderStep::Cull(cull),
                        draw(primitive, points.len() as u32 / 2),
                    ]);
                    at += f64::from(TILE);
                }
            }
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps),
            )])?;
            b.shows_texels("front", target, size, Element::U8, 1)
        });
    }
}

// ---- The inputs ----------------------------------------------------------------------------------

fn inputs(b: &mut Bench<'_>) {
    b.row("amplification-count", |b| {
        const FIXTURE: &str = "vertex_amplification";
        let format = PixelFormat::RGBA16Float;
        let colors = [Some(ColorState::new(format))];
        let spec = RenderPipelineSpec::new("amp_vertex", "amp_fragment", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let offsets = b.floats(&[0.0; 8])?;
        let target = b.target(&TargetSpec::plain(format, [2, 2]))?;
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(offsets, 0),
                RenderStep::triangle(),
            ]),
        )])?;
        // The fragment adds its own id and count to the vertex's.
        b.shows_texels("sums", target, [2, 2], Element::F16, 4)
    });
    b.row("weights", |b| {
        const SIZE: [u32; 2] = [16, 16];
        let (float, uint) = (PixelFormat::RGBA32Float, PixelFormat::RGBA32Uint);
        let formats = [float, float, uint, uint];
        let colors = formats.map(|format| Some(ColorState::new(format)));
        let spec = RenderPipelineSpec::new("pt_vertex", "pt_full", &colors);
        let pipeline = b.pipeline("rt6_private_types", &spec)?;
        // A right triangle of the target's sides, whose weights at the centres are whole 32nds.
        let corners = [[-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]];
        let corners: Vec<f32> = corners
            .iter()
            .flat_map(|[x, y]| [*x, *y, 0.0, 1.0])
            .collect();
        let positions = b.floats(&corners)?;
        let offsets = b.floats(&[0.0; 8])?;
        let mut targets = Vec::new();
        for format in formats {
            targets.push(b.target(&TargetSpec::plain(format, SIZE))?);
        }
        let attached = targets
            .iter()
            .map(|target| PassColor::cleared(*target, [0.0; 4]));
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(attached.collect()).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(positions, 0),
                RenderStep::vertex_buffer(offsets, 1),
                RenderStep::Scissor(ScissorBox::new(0, 0, 6, 6)),
                RenderStep::triangle(),
            ]),
        )])?;
        let weights = b.texels(targets[0], SIZE, Element::F32, 4)?;
        let counts = (weights.as_chunks::<4>().0.iter())
            .map(|word| (f32::from_le_bytes(*word) * 32.0).round() as u8)
            .collect();
        b.shows("weights-in-32nds", counts, Element::U8, SIZE[0] * 4);
        // The flat inputs, then the primitive ID and the facing.
        b.shows_texels("flat", targets[2], SIZE, Element::U32, 4)?;
        b.shows_texels("primitive", targets[3], SIZE, Element::U32, 4)
    });
    b.row("buffers-off-alignment", |b| {
        const SIZE: [u32; 2] = [8, 8];
        let format = PixelFormat::RGBA8Unorm;
        let colors = [Some(ColorState::new(format))];
        let spec = RenderPipelineSpec::new("psb_rect", "psb_solid", &colors);
        let pipeline = b.pipeline("psb_reads", &spec)?;
        // A rectangle one word into its buffer and one three words in, a color likewise.
        let rectangles =
            b.floats(&[9.0, -1.0, 0.0, 0.0, 1.0, 9.0, 9.0, 0.0, -1.0, 1.0, 0.0, 9.0])?;
        let colors = b.floats(&[9.0, 1.0, 0.0, 0.2, 1.0, 9.0, 9.0, 0.0, 1.0, 0.6, 1.0, 9.0])?;
        let target = b.target(&TargetSpec::plain(format, SIZE))?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        for offset in [4, 28] {
            steps.extend([
                RenderStep::VertexBuffer {
                    buffer: rectangles,
                    offset,
                    index: 0,
                },
                RenderStep::FragmentBuffer {
                    buffer: colors,
                    offset,
                    index: 0,
                },
                draw(PrimitiveType::Triangle, 6),
            ]);
        }
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps),
        )])?;
        b.shows_texels("color", target, SIZE, Element::U8, 4)
    });
}

// ---- The samples ---------------------------------------------------------------------------------

fn sample_coverage(b: &mut Bench<'_>) {
    // A pixel's four words: the union of the coverages its runs read, the union of their samples,
    // how many ran, and 1 where a run's sample lay outside its coverage. A triangle a device cuts
    // into pieces at a pixel leaves them all as they are.
    b.row("fullscreen", |b| {
        let spec = RenderPipelineSpec::new("cov_cover", "cov_loop_union", &[]).multisampled(4);
        let pipeline = b.pipeline("coverage_loop", &spec)?;
        let words = b.zeroed(128)?;
        b.render(&[RenderWork::Pass(
            RenderPass::sized([2, 2]).sampled(4).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::fragment_buffer(words, 0),
                RenderStep::triangle(),
            ]),
        )])?;
        let words = b.read(words, 64)?;
        b.shows("words", words, Element::U32, 4);
        Ok(())
    });
}

// ---- Visibility ----------------------------------------------------------------------------------

fn visibility(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [8, 8];
    let format = PixelFormat::R8Unorm;
    let after = RenderStages::VERTEX;
    let barrier = RenderStep::BarrierScope {
        scope: BarrierScope::BUFFERS,
        after,
        before: after,
    };
    for (name, between) in [
        ("across-a-barrier", vec![barrier.clone()]),
        // The word at 8 counts the draw after the barrier, the word at 0 the one before it.
        ("one-each-side", vec![barrier, counting(8)]),
    ] {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(format))];
            let spec = RenderPipelineSpec::new("wm_vertex", "wm_fill", &colors);
            let pipeline = b.pipeline("wm_samples", &spec)?;
            let color = b.floats(&[1.0; 4])?;
            let target = b.target(&TargetSpec::plain(format, SIZE))?;
            let counts = b.zeroed(16)?;
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::fragment_buffer(color, 0),
                counting(0),
                RenderStep::Scissor(ScissorBox::new(0, 0, 5, 1)),
                RenderStep::triangle(),
            ];
            steps.extend(between);
            steps.extend([
                RenderStep::Scissor(ScissorBox::new(0, 0, 3, 7)),
                RenderStep::triangle(),
            ]);
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                    .counting_into(counts)
                    .drawing(steps),
            )])?;
            let counts = b.read(counts, 16)?;
            b.shows("samples", counts, Element::U64, 2);
            Ok(())
        });
    }
}

// ---- Patches -------------------------------------------------------------------------------------

fn patch_ids(b: &mut Bench<'_>) {
    const FIXTURE: &str = "tess_primitive_ids";
    const SIZE: [u32; 2] = [8, 8];
    let format = PixelFormat::RGBA32Uint;
    for (name, indexed) in [("from-a-start", false), ("through-an-index-buffer", true)] {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(format))];
            let mut spec = RenderPipelineSpec::new(
                "tess_primitive_ids",
                "tess_primitive_ids_fragment",
                &colors,
            );
            spec.tessellation =
                Some(TessellationState::new().partitioned(TessellationPartitionMode::Integer));
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            // Four half factors of 1, read by every patch.
            let factors = b.words(&[0x3c00_3c00; 2])?;
            let indices = b.words(&[7, 2, 0, 3])?;
            let target = b.target(&TargetSpec::plain(format, SIZE))?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::TessellationFactorBuffer {
                        buffer: Some(factors),
                        offset: 0,
                        instance_stride: 0,
                    },
                    RenderStep::DrawPatches {
                        control_points: 3,
                        first: 1,
                        count: 3,
                        patch_indices: indexed.then_some(indices),
                        patch_index_offset: 0,
                        instances: 2,
                        base_instance: 0,
                    },
                ]),
            )])?;
            // The primitive ID, the patch ID, the instance and 1.
            b.shows_texels("ids", target, SIZE, Element::U32, 4)
        });
    }
    // A control point's attribute on a constant layout is that layout's first element, for every
    // control point of any patch.
    b.row("constant-control-points", |b| {
        const FIXTURE: &str = "rt6_patch_index";
        let attributes = [
            VertexAttribute::new(0, VertexFormat::UInt, 4, 0),
            VertexAttribute::new(1, VertexFormat::UInt, 0, 1),
        ];
        let layout = |index, stride, step, rate| VertexBufferLayout {
            index,
            stride: VertexStride::Bytes(stride),
            step,
            rate,
        };
        let layouts = [
            layout(0, 8, VertexStepFunction::Constant, 0),
            layout(1, 4, VertexStepFunction::PerPatch, 1),
        ];
        let spec = RenderPipelineSpec::tessellating(
            StageFunction::named(FIXTURE),
            VertexLayout::new(&attributes, &layouts),
            TessellationState::new().partitioned(TessellationPartitionMode::Integer),
        );
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let factors = b.words(&[0x3c00_3c00; 2])?;
        // The first element's word at the attribute's offset is 4, every other word another.
        let tags = b.words(&[5, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])?;
        let words = b.words(&[0x21, 0x22, 0x23])?;
        let marks = b.zeroed(24)?;
        b.render(&[RenderWork::Pass(RenderPass::sized([1, 1]).drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(tags, 0),
            RenderStep::vertex_buffer(words, 1),
            RenderStep::vertex_buffer(marks, 2),
            RenderStep::TessellationFactorBuffer {
                buffer: Some(factors),
                offset: 0,
                instance_stride: 0,
            },
            RenderStep::DrawPatches {
                control_points: 3,
                first: 1,
                count: 1,
                patch_indices: None,
                patch_index_offset: 0,
                instances: 1,
                base_instance: 0,
            },
        ]))])?;
        // The patch's word, its ID and its three control points' tags.
        let marks = b.read(marks, 24)?;
        b.shows("marks", marks, Element::U32, 6);
        Ok(())
    });
}

// ---- Raster order --------------------------------------------------------------------------------

fn raster_order(b: &mut Bench<'_>) {
    const FIXTURE: &str = "ipo_primitive_order";
    const SIZE: [u32; 2] = [4, 4];
    for (name, triangles, instances) in [("primitives", 9, 1), ("instances", 1, 9)] {
        b.row(name, |b| {
            let spec = RenderPipelineSpec::new("ipo_fan", "ipo_rog_buffer", &[]);
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let start: Vec<u32> = (0..16).collect();
            let words = b.words(&start)?;
            let width = b.words(&[SIZE[0]])?;
            b.render(&[RenderWork::Pass(RenderPass::sized(SIZE).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::fragment_buffer(words, 0),
                RenderStep::fragment_buffer(width, 1),
                RenderStep::Draw {
                    primitive: PrimitiveType::Triangle,
                    first: 0,
                    count: 3 * triangles,
                    instances,
                },
            ]))])?;
            let words = b.read(words, 64)?;
            b.shows("words", words, Element::U32, SIZE[0]);
            Ok(())
        });
    }
}

// ---- Float atomics beside helpers ----------------------------------------------------------------

fn float_atomics(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [64, 64];
    const TRIANGLES: u32 = 64;
    let format = PixelFormat::RGBA32Float;
    // MSL has no atomic narrower than 32 bits, so `atomic_float` is the one such call to ask.
    for (name, fragment) in [
        ("every-pixel", "ffa_both"),
        ("after-a-discard", "ffa_after_discard"),
    ] {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(format))];
            let spec = RenderPipelineSpec::new("ffa_cells", fragment, &colors);
            let pipeline = b.pipeline("fragment_float_atomics", &spec)?;
            let words = b.floats(&[0.0; 2])?;
            let target = b.target(&TargetSpec::plain(format, SIZE))?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::fragment_buffer(words, 0),
                    draw(PrimitiveType::Triangle, 3 * TRIANGLES),
                ]),
            )])?;
            let sums = b.read(words, 8)?;
            b.shows("sums", sums, Element::F32, 2);
            // A pixel drawn holds the derivatives of its own place, 1 and 1 but for the
            // interpolation's rounding, which counts of 64ths leave out.
            let texels = b.texels(target, SIZE, Element::F32, 4)?;
            let texels = (texels.as_chunks::<4>().0.iter())
                .map(|word| (f32::from_le_bytes(*word) * 64.0).round() as u8)
                .collect();
            b.shows("derivatives-in-64ths", texels, Element::U8, SIZE[0] * 4);
            Ok(())
        });
    }
}

// ---- A line that covers by its alpha -------------------------------------------------------------

fn covered_line(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [16, 8];
    let format = PixelFormat::RGBA8Unorm;
    for (name, covering) in [("plain", false), ("alpha-to-coverage", true)] {
        b.row(name, |b| {
            let of = b.library("psc_sample_coverage")?;
            let colors = [Some(ColorState::new(format))];
            let fragment = StageFunction::of(of, "psc_white");
            let vertex = StageFunction::named("pi_place");
            let mut spec = RenderPipelineSpec::of(vertex, Some(fragment), &colors).multisampled(4);
            spec.alpha_to_coverage = covering;
            let pipeline = b.pipeline(PLACED, &spec)?;
            let held = [b.floats(&[2.0625, 3.5, 14.0625, 3.5])?, frame(b, SIZE)?];
            let samples = b.target(&TargetSpec::plain(format, SIZE).multisampled(4))?;
            let resolve = b.target(&TargetSpec::plain(format, SIZE))?;
            let mut steps = placed(pipeline, held).to_vec();
            // The line's ends, whose samples a device's own rule covers, lie past the scissor.
            steps.extend([
                RenderStep::Scissor(ScissorBox::new(4, 0, 8, 8)),
                draw(PrimitiveType::Line, 2),
            ]);
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![
                    PassColor::cleared(samples, [0.0; 4]).resolving(resolve)
                ])
                .drawing(steps),
            )])?;
            b.shows_texels("resolved", resolve, SIZE, Element::U8, 4)
        });
    }
}

// ---- A mesh function's layers --------------------------------------------------------------------

fn mesh_layers(b: &mut Bench<'_>) {
    const LAYERS: u32 = 4;
    const SIZE: [u32; 2] = [2, 2];
    // The grid's threadgroups draw into all four layers from the last, or into the first two.
    for (name, groups) in [("each-layer", LAYERS), ("two-of-four", 2)] {
        b.row(name, |b| {
            let functions = MeshFunctions {
                object: None,
                mesh: "mesh_layers",
                fragment: "mesh_layers_fragment",
                attachments: 1,
                depth: false,
                constants: None,
            };
            let pipeline = b.mesh_pipeline("mesh_layers", &functions)?;
            let target =
                TargetSpec::plain(PixelFormat::RGBA32Uint, SIZE).shaped(TargetShape::array(LAYERS));
            let target = b.target(&target)?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                    .layered(LAYERS)
                    .drawing(vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::DrawMeshThreadgroups {
                            groups: [groups, 1, 1],
                            mesh: [3, 1, 1],
                        },
                    ]),
            )])?;
            for layer in 0..LAYERS {
                let at = (ReadAt::new(0, layer), Plane::Whole);
                let texels = b.texels_at(target, at, SIZE, Element::U32, 4)?;
                b.shows(&format!("layer-{layer}"), texels, Element::U32, SIZE[0] * 4);
            }
            Ok(())
        });
    }
}

// ---- Indirect commands ---------------------------------------------------------------------------

/// The vertices of a command's 8 by 8 tile: a square's corners, then a point's, a list of two
/// lines' and a strip's.
const TILE_POINTS: [[f32; 2]; 13] = [
    [1.0, 1.0],
    [7.25, 1.0],
    [1.0, 7.25],
    [7.25, 7.25],
    [2.5, 2.5],
    [5.5, 5.5],
    [1.0625, 1.5],
    [6.0625, 1.5],
    [1.0625, 4.5],
    [6.0625, 4.5],
    [1.0625, 6.5],
    [4.0625, 6.5],
    [6.0625, 6.5],
];

/// What a command draws of its tile.
#[derive(Clone, Copy)]
enum Drawn {
    /// Vertices of the tile, from the first: how many, and how many instances.
    Vertices(PrimitiveType, u32, u32, u32),
    /// Indices from the first in the index buffer of a type: how many, and how many instances,
    /// each index moved by this many vertices from the tile's first.
    Indices(PrimitiveType, IndexType, u32, u32, u32, i32),
    /// No call at all.
    Nothing,
}

fn indirect_commands(b: &mut Bench<'_>) {
    use PrimitiveType::{Line, LineStrip, Point, Triangle, TriangleStrip};
    use {IndexType::UInt16, IndexType::UInt32};
    let own_types = [
        Drawn::Vertices(Point, 4, 2, 1),
        Drawn::Vertices(Line, 6, 4, 1),
        Drawn::Vertices(LineStrip, 10, 3, 1),
        Drawn::Vertices(Triangle, 0, 3, 1),
        Drawn::Vertices(TriangleStrip, 0, 4, 1),
    ];
    let strips = [
        // Two triangles, the largest 16-bit index between them.
        Drawn::Indices(TriangleStrip, UInt16, 0, 7, 1, 0),
        // The same of 32-bit indices.
        Drawn::Indices(TriangleStrip, UInt32, 0, 7, 1, 0),
        // A strip of 32-bit indices from 0xffff, which names a vertex.
        Drawn::Indices(TriangleStrip, UInt32, 7, 4, 1, -0xffff),
    ];
    let empty = [
        Drawn::Vertices(Triangle, 0, 0, 1),
        Drawn::Vertices(Triangle, 0, 3, 0),
        Drawn::Indices(Triangle, UInt16, 0, 0, 1, 0),
        Drawn::Indices(Triangle, UInt32, 0, 3, 0, 0),
        Drawn::Nothing,
        Drawn::Vertices(Triangle, 0, 3, 1),
    ];
    for (name, commands) in [
        ("own-primitive-types", &own_types[..]),
        ("strips-of-each-index-type", &strips[..]),
        ("commands-that-draw-nothing", &empty[..]),
    ] {
        b.row(name, |b| run_commands(b, commands));
    }
}

fn run_commands(b: &mut Bench<'_>, commands: &[Drawn]) -> Result<(), Abort> {
    let format = PixelFormat::RGBA32Uint;
    let size = [8 * commands.len() as u32, 8];
    let colors = [Some(ColorState::new(format))];
    let state = |b: &mut Bench<'_>, vertex| {
        let spec = RenderPipelineSpec::new(vertex, "pi_ids", &colors).for_indirect_commands();
        b.pipeline(PLACED, &spec)
    };
    let points = state(b, "pi_points")?;
    let others = state(b, "pi_place")?;
    let mut vertices = Vec::new();
    for tile in 0..commands.len() {
        for [x, y] in TILE_POINTS {
            vertices.extend([x + 8.0 * tile as f32, y]);
        }
    }
    let vertices = b.floats(&vertices)?;
    let frame = frame(b, size)?;
    let narrow: [u16; 8] = [0, 1, 2, 0xffff, 1, 3, 2, 0];
    let narrow: Vec<u8> = narrow
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect();
    let narrow = b.buffer(&narrow)?;
    let wide = [
        0,
        1,
        2,
        u32::MAX,
        1,
        3,
        2,
        0xffff,
        0x1_0000,
        0x1_0001,
        0x1_0002,
    ];
    let wide = b.words(&wide)?;

    let mut encoded = Vec::new();
    for (tile, drawn) in commands.iter().enumerate() {
        let base = tile as u32 * TILE_POINTS.len() as u32;
        let bound = |state| {
            vec![
                RenderCommandStep::Pipeline(state),
                RenderCommandStep::VertexBuffer {
                    buffer: vertices,
                    offset: 0,
                    index: 0,
                },
                RenderCommandStep::VertexBuffer {
                    buffer: frame,
                    offset: 0,
                    index: 1,
                },
            ]
        };
        encoded.push(EncodedCommand::Render(match *drawn {
            Drawn::Nothing => Vec::new(),
            Drawn::Vertices(primitive, first, count, instances) => {
                let mut steps = bound(match primitive {
                    PrimitiveType::Point => points,
                    _ => others,
                });
                steps.push(RenderCommandStep::Draw {
                    primitive,
                    first: base + first,
                    count,
                    instances,
                    base_instance: 0,
                });
                steps
            }
            Drawn::Indices(primitive, index_type, first, count, instances, moved) => {
                let mut steps = bound(others);
                let (indices, bytes) = match index_type {
                    IndexType::UInt16 => (narrow, 2),
                    IndexType::UInt32 => (wide, 4),
                };
                steps.push(RenderCommandStep::DrawIndexed {
                    primitive,
                    count,
                    index_type,
                    indices,
                    offset: u64::from(first) * bytes,
                    instances,
                    base_vertex: base as i32 + moved,
                    base_instance: 0,
                });
                steps
            }
        }));
    }
    let mut descriptor = IcbDescriptor::new();
    descriptor.command_types = IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED;
    descriptor.max_vertex_buffer_bind_count = 2;
    let icb = b.commands(&descriptor, &encoded)?;
    let target = b.target(&TargetSpec::plain(format, size))?;
    let counts = b.zeroed(8)?;
    let mut steps: Vec<RenderStep> = ([vertices, frame, narrow, wide].into_iter())
        .map(|buffer| RenderStep::UseBuffer {
            buffer,
            write: false,
            stages: crate::case::STAGE_VERTEX,
        })
        .collect();
    steps.extend([
        counting(0),
        RenderStep::ExecuteCommands {
            commands: icb,
            first: 0,
            count: commands.len() as u64,
        },
    ]);
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
            .counting_into(counts)
            .drawing(steps),
    )])?;
    // A pixel holds one more than its primitive in its high four bits, and its provoking vertex's
    // place in the tile in its low ones.
    let texels = b.texels(target, size, Element::U32, 4)?;
    let texels: Vec<u32> = (texels.as_chunks::<4>().0.iter())
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    let drawn = (texels.as_chunks::<4>().0.iter())
        .map(|[primitive, vertex, _, one]| {
            let place = vertex % TILE_POINTS.len() as u32;
            (one * ((primitive + 1) * 16 + place)) as u8
        })
        .collect();
    b.shows("drawn", drawn, Element::U8, size[0]);
    let counts = b.read(counts, 8)?;
    b.shows("samples", counts, Element::U64, 1);
    Ok(())
}

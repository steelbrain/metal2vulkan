//! What patch draws hand a post-tessellation vertex function: the control points of a function that
//! states no count of them, the patch, instance and base instance IDs, and the points a control-point
//! index buffer names.
//!
//! | case | what its rows read |
//! |---|---|
//! | [`OPEN`] | `patch_control_point<T>::size()` as a loop's bound, for draws of four and of five control points a quad: in order, one after the other through one state, through a patch index buffer, through control-point indices of 16 and 32 bits, from an argument buffer, and through a state made for indirect command buffers |
//! | [`COMMANDED`] | the same loop for two commands of one indirect command buffer, a quad of four and one of five, in order and through control-point indices of 16 bits |
//! | [`BASES`] | `[[patch_id]]`, `[[instance_id]]` and `[[base_instance]]` of draws from patch and instance bases, plain, through a patch index buffer and from an argument buffer |
//! | [`LITERAL`] | the first of sixteen control points a quad, whose position lies in a `float3`, and an attribute of the patch |
//! | [`INDEXED`] | three control points' values of patches drawn in order, and through control-point indices of 16 and 32 bits, each with and without a patch index buffer |
//! | [`BOOLS`] | a `bool` and a `bool4` of a control point and of a patch, from the signed integer formats of each width and lane count, or that no state is made |
//! | [`FACTORED`] | the same values through indices of 32 bits, of the patches whose factors, stepped by instance or by patch and instance, are not zero, and of patches whose factors are scaled |
//!
//! # Why this family is safe
//!
//! Every factor is 0, 1 or 2 and every draw at most eight patches, or three of two instances. Each
//! index names a control point the buffer holds. The one loop runs over a patch's control points.

use crate::case::{Abort, Case, Handle, STAGE_VERTEX};
use crate::degradation::Degradation;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction,
    TargetSpec, TessellationState, VertexAttribute, VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    IndirectCommandType, PixelFormat, TessellationControlPointIndexType,
    TessellationFactorStepFunction, VertexFormat, VertexStepFunction,
};

/// The cases' names.
pub const OPEN: &str = "shader-patch-control-point-count";
pub const COMMANDED: &str = "commands-draw-patches-of-their-own-count";
pub const BASES: &str = "shader-patch-draw-bases";
pub const LITERAL: &str = "shader-patch-sixteen-control-points";
pub const INDEXED: &str = "shader-patch-control-point-indices";
pub const FACTORED: &str = "shader-patch-indices-beside-stepped-factors";
pub const BOOLS: &str = "shader-patch-casts-to-bools";

/// The notices a pipeline that tessellates announces.
const TESSELLATED: [Degradation; 3] = [
    Degradation::TessellationWinding,
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationTriangleOrder,
];

/// The notices one that tessellates, hands a colour on and may draw commands, each by its own
/// factor scale, announces.
const COMMANDS: [Degradation; 5] = [
    Degradation::TessellationWinding,
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationTriangleOrder,
    Degradation::DeviceInterpolation,
    Degradation::TessellationFactorScale,
];

/// The notices one that tessellates by stepped and scaled factors announces.
const FACTORS: [Degradation; 5] = [
    Degradation::TessellationWinding,
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationTriangleOrder,
    Degradation::TessellationFactorInstance,
    Degradation::TessellationFactorScale,
];

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new(OPEN, control_point_count).announcing(&COMMANDS)),
        Box::new(Scene::new(COMMANDED, commanded_count).announcing(&COMMANDS)),
        Box::new(Scene::new(BASES, draw_bases).announcing(&TESSELLATED)),
        Box::new(Scene::new(LITERAL, sixteen_control_points).announcing(&TESSELLATED)),
        Box::new(Scene::new(INDEXED, indexed).announcing(&TESSELLATED)),
        Box::new(Scene::new(FACTORED, factored).announcing(&FACTORS)),
        Box::new(Scene::new(BOOLS, casts_to_bools).announcing(&TESSELLATED)),
    ]
}

/// The halves 1 and 2.
const ONE: u16 = 0x3c00;
const TWO: u16 = 0x4000;

/// A buffer of six half factors of `factor`, which every patch reads.
fn factors(b: &mut Bench<'_>, factor: u16) -> Result<RenderStep, Abort> {
    let bytes: Vec<u8> = [factor; 6].into_iter().flat_map(u16::to_le_bytes).collect();
    Ok(RenderStep::TessellationFactorBuffer {
        buffer: Some(b.buffer(&bytes)?),
        offset: 0,
        instance_stride: 0,
    })
}

/// A layout of `stride` bytes in buffer `index`, stepped once a control point.
const fn control_points(index: u32, stride: u32) -> VertexBufferLayout {
    VertexBufferLayout {
        index,
        stride: VertexStride::Bytes(stride),
        step: VertexStepFunction::PerPatchControlPoint,
        rate: 1,
    }
}

/// How the draws of a row of [`OPEN`] reach their control points.
#[derive(Clone, Copy)]
enum Reached {
    /// In order, `[[patch_id]]` the patch's position.
    InOrder,
    /// In order, each patch a draw of its own, the first of four and the second of five.
    ByTwoDraws,
    /// Through a patch index buffer that names the two patches in turn.
    ByPatch,
    /// Through a control-point index buffer of this type, its indices turned about.
    ByPoint(TessellationControlPointIndexType),
    /// In order, the draw's patches from an argument buffer.
    ByArguments,
    /// In order, through a state made for indirect command buffers.
    ForCommands,
}

/// The vertex function whose patches state no count, `[[patch(quad)]]`, and its target's size.
const COUNTLESS: &str = "patch_control_point_open";
const COUNTLESS_SIZE: [u32; 2] = [16, 8];

/// Two patches of `points` control points: the left half of the target, then the right with every
/// color turned about.
fn two_quads(points: usize) -> Vec<[f32; 6]> {
    /// The corners of a unit square, in the order the function reads them, and a fifth point no
    /// position reads.
    const CORNERS: [[f32; 2]; 5] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]];
    /// Each point's color, whose means over four and over five lie off a half of an 8-bit step.
    const COLORS: [[f32; 4]; 5] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0, 1.0],
    ];
    let point = |at: usize| {
        let (patch, at) = (at / points, at % points);
        let ([x, y], mut color) = (CORNERS[at], COLORS[at]);
        if patch == 1 {
            color.reverse();
        }
        let [r, g, b, a] = color;
        [x + patch as f32 - 1.0, 2.0 * y - 1.0, r, g, b, a]
    };
    (0..2 * points).map(point).collect()
}

/// The state of [`COUNTLESS`], its control points in buffer 0, their indices of `index_type`, made
/// for indirect command buffers where `commands`.
fn countless(
    b: &mut Bench<'_>,
    index_type: TessellationControlPointIndexType,
    commands: bool,
) -> Result<Handle, Abort> {
    let attributes = [
        VertexAttribute::new(0, VertexFormat::Float2, 0, 0),
        VertexAttribute::new(1, VertexFormat::Float4, 8, 0),
    ];
    let layouts = [control_points(0, 24)];
    let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
    let mut spec = RenderPipelineSpec::new(COUNTLESS, "patch_control_point_open_color", &colors);
    spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
    spec.tessellation = Some(TessellationState::new().indexed_by(index_type));
    spec.support_indirect_command_buffers = commands;
    b.pipeline(COUNTLESS, &spec)
}

/// A buffer whose commands draw patches of four control points, then of five, through one state.
fn commanded_count(b: &mut Bench<'_>) {
    use TessellationControlPointIndexType::{None as InOrder, UInt16};
    for (name, index_type) in [("in-order", InOrder), ("by-16-bit-index", UInt16)] {
        b.row(name, |b| {
            let pipeline = countless(b, index_type, true)?;
            let mut held = two_quads(5);
            // The points an index buffer names lie last first.
            let indexed = index_type == UInt16;
            if indexed {
                held.reverse();
            }
            let held = b.floats(&held.concat())?;
            let factors = b.buffer(&[TWO.to_le_bytes(); 6].concat())?;
            let indices: Vec<u8> = (0..10u16).rev().flat_map(u16::to_le_bytes).collect();
            let indices = b.buffer(&indices)?;
            let descriptor = IcbDescriptor {
                command_types: match indexed {
                    true => IndirectCommandType::DRAW_INDEXED_PATCHES,
                    false => IndirectCommandType::DRAW_PATCHES,
                },
                inherit_pipeline_state: true,
                inherit_buffers: true,
                ..IcbDescriptor::new()
            };
            let draw = |(first, control_points): (u32, u32)| {
                EncodedCommand::Render(vec![match indexed {
                    true => RenderCommandStep::DrawIndexedPatches {
                        control_points,
                        first,
                        count: 1,
                        patch_indices: None,
                        patch_index_offset: 0,
                        control_point_indices: indices,
                        control_point_index_offset: 0,
                        instances: 1,
                        base_instance: 0,
                        factors,
                        factor_offset: 0,
                        factor_instance_stride: 0,
                    },
                    false => RenderCommandStep::DrawPatches {
                        control_points,
                        first,
                        count: 1,
                        patch_indices: None,
                        patch_index_offset: 0,
                        instances: 1,
                        base_instance: 0,
                        factors,
                        factor_offset: 0,
                        factor_instance_stride: 0,
                    },
                }])
            };
            let commands = b.commands(&descriptor, &[(0, 4), (1, 5)].map(draw))?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, COUNTLESS_SIZE))?;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(held, 0),
            ];
            steps.extend(
                [held, factors, indices].map(|buffer| RenderStep::UseBuffer {
                    buffer,
                    write: false,
                    stages: STAGE_VERTEX,
                }),
            );
            // A draw of the encoder's own reads its vertex buffer too, else Metal's validation layer
            // calls the binding unused. A patch of factors of 0 draws nothing.
            steps.push(self::factors(b, 0)?);
            steps.push(match indexed {
                true => RenderStep::DrawIndexedPatches {
                    control_points: 4,
                    first: 0,
                    count: 1,
                    patch_indices: None,
                    patch_index_offset: 0,
                    control_point_indices: indices,
                    control_point_index_offset: 0,
                    instances: 1,
                    base_instance: 0,
                },
                false => patches(4, [0, 1], None, [1, 0]),
            });
            steps.push(RenderStep::ExecuteCommands {
                commands,
                first: 0,
                count: 2,
            });
            b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
            b.shows_texels("colors", target, COUNTLESS_SIZE, Element::U8, 4)
        });
    }
}

/// `[[patch(quad)]]`, which states no count: the count is the draw's.
fn control_point_count(b: &mut Bench<'_>) {
    use TessellationControlPointIndexType::{None as InOrder, UInt16, UInt32};
    for (name, points, reached) in [
        ("of-four", 4u32, Reached::InOrder),
        ("of-five", 5, Reached::InOrder),
        ("of-four-then-five", 5, Reached::ByTwoDraws),
        ("of-five-by-patch-index", 5, Reached::ByPatch),
        ("of-five-by-16-bit-index", 5, Reached::ByPoint(UInt16)),
        ("of-five-by-32-bit-index", 5, Reached::ByPoint(UInt32)),
        ("of-five-by-arguments", 5, Reached::ByArguments),
        ("of-five-of-a-state-for-commands", 5, Reached::ForCommands),
    ] {
        b.row(name, |b| {
            let index_type = match reached {
                Reached::ByPoint(index_type) => index_type,
                _ => InOrder,
            };
            let pipeline = countless(b, index_type, matches!(reached, Reached::ForCommands))?;
            let mut held = two_quads(points as usize);
            // The points a control-point index buffer names lie last first.
            if let Reached::ByPoint(_) = reached {
                held.reverse();
            }
            let held = b.floats(&held.concat())?;
            let steps = match reached {
                Reached::InOrder | Reached::ForCommands => {
                    vec![patches(points, [0, 2], None, [1, 0])]
                }
                Reached::ByTwoDraws => vec![
                    patches(4, [0, 1], None, [1, 0]),
                    patches(5, [1, 1], None, [1, 0]),
                ],
                Reached::ByPatch => {
                    let indices = b.words(&[9, 1, 0])?;
                    vec![patches(points, [0, 2], Some((indices, 4)), [1, 0])]
                }
                Reached::ByPoint(index_type) => {
                    let last = 2 * points;
                    let indices: Vec<u8> = match index_type {
                        UInt16 => (0..last)
                            .rev()
                            .flat_map(|at| (at as u16).to_le_bytes())
                            .collect(),
                        _ => (0..last).rev().flat_map(u32::to_le_bytes).collect(),
                    };
                    vec![RenderStep::DrawIndexedPatches {
                        control_points: points,
                        first: 0,
                        count: 2,
                        patch_indices: None,
                        patch_index_offset: 0,
                        control_point_indices: b.buffer(&indices)?,
                        control_point_index_offset: 0,
                        instances: 1,
                        base_instance: 0,
                    }]
                }
                Reached::ByArguments => {
                    // `MTLDrawPatchIndirectArguments`: patches, instances, first patch and base
                    // instance.
                    let arguments = b.words(&[2, 1, 0, 0])?;
                    vec![RenderStep::DrawPatchesIndirect {
                        control_points: points,
                        patch_indices: None,
                        patch_index_offset: 0,
                        arguments,
                        offset: 0,
                    }]
                }
            };
            let factors = factors(b, TWO)?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, COUNTLESS_SIZE))?;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            let mut drawn = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(held, 0),
                factors,
            ];
            drawn.extend(steps);
            b.render(&[RenderWork::Pass(pass.drawing(drawn))])?;
            b.shows_texels("colors", target, COUNTLESS_SIZE, Element::U8, 4)
        });
    }
}

/// `[[patch(quad, 16)]]`: each patch a quad of the whole target, moved by its first control point.
fn sixteen_control_points(b: &mut Bench<'_>) {
    const FIXTURE: &str = "tessellation_literal";
    const SIZE: [u32; 2] = [8, 4];
    const POINTS: usize = 16;
    b.row("colors", |b| {
        let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
        let color = b.library("tess_rendered_patches")?;
        let mut spec = RenderPipelineSpec::of(
            StageFunction::named(FIXTURE),
            Some(StageFunction::of(color, "tess_rendered_patches_fragment")),
            &colors,
        );
        let attributes = [
            VertexAttribute::new(0, VertexFormat::Float3, 0, 0),
            VertexAttribute::new(4, VertexFormat::Float4, 0, 1),
        ];
        let a_patch = VertexBufferLayout {
            step: VertexStepFunction::PerPatch,
            ..control_points(1, 16)
        };
        let layouts = [control_points(0, 12), a_patch];
        spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
        spec.tessellation = Some(TessellationState::new());
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        // The first patch moves by a target's half to the left, the second to the right. The
        // points past a patch's first, which nothing reads, name themselves.
        let held: Vec<f32> = (0..2 * POINTS)
            .flat_map(|at| match at {
                0 => [-1.0, 0.0, 9.0],
                POINTS => [1.0, 0.0, 9.0],
                _ => [at as f32; 3],
            })
            .collect();
        let held = b.floats(&held)?;
        let of_patches = b.floats(&[1.0, 0.0, 0.2, 1.0, 0.0, 1.0, 0.4, 0.6])?;
        let factors = factors(b, TWO)?;
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
        let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
        b.render(&[RenderWork::Pass(pass.drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(held, 0),
            RenderStep::vertex_buffer(of_patches, 1),
            factors,
            patches(POINTS as u32, [0, 2], None, [1, 0]),
        ]))])?;
        b.shows_texels("colors", target, SIZE, Element::U8, 4)
    });
}

/// `drawPatches:` of `[first, count]` patches of `points` control points, through the patch indices
/// `through` holds from its offset, of `[instances, base]` instances.
fn patches(
    points: u32,
    [first, count]: [u32; 2],
    through: Option<(Handle, u64)>,
    [instances, base_instance]: [u32; 2],
) -> RenderStep {
    RenderStep::DrawPatches {
        control_points: points,
        first,
        count,
        patch_indices: through.map(|(buffer, _)| buffer),
        patch_index_offset: through.map_or(0, |(_, offset)| offset),
        instances,
        base_instance,
    }
}

/// The pass that runs a vertex function whose answers go to a buffer, after `steps`.
fn into_a_buffer(steps: Vec<RenderStep>) -> RenderWork {
    RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps))
}

/// The slots `tess_draw_bases` writes: eight patches of four instances, four words each.
const SLOTS: usize = 4 * 8 * 16;

fn draw_bases(b: &mut Bench<'_>) {
    const FIXTURE: &str = "tess_draw_bases";
    for name in ["plain", "from-bases", "patch-indices", "indirect"] {
        b.row(name, |b| {
            let vertex = StageFunction::named("draw_bases_after_tessellation");
            let layout = VertexLayout::new(&[], &[]);
            let spec = RenderPipelineSpec::tessellating(vertex, layout, TessellationState::new());
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let out = b.zeroed(SLOTS)?;
            let step = match name {
                "plain" => patches(3, [0, 2], None, [2, 0]),
                "from-bases" => patches(3, [3, 2], None, [2, 5]),
                "patch-indices" => {
                    let indices = b.words(&[99, 6, 4, 9])?;
                    patches(3, [1, 2], Some((indices, 4)), [2, 1])
                }
                _ => {
                    // `MTLDrawPatchIndirectArguments`: patches, instances, first patch and base
                    // instance.
                    let arguments = b.words(&[0, 2, 2, 5, 6])?;
                    RenderStep::DrawPatchesIndirect {
                        control_points: 3,
                        patch_indices: None,
                        patch_index_offset: 0,
                        arguments,
                        offset: 4,
                    }
                }
            };
            let factors = factors(b, ONE)?;
            b.render(&[into_a_buffer(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(out, 0),
                factors,
                step,
            ])])?;
            let slots = b.read(out, SLOTS)?;
            b.shows("ids", slots, Element::U32, 16);
            Ok(())
        });
    }
}

/// The formats [`BOOLS`] reads, the bytes of a component and the integers the components take in
/// turn: beside 0 and 1, ones whose low bit, low byte or low half is 0, and -1.
const INTEGERS: [(usize, [VertexFormat; 4], [i32; 8]); 3] = [
    (
        1,
        [
            VertexFormat::Char,
            VertexFormat::Char2,
            VertexFormat::Char3,
            VertexFormat::Char4,
        ],
        [0, 1, 2, -1, -128, 3, 64, 0],
    ),
    (
        2,
        [
            VertexFormat::Short,
            VertexFormat::Short2,
            VertexFormat::Short3,
            VertexFormat::Short4,
        ],
        [0, 1, 2, -1, 256, -32768, 128, -256],
    ),
    (
        4,
        [
            VertexFormat::Int,
            VertexFormat::Int2,
            VertexFormat::Int3,
            VertexFormat::Int4,
        ],
        [0, 1, 2, -1, 256, 65536, i32::MIN, 128],
    ),
];

/// Eight patches of one control point: patch `p`'s record holds the integer `p + 3 c` of its format
/// at component `c`.
fn casts_to_bools(b: &mut Bench<'_>) {
    const FIXTURE: &str = "forms/bool_patch_attributes";
    const PATCHES: usize = 8;
    const STRIDE: usize = 16;
    let entries = [
        ("ac_point_bool", 1, VertexStepFunction::PerPatchControlPoint),
        (
            "ac_point_bool4",
            4,
            VertexStepFunction::PerPatchControlPoint,
        ),
        ("ac_patch_bool", 1, VertexStepFunction::PerPatch),
        ("ac_patch_bool4", 4, VertexStepFunction::PerPatch),
    ];
    for (entry, lanes, step) in entries {
        for (width, formats, integers) in INTEGERS {
            for (format, components) in formats.into_iter().zip(1..) {
                b.lone_row(&format!("{entry}/{}", format.name()), |b| {
                    let attributes = [VertexAttribute::new(0, format, 0, 1)];
                    let layouts = [VertexBufferLayout {
                        step,
                        ..control_points(1, STRIDE as u32)
                    }];
                    let spec = RenderPipelineSpec::tessellating(
                        StageFunction::named(entry),
                        VertexLayout::new(&attributes, &layouts),
                        TessellationState::new(),
                    );
                    let Some(pipeline) = b.whether_made("made", FIXTURE, &spec)? else {
                        return Ok(());
                    };
                    let mut records = Vec::with_capacity(PATCHES * STRIDE);
                    for patch in 0..PATCHES {
                        for component in 0..components {
                            let integer = integers[(patch + 3 * component) % 8];
                            records.extend(&integer.to_le_bytes()[..width]);
                        }
                        records.resize((patch + 1) * STRIDE, 0);
                    }
                    let records = b.buffer(&records)?;
                    let out = b.words(&vec![0xdead_beef; PATCHES * lanes])?;
                    let factors = factors(b, ONE)?;
                    b.render(&[into_a_buffer(vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::vertex_buffer(out, 0),
                        RenderStep::vertex_buffer(records, 1),
                        factors,
                        patches(1, [0, PATCHES as u32], None, [1, 0]),
                    ])])?;
                    let read = b.read(out, PATCHES * lanes * 4)?;
                    b.shows("read", read, Element::U32, lanes as u32);
                    Ok(())
                });
            }
        }
    }
}

fn indexed(b: &mut Bench<'_>) {
    use TessellationControlPointIndexType::{None as InOrder, UInt16, UInt32};
    const FIXTURE: &str = "tess_indexed_patches";
    /// Eight patches of two instances, four floats each.
    const LENGTH: usize = 2 * 8 * 16;
    /// The control points of patches 0 to 3 under an index type: no two alike.
    const POINTS: [u32; 12] = [11, 0, 5, 7, 2, 9, 4, 10, 1, 8, 3, 6];
    let attributes = [VertexAttribute::new(0, VertexFormat::Float, 0, 1)];
    let layouts = [control_points(1, 4)];
    for (kind, index_type) in [
        ("in-order", InOrder),
        ("16-bit", UInt16),
        ("32-bit", UInt32),
    ] {
        for (suffix, through) in [("", false), ("-of-patch-indices", true)] {
            b.row(&format!("{kind}{suffix}"), |b| {
                let spec = RenderPipelineSpec::tessellating(
                    StageFunction::named(FIXTURE),
                    VertexLayout::new(&attributes, &layouts),
                    TessellationState::new().indexed_by(index_type),
                );
                let pipeline = b.pipeline(FIXTURE, &spec)?;
                let out = b.zeroed(LENGTH)?;
                let values: Vec<f32> = (0..12).map(|at| (100 + at) as f32).collect();
                let values = b.floats(&values)?;
                let through = match through {
                    // Patches 3 and 1.
                    true => Some((b.words(&[2, 3, 1])?, 4)),
                    false => None,
                };
                // Patch 1 and patch 2, or the two the index buffer names.
                let range = [u32::from(through.is_none()), 2];
                // An index ahead of the first, which the draw's offset passes.
                let points = [0].into_iter().chain(POINTS);
                let (indices, before): (Option<Vec<u8>>, u64) = match index_type {
                    UInt16 => (
                        Some(points.flat_map(|at| (at as u16).to_le_bytes()).collect()),
                        2,
                    ),
                    UInt32 => (Some(points.flat_map(u32::to_le_bytes).collect()), 4),
                    _ => (None, 0),
                };
                let step = match indices {
                    None => patches(3, range, through, [2, 0]),
                    Some(bytes) => RenderStep::DrawIndexedPatches {
                        control_points: 3,
                        first: range[0],
                        count: range[1],
                        patch_indices: through.map(|(buffer, _)| buffer),
                        patch_index_offset: through.map_or(0, |(_, offset)| offset),
                        control_point_indices: b.buffer(&bytes)?,
                        control_point_index_offset: before,
                        instances: 2,
                        base_instance: 0,
                    },
                };
                let factors = factors(b, ONE)?;
                b.render(&[into_a_buffer(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::vertex_buffer(out, 0),
                    RenderStep::vertex_buffer(values, 1),
                    factors,
                    step,
                ])])?;
                let points = b.read(out, LENGTH)?;
                b.shows("points", points, Element::F32, 16);
                Ok(())
            });
        }
    }
}

/// Indexed draws of patches 1 and 2 of two instances. A zero factor culls its patch, so the slots
/// written say whose factors each patch read. No scale culls one: Metal takes only one above zero.
fn factored(b: &mut Bench<'_>) {
    use TessellationFactorStepFunction::{Constant, PerInstance, PerPatchAndPerInstance};
    const FIXTURE: &str = "tess_indexed_patches";
    /// Eight patches of two instances, four floats each.
    const LENGTH: usize = 2 * 8 * 16;
    /// The control points of patches 0 to 2, no two alike.
    const POINTS: [u32; 9] = [5, 0, 7, 2, 8, 4, 1, 6, 3];
    let stepped = |step| TessellationState::new().stepping(step);
    let scales = [Some(1.0f32), Some(2.0)];
    // The state, the patches the factors keep, the bytes from one instance's factors to the
    // next's, and the scale of each of the two draws.
    for (name, state, kept, stride, scales) in [
        (
            "by-instance",
            stepped(PerInstance),
            vec![0, 1],
            8,
            [None; 2],
        ),
        (
            "by-patch-and-instance",
            stepped(PerPatchAndPerInstance),
            vec![0, 0, 1, 0, 1, 0],
            24,
            [None; 2],
        ),
        ("scaled", stepped(Constant).scaled(), vec![1], 0, scales),
    ] {
        b.row(name, |b| {
            let attributes = [VertexAttribute::new(0, VertexFormat::Float, 0, 1)];
            let layouts = [control_points(1, 4)];
            let spec = RenderPipelineSpec::tessellating(
                StageFunction::named(FIXTURE),
                VertexLayout::new(&attributes, &layouts),
                state.indexed_by(TessellationControlPointIndexType::UInt32),
            );
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let out = b.zeroed(LENGTH)?;
            let values: Vec<f32> = (0..9).map(|at| (100 + at) as f32).collect();
            let values = b.floats(&values)?;
            let indices = b.words(&POINTS)?;
            let factors: Vec<u8> = (kept.iter())
                .flat_map(|kept| [kept * ONE; 4])
                .flat_map(u16::to_le_bytes)
                .collect();
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(out, 0),
                RenderStep::vertex_buffer(values, 1),
                RenderStep::TessellationFactorBuffer {
                    buffer: Some(b.buffer(&factors)?),
                    offset: 0,
                    instance_stride: stride,
                },
            ];
            for (first, scale) in [1, 2].into_iter().zip(scales) {
                steps.extend(scale.map(|scale| RenderStep::TessellationFactorScale {
                    bits: scale.to_bits(),
                }));
                steps.push(RenderStep::DrawIndexedPatches {
                    control_points: 3,
                    first,
                    count: 1,
                    patch_indices: None,
                    patch_index_offset: 0,
                    control_point_indices: indices,
                    control_point_index_offset: 0,
                    instances: 2,
                    base_instance: 0,
                });
            }
            b.render(&[into_a_buffer(steps)])?;
            let points = b.read(out, LENGTH)?;
            b.shows("points", points, Element::F32, 16);
            Ok(())
        });
    }
}

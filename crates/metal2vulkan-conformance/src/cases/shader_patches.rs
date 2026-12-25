//! What patch draws hand a post-tessellation vertex function: the control points of a function that
//! states no count of them, the patch, instance and base instance IDs, and the points a control-point
//! index buffer names.
//!
//! | case | what its rows read |
//! |---|---|
//! | [`OPEN`] | `patch_control_point<T>::size()` as a loop's bound, for draws of four and of five control points a quad |
//! | [`BASES`] | `[[patch_id]]`, `[[instance_id]]` and `[[base_instance]]` of draws from patch and instance bases, plain, through a patch index buffer and from an argument buffer |
//! | [`LITERAL`] | the first of sixteen control points a quad, whose position lies in a `float3`, and an attribute of the patch |
//! | [`INDEXED`] | three control points' values of patches drawn in order, and through control-point indices of 16 and 32 bits, each with and without a patch index buffer |
//!
//! # Why this family is safe
//!
//! Every factor is 1 or 2 and every draw at most three patches of two instances. Each index names a
//! control point the buffer holds. The one loop runs over a patch's control points.

use crate::case::{Abort, Case, Handle};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction,
    TargetSpec, TessellationState, VertexAttribute, VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    PixelFormat, TessellationControlPointIndexType, VertexFormat, VertexStepFunction,
};

/// The cases' names.
pub const OPEN: &str = "shader-patch-control-point-count";
pub const BASES: &str = "shader-patch-draw-bases";
pub const LITERAL: &str = "shader-patch-sixteen-control-points";
pub const INDEXED: &str = "shader-patch-control-point-indices";

/// The notices a pipeline that tessellates announces.
const TESSELLATED: [Degradation; 3] = [
    Degradation::TessellationWinding,
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationTriangleOrder,
];

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new(OPEN, control_point_count).announcing(&TESSELLATED)),
        Box::new(Scene::new(BASES, draw_bases).announcing(&TESSELLATED)),
        Box::new(Scene::new(LITERAL, sixteen_control_points).announcing(&TESSELLATED)),
        Box::new(Scene::new(INDEXED, indexed).announcing(&TESSELLATED)),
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

/// `[[patch(quad)]]`, which states no count: the count is the draw's.
fn control_point_count(b: &mut Bench<'_>) {
    const FIXTURE: &str = "patch_control_point_open";
    const SIZE: [u32; 2] = [16, 8];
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
    let attributes = [
        VertexAttribute::new(0, VertexFormat::Float2, 0, 0),
        VertexAttribute::new(1, VertexFormat::Float4, 8, 0),
    ];
    let layouts = [control_points(0, 24)];
    for (name, points) in [("of-four", 4u32), ("of-five", 5)] {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
            let color = "patch_control_point_open_color";
            let mut spec = RenderPipelineSpec::new(FIXTURE, color, &colors);
            spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
            spec.tessellation = Some(TessellationState::new());
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            // The left half of the target, then the right with every color turned about.
            let mut held = Vec::new();
            for patch in 0..2 {
                for at in 0..points as usize {
                    let [x, y] = CORNERS[at];
                    held.extend([x + patch as f32 - 1.0, 2.0 * y - 1.0]);
                    let mut color = COLORS[at];
                    if patch == 1 {
                        color.reverse();
                    }
                    held.extend(color);
                }
            }
            let held = b.floats(&held)?;
            let factors = factors(b, TWO)?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            b.render(&[RenderWork::Pass(pass.drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(held, 0),
                factors,
                patches(points, [0, 2], None, [1, 0]),
            ]))])?;
            b.shows_texels("colors", target, SIZE, Element::U8, 4)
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

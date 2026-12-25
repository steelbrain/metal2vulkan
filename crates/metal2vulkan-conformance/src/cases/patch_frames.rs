//! Frames of tessellated patches whose factors a kernel writes for each of them, as a renderer that
//! cuts its ground finer near the eye and drops what lies outside does.
//!
//! - `patches-under-factors-a-kernel-writes-for-each-frame`: sixty-four patches under a window that
//!   moves, from one factor buffer and from two by turns; a patch the window does not meet, or that the
//!   frame does not ask for, has factors of 0.
//! - `patches-laid-in-depth-then-drawn-equal`: the patches' depths in one pass, and their colours where
//!   those depths are met in the next, the boxes replaced by a copy before each frame.
//! - `patches-between-plain-draws`: runs of a few patches and of plain boxes by turns in a pass, over
//!   what the last pass left.
//!
//! A patch lies over a box of whole pixels in the box's one colour and at its one depth, so however its
//! factors cut it, and in whatever order its triangles come, the same pixels hold the same answer.
//!
//! # Why this family is safe
//!
//! Each draw is of sixty-four patches at most, no factor is past 5, and a kernel runs a thread a patch.

use super::frame_steps::depth_state;
use super::frame_targets::{loaded, pass};
use super::gpu_frames::rectangles;
use super::stage_frames::Frames;
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, Dispatch, PassColor, PassDepth, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec, TessellationState, VertexAttribute, VertexBufferLayout,
    VertexLayout, VertexStride,
};
use crate::scene::{Bench, Scene};
use metal2vulkan::metal::{
    CompareFunction, PixelFormat, TessellationFactorStepFunction, TessellationPartitionMode,
    VertexFormat, VertexStepFunction,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new(
            "patches-under-factors-a-kernel-writes-for-each-frame",
            written,
        )
        .announcing(TESSELLATED),
        Scene::new("patches-laid-in-depth-then-drawn-equal", in_depth).announcing(TESSELLATED),
        Scene::new("patches-between-plain-draws", between).announcing(TESSELLATED),
    ]
}

/// The notices a pipeline that tessellates announces, none of which bears on a box of one colour.
const TESSELLATED: &[Degradation] = &[
    Degradation::TessellationWinding,
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationTriangleOrder,
];

const FIXTURE: &str = "patch_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const DEPTH: PixelFormat = PixelFormat::Depth32Float;
const SCREEN: [u32; 2] = [64, 32];
/// Patches of a list, the bytes of one, and those of its factors.
const PATCHES: u32 = 64;
const PATCH: u32 = 32;
const FACTORS: u32 = 12;
const FRAMES: u32 = 6;

/// The patches of set `seed` over a field of `field` pixels: a place, sides, a colour, a depth no
/// other patch of the set has, and one of four marks.
fn patches(seed: u32, field: [u32; 2]) -> Vec<u32> {
    (0..PATCHES)
        .flat_map(|n| {
            let k = seed * 47 + n;
            let size = [3 + k * 5 % 15, 2 + k * 7 % 11];
            let at = [k * 29 % (field[0] - size[0]), k * 23 % (field[1] - size[1])];
            let color = 0xff00_0000 | (k.wrapping_mul(0x0035_1b0d) & 0x00ff_ffff);
            let depth = (1 + n * 5 % 67) as f32 / 128.0;
            let mark = 1 << (k % 4);
            [
                at[0],
                at[1],
                size[0],
                size[1],
                color,
                depth.to_bits(),
                mark,
                0,
            ]
        })
        .collect()
}

/// The view that moves the boxes by `by`, asks for `marks` and turns the factors by `turn`.
fn view(b: &mut Bench<'_>, by: [i32; 2], marks: u32, turn: u32) -> Result<Handle, Abort> {
    let by = by.map(i32::cast_unsigned);
    b.words(&[by[0], by[1], SCREEN[0], SCREEN[1], marks, turn])
}

/// The pipeline of a patch over `depth`, in its colour where `colored`.
fn tessellates(
    b: &mut Bench<'_>,
    colored: bool,
    depth: Option<PixelFormat>,
) -> Result<Handle, Abort> {
    let attributes = [
        VertexAttribute::new(0, VertexFormat::Int2, 0, 0),
        VertexAttribute::new(1, VertexFormat::Int2, 8, 0),
        VertexAttribute::new(2, VertexFormat::UChar4Normalized, 16, 0),
        VertexAttribute::new(3, VertexFormat::Float, 20, 0),
    ];
    let layouts = [VertexBufferLayout {
        index: 0,
        stride: VertexStride::Bytes(PATCH),
        step: VertexStepFunction::PerPatch,
        rate: 1,
    }];
    let colors = [Some(ColorState::new(FORMAT))];
    let vertex = StageFunction::named("pfd_patch");
    let mut spec = match colored {
        true => {
            let color = StageFunction::named("pfd_color");
            RenderPipelineSpec::of(vertex, Some(color), &colors)
        }
        false => RenderPipelineSpec::of(vertex, None, &[]),
    }
    .depth_stencil(depth, None);
    spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
    let state = TessellationState::new()
        .partitioned(TessellationPartitionMode::Integer)
        .stepping(TessellationFactorStepFunction::PerPatch);
    spec.tessellation = Some(state);
    b.pipeline(FIXTURE, &spec)
}

/// The dispatch that writes the factors of the patches of `list` under `view`.
fn factoring(kernel: Handle, list: Handle, view: Handle, factors: Handle) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline: kernel,
        buffers: vec![(list, 0), (view, 0), (factors, 0)],
        textures: Vec::new(),
        grid: [PATCHES, 1, 1],
        threads: [8, 1, 1],
    })
}

/// The steps that bind what patches read.
fn bound(pipeline: Handle, list: Handle, view: Handle, factors: Handle) -> [RenderStep; 4] {
    [
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(list, 0),
        RenderStep::vertex_buffer(view, 1),
        RenderStep::TessellationFactorBuffer {
            buffer: Some(factors),
            offset: 0,
            instance_stride: 0,
        },
    ]
}

/// The draw of `count` patches from `first`.
const fn drawn(first: u32, count: u32) -> RenderStep {
    RenderStep::DrawPatches {
        control_points: 1,
        first,
        count,
        patch_indices: None,
        patch_index_offset: 0,
        instances: 1,
        base_instance: 0,
    }
}

fn written(b: &mut Bench<'_>) {
    for (name, buffers) in [("one-buffer", 1), ("two-buffers", 2)] {
        b.row(name, |b| {
            let writes = b.kernel(FIXTURE, "pfd_factors")?;
            let draws = tessellates(b, true, None)?;
            let list = b.words(&patches(1, [180, 70]))?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut held = Vec::new();
            for _ in 0..buffers {
                held.push(b.zeroed((FACTORS * PATCHES) as usize)?);
            }
            let mut frames = Frames::default();
            for frame in 0..FRAMES {
                let factors = held[frame as usize % held.len()];
                let by = [19 * frame, 7 * frame].map(|by| -(by as i32));
                let view = view(b, by, 0xf ^ (1 << (frame % 5)), 3 * frame)?;
                let mut steps = Vec::from(bound(draws, list, view, factors));
                steps.push(drawn(0, PATCHES));
                let work = vec![
                    factoring(writes, list, view, factors),
                    pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                    frames.copy(b, format!("frame-{frame}"), screen)?,
                ];
                frames.push(work);
            }
            frames.run_as_encoded(b)
        });
    }
}

fn in_depth(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let writes = b.kernel(FIXTURE, "pfd_factors")?;
        let depths = tessellates(b, false, Some(DEPTH))?;
        let shows = tessellates(b, true, Some(DEPTH))?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let nearest = depth_state(b, CompareFunction::Equal, false)?;
        let list = b.zeroed((PATCH * PATCHES) as usize)?;
        let factors = b.zeroed((FACTORS * PATCHES) as usize)?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SCREEN))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let view = view(b, [0, 0], 0b111, frame)?;
            let steps = |pipeline, state| {
                let mut steps = Vec::from(bound(pipeline, list, view, factors));
                steps.extend([RenderStep::DepthStencilState(state), drawn(0, PATCHES)]);
                steps
            };
            let work = vec![
                RenderWork::CopyBuffer {
                    from: b.words(&patches(10 + frame, SCREEN))?,
                    from_offset: 0,
                    into: list,
                    into_offset: 0,
                    length: u64::from(PATCH * PATCHES),
                },
                factoring(writes, list, view, factors),
                pass(
                    Vec::new(),
                    Some(PassDepth::cleared(depth, 1.0)),
                    steps(depths, nearer),
                ),
                pass(
                    vec![PassColor::cleared(screen, [0.0; 4])],
                    Some(loaded(depth)),
                    steps(shows, nearest),
                ),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn between(b: &mut Bench<'_>) {
    b.row("six-passes", |b| {
        let writes = b.kernel(FIXTURE, "pfd_factors")?;
        let draws = tessellates(b, true, None)?;
        let colors = [Some(ColorState::new(FORMAT))];
        let plain = b.pipeline(
            FIXTURE,
            &RenderPipelineSpec::new("pfd_box", "pfd_color", &colors),
        )?;
        let list = b.words(&patches(20, SCREEN))?;
        let still = view(b, [0, 0], 0b1101, 0)?;
        let factors = b.zeroed((FACTORS * PATCHES) as usize)?;
        b.render(&[factoring(writes, list, still, factors)])?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let mut steps = Vec::new();
            for part in 0..5 {
                let n = 5 * frame + part;
                steps.extend(bound(draws, list, still, factors));
                steps.push(drawn(n * 11 % 60, 1 + n % 4));
                steps.extend([
                    RenderStep::Pipeline(plain),
                    RenderStep::VertexBuffer {
                        buffer: list,
                        offset: u64::from(PATCH * (n * 17 % 61)),
                        index: 0,
                    },
                    rectangles(1 + n % 3),
                ]);
            }
            let onto = match frame {
                0 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            let work = vec![
                pass(vec![onto], None, steps),
                frames.copy(b, format!("pass-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

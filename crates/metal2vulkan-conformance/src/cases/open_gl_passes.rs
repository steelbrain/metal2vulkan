//! Where a render pass in OpenGL mode clips a draw, and the depth it stores.
//!
//! `setOpenGLModeEnabled:` of a pass's descriptor is Apple SPI that OpenGL on Metal sets. With `n`
//! and `f` the viewport's near and far, its `Clip` depth clip mode keeps clip space's
//! `-w <= z <= w` and stores `n + z / w * (f - n)`, and its `Clamp` mode clips nothing and stores that
//! depth clamped to `[2n - f, f]` and to `[0, 1]`. The same flag of a pipeline state's descriptor
//! changes neither.
//!
//! - `open-gl-pass-depth`: the depth stored, and the `[[position]].z` the fragment read, of a
//!   triangle, a line and a point at each of nine depths past, at and between the planes, a column
//!   of the target each, in both depth clip modes, through viewports whose `2n - f` lies in `[0, 1]`:
//!   OpenGL's whole range, a part of it, one reversed and one of a single depth. Then by which of
//!   the pass and the pipeline state has the flag; one pass in the mode and one that is not into the
//!   same target, in either order; and through the default viewport into a pass without a depth
//!   attachment, whose fragment function reads no depth.
//! - `open-gl-pass-depth-past-unit`: the same of a triangle through viewports whose `2n - f` lies
//!   past `[0, 1]`.
//!
//! Every range's ends and quarters are exact, so no device's rounding decides a depth. The rule was
//! read first by a probe of the pass's flag and the state's.
//!
//! Nothing here can fault a GPU: one row of nine pixels, no loop.

use crate::case::{Abort, Case, Handle};
use crate::render::{
    ColorState, PassColor, PassDepth, PrivateState, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetSpec, ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use crate::values::LoadAction;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{DepthClipMode, PixelFormat, PrimitiveTopologyClass, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new("open-gl-pass-depth", within)),
        Box::new(Scene::new("open-gl-pass-depth-past-unit", past_unit)),
    ]
}

/// The clip-space depths, a column of the target each, over a `w` of 1.
const DEPTHS: [f32; 9] = [-1.25, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.25];
const SIZE: [u32; 2] = [DEPTHS.len() as u32, 1];

/// The binding offset between two columns' depths, in bytes.
const STRIDE: usize = 256;

/// What the targets are cleared to: a color no fragment writes, and a depth no row draws.
const COLOR_CLEAR: f64 = 9.0;
const DEPTH_CLEAR: f64 = 0.15625;

const CLIPS: [(&str, DepthClipMode); 2] = [
    ("clip", DepthClipMode::Clip),
    ("clamp", DepthClipMode::Clamp),
];

/// OpenGL's own range: `2n - f` is 0.
const WHOLE: [f64; 2] = [0.5, 1.0];

/// What a row's draws are and what they go through.
#[derive(Clone, Copy)]
struct Row {
    primitive: PrimitiveType,
    clip: DepthClipMode,
    /// The viewport's near and far.
    range: [f64; 2],
    /// Whether the pipeline state's descriptor has the flag.
    state: bool,
}

impl Row {
    /// A triangle clipped, through OpenGL's whole range, by a state without the flag.
    const PLAIN: Row = Row {
        primitive: PrimitiveType::Triangle,
        clip: DepthClipMode::Clip,
        range: WHOLE,
        state: false,
    };
}

/// A state that writes every depth it draws.
fn writes_depth(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    let mut state = DepthStencilDescriptor::default();
    state.depth_write_enabled = true;
    b.depth_state(&state)
}

/// The columns' depths, one each [`STRIDE`] bytes, zeros behind each.
fn columns(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    let mut floats = vec![0.0; DEPTHS.len() * STRIDE / 4];
    for (at, z) in DEPTHS.into_iter().enumerate() {
        floats[at * STRIDE / 4] = z;
    }
    b.floats(&floats)
}

/// The steps that draw `row` in every column at its depth of `zs`: a triangle over the target, or a
/// line or a point of its corner, which the viewport puts on the pixels' centres.
fn drawn(row: Row, zs: Handle) -> Vec<RenderStep> {
    let mut steps = vec![RenderStep::DepthClip(row.clip)];
    for x in 0..SIZE[0] {
        let (origin, size, count) = match row.primitive {
            PrimitiveType::Point => ([f64::from(x) + 0.5, -0.5], [1.0, 1.0], 1),
            PrimitiveType::Line => ([0.0, -0.5], [f64::from(SIZE[0]), 1.0], 2),
            _ => ([0.0, 0.0], SIZE.map(f64::from), 3),
        };
        let mut viewport = ViewportRect::new(origin, size);
        viewport.depth = row.range;
        // Metal's validation stops a program that sets the viewport it has set.
        if x == 0 || row.primitive == PrimitiveType::Point {
            steps.push(RenderStep::Viewport(viewport));
        }
        steps.extend([
            RenderStep::Scissor(ScissorBox::new(u64::from(x), 0, 1, 1)),
            RenderStep::VertexBuffer {
                buffer: zs,
                offset: u64::from(x) * STRIDE as u64,
                index: 0,
            },
            RenderStep::Draw {
                primitive: row.primitive,
                first: 0,
                count,
                instances: 1,
            },
        ]);
    }
    steps
}

/// `row`'s pipeline state, which writes the `[[position]].z` it reads.
fn pipeline(b: &mut Bench<'_>, row: Row) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(PixelFormat::R32Float))];
    let class = match row.primitive {
        PrimitiveType::Point => PrimitiveTopologyClass::Point,
        _ => PrimitiveTopologyClass::Unspecified,
    };
    let private = PrivateState {
        open_gl_mode: row.state,
        ..PrivateState::NONE
    };
    let spec = RenderPipelineSpec::new("dpr_cover", "dpr_position", &colors)
        .depth_stencil(Some(PixelFormat::Depth32Float), None)
        .topology_class(class)
        .with_private(private);
    b.pipeline("depth_past_range", &spec)
}

/// The depths each of `passes` leaves in one target, after the ones before it: a row, and whether
/// its pass is in the mode.
fn depths(b: &mut Bench<'_>, passes: &[(Row, bool)]) -> Result<(), Abort> {
    let state = writes_depth(b)?;
    let zs = columns(b)?;
    let color = b.target(&TargetSpec::plain(PixelFormat::R32Float, SIZE))?;
    let depth = b.target(&TargetSpec::plain(PixelFormat::Depth32Float, SIZE))?;
    let mut work = Vec::new();
    for (at, &(row, mode)) in passes.iter().enumerate() {
        let mut steps = vec![
            RenderStep::Pipeline(pipeline(b, row)?),
            RenderStep::DepthStencilState(state),
        ];
        steps.extend(drawn(row, zs));
        let (colors, depths) = match at {
            0 => (
                PassColor::cleared(color, [COLOR_CLEAR; 4]),
                PassDepth::cleared(depth, DEPTH_CLEAR),
            ),
            _ => (
                PassColor::loaded(color),
                PassDepth {
                    load: LoadAction::Load,
                    ..PassDepth::cleared(depth, DEPTH_CLEAR)
                },
            ),
        };
        let pass = RenderPass::clearing(vec![colors])
            .with_depth(depths)
            .drawing(steps);
        work.push(RenderWork::Pass(match mode {
            true => pass.in_opengl_mode(),
            false => pass,
        }));
    }
    b.render(&work)?;
    b.shows_texels("stored", depth, SIZE, Element::F32, 1)?;
    b.shows_texels("position-z", color, SIZE, Element::F32, 1)
}

fn within(b: &mut Bench<'_>) {
    for (shape, primitive) in [
        ("triangle", PrimitiveType::Triangle),
        ("line", PrimitiveType::Line),
        ("point", PrimitiveType::Point),
    ] {
        for (mode, clip) in CLIPS {
            for (part, range) in [
                ("whole", WHOLE),
                ("part", [0.625, 0.75]),
                ("reversed", [0.5, 0.0]),
                ("one-depth", [0.375, 0.375]),
            ] {
                let row = Row {
                    primitive,
                    clip,
                    range,
                    ..Row::PLAIN
                };
                b.row(&format!("{shape}-{mode}-{part}"), |b| {
                    depths(b, &[(row, true)])
                });
            }
        }
    }
    let flagged = Row {
        state: true,
        ..Row::PLAIN
    };
    for (name, passes) in [
        ("neither", &[(Row::PLAIN, false)][..]),
        ("state-alone", &[(flagged, false)]),
        ("pass-and-state", &[(flagged, true)]),
        (
            "in-the-mode-then-not",
            &[(flagged, true), (Row::PLAIN, false)],
        ),
        (
            "not-then-in-the-mode",
            &[(Row::PLAIN, false), (flagged, true)],
        ),
    ] {
        b.row(name, |b| depths(b, passes));
    }
    for (mode, clip) in CLIPS {
        b.row(&format!("without-a-depth-{mode}"), |b| {
            let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
            let spec = RenderPipelineSpec::new("rt6_full", "rt6_white", &colors);
            let pipeline = b.pipeline("rt6_render_state", &spec)?;
            let zs = columns(b)?;
            let color = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
            let row = Row {
                clip,
                range: [0.0, 1.0],
                ..Row::PLAIN
            };
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            steps.extend(drawn(row, zs));
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(color, [0.0; 4])])
                    .drawing(steps)
                    .in_opengl_mode(),
            )])?;
            b.shows_texels("color", color, SIZE, Element::U8, 4)
        });
    }
}

fn past_unit(b: &mut Bench<'_>) {
    for (mode, clip) in CLIPS {
        for (range, depth) in [
            ("default", [0.0, 1.0]),
            ("below-zero", [0.25, 1.0]),
            ("above-one", [0.75, 0.25]),
        ] {
            let row = Row {
                clip,
                range: depth,
                ..Row::PLAIN
            };
            b.row(&format!("{range}-{mode}"), |b| depths(b, &[(row, true)]));
        }
    }
}

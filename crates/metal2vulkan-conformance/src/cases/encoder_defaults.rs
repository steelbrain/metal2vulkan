//! `encoder-states-start-over`: a render encoder begins with Metal's own state, whatever the
//! encoder before it in the command buffer set.
//!
//! A row sets one state in a first pass and draws under it, then draws in a second pass of the same
//! command buffer that sets a pipeline and its buffers and not that state. Both targets are read:
//! the first shows that the state held there, the second what an encoder begins with. The states are
//! the viewport, the scissor rectangle, the cull mode, the winding, the fill mode, the blend color,
//! the depth-stencil state, the stencil reference value and the visibility result mode.
//!
//! Under `MTLTriangleFillModeLines` the first pass's pixels are the device's line rasterization, so
//! that row shows the second target alone. Every other answer is a clear's codes or a draw's whole
//! ones. The functions are `tob_renders`'. Nothing here can fault a GPU: two draws of a rectangle,
//! 8 by 8 targets, no loop.

use crate::case::{Abort, Case, Handle};
use crate::render::{
    Blend, BlendColorChannels, ColorState, PassColor, PassDepth, PassStencil, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, TargetSpec, ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::VisibilityResultMode;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, CompareFunction, CullMode, PixelFormat, PrimitiveType, TriangleFillMode, Winding,
};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![Box::new(Scene::new(
        "encoder-states-start-over",
        states_start_over,
    ))]
}

const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const DEPTH: PixelFormat = PixelFormat::Depth32FloatStencil8;
const SIDE: u32 = 8;
const SIZE: [u32; 2] = [SIDE; 2];

/// What the two passes of a row set, past the pipeline and the buffers.
#[derive(Default)]
struct Row {
    /// Set in the first pass alone.
    first: Vec<RenderStep>,
    /// Set in both.
    both: Vec<RenderStep>,
    /// Whether the pipeline multiplies the fragment's color by the blend color.
    blended: bool,
    /// Whether the first target's pixels are the device's own, which no site then holds.
    first_differs: bool,
}

fn states_start_over(b: &mut Bench<'_>) {
    let of = |first| Row {
        first: vec![first],
        ..Row::default()
    };
    let plain = [
        (
            "viewport",
            of(RenderStep::Viewport(ViewportRect::new(
                [0.0, 2.0],
                [4.0, 5.0],
            ))),
        ),
        (
            "scissor",
            of(RenderStep::Scissor(ScissorBox::new(2, 1, 3, 4))),
        ),
        ("cull-front", of(RenderStep::Cull(CullMode::Front))),
        ("cull-back", of(RenderStep::Cull(CullMode::Back))),
        (
            "winding-under-cull-front",
            Row {
                both: vec![RenderStep::Cull(CullMode::Front)],
                ..of(RenderStep::FrontFacing(Winding::CounterClockwise))
            },
        ),
        (
            "winding-under-cull-back",
            Row {
                both: vec![RenderStep::Cull(CullMode::Back)],
                ..of(RenderStep::FrontFacing(Winding::CounterClockwise))
            },
        ),
        (
            "fill-mode",
            Row {
                first_differs: true,
                ..of(RenderStep::FillMode(TriangleFillMode::Lines))
            },
        ),
        (
            "blend-color",
            Row {
                blended: true,
                ..of(RenderStep::BlendColor(BlendColorChannels::new([
                    1.0, 0.0, 1.0, 1.0,
                ])))
            },
        ),
    ];
    for (name, row) in plain {
        b.row(name, |b| two_passes(b, row));
    }
    b.row("depth-stencil-state", |b| {
        let mut never = DepthStencilDescriptor::default();
        never.depth_compare_function = CompareFunction::Never;
        let never = b.depth_state(&never)?;
        two_passes(b, of(RenderStep::DepthStencilState(never)))
    });
    b.row("stencil-reference", |b| {
        let mut equal = DepthStencilDescriptor::default();
        equal.front_face_stencil.stencil_compare_function = CompareFunction::Equal;
        equal.back_face_stencil.stencil_compare_function = CompareFunction::Equal;
        let equal = b.depth_state(&equal)?;
        let row = Row {
            both: vec![RenderStep::DepthStencilState(equal)],
            ..of(RenderStep::StencilReference(5))
        };
        two_passes(b, row)
    });
    b.row("visibility-result-mode", visibility);
}

/// The steps of a draw over the whole target after `set`.
fn drawing(
    pipeline: Handle,
    [corners, color]: [Handle; 2],
    set: Vec<RenderStep>,
) -> Vec<RenderStep> {
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(corners, 0),
        RenderStep::fragment_buffer(color, 0),
    ];
    steps.extend(set);
    steps.push(draw(PrimitiveType::Triangle, 6));
    steps
}

/// The pipeline and the two buffers of a row's draws.
fn drawn_by(b: &mut Bench<'_>, blended: bool) -> Result<(Handle, [Handle; 2]), Abort> {
    let scaled = Blend::added(BlendFactor::BlendColor, BlendFactor::Zero);
    let state = ColorState::new(FORMAT);
    let colors = [Some(if blended {
        state.blended(scaled)
    } else {
        state
    })];
    let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
        .depth_stencil(Some(DEPTH), Some(DEPTH));
    let pipeline = b.pipeline("tob_renders", &spec)?;
    let corners = b.floats(&[-1.0, -1.0, 1.0, 1.0])?;
    let color = b.floats(&[1.0, 0.0, 1.0, 1.0])?;
    Ok((pipeline, [corners, color]))
}

/// A pass over a target of its own, cleared to a color no draw writes, a depth of 1 and a stencil
/// of 0.
fn pass(b: &mut Bench<'_>, steps: Vec<RenderStep>) -> Result<(Handle, RenderPass), Abort> {
    let target = b.target(&TargetSpec::plain(FORMAT, SIZE))?;
    let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
    let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0, 1.0, 0.0, 0.0])])
        .with_depth(PassDepth::cleared(depth, 1.0))
        .with_stencil(PassStencil::cleared(depth, 0))
        .drawing(steps);
    Ok((target, pass))
}

fn two_passes(b: &mut Bench<'_>, row: Row) -> Result<(), Abort> {
    let (pipeline, buffers) = drawn_by(b, row.blended)?;
    let set = [row.first, row.both.clone()].concat();
    let (first, set) = pass(b, drawing(pipeline, buffers, set))?;
    let (second, unset) = pass(b, drawing(pipeline, buffers, row.both))?;
    b.render(&[RenderWork::Pass(set), RenderWork::Pass(unset)])?;
    if !row.first_differs {
        b.shows_texels("first", first, SIZE, Element::U8, 4)?;
    }
    b.shows_texels("second", second, SIZE, Element::U8, 4)
}

/// Both passes write one result buffer; the first counts into its first word.
fn visibility(b: &mut Bench<'_>) -> Result<(), Abort> {
    let (pipeline, buffers) = drawn_by(b, false)?;
    // Words no pass's count is.
    let results = b.words(&[0x55; 4])?;
    let counting = RenderStep::VisibilityResultMode {
        mode: VisibilityResultMode::Counting,
        offset: 0,
    };
    let (_, first) = pass(b, drawing(pipeline, buffers, vec![counting]))?;
    let (_, second) = pass(b, drawing(pipeline, buffers, Vec::new()))?;
    b.render(&[
        RenderWork::Pass(first.counting_into(results)),
        RenderWork::Pass(second.counting_into(results)),
    ])?;
    let bytes = b.read(results, 16)?;
    b.shows("results", bytes, Element::U32, 4);
    Ok(())
}

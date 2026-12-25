//! `pass-nil-*`: passes that leave out an attachment their pipeline states, beside ones they hold.
//! [`crate::cases::pass_unattached_colors`] leaves out the last colour and
//! [`crate::cases::pass_unattached_between`] one between two.
//!
//! - `pass-nil-first-color`: colour 0 nil and colour 1 attached, for a pipeline that states no
//!   format at 0 and a fragment function that writes colour 1 alone; and, in one command buffer,
//!   before a pass that attaches both, for a pipeline of both.
//!
//! No case leaves out an attachment its pipeline states a format for: Metal's documents call that a
//! mistake of the program's. The M3 Max then stored colour 0's values into colour 1.
//!
//! Nothing here can fault a GPU: 8 by 8 targets, every fetch inside its buffer, no shader loops, and
//! no pass without an attachment.

use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> [Scene; 1] {
    [Scene::new("pass-nil-first-color", first_color)]
}

/// The fixture of the fullscreen triangle at depth 0.5, of the fragment function that writes colours
/// 0 and 1 from two buffers, and of the one that writes colour 1 alone.
const PAIR: &str = "rt6_pair";
const VERTEX: &str = "rt6_pair_vertex";
const BOTH: &str = "rt6_pair_two";
const SECOND: &str = "rt6_pair_second";

const SIDE: u32 = 8;
const SIZE: [u32; 2] = [SIDE, SIDE];
const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
/// A clear no drawn texel of either ramp holds.
const CLEAR: [f64; 4] = [1.0, 1.0, 1.0, 1.0];

/// The colours of every pixel, four codes of 255 a pixel: counted up from 0, or down from 254.
fn ramp(b: &mut Bench<'_>, down: bool) -> Result<Handle, Abort> {
    let codes: Vec<f32> = (0..4 * SIDE * SIDE)
        .map(|at| {
            let code = at % 255;
            (if down { 254 - code } else { code }) as f32 / 255.0
        })
        .collect();
    b.floats(&codes)
}

/// The steps that draw the fullscreen triangle with `pipeline`, colour 0 from `zero` and colour 1
/// from `one`, over the target's first `rows` rows.
fn covering(
    b: &mut Bench<'_>,
    pipeline: Handle,
    [zero, one]: [Handle; 2],
    rows: u32,
) -> Result<Vec<RenderStep>, Abort> {
    let width = b.words(&[SIDE])?;
    Ok(vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::fragment_buffer(zero, 0),
        RenderStep::fragment_buffer(width, 1),
        RenderStep::fragment_buffer(one, 2),
        RenderStep::Scissor(ScissorBox::new(0, 0, u64::from(SIDE), u64::from(rows))),
        RenderStep::Draw {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 3,
            instances: 1,
        },
    ])
}

fn color(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    b.target(&TargetSpec::plain(COLOR, SIZE))
}

fn shows(b: &mut Bench<'_>, name: &str, target: Handle) -> Result<(), Abort> {
    b.shows_texels(name, target, SIZE, Element::U8, 4)
}

fn first_color(b: &mut Bench<'_>) {
    let both = [Some(ColorState::new(COLOR)); 2];
    let second_alone = [None, Some(ColorState::new(COLOR))];
    b.row("alone", |b| {
        let pipeline = b.pipeline(
            PAIR,
            &RenderPipelineSpec::new(VERTEX, SECOND, &second_alone),
        )?;
        let colors = [ramp(b, false)?, ramp(b, true)?];
        let steps = covering(b, pipeline, colors, 5)?;
        let second = color(b)?;
        let attached = vec![PassColor::none(), PassColor::cleared(second, CLEAR)];
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(attached).drawing(steps),
        )])?;
        shows(b, "second", second)
    });
    b.row("before-a-pass-of-both", |b| {
        let lacking = b.pipeline(
            PAIR,
            &RenderPipelineSpec::new(VERTEX, SECOND, &second_alone),
        )?;
        let holding = b.pipeline(PAIR, &RenderPipelineSpec::new(VERTEX, BOTH, &both))?;
        let colors = [ramp(b, false)?, ramp(b, true)?];
        let (first, second) = (color(b)?, color(b)?);
        let before = covering(b, lacking, colors, 5)?;
        let after = covering(b, holding, [colors[1], colors[0]], 3)?;
        b.render(&[
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::none(), PassColor::cleared(second, CLEAR)])
                    .drawing(before),
            ),
            // Colour 1 is loaded, so its rows past the third are the pass's before.
            RenderWork::Pass(
                RenderPass::clearing(vec![
                    PassColor::cleared(first, CLEAR),
                    PassColor::loaded(second),
                ])
                .drawing(after),
            ),
        ])?;
        shows(b, "first", first)?;
        shows(b, "second", second)
    });
}

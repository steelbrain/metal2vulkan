//! One target drawn round after round, each round behind the end of the one before.
//!
//! `blended-over-in-rounds`: a round is a command buffer the host waits for. The last draw of a round
//! blends a rectangle over the row's target, all but a border of one texel, whose every texel the
//! round set just before to a colour of its own: the clear of the draw's pass, or a draw of the same
//! pass that does not blend. Ahead of that another rectangle was blended, over a target beside or over
//! this one. The next round finds the last one's texels in the target and a GPU with nothing left to
//! do. So a blend that reads what lay there before the clear or the draw between shows. Every texel is
//! read back after every round, in a command buffer of its own.
//!
//! A row names the target's format and size, what gives a rectangle's colour (a texture that a command
//! buffer ahead of the round's cleared to it, or a buffer), and what comes ahead (`Ahead`).
//!
//! The rectangles' alpha is 0 and their factors are one and one minus that alpha, so a blended texel
//! is a sum of codes, or of halves that are eighths, and no answer rests on how a GPU rounds. The two
//! bits of alpha of `RGB10A2Unorm` are 0. No round leaves a texel it blended over as the round before
//! left it.
//!
//! # Why this family is safe
//!
//! Each command is a copy of a texture or a rectangle over at most 42 by 30 texels, and the host waits
//! for each command buffer before it makes the next.

use super::frame_targets::pass;
use super::surface_composites::FIXTURE;
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    Blend, ColorState, PassColor, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{BlendFactor, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("blended-over-in-rounds", |b| {
        for row in ROWS {
            b.row(&row.name(), |b| row.runs(b));
        }
    })
    .announcing(&[Degradation::PixelSamplerScaling])]
}

const ROUNDS: u32 = 4;

/// A format, how a texel of it is read back, as `lanes` of an element, and the value whose multiples
/// its colours' lanes are.
#[derive(Clone, Copy)]
struct Format {
    of: PixelFormat,
    element: Element,
    lanes: u32,
    step: f64,
}

const BGRA8: Format = Format {
    of: PixelFormat::BGRA8Unorm,
    element: Element::U8,
    lanes: 4,
    step: 1.0 / 255.0,
};
const RGB10A2: Format = Format {
    of: PixelFormat::RGB10A2Unorm,
    element: Element::U32,
    lanes: 1,
    step: 1.0 / 1023.0,
};
const RGBA16F: Format = Format {
    of: PixelFormat::RGBA16Float,
    element: Element::U16,
    lanes: 4,
    step: 1.0 / 8.0,
};

/// What gives a rectangle's colour.
#[derive(Clone, Copy, PartialEq)]
enum Colour {
    Sampled,
    Buffer,
}

/// What a round does ahead of the last draw.
#[derive(Clone, Copy, PartialEq)]
enum Ahead {
    /// A pass that clears another target and blends over it, then the clear of the last draw's pass.
    BlendingPass,
    /// A pass that clears another target and draws over it without blending, then that clear.
    ReplacingPass,
    /// That clear alone.
    Clear,
    /// In the last draw's pass, a rectangle blended over the clear, then a draw of the whole target
    /// that does not blend.
    WholeDraw,
    /// In the last draw's pass, a rectangle blended over the clear: the last draw blends over that.
    BlendedDraw,
}

#[derive(Clone, Copy)]
struct Row {
    format: Format,
    size: [u32; 2],
    colour: Colour,
    ahead: Ahead,
}

const fn row(format: Format, size: [u32; 2], colour: Colour, ahead: Ahead) -> Row {
    Row {
        format,
        size,
        colour,
        ahead,
    }
}

const ROWS: [Row; 18] = [
    row(BGRA8, [8, 8], Colour::Sampled, Ahead::BlendingPass),
    row(BGRA8, [16, 16], Colour::Sampled, Ahead::BlendingPass),
    row(BGRA8, [42, 30], Colour::Buffer, Ahead::BlendingPass),
    row(BGRA8, [8, 8], Colour::Buffer, Ahead::BlendingPass),
    row(BGRA8, [8, 8], Colour::Sampled, Ahead::ReplacingPass),
    row(BGRA8, [8, 8], Colour::Sampled, Ahead::Clear),
    row(BGRA8, [8, 8], Colour::Sampled, Ahead::WholeDraw),
    row(BGRA8, [42, 30], Colour::Sampled, Ahead::WholeDraw),
    row(BGRA8, [8, 8], Colour::Sampled, Ahead::BlendedDraw),
    row(RGB10A2, [8, 8], Colour::Sampled, Ahead::BlendingPass),
    row(RGB10A2, [16, 16], Colour::Sampled, Ahead::BlendingPass),
    row(RGB10A2, [42, 30], Colour::Buffer, Ahead::BlendingPass),
    row(RGB10A2, [8, 8], Colour::Sampled, Ahead::ReplacingPass),
    row(RGB10A2, [8, 8], Colour::Sampled, Ahead::WholeDraw),
    row(RGB10A2, [42, 30], Colour::Sampled, Ahead::WholeDraw),
    row(RGB10A2, [8, 8], Colour::Sampled, Ahead::BlendedDraw),
    row(RGBA16F, [8, 8], Colour::Sampled, Ahead::BlendingPass),
    row(RGBA16F, [8, 8], Colour::Sampled, Ahead::WholeDraw),
];

/// What the row's target holds under the last draw of round `round`, in the format's steps: 4 to 124.
fn below(round: u32) -> [u32; 4] {
    [0, 1, 2, 3].map(|lane| 4 + 8 * round + 32 * lane)
}

/// The colour of round `round`'s last rectangle: 20 to 104 and no alpha.
fn over(round: u32) -> [u32; 4] {
    let lane = |lane| 20 + 12 * ((3 * round + lane) % 8);
    [lane(0), lane(1), lane(2), 0]
}

/// A draw of a rectangle of `colour`.
#[derive(Clone, Copy)]
struct Drawn {
    colour: [u32; 4],
    blends: bool,
    /// Over the whole target, and not over all but its border.
    whole: bool,
}

/// A pass over a target: the row's, or the one beside it.
struct Pass {
    beside: bool,
    clear: [u32; 4],
    draws: Vec<Drawn>,
}

impl Ahead {
    /// The passes of round `round`. What comes ahead takes the colours of the round after next.
    fn passes(self, round: u32) -> Vec<Pass> {
        let next = (round + 2) % ROUNDS;
        let rectangle = |round, blends| Drawn {
            colour: over(round),
            blends,
            whole: false,
        };
        let whole = Drawn {
            colour: below(round),
            blends: false,
            whole: true,
        };
        let [first, last] = [next, round].map(|round| rectangle(round, true));
        let beside = |first| Pass {
            beside: true,
            clear: below(next),
            draws: vec![first],
        };
        let own = |clear, draws| Pass {
            beside: false,
            clear: below(clear),
            draws,
        };
        match self {
            Ahead::BlendingPass => vec![beside(first), own(round, vec![last])],
            Ahead::ReplacingPass => {
                vec![beside(rectangle(next, false)), own(round, vec![last])]
            }
            Ahead::Clear => vec![own(round, vec![last])],
            Ahead::WholeDraw => vec![own(next, vec![first, whole, last])],
            Ahead::BlendedDraw => vec![own(next, vec![first, last])],
        }
    }
}

impl Row {
    fn name(self) -> String {
        let [width, height] = self.size;
        let colour = match self.colour {
            Colour::Sampled => "sampled",
            Colour::Buffer => "from-a-buffer",
        };
        let ahead = match self.ahead {
            Ahead::BlendingPass => "behind-a-pass-that-blends",
            Ahead::ReplacingPass => "behind-a-pass-that-replaces",
            Ahead::Clear => "behind-its-clear-alone",
            Ahead::WholeDraw => "behind-a-blend-and-a-whole-draw",
            Ahead::BlendedDraw => "behind-a-blend",
        };
        format!(
            "{}/{width}x{height}/{colour}/{ahead}",
            self.format.of.name()
        )
    }

    /// The pipeline state of a draw.
    fn pipeline(self, b: &mut Bench<'_>, blends: bool) -> Result<Handle, Abort> {
        let color = ColorState::new(self.format.of);
        let over = Blend::added(BlendFactor::One, BlendFactor::OneMinusSourceAlpha);
        let colors = [Some(match blends {
            true => color.blended(over),
            false => color,
        })];
        let fragment = match self.colour {
            Colour::Sampled => "tob_sample",
            Colour::Buffer => "tob_solid",
        };
        b.pipeline(
            FIXTURE,
            &RenderPipelineSpec::new("tob_rect", fragment, &colors),
        )
    }

    fn runs(self, b: &mut Bench<'_>) -> Result<(), Abort> {
        let Format {
            of,
            element,
            lanes,
            step,
        } = self.format;
        let [replacing, blending] = [self.pipeline(b, false)?, self.pipeline(b, true)?];
        let [own, beside] = [0, 1].map(|_| b.target(&TargetSpec::read(of, self.size)));
        let (own, beside) = (own?, beside?);
        let sampler = b.sampler(&SamplerSpec::new())?;
        let [x, y] = self.size.map(|side| 1.0 - 2.0 / side as f32);
        let inner = b.floats(&[-x, -y, x, y])?;
        let whole = b.floats(&[-1.0, -1.0, 1.0, 1.0])?;
        let in_steps = |codes: [u32; 4]| codes.map(|code| f64::from(code) * step);
        // The textures the rectangles' colours are sampled from, one for each draw of a round.
        let mut sources = Vec::new();
        for round in 0..ROUNDS {
            let passes = self.ahead.passes(round);
            let mut colours = Vec::new();
            let mut work = Vec::new();
            for Pass { clear, draws, .. } in &passes {
                let mut steps = match self.colour {
                    Colour::Sampled => vec![RenderStep::FragmentSampler { sampler, index: 0 }],
                    Colour::Buffer => Vec::new(),
                };
                let mut set = None;
                for drawn in draws {
                    let colour = in_steps(drawn.colour);
                    let pipeline = if drawn.blends { blending } else { replacing };
                    let corners = if drawn.whole { whole } else { inner };
                    if set.replace((pipeline, corners)) != Some((pipeline, corners)) {
                        steps.push(RenderStep::Pipeline(pipeline));
                        steps.push(RenderStep::vertex_buffer(corners, 0));
                    }
                    match self.colour {
                        Colour::Sampled => {
                            if sources.len() == colours.len() {
                                sources.push(b.target(&TargetSpec::read(of, [4, 4]))?);
                            }
                            let texture = sources[colours.len()];
                            colours.push(cleared(texture, colour, Vec::new()));
                            steps.push(RenderStep::FragmentTexture { texture, index: 0 });
                        }
                        Colour::Buffer => {
                            let colour = b.floats(&colour.map(|lane| lane as f32))?;
                            steps.push(RenderStep::fragment_buffer(colour, 0));
                        }
                    }
                    steps.push(draw(PrimitiveType::Triangle, 6));
                }
                work.push((in_steps(*clear), steps));
            }
            if !colours.is_empty() {
                b.render(&colours)?;
            }
            let targets = passes
                .iter()
                .map(|pass| if pass.beside { beside } else { own });
            let work = Vec::from_iter(
                (targets.clone().zip(work))
                    .map(|(target, (clear, steps))| cleared(target, clear, steps)),
            );
            b.render(&work)?;
            for target in targets {
                let name = if target == own { "target" } else { "beside" };
                b.shows_texels(
                    &format!("{name}-{round}"),
                    target,
                    self.size,
                    element,
                    lanes,
                )?;
            }
        }
        Ok(())
    }
}

/// The pass that clears `target` to `color` and draws `steps`.
fn cleared(target: Handle, color: [f64; 4], steps: Vec<RenderStep>) -> RenderWork {
    pass(vec![PassColor::cleared(target, color)], None, steps)
}

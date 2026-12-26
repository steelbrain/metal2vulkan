//! Draws of one pass that read the colours below them, `[[color(0)]]` and `[[color(1)]]`, over
//! rectangles that meet and rectangles that do not.
//!
//! Metal orders a draw's read of a colour attachment after every earlier fragment of its pixel, in
//! whichever attachment it wrote. A device that reads the attachment through an input attachment
//! orders the read by a barrier between the draws, which it needs only where an earlier draw wrote
//! a colour the read is of: these passes hold draws that need one and draws that do not, so a
//! barrier left out where a read needed it shows as a wrong word.
//!
//! Both targets are private `R32Uint`, and each function's word tells what it read (`under * 5 +
//! word`, and the like), so no byte can differ by a conversion's rounding, and two draws of a
//! pixel in the other order leave another word.
//!
//! | site | the pass |
//! |---|---|
//! | `other-color` | draws of one colour between a draw of the other one and its read |
//! | `apart-then-over` | reads of a colour beside what an earlier draw wrote, then over it |
//! | `both-colors` | draws that read both colours, and one that writes a colour from the other |
//! | `long-chain` | 96 draws whose functions, rectangles and words follow a fixed sequence |
//! | `loaded` | reads of the colours the pass before it stored, its first draw's among them |
//!
//! The functions are the owned fixture `forms/chained_reads`. Nothing here can fault a GPU: five
//! render passes of at most 96 triangles over two 32² targets, no loop in any function.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::PixelFormat;

/// The owned fixture, and its vertex function, one triangle over the whole target.
const FIXTURE: Fixture = Fixture::new("forms/chained_reads");
const WHOLE: &str = "chain_whole";

/// Both targets' format, a word a texel, and their side.
const FORMAT: PixelFormat = PixelFormat::R32Uint;
const SIDE: u32 = 32;

/// The bytes of a target.
const BYTES: usize = (SIDE * SIDE * 4) as usize;

/// What both colours are cleared to, but in the pass that loads them.
const CLEAR: [u32; 2] = [1, 2];

/// What a draw does with the colours of its pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Does {
    /// Colour 0, or colour 1, is the word.
    SetZero,
    SetOne,
    /// Colour 0, or colour 1, from itself.
    StepZero,
    StepOne,
    /// Colour 0 from colour 1.
    Cross,
    /// Both from both.
    Both,
}

impl Does {
    const ALL: [Does; 6] = [
        Does::SetZero,
        Does::SetOne,
        Does::StepZero,
        Does::StepOne,
        Does::Cross,
        Does::Both,
    ];

    fn function(self) -> &'static str {
        match self {
            Does::SetZero => "chain_set_zero",
            Does::SetOne => "chain_set_one",
            Does::StepZero => "chain_step_zero",
            Does::StepOne => "chain_step_one",
            Does::Cross => "chain_cross",
            Does::Both => "chain_both",
        }
    }
}

/// A draw: what it does, the pixels it covers (`x`, `y`, width, height) and its word.
type Draw = (Does, [u32; 4], u32);

const ALL: [u32; 4] = [0, 0, SIDE, SIDE];
const LEFT: [u32; 4] = [0, 0, SIDE / 2, SIDE];
const RIGHT: [u32; 4] = [SIDE / 2, 0, SIDE / 2, SIDE];
const MIDDLE: [u32; 4] = [SIDE / 4, SIDE / 4, SIDE / 2, SIDE / 2];
const COLUMN: [u32; 4] = [SIDE / 2 - 1, 0, 2, SIDE];

const OTHER_COLOR: [Draw; 7] = [
    (Does::SetZero, ALL, 7),
    (Does::StepOne, ALL, 3),
    (Does::StepOne, LEFT, 9),
    (Does::StepZero, ALL, 5),
    (Does::SetOne, RIGHT, 12),
    (Does::StepZero, RIGHT, 1),
    (Does::StepOne, ALL, 6),
];

const APART_THEN_OVER: [Draw; 8] = [
    (Does::SetZero, LEFT, 7),
    (Does::StepZero, RIGHT, 5),
    (Does::StepZero, MIDDLE, 6),
    (Does::SetZero, COLUMN, 9),
    (Does::StepZero, ALL, 1),
    (Does::SetOne, MIDDLE, 4),
    (Does::StepOne, COLUMN, 8),
    (Does::StepOne, LEFT, 2),
];

const BOTH_COLORS: [Draw; 8] = [
    (Does::SetOne, LEFT, 3),
    (Does::Cross, ALL, 4),
    (Does::Both, MIDDLE, 5),
    (Does::Both, ALL, 6),
    (Does::SetZero, RIGHT, 8),
    (Does::Cross, MIDDLE, 9),
    (Does::StepOne, ALL, 10),
    (Does::Both, COLUMN, 11),
];

const LOADED: [Draw; 5] = [
    (Does::StepOne, ALL, 13),
    (Does::StepZero, LEFT, 14),
    (Does::Cross, RIGHT, 15),
    (Does::StepOne, MIDDLE, 16),
    (Does::Both, ALL, 17),
];

/// The draws of the long pass.
const LONG: u32 = 96;

/// The long pass: xorshift from a fixed word chooses each draw's function, rectangle and word.
fn long_chain() -> Vec<Draw> {
    let mut state = 0x2545_f491_u32;
    let mut next = |below: u32| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) % below
    };
    (0..LONG)
        .map(|_| {
            let does = Does::ALL[next(Does::ALL.len() as u32) as usize];
            let [x, y] = [next(SIDE - 1), next(SIDE - 1)];
            let [width, height] = [1 + next(SIDE - x), 1 + next(SIDE - y)];
            (does, [x, y, width, height], next(1000))
        })
        .collect()
}

/// The passes, in order: the site each is under and its draws. The last loads what the one before
/// it stored.
fn passes() -> [(&'static str, Vec<Draw>); 5] {
    [
        ("other-color", OTHER_COLOR.to_vec()),
        ("apart-then-over", APART_THEN_OVER.to_vec()),
        ("both-colors", BOTH_COLORS.to_vec()),
        ("long-chain", long_chain()),
        ("loaded", LOADED.to_vec()),
    ]
}

/// Whether the pass at `at` loads the targets.
fn loads(at: usize) -> bool {
    at == 4
}

/// The case.
pub struct ColorChains;

/// Both colours.
const COLORS: [Option<ColorState>; 2] = [Some(ColorState::new(FORMAT)); 2];

fn pipeline(does: Does) -> RenderPipelineSpec<'static> {
    RenderPipelineSpec::new(WHOLE, does.function(), &COLORS)
}

/// A target: a private one a shader also reads, as a fetch does.
fn target() -> TargetSpec {
    TargetSpec::read(FORMAT, [SIDE, SIDE])
}

/// The passes' render passes, `states` those of [`Does::ALL`].
fn render_passes(states: [Handle; 6], targets: [Handle; 2]) -> Vec<RenderPass> {
    (passes().iter().enumerate())
        .map(|(at, (_, draws))| {
            let mut steps = Vec::new();
            // What the encoder has set: Metal's validation layer reports a set of the same again.
            let (mut set, mut over) = (None, ALL);
            for &(does, area, word) in draws {
                if set.replace(does) != Some(does) {
                    steps.push(RenderStep::Pipeline(states[does as usize]));
                }
                if std::mem::replace(&mut over, area) != area {
                    let [x, y, width, height] = area.map(u64::from);
                    steps.push(RenderStep::Scissor(ScissorBox::new(x, y, width, height)));
                }
                steps.extend([
                    RenderStep::FragmentBytes {
                        bytes: word.to_le_bytes().to_vec(),
                        index: 0,
                    },
                    RenderStep::triangle(),
                ]);
            }
            let colors = [0, 1].map(|color| match loads(at) {
                true => PassColor::loaded(targets[color]),
                false => {
                    let red = f64::from(CLEAR[color]);
                    PassColor::cleared(targets[color], [red, 0.0, 0.0, 0.0])
                }
            });
            RenderPass::clearing(colors.to_vec()).drawing(steps)
        })
        .collect()
}

/// The layout a target is read under.
fn layout() -> ByteLayout {
    let pitch = SIDE * 4;
    ByteLayout::image(
        Aspect::Color,
        [SIDE, SIDE],
        Element::U32,
        SIDE,
        pitch,
        Gaps::Compared,
    )
}

impl Case for ColorChains {
    fn name(&self) -> &'static str {
        "colors-read-between-draws"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notice set alone, as `fetch-commands`': the note says what a venue leaves unordered
        // within one draw, and each draw here is one triangle.
        vec![crate::replay::notice_allowance(
            Degradation::UnorderedFetchWithinDraw.code(),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut entries = vec![WHOLE];
        entries.extend(Does::ALL.map(Does::function));
        FIXTURE.shaders(&[&entries.join("+")])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes("target", &target().words()));
        for does in Does::ALL {
            inputs.push(Input::bytes(
                format!("pipeline:{}", does.function()),
                &pipeline(does).words(),
            ));
        }
        // The handles only tell the states and the targets apart.
        let states = [1, 2, 3, 4, 5, 6].map(Handle);
        for (pass, (site, _)) in render_passes(states, [7, 8].map(Handle))
            .iter()
            .zip(passes())
        {
            inputs.push(Input::bytes(format!("pass:{site}"), &pass.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let mut states = [Handle(0); 6];
        for does in Does::ALL {
            let at = format!("pipeline/{}", does.function());
            let state = side.render_pipeline(library, &pipeline(does));
            states[does as usize] = made(sites, &at, state)?;
        }
        let mut targets = [Handle(0); 2];
        for (color, target_of) in targets.iter_mut().enumerate() {
            *target_of = made(sites, &format!("target/{color}"), side.target(&target()))?;
        }
        let mut work = Vec::new();
        let mut reads = Vec::new();
        for ((site, _), pass) in passes().iter().zip(render_passes(states, targets)) {
            work.push(RenderWork::Pass(pass));
            for (color, &texture) in targets.iter().enumerate() {
                let at = format!("buffer/{site}/{color}");
                let texels = made(sites, &at, side.zeroed_buffer(BYTES))?;
                work.push(RenderWork::ReadTexture {
                    texture,
                    into: texels,
                    offset: 0,
                    row_pitch: SIDE * 4,
                    size: [SIDE, SIDE],
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                });
                reads.push((*site, color, texels));
            }
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        if let Some((at, failure)) = (outcome.refused.iter().enumerate())
            .find_map(|(at, refused)| Some((at, refused.as_ref()?)))
        {
            return Err(Abort {
                at: format!("pieces/{at}"),
                failure: failure.clone(),
            });
        }
        for (site, color, texels) in reads {
            let stored = call(
                sites,
                &format!("read-back/{site}/{color}"),
                side.read_buffer(texels, 0, BYTES),
                |_| Value::Absent,
            )?;
            sites.push(
                Node::branch(format!("{site}-color-{color}"), Vec::new())
                    .with(Node::leaf("texels", Observed::bytes(stored, layout()))),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::Recording;

    /// The words Metal recorded are those of the draws one after another at each pixel.
    #[test]
    fn metal_orders_each_read_after_every_draw_before_it() {
        let name = ColorChains.name();
        let recording: Recording = crate::recording::read(name)
            .unwrap_or_else(|why| panic!("{name}: no recording ({why})"));
        let answer = (recording.answers.first()).unwrap_or_else(|| panic!("{name}: no answer"));
        assert_eq!(answer.outcomes.len(), 1, "{name}: more than one outcome");
        let root = &answer.outcomes[0].transcript.root;
        let mut held = vec![CLEAR; (SIDE * SIDE) as usize];
        for (at, (site, draws)) in passes().into_iter().enumerate() {
            if !loads(at) {
                held.fill(CLEAR);
            }
            for (does, [x, y, width, height], word) in draws {
                for (row, column) in
                    (y..y + height).flat_map(|row| (x..x + width).map(move |column| (row, column)))
                {
                    let [zero, one] = &mut held[(row * SIDE + column) as usize];
                    let step = |under: u32, by: u32| under.wrapping_mul(by).wrapping_add(word);
                    (*zero, *one) = match does {
                        Does::SetZero => (word, *one),
                        Does::SetOne => (*zero, word),
                        Does::StepZero => (step(*zero, 5), *one),
                        Does::StepOne => (*zero, step(*one, 5)),
                        Does::Cross => (step(*one, 3), *one),
                        Does::Both => (
                            step(*zero, 5).wrapping_add(*one),
                            one.wrapping_mul(7).wrapping_add(*zero),
                        ),
                    };
                }
            }
            for color in 0..2 {
                let node = (root.child(&format!("{site}-color-{color}")))
                    .and_then(|pass| pass.child("texels"))
                    .unwrap_or_else(|| panic!("{name}: no texels of {site}, colour {color}"));
                let Value::Bytes(bytes) = &node.observed.value else {
                    panic!("{name}: the texels of {site} hold no bytes");
                };
                let words: Vec<u8> = (held.iter())
                    .flat_map(|texel| texel[color].to_le_bytes())
                    .collect();
                assert!(
                    *bytes == words,
                    "{name}: {site}, colour {color}: the draws in order"
                );
            }
        }
    }
}

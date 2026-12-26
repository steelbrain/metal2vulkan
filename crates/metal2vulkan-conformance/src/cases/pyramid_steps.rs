//! A pyramid drawn down and up, as a blur draws one: each pass renders one level of a texture and
//! samples another level of the same texture, through the whole texture, at a level a uniform
//! names.
//!
//! Metal takes the read as any other: no write of the pass reaches the level read. A device that
//! cannot read an image it renders must keep the two apart, by a copy or by the layout it renders
//! in, and must read the level the uniform names whatever it is, since nothing in the function
//! says which. One pass reads the level it renders too, where no draw of it writes, which it
//! loads: that read is defined as well.
//!
//! The texture is private `R32Uint`, and each texel a sum of four samples, each with a weight of
//! its own, so no byte can differ by a conversion's rounding and a sample of another level or
//! place leaves another word.
//!
//! | site | the pass |
//! |---|---|
//! | `fill` | level 0, a word for each pixel |
//! | `down-1` to `down-4` | level N from level N - 1, cleared |
//! | `up-3` to `up-0` | level N from level N + 1, cleared |
//! | `both-sides` | level 2, its left half from level 1 and its right half from level 3 |
//! | `loaded` | level 1, loaded: its left half from its own right half, a quarter from level 0 |
//!
//! The functions are the owned fixture `forms/pyramid_steps`. Nothing here can fault a GPU: eleven
//! render passes of at most two triangles over a 32² texture, no loop in any function.

use crate::case::{call, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    AttachmentPlace, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetShape, TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::PixelFormat;

/// The owned fixture, its vertex function, one triangle over the whole target, and its two
/// fragment functions.
const FIXTURE: Fixture = Fixture::new("forms/pyramid_steps");
const WHOLE: &str = "pyramid_whole";
const FILL: &str = "pyramid_fill";
const STEP: &str = "pyramid_step";

/// The texture's format, a word a texel, the side of its level 0 and its levels.
const FORMAT: PixelFormat = PixelFormat::R32Uint;
const SIDE: u32 = 32;
const LEVELS: u32 = 5;

/// What a pass that does not load its level clears it to.
const CLEAR: u32 = 9;

/// A draw: the pixels it covers (`x`, `y`, width, height), the level it samples, `None` for the
/// function that samples none, how far to the side of its pixel it samples, in halves of the
/// level's width, and its word.
type Draw = ([u32; 4], Option<u32>, u32, u32);

/// A pass: its site, the level it renders, whether it loads it, and its draws.
type Pass = (String, u32, bool, Vec<Draw>);

/// The passes, in order.
fn passes() -> Vec<Pass> {
    let whole = |level: u32| [0, 0, SIDE >> level, SIDE >> level];
    let mut passes = vec![("fill".into(), 0, false, vec![(whole(0), None, 0, 77)])];
    for level in 1..LEVELS {
        let draw = (whole(level), Some(level - 1), 0, 100 + level);
        passes.push((format!("down-{level}"), level, false, vec![draw]));
    }
    for level in (0..LEVELS - 1).rev() {
        let draw = (whole(level), Some(level + 1), 0, 200 + level);
        passes.push((format!("up-{level}"), level, false, vec![draw]));
    }
    passes.push((
        "both-sides".into(),
        2,
        false,
        vec![
            ([0, 0, 4, 8], Some(1), 0, 301),
            ([4, 0, 4, 8], Some(3), 0, 302),
        ],
    ));
    passes.push((
        "loaded".into(),
        1,
        true,
        vec![
            ([0, 0, 8, 16], Some(1), 1, 303),
            ([0, 8, 8, 8], Some(0), 1, 304),
        ],
    ));
    passes
}

/// The uniform of a draw into level `level`: one over the level's size, how far its samples lie
/// from the pixel, their distance from there, the level they read, and the word.
fn uniform(level: u32, (_, from, beside, word): Draw) -> Vec<u8> {
    let scale = 1.0 / (SIDE >> level) as f32;
    let [offset, spread] = [beside as f32 * 0.5, scale * 0.25];
    let read = from.unwrap_or(0) as f32;
    let mut bytes: Vec<u8> = [scale, scale, offset, 0.0, spread, spread, read]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    bytes.extend(word.to_le_bytes());
    bytes
}

/// The case.
pub struct PyramidSteps;

const COLOR: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

fn pipeline(function: &'static str) -> RenderPipelineSpec<'static> {
    RenderPipelineSpec::new(WHOLE, function, &COLOR)
}

fn pyramid() -> TargetSpec {
    TargetSpec::read(FORMAT, [SIDE, SIDE]).shaped(TargetShape::chain(LEVELS))
}

/// The passes' render passes, `states` those of [`FILL`] and [`STEP`].
fn render_passes([fill, step]: [Handle; 2], pyramid: Handle) -> Vec<RenderPass> {
    (passes().into_iter())
        .map(|(_, level, loads, draws)| {
            let mut steps = Vec::new();
            // What the encoder has set: Metal's validation layer reports a set of the same again.
            let side = SIDE >> level;
            let (mut bound, mut set, mut over) = (false, None, [0, 0, side, side]);
            for draw in draws {
                let (area, from, ..) = draw;
                if from.is_some() && !std::mem::replace(&mut bound, true) {
                    steps.push(RenderStep::FragmentTexture {
                        texture: pyramid,
                        index: 0,
                    });
                }
                let state = if from.is_some() { step } else { fill };
                if set.replace(state) != Some(state) {
                    steps.push(RenderStep::Pipeline(state));
                }
                if std::mem::replace(&mut over, area) != area {
                    let [x, y, width, height] = area.map(u64::from);
                    steps.push(RenderStep::Scissor(ScissorBox::new(x, y, width, height)));
                }
                steps.extend([
                    RenderStep::FragmentBytes {
                        bytes: uniform(level, draw),
                        index: 0,
                    },
                    RenderStep::triangle(),
                ]);
            }
            let color = match loads {
                true => PassColor::loaded(pyramid),
                false => PassColor::cleared(pyramid, [f64::from(CLEAR), 0.0, 0.0, 0.0]),
            };
            RenderPass::clearing(vec![color.placed(AttachmentPlace::level(level))]).drawing(steps)
        })
        .collect()
}

/// The bytes of level `level`, and the layout they are read under.
fn bytes_of(level: u32) -> usize {
    ((SIDE >> level) * (SIDE >> level) * 4) as usize
}

fn layout(level: u32) -> ByteLayout {
    let side = SIDE >> level;
    let size = [side, side];
    ByteLayout::image(
        Aspect::Color,
        size,
        Element::U32,
        side,
        side * 4,
        Gaps::Compared,
    )
}

impl Case for PyramidSteps {
    fn name(&self) -> &'static str {
        "pyramid-levels-from-a-uniform"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[&[WHOLE, FILL, STEP].join("+")])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes("pyramid", &pyramid().words()));
        for function in [FILL, STEP] {
            let words = pipeline(function).words();
            inputs.push(Input::bytes(format!("pipeline:{function}"), &words));
        }
        // The handles only tell the states and the texture apart.
        let rendered = render_passes([1, 2].map(Handle), Handle(3));
        for (pass, (site, ..)) in rendered.iter().zip(passes()) {
            inputs.push(Input::bytes(format!("pass:{site}"), &pass.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let mut states = [Handle(0); 2];
        for (state, function) in states.iter_mut().zip([FILL, STEP]) {
            let at = format!("pipeline/{function}");
            *state = made(
                sites,
                &at,
                side.render_pipeline(library, &pipeline(function)),
            )?;
        }
        let texture = made(sites, "pyramid", side.target(&pyramid()))?;
        let mut work = Vec::new();
        let mut reads = Vec::new();
        for ((site, level, ..), pass) in passes().into_iter().zip(render_passes(states, texture)) {
            work.push(RenderWork::Pass(pass));
            let at = format!("buffer/{site}");
            let texels = made(sites, &at, side.zeroed_buffer(bytes_of(level)))?;
            work.push(RenderWork::ReadTexture {
                texture,
                into: texels,
                offset: 0,
                row_pitch: (SIDE >> level) * 4,
                size: [SIDE >> level; 2],
                plane: Plane::Whole,
                at: ReadAt::new(level, 0),
            });
            reads.push((site, level, texels));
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
        for (site, level, texels) in reads {
            let stored = call(
                sites,
                &format!("read-back/{site}"),
                side.read_buffer(texels, 0, bytes_of(level)),
                |_| Value::Absent,
            )?;
            sites.push(
                Node::branch(site, Vec::new())
                    .with(Node::leaf("texels", Observed::bytes(stored, layout(level)))),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::Recording;

    /// The words Metal recorded are those of the draws one after another, each sample of the level
    /// its uniform names.
    #[test]
    fn metal_samples_the_level_the_uniform_names() {
        let name = PyramidSteps.name();
        let recording: Recording = crate::recording::read(name)
            .unwrap_or_else(|why| panic!("{name}: no recording ({why})"));
        let answer = (recording.answers.first()).unwrap_or_else(|| panic!("{name}: no answer"));
        assert_eq!(answer.outcomes.len(), 1, "{name}: more than one outcome");
        let root = &answer.outcomes[0].transcript.root;
        let mut held: Vec<Vec<u32>> = (0..LEVELS)
            .map(|level| vec![0; bytes_of(level) / 4])
            .collect();
        for (site, level, loads, draws) in passes() {
            let side = SIDE >> level;
            if !loads {
                held[level as usize].fill(CLEAR);
            }
            for ([left, top, width, height], from, beside, word) in draws {
                let before = held.clone();
                for (y, x) in
                    (top..top + height).flat_map(|y| (left..left + width).map(move |x| (y, x)))
                {
                    let texel = match from {
                        None => x * 7 + y * 131 + word,
                        Some(from) => {
                            // A sample's place in quarters of a pixel of the rendered level.
                            let read = SIDE >> from;
                            let across = 4 * side;
                            let at = |place: u32| (place * read / across).min(read - 1) as usize;
                            let sample = |dx: u32, dy: u32| {
                                let column = at(x * 4 + dx + beside * 2 * side);
                                before[from as usize][at(y * 4 + dy) * read as usize + column]
                            };
                            (sample(1, 1))
                                .wrapping_add(sample(3, 1).wrapping_mul(3))
                                .wrapping_add(sample(1, 3).wrapping_mul(5))
                                .wrapping_add(sample(3, 3).wrapping_mul(7))
                                .wrapping_add(word)
                        }
                    };
                    held[level as usize][(y * side + x) as usize] = texel;
                }
            }
            let node = (root.child(&site))
                .and_then(|pass| pass.child("texels"))
                .unwrap_or_else(|| panic!("{name}: no texels of {site}"));
            let Value::Bytes(bytes) = &node.observed.value else {
                panic!("{name}: the texels of {site} hold no bytes");
            };
            let words: Vec<u8> = (held[level as usize].iter())
                .flat_map(|word| word.to_le_bytes())
                .collect();
            assert!(*bytes == words, "{name}: {site}: the draws in order");
        }
    }
}

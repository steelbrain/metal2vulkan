//! Draws whose fragments read what the target holds under them and leave something made of both, as a
//! blend of a program's own, and planes a pass draws and lights from without storing them.
//!
//! - `boxes-folded-in-their-order`: five hundred boxes a frame, each a draw that folds its word into
//!   the target's so that another order leaves other words, over whole numbers and over the codes of a
//!   colour.
//! - `folds-among-other-draws`: the same with draws that replace what lies there, and draws the
//!   pipeline blends, between them.
//! - `planes-laid-then-lit-in-one-pass`: a colour, a height and a mark for each pixel, drawn and then
//!   read by the lamps of the same pass, over planes in memory and over memoryless ones.
//! - `folds-behind-copies-and-reads`: a target folded, copied aside, drawn over from the copy, and
//!   folded again.
//! - `large-target-folded`: folds over a target of 1600 by 900 pixels, which a driver may compress.
//!
//! Every number is an integer or a code of its format, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each draw is a rectangle, and no two fragments of one draw lie on one pixel where the function reads
//! the target, so no answer rests on an order within a draw.

use super::frame_targets::pass;
use super::gpu_frames::rectangles;
use super::screen_sized::{Large, SCREEN as LARGE};
use super::stage_frames::Frames;
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    Blend, ColorState, PassColor, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::values::StoreAction;
use metal2vulkan::metal::{BlendFactor, ColorWriteMask, PixelFormat};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("boxes-folded-in-their-order", in_order).announcing(UNORDERED),
        Scene::new("folds-among-other-draws", among).announcing(UNORDERED),
        Scene::new("planes-laid-then-lit-in-one-pass", lit).announcing(UNORDERED),
        Scene::new("folds-behind-copies-and-reads", behind_copies).announcing(UNORDERED),
        Scene::new("large-target-folded", large).announcing(UNORDERED),
    ]
}

/// What a device says that orders these reads between draws alone. No draw here that reads the target
/// lies over itself, so every texel still compares exactly.
const UNORDERED: &[Degradation] = &[Degradation::UnorderedFetchWithinDraw];
const FIXTURE: &str = "fold_feeds";
const NUMBERS: PixelFormat = PixelFormat::RGBA8Uint;
const CODES: PixelFormat = PixelFormat::RGBA8Unorm;
const SCREEN: [u32; 2] = [64, 32];
/// The bytes of a box, and the boxes of a list.
const BOX: u32 = 32;
const BOXES: u32 = 500;
const FRAMES: u32 = 4;

/// Boxes `of` of set `seed` on a target of `screen` pixels, each at least `least` and less than `past`
/// pixels a side: a place, sides and a word of four numbers below 256.
fn boxes(
    seed: u32,
    of: std::ops::Range<u32>,
    screen: [u32; 2],
    least: u32,
    past: [u32; 2],
) -> Vec<u32> {
    of.flat_map(|n| {
        let k = seed * 41 + n;
        let size = [
            least + k * 7 % (past[0] - least),
            least + k * 5 % (past[1] - least),
        ];
        let at = [
            k * 113 % (screen[0] - size[0] + 1),
            k * 71 % (screen[1] - size[1] + 1),
        ];
        let word = [3, 29, 101, 57].map(|step| (k * step + 11) % 256);
        [
            at[0], at[1], size[0], size[1], word[0], word[1], word[2], word[3],
        ]
    })
    .collect()
}

/// The pipeline of a box and `fragment` over the one color `state`.
fn drawn_by(b: &mut Bench<'_>, fragment: &str, state: ColorState) -> Result<Handle, Abort> {
    let colors = [Some(state)];
    b.pipeline(
        FIXTURE,
        &RenderPipelineSpec::new("fof_box", fragment, &colors),
    )
}

/// The steps that draw the boxes `of` of `list`, each by a draw of its own.
fn each(list: Handle, of: std::ops::Range<u32>) -> impl Iterator<Item = RenderStep> {
    of.flat_map(move |n| {
        [
            RenderStep::VertexBuffer {
                buffer: list,
                offset: u64::from(BOX * n),
                index: 0,
            },
            rectangles(1),
        ]
    })
}

/// A pass on `screen`, cleared before the first frame alone.
fn onto(frame: u32, screen: Handle) -> PassColor {
    match frame {
        0 => PassColor::cleared(screen, [0.0; 4]),
        _ => PassColor::loaded(screen),
    }
}

fn in_order(b: &mut Bench<'_>) {
    for (name, format, fragment) in [
        ("whole-numbers", NUMBERS, "fof_fold"),
        ("codes", CODES, "fof_fold_codes"),
    ] {
        b.row(name, |b| {
            let folds = drawn_by(b, fragment, ColorState::new(format))?;
            let size = b.words(&SCREEN)?;
            let screen = b.target(&TargetSpec::read(format, SCREEN))?;
            let mut frames = Frames::default();
            for frame in 0..FRAMES {
                let list = b.words(&boxes(frame, 0..BOXES, SCREEN, 2, [30, 20]))?;
                let mut steps = vec![
                    RenderStep::Pipeline(folds),
                    RenderStep::vertex_buffer(size, 1),
                ];
                steps.extend(each(list, 0..BOXES));
                let work = vec![
                    pass(vec![onto(frame, screen)], None, steps),
                    frames.copy(b, format!("frame-{frame}"), screen)?,
                ];
                frames.push(work);
            }
            frames.run_as_encoded(b)
        });
    }
}

fn among(b: &mut Bench<'_>) {
    b.row("four-frames", |b| {
        let added = Blend::added(BlendFactor::One, BlendFactor::One);
        let pipelines = [
            drawn_by(b, "fof_fold_codes", ColorState::new(CODES))?,
            drawn_by(b, "fof_codes", ColorState::new(CODES))?,
            drawn_by(b, "fof_fold_codes", ColorState::new(CODES))?,
            drawn_by(b, "fof_codes", ColorState::new(CODES).blended(added))?,
        ];
        let size = b.words(&SCREEN)?;
        let screen = b.target(&TargetSpec::read(CODES, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let list = b.words(&boxes(10 + frame, 0..BOXES, SCREEN, 2, [20, 12]))?;
            let mut steps = vec![RenderStep::vertex_buffer(size, 1)];
            // Runs of one to five draws of a kind.
            let mut first = 0;
            for run in 0.. {
                let end = BOXES.min(first + 1 + (run + frame) % 5);
                steps.push(RenderStep::Pipeline(pipelines[run as usize % 4]));
                steps.extend(each(list, first..end));
                first = end;
                if first == BOXES {
                    break;
                }
            }
            let work = vec![
                pass(vec![onto(frame, screen)], None, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn lit(b: &mut Bench<'_>) {
    const HEIGHTS: PixelFormat = PixelFormat::R32Uint;
    const THINGS: u32 = 40;
    const LAMPS: u32 = 24;
    for (name, memoryless) in [("in-memory", false), ("memoryless", true)] {
        b.row(name, |b| {
            let mut by = |fragment, planes| {
                let plane = |format| Some(ColorState::new(format).masked(planes));
                let colors = [
                    Some(ColorState::new(NUMBERS)),
                    plane(NUMBERS),
                    plane(HEIGHTS),
                ];
                let spec = RenderPipelineSpec::new("fof_box", fragment, &colors);
                b.pipeline(FIXTURE, &spec)
            };
            let lays = by("fof_place", ColorWriteMask::ALL)?;
            // The lamps leave the planes as they are.
            let lights = by("fof_light", ColorWriteMask::empty())?;
            let size = b.words(&SCREEN)?;
            let screen = b.target(&TargetSpec::read(NUMBERS, SCREEN))?;
            let mut planes = Vec::new();
            for format in [NUMBERS, HEIGHTS] {
                planes.push(b.target(&match memoryless {
                    true => TargetSpec::plain(format, SCREEN).memoryless(),
                    false => TargetSpec::read(format, SCREEN),
                })?);
            }
            let mut frames = Frames::default();
            for frame in 0..FRAMES {
                let things = b.words(&boxes(20 + frame, 0..THINGS, SCREEN, 4, [30, 20]))?;
                let lamps = b.words(&boxes(30 + frame, 0..LAMPS, SCREEN, 12, [40, 28]))?;
                let mut steps = vec![
                    RenderStep::Pipeline(lays),
                    RenderStep::vertex_buffer(things, 0),
                    RenderStep::vertex_buffer(size, 1),
                    rectangles(THINGS),
                    RenderStep::Pipeline(lights),
                ];
                steps.extend(each(lamps, 0..LAMPS));
                let mut onto = vec![PassColor::cleared(screen, [0.0; 4])];
                for &plane in &planes {
                    let clear = PassColor::cleared(plane, [9.0, 7.0, 5.0, 3.0]);
                    onto.push(match memoryless {
                        true => clear.stored(StoreAction::DontCare),
                        false => clear,
                    });
                }
                let mut work = vec![
                    pass(onto, None, steps),
                    frames.copy(b, format!("frame-{frame}/lit"), screen)?,
                ];
                if !memoryless {
                    let name = format!("frame-{frame}/heights");
                    work.push(frames.copy(b, name, planes[1])?);
                }
                frames.push(work);
            }
            frames.run_as_encoded(b)
        });
    }
}

fn behind_copies(b: &mut Bench<'_>) {
    b.row("four-frames", |b| {
        let folds = drawn_by(b, "fof_fold", ColorState::new(NUMBERS))?;
        let reads = drawn_by(b, "fof_read", ColorState::new(NUMBERS))?;
        let size = b.words(&SCREEN)?;
        let whole = b.words(&[0, 0, SCREEN[0], SCREEN[1], 0, 0, 0, 0])?;
        let screen = b.target(&TargetSpec::read(NUMBERS, SCREEN))?;
        let aside = b.target(&TargetSpec::read(NUMBERS, SCREEN))?;
        let folding = |list, of| {
            let mut steps = vec![
                RenderStep::Pipeline(folds),
                RenderStep::vertex_buffer(size, 1),
            ];
            steps.extend(each(list, of));
            steps
        };
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let list = b.words(&boxes(40 + frame, 0..150, SCREEN, 3, [40, 24]))?;
            let [x, y] = [5 * frame, 3 * frame];
            let [width, height] = [SCREEN[0] - 2 * x, SCREEN[1] - 2 * y];
            // What was copied, over the middle of what was folded since, and folded again.
            let mut again = vec![
                RenderStep::Pipeline(reads),
                RenderStep::vertex_buffer(whole, 0),
                RenderStep::vertex_buffer(size, 1),
                RenderStep::FragmentTexture {
                    texture: aside,
                    index: 0,
                },
                RenderStep::Scissor(ScissorBox::new(
                    x.into(),
                    y.into(),
                    width.into(),
                    height.into(),
                )),
                rectangles(1),
                RenderStep::Scissor(ScissorBox::new(0, 0, SCREEN[0].into(), SCREEN[1].into())),
            ];
            again.extend(folding(list, 100..150));
            let work = vec![
                pass(vec![onto(frame, screen)], None, folding(list, 0..50)),
                RenderWork::CopyTexture {
                    from: screen,
                    from_origin: [0, 0],
                    size: SCREEN,
                    into: aside,
                    into_origin: [0, 0],
                },
                pass(
                    vec![PassColor::loaded(screen)],
                    None,
                    folding(list, 50..100),
                ),
                pass(vec![PassColor::loaded(screen)], None, again),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn large(b: &mut Bench<'_>) {
    const EACH: u32 = 60;
    b.row("four-rounds", |b| {
        let mut large = Large::new(b)?;
        let folds = drawn_by(b, "fof_fold_codes", ColorState::new(CODES))?;
        let words = drawn_by(b, "fof_codes", ColorState::new(CODES))?;
        let size = b.words(&LARGE)?;
        let screen = b.target(&TargetSpec::read(CODES, LARGE))?;
        let mut queued = Vec::new();
        for round in 0..FRAMES {
            let list = b.words(&boxes(50 + round, 0..EACH, LARGE, 90, [900, 500]))?;
            let mut steps = vec![RenderStep::vertex_buffer(size, 1)];
            // One plain box, and folds of all the others over it and beside it.
            steps.push(RenderStep::Pipeline(words));
            steps.extend(each(list, 0..1));
            steps.push(RenderStep::Pipeline(folds));
            steps.extend(each(list, 1..EACH));
            large
                .work
                .push(pass(vec![onto(round, screen)], None, steps));
            large.look(b, format!("round-{round}"), screen)?;
            large = large.commit(&mut queued);
        }
        large.shows(b, &queued)
    });
}

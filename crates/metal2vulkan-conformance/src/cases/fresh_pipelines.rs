//! Pipelines a program makes as it encodes, just ahead of the pass or the dispatch that uses them
//! first, and lets go of as soon as the command buffer is committed.
//!
//! - `pipelines-made-just-before-their-first-pass`: a render pipeline a frame, or four made at once on
//!   a thread each, that three passes of the frame draw with. The program lets go of each right behind
//!   the commit, or as it makes the next in its place.
//! - `pipelines-made-on-two-queues`: the same with the frames of two queues by turns.
//! - `kernels-made-just-before-their-first-dispatch`: a kernel that fills a picture, a render pipeline
//!   that reads it and a kernel that reads what was drawn, all three made for the frame.
//! - `pipelines-first-used-by-the-next-frames`: a pipeline made behind a frame's commands, drawn with
//!   by the three frames after it, and let go of while they run.
//! - `one-function-in-pipelines-of-four-kinds`: four pipelines of the same two functions, made at once
//!   for targets of two formats, a write mask and a blend.
//!
//! Each pipeline's functions are made with a constant of their own, which picks what they do in 24
//! rounds, so each is a program nothing has compiled before; what a pixel holds tells which one drew
//! it. Each command buffer is committed as soon as it is encoded. Every number is an integer or a code
//! of an 8-bit channel, and every edge lies between pixels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a few rectangles or a thread a texel over 64 by 32 pixels. Metal keeps the
//! pipelines a command buffer uses until it completes, whoever lets go of them.

use super::frame_targets::pass;
use super::gpu_frames::rectangles;
use super::stage_frames::Frames;
use crate::case::{Abort, Handle};
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::render::{
    Blend, ColorState, Dispatch, NewFunctions, NewPipeline, NewPipelines, PassColor, Released,
    RenderPipelineSpec, RenderStep, RenderWork, StageFunction, TargetSpec,
};
use crate::scene::{Bench, Scene};
use metal2vulkan::metal::{BlendFactor, ColorWriteMask, DataType, PixelFormat};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("pipelines-made-just-before-their-first-pass", one_queue),
        Scene::new("pipelines-made-on-two-queues", two_queues),
        Scene::new("kernels-made-just-before-their-first-dispatch", kernels),
        Scene::new("pipelines-first-used-by-the-next-frames", ahead),
        Scene::new("one-function-in-pipelines-of-four-kinds", kinds),
    ]
}

const FIXTURE: &str = "fresh_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SCREEN: [u32; 2] = [64, 32];
/// The boxes of a draw.
const BOXES: u32 = 6;

/// Box `n` of draw `seed`: its place and sides, and its number.
fn boxes(b: &mut Bench<'_>, seed: u32) -> Result<Handle, Abort> {
    let words: Vec<u32> = (0..BOXES)
        .flat_map(|n| {
            let k = seed * 17 + n;
            let size = [9 + k * 7 % 23, 5 + k * 5 % 13];
            let at = [k * 13 % (65 - size[0]), k * 11 % (33 - size[1])];
            [at[0], at[1], size[0], size[1], k * 0x0101, 0]
        })
        .collect();
    b.words(&words)
}

fn constant(value: u32) -> [ConstantValue; 1] {
    [ConstantValue {
        at: ConstantAt::Index(0),
        data_type: DataType::UInt,
        bytes: value.to_le_bytes().to_vec(),
    }]
}

/// The pipelines the case makes before its frames: those a frame's pipelines take the place of, and one
/// more, which takes the place of any let go of.
struct Slots {
    library: Handle,
    render: Vec<Handle>,
    other: Handle,
    look: Handle,
}

impl Slots {
    fn new(b: &mut Bench<'_>, count: u32) -> Result<Self, Abort> {
        let library = b.library(FIXTURE)?;
        let mut made = Vec::new();
        for slot in 0..=count {
            let constant = constant(1000 + slot);
            let colors = [Some(ColorState::new(FORMAT))];
            let fragment = StageFunction::named(["frf_plain", "frf_over"][slot as usize % 2]);
            let vertex = StageFunction::named("frf_box");
            let fragment = Some(fragment.specialized(&constant));
            let spec = RenderPipelineSpec::of(vertex, fragment, &colors);
            made.push(b.pipeline(FIXTURE, &spec)?);
        }
        let other = made.remove(0);
        Ok(Self {
            library,
            render: made,
            other,
            look: b.words(&[0, 0, SCREEN[0], SCREEN[1]])?,
        })
    }

    /// A pipeline of `fragment` over `color`, made with `constant`, in slot `at`.
    fn render(
        &self,
        at: usize,
        fragment: &'static str,
        constant: u32,
        color: ColorState,
    ) -> NewPipeline {
        NewPipeline {
            into: self.render[at],
            library: self.library,
            constant,
            functions: NewFunctions::Render {
                vertex: "frf_box",
                fragment,
                color,
            },
        }
    }

    /// The program lets go of the pipeline in slot `at`.
    fn let_go(&self, at: usize) -> RenderWork {
        RenderWork::Release(Released::Pipeline {
            released: self.render[at],
            other: self.other,
        })
    }

    /// The draw of the boxes of `seed` with the pipeline in slot `at`, over the texture `under`.
    fn draw(
        &self,
        b: &mut Bench<'_>,
        at: usize,
        seed: u32,
        under: Option<Handle>,
    ) -> Result<Vec<RenderStep>, Abort> {
        let mut steps = vec![
            RenderStep::Pipeline(self.render[at]),
            RenderStep::vertex_buffer(boxes(b, seed)?, 0),
            RenderStep::vertex_buffer(self.look, 1),
        ];
        steps.extend(under.map(|under| RenderStep::FragmentTexture {
            texture: under,
            index: 0,
        }));
        steps.push(rectangles(BOXES));
        Ok(steps)
    }
}

const fn made(at_once: bool, pipelines: Vec<NewPipeline>) -> RenderWork {
    RenderWork::MakePipelines(NewPipelines { at_once, pipelines })
}

fn cleared(target: Handle) -> Vec<PassColor> {
    vec![PassColor::cleared(target, [0.0; 4])]
}

fn frames_of(b: &mut Bench<'_>, two_queues: bool) {
    for (name, count, frames, first) in [
        ("one-a-frame/let-go-behind-the-commit", 1, 24, 1),
        ("one-a-frame/let-go-as-the-next-is-made", 1, 12, 101),
        ("four-at-once/let-go-behind-the-commit", 4, 8, 201),
        ("four-at-once/let-go-as-the-next-are-made", 4, 8, 301),
    ] {
        let behind_the_commit = name.ends_with("commit");
        b.row(name, |b| {
            let slots = Slots::new(b, count)?;
            let count = count as usize;
            // What one queue draws, the other never reads.
            let mut targets = Vec::new();
            for _ in 0..2 {
                let spec = TargetSpec::read(FORMAT, SCREEN);
                targets.push([b.target(&spec)?, b.target(&spec)?]);
            }
            let mut left = Frames::default();
            for frame in 0..frames {
                let other = two_queues && frame % 2 == 1;
                let [screen, last] = targets[usize::from(other)];
                let mut work = Vec::new();
                if behind_the_commit && frame > 0 {
                    work.extend((0..count).map(|at| slots.let_go(at)));
                }
                let makes = (0..count).map(|at| {
                    let kind = first + frame * count as u32 + at as u32;
                    let fragment = ["frf_plain", "frf_over"][at % 2];
                    slots.render(at, fragment, kind, ColorState::new(FORMAT))
                });
                work.push(made(count > 1, makes.collect()));
                // Three passes: a picture, another over it, and the first drawn over once more.
                let seed = first + 10 * frame;
                let mut steps = [Vec::new(), Vec::new(), Vec::new()];
                for (at, step) in (0..count).cycle().take(3 * count).enumerate() {
                    let pass = at / count;
                    let under = [last, screen, last][pass];
                    let draw = slots.draw(b, step, seed + at as u32, Some(under))?;
                    steps[pass].extend(draw);
                }
                let [one, two, three] = steps;
                if frame < 2 {
                    work.push(pass(cleared(last), None, Vec::new()));
                }
                work.push(pass(cleared(screen), None, one));
                work.push(pass(cleared(last), None, two));
                work.push(pass(vec![PassColor::loaded(screen)], None, three));
                work.push(left.copy(b, format!("frame-{frame}/screen"), screen)?);
                work.push(left.copy(b, format!("frame-{frame}/last"), last)?);
                left.push_on(other, work);
            }
            if behind_the_commit {
                left.push((0..count).map(|at| slots.let_go(at)).collect());
            }
            left.run_as_encoded(b)
        });
    }
}

fn one_queue(b: &mut Bench<'_>) {
    frames_of(b, false);
}

fn two_queues(b: &mut Bench<'_>) {
    frames_of(b, true);
}

fn kernels(b: &mut Bench<'_>) {
    for (name, at_once, first) in [("one-by-one", false, 401), ("three-at-once", true, 501)] {
        b.row(name, |b| {
            let slots = Slots::new(b, 1)?;
            let mut kernels = Vec::new();
            for slot in 0..2 {
                kernels.push(b.kernel_with(FIXTURE, "frf_write", &constant(1100 + slot))?);
            }
            let written = TargetSpec::read(FORMAT, SCREEN).written();
            let [picture, screen, last] = [
                b.target(&written)?,
                b.target(&written)?,
                b.target(&written)?,
            ];
            let mut left = Frames::default();
            for frame in 0..10 {
                let kind = first + 3 * frame;
                let kernel = |at: usize, constant| NewPipeline {
                    into: kernels[at],
                    library: slots.library,
                    constant,
                    functions: NewFunctions::Kernel("frf_write"),
                };
                let color = ColorState::new(FORMAT);
                let [fills, draws, reads] = [
                    kernel(0, kind),
                    slots.render(0, "frf_over", kind + 1, color),
                    kernel(1, kind + 2),
                ];
                let writes = |at: usize, from, into| {
                    RenderWork::Dispatch(Dispatch {
                        pipeline: kernels[at],
                        buffers: Vec::new(),
                        textures: vec![from, into],
                        grid: [SCREEN[0], SCREEN[1], 1],
                        threads: [8, 8, 1],
                    })
                };
                let mut work = Vec::new();
                if frame > 0 {
                    work.push(slots.let_go(0));
                } else {
                    work.push(pass(cleared(last), None, Vec::new()));
                }
                let mut pieces = [
                    writes(0, last, picture),
                    pass(
                        cleared(screen),
                        None,
                        slots.draw(b, 0, first + frame, Some(picture))?,
                    ),
                    writes(1, screen, last),
                ]
                .into_iter();
                if at_once {
                    work.push(made(true, vec![fills, draws, reads]));
                    work.extend(pieces);
                } else {
                    for new in [fills, draws, reads] {
                        work.push(made(false, vec![new]));
                        work.extend(pieces.next());
                    }
                }
                for (what, texture) in [("picture", picture), ("screen", screen), ("last", last)] {
                    work.push(left.copy(b, format!("frame-{frame}/{what}"), texture)?);
                }
                left.push(work);
            }
            left.run_as_encoded(b)
        });
    }
}

fn ahead(b: &mut Bench<'_>) {
    b.row("sixteen-frames", |b| {
        /// The pipelines in use: one made by each of the last four frames.
        const HELD: u32 = 4;
        let slots = Slots::new(b, HELD)?;
        let under = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut left = Frames::default();
        let new = |frame: u32| {
            let color = ColorState::new(FORMAT);
            let fragment = ["frf_plain", "frf_over"][frame as usize % 2];
            slots.render((frame % HELD) as usize, fragment, 601 + frame, color)
        };
        for frame in 0..16 {
            let mut work = Vec::new();
            if frame == 0 {
                // Those of the frames before the first.
                work.push(made(true, (1..HELD).map(new).collect()));
                work.push(pass(cleared(under), None, Vec::new()));
            }
            // The three the last frames made, the oldest first.
            let mut steps = Vec::new();
            for n in 1..HELD {
                let from = frame + n;
                let at = (from % HELD) as usize;
                steps.extend(slots.draw(b, at, 600 + 5 * from + n, Some(under))?);
            }
            work.push(pass(cleared(screen), None, steps));
            work.push(left.copy(b, format!("frame-{frame}"), screen)?);
            // The oldest has had its three frames, this one the last: another takes its place behind
            // this frame's commands, for the next.
            work.push(made(false, vec![new(frame + HELD)]));
            left.push(work);
        }
        left.run_as_encoded(b)
    });
}

fn kinds(b: &mut Bench<'_>) {
    b.row("eight-frames", |b| {
        const BGRA: PixelFormat = PixelFormat::BGRA8Unorm;
        let slots = Slots::new(b, 4)?;
        let added = Blend::added(BlendFactor::One, BlendFactor::One);
        let kinds = [
            ColorState::new(FORMAT),
            ColorState::new(BGRA),
            ColorState::new(FORMAT).masked(ColorWriteMask::GREEN.union(ColorWriteMask::ALPHA)),
            ColorState::new(BGRA).blended(added),
        ];
        let mut targets = Vec::new();
        for kind in &kinds {
            targets.push(b.target(&TargetSpec::read(kind.format, SCREEN))?);
        }
        let mut left = Frames::default();
        for frame in 0..8 {
            let mut work: Vec<_> = match frame {
                0 => Vec::new(),
                _ => (0..4).map(|at| slots.let_go(at)).collect(),
            };
            let new = (kinds.iter().enumerate())
                .map(|(at, color)| slots.render(at, "frf_plain", 701 + frame, *color));
            work.push(made(true, new.collect()));
            for (at, target) in targets.iter().enumerate() {
                // Over what the last frame left, but every fourth.
                let color = match frame % 4 {
                    0 => PassColor::cleared(*target, [0.0; 4]),
                    _ => PassColor::loaded(*target),
                };
                let steps = slots.draw(b, at, 700 + 3 * frame, None)?;
                work.push(pass(vec![color], None, steps));
                work.push(left.copy(b, format!("frame-{frame}/kind-{at}"), *target)?);
            }
            left.push(work);
        }
        left.run_as_encoded(b)
    });
}

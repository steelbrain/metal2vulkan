//! Frames drawn from an indirect command buffer that a program writes again, trims, moves and runs over
//! while the last frames still run, as a renderer whose kernel picks what to draw does.
//!
//! - `commands-written-again-by-a-kernel-for-each-frame`: a kernel writes ninety-six commands of the
//!   frame's boxes, or takes back those of boxes gone, in one buffer and in two by turns.
//! - `commands-kept-and-counted-for-each-frame`: a kernel writes only the commands of the boxes that
//!   are left, and counts them into the range the frame runs.
//! - `commands-drawn-by-each-pass`: commands the host wrote once, run by a depth pass, by a pass behind
//!   that depth and by a pass into another target, over boxes a copy replaces for each frame.
//! - `commands-moved-between-executions`: commands copied from another buffer, taken back and
//!   optimized by blits before each frame's execution.
//! - `commands-among-other-draws`: ranges of commands and plain draws by turns, over what the last
//!   pass left.
//! - `commands-over-the-buffers-of-each-frame`: commands written once that take the encoder's pipeline
//!   and buffers, others in each frame.
//!
//! Each frame is a command buffer, committed as soon as it is encoded. Every box covers whole pixels
//! and every colour is a code of its format. Where the threads' order decides a command's place, no
//! two boxes have one depth, so no answer rests on it.
//!
//! # Why this family is safe
//!
//! Each execution is of at most ninety-six draws of six vertices over 64 by 32 pixels, a kernel runs a
//! thread a command, and each range holds at most the commands written.

use super::frame_steps::depth_state;
use super::frame_targets::pass;
use super::stage_frames::Frames;
use crate::case::{Abort, ArgumentSlot, Handle, STAGE_VERTEX};
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    ColorState, Dispatch, PassColor, PassDepth, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::scene::{Bench, Scene};
use metal2vulkan::metal::{CompareFunction, IndirectCommandType, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("commands-written-again-by-a-kernel-for-each-frame", written),
        Scene::new("commands-kept-and-counted-for-each-frame", kept),
        Scene::new("commands-drawn-by-each-pass", by_each_pass),
        Scene::new("commands-moved-between-executions", moved),
        Scene::new("commands-among-other-draws", among),
        Scene::new("commands-over-the-buffers-of-each-frame", inherited),
    ]
}

const FIXTURE: &str = "command_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const DEPTH: PixelFormat = PixelFormat::Depth32Float;
const SCREEN: [u32; 2] = [64, 32];
/// Boxes of a frame, and the bytes of one.
const BOXES: u32 = 96;
const BOX: u32 = 24;
const FRAMES: u32 = 6;

/// The boxes of set `seed`: a place that leaves room for the frame's move, sides, a colour and a depth
/// no other box of the set has. Where `gone`, two in seven have no width.
fn boxes(seed: u32, gone: bool) -> Vec<u32> {
    (0..BOXES)
        .flat_map(|n| {
            let k = seed * 37 + n;
            let size = [3 + k * 5 % 11, 2 + k * 7 % 9];
            let at = [k * 13 % (57 - size[0]), k * 11 % (25 - size[1])];
            let color = 0xff00_0000 | (k.wrapping_mul(0x0035_1b0d) & 0x00ff_ffff);
            let depth = (1 + n * 5 % 97) as f32 / 128.0;
            let width = if gone && k % 7 < 2 { 0 } else { size[0] };
            [at[0], at[1], width, size[1], color, depth.to_bits()]
        })
        .collect()
}

/// The move of a frame's boxes and the size of the screen.
fn look(b: &mut Bench<'_>, frame: u32) -> Result<Handle, Abort> {
    b.words(&[frame * 3 % 8, frame * 5 % 8, SCREEN[0], SCREEN[1]])
}

/// The pipeline of the boxes and `fragment`, which commands may take, over `depth`.
fn drawn_by(
    b: &mut Bench<'_>,
    fragment: &str,
    depth: Option<PixelFormat>,
) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT))];
    let spec = RenderPipelineSpec::new("cfd_box", fragment, &colors)
        .depth_stencil(depth, None)
        .for_indirect_commands();
    b.pipeline(FIXTURE, &spec)
}

/// The descriptor of plain draws that take the encoder's pipeline and bind two buffers of their own.
fn own_buffers() -> IcbDescriptor {
    IcbDescriptor {
        command_types: IndirectCommandType::DRAW,
        inherit_pipeline_state: true,
        max_vertex_buffer_bind_count: 2,
        ..IcbDescriptor::new()
    }
}

/// `count` commands that hold nothing.
fn blank(count: u32) -> Vec<EncodedCommand> {
    (0..count)
        .map(|_| EncodedCommand::Render(Vec::new()))
        .collect()
}

/// The draw of the box `n` places past the one bound.
const fn one_box(n: u32) -> RenderCommandStep {
    RenderCommandStep::Draw {
        primitive: PrimitiveType::Triangle,
        first: 0,
        count: 6,
        instances: 1,
        base_instance: n,
    }
}

/// The commands of every box of `list`, moved as `look` says, written by the host.
fn by_the_host(list: Handle, look: Handle) -> Vec<EncodedCommand> {
    (0..BOXES)
        .map(|n| {
            let bound = |buffer, offset, index| RenderCommandStep::VertexBuffer {
                buffer,
                offset,
                index,
            };
            EncodedCommand::Render(vec![
                bound(list, u64::from(BOX * n), 0),
                bound(look, 0, 1),
                one_box(0),
            ])
        })
        .collect()
}

/// The kernel `pipeline` over a thread a box, `buffers` from index 0.
fn encoding(pipeline: Handle, buffers: Vec<(Handle, u64)>) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers,
        textures: Vec::new(),
        grid: [BOXES, 1, 1],
        threads: [8, 1, 1],
    })
}

/// The steps that say a pass's commands read `buffers`.
fn using(buffers: [Handle; 2]) -> [RenderStep; 2] {
    buffers.map(|buffer| RenderStep::UseBuffer {
        buffer,
        write: false,
        stages: STAGE_VERTEX,
    })
}

/// The execution of `count` commands from `first`.
fn executing(commands: Handle, first: u32, count: u32) -> RenderStep {
    RenderStep::ExecuteCommands {
        commands,
        first: u64::from(first),
        count: u64::from(count),
    }
}

/// The copy of all of the boxes `from` over `into`.
fn replaced(from: Handle, into: Handle) -> RenderWork {
    RenderWork::CopyBuffer {
        from,
        from_offset: 0,
        into,
        into_offset: 0,
        length: u64::from(BOX * BOXES),
    }
}

fn written(b: &mut Bench<'_>) {
    for (name, buffers) in [("one-buffer", 1), ("two-buffers", 2)] {
        b.row(name, |b| {
            let writes = b.kernel(FIXTURE, "cfd_write")?;
            let draws = drawn_by(b, "cfd_color", None)?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut held = Vec::new();
            for _ in 0..buffers {
                let commands = b.commands(&own_buffers(), &blank(BOXES))?;
                held.push((commands, b.arguments(&[ArgumentSlot::Commands(commands)])?));
            }
            let mut frames = Frames::default();
            for frame in 0..FRAMES {
                let (commands, table) = held[frame as usize % held.len()];
                let list = b.words(&boxes(frame, true))?;
                let look = look(b, frame)?;
                let mut steps = vec![RenderStep::Pipeline(draws)];
                steps.extend(using([list, look]));
                steps.push(executing(commands, 0, BOXES));
                let work = vec![
                    encoding(writes, vec![(table, 0), (list, 0), (look, 0)]),
                    pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                    frames.copy(b, format!("frame-{frame}"), screen)?,
                ];
                frames.push(work);
            }
            frames.run_as_encoded(b)
        });
    }
}

fn kept(b: &mut Bench<'_>) {
    /// The first command a kernel writes.
    const FIRST: u32 = 5;
    b.row("six-frames", |b| {
        let keeps = b.kernel(FIXTURE, "cfd_keep")?;
        let draws = drawn_by(b, "cfd_color", Some(DEPTH))?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SCREEN))?;
        let commands = b.commands(&own_buffers(), &blank(FIRST + BOXES))?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let range = b.words(&[FIRST, 0])?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let list = b.words(&boxes(10 + frame, true))?;
            let look = look(b, frame)?;
            let mut steps = vec![
                RenderStep::Pipeline(draws),
                RenderStep::DepthStencilState(nearer),
            ];
            steps.extend(using([list, look]));
            steps.push(RenderStep::ExecuteCommandsOfRange {
                commands,
                range,
                offset: 0,
            });
            let clear = PassColor::cleared(screen, [0.0; 4]);
            let work = vec![
                RenderWork::FillBuffer {
                    buffer: range,
                    offset: 4,
                    length: 4,
                    value: 0,
                },
                encoding(
                    keeps,
                    vec![(table, 0), (list, 0), (look, 0), (range, 0), (range, 4)],
                ),
                pass(vec![clear], Some(PassDepth::cleared(depth, 1.0)), steps),
                frames.copy(b, format!("frame-{frame}/screen"), screen)?,
                frames.words(b, format!("frame-{frame}/range"), range, 2)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn by_each_pass(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let spec = RenderPipelineSpec::of(StageFunction::named("cfd_box"), None, &[])
            .depth_stencil(Some(DEPTH), None)
            .for_indirect_commands();
        let depths = b.pipeline(FIXTURE, &spec)?;
        let shows = drawn_by(b, "cfd_color", Some(DEPTH))?;
        let turned = drawn_by(b, "cfd_turned", None)?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let nearest = depth_state(b, CompareFunction::Equal, false)?;
        let list = b.zeroed((BOX * BOXES) as usize)?;
        let still = look(b, 1)?;
        let commands = b.commands(&own_buffers(), &by_the_host(list, still))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SCREEN))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let other = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let steps = |pipeline, state: Option<Handle>, first: u32| {
                let mut steps = vec![RenderStep::Pipeline(pipeline)];
                steps.extend(state.map(RenderStep::DepthStencilState));
                steps.extend(using([list, still]));
                steps.push(executing(commands, first, BOXES - first));
                steps
            };
            let clear = |onto| vec![PassColor::cleared(onto, [0.0; 4])];
            let work = vec![
                replaced(b.words(&boxes(20 + frame, false))?, list),
                pass(
                    Vec::new(),
                    Some(PassDepth::cleared(depth, 1.0)),
                    steps(depths, Some(nearer), 0),
                ),
                pass(
                    clear(screen),
                    Some(super::frame_targets::loaded(depth)),
                    steps(shows, Some(nearest), 0),
                ),
                pass(clear(other), None, steps(turned, None, 9 * frame)),
                frames.copy(b, format!("frame-{frame}/screen"), screen)?,
                frames.copy(b, format!("frame-{frame}/other"), other)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn moved(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let draws = drawn_by(b, "cfd_color", None)?;
        let list = b.words(&boxes(30, false))?;
        let still = look(b, 2)?;
        let from = b.commands(&own_buffers(), &by_the_host(list, still))?;
        let into = b.commands(&own_buffers(), &blank(BOXES))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let mut work = Vec::new();
            for n in 2 * frame..2 * frame + 2 {
                work.push(RenderWork::CopyCommands {
                    from,
                    first: u64::from(n * 17 % 70),
                    count: 26,
                    into,
                    into_index: u64::from(n * 29 % 71),
                });
            }
            work.push(RenderWork::ResetCommands {
                commands: into,
                first: u64::from(frame * 23 % 80),
                count: 9,
            });
            work.push(RenderWork::OptimizeCommands {
                commands: into,
                first: 0,
                count: u64::from(BOXES),
            });
            let mut steps = vec![RenderStep::Pipeline(draws)];
            steps.extend(using([list, still]));
            steps.push(executing(into, 0, BOXES));
            work.push(pass(
                vec![PassColor::cleared(screen, [0.0; 4])],
                None,
                steps,
            ));
            work.push(frames.copy(b, format!("frame-{frame}"), screen)?);
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn among(b: &mut Bench<'_>) {
    b.row("six-passes", |b| {
        let draws = drawn_by(b, "cfd_color", None)?;
        let turned = drawn_by(b, "cfd_turned", None)?;
        let list = b.words(&boxes(40, false))?;
        let others = b.words(&boxes(41, false))?;
        let still = look(b, 0)?;
        let commands = b.commands(&own_buffers(), &by_the_host(list, still))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let mut steps = Vec::from(using([list, still]));
            for part in 0..4 {
                let n = 4 * frame + part;
                // Metal leaves the encoder's state undefined after an execution, so each part states
                // all it needs.
                steps.extend([
                    RenderStep::Pipeline(draws),
                    executing(commands, n * 19 % 85, 11),
                    RenderStep::Pipeline(turned),
                    RenderStep::VertexBuffer {
                        buffer: others,
                        offset: u64::from(BOX * (n * 31 % 90)),
                        index: 0,
                    },
                    RenderStep::vertex_buffer(still, 1),
                    super::gpu_frames::rectangles(6),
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

fn inherited(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let pipelines = [
            drawn_by(b, "cfd_color", None)?,
            drawn_by(b, "cfd_turned", None)?,
        ];
        let descriptor = IcbDescriptor {
            inherit_buffers: true,
            max_vertex_buffer_bind_count: 0,
            ..own_buffers()
        };
        // Each command names its box by its base instance.
        let commands: Vec<_> = (0..BOXES)
            .map(|n| EncodedCommand::Render(vec![one_box(n)]))
            .collect();
        let commands = b.commands(&descriptor, &commands)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let list = b.words(&boxes(50 + frame, false))?;
            // From another box on in each frame, and as many commands fewer.
            let first = 7 * frame;
            let steps = vec![
                RenderStep::Pipeline(pipelines[frame as usize % 2]),
                RenderStep::VertexBuffer {
                    buffer: list,
                    offset: u64::from(BOX * first),
                    index: 0,
                },
                RenderStep::vertex_buffer(look(b, frame)?, 1),
                executing(commands, 0, BOXES - first),
            ];
            let work = vec![
                pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

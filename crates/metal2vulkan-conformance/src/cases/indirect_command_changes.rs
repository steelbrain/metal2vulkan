//! Commands of an indirect command buffer that change between the call that executes them and the
//! moment the GPU reaches them, and the executions of dispatches around those changes.
//!
//! | case | what its rows change, and by what |
//! |---|---|
//! | `indirect-commands-changed-before-the-commit` | a draw's pipeline, count, buffer or type, a reset, and a command encoded for the first time, by the host behind the encoded execution |
//! | `indirect-dispatches-changed-before-the-commit` | the same of a dispatch, and its threadgroup's size, in a range whose last command holds none as it is executed |
//! | `indirect-dispatches-changed-in-a-whole-range` | the same, in a range whose every command holds a dispatch as it is executed |
//! | `indirect-commands-changed-behind-the-commit` | as the first, once the command buffer that executes the draws is committed and before the host lets it go on |
//! | `indirect-dispatches-changed-behind-the-commit` | as the second, at the same place |
//! | `indirect-commands-changed-together-behind-the-commit` | a draw's pipeline and its buffers' offsets together, and a dispatch's, at the same place, in either order |
//! | `indirect-dispatches-over-held-ranges` | no command: the range a buffer holds, which another range, a copy or a command of the same command buffer writes or follows |
//! | `indirect-dispatches-between-gpu-changes` | commands a blit copies over or resets between two executions of one command buffer, commands that read what the ones before them wrote, and grids of no threadgroups along one axis |
//! | `indirect-dispatches-of-many-threadgroups` | no command: each dispatches 65,535 threadgroups in a row, the least a Vulkan device takes, or one more |
//! | `indirect-dispatches-around-many-threadgroups` | three commands encoded behind the three executions that run them, the second of 65,536 threadgroups in a row, which not every Vulkan device takes |
//! | `indirect-dispatches-that-inherit` | no command: the pipeline and the buffers are the encoder's, both or either |
//! | `indirect-dispatches-that-inherit-encoded-behind` | a command encoded for the first time behind the executions that run it, each with the encoder's pipeline or buffers |
//! | `indirect-dispatches-of-a-long-private-array` | no command: each thread of its kernel keeps 36 KiB |
//! | `indirect-commands-of-every-buffer-slot` | no command: each binds a buffer at all of Metal's 31 indices |
//!
//! Metal reads a command as the GPU reaches it, so the host's change before the commit is what
//! runs, also of a command executed by a call encoded before the change.
//!
//! A command that changes behind the commit is one of a command buffer that waits for a shared event
//! first, whose value the host sets once the change is made: without that order it would be a race.
//! Every dispatch is of at most 24 threads,
//! but for three of 65,536 at the most, every command binds inside its buffers, every range names
//! commands of its buffer, and no fixture loops but one, over the 9,216 words of a thread's own
//! array. Every pipeline is made with
//! `supportIndirectCommandBuffers`.

use super::surface_composites::{FIXTURE as RECTS, FORMAT, SIZE};
use crate::case::{Abort, Failure, Handle, STAGE_FRAGMENT, STAGE_VERTEX};
use crate::compute_pass::{ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE};
use crate::indirect_commands::{
    ComputeCommandStep, EncodedCommand, IcbDescriptor, RenderCommandStep,
};
use crate::render::{
    ColorState, PassColor, Queued, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{ColorWriteMask, IndirectCommandType, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("indirect-commands-changed-before-the-commit", |b| {
            draws(b, Place::BeforeTheCommit)
        }),
        Scene::new("indirect-dispatches-changed-before-the-commit", |b| {
            dispatches(b, Place::BeforeTheCommit)
        }),
        Scene::new("indirect-commands-changed-behind-the-commit", |b| {
            draws(b, Place::BehindTheCommit)
        }),
        Scene::new("indirect-dispatches-changed-behind-the-commit", |b| {
            dispatches(b, Place::BehindTheCommit)
        }),
        Scene::new(
            "indirect-commands-changed-together-behind-the-commit",
            together,
        ),
        Scene::new("indirect-dispatches-changed-in-a-whole-range", whole_range),
        Scene::new("indirect-dispatches-over-held-ranges", held_ranges),
        Scene::new("indirect-dispatches-between-gpu-changes", gpu_changes),
        Scene::new(
            "indirect-dispatches-of-many-threadgroups",
            many_threadgroups,
        ),
        Scene::new("indirect-dispatches-around-many-threadgroups", around_many),
        Scene::new("indirect-dispatches-that-inherit", inheriting),
        Scene::new(
            "indirect-dispatches-that-inherit-encoded-behind",
            inheriting_behind,
        ),
        Scene::new("indirect-dispatches-of-a-long-private-array", private_array),
        Scene::new("indirect-commands-of-every-buffer-slot", every_slot),
    ]
}

/// Where the host changes a command that a command buffer executes.
#[derive(Clone, Copy)]
enum Place {
    BeforeTheCommit,
    /// Behind it, where the command buffer waits for an event ahead of the execution: the host
    /// changes the command and then sets the event's value.
    BehindTheCommit,
}

impl Place {
    /// Runs `execution` with `change`, an [`RenderWork::EncodeCommand`] of a command it executes.
    fn run(
        self,
        b: &mut Bench<'_>,
        execution: RenderWork,
        change: RenderWork,
    ) -> Result<(), Abort> {
        const CHANGED: u64 = 1;
        match self {
            Self::BeforeTheCommit => b.render(&[execution, change]),
            Self::BehindTheCommit => {
                let queued = [
                    vec![RenderWork::WaitForEvent(CHANGED), execution],
                    vec![change, RenderWork::SetEvent(CHANGED)],
                ];
                b.render_as_encoded(&queued.map(|work| Queued { other: false, work }))
            }
        }
    }
}

// ---- Draws ---------------------------------------------------------------------------------------

/// The commands of a buffer of draws, each of which fills a quarter of the target.
const DRAWS: u32 = 4;
/// The bytes from one command's corners or colour to the next's.
const STRIDE: u64 = 16;

/// What the draws read: the corners of each command's quarter, and twice as many colours as
/// commands.
struct Rects {
    corners: Handle,
    colors: Handle,
}

/// The calls that encode command `command`: a rectangle of colour `color` under `pipeline`.
fn rect(held: &Rects, pipeline: Handle, command: u32, color: u32) -> Vec<RenderCommandStep> {
    vec![
        RenderCommandStep::Pipeline(pipeline),
        RenderCommandStep::VertexBuffer {
            buffer: held.corners,
            offset: u64::from(command) * STRIDE,
            index: 0,
        },
        RenderCommandStep::FragmentBuffer {
            buffer: held.colors,
            offset: u64::from(color) * STRIDE,
            index: 0,
        },
        fill(PrimitiveType::Triangle, 6),
    ]
}

/// The draw of the first `count` corners of a rectangle's two triangles, as `primitive`s.
const fn fill(primitive: PrimitiveType, count: u32) -> RenderCommandStep {
    RenderCommandStep::Draw {
        primitive,
        first: 0,
        count,
        instances: 1,
        base_instance: 0,
    }
}

/// The pipelines of a row of draws: one that writes every channel, and one that writes red and alpha.
struct Pipelines {
    whole: Handle,
    red: Handle,
}

/// What a draw is given behind the execution, and which command it is.
type DrawChange = fn(&Rects, &Pipelines) -> (Vec<RenderCommandStep>, u64);

fn draws(b: &mut Bench<'_>, place: Place) {
    // What command 1 is given behind the execution, or in the last row command 3, which held no
    // draw when the execution was encoded.
    let rows: [(&str, DrawChange); 7] = [
        ("unchanged", |_, _| (Vec::new(), 1)),
        ("pipeline", |_, pipelines| {
            (vec![RenderCommandStep::Pipeline(pipelines.red)], 1)
        }),
        ("count", |_, _| (vec![fill(PrimitiveType::Triangle, 3)], 1)),
        ("buffer", |held, pipelines| {
            (rect(held, pipelines.whole, 1, 5), 1)
        }),
        ("type", |_, _| {
            (vec![fill(PrimitiveType::TriangleStrip, 3)], 1)
        }),
        ("reset", |_, _| (vec![RenderCommandStep::Reset], 1)),
        ("first-encoded", |held, pipelines| {
            (rect(held, pipelines.whole, 3, 3), 3)
        }),
    ];
    for (name, change) in rows {
        drawn(b, name, place, change);
    }
}

/// A row that executes every draw and makes `change` at `place`.
fn drawn(b: &mut Bench<'_>, name: &str, place: Place, change: DrawChange) {
    b.row(name, |b| {
        let masks = [
            ColorWriteMask::ALL,
            ColorWriteMask::RED.union(ColorWriteMask::ALPHA),
        ];
        let mut made = Vec::new();
        for mask in masks {
            let colors = [Some(ColorState::new(FORMAT).masked(mask))];
            let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
            made.push(b.pipeline(RECTS, &spec.for_indirect_commands())?);
        }
        let pipelines = Pipelines {
            whole: made[0],
            red: made[1],
        };
        let corners: Vec<f32> = (0..DRAWS)
            .flat_map(|command| {
                let left = command as f32 * 0.5 - 1.0;
                [left, -1.0, left + 0.5, 1.0]
            })
            .collect();
        let colors: Vec<f32> = (0..2 * DRAWS)
            .flat_map(|color| {
                let codes = [40 + 20 * color, 220 - 15 * color, 9 + color, 255];
                codes.map(|code| code as f32 / 255.0)
            })
            .collect();
        let held = Rects {
            corners: b.floats(&corners)?,
            colors: b.floats(&colors)?,
        };
        let mut encoded: Vec<EncodedCommand> = (0..DRAWS - 1)
            .map(|command| EncodedCommand::Render(rect(&held, pipelines.whole, command, command)))
            .collect();
        encoded.push(EncodedCommand::Render(Vec::new()));
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW,
            max_vertex_buffer_bind_count: 1,
            max_fragment_buffer_bind_count: 1,
            ..IcbDescriptor::new()
        };
        let commands = b.commands(&descriptor, &encoded)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let used = [(held.corners, STAGE_VERTEX), (held.colors, STAGE_FRAGMENT)];
        let mut steps: Vec<RenderStep> = (used.into_iter())
            .map(|(buffer, stages)| RenderStep::UseBuffer {
                buffer,
                write: false,
                stages,
            })
            .collect();
        steps.push(RenderStep::ExecuteCommands {
            commands,
            first: 0,
            count: u64::from(DRAWS),
        });
        let color = PassColor::cleared(screen, [0.0, 0.0, 0.0, 1.0]);
        let (change, at) = change(&held, &pipelines);
        let change = RenderWork::EncodeCommand {
            commands,
            at,
            command: EncodedCommand::Render(change),
        };
        let pass = RenderPass::clearing(vec![color]).drawing(steps);
        place.run(b, RenderWork::Pass(pass), change)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)
    });
}

fn every_slot(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_every_slot";
    const FORMAT: PixelFormat = PixelFormat::RGBA32Uint;
    const SIZE: [u32; 2] = [4, 4];
    const SLOTS: u32 = 31;
    b.row("words", |b| {
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("ies_vertex", "ies_fragment", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec.for_indirect_commands())?;
        // Each slot's word lies apart from the next's.
        let words: Vec<u32> = (0..4 * SLOTS).map(|at| 5 * at + 1).collect();
        let words = b.words(&words)?;
        let mut steps = vec![RenderCommandStep::Pipeline(pipeline)];
        steps.extend((0..SLOTS).map(|index| RenderCommandStep::VertexBuffer {
            buffer: words,
            offset: u64::from(index) * STRIDE,
            index,
        }));
        steps.push(fill(PrimitiveType::Triangle, 3));
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW,
            max_vertex_buffer_bind_count: SLOTS,
            ..IcbDescriptor::new()
        };
        let commands = b.commands(&descriptor, &[EncodedCommand::Render(steps)])?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let color = PassColor::cleared(screen, [0.0; 4]);
        let steps = vec![
            RenderStep::UseBuffer {
                buffer: words,
                write: false,
                stages: STAGE_VERTEX,
            },
            RenderStep::ExecuteCommands {
                commands,
                first: 0,
                count: 1,
            },
        ];
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        b.shows_texels("screen", screen, SIZE, Element::U32, 4)
    });
}

// ---- Dispatches ----------------------------------------------------------------------------------

/// The kernel whose thread `t` writes `params[0] * (t + 1) + params[1]` to word `t`.
const LINE: &str = "icb_replay_template";
/// The kernel whose threads add what they see of their threadgroup and its grid, and `params[0]`,
/// to word `index % params[1]`.
const REGIONS: &str = "a27_icb_replay_grid_template";
const REGIONS_ENTRY: &str = "icb_replay_grid_template";

/// The words a command writes of its output, of which its dispatches reach at most the first half.
const WORDS: u32 = 8;
/// The commands of a buffer of dispatches.
const COMMANDS: u32 = 4;
/// What no command writes.
const UNWRITTEN: u32 = 0xeeee_eeee;
/// The bytes from one command's parameters to the next's.
const PARAMS: u64 = 16;
/// The words of the parameters: a pair a command of a buffer, then as many again for others.
const PAIRS: u32 = 2 * COMMANDS;

/// What the dispatches read and write.
#[derive(Clone, Copy)]
struct Lines {
    params: Handle,
    out: Handle,
}

/// The descriptor of every buffer of dispatches.
fn descriptor() -> IcbDescriptor {
    IcbDescriptor {
        command_types: IndirectCommandType::CONCURRENT_DISPATCH
            .union(IndirectCommandType::CONCURRENT_DISPATCH_THREADS),
        max_kernel_buffer_bind_count: 2,
        max_kernel_threadgroup_memory_bind_count: 1,
        ..IcbDescriptor::new()
    }
}

/// Parameter pair `pair` read and output segment `segment` written.
fn bound(held: Lines, pair: u32, segment: u32) -> [ComputeCommandStep; 2] {
    [
        ComputeCommandStep::KernelBuffer {
            buffer: held.params,
            offset: u64::from(pair) * PARAMS,
            index: 0,
        },
        ComputeCommandStep::KernelBuffer {
            buffer: held.out,
            offset: u64::from(segment * WORDS) * 4,
            index: 1,
        },
    ]
}

/// The dispatch of `threads` threads in threadgroups of `per_group`.
const fn threads(threads: u32, per_group: u32) -> ComputeCommandStep {
    ComputeCommandStep::DispatchThreads {
        threads: [threads, 1, 1],
        per_group: [per_group, 1, 1],
    }
}

/// The calls that encode a command of `pipeline` over pair `pair` into segment `segment`, of four
/// threads.
fn line(held: Lines, pipeline: Handle, pair: u32, segment: u32) -> Vec<ComputeCommandStep> {
    let mut steps = vec![
        ComputeCommandStep::Pipeline(pipeline),
        ComputeCommandStep::ThreadgroupMemoryLength {
            length: 64,
            index: 0,
        },
    ];
    steps.extend(bound(held, pair, segment));
    steps.push(threads(4, 4));
    steps
}

/// The parameters and an output of `segments` segments that nothing wrote.
fn lines(b: &mut Bench<'_>, segments: u32) -> Result<Lines, Abort> {
    let pairs: Vec<u32> = (0..PAIRS)
        .flat_map(|pair| [2 * pair + 3, 100 * (pair + 1), 0, 0])
        .collect();
    Ok(Lines {
        params: b.words(&pairs)?,
        out: b.words(&vec![UNWRITTEN; (segments * WORDS) as usize])?,
    })
}

/// The buffer of [`COMMANDS`] commands, of which each of the first `encoded` runs `pipeline` over
/// its own pair into its own segment.
fn buffer(b: &mut Bench<'_>, held: Lines, pipeline: Handle, encoded: u32) -> Result<Handle, Abort> {
    let commands: Vec<EncodedCommand> = (0..COMMANDS)
        .map(|command| {
            EncodedCommand::Compute(match command < encoded {
                true => line(held, pipeline, command, command),
                false => Vec::new(),
            })
        })
        .collect();
    b.commands(&descriptor(), &commands)
}

/// The execution of `count` commands from `first`.
fn executed(held: Lines, commands: Handle, first: u32, count: u32) -> RenderWork {
    RenderWork::ComputeCommands {
        commands,
        first: u64::from(first),
        count: u64::from(count),
        used: vec![(held.params, false), (held.out, true)],
    }
}

/// The execution of the commands the range at byte `offset` of `range` names.
fn executed_of(held: Lines, commands: Handle, range: Handle, offset: u64) -> RenderWork {
    RenderWork::ComputeCommandsOfRange {
        commands,
        range,
        offset,
        used: vec![(held.params, false), (held.out, true)],
    }
}

/// Runs `work` and shows the words of `segments` segments of `out`.
fn ran(b: &mut Bench<'_>, work: &[RenderWork], out: Handle, segments: u32) -> Result<(), Abort> {
    b.render(work)?;
    shown(b, out, segments)
}

/// Shows the words of `segments` segments of `out`.
fn shown(b: &mut Bench<'_>, out: Handle, segments: u32) -> Result<(), Abort> {
    let words = b.read(out, (segments * WORDS * 4) as usize)?;
    b.shows("words", words, Element::U32, WORDS);
    Ok(())
}

/// What a command is given behind the execution, of the lines, the pipeline of every command and
/// another one, and which command it is.
type Change = fn(Lines, Handle, Handle) -> (Vec<ComputeCommandStep>, u64);

/// Changes of command 1.
const CHANGES: [(&str, Change); 7] = [
    ("unchanged", |_, _, _| (Vec::new(), 1)),
    ("pipeline", |_, _, regions| {
        (vec![ComputeCommandStep::Pipeline(regions)], 1)
    }),
    ("threads", |_, _, _| (vec![threads(3, 4)], 1)),
    ("fewer-threadgroups", |_, _, _| (vec![threads(0, 4)], 1)),
    ("threadgroup-size", |_, _, regions| {
        (
            vec![ComputeCommandStep::Pipeline(regions), threads(4, 2)],
            1,
        )
    }),
    ("buffer", |held, _, _| (bound(held, 6, 1).to_vec(), 1)),
    ("reset", |_, _, _| (vec![ComputeCommandStep::Reset], 1)),
];

fn dispatches(b: &mut Bench<'_>, place: Place) {
    for (name, change) in CHANGES {
        changed(b, name, COMMANDS - 1, place, change);
    }
    // Command 3, which held no dispatch when the execution was encoded.
    let first: Change = |held, line_state, _| (line(held, line_state, 3, 3), 3);
    changed(b, "first-encoded", COMMANDS - 1, place, first);
}

/// Command 1, whose pipeline and buffers' offsets change together behind the commit.
fn together(b: &mut Bench<'_>) {
    const PLACE: Place = Place::BehindTheCommit;
    /// Another quarter of the target, and another colour.
    fn buffers(held: &Rects) -> [RenderCommandStep; 2] {
        [
            RenderCommandStep::VertexBuffer {
                buffer: held.corners,
                offset: 3 * STRIDE,
                index: 0,
            },
            RenderCommandStep::FragmentBuffer {
                buffer: held.colors,
                offset: 5 * STRIDE,
                index: 0,
            },
        ]
    }
    let draws: [(&str, DrawChange); 2] = [
        ("draw/pipeline-then-buffers", |held, pipelines| {
            let mut steps = vec![RenderCommandStep::Pipeline(pipelines.red)];
            steps.extend(buffers(held));
            (steps, 1)
        }),
        ("draw/buffers-then-pipeline", |held, pipelines| {
            let mut steps = buffers(held).to_vec();
            steps.push(RenderCommandStep::Pipeline(pipelines.red));
            (steps, 1)
        }),
    ];
    for (name, change) in draws {
        drawn(b, name, PLACE, change);
    }
    let dispatches: [(&str, Change); 2] = [
        ("dispatch/pipeline-then-buffers", |held, _, regions| {
            let mut steps = vec![ComputeCommandStep::Pipeline(regions)];
            steps.extend(bound(held, 6, 3));
            (steps, 1)
        }),
        ("dispatch/buffers-then-pipeline", |held, _, regions| {
            let mut steps = bound(held, 6, 3).to_vec();
            steps.push(ComputeCommandStep::Pipeline(regions));
            (steps, 1)
        }),
    ];
    for (name, change) in dispatches {
        changed(b, name, COMMANDS - 1, PLACE, change);
    }
}

fn whole_range(b: &mut Bench<'_>) {
    for (name, change) in CHANGES {
        changed(b, name, COMMANDS, Place::BeforeTheCommit, change);
    }
}

/// A row that executes every command, of which the first `encoded` hold a dispatch, and makes `change`
/// at `place`.
fn changed(b: &mut Bench<'_>, name: &str, encoded: u32, place: Place, change: Change) {
    b.row(name, |b| {
        let pipeline = b.kernel_for_commands(LINE, LINE)?;
        let regions = b.kernel_for_commands(REGIONS, REGIONS_ENTRY)?;
        let held = lines(b, COMMANDS)?;
        let commands = buffer(b, held, pipeline, encoded)?;
        let (change, at) = change(held, pipeline, regions);
        let change = RenderWork::EncodeCommand {
            commands,
            at,
            command: EncodedCommand::Compute(change),
        };
        place.run(b, executed(held, commands, 0, COMMANDS), change)?;
        shown(b, held.out, COMMANDS)
    });
}

fn held_ranges(b: &mut Bench<'_>) {
    // The ranges two executions of one buffer read, as location and length, and whether an
    // execution of every command follows, which runs what the first two left alone.
    let rows: [(&str, [[u32; 2]; 2], bool); 4] = [
        ("inside", [[1, 2], [0, 0]], false),
        ("two", [[3, 1], [0, 2]], false),
        ("none-then-all", [[0, 0], [2, 0]], true),
        ("whole", [[0, COMMANDS], [0, 0]], false),
    ];
    for (name, ranges, then_all) in rows {
        b.row(name, |b| {
            let pipeline = b.kernel_for_commands(LINE, LINE)?;
            let held = lines(b, COMMANDS)?;
            let commands = buffer(b, held, pipeline, COMMANDS)?;
            // The second range lies at an offset, behind words that name other commands.
            let [[location, length], [next, following]] = ranges;
            let range = b.words(&[location, length, 0, COMMANDS, next, following])?;
            let mut work = vec![
                executed_of(held, commands, range, 0),
                executed_of(held, commands, range, 16),
            ];
            if then_all {
                work.push(executed(held, commands, 0, COMMANDS));
            }
            ran(b, &work, held.out, COMMANDS)
        });
    }
    b.row("copied-before", |b| {
        let pipeline = b.kernel_for_commands(LINE, LINE)?;
        let held = lines(b, COMMANDS)?;
        let commands = buffer(b, held, pipeline, COMMANDS)?;
        let (from, range) = (b.words(&[2, 2])?, b.words(&[0, COMMANDS])?);
        let copy = RenderWork::CopyBuffer {
            from,
            from_offset: 0,
            into: range,
            into_offset: 0,
            length: 8,
        };
        let work = [copy, executed_of(held, commands, range, 0)];
        ran(b, &work, held.out, COMMANDS)
    });
    b.row("written-by-a-command", |b| {
        let pipeline = b.kernel_for_commands(LINE, LINE)?;
        let held = lines(b, COMMANDS)?;
        let commands = buffer(b, held, pipeline, COMMANDS)?;
        // The words 1 and 2: the commands 1 and 2.
        let writer = Lines {
            params: b.words(&[1, 0])?,
            out: b.words(&[0, 0])?,
        };
        let mut steps = line(writer, pipeline, 0, 0);
        steps.push(threads(2, 2));
        let write = b.commands(&descriptor(), &[EncodedCommand::Compute(steps)])?;
        let work = [
            executed(writer, write, 0, 1),
            executed_of(held, commands, writer.out, 0),
        ];
        ran(b, &work, held.out, COMMANDS)
    });
    b.row("partial-threadgroups", |b| {
        const GRIDS: [([u32; 3], [u32; 3]); COMMANDS as usize] = [
            ([8, 1, 1], [4, 1, 1]),
            ([6, 4, 1], [3, 2, 1]),
            ([7, 3, 1], [4, 2, 1]),
            ([5, 2, 2], [2, 2, 1]),
        ];
        let regions = b.kernel_for_commands(REGIONS, REGIONS_ENTRY)?;
        // Every sum starts at the pair's first word, and falls into the words its second counts.
        let held = Lines {
            params: b.words(&[100, WORDS])?,
            out: b.zeroed((COMMANDS * WORDS * 4) as usize)?,
        };
        let commands: Vec<EncodedCommand> = (0..)
            .zip(GRIDS)
            .map(|(command, (threads, per_group))| {
                let mut steps = line(held, regions, 0, command);
                steps.push(ComputeCommandStep::DispatchThreads { threads, per_group });
                EncodedCommand::Compute(steps)
            })
            .collect();
        let commands = b.commands(&descriptor(), &commands)?;
        let range = b.words(&[1, 3])?;
        let work = [executed_of(held, commands, range, 0)];
        ran(b, &work, held.out, COMMANDS)
    });
}

fn many_threadgroups(b: &mut Bench<'_>) {
    for (name, groups) in [("65535", 65_535), ("65536", 65_536)] {
        b.row(name, |b| {
            let regions = b.kernel_for_commands(REGIONS, REGIONS_ENTRY)?;
            let held = Lines {
                params: b.words(&[100, WORDS])?,
                out: b.zeroed((WORDS * 4) as usize)?,
            };
            let mut steps = line(held, regions, 0, 0);
            steps.push(threads(groups, 1));
            let commands = b.commands(&descriptor(), &[EncodedCommand::Compute(steps)])?;
            ran(b, &[executed(held, commands, 0, 1)], held.out, 1)
        });
    }
}

fn around_many(b: &mut Bench<'_>) {
    // The output, or why the command buffer did not run whole: a side that refuses the second
    // execution refuses it as it commits, and runs the other two all the same.
    let mut ran = None;
    b.row("around", |b| {
        let pipeline = b.kernel_for_commands(LINE, LINE)?;
        let regions = b.kernel_for_commands(REGIONS, REGIONS_ENTRY)?;
        let held = Lines {
            params: b.words(&[3, 200, 0, 0, 100, WORDS, 0, 0, 5, 300, 0, 0])?,
            out: b.zeroed((3 * WORDS * 4) as usize)?,
        };
        let commands = buffer(b, held, pipeline, 0)?;
        let mut work: Vec<RenderWork> = (0..3).map(|at| executed(held, commands, at, 1)).collect();
        let mut many = line(held, regions, 1, 1);
        many.push(threads(65_536, 1));
        let encoded = [line(held, pipeline, 0, 0), many, line(held, pipeline, 2, 2)];
        work.extend(
            (0..)
                .zip(encoded)
                .map(|(at, steps)| RenderWork::EncodeCommand {
                    commands,
                    at,
                    command: EncodedCommand::Compute(steps),
                }),
        );
        ran = Some(b.render(&work).map(|()| held.out));
        for (name, segment) in [("first", 0), ("third", 2)] {
            let words = segment_of(b, held.out, segment)?;
            b.shows(name, words, Element::U32, WORDS);
        }
        Ok(())
    });
    b.row("between", |b| {
        let missing = || Abort {
            at: "between".to_owned(),
            failure: Failure::named("NotRun", "nothing was committed"),
        };
        let out = ran.take().unwrap_or_else(|| Err(missing()))?;
        let words = segment_of(b, out, 1)?;
        b.shows("words", words, Element::U32, WORDS);
        Ok(())
    });
}

/// The bytes of segment `segment` of `out`.
fn segment_of(b: &mut Bench<'_>, out: Handle, segment: u32) -> Result<Vec<u8>, Abort> {
    let [first, end] = [segment, segment + 1].map(|at| (at * WORDS * 4) as usize);
    Ok(b.read(out, end)?.split_off(first))
}

fn gpu_changes(b: &mut Bench<'_>) {
    b.row("copied-between", |b| {
        let pipeline = b.kernel_for_commands(LINE, LINE)?;
        let held = lines(b, 2 * COMMANDS)?;
        let commands = buffer(b, held, pipeline, COMMANDS)?;
        // Commands of other pairs, into segments of their own.
        let others: Vec<EncodedCommand> = (COMMANDS..2 * COMMANDS)
            .map(|other| EncodedCommand::Compute(line(held, pipeline, other, other)))
            .collect();
        let others = b.commands(&descriptor(), &others)?;
        let work = [
            executed(held, commands, 0, 2),
            RenderWork::CopyCommands {
                from: others,
                first: 1,
                count: 2,
                into: commands,
                into_index: 0,
            },
            executed(held, commands, 0, 3),
        ];
        ran(b, &work, held.out, 2 * COMMANDS)
    });
    b.row("reset-between", |b| {
        let pipeline = b.kernel_for_commands(LINE, LINE)?;
        let held = lines(b, COMMANDS)?;
        let commands = buffer(b, held, pipeline, COMMANDS)?;
        // The first execution's words go to a buffer of their own, and are cleared behind it.
        let first = b.zeroed((COMMANDS * WORDS * 4) as usize)?;
        let length = u64::from(COMMANDS * WORDS * 4);
        let work = [
            executed(held, commands, 0, COMMANDS),
            RenderWork::CopyBuffer {
                from: held.out,
                from_offset: 0,
                into: first,
                into_offset: 0,
                length,
            },
            RenderWork::FillBuffer {
                buffer: held.out,
                offset: 0,
                length,
                value: 0x11,
            },
            RenderWork::ResetCommands {
                commands,
                first: 1,
                count: 2,
            },
            executed(held, commands, 0, COMMANDS),
        ];
        b.render(&work)?;
        for (name, buffer) in [("before", first), ("behind", held.out)] {
            let words = b.read(buffer, length as usize)?;
            b.shows(name, words, Element::U32, WORDS);
        }
        Ok(())
    });
    // Each command reads the first two words the one before it wrote, as its pair.
    b.row("behind-barriers", |b| {
        let pipeline = b.kernel_for_commands(LINE, LINE)?;
        let held = lines(b, COMMANDS)?;
        let commands: Vec<EncodedCommand> = (0..COMMANDS)
            .map(|command| {
                let mut steps = line(held, pipeline, 0, command);
                if let Some(before) = command.checked_sub(1) {
                    steps.push(ComputeCommandStep::KernelBuffer {
                        buffer: held.out,
                        offset: u64::from(before * WORDS) * 4,
                        index: 0,
                    });
                    steps.push(ComputeCommandStep::Barrier);
                }
                EncodedCommand::Compute(steps)
            })
            .collect();
        let commands = b.commands(&descriptor(), &commands)?;
        let work = [executed(held, commands, 0, COMMANDS)];
        ran(b, &work, held.out, COMMANDS)
    });
    b.row("no-threadgroups-along-an-axis", |b| {
        let pipeline = b.kernel_for_commands(LINE, LINE)?;
        let held = lines(b, COMMANDS)?;
        let commands: Vec<EncodedCommand> = [[0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 1, 1]]
            .into_iter()
            .zip(0..)
            .map(|(groups, command)| {
                let mut steps = line(held, pipeline, command, command);
                steps.push(ComputeCommandStep::DispatchThreadgroups {
                    groups,
                    threads: [4, 1, 1],
                });
                EncodedCommand::Compute(steps)
            })
            .collect();
        let commands = b.commands(&descriptor(), &commands)?;
        let work = [executed(held, commands, 0, COMMANDS)];
        ran(b, &work, held.out, COMMANDS)
    });
}

fn private_array(b: &mut Bench<'_>) {
    // The threads of two commands, each thread of which writes the word of its position.
    for (name, counts, held) in [
        ("whole", [8, 4], false),
        ("of-a-held-range", [8, 4], true),
        ("partial", [6, 3], false),
    ] {
        b.row(name, |b| {
            let kernel = b.kernel_for_commands(
                "kernel_private_and_static_memory",
                "private_past_the_floor",
            )?;
            let lines = lines(b, 2)?;
            let commands: Vec<EncodedCommand> = (0..2u32)
                .zip(counts)
                .map(|(segment, count)| {
                    EncodedCommand::Compute(vec![
                        ComputeCommandStep::Pipeline(kernel),
                        ComputeCommandStep::KernelBuffer {
                            buffer: lines.out,
                            offset: u64::from(segment * WORDS) * 4,
                            index: 0,
                        },
                        threads(count, 4),
                    ])
                })
                .collect();
            let commands = b.commands(&descriptor(), &commands)?;
            let work = match held {
                true => executed_of(lines, commands, b.words(&[0, 2])?, 0),
                false => executed(lines, commands, 0, 2),
            };
            ran(b, &[work], lines.out, 2)
        });
    }
}

/// Two executions of a buffer whose second command holds no dispatch as they are encoded, the
/// encoder's parameters and output another part of theirs in each; it is encoded behind both.
fn inheriting_behind(b: &mut Bench<'_>) {
    for (name, pipeline, buffers) in [
        ("pipeline", true, false),
        ("buffers", false, true),
        ("both", true, true),
    ] {
        b.row(name, |b| {
            let state = b.kernel_for_commands(LINE, LINE)?;
            let held = lines(b, COMMANDS)?;
            let descriptor = IcbDescriptor {
                inherit_pipeline_state: pipeline,
                inherit_buffers: buffers,
                ..descriptor()
            };
            // The second is of more threads, so that where both write the same words it writes one
            // more.
            let encoded = |command: u32| {
                let mut steps = line(held, state, command, command);
                steps.push(threads(4 + command, 4));
                steps.retain(|step| match step {
                    ComputeCommandStep::Pipeline(_) => !pipeline,
                    ComputeCommandStep::KernelBuffer { .. } => !buffers,
                    _ => true,
                });
                EncodedCommand::Compute(steps)
            };
            let commands = [encoded(0), EncodedCommand::Compute(Vec::new())];
            let commands = b.commands(&descriptor, &commands)?;
            let executed = |part: u32| {
                let bound = vec![
                    (held.params, u64::from(part) * PARAMS),
                    (held.out, u64::from(part * WORDS) * 4),
                ];
                let mut steps = vec![ComputeStep::Pipeline(state)];
                match buffers {
                    // The encoder's own dispatch is the first command's: Metal's validation layer
                    // calls a binding that only commands read unused.
                    true => steps.extend([
                        ComputeStep::Buffers {
                            first: 0,
                            buffers: bound,
                        },
                        ComputeStep::ThreadgroupMemory {
                            length: 64,
                            index: 0,
                        },
                        ComputeStep::DispatchThreads {
                            grid: [4, 1, 1],
                            threads: [4, 1, 1],
                        },
                    ]),
                    false => {
                        steps.extend([(held.params, USAGE_READ), (held.out, USAGE_WRITE)].map(
                            |(buffer, usage)| ComputeStep::UseResource {
                                resource: PassResource::Buffer(buffer),
                                usage,
                            },
                        ))
                    }
                }
                steps.push(ComputeStep::ExecuteCommands {
                    commands,
                    first: 0,
                    count: 2,
                });
                RenderWork::Compute {
                    dispatching: Dispatching::Serial,
                    steps,
                }
            };
            let work = [
                executed(1),
                executed(3),
                RenderWork::EncodeCommand {
                    commands,
                    at: 1,
                    command: encoded(1),
                },
            ];
            ran(b, &work, held.out, COMMANDS)
        });
    }
}

fn inheriting(b: &mut Bench<'_>) {
    for (name, pipeline, buffers) in [
        ("pipeline", true, false),
        ("buffers", false, true),
        ("both", true, true),
    ] {
        b.row(name, |b| {
            let state = b.kernel_for_commands(LINE, LINE)?;
            let held = lines(b, COMMANDS)?;
            let descriptor = IcbDescriptor {
                inherit_pipeline_state: pipeline,
                inherit_buffers: buffers,
                ..descriptor()
            };
            // Commands of more threads each, so that those that share the encoder's buffers write
            // the same words and one word more.
            let commands: Vec<EncodedCommand> = (0..COMMANDS)
                .map(|command| {
                    let mut steps = line(held, state, command, command);
                    steps.push(threads(4 + command, 4));
                    steps.retain(|step| match step {
                        ComputeCommandStep::Pipeline(_) => !pipeline,
                        ComputeCommandStep::KernelBuffer { .. } => !buffers,
                        _ => true,
                    });
                    EncodedCommand::Compute(steps)
                })
                .collect();
            let commands = b.commands(&descriptor, &commands)?;
            let work = [RenderWork::InheritedComputeCommands {
                pipeline: state,
                buffers: vec![(held.params, 0), (held.out, 0)],
                commands,
                first: 0,
                count: u64::from(COMMANDS),
            }];
            ran(b, &work, held.out, COMMANDS)
        });
    }
}

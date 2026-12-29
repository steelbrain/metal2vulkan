//! Dispatches a kernel encodes into an indirect command buffer at threadgroup sizes, with
//! threadgroup memory and with barriers of its own.
//!
//! The kernel reaches the buffer through its `gpuResourceID`, the `command_buffer` member of an
//! argument buffer the encoder declares it writes through. The commands inherit the executing
//! encoder's pipeline state and bind a buffer of their own, 32 words each.
//!
//! | case | what its rows encode |
//! |---|---|
//! | [`SIZED`] | commands of several threadgroup sizes in one buffer, in threadgroups and in threads: read again by a later command buffer, encoded again between two executions, and beside one the host encoded |
//! | [`GIVEN`] | commands whose threadgroup memory's length the kernel chooses, commands it orders with barriers, and commands whose threadgroup size it reads from memory |
//! | [`CHOSEN`] | commands of the buffer the kernel chooses as it runs, among those one argument buffer names: by a condition, by an index, from an array of its own, exchanged in a loop, and by the buffer's own size |
//! | [`BEHIND`] | commands of sizes they never had, encoded behind an execution of them that may still run, on another queue and on both in turns: an event alone orders the two |
//! | [`READ`] | commands to which the kernel gives their pipeline states, two of them of a threadgroup size it reads from a buffer beside five of sizes it names: at once and in order, for a later command buffer, encoded again between two executions, of a range a buffer holds, with the encoder's buffers, and while two textures of a heap share their bytes; and commands of threadgroup memory of a length it reads |
//!
//! # Why this family is safe
//!
//! Every buffer holds at most eight commands, each of at most 48 threads that write inside the
//! command's own 32 words, or of 64 inside its 64. Two kernels loop, over at most eight commands and
//! over at most 64 words of threadgroup memory. Every size a kernel reads is one its commands' states
//! take: Metal leaves another undefined.

use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE};
use crate::heap_query::HeapSpec;
use crate::indirect_commands::{ComputeCommandStep, EncodedCommand, IcbDescriptor};
use crate::render::{Dispatch, Queued, RenderWork, TargetSpec};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use crate::work::Storage;
use metal2vulkan::metal::{IndirectCommandType, PixelFormat};

/// The cases' names.
pub const SIZED: &str = "kernel-dispatches-of-several-sizes";
pub const GIVEN: &str = "kernel-dispatches-of-given-states";
pub const CHOSEN: &str = "kernel-dispatches-into-chosen-commands";
pub const BEHIND: &str = "kernel-dispatches-behind-another-queue";
pub const READ: &str = "kernel-dispatches-of-read-sizes";

const FIXTURE: &str = "icb_sized_dispatches";
const CHOICES: &str = "icb_chosen_commands";
const READS: &str = "shader_programs/read_dispatches";
/// The words a command binds, from its own first on.
const WORDS: u32 = 32;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new(SIZED, sized),
        Scene::new(GIVEN, given),
        Scene::new(CHOSEN, chosen),
        Scene::new(BEHIND, behind),
        Scene::new(READ, read),
    ]
}

/// A command the kernel encodes: its grid's width, the choice the kernel takes its threadgroup's
/// size or memory by, and its kind.
type Plan = [u32; 3];
const GROUPS: u32 = 0;
const THREADS: u32 = 1;
const RESET: u32 = 2;

/// Commands, the argument buffer that names them, and what they write.
struct Held {
    commands: Handle,
    argument: Handle,
    out: Handle,
    count: u32,
}

/// `count` commands the host leaves as they are made but for `encoded`, and words of 0.
fn held(b: &mut Bench<'_>, count: u32, encoded: Option<(u32, [u32; 2])>) -> Result<Held, Abort> {
    let out = b.zeroed((4 * WORDS * count) as usize)?;
    let descriptor = IcbDescriptor {
        command_types: IndirectCommandType::CONCURRENT_DISPATCH
            | IndirectCommandType::CONCURRENT_DISPATCH_THREADS,
        inherit_pipeline_state: true,
        max_kernel_buffer_bind_count: 1,
        max_kernel_threadgroup_memory_bind_count: 1,
        ..IcbDescriptor::new()
    };
    let commands: Vec<EncodedCommand> = (0..count)
        .map(|at| match encoded {
            Some((own, [groups, side])) if own == at => EncodedCommand::Compute(vec![
                ComputeCommandStep::KernelBuffer {
                    buffer: out,
                    offset: u64::from(4 * WORDS * at),
                    index: 0,
                },
                ComputeCommandStep::DispatchThreadgroups {
                    groups: [groups, 1, 1],
                    threads: [side, 1, 1],
                },
            ]),
            _ => EncodedCommand::Compute(Vec::new()),
        })
        .collect();
    let commands = b.commands(&descriptor, &commands)?;
    let argument = b.arguments(&[ArgumentSlot::Commands(commands)])?;
    Ok(Held {
        commands,
        argument,
        out,
        count,
    })
}

impl Held {
    /// `entry` encoding a command of each of `plans`, from command 0 on.
    fn encoding(
        &self,
        b: &mut Bench<'_>,
        entry: &str,
        plans: &[Plan],
    ) -> Result<RenderWork, Abort> {
        let words: Vec<u32> = plans.iter().flat_map(|&[x, y, z]| [x, y, z, 0]).collect();
        let plan = b.words(&words)?;
        Ok(RenderWork::Dispatch(Dispatch {
            pipeline: b.kernel(FIXTURE, entry)?,
            buffers: vec![(self.argument, 0), (plan, 0), (self.out, 0)],
            textures: Vec::new(),
            grid: [plans.len() as u32, 1, 1],
            threads: [1, 1, 1],
        }))
    }

    /// The execution of every command under `entry`.
    fn executing(&self, b: &mut Bench<'_>, entry: &str) -> Result<RenderWork, Abort> {
        Ok(RenderWork::InheritedComputeCommands {
            pipeline: b.kernel_for_commands(FIXTURE, entry)?,
            buffers: vec![(self.out, 0)],
            commands: self.commands,
            first: 0,
            count: u64::from(self.count),
        })
    }

    /// The same through an encoder that makes the commands' words resident and binds nothing, for the
    /// commands take no buffer of it.
    fn executing_resident(&self, b: &mut Bench<'_>, entry: &str) -> Result<RenderWork, Abort> {
        Ok(RenderWork::Compute {
            dispatching: Dispatching::Serial,
            steps: vec![
                ComputeStep::Pipeline(b.kernel_for_commands(FIXTURE, entry)?),
                ComputeStep::UseResource {
                    resource: PassResource::Buffer(self.out),
                    usage: USAGE_READ | USAGE_WRITE,
                },
                ComputeStep::ExecuteCommands {
                    commands: self.commands,
                    first: 0,
                    count: u64::from(self.count),
                },
            ],
        })
    }

    /// Shows each command's words.
    fn shown(&self, b: &mut Bench<'_>) -> Result<(), Abort> {
        let words = b.read(self.out, (4 * WORDS * self.count) as usize)?;
        b.shows("words", words, Element::U32, WORDS);
        Ok(())
    }
}

/// Three sizes in both forms, with partial threadgroups, a second row and a reset.
const PLANS: [Plan; 6] = [
    [3, 0, GROUPS],
    [13, 1, THREADS],
    [9, 0, THREADS],
    [5, 0, RESET],
    [7, 2, GROUPS],
    [2, 1, GROUPS],
];

fn sized(b: &mut Bench<'_>) {
    b.row("three", |b| {
        let held = held(b, 6, None)?;
        let encoding = held.encoding(b, "isd_encode", &PLANS)?;
        let executing = held.executing(b, "isd_sizes")?;
        b.render(&[encoding, executing])?;
        held.shown(b)
    });
    b.row("three-of-an-earlier-command-buffer", |b| {
        let held = held(b, 6, None)?;
        let encoding = held.encoding(b, "isd_encode", &PLANS)?;
        b.render(&[encoding])?;
        let executing = held.executing(b, "isd_sizes")?;
        b.render(&[executing])?;
        held.shown(b)
    });
    b.row("encoded-again", |b| {
        let held = held(b, 4, None)?;
        // The second execution's rows are the shorter, so the first's last words stay.
        let first = held.encoding(b, "isd_encode_one", &[[24, 0, THREADS]; 4])?;
        let again = held.encoding(b, "isd_encode", &PLANS[..4])?;
        let one = held.executing(b, "isd_sizes")?;
        let two = held.executing(b, "isd_sizes")?;
        b.render(&[first, one, again, two])?;
        held.shown(b)
    });
    b.row("beside-the-hosts", |b| {
        let held = held(b, 4, Some((3, [4, 5])))?;
        let encoding = held.encoding(b, "isd_encode", &PLANS[..3])?;
        let executing = held.executing(b, "isd_sizes")?;
        b.render(&[encoding, executing])?;
        held.shown(b)
    });
    b.row("eight", |b| {
        let plans: Vec<Plan> = (0..8).map(|choice| [2, choice, GROUPS]).collect();
        let held = held(b, 8, None)?;
        let encoding = held.encoding(b, "isd_encode_many", &plans)?;
        let executing = held.executing(b, "isd_sizes")?;
        b.render(&[encoding, executing])?;
        held.shown(b)
    });
}

fn given(b: &mut Bench<'_>) {
    let rows: [(&str, &str, &str, &[Plan]); 5] = [
        (
            "memory",
            "isd_encode_memory",
            "isd_count",
            &[[3, 0, GROUPS], [6, 1, THREADS]],
        ),
        (
            "barriers",
            "isd_encode_ordered",
            "isd_step",
            &[[4, 0, THREADS]; 6],
        ),
        (
            "no-barriers",
            "isd_encode_one",
            "isd_step",
            &[[4, 0, THREADS]; 6],
        ),
        (
            "read-sizes-of-no-matter",
            "isd_encode_read",
            "isd_step",
            &[[3, 5, GROUPS], [1, 3, GROUPS]],
        ),
        (
            "read-sizes",
            "isd_encode_read",
            "isd_sizes",
            &[[3, 5, GROUPS], [7, 3, THREADS]],
        ),
    ];
    for (name, encode, entry, plans) in rows {
        b.row(name, |b| {
            let held = held(b, plans.len() as u32, None)?;
            let encoding = held.encoding(b, encode, plans)?;
            let executing = held.executing(b, entry)?;
            b.render(&[encoding, executing])?;
            held.shown(b)
        });
    }
}

/// Turns of the two queues over one buffer's commands: in each a kernel encodes them at sizes no turn
/// before named and an execution runs them, behind the turn before by the event alone. Each turn is
/// committed as soon as it is encoded, and executes a hundred times over, so the one before still
/// runs as the next is encoded.
fn behind(b: &mut Bench<'_>) {
    const TURNS: [(&str, [Plan; 4]); 3] = [
        ("isd_encode_one", [[24, 0, THREADS]; 4]),
        ("isd_encode", [PLANS[0], PLANS[1], PLANS[2], PLANS[4]]),
        (
            "isd_encode_many",
            [
                [2, 0, GROUPS],
                [1, 3, GROUPS],
                [1, 2, GROUPS],
                [2, 1, GROUPS],
            ],
        ),
    ];
    for (name, turns) in [("two-turns", 2), ("three-turns", 3)] {
        b.row(name, |b| {
            let held = held(b, 4, None)?;
            let mut queued = Vec::new();
            for (turn, (entry, plans)) in (1..).zip(&TURNS[..turns]) {
                let mut work = Vec::new();
                if turn > 1 {
                    work.push(RenderWork::WaitForEvent(turn - 1));
                }
                work.push(held.encoding(b, entry, plans)?);
                let executing = held.executing_resident(b, "isd_sizes")?;
                work.extend(vec![executing; 100]);
                work.push(RenderWork::SignalEvent(turn));
                queued.push(Queued {
                    other: turn % 2 == 0,
                    work,
                });
            }
            b.render_as_encoded(&queued)?;
            held.shown(b)
        });
    }
}

/// Four commands a thread each, whose buffers alternate unevenly: the grid's width, the buffer the
/// command goes into, and the turns [`chosen`]'s loop takes.
const INTO: [Plan; 4] = [[5, 1, 2], [3, 0, 1], [8, 0, 2], [6, 1, 1]];

/// Two command buffers one argument buffer names, twice each, and a kernel that encodes a command
/// of [`INTO`] a thread into one of them; then one of the two runs.
fn chosen(b: &mut Bench<'_>) {
    for (name, entry) in [
        ("by-a-condition", "icc_chosen"),
        ("by-an-index", "icc_indexed"),
        ("from-an-array-of-its-own", "icc_kept"),
        ("exchanged-in-a-loop", "icc_swapped"),
        ("by-its-size", "icc_sized"),
    ] {
        for (which, run) in [("first", 0), ("second", 1)] {
            b.row(&format!("{name}/{which}"), |b| {
                let count = INTO.len() as u32;
                let two = [held(b, count, None)?, held(b, count, None)?];
                let slots = [0, 1, 0, 1].map(|of: usize| ArgumentSlot::Commands(two[of].commands));
                let argument = b.arguments(&slots)?;
                let words: Vec<u32> = INTO.iter().flat_map(|&[x, y, z]| [x, y, z, 0]).collect();
                let plan = b.words(&words)?;
                let ran = &two[run];
                let encoding = RenderWork::Dispatch(Dispatch {
                    pipeline: b.kernel(CHOICES, entry)?,
                    buffers: vec![(argument, 0), (plan, 0), (ran.out, 0)],
                    textures: Vec::new(),
                    grid: [count, 1, 1],
                    threads: [1, 1, 1],
                });
                let executing = RenderWork::InheritedComputeCommands {
                    pipeline: b.kernel_for_commands(CHOICES, "icc_marks")?,
                    buffers: vec![(ran.out, 0)],
                    commands: ran.commands,
                    first: 0,
                    count: u64::from(count),
                };
                b.render(&[encoding, executing])?;
                ran.shown(b)
            });
        }
    }
}

/// The commands of [`read`]'s buffers, and the words each binds.
const GIVEN_STATES: u32 = 8;
const READ_WORDS: u32 = 64;

/// The plans of `read_dispatches`' seven commands: the sixth's and the seventh's threadgroup size,
/// and each one's threadgroups, the seventh's threads.
fn plans(sixth: [u32; 3], seventh: [u32; 3]) -> [[u32; 4]; 7] {
    let of = |[x, y, z]: [u32; 3], count| [x, y, z, count];
    [
        of([0; 3], 2),
        of([0; 3], 3),
        of([0; 3], 1),
        of([0; 3], 4),
        of([0; 3], 2),
        of(sixth, 3),
        of(seventh, 13),
    ]
}

/// Commands of states a kernel gives them, the argument buffer that names both, and what they write.
struct Stated {
    commands: Handle,
    argument: Handle,
    out: Handle,
}

/// [`GIVEN_STATES`] commands to be of the states of `kernels`, and words, all 0 but each command's
/// last, which holds its one of `last`.
fn stated(b: &mut Bench<'_>, kernels: [&str; 2], last: &[u32]) -> Result<Stated, Abort> {
    let mut words = vec![0; (READ_WORDS * GIVEN_STATES) as usize];
    for (own, &last) in words.chunks_mut(READ_WORDS as usize).zip(last) {
        own[READ_WORDS as usize - 1] = last;
    }
    let out = b.words(&words)?;
    let descriptor = IcbDescriptor {
        command_types: IndirectCommandType::CONCURRENT_DISPATCH
            | IndirectCommandType::CONCURRENT_DISPATCH_THREADS,
        max_kernel_buffer_bind_count: 1,
        max_kernel_threadgroup_memory_bind_count: 2,
        ..IcbDescriptor::new()
    };
    let blank: Vec<EncodedCommand> = (0..GIVEN_STATES)
        .map(|_| EncodedCommand::Compute(Vec::new()))
        .collect();
    let commands = b.commands(&descriptor, &blank)?;
    let mut held = vec![ArgumentSlot::Commands(commands)];
    for kernel in kernels {
        held.push(ArgumentSlot::ComputePipeline(
            b.kernel_for_commands(READS, kernel)?,
        ));
    }
    let argument = b.arguments(&held)?;
    Ok(Stated {
        commands,
        argument,
        out,
    })
}

impl Stated {
    /// `entry` encoding commands of `plans`.
    fn encoding(
        &self,
        b: &mut Bench<'_>,
        entry: &str,
        plans: &[[u32; 4]],
    ) -> Result<RenderWork, Abort> {
        let plan = b.words(&plans.concat())?;
        // The kernel's own buffers alone: Metal's validation layer says so of any other.
        let mut buffers = vec![(self.argument, 0), (plan, 0)];
        if entry != "rdd_encode_again" {
            buffers.push((self.out, 0));
        }
        if entry == "rdd_encode_memory" {
            buffers.push((b.words(&[plans.len() as u32])?, 0));
        }
        Ok(RenderWork::Dispatch(Dispatch {
            pipeline: b.kernel(READS, entry)?,
            buffers,
            textures: Vec::new(),
            grid: [1, 1, 1],
            threads: [1, 1, 1],
        }))
    }

    /// The execution of commands 0 to `count`.
    fn executing(&self, count: u64) -> RenderWork {
        RenderWork::ComputeCommands {
            commands: self.commands,
            first: 0,
            count,
            used: vec![(self.out, true)],
        }
    }

    fn shown(&self, b: &mut Bench<'_>) -> Result<(), Abort> {
        let words = b.read(self.out, (4 * READ_WORDS * GIVEN_STATES) as usize)?;
        b.shows("words", words, Element::U32, READ_WORDS);
        Ok(())
    }
}

fn read(b: &mut Bench<'_>) {
    const SIZES: [&str; 2] = ["rdd_sizes", "rdd_turned"];
    let apart = plans([6, 1, 1], [5, 1, 1]);
    for (name, entry, states, plans) in [
        ("beside-named-ones", "rdd_encode", SIZES, apart),
        (
            "that-are-named-ones",
            "rdd_encode",
            SIZES,
            plans([8, 1, 1], [4, 2, 1]),
        ),
        (
            "of-three-sides",
            "rdd_encode",
            SIZES,
            plans([3, 5, 2], [3, 1, 4]),
        ),
        (
            "in-order",
            "rdd_encode_ordered",
            ["rdd_step", "rdd_leap"],
            apart,
        ),
    ] {
        b.row(name, |b| {
            let held = stated(b, states, &[])?;
            let encoding = held.encoding(b, entry, &plans)?;
            b.render(&[encoding, held.executing(7)])?;
            held.shown(b)
        });
    }
    b.row("of-an-earlier-command-buffer", |b| {
        let held = stated(b, SIZES, &[])?;
        let encoding = held.encoding(b, "rdd_encode", &apart)?;
        b.render(&[encoding])?;
        b.render(&[held.executing(7)])?;
        held.shown(b)
    });
    b.row("encoded-again", |b| {
        let held = stated(b, SIZES, &[])?;
        // The second execution's row of the sixth command is the shorter, so the first's last words
        // stay.
        let encoding = held.encoding(b, "rdd_encode", &apart)?;
        let again = held.encoding(b, "rdd_encode_again", &plans([5, 2, 1], [1, 1, 1]))?;
        b.render(&[encoding, held.executing(7), again, held.executing(7)])?;
        held.shown(b)
    });
    b.row("of-a-range-a-buffer-holds", |b| {
        let held = stated(b, SIZES, &[])?;
        let encoding = held.encoding(b, "rdd_encode", &apart)?;
        let range = b.words(&[3, 3])?;
        let executing = RenderWork::ComputeCommandsOfRange {
            commands: held.commands,
            range,
            offset: 0,
            used: vec![(held.out, true)],
        };
        b.render(&[encoding, executing])?;
        held.shown(b)
    });
    b.row("beside-textures-that-share-bytes", |b| {
        // Nothing uses either.
        let heap = b.heap(&HeapSpec::placement(1 << 20, Storage::Private))?;
        for _ in 0..2 {
            b.target(&TargetSpec::read(PixelFormat::RGBA8Unorm, [64, 64]).placed(heap, 0))?;
        }
        let held = stated(b, SIZES, &[])?;
        let encoding = held.encoding(b, "rdd_encode", &apart)?;
        b.render(&[encoding, held.executing(7)])?;
        held.shown(b)
    });
    b.row("with-the-encoder-s-buffers", |b| {
        let out = b.zeroed((4 * READ_WORDS) as usize)?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::CONCURRENT_DISPATCH,
            inherit_pipeline_state: true,
            inherit_buffers: true,
            ..IcbDescriptor::new()
        };
        let commands = b.commands(&descriptor, &[EncodedCommand::Compute(Vec::new())])?;
        // The whole of the kernel's structure, of whose states it reads none: Metal's validation layer
        // stops at a buffer shorter than its argument.
        let state = b.kernel_for_commands(READS, "rdd_sizes")?;
        let argument = b.arguments(&[
            ArgumentSlot::Commands(commands),
            ArgumentSlot::ComputePipeline(state),
            ArgumentSlot::ComputePipeline(state),
        ])?;
        let plan = b.words(&[6, 1, 1, 3])?;
        let encoding = RenderWork::Dispatch(Dispatch {
            pipeline: b.kernel(READS, "rdd_encode_bare")?,
            buffers: vec![(argument, 0), (plan, 0)],
            textures: Vec::new(),
            grid: [1, 1, 1],
            threads: [1, 1, 1],
        });
        // The encoder's own dispatch, of one thread, writes a word that the command writes again:
        // Metal's validation layer calls a binding that only commands read unused.
        let executing = RenderWork::Compute {
            dispatching: Dispatching::Serial,
            steps: vec![
                ComputeStep::Pipeline(state),
                ComputeStep::Buffer {
                    buffer: out,
                    offset: 0,
                    index: 0,
                },
                ComputeStep::DispatchThreadgroups {
                    groups: [1, 1, 1],
                    threads: [1, 1, 1],
                },
                ComputeStep::ExecuteCommands {
                    commands,
                    first: 0,
                    count: 1,
                },
            ],
        };
        b.render(&[encoding, executing])?;
        let words = b.read(out, (4 * READ_WORDS) as usize)?;
        b.shows("words", words, Element::U32, READ_WORDS);
        Ok(())
    });
    b.row("memory", |b| {
        // Bytes, their index, and the threadgroups.
        let plans = [
            [16, 0, 0, 2],
            [256, 1, 0, 1],
            [64, 0, 0, 3],
            [128, 0, 0, 1],
            [32, 1, 0, 2],
        ];
        let held = stated(
            b,
            ["rdd_fill", "rdd_fill_second"],
            &plans.map(|[bytes, ..]| bytes / 4),
        )?;
        let encoding = held.encoding(b, "rdd_encode_memory", &plans)?;
        b.render(&[encoding, held.executing(plans.len() as u64)])?;
        held.shown(b)
    });
}

//! Indirect commands edited in a chance order between the executions that run them.
//!
//! - `command-edits-drawn-by-lot`: twenty-four rows of two indirect command buffers of eight draws and
//!   ten executions, over several command buffers. Between two executions some commands change: the host
//!   encodes them whole or sets some of what they hold, resets them or a range of them; a kernel does the
//!   same through the buffers' resource IDs, or copies one command over another; a blit resets a range,
//!   copies one to the other buffer or within its own, or optimizes one. Blits also write the words the
//!   functions read, the indices the commands draw by and the range an execution takes from a buffer. An
//!   execution runs some commands of a buffer, often ones that ran before, in an encoder of its own or
//!   behind the last one's. The commands of a row bring pipelines and buffers of their own or inherit one
//!   of the two, or both.
//! - `kernel-command-edits-drawn-by-lot`: sixteen rows of the same with dispatches of threads and of
//!   threadgroups, in serial and in concurrent encoders. Each reads one cell of words and changes another,
//!   and has a barrier where a command it could run beside shares a cell with it; some have one where none
//!   does, and barriers are cleared again.
//!
//! - `command-states-drawn-by-lot` and `kernel-command-states-drawn-by-lot`: sixteen and twelve rows of
//!   both whose commands bring pipelines of their own, which the kernels choose too, by the states'
//!   resource IDs, and which their copies of commands of several take along.
//!
//! An encoder's draws have a row of texels of their own, one for each triangle: what the functions read,
//! the instance, the base and the pipeline of the last draw there, and how many instances drew, which
//! blending adds up. A dispatch makes the words it finds into new ones, so a command that ran too often,
//! not at all or out of order leaves other words.
//!
//! `bindings_by_lot::commands` runs commands that are encoded once.
//!
//! Beside the device, `lot` works out what is left. Where the two part, the row takes edits, executions
//! and command buffers' ends away one at a time while they still do, and shows the fewest a wrong answer
//! needs at `smallest`, which Metal's recording has no place of.
//!
//! # Why this family is safe
//!
//! A command that is executed is encoded whole, with a pipeline and every buffer its functions take, or
//! holds nothing. Everything is waited for before the host changes a command. No function loops, and each
//! reads and writes fixed places of what it is given.

mod lot;
#[cfg(test)]
mod tests;

use super::by_lot::{shrunk, Lot};
use crate::case::{Abort, ArgumentSlot, Handle, STAGE_FRAGMENT, STAGE_VERTEX};
use crate::compute_pass::{
    ComputeStep, Dispatching, PassResource, SCOPE_BUFFERS, USAGE_READ, USAGE_WRITE,
};
use crate::indirect_commands::{
    ComputeCommandStep, EncodedCommand, IcbDescriptor, RenderCommandStep,
};
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec, ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use lot::{
    Calls, Edit, Execution, Piece, Range, Row, Runs, Thread, Turn, ACROSS, CELL, CELLS, COUNTERS,
    PLACES, SLOTS, TEXEL, TURNS,
};
use metal2vulkan::metal::{
    BlendFactor, IndexType, IndirectCommandType, PixelFormat, PrimitiveType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: Indirect command buffers (rendering), from Apple3
        Scene::new("command-edits-drawn-by-lot", draws),
        // Row: Indirect command buffers (compute), from Apple3
        // Row: Indirect command buffer support for memory barriers (compute), from Apple3
        Scene::new("kernel-command-edits-drawn-by-lot", dispatches),
        // Row: Indirect command buffers (rendering), from Apple3
        Scene::new("command-states-drawn-by-lot", draws_of_states),
        // Row: Indirect command buffers (compute), from Apple3
        // Row: Indirect command buffer support for memory barriers (compute), from Apple3
        Scene::new("kernel-command-states-drawn-by-lot", dispatches_of_states),
    ]
}

const FIXTURE: &str = "shader_programs/command_edits_by_lot";
/// The kernel that chooses pipelines too, of draws and of dispatches.
const DRAW_STATES: &str = "shader_programs/command_draw_states_by_lot";
const STATES: &str = "shader_programs/command_states_by_lot";
/// Whether a row's commands inherit the pipeline, and the buffers.
const KINDS: [[bool; 2]; 4] = [[false, false], [true, false], [false, true], [true, true]];
/// Those of a row whose commands bring pipelines a kernel chooses.
const OWN: [[bool; 2]; 2] = [[false, false], [false, true]];
/// The bytes from one place of the words to the next, and of a triangle's indices, one of them unused.
const PLACE: u64 = 256;
const INDICES: u64 = 4;
/// The bytes of a cell, and of what tells a kernel's thread its edit.
const CELL_BYTES: u64 = 4 * CELL as u64;
const EDIT: usize = 16;
/// The targets' formats: of the words read, of the draw's own, and of the count.
const TARGETS: [PixelFormat; 3] = [
    PixelFormat::RGBA32Uint,
    PixelFormat::RGBA32Uint,
    PixelFormat::RGBA8Unorm,
];

/// The pipelines of a row: its commands', and the kernel that edits them.
struct Pipelines {
    run: Vec<Handle>,
    edits: Handle,
}

/// What one run of a row's turns uses, made anew for each.
struct Objects<'a> {
    row: &'a Row,
    pipelines: &'a Pipelines,
    concurrent: bool,
    commands: Vec<Handle>,
    /// The buffer that holds the resource IDs of the commands, and of the pipelines a kernel chooses
    /// from; and the edits of every kernel.
    held: Handle,
    edits: Handle,
    words: Handle,
    /// The indices of 16 bits and of 32.
    indices: [Handle; 2],
    cells: Handle,
    counters: Handle,
    /// The range of each execution, and what a blit writes there.
    ranges: Handle,
    written: Handle,
    targets: Vec<Handle>,
}

/// The first word, and none, of each place of the words.
fn words() -> Vec<u32> {
    let mut all = vec![0; 2 * PLACES * PLACE as usize / 4];
    for (place, words) in all.chunks_mut(PLACE as usize / 4).enumerate() {
        words[0] = lot::word(place);
    }
    all
}

/// The indices of each place, as three corners and a fourth no draw reads.
fn indices(wide: bool) -> Vec<u32> {
    let places = (0..2 * PLACES).map(|place| 3 * lot::indexed(wide, place));
    places
        .flat_map(|first| [first, first + 1, first + 2, 0])
        .collect()
}

/// The words `thread` reads of its edit.
fn edit_words(thread: &Thread) -> [u32; EDIT] {
    let calls = &thread.calls;
    let mut bits = u32::from(thread.copies.is_some()) | u32::from(calls.reset) << 1;
    match calls.waits {
        Some(true) => bits |= 1 << 2,
        Some(false) => bits |= 1 << 3,
        None => {}
    }
    for (slot, place) in calls.places.iter().enumerate() {
        bits |= u32::from(place.is_some()) << (4 + slot);
    }
    bits |= u32::from(calls.pipeline.is_some()) << (4 + SLOTS);
    let (from, from_at) = thread.copies.unwrap_or_default();
    let mut words = [0; EDIT];
    words[..5].copy_from_slice(&[thread.at.0 as u32, thread.at.1, bits, from as u32, from_at]);
    for (word, place) in words[5..5 + SLOTS].iter_mut().zip(calls.places) {
        *word = place.unwrap_or(0) as u32;
    }
    let run = match calls.runs {
        None => [0; 5],
        Some(Runs::Draw {
            strip,
            wide,
            first,
            moved,
            instances,
            base,
        }) => {
            let (form, first) = match wide {
                None => (1 + u32::from(strip), 3 * first),
                Some(wide) => (3 + u32::from(wide), INDICES as u32 * first),
            };
            [form, first, instances, base, 3 * moved]
        }
        Some(Runs::Dispatch {
            groups,
            count,
            size,
        }) => [2 - u32::from(groups), count, size, 0, 0],
    };
    words[9..14].copy_from_slice(&run);
    words[14] = calls.pipeline.unwrap_or(0) as u32;
    words
}

/// The blit that copies `length` bytes at `from` over those at `to` of the same buffer.
fn copied(buffer: Handle, from: u64, to: u64, length: u64) -> RenderWork {
    RenderWork::CopyBuffer {
        from: buffer,
        from_offset: from,
        into: buffer,
        into_offset: to,
        length,
    }
}

impl<'a> Objects<'a> {
    fn new(
        b: &mut Bench<'_>,
        row: &'a Row,
        pipelines: &'a Pipelines,
        concurrent: bool,
        turns: &[Turn],
    ) -> Result<Objects<'a>, Abort> {
        let sets = turns.iter().flat_map(|turn| &turn.sets);
        let threads = sets.flat_map(|edit| match edit {
            Edit::Kernel(threads) => &threads[..],
            _ => &[],
        });
        let mut edits: Vec<u32> = threads.flat_map(edit_words).collect();
        edits.resize(edits.len().max(EDIT), 0);
        let narrow = indices(false).into_iter();
        let narrow: Vec<u8> = narrow
            .flat_map(|index| (index as u16).to_le_bytes())
            .collect();
        let (mut ranges, mut written) = ([0; 2 * TURNS as usize], [0; 2 * TURNS as usize]);
        for turn in turns {
            let Some(execution) = turn.drawn else {
                continue;
            };
            let at = 2 * turn.at as usize;
            // A side that reads the range before it is written runs nothing.
            let into = match execution.range {
                Range::Written => &mut written,
                _ => &mut ranges,
            };
            into[at..at + 2].copy_from_slice(&[execution.first.1, execution.count]);
        }
        let cells = (0..CELLS).flat_map(|cell| (0..CELL).map(move |at| lot::cell(cell, at)));
        let cells: Vec<u32> = cells.collect();
        let mut targets = Vec::new();
        if row.draws {
            for format in TARGETS {
                targets.push(b.target(&TargetSpec::plain(format, [ACROSS as u32, TURNS]))?);
            }
        }
        let mut objects = Objects {
            row,
            pipelines,
            concurrent,
            commands: Vec::new(),
            held: Handle(0),
            edits: b.words(&edits)?,
            words: b.words(&words())?,
            indices: [b.buffer(&narrow)?, b.words(&indices(true))?],
            cells: b.words(&cells)?,
            counters: b.zeroed(4 * COUNTERS)?,
            ranges: b.words(&ranges)?,
            written: b.words(&written)?,
            targets,
        };
        let slots = SLOTS as u32;
        let descriptor = IcbDescriptor {
            command_types: match row.draws {
                true => IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED,
                false => {
                    IndirectCommandType::CONCURRENT_DISPATCH
                        | IndirectCommandType::CONCURRENT_DISPATCH_THREADS
                }
            },
            inherit_pipeline_state: row.inherits[0],
            inherit_buffers: row.inherits[1],
            max_vertex_buffer_bind_count: slots / 2,
            max_fragment_buffer_bind_count: slots / 2,
            max_kernel_buffer_bind_count: slots,
            ..IcbDescriptor::new()
        };
        for encoded in &row.encoded {
            let encoded: Vec<_> = encoded.iter().map(|calls| objects.encoded(calls)).collect();
            objects.commands.push(b.commands(&descriptor, &encoded)?);
        }
        let commands = objects.commands.iter();
        let mut held: Vec<_> = commands
            .map(|&commands| ArgumentSlot::Commands(commands))
            .collect();
        if row.sets {
            held.extend(pipelines.run.iter().map(|&state| match row.draws {
                true => ArgumentSlot::RenderPipeline(state),
                false => ArgumentSlot::ComputePipeline(state),
            }));
        }
        objects.held = b.arguments(&held)?;
        Ok(objects)
    }

    /// The buffer of a kernel's slot and the byte its `place` begins at.
    fn kernel_buffer(&self, slot: usize, place: usize) -> (Handle, u64) {
        let place = place as u64;
        match slot {
            0 => (self.words, PLACE * place),
            1 | 2 => (self.cells, CELL_BYTES * place),
            _ => (self.counters, 4 * place),
        }
    }

    /// `calls` as the host makes them.
    fn encoded(&self, calls: &Calls) -> EncodedCommand {
        let places = calls.places.iter().enumerate();
        let places = places.filter_map(|(slot, place)| Some((slot, (*place)?)));
        let pipeline = calls.pipeline.map(|at| self.pipelines.run[at]);
        if self.row.draws {
            let mut steps = Vec::new();
            steps.extend(calls.reset.then_some(RenderCommandStep::Reset));
            steps.extend(pipeline.map(RenderCommandStep::Pipeline));
            steps.extend(places.map(|(slot, place)| {
                let (buffer, offset) = (self.words, PLACE * place as u64);
                let index = slot as u32 % 2;
                match slot / 2 {
                    0 => RenderCommandStep::VertexBuffer {
                        buffer,
                        offset,
                        index,
                    },
                    _ => RenderCommandStep::FragmentBuffer {
                        buffer,
                        offset,
                        index,
                    },
                }
            }));
            steps.extend(calls.runs.map(|runs| self.draw(runs)));
            return EncodedCommand::Render(steps);
        }
        let mut steps = Vec::new();
        steps.extend(calls.reset.then_some(ComputeCommandStep::Reset));
        steps.extend(pipeline.map(ComputeCommandStep::Pipeline));
        steps.extend(places.map(|(slot, place)| {
            let (buffer, offset) = self.kernel_buffer(slot, place);
            ComputeCommandStep::KernelBuffer {
                buffer,
                offset,
                index: slot as u32,
            }
        }));
        if let Some(Runs::Dispatch {
            groups,
            count,
            size,
        }) = calls.runs
        {
            let (count, size) = ([count, 1, 1], [size, 1, 1]);
            steps.push(match groups {
                true => ComputeCommandStep::DispatchThreadgroups {
                    groups: count,
                    threads: size,
                },
                false => ComputeCommandStep::DispatchThreads {
                    threads: count,
                    per_group: size,
                },
            });
        }
        steps.extend(calls.waits.map(|waits| match waits {
            true => ComputeCommandStep::Barrier,
            false => ComputeCommandStep::ClearBarrier,
        }));
        EncodedCommand::Compute(steps)
    }

    fn draw(&self, runs: Runs) -> RenderCommandStep {
        let Runs::Draw {
            strip,
            wide,
            first,
            moved,
            instances,
            base,
        } = runs
        else {
            unreachable!("a row of draws has no dispatch");
        };
        let primitive = match strip {
            true => PrimitiveType::TriangleStrip,
            false => PrimitiveType::Triangle,
        };
        match wide {
            None => RenderCommandStep::Draw {
                primitive,
                first: 3 * first,
                count: 3,
                instances,
                base_instance: base,
            },
            Some(wide) => RenderCommandStep::DrawIndexed {
                primitive,
                count: 3,
                index_type: if wide {
                    IndexType::UInt32
                } else {
                    IndexType::UInt16
                },
                indices: self.indices[usize::from(wide)],
                offset: self.index_bytes(wide) * u64::from(first),
                instances,
                base_vertex: 3 * moved as i32,
                base_instance: base,
            },
        }
    }

    /// The bytes of a place of the indices.
    fn index_bytes(&self, wide: bool) -> u64 {
        INDICES * if wide { 4 } else { 2 }
    }

    /// The blit or the dispatch that is `edit`. `threads` counts the edits of the kernels before it.
    fn edited(&self, edit: &Edit, threads: &mut usize) -> RenderWork {
        match *edit {
            Edit::HostResets { .. } | Edit::Host { .. } => {
                unreachable!("the host's edits are ahead of the command buffer")
            }
            Edit::Kernel(ref all) => {
                let mut buffers = vec![
                    (self.held, 0),
                    (self.edits, (4 * EDIT * *threads) as u64),
                    (self.words, 0),
                ];
                buffers.extend(match self.row.draws {
                    true => vec![(self.words, 0), (self.indices[0], 0), (self.indices[1], 0)],
                    false => vec![(self.cells, 0), (self.counters, 0)],
                });
                *threads += all.len();
                RenderWork::Dispatch(Dispatch {
                    pipeline: self.pipelines.edits,
                    buffers,
                    textures: Vec::new(),
                    grid: [all.len() as u32, 1, 1],
                    threads: [1; 3],
                })
            }
            Edit::Resets { first, count } => RenderWork::ResetCommands {
                commands: self.commands[first.0],
                first: first.1.into(),
                count: count.into(),
            },
            Edit::Copies { from, count, into } => RenderWork::CopyCommands {
                from: self.commands[from.0],
                first: from.1.into(),
                count: count.into(),
                into: self.commands[into.0],
                into_index: into.1.into(),
            },
            Edit::Optimizes { first, count } => RenderWork::OptimizeCommands {
                commands: self.commands[first.0],
                first: first.1.into(),
                count: count.into(),
            },
            Edit::Word { place, from } => {
                let [from, to] = [from, place].map(|place| PLACE * place as u64);
                copied(self.words, from, to, 4)
            }
            Edit::Indices { wide, place, from } => {
                let bytes = self.index_bytes(wide);
                let [from, to] = [from, place].map(|place| bytes * place as u64);
                copied(self.indices[usize::from(wide)], from, to, bytes)
            }
        }
    }

    /// The pass whose first execution is the row's `at`, and the first that draws where it `clears`.
    fn pass(&self, executions: &[(u32, &Execution)], clears: bool) -> RenderWork {
        let mut steps = vec![RenderStep::Viewport(ViewportRect::new(
            [0.0, executions[0].0.into()],
            [ACROSS as f64, 1.0],
        ))];
        let used = [self.words].into_iter().chain(self.indices);
        steps.extend(used.map(|buffer| RenderStep::UseBuffer {
            buffer,
            write: false,
            stages: STAGE_VERTEX | STAGE_FRAGMENT,
        }));
        for &(at, execution) in executions {
            if self.row.inherits[0] {
                let pipeline = self.pipelines.run[execution.pipeline];
                steps.push(RenderStep::Pipeline(pipeline));
            }
            if self.row.inherits[1] {
                let places = execution.places;
                let [v0, v1, f0, f1] = places.map(|place| (self.words, PLACE * place as u64));
                steps.push(RenderStep::VertexBuffers {
                    buffers: vec![v0, v1],
                    first: 0,
                });
                steps.push(RenderStep::FragmentBuffers {
                    buffers: vec![f0, f1],
                    first: 0,
                });
            }
            let commands = self.commands[execution.first.0];
            steps.push(match execution.range {
                Range::Called => RenderStep::ExecuteCommands {
                    commands,
                    first: execution.first.1.into(),
                    count: execution.count.into(),
                },
                _ => RenderStep::ExecuteCommandsOfRange {
                    commands,
                    range: self.ranges,
                    offset: (8 * at).into(),
                },
            });
        }
        let colors = self.targets.iter().map(|&target| match clears {
            true => PassColor::cleared(target, [0.0; 4]),
            false => PassColor::loaded(target),
        });
        RenderWork::Pass(RenderPass::clearing(colors.collect()).drawing(steps))
    }

    fn encoder(&self, executions: &[(u32, &Execution)]) -> RenderWork {
        let used = [
            (self.words, USAGE_READ),
            (self.cells, USAGE_READ | USAGE_WRITE),
            (self.counters, USAGE_READ | USAGE_WRITE),
        ];
        let mut steps: Vec<_> = (used.into_iter())
            .map(|(buffer, usage)| ComputeStep::UseResource {
                resource: PassResource::Buffer(buffer),
                usage,
            })
            .collect();
        for &(at, execution) in executions {
            if self.row.inherits[0] {
                let pipeline = self.pipelines.run[execution.pipeline];
                steps.push(ComputeStep::Pipeline(pipeline));
            }
            if self.row.inherits[1] {
                let places = execution.places.iter().enumerate();
                let buffers = places.map(|(slot, &place)| self.kernel_buffer(slot, place));
                steps.push(ComputeStep::Buffers {
                    first: 0,
                    buffers: buffers.collect(),
                });
            }
            if self.concurrent {
                steps.push(ComputeStep::BarrierScope {
                    scope: SCOPE_BUFFERS,
                });
            }
            let commands = self.commands[execution.first.0];
            steps.push(match execution.range {
                Range::Called => ComputeStep::ExecuteCommands {
                    commands,
                    first: execution.first.1.into(),
                    count: execution.count.into(),
                },
                _ => ComputeStep::ExecuteCommandsOfRange {
                    commands,
                    range: self.ranges,
                    offset: (8 * at).into(),
                },
            });
        }
        RenderWork::Compute {
            dispatching: match self.concurrent {
                true => Dispatching::Concurrent,
                false => Dispatching::Serial,
            },
            steps,
        }
    }

    /// Runs `turns`, a command buffer for each of their beginnings, and reads what they left as
    /// [`Row::answers`] gives it.
    fn ran(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Vec<Vec<u32>>, Abort> {
        let (mut threads, mut passes) = (0, 0);
        for turns in turns.chunk_by(|_, next| !next.begins) {
            let (host, pieces) = lot::pieces(self.row.draws, turns);
            let mut work = Vec::new();
            for edit in host {
                match edit {
                    Edit::HostResets { first, count } => {
                        b.reset_commands(self.commands[first.0], first.1, *count)?;
                    }
                    Edit::Host { at, calls } => work.push(RenderWork::EncodeCommand {
                        commands: self.commands[at.0],
                        at: at.1.into(),
                        command: self.encoded(calls),
                    }),
                    _ => unreachable!("the others are the command buffer's"),
                }
            }
            for piece in pieces {
                work.push(match piece {
                    Piece::Edit(edit) => self.edited(edit, &mut threads),
                    Piece::Range(at) => RenderWork::CopyBuffer {
                        from: self.written,
                        from_offset: (8 * at).into(),
                        into: self.ranges,
                        into_offset: (8 * at).into(),
                        length: 8,
                    },
                    Piece::Encoder(executions) if self.row.draws => {
                        passes += 1;
                        self.pass(&executions, passes == 1)
                    }
                    Piece::Encoder(executions) => self.encoder(&executions),
                });
            }
            b.render(&work)?;
        }
        if !self.row.draws {
            let cells = b.read(self.cells, 4 * CELL * CELLS)?;
            let counters = b.read(self.counters, 4 * COUNTERS)?;
            let mut all: Vec<_> = cells.chunks(4 * CELL).map(whole_words).collect();
            all.push(whole_words(&counters));
            return Ok(all);
        }
        let size = [ACROSS as u32, TURNS];
        let read = b.texels(self.targets[0], size, Element::U32, 4)?;
        let names = b.texels(self.targets[1], size, Element::U32, 4)?;
        let drawn = b.texels(self.targets[2], size, Element::U8, 4)?;
        let texels = read.chunks(16).zip(names.chunks(16)).zip(drawn.chunks(4));
        let texels = texels.map(|((read, names), drawn)| {
            let mut words = whole_words(read);
            words.extend(whole_words(names));
            words.push(drawn[0].into());
            words
        });
        Ok(texels.collect())
    }
}

fn whole_words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|word| u32::from_le_bytes(*word)).collect()
}

fn hex(words: &[u32]) -> String {
    let words: Vec<_> = words.iter().map(|word| format!("{word:x}")).collect();
    words.join(" ")
}

/// Runs the row and shows what it left, with what a wrong answer needs.
fn shows(
    b: &mut Bench<'_>,
    row: &Row,
    pipelines: &Pipelines,
    concurrent: bool,
) -> Result<(), Abort> {
    let ran = |b: &mut Bench<'_>, turns: &[Turn]| {
        Objects::new(b, row, pipelines, concurrent, turns)?.ran(b, turns)
    };
    let left = ran(b, &row.turns)?;
    if row.draws {
        for (at, texels) in left.chunks(ACROSS).enumerate() {
            let drawn = texels.iter().filter(|texel| texel[TEXEL - 1] != 0);
            let lines = drawn.map(|texel| hex(texel)).collect();
            b.shows_value(&format!("turn-{at}"), Value::Lines(lines));
        }
    } else {
        let lines = left.iter().map(|words| hex(words)).collect();
        b.shows_value("cells", Value::Lines(lines));
    }
    let wrong =
        |left: &[Vec<u32>], turns: &[Turn]| row.answers(turns).is_some_and(|right| right != left);
    if let Some(parted) = b.parted(&left, || row.answers(&row.turns)) {
        let sound = |turns: &[Turn]| {
            turns.iter().any(|turn| turn.drawn.is_some()) && row.answers(turns).is_some()
        };
        let smallest = shrunk(parted, row.turns.clone(), sound, |fewer| {
            Ok(wrong(&ran(b, fewer)?, fewer))
        })?;
        let left = ran(b, &smallest)?;
        let right = row.answers(&smallest).expect("it is sound");
        b.shows_value(
            "smallest",
            Value::Lines(lines(row, &smallest, &left, &right)),
        );
    }
    Ok(())
}

fn lines(row: &Row, turns: &[Turn], left: &[Vec<u32>], right: &[Vec<u32>]) -> Vec<String> {
    let mut lines = vec![format!(
        "inherits {:?}, a kernel copies: {}, sets pipelines: {}",
        row.inherits, row.copies, row.sets
    )];
    for turn in turns {
        if turn.begins {
            lines.push("a command buffer".to_owned());
        }
        lines.extend(turn.sets.iter().map(|edit| format!("{edit:?}")));
        if let Some(execution) = turn.drawn {
            lines.push(format!("{}: {execution:?}", turn.at));
            let (of, first) = execution.first;
            for at in first..first + execution.count {
                let encoded = &row.encoded[of][at as usize];
                lines.push(format!("  {at} was encoded as {encoded:?}"));
            }
        }
    }
    for (at, (left, right)) in left.iter().zip(right).enumerate() {
        if left != right {
            lines.push(format!("{at}: {}", hex(left)));
            lines.push(format!("  for {}", hex(right)));
        }
    }
    lines
}

fn draws(b: &mut Bench<'_>) {
    for at in 0..24 {
        let row = Row::new(&mut Lot::of_row(at), true, KINDS[at as usize % 4], false);
        drawn(b, at, &row);
    }
}

fn draws_of_states(b: &mut Bench<'_>) {
    for at in 0..16 {
        let row = Row::new(&mut Lot::of_row(128 + at), true, OWN[at as usize % 2], true);
        drawn(b, at, &row);
    }
}

fn drawn(b: &mut Bench<'_>, at: u32, row: &Row) {
    b.lone_row(&format!("edits-{at}"), |b| {
        let one = BlendFactor::One;
        let colors = [
            Some(ColorState::new(TARGETS[0])),
            Some(ColorState::new(TARGETS[1])),
            Some(ColorState::new(TARGETS[2]).blended(Blend::added(one, one))),
        ];
        let mut run = Vec::new();
        for pipeline in 0..row.pipelines() {
            let [vertex, fragment] = lot::functions(pipeline);
            let vertex = format!("ce_vertex_{vertex}");
            let fragment = format!("ce_fragment_{fragment}");
            let spec = RenderPipelineSpec::new(&vertex, &fragment, &colors);
            run.push(b.pipeline(FIXTURE, &spec.for_indirect_commands())?);
        }
        let (fixture, edits) = match (row.sets, row.copies) {
            (true, _) => (DRAW_STATES, "cs_edit_draws"),
            (_, true) => (FIXTURE, "ce_edit_and_copy_draws"),
            (_, false) => (FIXTURE, "ce_edit_draws"),
        };
        let edits = b.kernel(fixture, edits)?;
        shows(b, row, &Pipelines { run, edits }, false)
    });
}

fn dispatches(b: &mut Bench<'_>) {
    for at in 0..16 {
        let row = Row::new(
            &mut Lot::of_row(64 + at),
            false,
            KINDS[at as usize % 4],
            false,
        );
        dispatched(b, at, &row);
    }
}

fn dispatches_of_states(b: &mut Bench<'_>) {
    for at in 0..12 {
        let row = Row::new(
            &mut Lot::of_row(192 + at),
            false,
            OWN[at as usize % 2],
            true,
        );
        dispatched(b, at, &row);
    }
}

fn dispatched(b: &mut Bench<'_>, at: u32, row: &Row) {
    b.lone_row(&format!("edits-{at}"), |b| {
        let mut run = Vec::new();
        for pipeline in 0..row.pipelines() {
            let name = format!("ce_kernel_{}", pipeline + 1);
            run.push(b.kernel_for_commands(FIXTURE, &name)?);
        }
        let (fixture, edits) = match (row.sets, row.copies) {
            (true, _) => (STATES, "cs_edit_dispatches"),
            (_, true) => (FIXTURE, "ce_edit_and_copy_dispatches"),
            (_, false) => (FIXTURE, "ce_edit_dispatches"),
        };
        let edits = b.kernel(fixture, edits)?;
        shows(b, row, &Pipelines { run, edits }, at / 4 % 2 == 1)
    });
}

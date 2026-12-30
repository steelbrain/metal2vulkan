//! Indirect commands drawn by lot, between the encoder's own draws and dispatches.
//!
//! - `commands-drawn-by-lot`: twenty-four rows of four indirect command buffers of eight commands and
//!   twelve plain draws. The four are of each kind: their commands bring a pipeline and buffers of their
//!   own, inherit one of the two, or both. A command draws a triangle from vertices in a row or by
//!   indices, of one to three instances from a base; some are encoded twice, with a reset between, and
//!   some never. A buffer may be a copy a blit made of the one the host encoded, and optimized. Each is
//!   executed in parts, by a range the call states or one a buffer holds, in a chance order with the
//!   plain draws, and setters stand between them as in `bindings-drawn-by-lot`.
//! - `kernel-commands-drawn-by-lot`: sixteen rows of the same in compute encoders, serial or concurrent
//!   with a memory barrier ahead of each piece. Each command holds a barrier, and each kernel adds its
//!   number to a word the one before it left, which says that they ran one behind the other.
//!
//! Each draw and each command writes its words to a texel of its own, once: what each of its buffer
//! slots held, and its instance and base.
//!
//! Metal does not say what an encoder holds behind an execution, so what stands there is set again
//! before the next piece that needs it, and no render state changes between two executions, where an M3
//! Max's own answer is not steady ([`super::super::indirect_command_states`]).
//!
//! # Why this family is safe
//!
//! Every command executed is encoded whole or left as a new one, every slot its functions take holds a
//! buffer, and every buffer they reach is made resident. No function loops.

use super::super::by_lot::{self, shrunk, Lot};
use super::lot::{self, Held, Kit, Place, Set, Slots, BUFFER_SLOTS, OF_BUFFERS, PIPELINES};
use super::Table;
use crate::case::{Abort, Handle, STAGE_FRAGMENT, STAGE_VERTEX};
use crate::compute_pass::{
    ComputeStep, Dispatching, PassResource, SCOPE_BUFFERS, USAGE_READ, USAGE_WRITE,
};
use crate::indirect_commands::{
    ComputeCommandStep, EncodedCommand, IcbDescriptor, RenderCommandStep,
};
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::scene::Bench;
use crate::transcript::{Element, Value};
use metal2vulkan::metal::{IndexType, IndirectCommandType, PixelFormat, PrimitiveType};

const FIXTURE: &str = "shader_programs/commands_by_lot";
/// The kinds of a row's indirect command buffers, one of each: whether the commands inherit the
/// pipeline, and the buffers.
const KINDS: [[bool; 2]; 4] = [[false, false], [false, true], [true, false], [true, true]];
/// The commands of a buffer, and the row's plain draws.
const COMMANDS: u32 = 8;
const PLAIN: u32 = 12;
/// The pieces that write a texel: the commands of each buffer, then the plain draws.
const PIECES: u32 = COMMANDS * KINDS.len() as u32 + PLAIN;
/// The target's texels along x.
const ACROSS: u32 = 16;
/// The slots a kernel writes its words and the running word through.
const INTO: u32 = 8;
const RUNNING: u32 = 9;
/// The words a kernel writes.
const WRITTEN: u32 = 8;

/// How a draw names its vertices.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Vertices {
    InARow,
    /// Indices of 16 bits or of 32, from this one on, over a base vertex.
    Indexed(bool, u32),
}

/// A draw or a dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Piece {
    /// Its texel.
    at: u32,
    vertices: Vertices,
    instances: u32,
    base: u32,
}

/// A command as the host encodes it.
#[derive(Clone, Debug)]
struct Command {
    pipeline: Option<usize>,
    /// The buffers it brings, by stage and slot, in the order of the calls.
    buffers: Vec<(usize, usize, (usize, u32))>,
    /// It is encoded for another texel first and reset.
    reset: bool,
    /// `None` for a command nothing was encoded into.
    draws: Option<Piece>,
}

/// An indirect command buffer.
#[derive(Clone, Debug)]
struct Commands {
    inherits: [bool; 2],
    commands: Vec<Command>,
    /// A blit copies it into another buffer from this place on, turned about, and optimizes that.
    copied: Option<u32>,
}

/// What a turn runs.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Runs {
    Plain(Piece),
    Commands {
        of: usize,
        first: u32,
        count: u32,
        /// The range lies in a buffer.
        ranged: bool,
    },
}

type Turn = by_lot::Turn<Set, Runs>;

impl Piece {
    fn new(lot: &mut Lot, at: u32, plain: bool) -> Piece {
        let vertices = match lot.below(3) {
            0 => Vertices::InARow,
            wide => Vertices::Indexed(wide == 2, 3 * lot.below(at + 1)),
        };
        // Metal's call for vertices in a row that names a base instance has no step here.
        let based = !plain || vertices != Vertices::InARow;
        Piece {
            at,
            vertices,
            instances: 1 + lot.below(3),
            base: if based { lot.below(4) } else { 0 },
        }
    }

    /// The last instance and the base, which the last fragment of the texel writes.
    fn words(self) -> [u32; 2] {
        [self.base + self.instances - 1, self.base]
    }

    /// The type of the indices, the first one's byte, and the base vertex.
    fn indices(self, wide: bool, first: u32) -> (IndexType, u64, i32) {
        let (index_type, size) = match wide {
            true => (IndexType::UInt32, 4),
            false => (IndexType::UInt16, 2),
        };
        let base = 3 * self.at - first;
        (index_type, u64::from(size * first), base as i32)
    }

    /// The threads of its one threadgroup, which name it to the kernel.
    fn threads(self) -> [u32; 3] {
        [self.at + 1, 1, 1]
    }
}

impl Commands {
    fn new(lot: &mut Lot, kit: &Kit, of: u32) -> Commands {
        let inherits = KINDS[of as usize];
        let commands = (0..COMMANDS).map(|at| {
            let pipeline = (!inherits[0]).then(|| lot.below(PIPELINES as u32) as usize);
            let mut buffers = Vec::new();
            if !inherits[1] {
                for stage in 0..kit.stages() {
                    // Every slot, as the encoder's pipeline may take any; some twice.
                    let first = lot.below(BUFFER_SLOTS as u32) as usize;
                    for slot in 0..BUFFER_SLOTS + lot.below(3) as usize {
                        let slot = (first + slot) % BUFFER_SLOTS;
                        let buffer = lot.below(lot::BUFFERS as u32) as usize;
                        buffers.push((stage, slot, (buffer, lot::offset(lot, slot))));
                    }
                }
            }
            Command {
                pipeline,
                buffers,
                reset: lot.one_in(4),
                draws: (!lot.one_in(8)).then(|| Piece::new(lot, of * COMMANDS + at, false)),
            }
        });
        Commands {
            inherits,
            commands: commands.collect(),
            copied: lot.one_in(3).then(|| 1 + lot.below(COMMANDS - 1)),
        }
    }

    /// The command at place `at` of the buffer that is executed.
    fn at(&self, at: u32) -> &Command {
        let turned = COMMANDS - self.copied.unwrap_or(0);
        &self.commands[((at + turned) % COMMANDS) as usize]
    }

    /// What `held` and the command at place `at` give the functions it runs, or `None` where nothing
    /// was encoded; `Some(None)` where a slot is empty.
    fn runs(&self, kit: &Kit, held: &Held, at: u32) -> Option<(Piece, Option<Held>)> {
        let command = self.at(at);
        let own = || {
            let mut stages = [Slots::default(), Slots::default()];
            for &(stage, slot, (buffer, offset)) in &command.buffers {
                stages[stage].buffers[slot] = Some(Place::In(buffer, offset));
            }
            stages
        };
        let held = Held {
            pipeline: command.pipeline.or(held.pipeline),
            stages: match self.inherits[1] {
                true => held.stages.clone(),
                false => own(),
            },
        };
        let whole = held.read(kit).is_some();
        Some((command.draws?, whole.then_some(held)))
    }
}

/// The commands and the draws of a row.
struct Row {
    kit: Kit,
    commands: Vec<Commands>,
    turns: Vec<Turn>,
}

impl Row {
    fn new(lot: &mut Lot, stages: usize) -> Row {
        let kit = Kit::new(lot, &OF_BUFFERS, stages);
        let commands: Vec<Commands> = (0..KINDS.len() as u32)
            .map(|of| Commands::new(lot, &kit, of))
            .collect();
        let mut runs: Vec<Runs> = (0..PLAIN)
            .map(|at| Runs::Plain(Piece::new(lot, PIECES - PLAIN + at, true)))
            .collect();
        for of in 0..KINDS.len() {
            let mut first = 0;
            while first < COMMANDS {
                let count = (1 + lot.below(4)).min(COMMANDS - first);
                runs.push(Runs::Commands {
                    of,
                    first,
                    count,
                    ranged: lot.one_in(3),
                });
                first += count;
            }
        }
        for at in (1..runs.len()).rev() {
            runs.swap(at, lot.below(at as u32 + 1) as usize);
        }
        let mut held = Held::default();
        let turns = (0..).zip(runs).map(|(at, runs)| {
            let begins = at == 0 || lot.one_in(8);
            if begins {
                held = Held::default();
            }
            let mut sets = Vec::new();
            let mut apply = |held: &mut Held, set: Set| {
                *held = held.clone().behind(&set).expect("the slot holds a buffer");
                sets.push(set);
            };
            let [pipeline, buffers] = match runs {
                Runs::Plain(_) => [true; 2],
                Runs::Commands { of, .. } => commands[of].inherits,
            };
            if lot.one_in(3) || (pipeline && held.pipeline.is_none()) {
                let at = lot.below(PIPELINES as u32) as usize;
                apply(&mut held, Set::Pipeline(at));
            }
            for _ in 0..lot.below(4) {
                let set = lot::set(lot, &kit, &held);
                apply(&mut held, set);
            }
            if buffers {
                // The slots of each function that is run over them.
                let run: Vec<usize> = match runs {
                    Runs::Plain(_) => held.pipeline.into_iter().collect(),
                    Runs::Commands {
                        of, first, count, ..
                    } => (first..first + count)
                        .filter_map(|at| commands[of].at(at).pipeline.or(held.pipeline))
                        .collect(),
                };
                for pipeline in run {
                    for set in lot::missing(lot, &kit, &held, pipeline) {
                        apply(&mut held, set);
                    }
                }
            }
            if let Runs::Commands { .. } = runs {
                held = Held::default();
            }
            Turn {
                at,
                begins,
                sets,
                drawn: Some(runs),
            }
        });
        let turns = turns.collect();
        Row {
            kit,
            commands,
            turns,
        }
    }

    /// The words each piece of `turns` writes, in the order they run, by its texel, or `None` where
    /// Metal refuses a call or a function takes an empty slot.
    fn answers(&self, turns: &[Turn]) -> Option<Vec<(u32, Vec<u32>)>> {
        let mut held = Held::default();
        let mut running = 0;
        let mut all = Vec::new();
        let mut wrote = |piece: Piece, held: &Held| -> Option<()> {
            let read = held.read(&self.kit)?;
            let mut words = Vec::new();
            for stage in read.chunks(lot::WORDS) {
                words.extend(&stage[..BUFFER_SLOTS]);
            }
            match self.kit.stages() {
                1 => {
                    running = added(running, piece);
                    words.extend([running, 0, 0, 0]);
                }
                _ => words.extend(piece.words().into_iter().chain([0, 1])),
            }
            all.push((piece.at, words));
            Some(())
        };
        for turn in turns {
            if turn.begins {
                held = Held::default();
            }
            held = held.behind_all(&turn.sets)?;
            match turn.drawn {
                None => {}
                Some(Runs::Plain(piece)) => wrote(piece, &held)?,
                Some(Runs::Commands {
                    of, first, count, ..
                }) => {
                    for at in first..first + count {
                        if let Some((piece, held)) = self.commands[of].runs(&self.kit, &held, at) {
                            wrote(piece, &held?)?;
                        }
                    }
                    held = Held::default();
                }
            }
        }
        Some(all)
    }

    /// The texels `runs` names, whether or not a command draws there.
    fn texels(&self, runs: Runs) -> Vec<u32> {
        match runs {
            Runs::Plain(piece) => vec![piece.at],
            Runs::Commands {
                of, first, count, ..
            } => (first..first + count)
                .map(|at| {
                    let turned = COMMANDS - self.commands[of].copied.unwrap_or(0);
                    of as u32 * COMMANDS + (at + turned) % COMMANDS
                })
                .collect(),
        }
    }
}

/// The running word behind `piece`, as the kernels make it.
fn added(running: u32, piece: Piece) -> u32 {
    running.wrapping_mul(31).wrapping_add(piece.at + 1)
}

/// A row's objects.
struct Objects<'a> {
    row: &'a Row,
    table: Table<'a>,
    /// The buffers that are executed.
    commands: Vec<Handle>,
    /// The copies' sources, with the place each is turned about.
    copies: Vec<(Handle, Handle, u32)>,
    /// The range of the turn at each place.
    ranges: Handle,
    /// The indices of 16 bits and of 32.
    indices: [Handle; 2],
    running: Handle,
    concurrent: bool,
}

impl<'a> Objects<'a> {
    fn new(b: &mut Bench<'_>, row: &'a Row, table: Table<'a>) -> Result<Objects<'a>, Abort> {
        let count = 3 * PIECES;
        let narrow: Vec<u8> = (0..count)
            .flat_map(|index| (index as u16).to_le_bytes())
            .collect();
        let wide: Vec<u32> = (0..count).collect();
        let ranges = row.turns.iter().flat_map(|turn| match turn.drawn {
            Some(Runs::Commands { first, count, .. }) => [first, count],
            _ => [0; 2],
        });
        let ranges: Vec<u32> = ranges.collect();
        let mut objects = Objects {
            row,
            table,
            commands: Vec::new(),
            copies: Vec::new(),
            ranges: b.words(&ranges)?,
            indices: [b.buffer(&narrow)?, b.words(&wide)?],
            running: b.zeroed(4)?,
            concurrent: false,
        };
        for of in &row.commands {
            let descriptor = IcbDescriptor {
                command_types: match row.kit.stages() {
                    1 => {
                        IndirectCommandType::CONCURRENT_DISPATCH
                            | IndirectCommandType::CONCURRENT_DISPATCH_THREADS
                    }
                    _ => IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED,
                },
                inherit_pipeline_state: of.inherits[0],
                inherit_buffers: of.inherits[1],
                max_vertex_buffer_bind_count: BUFFER_SLOTS as u32,
                max_fragment_buffer_bind_count: BUFFER_SLOTS as u32,
                max_kernel_buffer_bind_count: RUNNING + 1,
                ..IcbDescriptor::new()
            };
            let encoded: Vec<EncodedCommand> = (of.commands.iter())
                .map(|command| objects.encoded(command))
                .collect();
            let made = b.commands(&descriptor, &encoded)?;
            let executed = match of.copied {
                None => made,
                Some(place) => {
                    let into = b.commands(&descriptor, &empty(row.kit.stages()))?;
                    objects.copies.push((made, into, place));
                    into
                }
            };
            objects.commands.push(executed);
        }
        Ok(objects)
    }

    /// `command` as the host encodes it.
    fn encoded(&self, command: &Command) -> EncodedCommand {
        let Some(piece) = command.draws else {
            return empty(self.row.kit.stages()).remove(0);
        };
        let buffers = (command.buffers.iter())
            .map(|&(stage, slot, (at, offset))| (stage, slot as u32, (at, u64::from(offset))));
        let pipeline = command.pipeline.map(|at| self.table.pipelines[at]);
        if self.row.kit.stages() == 1 {
            let mut steps = Vec::new();
            steps.extend(pipeline.map(ComputeCommandStep::Pipeline));
            steps.extend(buffers.map(|(_, index, (at, offset))| {
                ComputeCommandStep::KernelBuffer {
                    buffer: self.table.buffers[at],
                    offset,
                    index,
                }
            }));
            if !command.buffers.is_empty() {
                for (index, buffer) in [(INTO, self.table.into[0]), (RUNNING, self.running)] {
                    steps.push(ComputeCommandStep::KernelBuffer {
                        buffer,
                        offset: 0,
                        index,
                    });
                }
            }
            let dispatch = |piece: Piece| match piece.vertices {
                Vertices::InARow => ComputeCommandStep::DispatchThreadgroups {
                    groups: [1; 3],
                    threads: piece.threads(),
                },
                Vertices::Indexed(..) => ComputeCommandStep::DispatchThreads {
                    threads: piece.threads(),
                    per_group: piece.threads(),
                },
            };
            let mut all = steps.clone();
            if command.reset {
                all.push(dispatch(Piece { at: 0, ..piece }));
                all.push(ComputeCommandStep::Reset);
                all.extend(steps);
            }
            all.extend([ComputeCommandStep::Barrier, dispatch(piece)]);
            return EncodedCommand::Compute(all);
        }
        let mut steps = Vec::new();
        steps.extend(pipeline.map(RenderCommandStep::Pipeline));
        steps.extend(buffers.map(|(stage, index, (at, offset))| {
            let buffer = self.table.buffers[at];
            match stage {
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
        let draw = |piece: Piece| match piece.vertices {
            Vertices::InARow => RenderCommandStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 3 * piece.at,
                count: 3,
                instances: piece.instances,
                base_instance: piece.base,
            },
            Vertices::Indexed(wide, first) => {
                let (index_type, offset, base_vertex) = piece.indices(wide, first);
                RenderCommandStep::DrawIndexed {
                    primitive: PrimitiveType::Triangle,
                    count: 3,
                    index_type,
                    indices: self.indices[usize::from(wide)],
                    offset,
                    instances: piece.instances,
                    base_vertex,
                    base_instance: piece.base,
                }
            }
        };
        let mut all = steps.clone();
        if command.reset {
            let other = Piece {
                at: 0,
                vertices: Vertices::InARow,
                ..piece
            };
            all.push(draw(other));
            all.push(RenderCommandStep::Reset);
            all.extend(steps);
        }
        all.push(draw(piece));
        EncodedCommand::Render(all)
    }

    /// What a blit makes of the commands before the row's first encoder.
    fn copied(&self) -> Vec<RenderWork> {
        let mut work = Vec::new();
        for &(from, into, place) in &self.copies {
            let place = u64::from(place);
            let rest = u64::from(COMMANDS) - place;
            for (first, count, into_index) in [(0, rest, place), (rest, place, 0)] {
                work.push(RenderWork::CopyCommands {
                    from,
                    first,
                    count,
                    into,
                    into_index,
                });
            }
            work.push(RenderWork::OptimizeCommands {
                commands: into,
                first: 0,
                count: COMMANDS.into(),
            });
        }
        work
    }

    /// The buffers the functions read.
    fn reached(&self) -> impl Iterator<Item = Handle> + '_ {
        self.table.buffers.iter().chain(&self.indices).copied()
    }

    /// The words the pieces of `turns` write, by their texels: each is 0 where none wrote.
    fn words(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Vec<Vec<u32>>, Abort> {
        let planes = match self.row.kit.stages() {
            1 => vec![self.dispatch(b, turns)?],
            _ => self.draw(b, turns)?,
        };
        let words = (0..PIECES as usize).map(|at| {
            let of_plane = |plane: &Vec<u8>| -> Vec<u32> {
                // A target's row is whole; what lies past the last piece is no piece's.
                let width = match planes.len() {
                    1 => 4 * WRITTEN as usize,
                    _ => 16,
                };
                let words = plane[at * width..(at + 1) * width]
                    .as_chunks::<4>()
                    .0
                    .iter();
                words.map(|word| u32::from_le_bytes(*word)).collect()
            };
            planes.iter().flat_map(of_plane).collect()
        });
        Ok(words.collect())
    }

    fn draw(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Vec<Vec<u8>>, Abort> {
        let mut work = self.copied();
        for (at, turns) in turns.chunk_by(|_, next| !next.begins).enumerate() {
            let mut steps: Vec<RenderStep> = (self.reached())
                .map(|buffer| RenderStep::UseBuffer {
                    buffer,
                    write: false,
                    stages: STAGE_VERTEX | STAGE_FRAGMENT,
                })
                .collect();
            for turn in turns {
                steps.extend(turn.sets.iter().map(|set| self.table.drawn(set)));
                steps.extend(turn.drawn.map(|runs| self.drawn(turn.at, runs)));
            }
            let colors = self.table.into.iter().map(|&target| match at {
                0 => PassColor::cleared(target, [0.0; 4]),
                _ => PassColor::loaded(target),
            });
            let pass = RenderPass::clearing(colors.collect()).drawing(steps);
            work.push(RenderWork::Pass(pass));
        }
        b.render(&work)?;
        let size = [ACROSS, PIECES.div_ceil(ACROSS)];
        let planes = self.table.into.iter();
        let planes = planes.map(|&target| b.texels(target, size, Element::U32, 4));
        planes.collect()
    }

    /// The call that is `runs`, of the turn `at`.
    fn drawn(&self, at: u32, runs: Runs) -> RenderStep {
        let primitive = PrimitiveType::Triangle;
        match runs {
            Runs::Plain(piece) => match piece.vertices {
                Vertices::InARow => RenderStep::Draw {
                    primitive,
                    first: 3 * piece.at,
                    count: 3,
                    instances: piece.instances,
                },
                Vertices::Indexed(wide, first) => {
                    let (index_type, offset, base_vertex) = piece.indices(wide, first);
                    RenderStep::DrawIndexed {
                        primitive,
                        count: 3,
                        index_type,
                        indices: self.indices[usize::from(wide)],
                        offset,
                        instances: piece.instances,
                        base_vertex,
                        base_instance: piece.base,
                    }
                }
            },
            Runs::Commands {
                of, ranged: true, ..
            } => RenderStep::ExecuteCommandsOfRange {
                commands: self.commands[of],
                range: self.ranges,
                offset: u64::from(8 * at),
            },
            Runs::Commands {
                of, first, count, ..
            } => RenderStep::ExecuteCommands {
                commands: self.commands[of],
                first: first.into(),
                count: count.into(),
            },
        }
    }

    fn dispatch(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Vec<u8>, Abort> {
        let mut work = self.copied();
        for (buffer, length) in [
            (self.table.into[0], 4 * PIECES * WRITTEN),
            (self.running, 4),
        ] {
            work.push(RenderWork::FillBuffer {
                buffer,
                offset: 0,
                length: length.into(),
                value: 0,
            });
        }
        for turns in turns.chunk_by(|_, next| !next.begins) {
            let read = self.reached().map(|buffer| (buffer, USAGE_READ));
            let written = [self.table.into[0], self.running];
            let written = written.map(|buffer| (buffer, USAGE_READ | USAGE_WRITE));
            let mut steps: Vec<ComputeStep> = (read.chain(written))
                .map(|(buffer, usage)| ComputeStep::UseResource {
                    resource: PassResource::Buffer(buffer),
                    usage,
                })
                .collect();
            for turn in turns {
                steps.extend(turn.sets.iter().map(|set| self.table.dispatched(set)));
                let Some(runs) = turn.drawn else {
                    continue;
                };
                for (index, buffer) in [(INTO, self.table.into[0]), (RUNNING, self.running)] {
                    steps.push(ComputeStep::Buffer {
                        buffer,
                        offset: 0,
                        index,
                    });
                }
                if self.concurrent {
                    steps.push(ComputeStep::BarrierScope {
                        scope: SCOPE_BUFFERS,
                    });
                }
                steps.push(self.dispatched(turn.at, runs));
            }
            work.push(RenderWork::Compute {
                dispatching: match self.concurrent {
                    true => Dispatching::Concurrent,
                    false => Dispatching::Serial,
                },
                steps,
            });
        }
        b.render(&work)?;
        b.read(self.table.into[0], (4 * PIECES * WRITTEN) as usize)
    }

    fn dispatched(&self, at: u32, runs: Runs) -> ComputeStep {
        match runs {
            Runs::Plain(piece) => match piece.vertices {
                Vertices::InARow => ComputeStep::DispatchThreadgroups {
                    groups: [1; 3],
                    threads: piece.threads(),
                },
                Vertices::Indexed(..) => ComputeStep::DispatchThreads {
                    grid: piece.threads(),
                    threads: piece.threads(),
                },
            },
            Runs::Commands {
                of, ranged: true, ..
            } => ComputeStep::ExecuteCommandsOfRange {
                commands: self.commands[of],
                range: self.ranges,
                offset: u64::from(8 * at),
            },
            Runs::Commands {
                of, first, count, ..
            } => ComputeStep::ExecuteCommands {
                commands: self.commands[of],
                first: first.into(),
                count: count.into(),
            },
        }
    }

    /// What each turn of the row wrote, with what a wrong answer needs.
    fn shows(&self, b: &mut Bench<'_>) -> Result<(), Abort> {
        let turns = &self.row.turns;
        let written = self.words(b, turns)?;
        for turn in turns {
            let runs = turn.drawn.expect("every turn runs something");
            let mut lines = vec![match runs {
                Runs::Plain(_) => "plain".to_owned(),
                Runs::Commands { of, .. } => match KINDS[of] {
                    [false, false] => "commands of their own pipelines and buffers".to_owned(),
                    [false, true] => "commands that inherit the buffers".to_owned(),
                    [true, false] => "commands that inherit the pipeline".to_owned(),
                    [true, true] => "commands that inherit both".to_owned(),
                },
            }];
            lines.extend(self.row.texels(runs).into_iter().map(|at| {
                let words = written[at as usize].iter();
                let words: Vec<_> = words.map(|word| format!("{word:08x}")).collect();
                words.join(" ")
            }));
            b.shows_value(&format!("turn-{}", turn.at), Value::Lines(lines));
        }
        let wrong = |written: &[Vec<u32>], turns: &[Turn]| {
            self.right(turns).is_some_and(|right| right != written)
        };
        if let Some(parted) = b.parted(&written, || self.right(turns)) {
            let sound = |turns: &[Turn]| self.right(turns).is_some();
            let smallest = shrunk(parted, turns.clone(), sound, |fewer| {
                Ok(wrong(&self.words(b, fewer)?, fewer))
            })?;
            let written = self.words(b, &smallest)?;
            let right = self.right(&smallest).expect("it is sound");
            b.shows_value(
                "smallest",
                Value::Lines(self.lines(&smallest, &written, &right)),
            );
        }
        Ok(())
    }

    /// What [`words`](Self::words) gives where every piece of `turns` is right.
    fn right(&self, turns: &[Turn]) -> Option<Vec<Vec<u32>>> {
        let answers = self.row.answers(turns)?;
        let width = match self.row.kit.stages() {
            1 => WRITTEN as usize,
            _ => 4 * self.table.into.len(),
        };
        let mut all = vec![vec![0; width]; PIECES as usize];
        for (at, words) in answers {
            all[at as usize] = words;
        }
        Some(all)
    }

    fn lines(&self, turns: &[Turn], written: &[Vec<u32>], right: &[Vec<u32>]) -> Vec<String> {
        let kit = &self.row.kit;
        let mut lines = Vec::new();
        for turn in turns {
            if turn.begins {
                lines.push("an encoder".to_owned());
            }
            lines.extend(turn.sets.iter().map(|set| kit.word(set)));
            match turn.drawn {
                None => {}
                Some(Runs::Plain(piece)) => lines.push(format!("{piece:?}")),
                Some(
                    runs @ Runs::Commands {
                        of, first, count, ..
                    },
                ) => {
                    lines.push(format!("{runs:?}, {:?}", self.row.commands[of].copied));
                    for at in first..first + count {
                        let command = self.row.commands[of].at(at);
                        let takes = command.pipeline.map(|at| kit.names(at));
                        lines.push(format!("  takes {takes:?}: {command:?}"));
                    }
                }
            }
        }
        let pairs = (0u32..).zip(written.iter().zip(right));
        for (at, (written, right)) in pairs.filter(|(_, (written, right))| written != right) {
            lines.push(format!("{at}: {written:x?}"));
            lines.push(format!("  for {right:x?}"));
        }
        lines
    }
}

/// A buffer's commands with nothing encoded.
fn empty(stages: usize) -> Vec<EncodedCommand> {
    let command = match stages {
        1 => EncodedCommand::Compute(Vec::new()),
        _ => EncodedCommand::Render(Vec::new()),
    };
    vec![command; COMMANDS as usize]
}

pub(super) fn draws(b: &mut Bench<'_>) {
    for at in 0..24 {
        b.lone_row(&format!("commands-{at}"), |b| {
            let row = Row::new(&mut Lot::of_row(at), 2);
            let mut pipelines = Vec::new();
            for functions in &row.kit.pipelines {
                let names = [("placed", functions[0]), ("read", functions[1])];
                let [vertex, fragment] =
                    names.map(|(stage, at)| format!("{stage}_{}", OF_BUFFERS[at].name));
                let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint)); 3];
                let spec = RenderPipelineSpec::new(&vertex, &fragment, &colors);
                pipelines.push(b.pipeline(FIXTURE, &spec.for_indirect_commands())?);
            }
            let mut targets = Vec::new();
            for _ in 0..3 {
                let size = [ACROSS, PIECES.div_ceil(ACROSS)];
                targets.push(b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, size))?);
            }
            let table = Table::new(b, &row.kit, pipelines, targets)?;
            Objects::new(b, &row, table)?.shows(b)
        });
    }
}

pub(super) fn dispatches(b: &mut Bench<'_>) {
    for at in 0..16 {
        b.lone_row(&format!("commands-{at}"), |b| {
            let row = Row::new(&mut Lot::of_row(64 + at), 1);
            let mut kernels = Vec::new();
            for functions in &row.kit.pipelines {
                let name = format!("store_{}", OF_BUFFERS[functions[0]].name);
                kernels.push(b.kernel_for_commands(FIXTURE, &name)?);
            }
            let into = b.zeroed((4 * PIECES * WRITTEN) as usize)?;
            let table = Table::new(b, &row.kit, kernels, vec![into])?;
            let mut objects = Objects::new(b, &row, table)?;
            objects.concurrent = at % 2 == 1;
            objects.shows(b)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{shrunk, Commands, Lot, Row, Runs, Turn, KINDS, PIECES};
    use crate::scene::Parted;
    use std::convert::Infallible;

    /// Every row's calls are ones Metal takes, its pieces write each texel once at the most, and
    /// commands of each kind draw in most rows.
    #[test]
    fn each_row_is_whole() {
        for (stages, rows) in [(2, 0..24), (1, 64..80)] {
            for at in rows {
                let row = Row::new(&mut Lot::of_row(at), stages);
                let answers = row.answers(&row.turns).expect("every slot taken is filled");
                let mut texels: Vec<u32> = answers.iter().map(|(at, _)| *at).collect();
                assert!(texels.len() as u32 > PIECES / 2, "row {at}: {texels:?}");
                texels.sort_unstable();
                texels.dedup();
                assert_eq!(texels.len(), answers.len(), "row {at}");
                let named = (row.turns.iter()).filter_map(|turn| turn.drawn);
                let mut named: Vec<u32> = named.flat_map(|runs| row.texels(runs)).collect();
                named.sort_unstable();
                assert_eq!(named, (0..PIECES).collect::<Vec<_>>(), "row {at}");
                for of in 0..KINDS.len() {
                    let runs = row.turns.iter().filter_map(|turn| turn.drawn);
                    let of_it =
                        |runs: &Runs| matches!(runs, Runs::Commands { of: it, .. } if *it == of);
                    assert!(runs.clone().any(|runs| of_it(&runs)), "row {at}");
                }
            }
        }
    }

    /// A change to what a device runs of the commands.
    type Change = fn(&mut Commands);

    /// A device that loses one part of a command answers some row wrong, and the row shrinks to the
    /// executions of that buffer.
    #[test]
    fn a_device_that_loses_a_part_of_a_command_answers_a_row_wrong() {
        let changes: [(&str, Change); 6] = [
            ("a copy's place", |of| of.copied = None),
            ("a slot's second buffer", |of| {
                (of.commands.iter_mut()).for_each(|command| command.buffers.reverse());
            }),
            ("a command's buffers", |of| of.inherits[1] = true),
            ("a command's pipeline", |of| {
                (of.commands.iter_mut()).for_each(|command| command.pipeline = None);
            }),
            ("a base instance", |of| {
                let draws = of.commands.iter_mut().filter_map(|it| it.draws.as_mut());
                draws.for_each(|piece| piece.base = 0);
            }),
            ("the last instance", |of| {
                let draws = of.commands.iter_mut().filter_map(|it| it.draws.as_mut());
                draws.for_each(|piece| piece.instances = 1);
            }),
        ];
        for (name, change) in changes {
            let mut parted = 0;
            for at in 0..24 {
                let [row, mut other] = [2; 2].map(|stages| Row::new(&mut Lot::of_row(at), stages));
                other.commands.iter_mut().for_each(change);
                let wrong = |turns: &[Turn]| other.answers(turns) != row.answers(turns);
                if parted == 4 || !wrong(&row.turns) {
                    continue;
                }
                parted += 1;
                let sound = |turns: &[Turn]| row.answers(turns).is_some();
                let smallest = shrunk(Parted::of_a_test(), row.turns.clone(), sound, |fewer| {
                    Ok::<_, Infallible>(wrong(fewer))
                });
                let Ok(smallest) = smallest;
                let runs: Vec<Runs> = smallest.iter().filter_map(|turn| turn.drawn).collect();
                assert!(
                    matches!(runs[..], [Runs::Commands { .. }]),
                    "{name}: {smallest:?}"
                );
            }
            assert!(parted > 0, "no row shows a device that loses {name}");
        }
    }
}

//! Executions of an indirect command buffer's dispatches of which some held none when they were
//! encoded: what such a command dispatches is found at the command buffer's commit, as Metal reads
//! a command when the GPU reaches it.
//!
//! What a dispatch's pipeline is made for no record holds (`crate::command_states`), so an
//! execution binds the pipelines its commands have as it is recorded. One over a range with a
//! command that nothing was encoded of has no pipeline to bind for it yet, and a program may encode
//! that command until the commit. So nothing of it is recorded where the call is: the command
//! buffer's segment ends there, one is left empty in its place, and the commands after go in the
//! next. The commit records the execution into the segment left, with what every command of its
//! range holds then, and nothing there where still none holds a dispatch.
//!
//! The price is the execution's alone: a `VkCommandBuffer` more before it and one of its own, with
//! the barriers that end them. One of commands that inherit the encoder's buffers takes a copy of
//! what the encoder binds at the call, which may bind others behind it. An execution whose commands
//! all hold a dispatch is recorded where it is called, and so is one while a texture over a buffer or
//! a heap's placement would order it against what the encoder declared, and one of commands a
//! function may have encoded at sizes it names. What a pipeline is made for changes behind none of those
//! ([`IndirectCommandsKind::StateAfterExecution`](crate::IndirectCommandsKind::StateAfterExecution)).
//!
//! An execution of commands a kernel may have given their pipeline states is left too, as the program
//! may ask a state for its ID until the commit. Where it asked for too many ([`in_place`]), the
//! commit records a copy of the commands' records, and the submit thread the execution, once the GPU
//! made it (`crate::later`): each command under its own state alone, at its own size.
//!
//! So is one of commands to which a function may have given a threadgroup size, or a threadgroup
//! memory length its kernel takes, that it found as it ran: a pipeline is made for either, and the
//! record alone says it. The commands of sizes the functions name run ahead of the copy, as they do
//! where every size is named, and behind it the others alone, each once. Where a function, or the
//! CPU, gives a command a barrier, their order is the program's, so all of them wait.
//!
//! A copy over some of the commands, in the same command buffer, gives them others for what comes
//! after it, so the executions left are recorded ahead of it, with what the commands hold then.
//!
//! What the call would have refused of a command encoded since is found there, when the call has long
//! answered `Ok`. It costs the program that execution alone, as at the call: nothing of it is
//! recorded, the segment left for it stays empty, and the command buffer hands its error back
//! ([`CommandBuffer::take_refused_executions`]). Where the device or the driver fails, or the
//! consumer has work to do first, the execution is still left and the commit fails.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use ash::vk;
use metal2vulkan::pipeline::pack_nominal;

use crate::buffer::{Buffer, BufferObject as _};
use crate::command::{Building, CommandBuffer, RefusedExecution};
use crate::command_dispatch::{commands_content, in_tiles};
use crate::command_records::{recorded, word, RecordedDispatch};
use crate::command_states::{Dispatched, Dispatches, Other, Run};
use crate::counters::{Metric, Site};
use crate::encoder::{size_checked, ComputeCommandEncoder, Left};
use crate::error::{Error, Limit};
use crate::indirect::IndirectCommandBuffer;
use crate::memory::Block;
use crate::pipeline::ComputePipelineState;
use crate::{Device, MemoryClass};

/// An execution, as its call says it.
pub(crate) struct Execution {
    /// The indirect command buffer.
    pub(crate) commands: IndirectCommandBuffer,
    /// The commands it runs, or may run.
    pub(crate) range: Range<u32>,
    /// The buffer the GPU reads the range in, and where.
    pub(crate) held: Option<(Buffer, u64)>,
    /// What it takes of the encoder that left it.
    pub(crate) encoder: Left,
}

/// An execution left for the commit.
pub(crate) struct Deferred {
    /// The segment left for it, by its place among the command buffer's.
    pub(crate) segment: usize,
    pub(crate) execution: Execution,
    /// How often its commands had been written, where a kernel may have given them their states, or a
    /// size or a length it found as it ran: the segment after `segment` is left too, for an execution
    /// that waits for the GPU's answer ([`Taken`]).
    pub(crate) writes: Option<u64>,
}

/// The most pipeline states a kernel may have given an execution's commands, however many those
/// are, for [`in_place`]. Fixed: docs/runtime/INDIRECT-COMMAND-BUFFERS.md names the measurement.
pub(crate) const STATES_IN_PLACE: usize = 16;

/// The most dispatches an execution's commands may take under all of more states, for [`in_place`].
/// Fixed as well.
const DISPATCHES_IN_PLACE: usize = 128;

/// Whether an execution of `commands` commands, to which a kernel may have given `states` pipeline
/// states, dispatches each command under every one of them, with no workgroups but under its own.
/// Else the submit thread reads which state each command has once the GPU has written it
/// (`crate::later`), and dispatches each under that one alone.
pub(crate) fn in_place(states: usize, commands: usize) -> bool {
    states <= STATES_IN_PLACE || states.saturating_mul(commands) <= DISPATCHES_IN_PLACE
}

/// The commands' records, as a copy the GPU makes of them leaves them.
#[derive(Clone)]
pub(crate) struct Taken {
    commands: IndirectCommandBuffer,
    writes: u64,
    records: Buffer,
}

/// Commands an execution ran where it was recorded, each of the run that begins at a command: those
/// of the size, as a region packs it, and of the state of the word, or of any.
pub(crate) type Placed = HashMap<u32, Vec<(Option<u32>, Option<u32>)>>;

impl Taken {
    /// A copy, recorded by `building`, of those of `commands`, written `writes` times so far.
    ///
    /// Err: [`Error::Vulkan`] or a limit of the memory's.
    pub(crate) fn copied(
        building: &mut Building,
        commands: &IndirectCommandBuffer,
        writes: u64,
    ) -> Result<Taken, Error> {
        let (layout, core) = (commands.dispatches()?, Arc::clone(commands.core()));
        let length = layout.bytes(commands.size()) - layout.command(0);
        let memory = core.take_memory(MemoryClass::Shared, length, Site::SharedTake)?;
        let block = Arc::new(Block::new(memory, Arc::clone(&core)));
        let contents = block.memory.mapping;
        // Held behind the commit, where no handle of the program's device may be.
        let held = Device::aside(&core, building.device.program())
            .buffer(block, 0, length, contents, None, None);
        let (records, base) = commands.records();
        let (into, at) = held.device_range();
        let region = vk::BufferCopy {
            src_offset: base + layout.command(0),
            dst_offset: at,
            size: length,
        };
        building.open_segment()?;
        building.keep_commands(commands);
        building.keep(&held);
        let command = building.paying_command()?;
        building.order(command, &[], Metric::OtherBarriers);
        // SAFETY: the command buffer records outside any rendering and keeps both buffers until it
        // retires; the region is the commands' records, of which there is one, and all of the copy.
        unsafe { (core.device).cmd_copy_buffer(command, records, into, &[region]) };
        building.wrote_memory();
        building.wrote_buffer(&held);
        building.wrote_host();
        Ok(Taken {
            commands: commands.clone(),
            writes,
            records: held,
        })
    }

    /// Whether they are those of `commands` written `writes` times.
    pub(crate) fn are_of(&self, commands: &IndirectCommandBuffer, writes: u64) -> bool {
        self.commands.is(commands) && self.writes == writes
    }

    /// `runs`, each command under the state and at the size its record holds, once the copy is made,
    /// but for those `placed`: runs of neighbours one pipeline runs, those of one together where
    /// nothing orders the commands. None of a command that dispatches nothing, whose record names
    /// no state, or whose threadgroups hold more threads than Metal runs under the state, as Metal
    /// defines none. `inherited` is the state of commands that inherit the encoder's.
    ///
    /// Err: as [`ComputeCommandEncoder::execute_commands_in_buffer`] for a command's state.
    pub(crate) fn runs(
        &self,
        runs: &[Run],
        placed: &Placed,
        inherited: Option<&ComputePipelineState>,
    ) -> Result<Vec<Run>, Error> {
        if let Some(coherence) = &self.commands.core().coherence {
            coherence.signal_seen(self.commands.core());
        }
        let bytes = self.records.contents().map_or(&[][..], |contents| {
            // SAFETY: the buffer is one of the runtime's own, mapped, of that length; the copy that
            // wrote it has completed, and nothing writes it again.
            unsafe { crate::readback::dispatch_records(contents, self.records.length() as usize) }
        });
        let layout = self.commands.dispatches()?;
        let stride = layout.stride() as usize;
        let (named, _) = self.commands.named_states();
        let mut chosen = Vec::new();
        // A run's barrier is its first command's that runs, or a later run's where none does.
        let mut barrier = false;
        for run in runs {
            let Some((dispatches, encoded)) =
                (run.dispatches()).and_then(|of| Some((of, of.encoded.as_ref()?)))
            else {
                chosen.push(run.clone());
                continue;
            };
            let own = &dispatches.dispatched;
            let states = encoded.states_of(own, &dispatches.strides, &named)?;
            let states: HashMap<u32, (usize, &ComputePipelineState)> = (states.iter())
                .enumerate()
                .map(|(at, state)| (state.command_word(), (at, state)))
                .collect();
            let ran = placed
                .get(&run.commands.start)
                .map_or(&[][..], Vec::as_slice);
            let mut of: Vec<(usize, Run)> = Vec::new();
            for command in run.commands.clone() {
                let record = bytes.get(command as usize * stride..).unwrap_or(&[]);
                let Some(record) = record.get(..stride) else {
                    break;
                };
                let word = word(record, layout.state(false));
                let inherits = inherited.map(|state| (0, state));
                let Some((at, state)) = inherits.or_else(|| states.get(&word).copied()) else {
                    continue;
                };
                let Some((dispatched, size)) = self.dispatched(record, own, state)? else {
                    continue;
                };
                let same = |(of, under): &(Option<u32>, Option<u32>)| {
                    of.is_none_or(|of| Some(of) == size) && under.is_none_or(|under| under == word)
                };
                if ran.iter().any(same) {
                    continue;
                }
                if let Some((_, last)) = of.last_mut().filter(|_| !encoded.barrier()) {
                    let held = last.dispatches().map(|of| &of.dispatched);
                    if last.commands.end == command
                        && held.is_some_and(|held| held.alike(&dispatched))
                    {
                        last.commands.end += 1;
                        continue;
                    }
                }
                let dispatches = Dispatches {
                    dispatched,
                    strides: dispatches.strides.clone(),
                    encoded: None,
                };
                of.push((
                    at,
                    Run {
                        commands: command..command + 1,
                        barrier: encoded.barrier(),
                        other: Some(Box::new(Other::Dispatches(dispatches))),
                        ..run.clone()
                    },
                ));
            }
            barrier |= run.barrier;
            if !encoded.barrier() {
                of.sort_by_cached_key(|(at, run)| {
                    let of = run.dispatches().map(|of| &of.dispatched);
                    of.map(|of| (*at, of.size, of.ragged, of.lengths.clone()))
                });
            }
            if let Some((_, first)) = of.first_mut() {
                first.barrier |= barrier;
                barrier = false;
            }
            chosen.extend(of.into_iter().map(|(_, run)| run));
        }
        Ok(chosen)
    }

    /// What the pipeline is made for that runs the command of `record`, of which the CPU encoded
    /// `own`, under `state`, and the size as a region packs it; none where it runs nothing.
    ///
    /// Err: as [`runs`](Self::runs).
    fn dispatched(
        &self,
        record: &[u8],
        own: &Dispatched,
        state: &ComputePipelineState,
    ) -> Result<Option<(Dispatched, Option<u32>)>, Error> {
        let layout = self.commands.dispatches()?;
        let Some(dispatch) = recorded(layout, record) else {
            return Ok(None);
        };
        let (size, ragged) = match dispatch {
            RecordedDispatch::Threadgroups {
                threads_per_threadgroup,
                ..
            } => (threads_per_threadgroup, false),
            RecordedDispatch::Threads {
                threads_per_threadgroup,
                ..
            } => (threads_per_threadgroup, true),
        };
        let content = commands_content(state, self.commands.inherits_buffers())?;
        let (tiles, interface) = (in_tiles(&content.form), &content.whole.interface);
        if !tiles && matches!(size_checked(interface, size), Err(Error::Refused(_))) {
            return Ok(None);
        }
        let most = self.commands.core().limits.max_group_count;
        let mut beyond = [false; 2];
        beyond[usize::from(!tiles)] =
            (0..3).any(|axis| word(record, layout.counts(tiles) + 4 * axis) > most[axis as usize]);
        let lengths = (0..layout.lengths())
            .filter(|index| interface.threadgroups.contains(index))
            .map(|index| (index, word(record, layout.length(index))))
            .filter(|&(_, length)| length != 0)
            .collect();
        let dispatched = Dispatched {
            state: Some(state.clone()),
            // One pipeline runs a grid in tiles, whatever its threadgroups.
            size: Some(if tiles { [1; 3] } else { size }),
            ragged: ragged && !tiles,
            lengths,
            beyond,
            imageblock: own.imageblock,
        };
        Ok(Some((dispatched, pack_nominal(size))))
    }
}

/// Where an execution that is refused is counted, by what refused it; `None` for an error that is no
/// refusal of what the program encoded, which the same execution may not meet again.
pub(crate) fn refusal(error: &Error) -> Option<Metric> {
    match error {
        Error::Refused(_) => Some(Metric::IndirectRefusedExecutions),
        Error::Unsupported(_)
        | Error::Translation { .. }
        | Error::Limit(
            Limit::ThreadgroupMemory { .. }
            | Limit::ThreadgroupThreads { .. }
            | Limit::DispatchPieces { .. },
        ) => Some(Metric::IndirectUnsupportedExecutions),
        _ => None,
    }
}

/// Records every execution `building`, of `command_buffer`, left, in order, but for those refused,
/// whose errors `command_buffer` takes. The recording outside them has ended, or goes on in a
/// segment after them.
///
/// Err: what else [`ComputeCommandEncoder::execute_commands_in_buffer`] answers, the execution that
/// failed and those after it still left: [`Error::Vulkan`], [`Error::StageUnfilled`],
/// [`Error::Quiesced`] and the memory's limits.
pub(crate) fn record(
    command_buffer: &CommandBuffer,
    building: Box<Building>,
) -> (Box<Building>, Result<(), Error>) {
    let mut encoder = ComputeCommandEncoder::over(command_buffer, building, true);
    let mut recorded = Ok(());
    let mut taken = None;
    while let Some(left) = encoder.building().next_deferred() {
        let after = encoder.building().enter(left.segment);
        let (ran, later) = match encoder.run_deferred(&left, &mut taken) {
            Ok(later) => (Ok(()), later),
            Err(error) => (Err(error), None),
        };
        let building = encoder.building();
        let Err(error) = building.leave(after, ran) else {
            if let Some(later) = later {
                building.leave_later(left.segment + 1, later);
            }
            continue;
        };
        let Some(refused) = refusal(&error) else {
            building.defer(left);
            recorded = Err(error);
            break;
        };
        building.count(refused);
        let Execution {
            commands, range, ..
        } = &left.execution;
        (commands.states()).drops(building.uncommitted(), range);
        command_buffer.refused_execution(RefusedExecution {
            command_types: commands.command_types(),
            error,
        });
    }
    (encoder.into_building(), recorded)
}

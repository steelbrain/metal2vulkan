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
//! the barriers that end them. An execution whose commands all hold a dispatch is recorded where it
//! is called, and so is one of commands that inherit the encoder's buffers, which the encoder binds
//! others in after the call, one while a texture over a buffer or a heap's placement would order it
//! against what the encoder declared, and one of commands a function may have encoded: their sizes
//! are the functions'. What a pipeline is made for changes behind none of those
//! ([`IndirectCommandsKind::StateAfterExecution`](crate::IndirectCommandsKind::StateAfterExecution)).
//!
//! An execution of commands a kernel may have given their pipeline states is left too, as the program
//! may ask a state for its ID until the commit. Where it asked for too many ([`in_place`]), the
//! commit records a copy of the words that name the commands' states, and the submit thread the
//! execution, once the GPU made it (`crate::later`): each command under its own state alone.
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

use crate::buffer::{Buffer, BufferObject as _};
use crate::command::{Building, CommandBuffer, RefusedExecution};
use crate::command_states::{Dispatched, Dispatches, Other, Run};
use crate::counters::{Metric, Site};
use crate::encoder::{ComputeCommandEncoder, Left};
use crate::error::{Error, Limit};
use crate::indirect::IndirectCommandBuffer;
use crate::memory::Block;
use crate::pipeline::ComputePipelineState;
use crate::{Device, MemoryClass};

/// An execution to be recorded.
pub(crate) struct Deferred {
    /// The segment left for it, by its place among the command buffer's.
    pub(crate) segment: usize,
    /// The indirect command buffer.
    pub(crate) commands: IndirectCommandBuffer,
    /// The commands it runs, or may run.
    pub(crate) range: Range<u32>,
    /// The buffer the GPU reads the range in, and where.
    pub(crate) held: Option<(Buffer, u64)>,
    /// What it takes of the encoder that left it.
    pub(crate) encoder: Left,
    /// How often its commands had been written, where a kernel may have given them their states: the
    /// segment after `segment` is left too, for an execution the GPU's answer waits for
    /// ([`Words`]).
    pub(crate) writes: Option<u64>,
}

/// The most pipeline states a kernel may have given an execution's commands, however many those
/// are, for [`in_place`]. Fixed: the README names the measurement.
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

/// The words that name the commands' states, one each, as a copy the GPU makes of them leaves them.
#[derive(Clone)]
pub(crate) struct Words {
    commands: IndirectCommandBuffer,
    writes: u64,
    words: Buffer,
}

impl Words {
    /// A copy, recorded by `building`, of those of `commands`, written `writes` times so far.
    ///
    /// Err: [`Error::Vulkan`] or a limit of the memory's.
    pub(crate) fn copied(
        building: &mut Building,
        commands: &IndirectCommandBuffer,
        writes: u64,
    ) -> Result<Words, Error> {
        let (layout, core) = (commands.dispatches()?, Arc::clone(commands.core()));
        let length = 4 * u64::from(commands.size());
        let memory = core.take_memory(MemoryClass::Shared, length, Site::SharedTake)?;
        let block = Arc::new(Block::new(memory, Arc::clone(&core)));
        let contents = block.memory.mapping;
        // Held behind the commit, where no handle of the program's device may be.
        let words = Device::aside(&core).buffer(block, 0, length, contents, None, None);
        let (records, base) = commands.records();
        let (into, at) = words.device_range();
        let regions: Vec<_> = (0..commands.size())
            .map(|command| vk::BufferCopy {
                src_offset: base + layout.command(command) + u64::from(layout.state(false)),
                dst_offset: at + 4 * u64::from(command),
                size: 4,
            })
            .collect();
        building.open_segment()?;
        building.keep_commands(commands);
        building.keep(&words);
        let command = building.paying_command()?;
        building.order(command, &[], Metric::OtherBarriers);
        // SAFETY: the command buffer records outside any rendering and keeps both buffers until it
        // retires; each region is a word of a command's record and one of the copy's.
        unsafe { (core.device).cmd_copy_buffer(command, records, into, &regions) };
        building.wrote_memory();
        building.wrote_buffer(&words);
        building.wrote_host();
        Ok(Words {
            commands: commands.clone(),
            writes,
            words,
        })
    }

    /// Whether they are those of `commands` written `writes` times.
    pub(crate) fn are_of(&self, commands: &IndirectCommandBuffer, writes: u64) -> bool {
        self.commands.is(commands) && self.writes == writes
    }

    /// `runs`, each command under the state its word names, once the copy is made: runs of
    /// neighbours of one state, the ones of a state together where nothing orders the commands.
    /// None of a command whose word names none.
    pub(crate) fn runs(&self, runs: &[Run]) -> Result<Vec<Run>, Error> {
        if let Some(coherence) = &self.commands.core().coherence {
            coherence.signal_seen(self.commands.core());
        }
        let words = self.words.contents().map_or(&[][..], |contents| {
            // SAFETY: the buffer is one of the runtime's own, mapped, of that length; the copy that
            // wrote it has completed, and nothing writes it again.
            unsafe { crate::readback::state_words(contents, self.words.length() as usize) }
        });
        let words = words.as_chunks::<4>().0;
        let (named, _) = self.commands.named_states();
        let mut chosen = Vec::new();
        for run in runs {
            let Some((dispatches, encoded)) =
                (run.dispatches()).and_then(|of| Some((of, of.encoded.as_ref()?)))
            else {
                chosen.push(run.clone());
                continue;
            };
            let own = &dispatches.dispatched;
            let states: HashMap<u32, (usize, ComputePipelineState)> = (encoded
                .states_of(own, &dispatches.strides, &named)?
                .into_iter())
            .enumerate()
            .map(|(at, state)| (state.command_word(), (at, state)))
            .collect();
            let encoded_so = Arc::new(encoded.without_states());
            let mut of: Vec<(usize, Run)> = Vec::new();
            let mut last = None;
            for command in run.commands.clone() {
                let word = words
                    .get(command as usize)
                    .copied()
                    .map_or(0, u32::from_le_bytes);
                match of.last_mut() {
                    Some((_, before)) if last == Some(word) => {
                        before.commands.end = command + 1;
                        continue;
                    }
                    _ => {}
                }
                let Some((at, state)) = states.get(&word) else {
                    last = None;
                    continue;
                };
                last = Some(word);
                let dispatches = Dispatches {
                    dispatched: Dispatched {
                        state: Some(state.clone()),
                        ..own.clone()
                    },
                    strides: dispatches.strides.clone(),
                    encoded: Some(Arc::clone(&encoded_so)),
                };
                of.push((
                    *at,
                    Run {
                        commands: command..command + 1,
                        barrier: false,
                        other: Some(Box::new(Other::Dispatches(dispatches))),
                        ..run.clone()
                    },
                ));
            }
            if !encoded.barrier() {
                of.sort_by_key(|(at, _)| *at);
            }
            if let Some((_, first)) = of.first_mut() {
                first.barrier = run.barrier;
            }
            chosen.extend(of.into_iter().map(|(_, run)| run));
        }
        Ok(chosen)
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
    let mut words = None;
    while let Some(left) = encoder.building().next_deferred() {
        let after = encoder.building().enter(left.segment);
        let (ran, later) = match encoder.run_deferred(&left, &mut words) {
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
        (left.commands.states()).drops(building.uncommitted(), &left.range);
        command_buffer.refused_execution(RefusedExecution {
            command_types: left.commands.command_types(),
            error,
        });
    }
    (encoder.into_building(), recorded)
}

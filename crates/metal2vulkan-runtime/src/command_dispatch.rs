//! Executions of an indirect command buffer's dispatches
//! (`-[MTLComputeCommandEncoder executeCommandsInBuffer:withRange:]` and
//! `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`).
//!
//! Each command is one `vkCmdDispatchIndirect` of the counts its record holds, after a push of its
//! record's address, where its kernel, lowered under `LoweringInputs::indirect_records`
//! (`PipelineInner::commands_content`), finds its buffers, its grid and its stage-in region. So
//! the dispatch and the buffers are what the record holds when the GPU reaches it, whether the CPU,
//! a blit's reset or its copy wrote it last, and a command reset by then dispatches nothing. What a
//! pipeline is made for (its state, the size of the threadgroups, their memory) the CPU encoded,
//! and is the buffer's lists' (`crate::command_states`), as they were when the execution was
//! encoded: the neighbours alike in it are a run, which binds one pipeline. A command never encoded
//! is in no run, and an execution over one is recorded at the commit, as a program may still encode
//! it (`crate::deferred`).
//!
//! Commands a function may have encoded (`crate::command_functions`) run at the size their record
//! holds, which the function names or, where it found it as it ran, the CPU reads once the GPU wrote
//! it (`crate::deferred`), and where a kernel may have given them a pipeline state, or copied them, under the state
//! their record names. A run of a kernel that runs in tiles of its grid takes one pipeline whatever
//! the size, and so does one whose commands can be of one size alone. Any other run is recorded
//! once for each size and each state, each over every command, with counts the range kernel writes:
//! the record's, or none where the record holds another size or names another state. Where a
//! function may have given a command a barrier, one goes before every command.
//!
//! The commands of an execution may run at once, as Metal's do: a command with a barrier
//! (`setBarrier`) records one before it, and nothing else does. The execution as a whole waits, in
//! a serial encoder, for what was written before it, as one dispatch that reaches memory through
//! addresses does.
//!
//! A range the GPU reads: the range kernel (`OwnKernel::RangeDispatches`), a workgroup a command,
//! reads the range and each command's counts, and writes them, or none for a command outside the
//! range or of another size or state than the one asked for, into blocks of the command buffer's ring, which
//! the dispatches then read in the records' stead. The records keep theirs, so an execution of the
//! same commands over another range, in this command buffer or one in flight, is its own. A block
//! holds at most a ring chunk (`crate::ring::CHUNK`, 64 KiB), of 5,458 commands, 12 bytes each, and
//! goes back to the ring when the command buffer retires.

use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;

use metal2vulkan::pipeline::{
    pack_nominal, IndirectDispatchLayout, OwnKernel, RangeDispatches, GRID_TILE_THREADS,
};

use crate::bound::Size;
use crate::buffer::{Buffer, BufferObject};
use crate::command::{Building, CommandBuffer, Owed};
use crate::command_functions::Encoded;
use crate::command_states::{Dispatched, Run, Runs};
use crate::counters::Metric;
use crate::deferred::{in_place, Deferred, Execution, Placed as Ran, Taken};
use crate::device::Core;
use crate::encoder::{size_checked, Choice, ComputeCommandEncoder, Grid, Launch, Module};
use crate::error::{Error, Gap, IndirectCommandsKind, Refusal};
use crate::hazard::Access;
use crate::indirect::IndirectCommandBuffer;
use crate::later::Later;
use crate::over::Sides;
use crate::pipeline::{Compiled, ComputePipelineState, FieldValue, Form, PUSH_STAGES};
use crate::ring::{Placed, CHUNK};
use crate::tables::Tables;
use crate::{Device, DispatchType};

/// What the runs of one execution share.
#[derive(Default)]
struct Shared {
    /// A run was recorded: it waited for what was written before the execution.
    waited: Cell<bool>,
    /// A command may write memory through an address.
    wrote: Cell<bool>,
}

/// Neighbouring commands one pipeline runs, as [`ComputeCommandEncoder::dispatch`] takes them.
pub(crate) struct CommandRun<'a> {
    /// The argument table they read in the encoder's stead, which binds nothing, where they bind
    /// their own buffers.
    pub(crate) table: Option<&'a Tables>,
    /// What their pipeline is made for.
    pub(crate) dispatched: &'a Dispatched,
    /// Their records' layout as their kernel reads it (`IndirectDispatchLayout::push_word`).
    pub(crate) word: u32,
    buffer: &'a IndirectCommandBuffer,
    layout: IndirectDispatchLayout,
    commands: Range<u32>,
    strides: &'a [u32],
    /// They run in tiles of their grids.
    tiles: bool,
    /// Where the range kernel wrote their counts, of a range the GPU reads or of commands of
    /// several sizes, with the first command it wrote them of.
    counts: Option<(&'a HeldCounts, u32)>,
    shared: &'a Shared,
}

impl CommandRun<'_> {
    /// Whether they are the first the execution records, which wait for what was written before
    /// it; the runs asked after wait for nothing.
    pub(crate) fn waits(&self) -> bool {
        !self.shared.waited.replace(true)
    }

    /// Their kernel may write memory through an address, where `writes`.
    pub(crate) fn wrote(&self, writes: bool) {
        self.shared.wrote.set(self.shared.wrote.get() | writes);
    }

    /// Whether they are none, for which a dispatch makes what comes before its commands alone.
    pub(crate) fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Whether they bind buffer slot `slot` themselves.
    pub(crate) fn binds(&self, slot: u32) -> bool {
        self.table.is_some() && slot < self.layout.slots()
    }

    /// The stride of buffer slot `slot`, which they bind.
    pub(crate) fn stride(&self, slot: u32) -> u32 {
        self.strides.get(slot as usize).copied().unwrap_or(0)
    }

    /// How a content of `form` runs them: in tiles of each one's grid where it does not observe its
    /// threadgroup partition, else at their own size, those whose grid ends in a partial
    /// threadgroup on its partial-threadgroups variant.
    ///
    /// Err: [`IndirectCommandsKind::DispatchCounts`] for more workgroups along an axis than the
    /// device takes.
    pub(crate) fn choose(&self, form: &Form) -> Result<Choice, Error> {
        debug_assert_eq!(
            self.tiles,
            in_tiles(form),
            "one kernel's contents run a grid alike"
        );
        let size = self.dispatched.size.unwrap_or_default();
        if self.dispatched.beyond[usize::from(!self.tiles)] {
            return Err(refused(IndirectCommandsKind::DispatchCounts));
        }
        let (module, local) = match (self.tiles, self.dispatched.ragged) {
            (true, _) => (Module::Tiles, [GRID_TILE_THREADS, 1, 1]),
            (false, false) => (Module::Whole, size),
            (false, true) => (Module::Partial, size),
        };
        Ok(Choice {
            module,
            local,
            nominal: size,
            direct: None,
        })
    }

    /// Each command's record, by its address, with where the counts of its dispatch lie, as the
    /// dispatch takes them and by their address, in order.
    pub(crate) fn launches(&self) -> impl Iterator<Item = (u64, Launch, u64)> + '_ {
        let (records, base) = self.buffer.records();
        let address = self.buffer.gpu_resource_id();
        self.commands.clone().map(move |command| {
            let record = self.layout.command(command);
            let (launch, counts) = match self.counts {
                None => {
                    let counts = record + u64::from(self.layout.counts(self.tiles));
                    let launch = Launch::Indirect(records, base + counts);
                    (launch, address + counts)
                }
                Some((counts, first)) => {
                    let held = counts.of(command - first);
                    (Launch::Indirect(held.buffer, held.offset), held.address)
                }
            };
            (address + record, launch, counts)
        })
    }
}

/// Whether a content of `form` runs a dispatch in tiles of its grid.
pub(crate) fn in_tiles(form: &Form) -> bool {
    match form {
        Form::Tiled | Form::Square => true,
        Form::Sized => false,
    }
}

/// The refusal of `kind`.
fn refused(kind: IndirectCommandsKind) -> Error {
    Error::Unsupported(Gap::IndirectCommandBuffers { kind })
}

/// The refusal of commands whose pipeline state has no content for them.
pub(crate) fn unflagged() -> Error {
    refused(IndirectCommandsKind::UnflaggedState)
}

/// One recording of a run's commands, all under one pipeline.
struct Pass<'a> {
    run: &'a Run,
    /// What the pipeline is made for.
    dispatched: Dispatched,
    /// The kernel runs in tiles of the grids.
    tiles: bool,
    /// Of the commands it runs, where the run's may be of others, the size, as a region packs it,
    /// and the word of the state.
    only: (Option<u32>, Option<u32>),
}

impl Pass<'_> {
    /// Whether it runs every command of its run.
    fn whole(&self) -> bool {
        self.only == (None, None)
    }
}

/// Where the range kernel writes the counts of a run's commands.
pub(crate) struct HeldCounts {
    /// Its parameter blocks, each of [`each`](Self::each) commands but the last.
    blocks: Vec<Placed>,
    each: u32,
}

impl HeldCounts {
    /// The most commands of a block on a device that takes `groups` workgroups of a dispatch, one
    /// a command: a ring chunk's.
    fn each(groups: u32) -> u32 {
        const CHUNKS: u64 =
            (CHUNK - RangeDispatches::COUNTS_AT as u64) / RangeDispatches::COUNTS_BYTES as u64;
        groups.min(CHUNKS as u32)
    }

    /// The range kernel's parameter blocks over `commands`, records of `stride` bytes of which command
    /// `i`'s counts lie at the device address `from` gives it, of any size and any state or of
    /// those of `only`, and over the range at device address `range`, written into `building`'s ring: each block's address
    /// and its workgroups go to `dispatches`.
    ///
    /// Err: [`Error::Vulkan`] where the ring takes no memory.
    pub(crate) fn new(
        building: &mut Building,
        (commands, only): (&Range<u32>, (Option<u32>, Option<u32>)),
        (stride, from): (u32, impl Fn(u32) -> u64),
        range: u64,
        dispatches: &mut Vec<(u64, u32)>,
    ) -> Result<HeldCounts, Error> {
        let each = HeldCounts::each(building.device.core().limits.max_group_count[0]);
        let mut blocks = Vec::new();
        for first in commands.clone().step_by(each as usize) {
            let count = (commands.end - first).min(each);
            let bytes = RangeDispatches::COUNTS_AT + RangeDispatches::COUNTS_BYTES * count;
            // The counts' bytes stay unwritten: the kernel writes each before anything reads it, and
            // the ring may be memory the CPU writes slowly.
            let mut block = [0; RangeDispatches::COUNTS_AT as usize];
            let from = from(first);
            let words = [
                (RangeDispatches::RANGE_AT, range as u32),
                (RangeDispatches::RANGE_AT + 4, (range >> 32) as u32),
                (RangeDispatches::FROM_AT, from as u32),
                (RangeDispatches::FROM_AT + 4, (from >> 32) as u32),
                (RangeDispatches::STRIDE_AT, stride),
                (RangeDispatches::FIRST_AT, first),
                (
                    RangeDispatches::SIZE_AT,
                    only.0.unwrap_or(RangeDispatches::ANY_SIZE),
                ),
                (
                    RangeDispatches::STATE_AT,
                    only.1.unwrap_or(RangeDispatches::ANY_STATE),
                ),
            ];
            for (at, word) in words {
                block[at as usize..][..4].copy_from_slice(&word.to_le_bytes());
            }
            let reserved = building.reserve_ring(u64::from(bytes))?;
            // SAFETY: the block's start lies in the reserved bytes, which no submitted work reads:
            // the command buffer is still recording.
            unsafe { reserved.write(0, &block) };
            let placed = reserved.placed;
            dispatches.push((placed.address, count));
            blocks.push(placed);
        }
        Ok(HeldCounts { blocks, each })
    }

    /// The counts of the run's command `at`.
    pub(crate) fn of(&self, at: u32) -> Placed {
        let within = RangeDispatches::COUNTS_BYTES * (at % self.each);
        let block = &self.blocks[(at / self.each) as usize];
        block.past(u64::from(RangeDispatches::COUNTS_AT + within))
    }
}

impl ComputeCommandEncoder {
    /// `executeCommandsInBuffer:withRange:`: dispatches commands `range` of `buffer`, a buffer of
    /// dispatches, each with the pipeline state it has, or the encoder's where the buffer's
    /// commands inherit it, and with the buffers it binds, or the encoder's where they inherit
    /// those. The encoder's threadgroup memory lengths, imageblock size and stage-in region reach
    /// no command. The commands may run at once, but for one with a barrier
    /// ([`IndirectComputeCommand::set_barrier`](crate::IndirectComputeCommand::set_barrier)), which
    /// waits for all before it. A command reset, never encoded or of a count of 0 runs nothing.
    ///
    /// Each command is one `vkCmdDispatchIndirect` over its record, and the pipeline state is bound
    /// once for neighbours that share it, the threadgroups' size, their memory lengths and their
    /// imageblock's size ([`Metrics::indirect_state_runs`](crate::Metrics::indirect_state_runs)).
    /// The states are those the commands had when the call was made; the dispatches and the buffers
    /// are what the records hold when the GPU reads them. Where a command of the range held no
    /// dispatch at the call, or no state where each sets its own, or where a kernel may have given
    /// one its state ([`ComputePipelineState::gpu_resource_id`]), or a threadgroup size or a
    /// threadgroup memory length that it found as it ran, the states are those of the
    /// command buffer's commit, or of its next copy over the buffer's commands
    /// ([`Metrics::indirect_deferred_executions`](crate::Metrics::indirect_deferred_executions)).
    /// Commands of such a size or length, or of one of many states, run once the CPU has read their
    /// records, which waits for the command buffer's part before the call
    /// ([`Metrics::indirect_state_trips`](crate::Metrics::indirect_state_trips)).
    /// What this call would refuse of a command encoded since drops the execution there, whose error
    /// [`CommandBuffer::take_refused_executions`](crate::CommandBuffer::take_refused_executions)
    /// answers.
    /// The command buffer keeps the records and the states until it retires; the resources the commands name are the program's to keep, and
    /// to declare with [`use_resource`](Self::use_resource) or [`use_heap`](Self::use_heap), as
    /// with Metal.
    ///
    /// Each call that answers `Ok`, an empty range's included, is an execution in
    /// [`Metrics::indirect_executions`](crate::Metrics::indirect_executions), and the range's
    /// length is added to
    /// [`Metrics::indirect_execution_commands`](crate::Metrics::indirect_execution_commands).
    ///
    /// Err, recording nothing: [`Refusal::OtherDevice`]; [`Refusal::CommandKind`] for a buffer of
    /// draws; [`Refusal::CommandRange`] for a range past the buffer's commands;
    /// [`Refusal::NoPipeline`] for commands that inherit the encoder's state, where it has none;
    /// [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::UnflaggedState`] for a state made
    /// without `supportIndirectCommandBuffers` or of a kernel the consumer compiled, and of
    /// [`IndirectCommandsKind::DispatchInput`] for a kernel with a texture or a sampler argument
    /// whose commands bind their own buffers, and of [`IndirectCommandsKind::CommandCopies`] for commands a kernel may have copied from
    /// ones with something no record holds.
    /// Err, leaving the runs before it recorded:
    /// [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::DispatchCounts`] for a dispatch
    /// of more workgroups along an axis than the device takes, by the CPU's encoding: what a
    /// function encodes only the GPU reads; as
    /// [`dispatch_threadgroups`](Self::dispatch_threadgroups) otherwise.
    pub fn execute_commands_in_buffer(
        &mut self,
        buffer: &IndirectCommandBuffer,
        range: Range<u32>,
    ) -> Result<(), Error> {
        buffer.check_range(self.building().device.core(), &range)?;
        let layout = buffer.dispatches()?;
        let commands = range.end - range.start;
        self.run_commands((buffer, layout), range, None)?;
        self.count_execution(commands);
        Ok(())
    }

    /// `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`: the commands of `buffer` in
    /// the range (`MTLIndirectCommandBufferExecutionRange`: a `u32` location, then a `u32` length)
    /// `range_buffer` holds at `offset` when the command runs, as
    /// [`execute_commands_in_buffer`](Self::execute_commands_in_buffer) runs them. The device's
    /// range kernel (`metal2vulkan::pipeline::OwnKernel::RangeDispatches`) reads the range and
    /// writes the counts of every command, none for one outside the range, into the command
    /// buffer's ring, between two global barriers; every command is then one
    /// `vkCmdDispatchIndirect`, of no workgroups outside the range. The buffer's records do not
    /// change. A range past the buffer's commands is clamped to them. The range buffer counts as a
    /// read, and the command buffer keeps it until it retires. The buffer's size, the most the
    /// range runs, is what the call adds to
    /// [`Metrics::indirect_execution_commands`](crate::Metrics::indirect_execution_commands).
    ///
    /// Err: as [`execute_commands_in_buffer`](Self::execute_commands_in_buffer);
    /// [`Refusal::OtherDevice`] for another device's range buffer; [`Refusal::CommandRange`] for an
    /// offset that is not a multiple of 4 or a range whose 8 bytes leave the buffer;
    /// [`Refusal::ArgumentPlace`] for a range at a byte of its block that is no multiple of 4;
    /// [`Error::Translation`] or [`Error::Vulkan`] where the range kernel cannot be made.
    pub fn execute_commands_in_buffer_with_range(
        &mut self,
        buffer: &IndirectCommandBuffer,
        range_buffer: &Buffer,
        offset: u64,
    ) -> Result<(), Error> {
        let device = self.building().device.core();
        if !buffer.is_of(device) || !range_buffer.is_of(device) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let layout = buffer.dispatches()?;
        let end = offset.checked_add(8);
        if offset % 4 != 0 || end.is_none_or(|end| end > range_buffer.length()) {
            return Err(Error::Refused(Refusal::CommandRange));
        }
        range_buffer.argument_place(offset, 4)?;
        let every = 0..buffer.size();
        self.run_commands((buffer, layout), every, Some((range_buffer, offset)))?;
        self.count_execution(buffer.size());
        Ok(())
    }

    /// Runs commands `range` of `buffer`, those of the range `held` alone where the GPU reads it,
    /// or leaves them for the commit, where one of them holds no dispatch yet (`crate::deferred`).
    fn run_commands(
        &mut self,
        (buffer, layout): (&IndirectCommandBuffer, IndirectDispatchLayout),
        range: Range<u32>,
        held: Option<(&Buffer, u64)>,
    ) -> Result<(), Error> {
        let states = buffer.states();
        let known = states.runs_known(self.building().uncommitted(), range.clone());
        let awaits = match known {
            Ok(runs) => return self.execute((buffer, layout), &runs, held),
            Err((awaits, _)) => awaits,
        };
        let bound = buffer.inherits_buffers();
        let asked = |encoder: &ComputeCommandEncoder| Execution {
            commands: buffer.clone(),
            range: range.clone(),
            held: held.map(|(buffer, offset)| (buffer.clone(), offset)),
            encoder: encoder.left([states.inherits(), bound]),
        };
        let waits = match self.may_defer(bound) {
            true => {
                // What the others hold is refused here where the commit would refuse it.
                let now = states.now(range.clone());
                let (_, more) = self.passes(buffer, &now, true)?;
                (awaits || more).then_some((names_states(&now), more))
            }
            false => None,
        };
        if let Some((named, more)) = waits {
            let execution = asked(self);
            let building = self.building();
            let segment = building.leaves_segment()?;
            let writes = (named || more).then(|| states.writes());
            if writes.is_some() {
                building.leaves_another()?;
            }
            states.defer(building.uncommitted(), range.clone());
            building.keep_commands(buffer);
            building.count(Metric::IndirectDeferredExecutions);
            if bound {
                // What their kernels do with it, no command so far says.
                building.reaches_anything();
            }
            building.defer(Deferred {
                segment,
                execution,
                writes,
            });
            self.last = None;
            self.changed();
            return Ok(());
        }
        let runs = states.runs(self.building().uncommitted(), range.clone());
        // Every state is looked at before anything is recorded.
        let (of, more) = self.passes(buffer, &runs, true)?;
        if !more {
            return self.run_passes((buffer, layout), &of, held);
        }
        let ran = self.run_known((buffer, layout), (&runs, &of), held)?;
        self.prepare((buffer, layout), &runs)?;
        let execution = asked(self);
        let later = self.leaves_others(
            (&execution, layout),
            (runs, ran),
            (states.writes(), true),
            &mut None,
        )?;
        let building = self.building();
        if bound {
            building.reaches_anything();
        }
        let segment = building.leaves_segment()?;
        building.leave_later(segment, later);
        self.last = None;
        self.changed();
        Ok(())
    }

    /// Runs `of`, the passes of `runs`, unless the program has an order of the commands and more of
    /// them run behind: answers which ran.
    fn run_known(
        &mut self,
        (buffer, layout): (&IndirectCommandBuffer, IndirectDispatchLayout),
        (runs, of): (&[Run], &[Pass<'_>]),
        held: Option<(&Buffer, u64)>,
    ) -> Result<Ran, Error> {
        let mut ran = Ran::new();
        if ordered(runs) {
            return Ok(ran);
        }
        self.run_passes((buffer, layout), of, held)?;
        for pass in of {
            let of = ran.entry(pass.run.commands.start).or_default();
            of.push(pass.only);
        }
        Ok(ran)
    }

    /// Makes what the encoder's resources ask before the kernels of `runs`, of `buffer`'s commands,
    /// run, and notes what they leave, with no command dispatched: an encoder of another command
    /// buffer dispatches them behind this one's part so far
    /// ([`goes_on_for`](Self::goes_on_for)).
    ///
    /// Err: as [`execute`](Self::execute).
    fn prepare(
        &mut self,
        (buffer, layout): (&IndirectCommandBuffer, IndirectDispatchLayout),
        runs: &[Run],
    ) -> Result<(), Error> {
        let inherits = buffer.inherits_buffers();
        let (named, _) = buffer.named_states();
        let own = self.pipeline.clone();
        let (shared, nothing) = (Shared::default(), Tables::default());
        let mut prepared: Vec<ComputePipelineState> = Vec::new();
        for run in runs {
            let Some(dispatches) = run.dispatches() else {
                continue;
            };
            let states = match &dispatches.encoded {
                Some(encoded) => {
                    encoded.states_of(&dispatches.dispatched, &dispatches.strides, &named)?
                }
                None => Vec::from_iter(dispatches.dispatched.state.clone()),
            };
            let encoder = (own.as_deref().cloned())
                .filter(|_| states.is_empty() && buffer.states().inherits());
            for state in states.into_iter().chain(encoder) {
                if prepared.iter().any(|own| own.is(&state)) {
                    continue;
                }
                let tiles = tiled(&state, inherits)?;
                self.set_compute_pipeline_state(&state)?;
                let dispatched = Dispatched {
                    size: Some([1; 3]),
                    lengths: Vec::new(),
                    ragged: false,
                    beyond: [false; 2],
                    ..dispatches.dispatched.clone()
                };
                let commands = CommandRun {
                    table: (!inherits).then_some(&nothing),
                    dispatched: &dispatched,
                    word: layout.push_word(inherits, tiles),
                    buffer,
                    layout,
                    commands: 0..0,
                    strides: &dispatches.strides,
                    tiles,
                    counts: None,
                    shared: &shared,
                };
                self.dispatch::<true>(Grid::Commands(&commands), [1; 3])?;
                prepared.push(state);
            }
        }
        self.pipeline = own;
        self.last = None;
        self.changed();
        if self.serial && shared.wrote.get() {
            self.building().owe(Owed::Unbound);
        }
        Ok(())
    }

    /// Runs the commands of `left`, with what they hold now. Where a kernel may have given them one
    /// of many states, or a size or a length it found as it ran, only their records say which: it
    /// runs those of the sizes and the states known, unless the commands have an order, copies the
    /// records, unless `taken` are those already, and answers what runs the others once the GPU made
    /// the copy.
    pub(crate) fn run_deferred(
        &mut self,
        left: &Deferred,
        taken: &mut Option<Taken>,
    ) -> Result<Option<Later>, Error> {
        let (writes, left) = (left.writes, &left.execution);
        self.go_on_as(&left.encoder)?;
        let buffer = &left.commands;
        let layout = buffer.dispatches()?;
        let runs = buffer.states().now(left.range.clone());
        let held = left.held.as_ref().map(|(buffer, offset)| (buffer, *offset));
        let many = writes.is_some()
            && names_states(&runs)
            && !in_place(buffer.named_states().0.len(), left.range.len());
        let (of, more) = match many {
            true => (Vec::new(), true),
            // What a function found is behind this execution where nothing was left for it.
            false => self.passes(buffer, &runs, writes.is_some())?,
        };
        let later = match writes.filter(|_| more) {
            Some(writes) => {
                let ran = self.run_known((buffer, layout), (&runs, &of), held)?;
                Some(self.leaves_others((left, layout), (runs, ran), (writes, false), taken)?)
            }
            None => {
                self.run_passes((buffer, layout), &of, held)?;
                None
            }
        };
        let by = self.building().uncommitted();
        buffer.states().deferred(by, left.range.clone());
        Ok(later)
    }

    /// What runs `runs`, the commands of `left` written `writes` times, but those that `ran`, each
    /// under the state and at the size its record of `taken` holds, behind this command buffer's part
    /// so far, which copies them where `taken` are others. Where `prepared`, this encoder made what
    /// its resources ask of their kernels ([`prepare`](Self::prepare)).
    ///
    /// Err: [`Error::Vulkan`] or a limit of the memory's.
    fn leaves_others(
        &mut self,
        (left, layout): (&Execution, IndirectDispatchLayout),
        (runs, ran): (Runs, Ran),
        (writes, prepared): (u64, bool),
        taken: &mut Option<Taken>,
    ) -> Result<Later, Error> {
        let commands = left.commands.clone();
        let types = commands.command_types();
        let (own, waits) = match taken.take().filter(|own| own.are_of(&commands, writes)) {
            Some(own) => (own, false),
            None => (Taken::copied(self.building(), &commands, writes)?, true),
        };
        *taken = Some(own.clone());
        self.building()
            .count_by(Metric::IndirectStateTrips, u64::from(waits));
        let core = Arc::clone(commands.core());
        let aside = self.command_buffer.queue().aside(&core);
        // Held behind the commit, where no handle of the program's device may be.
        let held = (left.held.as_ref()).map(|(range, offset)| {
            let object = Arc::clone(range.object());
            let aside = Device::aside(&core, range.device().program());
            (Buffer::of(object, aside), *offset)
        });
        let state = left.encoder.state.clone();
        let mut encoder = aside.compute_command_encoder(DispatchType::Serial)?;
        encoder.go_on_beside(&left.encoder, self.building());
        if prepared {
            encoder.goes_on_for(self);
        }
        let record = move |_: &CommandBuffer, _: u64| {
            let runs = own.runs(&runs, &ran, state.as_ref())?;
            let held = held.as_ref().map(|(range, offset)| (range, *offset));
            encoder.execute((&commands, layout), &runs, held)?;
            encoder.end_encoding();
            Ok(())
        };
        Ok(Later::new(waits, types, aside, Box::new(record)))
    }

    /// What `runs`, of `buffer`'s commands, dispatch, and how, the passes of a run behind one another;
    /// and whether a command may be of none of these, as a function found its size or a length its
    /// kernel takes, which is looked at where `found`.
    ///
    /// Err: as [`execute_commands_in_buffer`](Self::execute_commands_in_buffer) for the states.
    fn passes<'a>(
        &self,
        buffer: &IndirectCommandBuffer,
        runs: &'a [Run],
        found: bool,
    ) -> Result<(Vec<Pass<'a>>, bool), Error> {
        let inherits = buffer.inherits_buffers();
        // Those a kernel may have given them, one for every run.
        let encoded = (runs.iter()).find_map(|run| run.dispatches()?.encoded.as_deref());
        let (named, outlived) = match encoded.is_some_and(Encoded::names_states) {
            true => buffer.named_states(),
            false => (Vec::new(), false),
        };
        let mut of = Vec::with_capacity(runs.len());
        let mut more = false;
        for run in runs {
            let Some(dispatches) = run.dispatches() else {
                continue;
            };
            let own = &dispatches.dispatched;
            let encoder = self.pipeline.as_deref();
            let Some(encoded) = &dispatches.encoded else {
                let Some(state) = own.state.as_ref().or(encoder) else {
                    return Err(Error::Refused(Refusal::NoPipeline));
                };
                of.push(Pass {
                    run,
                    dispatched: own.clone(),
                    tiles: tiled(state, inherits)?,
                    only: (None, None),
                });
                continue;
            };
            let states = encoded.states_of(own, &dispatches.strides, &named)?;
            // None where a kernel names each command's state and the program asked for no ID.
            for state in &states {
                let only = (outlived || states.len() > 1).then(|| state.command_word());
                let own = Dispatched {
                    state: Some(state.clone()),
                    ..own.clone()
                };
                let encoded = (&**encoded, own, only);
                more |= encoded_passes((run, inherits, found), encoded, state, &mut of)?;
            }
            if states.is_empty() && buffer.states().inherits() {
                let state = encoder.ok_or(Error::Refused(Refusal::NoPipeline))?;
                let encoded = (&**encoded, own.clone(), None);
                more |= encoded_passes((run, inherits, found), encoded, state, &mut of)?;
            }
        }
        Ok((of, more))
    }

    /// Runs `runs`, of `buffer`'s commands, of each of which the size is known, those of the range
    /// `held` alone where the GPU reads it, then sets the encoder's own state again, or none.
    ///
    /// Err: as [`execute_commands_in_buffer`](Self::execute_commands_in_buffer) for the states.
    fn execute(
        &mut self,
        of: (&IndirectCommandBuffer, IndirectDispatchLayout),
        runs: &[Run],
        held: Option<(&Buffer, u64)>,
    ) -> Result<(), Error> {
        // Every state is looked at before anything is recorded.
        let (passes, _) = self.passes(of.0, runs, false)?;
        self.run_passes(of, &passes, held)
    }

    /// Runs `of`, the passes of each run of `buffer`'s commands, as [`execute`](Self::execute) does.
    fn run_passes(
        &mut self,
        (buffer, layout): (&IndirectCommandBuffer, IndirectDispatchLayout),
        of: &[Pass<'_>],
        held: Option<(&Buffer, u64)>,
    ) -> Result<(), Error> {
        if of.is_empty() {
            return Ok(());
        }
        self.building().keep_commands(buffer);
        let counts = self.range_dispatches((buffer, layout), of, held)?;
        let own = self.pipeline.clone();
        let shared = Shared::default();
        let ran = self.record_passes((buffer, layout), (of, &counts), &shared);
        self.pipeline = own;
        self.last = None;
        self.changed();
        if self.serial && shared.wrote.get() {
            // As after a dispatch that writes through an address outside its resources.
            self.building().owe(Owed::Unbound);
        }
        ran?;
        (self.building()).count_by(Metric::IndirectStateRuns, by_run(of).count() as u64);
        Ok(())
    }

    /// Records the passes of each run of `buffer`'s commands, in order, each with its counts where
    /// the range kernel wrote them.
    fn record_passes(
        &mut self,
        (buffer, layout): (&IndirectCommandBuffer, IndirectDispatchLayout),
        (of, counts): (&[Pass<'_>], &[Option<HeldCounts>]),
        shared: &Shared,
    ) -> Result<(), Error> {
        let (inherits, nothing) = (buffer.inherits_buffers(), Tables::default());
        let mut before = 0;
        for passes in by_run(of) {
            let counts = counts.get(before..).unwrap_or_default();
            before += passes.len();
            let run = passes[0].run;
            let Some(dispatches) = run.dispatches() else {
                continue;
            };
            // Where any command may have a barrier, each is recorded alone, behind one.
            let each = (dispatches.encoded.as_ref()).is_some_and(|encoded| encoded.barrier());
            let step = match each {
                true => 1,
                false => run.commands.end - run.commands.start,
            };
            for first in run.commands.clone().step_by(step.max(1) as usize) {
                if each || run.barrier {
                    self.memory_barrier();
                }
                for (at, pass) in passes.iter().enumerate() {
                    let counts = counts.get(at).and_then(Option::as_ref);
                    if let Some(state) = &pass.dispatched.state {
                        self.set_compute_pipeline_state(state)?;
                    }
                    // The last dispatch's pipeline was of another size or other lengths, and its
                    // facts of another table.
                    self.last = None;
                    self.changed();
                    let commands = CommandRun {
                        table: (!inherits).then_some(&nothing),
                        dispatched: &pass.dispatched,
                        word: layout.push_word(inherits, pass.tiles),
                        buffer,
                        layout,
                        commands: first..first + step,
                        strides: &dispatches.strides,
                        tiles: pass.tiles,
                        counts: counts.map(|held| (held, run.commands.start)),
                        shared,
                    };
                    let size = pass.dispatched.size.unwrap_or_default();
                    self.dispatch::<true>(Grid::Commands(&commands), size)?;
                }
            }
        }
        Ok(())
    }

    /// Records the range kernel over the commands of each of `passes`, of `buffer`, that runs those
    /// of one size or one state alone or, where the GPU reads the range, those of the range `held` holds,
    /// between two global barriers, and answers where it wrote each one's counts; none for a pass
    /// whose counts are its commands' records', and nothing where each pass's are.
    ///
    /// Err: [`Error::Translation`] or [`Error::Vulkan`] where the kernel cannot be made;
    /// [`Error::Vulkan`] where the command buffer cannot record.
    fn range_dispatches(
        &mut self,
        (buffer, layout): (&IndirectCommandBuffer, IndirectDispatchLayout),
        passes: &[Pass<'_>],
        held: Option<(&Buffer, u64)>,
    ) -> Result<Vec<Option<HeldCounts>>, Error> {
        if held.is_none() && passes.iter().all(Pass::whole) {
            return Ok(Vec::new());
        }
        let core = Arc::clone(buffer.core());
        let pipeline = core.own.pipeline(&core, OwnKernel::RangeDispatches)?;
        let building = self.building();
        let range = match held {
            Some((buffer, offset)) => BufferObject::gpu_address(buffer).wrapping_add(offset),
            // Every command.
            None => {
                let every = [[0; 4], u32::MAX.to_le_bytes()].concat();
                building.write_ring_placed(&every)?.address
            }
        };
        // Each block's address, with the commands it is of.
        let mut dispatches = Vec::new();
        let mut counts = Vec::new();
        for pass in passes {
            if held.is_none() && pass.whole() {
                counts.push(None);
                continue;
            }
            let from = |command| {
                let counts = u64::from(layout.counts(pass.tiles));
                buffer.gpu_resource_id() + layout.command(command) + counts
            };
            let commands = (&pass.run.commands, pass.only);
            let records = (layout.stride(), from);
            let held = HeldCounts::new(building, commands, records, range, &mut dispatches)?;
            counts.push(Some(held));
        }
        if let Some((range_buffer, _)) = held {
            building.keep(range_buffer);
        }
        building.open_segment()?;
        if let Some((range_buffer, _)) = held {
            // The range is read from a Managed buffer's device copy, so it takes the copies back of
            // the textures over it first, and those over any other.
            let reached = [(
                crate::over::Reached::Buffer(range_buffer.span()),
                Access::Read,
            )];
            building.overs_before(reached, false)?;
            let mut sides = Sides::default();
            building.managed_reach(range_buffer, Access::Read, &mut sides.backs);
            building.managed_sides(sides)?;
        }
        record_range(building, &core, pipeline, &dispatches)?;
        Ok(counts)
    }

    /// Counts an execution of `commands` commands.
    fn count_execution(&mut self, commands: u32) {
        let building = self.building();
        building.count(Metric::IndirectExecutions);
        building.count_by(Metric::IndirectExecutionCommands, u64::from(commands));
    }
}

/// `of`, the passes of several runs, by the run each is of.
fn by_run<'p, 'a>(of: &'p [Pass<'a>]) -> impl Iterator<Item = &'p [Pass<'a>]> {
    of.chunk_by(|own, next| std::ptr::eq(own.run, next.run))
}

/// Whether a kernel may have given one of the commands of `runs` its pipeline state.
fn names_states(runs: &[Run]) -> bool {
    (runs
        .iter()
        .filter_map(|run| run.dispatches()?.encoded.as_deref()))
    .any(Encoded::names_states)
}

/// Whether the commands of `runs` run in an order of the program's: one may have a barrier behind
/// another.
fn ordered(runs: &[Run]) -> bool {
    let encoded = |run: &Run| run.dispatches()?.encoded.as_deref().map(Encoded::barrier);
    runs.iter().skip(1).any(|run| run.barrier) || runs.iter().any(|run| encoded(run) == Some(true))
}

/// Records the range kernel's `pipeline` over each of `blocks`, its address with its commands,
/// between two global barriers.
fn record_range(
    building: &mut Building,
    core: &Core,
    pipeline: ash::vk::Pipeline,
    blocks: &[(u64, u32)],
) -> Result<(), Error> {
    let command = building.paying_command()?;
    building.order(command, &[], Metric::OtherBarriers);
    building.wrote_memory();
    for &(block, commands) in blocks {
        let push = block.to_le_bytes();
        // SAFETY: the command buffer is the current segment's and records outside any rendering;
        // the pipeline is the device's, of its layout, the kernel's push field lies in the layout's
        // one push range, of `PUSH_STAGES`, and its block in the ring, which the command buffer
        // keeps until it retires, as it does the records and the range.
        unsafe {
            building.bind_compute(core, command, (pipeline, Size::Whole, false));
            if building.push_needed(&push) {
                (core.device).cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
            }
            core.device.cmd_dispatch(command, commands, 1, 1);
        }
    }
    building.order(command, &[], Metric::OtherBarriers);
    building.hazards().restart(true);
    Ok(())
}

/// Puts in `passes` those of `run` under `state`: commands of what `encoded` and the CPU's `own`
/// say, those of the state of word `only` alone where they may be of others, whose buffers are the
/// encoder's where `inherits`. None where they may be of others and functions encode no size this
/// one runs. Answers whether one may be of a size, or take a length, that a function found as it
/// ran, which is looked at where `found`.
///
/// Err: as [`ComputeCommandEncoder::execute_commands_in_buffer`] for the state.
fn encoded_passes<'a>(
    (run, inherits, found): (&'a Run, bool, bool),
    (encoded, own, only): (&Encoded, Dispatched, Option<u32>),
    state: &ComputePipelineState,
    passes: &mut Vec<Pass<'a>>,
) -> Result<bool, Error> {
    let tiles = tiled(state, inherits)?;
    let interface = &state.inner.compiled.whole.interface;
    let memory = !interface.threadgroups.is_empty();
    let (mut sizes, more) = encoded.runs(&own, tiles, memory, found);
    let several = sizes.len() > 1 || more;
    // Of several, one past the state's threads is another kernel's, or of a branch not taken:
    // Metal defines no such command of this state.
    let fits = |of: &Dispatched| match of.size {
        Some(size) => size_checked(interface, size).is_ok(),
        None => true,
    };
    if only.is_some() || more || sizes.iter().any(fits) {
        sizes.retain(fits);
    }
    passes.extend(sizes.into_iter().map(|dispatched| {
        let size = dispatched.size.and_then(pack_nominal);
        Pass {
            run,
            dispatched,
            tiles,
            only: (size.filter(|_| several), only),
        }
    }));
    Ok(more)
}

/// Whether the commands that run `state`, whose buffers are the encoder's where `inherits`, run in
/// tiles of their grids.
///
/// Err: as [`ComputeCommandEncoder::execute_commands_in_buffer`] for the state.
fn tiled(state: &ComputePipelineState, inherits: bool) -> Result<bool, Error> {
    Ok(in_tiles(&commands_content(state, inherits)?.form))
}

/// The content of `state` that runs commands, whose buffers are the encoder's where `inherits`.
///
/// Err: as [`ComputeCommandEncoder::execute_commands_in_buffer`] for the state.
pub(crate) fn commands_content(
    state: &ComputePipelineState,
    inherits: bool,
) -> Result<Arc<Compiled>, Error> {
    if !state.support_indirect_command_buffers() {
        return Err(unflagged());
    }
    let interface = &state.inner.compiled.whole.interface;
    let sampler = |value| matches!(value, FieldValue::SamplerId(_));
    let arguments =
        !interface.textures.is_empty() || (interface.fields.iter()).any(|f| sampler(f.value));
    if !inherits && arguments {
        return Err(refused(IndirectCommandsKind::DispatchInput));
    }
    (state.inner.commands_content(true)?).ok_or_else(unflagged)
}

//! Commands of an indirect command buffer the CPU encodes
//! (`-[MTLIndirectCommandBuffer indirectRenderCommandAtIndex:]`, `resetWithRange:`; the dispatches
//! are `crate::encoded_dispatch`'s).
//!
//! The commands' records lie in a Private block (`crate::indirect`), which only the GPU writes. A
//! call here writes the fields it sets into bytes the device holds for the buffer, and the next
//! commit, whichever command buffer's, writes them into the records in its upload, ahead of every
//! command buffer committed after the call: one `vkCmdUpdateBuffer` for each run of bytes set, at
//! most 65,536 bytes each. A field no call set keeps what the records hold, so a kernel's
//! encoding of a command's draw and the CPU's of its buffers are both there. Each field is
//! written as a kernel's encoding writes it (the translator's `lower/access/icb.rs`).

use std::collections::btree_map::{BTreeMap, Entry};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use metal2vulkan::metal::{IndexType, PrimitiveType};
use metal2vulkan::pipeline::IndirectDrawLayout;

use crate::buffer::{Buffer, BufferObject};
use crate::command_states::{set_length, strips, Meshed, Primitives, StripIndices};
use crate::device::{lock, Core};
use crate::encoder::{attribute_stride, BUFFER_SLOTS};
use crate::error::{Error, Gap, IndirectCommandsKind, Refusal};
use crate::indirect::{IndirectCommandBuffer, Records, WeakCommands};
use crate::mesh_draw::{command_draw, launch, Launch, MeshGrid};
use crate::pipeline::address_word;
use crate::render::RenderPipelineState;
use crate::render_encoder::{IndexBuffer, PatchIndexBuffers};
use crate::submit::Held;

/// The words the largest command holds, a mesh draw (`IndirectMeshLayout::stride`), with those past
/// the last command.
const WORDS: usize = 222;

/// The most bytes one `vkCmdUpdateBuffer` takes.
const UPDATE_BYTES: usize = 65_536;

/// The bytes the CPU set of one command, those that lie past the last command
/// (`Records::strips`) behind the rest, and which of its 4-byte words they are.
struct Record {
    bytes: Vec<u8>,
    set: [bool; WORDS],
}

/// What the CPU set of a buffer's commands since the last commit.
struct Pending {
    /// The buffer, which its handles keep, and each command buffer that uses it until its commit.
    /// Past the last of them the bytes its records lay in may be another resource's, and nothing
    /// is written there.
    buffer: WeakCommands,
    /// By the command's index.
    records: BTreeMap<u32, Record>,
}

/// The buffers whose commands the CPU set since the last commit, each by its records' device
/// address.
#[derive(Default)]
struct Buffers {
    pending: BTreeMap<u64, Pending>,
    /// The address of the one a commit took and records, until it is recorded or another buffer is
    /// made at the address: what was set of it goes back to `pending` where the recording fails.
    recording: Option<u64>,
}

/// A device's buffers whose commands the CPU set since the last commit.
#[derive(Default)]
pub(crate) struct Encoded {
    /// Whether `buffers` holds one, or a commit records one, which a commit looks at without the
    /// lock.
    any: AtomicBool,
    buffers: Mutex<Buffers>,
    /// Held by the commit that writes the commands into their records, from its first buffer to its
    /// last: another that finds `any` waits for it, so that what was set before a commit lies in an
    /// upload ahead of it, whichever commit takes it. The encoding calls take `buffers` alone.
    writing: Mutex<()>,
    /// For the device tests: called by a commit that took what was set of a buffer, before it
    /// records it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) taken: Mutex<Option<Hook>>,
    /// For the device tests: a commit waited for another that was writing commands.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) waited: AtomicBool,
}

/// What a device test runs at a place of the runtime's: [`Encoded::upload`], a commit
/// (`Work::commit_let_go`) or a submission (`Work::handed_over`).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) type Hook = Arc<dyn Fn() + Send + Sync>;

/// Runs `hook`'s, where a test set one, off its lock.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn at(hook: &Mutex<Option<Hook>>) {
    let hook = lock(hook).clone();
    if let Some(hook) = hook {
        hook();
    }
}

impl Encoded {
    /// Writes `fields`, each its offset in a command and its bytes (whole words), into commands
    /// `range` of `buffer`: past the stride, those that lie past the last command.
    pub(crate) fn write(
        &self,
        buffer: &IndirectCommandBuffer,
        range: Range<u32>,
        fields: &[(u32, &[u8])],
    ) {
        let layout = buffer.layout();
        let mut buffers = lock(&self.buffers);
        let pending = (buffers.pending)
            .entry(buffer.gpu_resource_id())
            .or_insert_with(|| Pending {
                buffer: buffer.downgrade(),
                records: BTreeMap::new(),
            });
        for command in range {
            let record = pending.records.entry(command).or_insert_with(|| Record {
                bytes: vec![0; (layout.stride() + layout.strip_bytes()) as usize],
                set: [false; WORDS],
            });
            for &(at, bytes) in fields {
                let at = at as usize;
                record.bytes[at..at + bytes.len()].copy_from_slice(bytes);
                record.set[at / 4..(at + bytes.len()) / 4].fill(true);
            }
        }
        self.any.store(true, Ordering::Release);
    }

    /// Forgets what was set of a buffer whose records lay at `address`, where another is made.
    pub(crate) fn forget(&self, address: u64) {
        if self.any.load(Ordering::Acquire) {
            let mut buffers = lock(&self.buffers);
            buffers.pending.remove(&address);
            buffers.recording.take_if(|recording| *recording == address);
        }
    }

    /// Writes what the CPU set of each buffer's commands into its records, in the upload of the
    /// commit that calls it, ordered after the upload's earlier writes of them. Where another commit
    /// is writing some, the call returns once those are in an upload too.
    ///
    /// Err: as [`Work::write`](crate::submit::Work::write): nothing of the buffer it was recording
    /// is written, and what was set of it waits for the next commit, under what was set since.
    pub(crate) fn upload(&self, core: &Core) -> Result<(), Error> {
        // Past a loss the command buffer ends as it is committed, and nothing executes.
        if !self.any.load(Ordering::Acquire) || core.work.lock().lost() {
            return Ok(());
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if self.writing.try_lock().is_err() {
            self.waited.store(true, Ordering::SeqCst);
        }
        let _writing = lock(&self.writing);
        loop {
            // Off the lock while it records, which may wait for the GPU.
            let (address, pending) = {
                let mut buffers = lock(&self.buffers);
                let first = buffers.pending.pop_first();
                buffers.recording = first.as_ref().map(|&(address, _)| address);
                let Some(first) = first else {
                    self.any.store(false, Ordering::Release);
                    return Ok(());
                };
                first
            };
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            at(&self.taken);
            if let Err(error) = pending.record(core) {
                let mut buffers = lock(&self.buffers);
                if buffers.recording.take().is_some() {
                    match buffers.pending.entry(address) {
                        Entry::Vacant(entry) => {
                            entry.insert(pending);
                        }
                        Entry::Occupied(mut entry) => entry.get_mut().over(pending),
                    }
                }
                return Err(error);
            }
        }
    }
}

impl Pending {
    /// Takes the words `earlier`, set of the same buffer before these, holds and these do not.
    fn over(&mut self, earlier: Pending) {
        for (command, earlier) in earlier.records {
            match self.records.entry(command) {
                Entry::Vacant(entry) => {
                    entry.insert(earlier);
                }
                Entry::Occupied(mut entry) => {
                    let record = entry.get_mut();
                    let words = (record.bytes.as_chunks_mut::<4>().0.iter_mut())
                        .zip(earlier.bytes.as_chunks::<4>().0)
                        .zip(record.set.iter_mut().zip(earlier.set));
                    for ((word, held), (set, earlier)) in words {
                        if earlier && !*set {
                            (*word, *set) = (*held, true);
                        }
                    }
                }
            }
        }
    }

    /// The runs of bytes set of `buffer`'s commands, in order: each its first byte's offset in the
    /// block and its bytes.
    fn runs(&self, buffer: &IndirectCommandBuffer) -> Vec<(u64, Vec<u8>)> {
        let mut runs: Vec<(u64, Vec<u8>)> = Vec::new();
        let layout = buffer.layout();
        let stride = layout.stride() as usize / 4;
        // The records', then what lies past the last of them.
        for strips in [false, true] {
            let part = match strips {
                false => 0..stride,
                true => stride..stride + layout.strip_bytes() as usize / 4,
            };
            for (&command, record) in &self.records {
                let place = match strips {
                    false => layout.command(command),
                    true => layout.strips(buffer.size(), command),
                };
                let first = buffer.offset() + place;
                let mut word = part.start;
                for set in record.set[part.clone()].chunk_by(|a, b| a == b) {
                    let end = word + set.len();
                    if set[0] {
                        let at = first + 4 * (word - part.start) as u64;
                        let bytes = &record.bytes[4 * word..4 * end];
                        match runs.last_mut() {
                            Some((start, run)) if *start + run.len() as u64 == at => {
                                run.extend_from_slice(bytes);
                            }
                            _ => runs.push((at, bytes.to_vec())),
                        }
                    }
                    word = end;
                }
            }
        }
        runs
    }

    /// Records the runs into the upload, where anything still keeps the buffer.
    ///
    /// Err: as [`Work::write`](crate::submit::Work::write).
    fn record(&self, core: &Core) -> Result<(), Error> {
        let Some(buffer) = self.buffer.upgrade() else {
            return Ok(());
        };
        let runs = self.runs(&buffer);
        let block = buffer.block();
        let (Some((start, _)), Some((last, run))) = (runs.first(), runs.last()) else {
            return Ok(());
        };
        let written = (&**block, *start, last + run.len() as u64);
        let held = [Held::Block(Arc::clone(block))];
        let (records, base) = block.memory.range(0);
        core.work
            .write(core, None, written, held, |device, upload| {
                for (start, run) in &runs {
                    for (n, bytes) in run.chunks(UPDATE_BYTES).enumerate() {
                        let at = base + start + (n * UPDATE_BYTES) as u64;
                        // SAFETY: the upload is recording and keeps the block, which holds the
                        // buffer's records and so every run of them, each of whole 4-byte words.
                        unsafe { device.cmd_update_buffer(upload, records, at, bytes) };
                    }
                }
            })
    }
}

impl IndirectCommandBuffer {
    /// `indirectRenderCommandAtIndex:`: command `index`, which the CPU encodes.
    ///
    /// Err: [`Refusal::CommandKind`] for a buffer of dispatches; [`Refusal::CommandRange`] for an
    /// index past the buffer's commands.
    pub fn indirect_render_command(&self, index: u32) -> Result<IndirectRenderCommand, Error> {
        if self.dispatches().is_ok() {
            return Err(Error::Refused(Refusal::CommandKind));
        }
        if index >= self.size() {
            return Err(Error::Refused(Refusal::CommandRange));
        }
        Ok(IndirectRenderCommand {
            buffer: self.clone(),
            index,
        })
    }

    /// `resetWithRange:`: commands `range` reset, each running nothing with every slot bound to
    /// nothing, for every command buffer committed after the call.
    ///
    /// Err: [`Refusal::CommandRange`] for a range past the buffer's commands.
    pub fn reset(&self, range: Range<u32>) -> Result<(), Error> {
        if range.start > range.end || range.end > self.size() {
            return Err(Error::Refused(Refusal::CommandRange));
        }
        self.states().reset(range.clone());
        self.written_reset(range);
        Ok(())
    }
}

impl IndirectCommandBuffer {
    /// The records of its commands name the pipeline states the CPU set, from here on
    /// (`CommandStates::name`): the next commit's upload writes those set so far, ahead of all a
    /// command buffer not yet committed records.
    pub(crate) fn names_states(&self) {
        let alike = |a: &Option<RenderPipelineState>, b: &Option<RenderPipelineState>| match (a, b)
        {
            (Some(a), Some(b)) => a.is(b),
            (a, b) => a.is_none() && b.is_none(),
        };
        self.states().name(|states| {
            let mut first = 0;
            for run in states.chunk_by(alike) {
                let range = first..first + run.len() as u32;
                first = range.end;
                if let Some(state) = &run[0] {
                    self.name_state(range, state);
                }
            }
        });
    }

    /// Writes the word of `state` into the records of commands `range`.
    fn name_state(&self, range: Range<u32>, state: &RenderPipelineState) {
        state.named();
        let word = state.command_word().to_le_bytes();
        (self.encoded()).write(self, range, &[(self.layout().state(), &word)]);
    }

    /// Writes commands `range` as a reset leaves them: a render command's record names no pipeline
    /// state either, where it names one at all.
    fn written_reset(&self, range: Range<u32>) {
        let layout = self.layout();
        let command = layout.reset_command(self.nil());
        let fields = [(0, &command[..]), (layout.state(), &[0u8; 4][..])];
        let own = layout.strip_bytes() != 0 && self.states().names();
        let fields = &fields[..1 + usize::from(own)];
        self.encoded().write(self, range, fields);
    }

    /// The device address `offset` bytes into `buffer`, which one of its commands names.
    ///
    /// Err: [`Refusal::OtherDevice`].
    pub(crate) fn address_in(&self, buffer: &Buffer, offset: u64) -> Result<u64, Error> {
        if !buffer.is_of(self.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        Ok(BufferObject::gpu_address(buffer).wrapping_add(offset))
    }
}

/// `MTLIndirectRenderCommand`: one command of an [`IndirectCommandBuffer`], which the CPU encodes
/// ([`IndirectCommandBuffer::indirect_render_command`]).
///
/// Each call sets its fields for every command buffer committed after it, and leaves the rest of
/// the command as the CPU or the GPU encoded it, as Metal's writes of a command do. The handle
/// keeps the indirect command buffer. As with Metal, nothing keeps the buffers a command names:
/// the program does, until every command buffer that executes the command has completed. Commands
/// a command buffer in flight executes are the program's to leave alone.
///
/// Metal's setters of render states (`setDepthStencilState:` and the others) have no counterpart:
/// a command draws with the executing encoder's. A command of a buffer of mesh draws takes a mesh
/// draw's calls and [`set_fragment_buffer`](Self::set_fragment_buffer), and one of another the rest:
/// a call of the other kind is [`Refusal::CommandKind`].
#[derive(Clone)]
pub struct IndirectRenderCommand {
    buffer: IndirectCommandBuffer,
    index: u32,
}

/// The patches of a command's patch draw: the counts Metal's calls take as arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandPatches {
    /// The call's first argument, the control points per patch, which a function that states no
    /// count of them reads, as
    /// [`RenderCommandEncoder::draw_patches`](crate::RenderCommandEncoder::draw_patches) has it.
    pub number_of_patch_control_points: u32,
    /// `patchStart`.
    pub patch_start: u32,
    /// `patchCount`.
    pub patch_count: u32,
    /// `instanceCount`.
    pub instance_count: u32,
    /// `baseInstance`.
    pub base_instance: u32,
}

/// The tessellation factors a command's patch draw reads: `tessellationFactorBuffer`,
/// `tessellationFactorBufferOffset` and `tessellationFactorBufferInstanceStride`.
#[derive(Clone, Copy)]
pub struct CommandFactors<'a> {
    /// `tessellationFactorBuffer`.
    pub buffer: &'a Buffer,
    /// `tessellationFactorBufferOffset`.
    pub offset: u64,
    /// `tessellationFactorBufferInstanceStride`, which Metal reads only under a per-instance
    /// factor step function, and an execution does not read.
    pub instance_stride: u64,
}

impl IndirectRenderCommand {
    /// Writes `fields` into the command.
    fn write(&self, fields: &[(u32, &[u8])]) {
        let encoded = self.buffer.encoded();
        encoded.write(&self.buffer, self.index..self.index + 1, fields);
    }

    /// Its record's layout, of a draw of primitives or patches.
    ///
    /// Err: [`Refusal::CommandKind`] for a command of a buffer of mesh draws.
    fn layout(&self) -> Result<IndirectDrawLayout, Error> {
        self.buffer.check_draws()
    }

    /// The device address `offset` bytes into `buffer`.
    ///
    /// Err: [`Refusal::OtherDevice`].
    fn address(&self, buffer: &Buffer, offset: u64) -> Result<u64, Error> {
        self.buffer.address_in(buffer, offset)
    }

    /// The address of indices of `size` bytes each, `offset` bytes into `buffer`, `count` of them
    /// inside it.
    ///
    /// Err: [`Refusal::OtherDevice`], [`Refusal::IndexBufferOffset`].
    fn indices(&self, buffer: &Buffer, offset: u64, size: u64, count: u32) -> Result<u64, Error> {
        let address = self.address(buffer, offset)?;
        let end = (u64::from(count).checked_mul(size)).and_then(|bytes| offset.checked_add(bytes));
        if !offset.is_multiple_of(size) || end.is_none_or(|end| end > buffer.length()) {
            return Err(Error::Refused(Refusal::IndexBufferOffset {
                offset,
                length: buffer.length(),
            }));
        }
        Ok(address)
    }

    /// Writes `buffer`, or the nil buffer, at the word `at` gives slot `index`, one of `count` a
    /// command holds of its function.
    ///
    /// Err: [`Refusal::OtherDevice`], [`Refusal::BufferIndex`].
    fn set_buffer(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        (index, count): (u32, u32),
        at: impl Fn(u32) -> u32,
    ) -> Result<(), Error> {
        if index >= count {
            return Err(Error::Refused(Refusal::BufferIndex { index }));
        }
        let address = match buffer {
            Some(buffer) => self.address(buffer, offset)?,
            None => self.buffer.nil(),
        };
        let word = address_word(address).to_le_bytes();
        self.write(&[(at(index), &word)]);
        Ok(())
    }

    /// `setRenderPipelineState:`: the state the command draws with in every execution encoded after
    /// the call, of a buffer made without `inheritPipelineState`. The buffer keeps the state until
    /// the command is given another or the CPU resets it, and a command buffer that executes the
    /// command keeps it until it completes. Metal draws with the state a command has when the GPU
    /// reaches it, so the state of a command that a command buffer that may run after the call
    /// executes or copies does not change
    /// (the known gaps in docs/runtime/INDIRECT-COMMAND-BUFFERS.md). A reset or a draw a function
    /// or a blit encodes leaves the command its state.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's state;
    /// [`Refusal::InheritedPipelineState`] for a buffer whose commands inherit the encoder's;
    /// [`Refusal::MeshDraw`] for a mesh render pipeline state on a command that is no mesh draw, and
    /// for a state of a vertex function on one that is; [`Gap::IndirectCommandBuffers`] of
    /// [`IndirectCommandsKind::UnflaggedState`] for a state made without
    /// `supportIndirectCommandBuffers`, and of [`IndirectCommandsKind::StateAfterExecution`] for
    /// another state than the command has while such a command buffer reads it.
    pub fn set_render_pipeline_state(&self, state: &RenderPipelineState) -> Result<(), Error> {
        if !state.is_of(self.buffer.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let states = self.buffer.states();
        if states.inherits() {
            return Err(Error::Refused(Refusal::InheritedPipelineState));
        }
        let compiled = &state.inner.compiled;
        let meshes = self.buffer.meshes().is_ok();
        if compiled.mesh.is_some() != meshes {
            return Err(Error::Refused(Refusal::MeshDraw));
        }
        let flagged = match meshes {
            true => compiled.reads_mesh_records(),
            false => compiled.draws.addresses.whole,
        };
        if !flagged {
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::UnflaggedState,
            }));
        }
        if states.set(self.index, state)? {
            self.buffer.name_state(self.index..self.index + 1, state);
        }
        Ok(())
    }

    /// `setVertexBuffer:offset:atIndex:`. `None` unbinds the slot, which then reads zeros, as an
    /// address of a nil buffer a kernel's encoding writes does.
    ///
    /// Err: [`Refusal::BufferIndex`] for an index at or past the descriptor's
    /// `maxVertexBufferBindCount`; [`Refusal::OtherDevice`] for another device's buffer;
    /// [`Refusal::CommandKind`] for a command of a buffer of mesh draws.
    pub fn set_vertex_buffer(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.bind_vertex_buffer(buffer, offset, 0, index)
    }

    /// `setVertexBuffer:offset:attributeStride:atIndex:`: [`set_vertex_buffer`](Self::set_vertex_buffer)
    /// with `stride`, at which the vertex descriptor's layout of `MTLBufferLayoutStrideDynamic`
    /// whose buffer index is `index` fetches its elements, its low 32 bits, as
    /// [`RenderCommandEncoder::set_vertex_buffer_with_attribute_stride`](crate::RenderCommandEncoder::set_vertex_buffer_with_attribute_stride)
    /// has it. A layout at the slot reads a stride of 0 after `set_vertex_buffer`. The command's
    /// record holds the stride, which the vertex function reads.
    ///
    /// Err: as [`set_vertex_buffer`](Self::set_vertex_buffer); [`Refusal::CommandAttributeStride`]
    /// for a buffer made without `supportDynamicAttributeStride`.
    pub fn set_vertex_buffer_with_attribute_stride(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        if !self.buffer.takes_strides() {
            return Err(Error::Refused(Refusal::CommandAttributeStride));
        }
        self.bind_vertex_buffer(buffer, offset, attribute_stride(stride), index)
    }

    /// Binds `buffer` at `offset` with `stride` at vertex slot `index`.
    fn bind_vertex_buffer(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        stride: u32,
        index: u32,
    ) -> Result<(), Error> {
        let layout = self.layout()?;
        let at = |slot| layout.vertex_slot(slot);
        self.set_buffer(buffer, offset, (index, layout.vertex_slots()), at)?;
        if layout.holds_strides() {
            self.write(&[(layout.vertex_stride(index), &stride.to_le_bytes())]);
        }
        Ok(())
    }

    /// Sets what the command's draw assembles.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`].
    fn set_primitives(&self, primitives: Primitives) -> Result<(), Error> {
        let command = (self.index, self.buffer.size());
        let first = (self.buffer.states()).set_primitives(command, primitives)?;
        self.buffer.keeps(first);
        Ok(())
    }

    /// `setFragmentBuffer:offset:atIndex:`, as [`set_vertex_buffer`](Self::set_vertex_buffer).
    ///
    /// Err: [`Refusal::BufferIndex`] for an index at or past the descriptor's
    /// `maxFragmentBufferBindCount`; [`Refusal::OtherDevice`] for another device's buffer.
    pub fn set_fragment_buffer(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        match self.buffer.layout() {
            Records::Meshes(_) => self.set_mesh_command_buffer(2, buffer, offset, index),
            _ => {
                let layout = self.layout()?;
                let at = |slot| layout.fragment_slot(slot);
                self.set_buffer(buffer, offset, (index, layout.fragment_slots()), at)
            }
        }
    }

    /// `setObjectBuffer:offset:atIndex:`, of a mesh draw, as
    /// [`set_vertex_buffer`](Self::set_vertex_buffer) binds a vertex function's.
    ///
    /// Err: [`Refusal::BufferIndex`] for an index at or past the descriptor's
    /// `maxObjectBufferBindCount`; [`Refusal::OtherDevice`] for another device's buffer;
    /// [`Refusal::CommandKind`] for a command of a buffer of other draws.
    pub fn set_object_buffer(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_mesh_command_buffer(0, buffer, offset, index)
    }

    /// `setMeshBuffer:offset:atIndex:`, as [`set_object_buffer`](Self::set_object_buffer), under
    /// the descriptor's `maxMeshBufferBindCount`.
    pub fn set_mesh_buffer(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_mesh_command_buffer(1, buffer, offset, index)
    }

    /// Binds `buffer` at slot `index` of function `of` of a mesh draw
    /// (`IndirectMeshLayout::slot`).
    ///
    /// Err: as [`set_object_buffer`](Self::set_object_buffer).
    fn set_mesh_command_buffer(
        &self,
        of: usize,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        let layout = self.buffer.meshes()?;
        let count = layout.slots()[of];
        self.set_buffer(buffer, offset, (index, count), |slot| layout.slot(of, slot))
    }

    /// `setObjectThreadgroupMemoryLength:atIndex:`, of a mesh draw, as
    /// [`RenderCommandEncoder::set_object_threadgroup_memory_length`](crate::RenderCommandEncoder::set_object_threadgroup_memory_length)
    /// says. The encoder's own lengths reach no command. Neighbouring commands of different lengths
    /// are different executions ([`Metrics::indirect_state_runs`](crate::Metrics::indirect_state_runs)).
    ///
    /// Err: [`Refusal::BufferIndex`] for an index at or past the descriptor's
    /// `maxObjectThreadgroupMemoryBindCount` or 31; [`Refusal::CommandKind`] for a command of a
    /// buffer of other draws; [`Gap::IndirectCommandBuffers`] of
    /// [`IndirectCommandsKind::StateAfterExecution`] for another length than the index has while a
    /// command buffer that may run after the call executes or copies the command.
    pub fn set_object_threadgroup_memory_length(
        &self,
        length: u32,
        index: u32,
    ) -> Result<(), Error> {
        self.buffer.meshes()?;
        if index >= self.buffer.threadgroup_slots().min(BUFFER_SLOTS) {
            return Err(Error::Refused(Refusal::BufferIndex { index }));
        }
        let change = |meshed: &mut Meshed| set_length(&mut meshed.lengths, length, index);
        self.buffer.states().mesh(self.index, change)
    }

    /// `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`, of a buffer
    /// whose types hold a mesh draw's: what
    /// [`RenderCommandEncoder::draw_mesh_threadgroups`](crate::RenderCommandEncoder::draw_mesh_threadgroups)
    /// draws, with the state, the buffers and the object threadgroup memory of the command. Its
    /// threadgroups are checked at an execution, as that call checks them.
    ///
    /// Err: [`Refusal::CommandKind`] for a command of a buffer of other draws;
    /// [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::StateAfterExecution`] for other
    /// sizes of threadgroup than the command has while a command buffer that may run after the call
    /// executes or copies it.
    pub fn draw_mesh_threadgroups(
        &self,
        threadgroups_per_grid: [u32; 3],
        threads_per_object_threadgroup: [u32; 3],
        threads_per_mesh_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        let sizes = [threads_per_object_threadgroup, threads_per_mesh_threadgroup];
        self.draw_mesh(MeshGrid::Threadgroups(threadgroups_per_grid), sizes)
    }

    /// `drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`, as
    /// [`draw_mesh_threadgroups`](Self::draw_mesh_threadgroups) over the threads that
    /// [`RenderCommandEncoder::draw_mesh_threads`](crate::RenderCommandEncoder::draw_mesh_threads)
    /// draws.
    ///
    /// Err: as [`draw_mesh_threadgroups`](Self::draw_mesh_threadgroups).
    pub fn draw_mesh_threads(
        &self,
        threads_per_grid: [u32; 3],
        threads_per_object_threadgroup: [u32; 3],
        threads_per_mesh_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        let sizes = [threads_per_object_threadgroup, threads_per_mesh_threadgroup];
        self.draw_mesh(MeshGrid::Threads(threads_per_grid), sizes)
    }

    /// A mesh draw of `grid` at the object and mesh threadgroup sizes `[object, mesh]`.
    ///
    /// Err: as [`draw_mesh_threadgroups`](Self::draw_mesh_threadgroups).
    fn draw_mesh(&self, grid: MeshGrid, [object, mesh]: [[u32; 3]; 2]) -> Result<(), Error> {
        let layout = self.buffer.meshes()?;
        let draw = command_draw(grid, object, mesh);
        let objects = draw.objects;
        let limits = &self.buffer.core().translator.profile().limits().mesh;
        let most = (
            limits.max_task_work_group_count,
            limits.max_task_work_group_total_count,
        );
        // Of no threadgroup, or as many as one draw of the device launches.
        let launches = objects.contains(&0)
            || matches!(launch(objects, most), Ok(Launch::Direct(groups)) if groups == objects);
        self.buffer.states().mesh(self.index, |meshed| {
            meshed.sizes = Some([object, mesh]);
            meshed.beyond = (!launches).then_some(objects);
        })?;
        self.write(&[(0, &draw.regions), (layout.counts(), &draw.counts)]);
        Ok(())
    }

    /// `setBarrier`: the command draws after every draw before it in its encoder, and sees what they
    /// wrote, as after [`RenderCommandEncoder::memory_barrier`](crate::RenderCommandEncoder::memory_barrier).
    /// It begins an execution of its own on the device
    /// ([`Metrics::indirect_state_runs`](crate::Metrics::indirect_state_runs)), and where a draw
    /// before it wrote memory the rendering ends there. Metal's API validation takes the call on a
    /// buffer of mesh draws alone, and plain Metal on any.
    ///
    /// Err: [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::StateAfterExecution`] for a
    /// command without one while a command buffer that may run after the call executes or copies
    /// it.
    pub fn set_barrier(&self) -> Result<(), Error> {
        self.barrier(true)
    }

    /// `clearBarrier`: takes back [`set_barrier`](Self::set_barrier).
    ///
    /// Err: as [`set_barrier`](Self::set_barrier), for a command that has one.
    pub fn clear_barrier(&self) -> Result<(), Error> {
        self.barrier(false)
    }

    /// Gives the command a barrier, or takes it away.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`].
    fn barrier(&self, barrier: bool) -> Result<(), Error> {
        let command = (self.index, self.buffer.size());
        let first = self.buffer.states().set_barrier(command, barrier)?;
        self.buffer.keeps(first);
        Ok(())
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`, which an execution of
    /// a buffer whose types hold [`IndirectCommandType::DRAW`](crate::IndirectCommandType::DRAW)
    /// draws. Commands of different primitive types are different executions on the device
    /// ([`Metrics::indirect_state_runs`](crate::Metrics::indirect_state_runs)).
    ///
    /// Err: [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::StateAfterExecution`] for
    /// another primitive type than the command draws (triangles, until a call names another) while
    /// a command buffer that may run after the call executes or copies it; [`Refusal::CommandKind`]
    /// for a command of a buffer of mesh draws.
    pub fn draw_primitives(
        &self,
        primitive_type: PrimitiveType,
        vertex_start: u32,
        vertex_count: u32,
        instance_count: u32,
        base_instance: u32,
    ) -> Result<(), Error> {
        let layout = self.layout()?;
        self.set_primitives(Primitives::new(primitive_type))?;
        let [low, high] = halves(self.buffer.nil());
        let ([points, lines, triangles], strips) = type_words(primitive_type);
        // A reset's index token, the lists' words and the indexed draw's count, which follow one
        // another.
        let uint32 = IndirectDrawLayout::INDEX_UINT32;
        let rest = words([low, high, 0, uint32, points, lines, triangles, 0]);
        let draw = words([vertex_count, instance_count, vertex_start, base_instance]);
        self.write(&[
            (layout.index(), rest.as_flattened()),
            (layout.plain_draw(), draw.as_flattened()),
            (layout.stride(), words(strips).as_flattened()),
        ]);
        Ok(())
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:`
    /// which an execution of a buffer whose types hold
    /// [`IndirectCommandType::DRAW_INDEXED`](crate::IndirectCommandType::DRAW_INDEXED) draws. A
    /// strip restarts at the all-ones index of its index type, as Metal's. Commands of strips whose
    /// indices are of two types or lie in two blocks are different executions on the device, as
    /// those of two primitive types are, and a strip's index type and block are set when its
    /// primitive type is. The command does not keep the index buffer, as Metal's does not: a strip
    /// whose index buffer's block is gone when an execution of it is encoded draws nothing, where
    /// Metal defines nothing.
    ///
    /// Err: as [`draw_primitives`](Self::draw_primitives); [`Refusal::IndexBufferOffset`] for an
    /// offset that is not a multiple of the index size, or indices past the buffer's end;
    /// [`Refusal::ArgumentPlace`] for a strip's indices at a byte of their block that is no
    /// multiple of the index size;
    /// [`Refusal::OtherDevice`] for another device's buffer.
    pub fn draw_indexed_primitives(
        &self,
        primitive_type: PrimitiveType,
        index_count: u32,
        indices: IndexBuffer<'_>,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    ) -> Result<(), Error> {
        let layout = self.layout()?;
        let strip = strips(primitive_type);
        let (size, ty) = match indices.index_type {
            IndexType::UInt16 => (2, IndirectDrawLayout::INDEX_UINT16),
            IndexType::UInt32 => (4, IndirectDrawLayout::INDEX_UINT32),
        };
        let address = self.indices(indices.buffer, indices.offset, size, index_count)?;
        let mut primitives = Primitives::new(primitive_type);
        // The draw's first index: a strip's in the index buffer its execution binds, any other's in
        // the one its token names.
        let mut first = 0;
        if strip {
            let (_, place) = indices.buffer.argument_place(indices.offset, size)?;
            let (block, _) = indices.buffer.reached();
            let block = Arc::downgrade(block);
            let (bound, at) = StripIndices::of(indices.index_type, block, place);
            (primitives.indices, first) = (Some(bound), at);
        }
        self.set_primitives(primitives)?;
        let [low, high] = halves(address);
        let ([points, lines, triangles], strips) = type_words(primitive_type);
        // The index token, the lists' words, the draw and the plain draw's count, which follow one
        // another.
        let draw = words([
            low,
            high,
            index_count.wrapping_mul(size as u32),
            ty,
            points,
            lines,
            triangles,
            index_count,
            instance_count,
            first,
            base_vertex as u32,
            base_instance,
            0,
        ]);
        self.write(&[
            (layout.index(), draw.as_flattened()),
            (layout.stride(), words(strips).as_flattened()),
        ]);
        Ok(())
    }

    /// `drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:baseInstance:tessellationFactorBuffer:tessellationFactorBufferOffset:tessellationFactorBufferInstanceStride:`,
    /// which an execution of a buffer whose types hold
    /// [`IndirectCommandType::DRAW_PATCHES`](crate::IndirectCommandType::DRAW_PATCHES) draws.
    ///
    /// Err: [`Refusal::PatchIndexBufferOffset`] for patch indices off a multiple of 4;
    /// [`Refusal::TessellationFactorOffset`] for factors at an odd byte;
    /// [`Refusal::OtherDevice`] for another device's buffer; [`Refusal::CommandKind`] for a command
    /// of a buffer of mesh draws.
    pub fn draw_patches(
        &self,
        patches: CommandPatches,
        patch_index_buffer: Option<(&Buffer, u64)>,
        factors: CommandFactors<'_>,
    ) -> Result<(), Error> {
        self.patches(patches, [patch_index_buffer, None], factors)
    }

    /// `drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:tessellationFactorBuffer:tessellationFactorBufferOffset:tessellationFactorBufferInstanceStride:`,
    /// which an execution of a buffer whose types hold
    /// [`IndirectCommandType::DRAW_INDEXED_PATCHES`](crate::IndirectCommandType::DRAW_INDEXED_PATCHES)
    /// draws, as [`draw_patches`](Self::draw_patches). The control-point indices are of the
    /// executing pipeline state's type.
    ///
    /// Err: as [`draw_patches`](Self::draw_patches);
    /// [`Refusal::ControlPointIndexBufferOffset`] for control-point indices at an odd byte.
    pub fn draw_indexed_patches(
        &self,
        patches: CommandPatches,
        indices: PatchIndexBuffers<'_>,
        factors: CommandFactors<'_>,
    ) -> Result<(), Error> {
        let indices = [indices.patches, Some(indices.control_points)];
        self.patches(patches, indices, factors)
    }

    /// A patch draw of either kind.
    fn patches(
        &self,
        patches: CommandPatches,
        [patch_indices, control_points]: [Option<(&Buffer, u64)>; 2],
        factors: CommandFactors<'_>,
    ) -> Result<(), Error> {
        let factors_at = self.address(factors.buffer, factors.offset)?;
        if factors_at % 2 != 0 {
            return Err(Error::Refused(Refusal::TessellationFactorOffset {
                offset: factors.offset,
            }));
        }
        let patch_indices = match patch_indices {
            Some((_, offset)) if offset % 4 != 0 => {
                return Err(Error::Refused(Refusal::PatchIndexBufferOffset { offset }));
            }
            Some((buffer, offset)) => self.address(buffer, offset)?,
            None => 0,
        };
        let control_points = match control_points {
            Some((_, offset)) if offset % 2 != 0 => {
                return Err(Error::Refused(Refusal::ControlPointIndexBufferOffset {
                    offset,
                    index_size: 2,
                }));
            }
            Some((buffer, offset)) => Some(self.address(buffer, offset)?.to_le_bytes()),
            None => None,
        };
        let layout = self.layout()?;
        let factors_at = factors_at.to_le_bytes();
        let patch_indices = patch_indices.to_le_bytes();
        // Metal's call states no factor scale.
        let points = patches.number_of_patch_control_points.clamp(1, 32);
        let unscaled = IndirectDrawLayout::patch_word(1.0, points).to_le_bytes();
        let draw = words([
            patches.patch_count,
            patches.instance_count,
            patches.patch_start,
            patches.base_instance,
        ]);
        let mut fields: Vec<(u32, &[u8])> = vec![
            (layout.factors(), &factors_at),
            (layout.patch_indices(), &patch_indices),
            (layout.factor_scale(), &unscaled),
            (layout.draw(), draw.as_flattened()),
            (layout.plain_draw(), &[0; 4]),
        ];
        if let Some(control_points) = &control_points {
            fields.push((layout.control_point_indices(), control_points));
        }
        self.write(&fields);
        Ok(())
    }

    /// `reset`: the command draws nothing, with every slot bound to nothing at a stride of 0, no
    /// barrier and no pipeline state of its own.
    pub fn reset(&self) {
        let range = self.index..self.index + 1;
        self.buffer.states().reset(range.clone());
        self.buffer.written_reset(range);
    }
}

/// `words`, as a record holds them.
pub(crate) fn words<const N: usize>(words: [u32; N]) -> [[u8; 4]; N] {
    words.map(u32::to_le_bytes)
}

/// The words of the primitive types of a draw that names `primitive_type`
/// (`IndirectDrawLayout::draws`), of points, lines and triangles and of line and triangle strips.
fn type_words(primitive_type: PrimitiveType) -> ([u32; 3], [u32; 2]) {
    let word = |of: PrimitiveType| u32::from(of == primitive_type);
    let lists = [
        PrimitiveType::Point,
        PrimitiveType::Line,
        PrimitiveType::Triangle,
    ];
    let strips = [PrimitiveType::LineStrip, PrimitiveType::TriangleStrip];
    (lists.map(word), strips.map(word))
}

/// The words of `address`, the low one first.
fn halves(address: u64) -> [u32; 2] {
    [address as u32, (address >> 32) as u32]
}

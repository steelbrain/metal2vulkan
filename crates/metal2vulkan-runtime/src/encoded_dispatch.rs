//! Dispatches of an indirect command buffer the CPU encodes
//! (`-[MTLIndirectCommandBuffer indirectComputeCommandAtIndex:]`).
//!
//! A call writes the fields its record holds as `crate::encoded` says, and what the command's
//! kernel's pipeline is made for goes in the buffer's lists (`crate::command_states`), its state's
//! word in the record too (`IndirectDispatchLayout::state`). A record
//! holds a dispatch in the two forms a kernel may run in (`IndirectDispatchLayout`): the call that
//! encodes it does not know which, as the kernel may be the executing encoder's.

use metal2vulkan::pipeline::{
    grid_tile, nonuniform_region_bytes, region_bytes, IndirectDispatchLayout,
};

use crate::buffer::Buffer;
use crate::command_states::{set_length, Dispatched};
use crate::encoded::words;
use crate::encoder::{attribute_stride, imageblock_checked, Direct};
use crate::error::{Error, Gap, IndirectCommandsKind, Refusal};
use crate::indirect::IndirectCommandBuffer;
use crate::pipeline::{address_word, ComputePipelineState};
use crate::texture::Region;

impl IndirectCommandBuffer {
    /// `indirectComputeCommandAtIndex:`: command `index`, which the CPU encodes.
    ///
    /// Err: [`Refusal::CommandKind`] for a buffer of draws; [`Refusal::CommandRange`] for an index
    /// past the buffer's commands.
    pub fn indirect_compute_command(&self, index: u32) -> Result<IndirectComputeCommand, Error> {
        let layout = self.dispatches()?;
        if index >= self.size() {
            return Err(Error::Refused(Refusal::CommandRange));
        }
        Ok(IndirectComputeCommand {
            buffer: self.clone(),
            layout,
            index,
        })
    }
}

/// `MTLIndirectComputeCommand`: one command of an [`IndirectCommandBuffer`] of dispatches, which
/// the CPU encodes ([`IndirectCommandBuffer::indirect_compute_command`]).
///
/// Each call sets its fields for every command buffer committed after it, and leaves the rest of
/// the command as it was, as [`IndirectRenderCommand`](crate::IndirectRenderCommand)'s do. The
/// handle keeps the indirect command buffer. As with Metal, nothing keeps the buffers a command
/// names: the program does, until every command buffer that executes the command has completed.
#[derive(Clone)]
pub struct IndirectComputeCommand {
    buffer: IndirectCommandBuffer,
    layout: IndirectDispatchLayout,
    index: u32,
}

impl IndirectComputeCommand {
    /// Writes `fields` into the command.
    fn write(&self, fields: &[(u32, &[u8])]) {
        let encoded = self.buffer.encoded();
        encoded.write(&self.buffer, self.index..self.index + 1, fields);
    }

    /// Changes what its kernel's pipeline is made for.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`].
    fn change(&self, change: impl FnOnce(&mut Dispatched)) -> Result<(), Error> {
        self.buffer.states().dispatch(self.index, change)
    }

    /// `setComputePipelineState:`: the state the command runs in every execution encoded after the
    /// call, of a buffer made without `inheritPipelineState`. The buffer keeps the state until the
    /// command is given another or the CPU resets it, and a command buffer that executes the
    /// command keeps it until it completes. The state of a command that a command buffer that may
    /// run after the call executes or copies does not change, as a render command's does not
    /// ([`IndirectRenderCommand::set_render_pipeline_state`](crate::IndirectRenderCommand::set_render_pipeline_state)).
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's state;
    /// [`Refusal::InheritedPipelineState`] for a buffer whose commands inherit the encoder's;
    /// [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::UnflaggedState`] for a state made
    /// without `supportIndirectCommandBuffers`, and of
    /// [`IndirectCommandsKind::StateAfterExecution`] for another state than the command has while
    /// such a command buffer reads it.
    pub fn set_compute_pipeline_state(&self, state: &ComputePipelineState) -> Result<(), Error> {
        if !std::sync::Arc::ptr_eq(state.inner.core(), self.buffer.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if self.buffer.states().inherits() {
            return Err(Error::Refused(Refusal::InheritedPipelineState));
        }
        if !state.support_indirect_command_buffers() {
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::UnflaggedState,
            }));
        }
        self.change(|dispatched| dispatched.state = Some(state.clone()))?;
        let word = state.command_word().to_le_bytes();
        self.write(&[true, false].map(|tiles| (self.layout.state(tiles), &word[..])));
        Ok(())
    }

    /// `setKernelBuffer:offset:atIndex:`. `None` unbinds the slot, which then reads zeros.
    ///
    /// Err: [`Refusal::BufferIndex`] for an index at or past the descriptor's
    /// `maxKernelBufferBindCount`; [`Refusal::OtherDevice`] for another device's buffer.
    pub fn set_kernel_buffer(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.bind_buffer(buffer, offset, 0, index)
    }

    /// `setKernelBuffer:offset:attributeStride:atIndex:`:
    /// [`set_kernel_buffer`](Self::set_kernel_buffer) with `stride`, at which the kernel's
    /// `[[stage_in]]` layout of `MTLBufferLayoutStrideDynamic` whose buffer index is `index`
    /// fetches its elements, its low 32 bits, as
    /// [`ComputeCommandEncoder::set_buffer_with_attribute_stride`](crate::ComputeCommandEncoder::set_buffer_with_attribute_stride)
    /// has it. A layout at the slot reads a stride of 0 after `set_kernel_buffer`.
    ///
    /// Err: as [`set_kernel_buffer`](Self::set_kernel_buffer); [`Refusal::CommandAttributeStride`]
    /// for a buffer made without `supportDynamicAttributeStride`; [`Gap::IndirectCommandBuffers`]
    /// of [`IndirectCommandsKind::StateAfterExecution`] for another stride than the slot has while
    /// a command buffer that may run after the call executes or copies the command.
    pub fn set_kernel_buffer_with_attribute_stride(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        if !self.buffer.takes_strides() {
            return Err(Error::Refused(Refusal::CommandAttributeStride));
        }
        self.bind_buffer(buffer, offset, attribute_stride(stride), index)
    }

    /// Binds `buffer` at `offset` with `stride` at slot `index`.
    fn bind_buffer(
        &self,
        buffer: Option<&Buffer>,
        offset: u64,
        stride: u32,
        index: u32,
    ) -> Result<(), Error> {
        if index >= self.layout.slots() {
            return Err(Error::Refused(Refusal::BufferIndex { index }));
        }
        let address = match buffer {
            Some(buffer) => self.buffer.address_in(buffer, offset)?,
            None => self.buffer.nil(),
        };
        let command = (self.index, self.buffer.size());
        (self.buffer.states()).set_stride(command, index, stride)?;
        let word = address_word(address).to_le_bytes();
        self.write(&[(self.layout.slot(index), &word)]);
        Ok(())
    }

    /// `setThreadgroupMemoryLength:atIndex:`, which a dispatch rounds up as
    /// [`ComputeCommandEncoder::set_threadgroup_memory_length`](crate::ComputeCommandEncoder::set_threadgroup_memory_length)
    /// says. The encoder's own lengths reach no command.
    ///
    /// Err: [`Refusal::BufferIndex`] for an index at or past the descriptor's
    /// `maxKernelThreadgroupMemoryBindCount` or 31; [`Gap::IndirectCommandBuffers`] of
    /// [`IndirectCommandsKind::StateAfterExecution`] for another length than the index has while a
    /// command buffer that may run after the call executes or copies the command.
    pub fn set_threadgroup_memory_length(&self, length: u32, index: u32) -> Result<(), Error> {
        if index >= self.layout.lengths() {
            return Err(Error::Refused(Refusal::BufferIndex { index }));
        }
        self.change(|dispatched| set_length(&mut dispatched.lengths, length, index))?;
        self.write(&[(self.layout.length(index), &length.to_le_bytes())]);
        Ok(())
    }

    /// `setImageblockWidth:height:`, as
    /// [`ComputeCommandEncoder::set_imageblock_size`](crate::ComputeCommandEncoder::set_imageblock_size)
    /// has it: 1 by 1 for a command that states none.
    ///
    /// Err: [`Refusal::ImageblockSize`] for a width or a height that is not a power of two, or more
    /// than 1024 cells; [`Gap::IndirectCommandBuffers`] of
    /// [`IndirectCommandsKind::StateAfterExecution`], as a length's.
    pub fn set_imageblock_size(&self, width: u32, height: u32) -> Result<(), Error> {
        imageblock_checked([width, height])?;
        self.change(|dispatched| dispatched.imageblock = [width, height])
    }

    /// `setStageInRegion:`: the region a kernel that reads one takes, as
    /// [`ComputeCommandEncoder::set_stage_in_region`](crate::ComputeCommandEncoder::set_stage_in_region)
    /// has it: one of zeros until a call gives it another, as after a reset.
    pub fn set_stage_in_region(&self, region: Region) {
        let ([x, y, z], [w, h, d]) = (region.origin, region.size);
        let region = words([x, y, z, w, h, d]);
        self.write(&[(self.layout.stage_in_region(), region.as_flattened())]);
    }

    /// `setBarrier`: the command runs after every command before it in its encoder, and sees what
    /// they wrote, as after
    /// [`ComputeCommandEncoder::memory_barrier`](crate::ComputeCommandEncoder::memory_barrier). A
    /// command without one may run beside those before it in the execution, as Metal's concurrent
    /// dispatches do.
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
        self.buffer.states().set_barrier(command, barrier)?;
        Ok(())
    }

    /// `concurrentDispatchThreadgroups:threadsPerThreadgroup:`. A count of 0 along an axis
    /// dispatches nothing. The threadgroup's size is checked at an execution, as
    /// [`ComputeCommandEncoder::dispatch_threadgroups`](crate::ComputeCommandEncoder::dispatch_threadgroups)
    /// checks it.
    ///
    /// Err: [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::StateAfterExecution`] for
    /// another size of threadgroup than the command has while a command buffer that may run after
    /// the call executes or copies it.
    pub fn concurrent_dispatch_threadgroups(
        &self,
        threadgroups_per_grid: [u32; 3],
        threads_per_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        let grid = Direct::of_threadgroups(threadgroups_per_grid, threads_per_threadgroup);
        self.dispatch(grid, threads_per_threadgroup)
    }

    /// `concurrentDispatchThreads:threadsPerThreadgroup:`: the threadgroups the grid's threads
    /// fill, the last along an axis running only the threads left, as
    /// [`ComputeCommandEncoder::dispatch_threads`](crate::ComputeCommandEncoder::dispatch_threads)
    /// runs them.
    ///
    /// Err: as [`concurrent_dispatch_threadgroups`](Self::concurrent_dispatch_threadgroups), and
    /// for a grid that ends in a partial threadgroup where the command's did not, or the reverse.
    pub fn concurrent_dispatch_threads(
        &self,
        threads_per_grid: [u32; 3],
        threads_per_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        let grid = Direct::of_threads(threads_per_grid, threads_per_threadgroup);
        self.dispatch(grid, threads_per_threadgroup)
    }

    /// Encodes the dispatch of `grid` at threadgroup size `size`.
    fn dispatch(&self, grid: Direct, size: [u32; 3]) -> Result<(), Error> {
        let Direct {
            groups,
            threads,
            ragged,
        } = grid;
        let region = |nominal: [u32; 3], ragged: bool| match ragged {
            true => nonuniform_region_bytes([0; 3], threads, nominal),
            false => region_bytes([0; 3], threads, nominal),
        };
        // No region holds a size past Metal's, which an execution refuses, and a grid of no
        // threads has none.
        let (mut tiles, mut regions) = ([0; 3], [[0; 32]; 2]);
        let mut counts = [0; 3];
        if !groups.contains(&0) && !size.contains(&0) {
            let tile = grid_tile(threads);
            let uncovered = (0..3).any(|axis| !threads[axis].is_multiple_of(tile[axis]));
            if let (Some(tiled), Some(sized)) = (region(tile, uncovered), region(size, ragged)) {
                tiles = std::array::from_fn(|axis| threads[axis].div_ceil(tile[axis]));
                (counts, regions) = (groups, [tiled, sized]);
            }
        }
        let most = self.buffer.core().limits.max_group_count;
        let beyond = |groups: [u32; 3]| (0..3).any(|axis| groups[axis] > most[axis]);
        self.change(|dispatched| {
            dispatched.size = Some(size);
            // One of nothing ends in no partial threadgroup.
            dispatched.ragged = ragged && !counts.contains(&0);
            dispatched.beyond = [tiles, counts].map(beyond);
        })?;
        self.write(&[
            (self.layout.counts(true), words(tiles).as_flattened()),
            (self.layout.counts(false), words(counts).as_flattened()),
            (self.layout.region(true), &regions[0]),
            (self.layout.region(false), &regions[1]),
        ]);
        Ok(())
    }

    /// `reset`: the command dispatches nothing, with every slot bound to nothing at a stride of 0,
    /// no barrier, no threadgroup memory length, an imageblock of 1 by 1 and no pipeline state of
    /// its own.
    pub fn reset(&self) {
        (self.buffer.states()).reset(self.index..self.index + 1);
        let command = self.buffer.layout().reset_command(self.buffer.nil());
        self.write(&[(0, &command)]);
    }
}

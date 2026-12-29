//! The error every fallible call returns: one typed variant per case, never text to parse.

use crate::arrays::IndexClass;
use crate::export::ExportHandle;
use crate::floor::BelowFloor;
use crate::import::ImportHandle;
use crate::indirect::IndirectCommandType;
use crate::memory::{BlockId, MemoryClass};
use crate::{KeptWhole, OverCause, StorageMode};
use ash::vk;
use metal2vulkan::metal::{
    PixelFormat, PrimitiveTopologyClass, TessellationControlPointIndexType, TextureType,
    TextureUsage,
};
use metal2vulkan::pipeline::{Stage, StageSource};
use std::{fmt, io};

mod basis;

/// What a failing call returns.
///
/// Metal's counterpart is the `NSError` a creation call fills in, or the nil it returns. Here each
/// case is a variant of its own, so a caller decides by matching, never by reading a message.
#[non_exhaustive]
#[derive(Debug)]
pub enum Error {
    /// [`Instance::new`](crate::Instance::new) found no Vulkan loader under the platform's
    /// standard names, or [`Instance::with_drivers`](crate::Instance::with_drivers) none at the
    /// consumer's path. Metal has no counterpart: Metal is part of the system.
    Loader(ash::LoadingError),
    /// [`Instance::with_drivers`](crate::Instance::with_drivers): the consumer gave its own
    /// drivers, and the Vulkan loader does not offer `VK_LUNARG_direct_driver_loading`, by which
    /// it would load them. Metal has no counterpart: Metal is part of the system.
    NoDirectDriverLoading,
    /// [`Device::new`](crate::Device::new): the device is below the runtime's floor, with every
    /// item it lacks. Metal has no counterpart: every Metal device runs every program its family
    /// supports.
    BelowFloor(BelowFloor),
    /// A Vulkan call failed: `call` names the Vulkan command and `result` is its error (out of
    /// host or device memory, a lost device, an extension the loader does not offer, ...).
    Vulkan {
        /// The Vulkan command, such as `vkCreateDevice`.
        call: &'static str,
        /// What it returned.
        result: vk::Result,
    },
    /// A call Metal refuses: its validation stops it, or it answers nil.
    Refused(Refusal),
    /// One of the device's or the runtime's fixed limits.
    Limit(Limit),
    /// A block the consumer holds no handle of: never taken, or its last handle gone. Metal has
    /// no counterpart: blocks are the consumer's memory, not Metal objects.
    NoSuchBlock(BlockId),
    /// The runtime could not start one of its threads. Metal has no counterpart.
    Thread(io::Error),
    /// [`Device::new_compute_pipeline_state`](crate::Device::new_compute_pipeline_state) and
    /// [`Device::new_render_pipeline_state`](crate::Device::new_render_pipeline_state): the
    /// translator made no pipeline of the descriptor's functions: a typed refusal of what it does
    /// not translate, a descriptor Metal refuses, or a translation past its 20-second budget.
    /// Metal's counterpart is `newComputePipelineStateWithFunction:error:` or
    /// `newRenderPipelineStateWithDescriptor:error:` failing, which Metal does only for a
    /// descriptor it refuses, with an `NSError` whose text says why.
    /// [`Device::new_sampler_state`](crate::Device::new_sampler_state): the translator made no
    /// device sampler of the descriptor. [`Device::new`](crate::Device::new) gives it too where the
    /// translator takes no description of the device, which the floor leaves no device to do.
    Translation {
        /// The translator's error.
        error: metal2vulkan::error::Error,
        /// The functions of the pipeline state made, each by its own name in its library
        /// (`MTLFunction`'s `name`), in stage order (the vertex function before the fragment
        /// function), which the error's text prints: a diagnostic for the program's log, as the
        /// `NSError`'s text of Metal's failed creation is, that nothing decides by. A stage the
        /// consumer compiled (`StageSource::Compiled`) has no name here; a sampler state, a
        /// device and a dispatch's variant of a kernel name none.
        functions: Box<[String]>,
    },
    /// A Metal feature the runtime does not build: a typed known gap.
    Unsupported(Gap),
    /// [`Device::new_compute_pipeline_state`](crate::Device::new_compute_pipeline_state), a
    /// dispatch, or [`ComputePipelineState::prepare_dispatch`](crate::ComputePipelineState::prepare_dispatch):
    /// a `VkPipeline` of a kernel past the stage bound whose cache data the cache directory does
    /// not hold, which this process never compiles. The consumer's helper compiles it
    /// ([`Device::fill_stage`](crate::Device::fill_stage)), and the call is made again. Metal has no
    /// counterpart: Metal compiles every pipeline in its own compiler service.
    StageUnfilled(crate::StageRequest),
    /// A call that needs one of the runtime's threads, after
    /// [`Device::quiesce`](crate::Device::quiesce) stopped them. A take of the pool's memory gets it
    /// too once the block-maker thread has ended by a panic of what it ran, such as one of the
    /// consumer's [`BlockMappings`](crate::BlockMappings) hooks: that end stops the pool as a
    /// quiesce does. Metal has no counterpart.
    Quiesced,
}

/// Where the belief that a call must be refused comes from ([`Error::basis`]): the translator's
/// type, which answers its own errors too. Each variant of [`Refusal`], [`Limit`] and [`Gap`]
/// declares its own as the last line of its doc comment, `Basis:` and the evidence, which
/// `docs/REFUSALS.md` lists.
pub use metal2vulkan::error::RefusalBasis;

/// The structure of a kernel's that the translator's partial-threadgroups variant does not take
/// ([`PartialThreadgroupsSite::Structure`]): the translator's type. Metal has no counterpart:
/// Metal runs every partial threadgroup.
pub use metal2vulkan::error::PartialThreadgroupsCause;

/// A call Metal refuses, with what it was asked.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A buffer of no bytes ([`Device::new_buffer`](crate::Device::new_buffer) with a length of
    /// 0). Metal answers nil.
    ///
    /// Basis: metal-measured (an Apple M3 Max: newBufferWithLength:0 answers nil).
    EmptyBuffer,
    /// A buffer longer than [`MAX_BUFFER_LENGTH`](crate::MAX_BUFFER_LENGTH)
    /// ([`Device::new_buffer`](crate::Device::new_buffer)), `set_bytes` data that is
    /// ([`ComputeCommandEncoder::set_bytes`](crate::ComputeCommandEncoder::set_bytes) and the render
    /// encoder's), or a visible-function table whose words are
    /// ([`ComputePipelineState::new_visible_function_table`](crate::ComputePipelineState::new_visible_function_table)):
    /// a shader reaches a buffer argument's bytes by 32-bit offsets from its bind address, which
    /// the translator may read as signed. Metal answers nil past a device's `maxBufferLength`,
    /// which the consumer states no larger than this.
    ///
    /// Basis: ours (this crate's cap: a buffer's every byte lies within 2^31 bytes of each bind
    /// address in it).
    BufferTooLong {
        /// The buffer's length.
        length: u64,
        /// [`MAX_BUFFER_LENGTH`](crate::MAX_BUFFER_LENGTH).
        max: u64,
    },
    /// A buffer whose range leaves its block ([`Device::new_buffer`](crate::Device::new_buffer)),
    /// or an indirect command buffer's or a visible function table's. Metal answers nil for a
    /// buffer placed past the end of its heap.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: a placement heap of 1 MiB answers nil
    /// for a 4096-byte buffer at offset 1,047,552).
    BufferPastBlock {
        /// The buffer's offset in the block.
        offset: u64,
        /// The buffer's length.
        length: u64,
        /// The block's length.
        block_len: u64,
    },
    /// An indirect command buffer or a visible function table placed in a block it does not take
    /// ([`Device::new_indirect_command_buffer_in`](crate::Device::new_indirect_command_buffer_in),
    /// [`ComputePipelineState::new_visible_function_table_in`](crate::ComputePipelineState::new_visible_function_table_in)):
    /// a block of the other class, or an imported or exported one. Metal has no counterpart: Metal
    /// places neither.
    ///
    /// Basis: ours (the GPU writes an indirect command buffer's commands and the host a table's
    /// words, each in a block of the runtime's own memory).
    PlacedBlock {
        /// The block.
        block: BlockId,
        /// The class of block the object takes.
        class: MemoryClass,
    },
    /// An indirect command buffer or a visible function table placed at an offset that is not a
    /// multiple of the alignment its size call answers
    /// ([`Device::indirect_command_buffer_size_and_align`](crate::Device::indirect_command_buffer_size_and_align),
    /// [`ComputePipelineState::visible_function_table_size_and_align`](crate::ComputePipelineState::visible_function_table_size_and_align)).
    /// Metal has no counterpart: Metal places neither.
    ///
    /// Basis: ours (the runtime's placement rule, a heap buffer's).
    PlacedAlignment {
        /// The offset in the block.
        offset: u64,
        /// The alignment.
        align: u64,
    },
    /// The zeros of a device's indirect command buffers taken again where they cannot be
    /// ([`Device::replay_indirect_command_zeros`](crate::Device::replay_indirect_command_zeros)):
    /// nothing is made. Metal has no counterpart.
    ///
    /// Basis: ours (every indirect command buffer of a device names the same zeros, a Private block
    /// of 64 KiB).
    IndirectCommandZeros {
        /// What rules it out.
        cause: ZerosRefused,
    },
    /// A heap buffer whose range leaves its heap
    /// ([`Device::new_heap_buffer`](crate::Device::new_heap_buffer)). Metal answers nil for a
    /// buffer placed past the end of its heap.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: a placement heap of 1 MiB answers nil
    /// for a 4096-byte buffer at offset 1,047,552).
    HeapBufferPlace {
        /// The buffer's offset in the heap.
        offset: u64,
        /// The buffer's length.
        length: u64,
        /// The heap's bytes.
        heap_len: u64,
    },
    /// A heap placed in a block the consumer took for buffers alone
    /// ([`Device::take_buffer_block`](crate::Device::take_buffer_block)): a heap's texture
    /// ([`Device::new_heap_texture`](crate::Device::new_heap_texture),
    /// [`Device::new_heap_texture_for_views`](crate::Device::new_heap_texture_for_views)) or buffer
    /// ([`Device::new_heap_buffer`](crate::Device::new_heap_buffer)). Refused is what names the
    /// block as a heap's; a buffer placed in the block
    /// ([`Device::new_buffer`](crate::Device::new_buffer)) and a texture over it, a linear image or
    /// a texture buffer ([`Buffer::new_texture`](crate::Buffer::new_texture)), are made as in any
    /// block. On a device whose driver has the fault the word is for, the block's memory takes no
    /// optimal image, as a heap's textures are; the refusal is the same on every device.
    ///
    /// Basis: ours (the consumer said the block holds no heap; Metal's heaps have no such word).
    BuffersOnlyBlock {
        /// The block.
        block: BlockId,
    },
    /// A Managed buffer whose bytes are in a Private block
    /// ([`Device::new_managed_buffer`](crate::Device::new_managed_buffer)): a Managed buffer's
    /// bytes are the consumer's, which it writes, and a Private block has no pages the consumer
    /// can write.
    ///
    /// Basis: metal-documented (a Managed buffer has a CPU-side copy: `MTLBuffer.h` gives its
    /// `contents` as "the data pointer of this buffer's shared copy", and `didModifyRange:` names
    /// the ranges "the CPU has modified").
    ManagedBlockPrivate {
        /// The block named.
        block: BlockId,
    },
    /// A Managed buffer given no place for its device copy on a device that keeps one, where
    /// [`Device::has_unified_memory`](crate::Device::has_unified_memory) is false
    /// ([`Device::new_managed_buffer`](crate::Device::new_managed_buffer)).
    ///
    /// Basis: ours (Metal keeps a Managed buffer's second copy on a Mac with a discrete GPU; the
    /// consumer places it, as it places every buffer).
    ManagedCopyMissing,
    /// A Managed buffer given a place for a device copy on a device that keeps none, where
    /// [`Device::has_unified_memory`](crate::Device::has_unified_memory) is true
    /// ([`Device::new_managed_buffer`](crate::Device::new_managed_buffer)).
    ///
    /// Basis: ours (on unified memory a Managed buffer is its bytes, as Metal keeps one copy of a
    /// Managed buffer on Apple silicon).
    ManagedCopyOnUnified,
    /// A Managed buffer whose device copy is placed in a block that is not Private
    /// ([`Device::new_managed_buffer`](crate::Device::new_managed_buffer)).
    ///
    /// Basis: ours (shaders reach the device copy in Private memory, device-local where it has
    /// room, as a discrete GPU's Metal keeps the copy in its own memory).
    ManagedCopyNotPrivate {
        /// The block named.
        block: BlockId,
    },
    /// A Managed buffer whose device copy is placed in an exported block
    /// ([`Device::new_managed_buffer`](crate::Device::new_managed_buffer)).
    ///
    /// Basis: ours (Metal places a Managed buffer's second copy itself, so no Metal program puts
    /// it in memory another API shares).
    ManagedCopyExported {
        /// The block named.
        block: BlockId,
    },
    /// A zero fill whose range leaves its block
    /// ([`Device::zero_block_range`](crate::Device::zero_block_range)), as a buffer placed there
    /// would.
    ///
    /// Basis: ours (the fill stands for the zeroed contents of a buffer placed in the range, and
    /// Metal answers nil for a buffer placed past the end of its heap).
    ZeroRangePastBlock {
        /// The range's offset in the block.
        offset: u64,
        /// The range's length.
        length: u64,
        /// The block's length.
        block_len: u64,
    },
    /// A zero fill of a Shared block
    /// ([`Device::zero_block_range`](crate::Device::zero_block_range)), or a zeroed buffer over an
    /// imported dma-buf ([`Device::new_buffer`](crate::Device::new_buffer)), whose pages the
    /// consumer alone maps.
    ///
    /// Basis: ours (the host maps a Shared block, and its bytes are zeroed through the mapping, as
    /// a zeroed Shared buffer's are; the fill is for the memory the host does not map).
    ZeroRangeShared {
        /// The block named.
        block: BlockId,
    },
    /// A call about another API's access of a block no other API shares: the mark of its writes
    /// ([`Block::external_writes_done`](crate::Block::external_writes_done)) on one neither
    /// exported nor over a dma-buf of a device's own memory, or the wait for the block's making
    /// ([`Block::wait_until_ready`](crate::Block::wait_until_ready)) on one that is not exported.
    /// Metal has no counterpart.
    ///
    /// Basis: ours (only memory another API shares is its to write or read).
    NotExported {
        /// The block named.
        block: BlockId,
    },
    /// A surface ([`Device::new_exported_surface`](crate::Device::new_exported_surface)) of no
    /// plane or of more than four, or whose pitch or start multiple is 0, or whose multiples and
    /// texels have no common multiple in 64 bits; an import of Direct3D 11 textures as a surface
    /// (`Device::import_d3d11_surface`, on Windows) of no plane or of more than four, which names
    /// multiples of 1. Metal has no counterpart.
    ///
    /// Basis: ours (a DRM format has at most four memory planes, and a layout needs a nonzero
    /// multiple).
    SurfacePlanes {
        /// The planes asked for.
        planes: usize,
        /// The pitch multiple asked for.
        pitch_multiple: u64,
        /// The start multiple asked for.
        start_multiple: u64,
    },
    /// A surface ([`Device::new_exported_surface`](crate::Device::new_exported_surface)) whose
    /// spec names DRM format modifiers
    /// ([`SurfaceSpec::modifiers`](crate::SurfaceSpec::modifiers)) with a handle other than a
    /// dma-buf, or with more than one plane. Metal has no counterpart.
    ///
    /// Basis: ours (a DRM format modifier is a dma-buf's layout, and one image takes one
    /// modifier, so a spec's planes would each be an image of its own chosen apart).
    SurfaceModifiers {
        /// The planes asked for.
        planes: usize,
        /// The handle asked for.
        handle: ExportHandle,
    },
    /// A changed range that leaves its buffer ([`Buffer::did_modify_range`](crate::Buffer::did_modify_range)).
    ///
    /// Basis: ours (the copy of such a range would write past the buffer's device copy).
    ModifiedRange {
        /// The range's first byte in the buffer.
        start: u64,
        /// The range's length.
        length: u64,
        /// The buffer's length.
        buffer_length: u64,
    },
    /// A call on a command buffer already committed: encoding, adding a handler, enqueueing or
    /// committing again.
    ///
    /// Basis: metal-documented (Metal's validation asserts "commit an already committed command
    /// buffer", "Completed handler provided after commit call" and "Scheduled handler provided
    /// after commit call").
    Committed,
    /// A wait, in a handler, for what its own queue does only once the handler returned, so it
    /// would never end:
    /// [`CommandBuffer::wait_until_completed`](crate::CommandBuffer::wait_until_completed) for a
    /// command buffer of the queue not yet completed,
    /// [`CommandBuffer::wait_until_scheduled`](crate::CommandBuffer::wait_until_scheduled) for one
    /// whose scheduled handlers have not run, and
    /// [`CommandQueue::command_buffer`](crate::CommandQueue::command_buffer) where the queue's
    /// maximum count are made and not yet completed. In a submitted handler
    /// ([`CommandBuffer::add_submitted_handler`](crate::CommandBuffer::add_submitted_handler)),
    /// which the submit thread runs, any call of the device's that would wait, for any queue: those
    /// three, a wait for an event's value, a readback, a new texture in place over an import whose
    /// bytes it keeps, an upload with no room left for it. In any handler or listener, also
    /// [`Device::wait_idle`](crate::Device::wait_idle) and
    /// [`Device::settle_managed_copies`](crate::Device::settle_managed_copies), which wait for
    /// every queue. A wait already met answers at once there, and one for what another queue does
    /// waits as elsewhere. The condition is the program's own state: what it committed, and what
    /// has completed. On Metal (Apple M3 Max, macOS 27.0.1, the conformance probe
    /// `cross_queue_handler_waits`, 10 runs a case), a handler's wait for another queue's completed
    /// handler ended, 7.6 to 9.3 ms after it began, and a scheduled handler's wait for a completed
    /// handler of its own queue never did (its 5 s bound in every run, both handlers on one
    /// thread): one queue's handlers run one at a time.
    ///
    /// Basis: ours (Metal's call never returns).
    WaitOnOwnThread,
    /// An event, a buffer, a texture or a pipeline state of another device in an encode call
    /// ([`CommandBuffer::encode_wait_for_event`](crate::CommandBuffer::encode_wait_for_event),
    /// [`CommandBuffer::encode_signal_event`](crate::CommandBuffer::encode_signal_event), or a
    /// [`ComputeCommandEncoder`](crate::ComputeCommandEncoder),
    /// [`RenderCommandEncoder`](crate::RenderCommandEncoder) or
    /// [`BlitCommandEncoder`](crate::BlitCommandEncoder) call), or a block of another device
    /// given to [`Device::release_block`](crate::Device::release_block).
    ///
    /// Basis: ours (an event's signals, a buffer's block, a texture's image, a pipeline and a
    /// block belong to the `VkDevice` that made them).
    OtherDevice,
    /// A replay ([`Device::take_block_replayed`](crate::Device::take_block_replayed), and
    /// `Device::import_dma_bufs_replayed`, on Unix) of a capture
    /// whose identity ([`Device::replay_identity`](crate::Device::replay_identity)) is not this
    /// device's: nothing is made. Metal has no counterpart: Metal takes no buffer at an address.
    ///
    /// Basis: ours (Vulkan's opaque capture addresses mean something to the same implementation
    /// alone, and a capture's fields to builds that read them alike).
    ReplayIdentity {
        /// What the capture was made by that this device is not of.
        differs: ReplayDiffers,
    },
    /// A replay ([`Device::take_block_replayed`](crate::Device::take_block_replayed)) of a capture
    /// whose block is no block of the pool: of no bytes, past its allocation's end, below its
    /// device address, or at an offset or of a length off the pool's granule (64 KiB, or the
    /// device's `bufferImageGranularity` where that is larger). Metal has no counterpart: Metal
    /// takes no buffer at an address.
    ///
    /// Basis: ours (a block of the pool lies in its allocation, at a multiple of the granule, as
    /// [`Block::capture_info`](crate::Block::capture_info) reads it).
    ReplayRange {
        /// The capture's offset of the block in its allocation.
        offset: u64,
        /// The capture's length of the block.
        len: u64,
        /// The capture's length of the allocation.
        alloc_len: u64,
    },
    /// A replay of a capture by the other kind's call: an import's by
    /// [`Device::take_block_replayed`](crate::Device::take_block_replayed), or a block of the
    /// pool's by `Device::import_dma_bufs_replayed` (on Unix). Nothing is made. Metal has no
    /// counterpart: Metal takes no buffer at an address.
    ///
    /// Basis: ours (the pool allocates its blocks' memory, and the consumer brings an import's).
    ReplayKind {
        /// The capture is an import's
        /// ([`BlockCaptureInfo::imported`](crate::BlockCaptureInfo::imported)).
        imported: bool,
    },
    /// A replay of an import (`Device::import_dma_bufs_replayed`, on Unix) with dma-bufs of another
    /// length together than the capture's: nothing is imported. Metal has no counterpart: Metal
    /// takes no buffer at an address.
    ///
    /// Basis: ours (Vulkan gives a buffer its captured address again where it is made as the one
    /// captured was, its size included).
    ReplayLength {
        /// The bytes of the dma-bufs together.
        len: u64,
        /// The capture's
        /// ([`BlockCaptureInfo::alloc_len`](crate::BlockCaptureInfo::alloc_len)).
        captured: u64,
    },
    /// An import of dma-bufs (`Device::import_dma_buf`, `Device::import_dma_bufs` and
    /// `Device::import_dma_bufs_replayed`, on Unix) as a block of no bytes, of more than theirs, or
    /// of so many fewer that a granule or more of them is padding: nothing is imported. Metal's
    /// counterpart, `newBufferWithBytesNoCopy:length:options:deallocator:`, takes one length.
    ///
    /// Basis: ours (padding fills the last granule alone, and a buffer in the block ends within the
    /// memory).
    ImportLength {
        /// The handle asked for.
        handle: ImportHandle,
        /// The block's length asked for.
        length: u64,
        /// The bytes of the dma-bufs together.
        len: u64,
        /// What padding is shorter than: `Device::dma_buf_granule`, or 1, for none, on a device
        /// without one.
        granule: u64,
    },
    /// A move of blocks into another block's dma-buf (`Device::move_blocks`, on Unix) that one of
    /// them does not take, or that comes while work is in flight: no block moves. Metal has no
    /// counterpart: a Metal buffer's memory stays.
    ///
    /// Basis: ours (a block's buffer is bound anew only where Vulkan binds a sparse buffer, and
    /// while no submission can reach it).
    BlockMove {
        /// The block refused: the one that does not move, the one to move into for
        /// [`BlockMoveRefused::Onto`], or the first of those to move for
        /// [`BlockMoveRefused::InFlight`].
        block: BlockId,
        /// Why.
        cause: BlockMoveRefused,
    },
    /// A block that cannot be taken again at its device address, asked for its capture
    /// ([`Block::capture_info`](crate::Block::capture_info)), or a replay
    /// ([`Device::take_block_replayed`](crate::Device::take_block_replayed), and
    /// `Device::import_dma_bufs_replayed`, on Unix) of a capture that holds
    /// no opaque address of its memory, or, of an import, of its buffer (0, which Vulkan reads as
    /// no address asked for): nothing is made. Metal has no counterpart: Metal takes no buffer at
    /// an address.
    ///
    /// Basis: ours (Vulkan takes no opaque capture address for imported memory, so an import's
    /// address is taken again only through a sparse buffer the import is bound into, where the
    /// device's query offers that; and the runtime makes an exported block's memory without the
    /// capture-replay flags).
    Unreplayable {
        /// What of the block rules it out.
        cause: Unreplayable,
    },
    /// A queue that may hold no command buffer
    /// ([`Device::new_command_queue`](crate::Device::new_command_queue) with a count of 0).
    ///
    /// Basis: ours (its first `commandBuffer` call would wait forever).
    NoCommandBuffers,
    /// A second encoder, an encode call or a commit while an encoder of the command buffer is
    /// open. A handler, an [`enqueue`](crate::CommandBuffer::enqueue) and a
    /// [`present_drawable`](crate::CommandBuffer::present_drawable) are taken there, as Metal takes
    /// them ([`add_scheduled_handler`](crate::CommandBuffer::add_scheduled_handler)).
    ///
    /// Basis: metal-documented (a command buffer has one active encoder at a time, ended by
    /// `endEncoding` before another is made or the command buffer is committed).
    EncoderOpen,
    /// A dispatch or a draw with no pipeline state set.
    ///
    /// Basis: metal-documented (a compute dispatch needs a compute pipeline state set first, and a
    /// draw a render pipeline state).
    NoPipeline,
    /// A range of an indirect command buffer's commands past them, in an execution
    /// ([`RenderCommandEncoder::execute_commands_in_buffer`](crate::RenderCommandEncoder::execute_commands_in_buffer),
    /// [`ComputeCommandEncoder::execute_commands_in_buffer`](crate::ComputeCommandEncoder::execute_commands_in_buffer)),
    /// a copy's source or destination, a reset or an optimization
    /// ([`BlitCommandEncoder::copy_indirect_command_buffer`](crate::BlitCommandEncoder::copy_indirect_command_buffer),
    /// [`BlitCommandEncoder::reset_commands_in_buffer`](crate::BlitCommandEncoder::reset_commands_in_buffer),
    /// [`BlitCommandEncoder::optimize_indirect_command_buffer`](crate::BlitCommandEncoder::optimize_indirect_command_buffer)),
    /// or an execution range a buffer holds at an offset that is not a multiple of 4 or whose 8
    /// bytes leave the buffer
    /// ([`RenderCommandEncoder::execute_commands_in_buffer_with_range`](crate::RenderCommandEncoder::execute_commands_in_buffer_with_range),
    /// [`ComputeCommandEncoder::execute_commands_in_buffer_with_range`](crate::ComputeCommandEncoder::execute_commands_in_buffer_with_range)).
    ///
    /// Basis: metal-documented (each call names commands of the buffer, and the offset of a range
    /// a buffer holds must be a multiple of 4 bytes).
    CommandRange,
    /// A render command, or a render encoder's execution, of an indirect command buffer of
    /// dispatches; a compute command, or a compute encoder's execution, of one of draws; a mesh
    /// draw, or an object or mesh function's buffer or threadgroup memory, of a command of one of
    /// other draws, and another draw, or a vertex function's buffer, of one of mesh draws; a copy
    /// between two of different kinds; or commands copied out that are read as another kind
    /// ([`CommandRecords`](crate::CommandRecords), which reads no mesh draw).
    ///
    /// Basis: metal-documented (a buffer holds the command types its descriptor names, and each
    /// kind has the encoder that executes it).
    CommandKind,
    /// A copy between two indirect command buffers
    /// ([`BlitCommandEncoder::copy_indirect_command_buffer`](crate::BlitCommandEncoder::copy_indirect_command_buffer))
    /// whose commands hold different numbers of buffer slots (`maxVertexBufferBindCount`,
    /// `maxFragmentBufferBindCount`, `maxKernelBufferBindCount`, `maxObjectBufferBindCount` or
    /// `maxMeshBufferBindCount`), of dispatches different numbers of threadgroup memory indices
    /// (`maxKernelThreadgroupMemoryBindCount`, 31 at most), or, of draws, of which one's alone
    /// hold a stride for each (`supportDynamicAttributeStride`).
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: a copy between buffers of different
    /// descriptors writes garbled commands, and Metal's validation does not stop it).
    CommandSlots {
        /// The source's vertex and fragment buffer slots a command, its kernel buffer slots and
        /// its threadgroup memory indices, or its object and mesh buffer slots together and its fragment buffer slots.
        source: [u32; 2],
        /// The destination's.
        destination: [u32; 2],
    },
    /// A pipeline state set
    /// ([`IndirectRenderCommand::set_render_pipeline_state`](crate::IndirectRenderCommand::set_render_pipeline_state),
    /// [`IndirectComputeCommand::set_compute_pipeline_state`](crate::IndirectComputeCommand::set_compute_pipeline_state))
    /// on a command of an indirect command buffer made with `inheritPipelineState`.
    ///
    /// Basis: metal-documented (the property says whether the commands' pipeline state is
    /// inherited from the encoder, so such a command has none of its own).
    InheritedPipelineState,
    /// A buffer bound with a stride
    /// ([`IndirectRenderCommand::set_vertex_buffer_with_attribute_stride`](crate::IndirectRenderCommand::set_vertex_buffer_with_attribute_stride),
    /// [`IndirectComputeCommand::set_kernel_buffer_with_attribute_stride`](crate::IndirectComputeCommand::set_kernel_buffer_with_attribute_stride))
    /// on a command of an indirect command buffer made without `supportDynamicAttributeStride`.
    ///
    /// Basis: metal-documented (the property says whether commands may set the stride).
    CommandAttributeStride,
    /// A copy between two indirect command buffers
    /// ([`BlitCommandEncoder::copy_indirect_command_buffer`](crate::BlitCommandEncoder::copy_indirect_command_buffer))
    /// of which one's commands inherit the encoder's pipeline state (`inheritPipelineState`) and
    /// the other's set their own.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: a copy between buffers of different
    /// descriptors writes garbled commands, and Metal's validation does not stop it).
    CommandStates,
    /// A draw of patches with a render pipeline state whose vertex function is not a
    /// post-tessellation one, or a draw of primitives with one whose vertex function is.
    ///
    /// Basis: metal-measured (an M4: plain Metal stops its process over a patch draw with a
    /// pipeline that is not a tessellation one, its validation off; Metal's validation stops a
    /// draw of primitives with a tessellation pipeline).
    PatchDraw,
    /// A draw of primitives or patches, or an execution of an indirect command buffer's commands
    /// of them or such a command's own state, with a mesh render pipeline state
    /// ([`Device::new_mesh_render_pipeline_state`](crate::Device::new_mesh_render_pipeline_state)),
    /// whose functions only a mesh draw runs: Vulkan's vertex draws take no pipeline with a task or
    /// mesh stage (`VUID-vkCmdDraw-stage-06481`); or a mesh draw
    /// ([`RenderCommandEncoder::draw_mesh_threadgroups`](crate::RenderCommandEncoder::draw_mesh_threadgroups),
    /// [`draw_mesh_threads`](crate::RenderCommandEncoder::draw_mesh_threads)), or an execution of
    /// an indirect command buffer's, or such a command's own state, with a state of a
    /// vertex function, which Vulkan's mesh draws take no pipeline of
    /// (`VUID-vkCmdDrawMeshTasksEXT-stage-06480`).
    ///
    /// Basis: ours (Metal's answer to such a draw is not measured).
    MeshDraw,
    /// A draw of patches while the encoder has no tessellation factor buffer
    /// (`setTessellationFactorBuffer:offset:instanceStride:`).
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal ends the process, SIGSEGV,
    /// at a quad patch draw with no tessellation factor buffer, where the same draw with one set
    /// runs and paints the target, the API validation layer off).
    NoTessellationFactorBuffer,
    /// `drawIndexedPatches` with a render pipeline state whose control-point index type
    /// (`tessellationControlPointIndexType`) is `None`: its control stage reads no control-point
    /// index buffer.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: Metal's validation stops
    /// `drawIndexedPatches` through a state of the index type `None`, directly and indirectly).
    IndexedPatchDrawWithoutIndexType,
    /// `drawPatches` with a render pipeline state whose control-point index type
    /// (`tessellationControlPointIndexType`) is not `None`: its control stage reads a
    /// control-point index buffer, which only `drawIndexedPatches` names.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: Metal's validation stops
    /// `drawPatches` through a state of the index type `UInt16`, directly and indirectly).
    PatchDrawWithIndexType {
        /// The state's control-point index type.
        index_type: TessellationControlPointIndexType,
    },
    /// [`Device::new_render_pipeline_state`](crate::Device::new_render_pipeline_state) of a vertex
    /// function that writes `[[point_size]]` under the line or the triangle input primitive
    /// topology class (`inputPrimitiveTopology`). The point and the unspecified class make it.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, every class crossed with both shapes
    /// of vertex function: Metal's pipeline creation fails with `Vertex shader writes point size
    /// but inputPrimitiveTopology is MTLPrimitiveTopologyClassLine`, and its `Triangle`
    /// counterpart; the conformance crate's `topology-class-point-size-function` compares it).
    PointSizeTopology {
        /// The class the descriptor names: `Line` or `Triangle`.
        class: PrimitiveTopologyClass,
    },
    /// A buffer argument index past Metal's 31 entries (`setBuffer`, `setBytes`,
    /// `setBufferOffset`, `setThreadgroupMemoryLength`). A compute encoder's buffers, bytes and
    /// offsets take 1,027, the slots a kernel of OpenCL mode has
    /// (`ComputePipelineDescriptor::open_cl_mode_enabled`).
    ///
    /// Basis: metal-documented (the buffer argument table has 31 entries per stage).
    BufferIndex {
        /// The index asked for.
        index: u32,
    },
    /// A texture argument index past Metal's 128 entries (`setTexture`).
    ///
    /// Basis: metal-documented (the texture argument table has 128 entries per stage on Apple
    /// GPUs).
    TextureArgumentIndex {
        /// The index asked for.
        index: u32,
    },
    /// A sampler argument index past Metal's 16 entries (`setSamplerState`).
    ///
    /// Basis: metal-documented (the sampler argument table has 16 entries per stage).
    SamplerArgumentIndex {
        /// The index asked for.
        index: u32,
    },
    /// A visible-function table's entry at or past its size
    /// ([`VisibleFunctionTable::set_function`](crate::VisibleFunctionTable::set_function),
    /// `set_functions`), which writes nothing.
    ///
    /// Basis: ours (the runtime writes no byte past a table's words).
    FunctionTableIndex {
        /// The last index asked for.
        index: u64,
        /// The table's size, its `functionCount`.
        count: u32,
    },
    /// Binary functions a made pipeline state does not take
    /// ([`ComputePipelineState::new_compute_pipeline_state_with_additional_binary_functions`](crate::ComputePipelineState::new_compute_pipeline_state_with_additional_binary_functions),
    /// [`RenderPipelineState::new_render_pipeline_state_with_additional_binary_functions`](crate::RenderPipelineState::new_render_pipeline_state_with_additional_binary_functions)):
    /// no state is made. Metal's answer to a function that is not compiled to a binary is nil and
    /// the error "Failed to allocate a new pipeline".
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: a compute and a render state's call
    /// with a function made by newFunctionWithName: fail with code 1).
    AddedFunctions {
        /// What rules them out.
        cause: AddedFunctionsCause,
    },
    /// A consumer's answer to
    /// [`Device::new_compute_pipeline_state`](crate::Device::new_compute_pipeline_state)'s
    /// numbered samplers with another count of indices. Metal has no counterpart: Metal numbers
    /// the samplers itself.
    ///
    /// Basis: ours (each numbered sampler takes one index).
    SamplerIds {
        /// The samplers the state numbers.
        numbered: usize,
        /// The indices given.
        given: usize,
    },
    /// `setBufferOffset` at an index where no buffer is bound, or a draw whose vertex descriptor
    /// reads a vertex buffer index where none is bound.
    ///
    /// Basis: ours (there is no buffer whose offset to change, and none whose vertices the draw
    /// reads; Metal's validation stops such a draw).
    NoBufferAtIndex {
        /// The index asked for.
        index: u32,
    },
    /// A threadgroup of no threads, or of more than Metal's `maxTotalThreadsPerThreadgroup` for
    /// the kernel (a required size's threads, where the descriptor requires one). One within it
    /// and past the state's on this device is the device's [`Limit::ThreadgroupThreads`]. A mesh
    /// draw's object or mesh threadgroup likewise, of more than Metal's maximum for its stage
    /// (`GraphicsState::max_total_threads_per_object_threadgroup` and its mesh sibling in the
    /// translator: Metal's rule); one within it and past the state's on this device is
    /// [`Limit::MeshThreadgroupThreads`].
    ///
    /// Basis: metal-documented (a threadgroup's threads total at most the state's
    /// `maxTotalThreadsPerThreadgroup`, an object or mesh threadgroup's at most the state's
    /// `maxTotalThreadsPerObjectThreadgroup` or `maxTotalThreadsPerMeshThreadgroup`).
    ThreadgroupSize {
        /// The threadgroup size asked for.
        size: [u32; 3],
        /// The state's `maxTotalThreadsPerThreadgroup`, or for a mesh draw its stage's maximum on
        /// this device.
        max: u32,
    },
    /// An imageblock size
    /// ([`ComputeCommandEncoder::set_imageblock_size`](crate::ComputeCommandEncoder::set_imageblock_size))
    /// whose width or height is not a power of two, 0 included, or whose cells are more than 1024,
    /// whatever the state's `maxTotalThreadsPerThreadgroup`.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, probe `imageblock_size_rules.m` in the
    /// conformance crate: Metal's validation layer stops each at the call, `width(24) must be a
    /// power of 2.`, `height(12) must be a power of 2.`, `width(0) must be a power of 2.` and
    /// `width(64)*height(32) must be less than or equal to 1024`; it takes 16 by 16, 1024 by 1, 1
    /// by 1024, 16 by 16 for a state of 64 threads, and a size set before the pipeline state).
    ImageblockSize {
        /// The width asked for.
        width: u32,
        /// The height asked for.
        height: u32,
    },
    /// An indirect dispatch's or draw's argument offset, or an indirect stage-in region's, that is
    /// not a multiple of 4, which Metal's `indirectBufferOffset` must be
    /// ([`ComputeCommandEncoder::dispatch_threadgroups_with_indirect_buffer`](crate::ComputeCommandEncoder::dispatch_threadgroups_with_indirect_buffer),
    /// [`ComputeCommandEncoder::set_stage_in_region_with_indirect_buffer`](crate::ComputeCommandEncoder::set_stage_in_region_with_indirect_buffer)
    /// and the indirect draws of [`RenderCommandEncoder`](crate::RenderCommandEncoder)).
    ///
    /// Basis: metal-documented (MTLComputeCommandEncoder.h for
    /// `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:` and
    /// `setStageInRegionWithIndirectBuffer:indirectBufferOffset:`, and
    /// MTLRenderCommandEncoder.h for the indirect `drawPrimitives` and `drawIndexedPrimitives`:
    /// "indirectBufferOffset must be a multiple of 4"; Apple's page for the indirect
    /// `drawPatches` sends its offset to the feature set tables, whose minimum constant buffer
    /// offset alignment is 4 bytes).
    IndirectOffset {
        /// The offset asked for.
        offset: u64,
        /// The buffer's length.
        length: u64,
    },
    /// An indirect dispatch's or draw's arguments, at an offset that is a multiple of 4, that run
    /// past the buffer's end: fewer than the arguments' bytes lie after the offset, 12 for a
    /// dispatch (three 32-bit counts), 20 for an indexed draw, 16 for another draw, 24 for a
    /// stage-in region. The calls' Metal headers state no such rule.
    ///
    /// Basis: ours (`vkCmdDispatchIndirect`, `vkCmdDrawIndirect` and `vkCmdDrawIndexedIndirect`
    /// read their arguments inside the buffer, `VUID-vkCmdDispatchIndirect-offset-00407`,
    /// `VUID-vkCmdDrawIndirect-drawCount-00487` and `VUID-vkCmdDrawIndexedIndirect-drawCount-00539`).
    IndirectArgumentsPastEnd {
        /// The offset asked for.
        offset: u64,
        /// The buffer's length.
        length: u64,
        /// The arguments' bytes.
        needed: u64,
    },
    /// A dispatch whose kernel, or a draw whose vertex or fragment function, reaches a buffer
    /// bound where its address, the buffer's `gpuAddress` plus the bind offset, is not a multiple
    /// of the alignment the function holds it to: the argument's (`air.arg_type_align_size`, at
    /// most 16), but 4 for an argument of 8 or 16 that a dispatch of a function's kernel, or a
    /// draw of a function's vertex or fragment function, binds at a multiple of 4, or 8 where a
    /// 64-bit atomic may reach that buffer. Plain Metal runs such a dispatch or draw at addresses
    /// of its own: an Apple M3 Max reaches each element at its address rounded down to the
    /// smaller of the element's alignment and 4 (`probes/misaligned_buffer_binds.m` in the
    /// conformance crate), which is not emulated. At a multiple of 4 that is each element's own
    /// address, which the dispatch or draw reaches through a variant of its functions that holds
    /// the buffer to 4 (`LoweringInputs::word_bound_buffers`); a function the consumer compiled
    /// has no such variant. A kernel's argument of 4 whose accesses state 16, a `float *` read
    /// through a `float4 *`, is held to 16 the same way where the device binds a kernel's buffers
    /// (`LoweringInputs::stated_alignments`).
    ///
    /// Basis: metal-documented (Metal's API validation refuses the bind offset: "must be a
    /// multiple of 4 but was set to 2" for a `uint *` argument bound at offset 2, an Apple M3 Max,
    /// macOS 27.0.1, `probes/vector_access_placement.m` in the conformance crate).
    BufferOffsetAlignment {
        /// The buffer argument index.
        index: u32,
        /// The bind offset.
        offset: u64,
        /// The alignment in bytes the function holds the address to.
        alignment: u64,
    },
    /// A grant of an index already granted ([`Device::grant_indices`](crate::Device::grant_indices)).
    /// Metal has no counterpart: Metal chooses its resource IDs itself.
    ///
    /// Basis: ours (each index has one grant, so each resource ID names one object).
    IndicesGranted {
        /// The class of the index.
        class: IndexClass,
        /// The first index of the range that is granted already.
        index: u32,
    },
    /// A texture, a sampler state or a pipeline state's constexpr sampler at an index no grant
    /// of its class holds ([`Device::new_texture`](crate::Device::new_texture),
    /// [`Device::new_sampler_state`](crate::Device::new_sampler_state),
    /// [`Device::new_compute_pipeline_state`](crate::Device::new_compute_pipeline_state)). Metal
    /// has no counterpart.
    ///
    /// Basis: ours (an object takes an index the consumer was granted).
    IndicesNotGranted {
        /// The class of the index.
        class: IndexClass,
        /// The index that is not granted.
        index: u32,
    },
    /// A number that no pipeline state can have as its `gpuResourceID`, or that the state cannot
    /// ([`Device::grant_pipeline_state_ids`](crate::Device::grant_pipeline_state_ids),
    /// [`ComputePipelineState::set_gpu_resource_id`](crate::ComputePipelineState::set_gpu_resource_id),
    /// [`RenderPipelineState::set_gpu_resource_id`](crate::RenderPipelineState::set_gpu_resource_id)).
    /// Metal has no counterpart: Metal chooses its resource IDs itself.
    ///
    /// Basis: ours (each number names one state for as long as anything holds it).
    PipelineStateId {
        /// The number.
        id: u64,
        /// Why not.
        cause: PipelineStateIdCause,
    },
    /// A texture shaders reach made without an index, or one they do not reach made with one
    /// ([`Device::new_texture`](crate::Device::new_texture)). Shaders reach a texture made for
    /// shader reads or writes (the private bit `BlockWritesOnly`, `0x10000`, a write, as Metal
    /// takes it), and a colour render target (a render-target usage of a pixel
    /// format with no depth or stencil), which a fragment function reads through its attachment;
    /// a depth or stencil target made for neither they do not. A texture shaders reach only
    /// through its views is made without one
    /// ([`Device::new_texture_for_views`](crate::Device::new_texture_for_views)). Metal has no
    /// counterpart: Metal gives every texture a resource ID itself.
    ///
    /// Basis: ours (an index is an element of set 1's texture arrays, which only shaders read).
    TextureIndex {
        /// The index given.
        index: Option<u32>,
    },
    /// A texture shaders reach through its views alone, made without an index of its own
    /// ([`Device::new_texture_for_views`](crate::Device::new_texture_for_views), a surface's or a
    /// Direct3D 11 surface's plane made with no index, [`PlaneSpec::index`](crate::PlaneSpec)),
    /// bound to a function's texture slot
    /// ([`ComputeCommandEncoder::set_texture`](crate::ComputeCommandEncoder::set_texture),
    /// [`RenderCommandEncoder::set_vertex_texture`](crate::RenderCommandEncoder::set_vertex_texture),
    /// [`RenderCommandEncoder::set_fragment_texture`](crate::RenderCommandEncoder::set_fragment_texture)).
    /// A slot reads the texture at its index, and this one has none: every read would answer the
    /// null descriptor's zeros. Bind a view of it, which has an index of its own. A texture no
    /// shader reaches (a depth or stencil target whose usage asks neither shader reads nor
    /// writes) has no index either, and binds, as Metal's does: its usage asks no shader read of
    /// it, and a dispatch or draw whose function uses the slot is
    /// [`Refusal::TextureUsageAtSlot`]. Metal has no counterpart: Metal gives every texture a
    /// resource ID.
    ///
    /// Basis: ours (a slot pushes its texture's index, an element of set 1's texture arrays).
    TextureWithoutIndex {
        /// The texture argument index it was bound at.
        index: u32,
    },
    /// A dispatch or draw whose function uses a texture slot where the bound texture's usage lacks
    /// what the function's access there asks: `ShaderRead` for a `sample` or `read` slot, whatever
    /// the function does there (a size query alone included), `ShaderWrite` for a `write` or
    /// `read_write` slot, and both for a `read_write` slot it reads. The usage is the texture's:
    /// Metal's unknown usage takes every use, the private bit `BlockWritesOnly` (`0x10000`) takes
    /// a write as `ShaderWrite` does (Metal's validation passes the write, an Apple M3 Max, macOS
    /// 27.0.1), and a view's is its texture's, a view made with a swizzle included (the runtime's
    /// known gap: its write runs, where Metal's validation stops it). A `sample` or `read` slot
    /// reads a colour render target of one sample made without `ShaderRead` usage, as plain Metal
    /// does, where the texture has a sampled element all the same (docs/RESOURCE-ID.md), and is not
    /// refused. The bind takes the texture, as Metal's does; the command binds and records nothing.
    /// Else, without the usage a slot reaches no element of the texture's (a texture no shader
    /// reaches has no index, one not made for shader reads has a null sampled element, one not made
    /// for shader writes no storage element), so its reads would answer zeros and its writes would
    /// be dropped.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: `setTexture:atIndex:` binds the
    /// texture and plain Metal reads its texels; a kernel's writes to a texture made without
    /// `ShaderWrite` land in some and not in others: none in a Private `BGRA8Unorm`, `RGBA16Float`
    /// or `R32Float` one of `ShaderRead` or of `RenderTarget` usage, all in a Shared `BGRA8Unorm`
    /// one of either; Metal's validation asserts at the
    /// dispatch "Compute Function(k_read): reads texture (`t[0]`) whose usage (0x04) doesn't
    /// specify MTLTextureUsageShaderRead (0x01)", "writes texture (`t[0]`) whose usage (0x01)
    /// doesn't specify MTLTextureUsageShaderWrite (0x02)" for an `access::write` argument the
    /// function only asks the width of, and at the draw "Fragment Function(f_first): Shader reads
    /// texture (`t[0]`) whose usage (0x04) doesn't specify MTLTextureUsageShaderRead (0x01)").
    TextureUsageAtSlot {
        /// The function's stage: [`Stage::Kernel`],
        /// [`Stage::Vertex`] or [`Stage::Fragment`].
        stage: Stage,
        /// The texture argument index.
        index: u32,
        /// The bound texture's usage: its descriptor's, Metal's unknown usage as the four uses
        /// Metal answers for it.
        usage: TextureUsage,
    },
    /// A texture with a width, height or depth of 0.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal asserts
    /// "MTLTextureDescriptor has width of zero", and the same for a height of zero).
    TextureZeroExtent,
    /// A texture with a height other than 1 of a 1D type, or a depth other than 1 of a type that
    /// is not 3D.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal asserts "the texture type
    /// MTLTextureType1D requires that height is 1", and the same for a 2D texture of depth 2).
    TextureExtentForType,
    /// A cube texture whose width and height differ.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal asserts
    /// "MTLTextureDescriptor width must equal height for cube textures").
    TextureCubeNotSquare,
    /// A texture of a depth or stencil format of a 1D, 1D array or 3D type, or a texture buffer of
    /// one: Metal takes those formats in the 2D and cube types alone, the multisample ones among
    /// them.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal asserts "depth/stencil
    /// pixel formats require texture type of `MTLTextureType2D[Array]` or
    /// `MTLTextureTypeCube[Array]`" for `Depth16Unorm`, `Depth32Float`, `Stencil8` and `Depth32Float_Stencil8`, of a device, of a
    /// heap and in the heap's size query alike; probe `depth_stencil_texture_types.m`).
    DepthStencilTextureType {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
        /// The type asked for.
        texture_type: TextureType,
    },
    /// A texture with an array length of 0, or other than 1 of a type that is not an array.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal asserts
    /// "MTLTextureDescriptor has arrayLength of zero", where an array length of 2 is made).
    TextureArrayLength {
        /// The array length asked for.
        array_length: u32,
    },
    /// A texture with a mipmap level count of 0, more than its full chain's, or more than 1 of a
    /// multisample or 1D type.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal asserts "requests 5
    /// mipmap levels, but the dimensions (8, 8, 1) can only support a maxiumum of 4 levels", and
    /// the same for 0).
    TextureLevelCount {
        /// The levels asked for.
        levels: u32,
        /// The most the type and extent take.
        max: u32,
    },
    /// A texture with a sample count of 0, or other than 1 of a type that is not multisample.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal asserts "has sampleCount
    /// set but is using a type that does not allow sampleCount" for 0 and for 2 of a 2D texture).
    TextureSampleCount {
        /// The sample count asked for.
        sample_count: u32,
    },
    /// A texture with a swizzle other than each channel from itself and shader-write usage (or
    /// render-target usage on a texture buffer).
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal asserts "Texture swizzling
    /// is not compatable with MTLTextureUsageShaderWrite", where a swizzle of read usage alone is
    /// made; texture-buffer render-target usage with a swizzle stays conservatively refused without
    /// a separate measurement).
    TextureSwizzleWithWrites,
    /// [`Texture::replace_region`](crate::Texture::replace_region) or
    /// [`Texture::get_bytes`](crate::Texture::get_bytes) of a Private or Memoryless texture.
    ///
    /// Basis: metal-documented (Apple's documentation of `MTLStorageModePrivate`: "The resource is
    /// accessible only to the GPU.").
    TextureBytesPrivate,
    /// A view of a texture of `Memoryless` storage
    /// ([`Texture::new_texture_view`](crate::Texture::new_texture_view),
    /// [`Texture::new_texture_view_with_swizzle`](crate::Texture::new_texture_view_with_swizzle)).
    /// Metal answers nil, whatever the view's format, type, levels or slices.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, `probes/memoryless_uses.m`: every view
    /// of a memoryless texture is nil).
    MemorylessView,
    /// A texture that is no view of another, among those
    /// [`Texture::retarget_views`](crate::Texture::retarget_views) makes again as views of another
    /// image: it has no levels and slices of an image under it to take of the other.
    ///
    /// Basis: ours (the call has no Metal counterpart).
    NotATextureView,
    /// [`Texture::replace_region`](crate::Texture::replace_region),
    /// [`Texture::get_bytes`](crate::Texture::get_bytes) or a blit copy
    /// ([`BlitCommandEncoder::copy_from_texture`](crate::BlitCommandEncoder::copy_from_texture),
    /// [`BlitCommandEncoder::copy_from_texture_slices_and_levels`](crate::BlitCommandEncoder::copy_from_texture_slices_and_levels))
    /// of a level or slice past the texture's, or of a region that leaves the level (but whole
    /// blocks ending inside the level's last block, which plain Metal copies whole) or is off the
    /// format's block grid.
    ///
    /// Basis: ours (no texel of the texture is there to copy).
    TextureRegion {
        /// The level asked for.
        level: u32,
        /// The slice asked for.
        slice: u32,
    },
    /// [`Texture::replace_region`](crate::Texture::replace_region) or
    /// [`Texture::get_bytes`](crate::Texture::get_bytes) with rows closer than a row of the
    /// region, images closer than an image of it, or bytes too few for it.
    ///
    /// Basis: ours (the call would read or write past the bytes it is given, or one texel's
    /// bytes over another's).
    TextureBytesLayout {
        /// The bytes from one row's start to the next's.
        bytes_per_row: u64,
        /// The bytes from one image's start to the next's.
        bytes_per_image: u64,
        /// The bytes given.
        len: u64,
    },
    /// A texture whose contents the runtime does not save or restore
    /// ([`Texture::contents_info`](crate::Texture::contents_info),
    /// [`Texture::export_contents`](crate::Texture::export_contents),
    /// [`Texture::import_contents`](crate::Texture::import_contents)): they are another object's.
    /// Metal has no counterpart.
    ///
    /// Basis: ours (each texel is saved once, by the object that holds it).
    NoTextureContents {
        /// Why.
        cause: TextureContentsCause,
    },
    /// An import ([`Texture::import_contents`](crate::Texture::import_contents)) of the contents
    /// of a texture this one is not made as: nothing is written. Metal has no counterpart.
    ///
    /// Basis: ours (the pieces' cut and bits follow from the texture they are of).
    TextureContentsDiffer {
        /// The first thing that differs.
        differs: TextureContentsDiffers,
    },
    /// A piece the contents do not have, or bytes that do not take it: fewer than the piece's for
    /// [`Texture::export_contents`](crate::Texture::export_contents), other than its for
    /// [`Texture::import_contents`](crate::Texture::import_contents). Metal has no counterpart.
    ///
    /// Basis: ours (a public call's check of its arguments).
    TextureContentsPiece {
        /// The piece named.
        piece: u32,
        /// The bytes given.
        len: u64,
        /// The piece's bytes; `None` where the contents have no such piece.
        needs: Option<u64>,
    },
    /// [`Texture::export_contents`](crate::Texture::export_contents) or
    /// [`Texture::import_contents`](crate::Texture::import_contents) while a command buffer of the
    /// device is committed and not yet completed, which may write the texture:
    /// [`Device::wait_idle`](crate::Device::wait_idle) first, and take its answer. Metal has no
    /// counterpart.
    ///
    /// Basis: ours (contents are of one moment, never part before and part after a command
    /// buffer).
    ContentsInFlight {
        /// The command buffers in flight.
        command_buffers: u64,
    },
    /// [`BlitCommandEncoder::copy_from_buffer`](crate::BlitCommandEncoder::copy_from_buffer) or
    /// [`BlitCommandEncoder::copy_from_texture_to_buffer`](crate::BlitCommandEncoder::copy_from_texture_to_buffer)
    /// whose offset or row stride, for a format of single texels, is no whole number of its
    /// texels; whose rows or images are closer than the region's; or whose region runs past the
    /// buffer's end. A row stride of a region one row high and an image stride of one one image
    /// deep are not read.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, probe `blit_buffer_copy_rules.m` in
    /// the conformance crate: Metal's validation layer stops an RGBA8Unorm offset of 2,
    /// `sourceOffset (2) must be a multiple of 4 bytes`, a row stride of 18, `sourceBytesPerRow
    /// (18) must be a multiple of 4 bytes`, and the same of a copy into a buffer, a row stride of
    /// 12 for rows of 16 bytes, an image stride of 12 for images of 16, and a region 16 bytes past
    /// the buffer's end, `totalBytesUsed(4112) must be <= [sourceBuffer length](4096)`; it takes an
    /// R8Unorm offset of 2, a row stride of 0 for one row, image strides of no whole number of
    /// rows, and an image stride on a 2D texture and on a slice of a 1D array).
    BufferCopyLayout {
        /// The region's first byte in the buffer.
        offset: u64,
        /// The bytes from one row's start to the next's.
        bytes_per_row: u64,
        /// The bytes from one image's start to the next's.
        bytes_per_image: u64,
        /// The buffer's length.
        len: u64,
    },
    /// [`BlitCommandEncoder::fill_buffer`](crate::BlitCommandEncoder::fill_buffer) of an empty
    /// range, or of one past the buffer's end.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, probe `blit_fill_rules.m` in the
    /// conformance crate: Metal's validation layer stops both, `range.length(0) must not be 0` and
    /// `(range.location + range.length)(68) must be <= [buffer length](64)`).
    FillRange {
        /// The range's first byte.
        start: u64,
        /// The byte after its last.
        end: u64,
        /// The buffer's length.
        len: u64,
    },
    /// [`Texture::new_texture_view`](crate::Texture::new_texture_view) of an empty range of levels
    /// or slices, or of one past the texture's.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, probe `texture_view_rules.m` in the
    /// conformance crate: Metal's validation layer stops each, `(newLevelRange.location +
    /// newLevelRange.length)(4) must be <= [texture mipmapLevelCount](3)`, `newLevelRange.length
    /// must not be 0` and `(newSliceRange.location + newSliceRange.length)(4) must be <= (3)`).
    TextureViewRange {
        /// The view's first level in the texture.
        level: u32,
        /// Its levels.
        level_count: u32,
        /// The view's first slice in the texture: an array's element, or a cube's face.
        slice: u32,
        /// Its slices.
        slice_count: u32,
    },
    /// [`Texture::new_texture_view`](crate::Texture::new_texture_view) of a slice count the view's
    /// type does not take: other than one for a 1D, 2D or 2D multisample view, other than six for a cube, or not a
    /// multiple of six for a cube array.
    ///
    /// Basis: metal-documented (Apple's `makeTextureView(pixelFormat:textureType:levels:slices:)`
    /// page: "The length value of the sliceRange parameter needs to be 6 if the new texture type
    /// value is MTLTextureType.typeCube, or a multiple of 6 if the new texture type value is
    /// MTLTextureType.typeCubeArray"; and measured on an Apple M3 Max, macOS 27.0.1: plain Metal
    /// asserts "newSliceRange.length(2) must equal (1) for textureType (MTLTextureType2D)",
    /// and on an Apple M4 Pro, macOS 27.2.1, Metal validation asserts
    /// "newSliceRange.length(2) must equal (1) for textureType (MTLTextureType1D)").
    TextureViewSlices {
        /// The view's texture type.
        texture_type: TextureType,
        /// Its slices.
        slice_count: u32,
    },
    /// [`Texture::new_texture_view`](crate::Texture::new_texture_view) of a pixel format Metal does
    /// not view the texture as: with `PixelFormatView` usage, any but its own, its sRGB sibling, a
    /// combined depth and stencil format's stencil and the uncompressed colour formats of the same
    /// bytes a texel (`metal2vulkan::metal::format::views_with_usage`); without it, also those
    /// colour formats but one held in the image's own Vulkan format, its component mapping alone
    /// another, which Metal's validation stops and the runtime makes, as plain Metal makes it.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, probe `texture_view_rules.m` in the
    /// conformance crate: Metal's validation layer stops a view of another format of a texture of
    /// `ShaderRead` usage, `R32Uint`, `RGBA8Uint`, `BGRA8Unorm` and `BGRA8Unorm_sRGB` of
    /// `RGBA8Unorm`, `A8Unorm`, `R8Snorm` and `R8Uint` of `R8Unorm`, `R16Unorm` of `RG8Unorm`,
    /// "texture usage (0x01) doesn't specify MTLTextureUsagePixelFormatView (0x10)", and makes it
    /// where the usage adds `PixelFormatView`; plain Metal makes each, a blit out of it reading the
    /// texture's bytes; Apple's `makeTextureView` and `MTLTextureUsage.pixelFormatView` pages state
    /// the rest).
    TextureViewFormat {
        /// The texture's pixel format.
        texture: PixelFormat,
        /// The view's.
        view: PixelFormat,
    },
    /// [`BlitCommandEncoder::generate_mipmaps`](crate::BlitCommandEncoder::generate_mipmaps) of a
    /// texture of more than one level whose pixel format is not a colour-renderable, filterable
    /// one: a depth or stencil, compressed, YCbCr or integer format.
    ///
    /// Basis: metal-measured (Apple's `generateMipmaps(for:)` page: mipmap generation works only
    /// for textures with colour-renderable and colour-filterable pixel formats; Metal's API
    /// validation stops the others, measured on an Apple M3 Max and an M4).
    MipmapFormat {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
    },
    /// A texture of `GBGR422` or `BGRG422` that breaks one of Metal's rules for the format, `rule`
    /// naming which: a type other than 2D, an odd width, more than one level, or a view of one.
    ///
    /// Basis: metal-measured (our probe on an Apple M3 Max, macOS 27.0.1: plain Metal asserts
    /// "MTLPixelFormat422 requires even width", "MTLTextureDescriptor requests 4 mipmap levels,
    /// but the MTLPixelFormat422 pixel format does not support mipmaps", and for a view "source
    /// texture pixelFormat (MTLPixelFormatGBGR422) not castable"; the SDK's `MTLPixelFormat.h`:
    /// "422 textures must have a width that is a multiple of 2, and can only be used for 2D
    /// non-mipmap textures").
    ChromaPairs {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
        /// The rule it breaks.
        rule: ChromaPairsRule,
    },
    /// A texture of `RGB8_420_2P` or `RGB10_420_2P` held as its planes
    /// ([`Buffer::new_ycbcr_texture`](crate::Buffer::new_ycbcr_texture)) of `RenderTarget` usage,
    /// or of Metal's unknown usage, whose width or height is odd: its chroma is halved on both
    /// axes.
    ///
    /// Basis: metal-measured (the conformance cases `ycbcr-plane-targets-odd-makes` and
    /// `ycbcr-plane-targets-odd-makes-codes10`, recorded on an
    /// Apple M3 Max, macOS 27.0.1: `newTextureWithDescriptor:iosurface:plane:` of `RGB8_420_2P`
    /// over a `420f` surface, and of `RGB10_420_2P` over an `x420` one, of 7 x 5, 7 x 4 and 8 x 5
    /// returns nil with
    /// `MTLTextureUsageRenderTarget` beside `MTLTextureUsageShaderRead` and with
    /// `MTLTextureUsageUnknown`, and makes each with `MTLTextureUsageShaderRead` alone; an
    /// `RGB8_444_2P` texture of 7 x 5 is made with render-target usage).
    YCbCrTargetExtent {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
        /// The texture's width.
        width: u32,
        /// The texture's height.
        height: u32,
    },
    /// [`BlitCommandEncoder::copy_from_texture`](crate::BlitCommandEncoder::copy_from_texture), or
    /// a copy of whole slices and levels
    /// ([`BlitCommandEncoder::copy_from_texture_slices_and_levels`](crate::BlitCommandEncoder::copy_from_texture_slices_and_levels)),
    /// between textures of two pixel formats, or of two sample counts.
    ///
    /// Apple documents one pixel format and one sample count for the copy (the basis), and outside
    /// that rule the Macs answer apart. The probe `blit_copy_format_pairs.m` in the conformance
    /// crate copies a 4x4 region of Private textures (and on the M3 Max of Shared ones too) between
    /// ten pairs of formats of one texel size, `R8Unorm` into `R8Uint`, `R8Snorm` and `R8Sint`,
    /// `R8Uint` into `R8Unorm`, `RG8Unorm` into `R16Uint`, `R16Float` into `R16Uint`, and
    /// `RGBA8Unorm` into `R32Uint`, `RGBA8Uint`, `BGRA8Unorm` and `RGBA8Unorm_sRGB`, plainly and
    /// under Metal's API validation layer. On the Apple M3 Max (macOS 27.0.1), plain Metal copies
    /// the bytes as they are, and the validation layer stops every pair with
    /// `[sourceTexture pixelFormat](...) must equal [destinationTexture pixelFormat](...)`, as it
    /// stops sRGB, float, depth and compressed pairs and a source of four samples into one of one
    /// (`[sourceTexture sampleCount](4) must equal [destinationTexture sampleCount](1)`). On the
    /// AMD Radeon Pro 5300M (macOS 26.7.1), Metal copies the bytes as they are, plainly and under
    /// the validation layer. On the Intel UHD Graphics 630 of the same MacBook (macOS 26.7.1), the
    /// copy completes, plainly and under the validation layer, and leaves the destination
    /// unwritten. macOS 26.7.1's validation layer takes a depth or compressed pair of one texel or
    /// block size too, and stops a pair of two texel sizes, `R8Unorm` into `RGBA8Unorm`, with
    /// `[sourceTexture pixelFormat](...) must be compatible with [destinationTexture
    /// pixelFormat](...)`, and two sample counts as macOS 27.0.1's does.
    ///
    /// Basis: metal-documented (Apple's page for the region copy,
    /// `copy(from:sourceSlice:sourceLevel:sourceOrigin:sourceSize:to:...:destinationOrigin:)`, on
    /// the destination texture: "The pixel format is the same as `sourceTexture`. The sample count
    /// is the same as `sourceTexture`.").
    TextureCopyMismatch {
        /// The source texture's pixel format.
        source: PixelFormat,
        /// The destination texture's pixel format.
        destination: PixelFormat,
    },
    /// [`BlitCommandEncoder::copy_from_texture_slices_and_levels`](crate::BlitCommandEncoder::copy_from_texture_slices_and_levels)
    /// of a level whose size is not that of the level it goes to, or
    /// [`BlitCommandEncoder::copy_from_texture_to_texture`](crate::BlitCommandEncoder::copy_from_texture_to_texture)
    /// between two textures neither of which has a level of the other's first level's size.
    ///
    /// On an Apple M3 Max, macOS 27.0.1 (probe `whole_surface_copies.m` in the conformance crate),
    /// Metal's API validation layer stops both: "sourceTexture.width(8) at mip 0 must match
    /// destinationTexture.width(4) at mip level 0", and for a source of 16 x 16 and one level into
    /// a destination of 8 x 8, "`sourceLevel(1) must be < [sourceTexture mipmapLevelCount](1)`".
    /// Plain Metal copies the texels both levels hold in the first call; in the second it copies
    /// nothing from the 16 x 16 texture, and ends the process between 8 x 8 and 3 x 3.
    ///
    /// Basis: metal-documented (`MTLBlitCommandEncoder.h`: "The sourceLevel mip in sourceTexture
    /// must have the same dimension as the destinationLevel mip in destinationTexture", and either
    /// texture "must have a mip M with identical dimensions as the first mip of" the other).
    TextureCopySize {
        /// The source level's size, the first level's where no level pairs.
        source: [u32; 3],
        /// The destination level's size, the first level's where no level pairs.
        destination: [u32; 3],
    },
    /// A blit copy between a texture placed in a heap
    /// ([`Device::new_heap_texture`](crate::Device::new_heap_texture)) and a resource whose
    /// memory meets the texture's, which the two then alias, other than a copy of a whole level
    /// into a whole level between two textures placed in a heap: a region of a buffer
    /// ([`BlitCommandEncoder::copy_from_buffer`](crate::BlitCommandEncoder::copy_from_buffer),
    /// [`BlitCommandEncoder::copy_from_texture_to_buffer`](crate::BlitCommandEncoder::copy_from_texture_to_buffer)
    /// and their options forms), a texture in place over a buffer
    /// ([`Buffer::new_texture`](crate::Buffer::new_texture)), or part of a level of another
    /// texture placed in a heap
    /// ([`BlitCommandEncoder::copy_from_texture`](crate::BlitCommandEncoder::copy_from_texture)).
    /// The whole-level copy goes through a texture of the runtime's own.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, probe `overlapping_alias_copies.m`
    /// in the conformance crate: Metal's validation layer stops a copy between a buffer and a
    /// texture over its bytes in a placement heap, either way, and the region method between two
    /// textures over each other's bytes, over part of a level or all of it, with "blitting between
    /// aliasing resources is defined on a placement heap only when using a blit method copying
    /// entire texture surfaces, or when copying between buffers", and `copyFromTexture:toTexture:`
    /// between a heap texture and a linear texture over a heap buffer at its bytes with "blitting
    /// between aliasing resources is defined on a placement heap only when both textures are linear
    /// and have the same bufferBytesPerRow value"; with the layer off, each gives the source's
    /// bytes from before the copy).
    AliasingCopy {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
    },
    /// A texture over a buffer ([`Buffer::new_texture`](crate::Buffer::new_texture)) whose rows
    /// are not a whole number of texels apart or are closer than a row, whose offset is not a
    /// whole number of texels, or whose texels run past the buffer; a texture buffer
    /// (`MTLTextureTypeTextureBuffer`) whose `bytesPerRow` is less than its width's bytes, or
    /// whose texels run past the buffer.
    ///
    /// Basis: ours (a linear image and a copy read rows whole texels apart from a texel's start,
    /// and texels past the buffer would lie in memory it does not hold).
    BufferTextureLayout {
        /// The texture's offset in the buffer.
        offset: u64,
        /// Its rows' pitch.
        bytes_per_row: u64,
        /// The buffer's length.
        len: u64,
    },
    /// A texture over a buffer of a compressed, depth or stencil pixel format, `class` naming
    /// which: [`Buffer::new_texture`](crate::Buffer::new_texture) and its in-place and fenced
    /// forms, a texture buffer's descriptor among them,
    /// [`Buffer::new_tiled_texture`](crate::Buffer::new_tiled_texture), and
    /// [`Buffer::texture_copy_cause`](crate::Buffer::texture_copy_cause). Refused at the make on
    /// every device, decided by the format alone, ahead of the call's other checks. A format of
    /// both depth and stencil is of the depth class.
    ///
    /// Basis: metal-documented (Apple's page for `makeTexture(descriptor:offset:bytesPerRow:)`,
    /// as fetched on 2026-12-15: its table of the descriptor values a linear texture takes gives
    /// the pixel format as "Any ordinary or packed color MTLPixelFormat, except
    /// MTLPixelFormat.gbgr422 and MTLPixelFormat.bgrg422"; the SDK header's comment on
    /// `newTextureWithDescriptor:offset:bytesPerRow:` names no format. For the tiled form, which
    /// is not in Metal's public headers, measured on an AMD Radeon Pro 5300M and an Intel UHD
    /// Graphics 630, macOS 26.7.1, `probes/linear_texture_pitches.m`'s `tiledfmt` in the
    /// conformance crate: Metal's API validation ends the make of `BC1_RGBA`, `Depth32Float`,
    /// `Depth16Unorm` and `Stencil8` over a Shared buffer with "Textures with compressed pixel
    /// formats cannot be created from a buffer and must be created as a standalone texture.", and
    /// the same with "depth" and "stencil"; with the validation layer off, Metal makes the
    /// `BC1_RGBA` texture, and the depth and stencil ones of a Private descriptor).
    BufferTextureFormat {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
        /// Its class.
        class: BufferTextureClass,
    },
    /// A texture over a buffer asked of
    /// [`Buffer::new_texture_in_place`](crate::Buffer::new_texture_in_place) that
    /// [`Buffer::new_texture`](crate::Buffer::new_texture) would make as the counted copy, an
    /// image of its own that the device copies the bytes into and back: `cause` is why, the cause
    /// its copies would count under, as
    /// [`Buffer::texture_copy_cause`](crate::Buffer::texture_copy_cause) answers it. Metal makes
    /// every texture over a buffer in place.
    ///
    /// Basis: ours (the call makes a texture in place or none, so that the consumer keeps the
    /// bytes in a texture of its own where the device's linear image does not take them).
    TextureNotInPlace {
        /// Why `new_texture` would copy it.
        cause: OverCause,
    },
    /// A tiled texture ([`Buffer::new_tiled_texture`](crate::Buffer::new_tiled_texture)) over a
    /// Private buffer, or a Managed buffer with a device copy
    /// ([`Device::new_managed_buffer`](crate::Device::new_managed_buffer) without unified memory):
    /// `storage_mode` is the buffer's. Metal answers nil for the tiled form there. With unified
    /// memory a Managed buffer is its bytes, as a Shared buffer is, and the tiled form is made
    /// over it, as Metal makes one there. The form is not in Metal's public headers.
    ///
    /// Basis: metal-measured (an AMD Radeon Pro 5300M and an Intel UHD Graphics 630, macOS
    /// 26.7.1, `probes/linear_texture_pitches.m` in the conformance crate: nil over a Private
    /// buffer on both devices, and over a Managed buffer on the 5300M, which keeps a device copy;
    /// the UHD 630, whose memory is unified, makes one over a Managed buffer).
    TiledTextureNotShared {
        /// The buffer's storage mode.
        storage_mode: StorageMode,
    },
    /// A call on a tiled texture made with its bytes to come
    /// ([`Device::new_tiled_texture`](crate::Device::new_tiled_texture)), or a naming of bytes for
    /// a texture that takes none: `cause` says which. The consumer's own order of calls, never a
    /// Metal program's.
    ///
    /// Basis: ours (Metal makes the texture over a buffer whose bytes it holds; the consumer that
    /// names them later holds them itself).
    TiledTextureSource {
        /// Which call, and why.
        cause: TiledSourceCause,
    },
    /// A texture in place over host memory's import whose make the caller's
    /// [`RestoreFence`](crate::RestoreFence) refused: its `before` answered `reason`, on the make's
    /// thread, before anything of the restore was recorded. Nothing is saved, moved or written
    /// back, no texture is made, and the fence's `after` does not run. Only
    /// [`Buffer::new_texture_in_place_fenced`](crate::Buffer::new_texture_in_place_fenced) gives a
    /// fence, and only a make that restores the bytes calls it. Metal's make touches no bytes and
    /// has no such span, so it has no such refusal.
    ///
    /// Basis: ours (the caller's own fence refuses its own make; Metal has no span to fence).
    RestoreFenceRefused {
        /// The fence's reason, as its `before` answered it.
        reason: &'static str,
    },
    /// A texture buffer (`MTLTextureTypeTextureBuffer`) over a buffer
    /// ([`Buffer::new_texture`](crate::Buffer::new_texture)) whose offset is not a multiple of the
    /// device's minimum texture-buffer alignment for its pixel format
    /// ([`Device::minimum_texture_buffer_alignment`](crate::Device::minimum_texture_buffer_alignment)),
    /// which may differ from what another device answers for the same format. Plain Metal takes
    /// an offset off its own alignment, which Metal's validation stops (the conformance crate's
    /// `buffer-textures-made`: offsets of 4, 8, 20 and 33 bytes of an `R32Uint` texture buffer,
    /// on an Apple M3 Max); a Vulkan buffer view takes none off the device's.
    ///
    /// Basis: metal-documented (`MTLDevice.h`: `minimumTextureBufferAlignmentForPixelFormat:`
    /// "Returns the minimum alignment required for offset and rowBytes when creating a texture
    /// buffer from a buffer").
    TextureBufferAlignment {
        /// The texture buffer's pixel format.
        pixel_format: PixelFormat,
        /// Its offset in the buffer.
        offset: u64,
        /// The device's minimum texture-buffer alignment for the pixel format.
        alignment: u64,
    },
    /// A texture buffer (`MTLTextureTypeTextureBuffer`) made other than over a buffer or in a
    /// heap: [`Device::new_texture`](crate::Device::new_texture),
    /// [`Device::new_texture_for_views`](crate::Device::new_texture_for_views) and
    /// [`Device::new_drawable_texture`](crate::Device::new_drawable_texture) of a texture buffer's
    /// descriptor. The consumer places a buffer of the texture buffer's bytes, as it places every
    /// buffer, and makes it over that buffer with
    /// [`Buffer::new_texture`](crate::Buffer::new_texture), or makes it in a heap
    /// ([`Device::new_heap_texture`](crate::Device::new_heap_texture)), where Metal's
    /// `newTextureWithDescriptor:` of a texture buffer's descriptor allocates the bytes itself.
    ///
    /// Basis: ours (a texture buffer's texels are a buffer's bytes, read through a buffer view of
    /// the buffer; the runtime places no buffer of its own outside the consumer's heaps).
    TextureBufferNotOverBuffer,
    /// A heap texture whose image, or a texture buffer's texels, do not lie in its heap
    /// ([`Device::new_heap_texture`](crate::Device::new_heap_texture),
    /// [`Device::new_heap_texture_for_views`](crate::Device::new_heap_texture_for_views)): past
    /// the heap's end at its offset, at an offset in the block that is not a multiple of the
    /// alignment, or in a heap range that leaves its block. The size and alignment are the
    /// device's image's, or a texture buffer's texels' at its texel-buffer alignment, as
    /// [`Device::heap_texture_size_and_align`](crate::Device::heap_texture_size_and_align)
    /// answers them, which may exceed what another device answered for the same descriptor.
    ///
    /// Basis: ours (an image bound past its heap's range would take memory the heap does not
    /// hold, and Vulkan binds an image only at its alignment, and views a texel buffer only at its
    /// offset alignment).
    HeapTexturePlace {
        /// The texture's offset in the heap.
        offset: u64,
        /// The bytes the texture takes.
        size: u64,
        /// What its offset in the block is to be a multiple of.
        align: u64,
        /// The heap's bytes.
        heap_len: u64,
    },
    /// A drawable's texture ([`Device::new_drawable_texture`](crate::Device::new_drawable_texture))
    /// of a descriptor that is not a 2D texture of one level of the swapchain's image extent, or
    /// over a swapchain whose images have more than one array layer. Metal has no counterpart: a
    /// `CAMetalLayer` makes its drawables' textures itself, each a 2D texture of the layer's
    /// drawable size.
    ///
    /// Basis: ours (the texture is the swapchain's image, which the descriptor states).
    DrawableDescriptor,
    /// A drawable's texture ([`Device::new_drawable_texture`](crate::Device::new_drawable_texture))
    /// over a swapchain whose image format is not the one the runtime holds the descriptor's pixel
    /// format in on this device. The formats are `VkFormat` values.
    ///
    /// Basis: ours (the texture's views and copies read the image in the format the runtime holds
    /// the pixel format in).
    DrawableFormat {
        /// The descriptor's pixel format.
        pixel_format: PixelFormat,
        /// The format the runtime holds it in.
        held: i32,
        /// The swapchain's image format.
        swapchain: i32,
    },
    /// A drawable's texture ([`Device::new_drawable_texture`](crate::Device::new_drawable_texture))
    /// over a swapchain whose image usage lacks some of what the runtime's own texture of the
    /// descriptor has: transfer source and destination always, as the CPU and blits reach any
    /// Metal texture, and the sampled, storage and colour attachment usage of its shader-read,
    /// shader-write and render-target usage. `missing` is a `VkImageUsageFlags` value.
    ///
    /// Basis: ours (each of the texture's uses takes its image's usage).
    DrawableUsage {
        /// The usage the swapchain's images lack.
        missing: u32,
    },
    /// [`Texture::drawable_acquired`](crate::Texture::drawable_acquired),
    /// [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable) or
    /// [`CommandBuffer::present_drawable`](crate::CommandBuffer::present_drawable) of a texture
    /// that is not over a swapchain's image, or a view of one.
    ///
    /// Basis: ours (only a swapchain's image is acquired and presented).
    NotDrawable,
    /// [`Texture::drawable_acquired`](crate::Texture::drawable_acquired) or
    /// [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable) of a drawable
    /// acquired and not presented since.
    ///
    /// Basis: ours (a swapchain's image is acquired again only once it was presented).
    DrawableAcquired,
    /// [`CommandBuffer::present_drawable`](crate::CommandBuffer::present_drawable) of a drawable
    /// not acquired since its last present, or one a command buffer not yet committed already
    /// presents.
    ///
    /// Basis: ours (a swapchain's image is presented once for each acquire).
    DrawableNotAcquired,
    /// [`CommandBuffer::present_drawable`](crate::CommandBuffer::present_drawable) with a
    /// semaphore the command buffer already signals for another drawable, or
    /// [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable) with a
    /// semaphore the command buffer already waits on.
    ///
    /// Basis: ours (Vulkan signals or waits on a binary semaphore once per operation, and each
    /// acquire or present uses a semaphore of its own).
    DrawableSemaphoreRepeated,
    /// A copy between buffers
    /// ([`BlitCommandEncoder::copy_from_buffer_to_buffer`](crate::BlitCommandEncoder::copy_from_buffer_to_buffer))
    /// whose range, `size` bytes from `offset`, leaves the source or the destination.
    ///
    /// Basis: metal-documented (Metal's validation stops a copy past either buffer's length).
    BufferCopyRange {
        /// The range's offset in the buffer it leaves.
        offset: u64,
        /// The bytes copied.
        size: u64,
        /// That buffer's length.
        len: u64,
    },
    /// A copy within one buffer whose source and destination ranges share bytes. Two buffers
    /// whose ranges share bytes (placed over each other in a heap, or in one block) are aliases,
    /// and copy as memmove does
    /// ([`BlitCommandEncoder::copy_from_buffer_to_buffer`](crate::BlitCommandEncoder::copy_from_buffer_to_buffer)).
    ///
    /// Basis: metal-documented (Apple's page for `copy(from:sourceOffset:to:destinationOffset:size:)`:
    /// "You can pass the same buffer to the sourceBuffer and destinationBuffer parameters if size
    /// is less than the distance between sourceOffset and destinationOffset". The bytes plain
    /// Metal leaves differ by device: it runs the copy, its API validation on, and on an Apple M3
    /// Max, macOS 27.0.1, arm64 and x86_64 under Rosetta, and on a Radeon Pro 5300M, macOS 26.7.1,
    /// every overlap equals memmove's, forward and backward, Shared and Private, 64 bytes to 16 MiB
    /// in five runs each; on that Mac's UHD Graphics 630 a forward overlap, destination above
    /// source, of 64 KiB and up differs from memmove's in each of five runs, at the same first byte
    /// and in the same count of bytes, while the smaller and the backward ones equal it).
    BufferCopyOverlap {
        /// The offset in the source.
        source_offset: u64,
        /// The offset in the destination.
        destination_offset: u64,
        /// The bytes copied.
        size: u64,
    },
    /// A render pass attachment
    /// ([`CommandBuffer::render_command_encoder`](crate::CommandBuffer::render_command_encoder))
    /// whose texture was made without `RenderTarget` usage, where its image has no usage a pass
    /// renders with. Plain Metal renders into it all the same, and so does the runtime where the
    /// image can be rendered into as it is: a colour texture of one sample, 2D, a 2D array, a cube
    /// or a cube array, whose format the device renders and its image holds as itself, which has
    /// the attachment usage for the passes that resolve into it
    /// ([`RenderPassKind::ResolveUsage`]), or one whose image holds its word for its levels
    /// ([`Gap::MipmapFilter`]). Another would need more memory on some devices, and is
    /// refused with the first cause that holds.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal clears, loads, draws into
    /// and stores such a texture as one of the usage; Metal's validation stops the descriptor:
    /// "Texture at colorAttachment\[0\] has usage (0x01) which doesn't specify
    /// MTLTextureUsageRenderTarget (0x04)").
    AttachmentUsage {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
        /// Why its image is not rendered into.
        cause: AttachmentUsageCause,
    },
    /// A store action that resolves (`MultisampleResolve` or `StoreAndMultisampleResolve`), on a
    /// render pass attachment or set by its encoder, for an attachment with no resolve texture.
    ///
    /// Basis: metal-documented (`MTLRenderPass.h`: `resolveTexture` is "Only used (and
    /// required) if the store action is set to MTLStoreActionMultisampleResolve").
    ResolveTexture,
    /// A resolve of a render pass color attachment of an integer pixel format.
    ///
    /// Basis: metal-measured (on an Apple M3 Max, macOS 27.0.1, Metal's API validation asserts
    /// that `MTLPixelFormatRGBA32Uint` "cannot be a MSAA resolve target" at 4 samples, and plain
    /// Metal writes values no sample holds: the conformance probe `msaa_32bit_formats`,
    /// `int-resolve`; `MTLRenderPass.h` names no resolve of an integer color format, and the other
    /// integer formats and sample counts are unmeasured).
    ResolveFormat {
        /// The attachment's pixel format.
        pixel_format: PixelFormat,
    },
    /// A render pass attachment or resolve texture of a level or slice past its texture's: its own
    /// slice, or the last of the slices a layered pass renders from it
    /// (`renderTargetArrayLength`); or a 3D texture's depth plane past its level's depth, its own
    /// or the last of the planes a layered pass renders from it.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, probe `resolve_depth_planes.m` in the
    /// conformance crate: Metal's validation layer ends the process at the encoder for a resolve
    /// into slice 3 of a 2D texture, `Slice is 3, but the texture has only 1 slices`, and for a
    /// resolve at depth plane 3 of one, `depth plane is 3, but the texture has a depth of 1 at mip
    /// level 0`; with the layer off, plain Metal writes slice and plane 0 instead. The conformance
    /// recording `layered-volume-past-depth`: a pass of two layers from the last of a 3D texture's
    /// four planes, which Metal's validation layer stops (`depth plane + renderTargetArrayLength is
    /// 5, but the texture has a depth of 4 at mip level 0.`), and which plain Metal renders, layer
    /// 0 into the last plane and the layer past the depth dropped, no other plane changed and the
    /// command buffer completed. A level past the texture's was not run: that part is ours, as no
    /// texel of the texture is there to render into).
    AttachmentPlace {
        /// The level asked for.
        level: u32,
        /// The slice asked for: the attachment's own, or the last its pass renders; a 3D texture's
        /// depth plane.
        slice: u32,
    },
    /// A render pass color attachment of a block-compressed, depth or stencil pixel format, a
    /// depth attachment of a format without depth, or a stencil attachment of a format without
    /// stencil.
    ///
    /// Basis: metal-measured (Metal's API validation: not color renderable. On an Apple M3 Max,
    /// macOS 27.0.1, plain Metal makes a render encoder with a `BC1_RGBA` or `ASTC_4x4_LDR` color
    /// attachment, and Metal's API validation layer reports "PixelFormat MTLPixelFormatBC1_RGBA at
    /// color attachment 0 is not color renderable", the same for the ASTC format; a color
    /// attachment takes a color-renderable format, a depth attachment a format with depth and a
    /// stencil attachment a format with stencil, and Metal's validation stops the descriptor).
    AttachmentFormat {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
    },
    /// A render pass with no attachment whose `renderTargetWidth` or `renderTargetHeight` is 0,
    /// or whose `defaultRasterSampleCount` is 0, Metal's default.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1, the API validation layer off,
    /// `probes/no_attachment_passes.m`: a side of 0 makes no encoder, nil, and a count of 0 ends
    /// the process at the encoder, SIGABRT, where 64 by 64 pixels at 1 sample makes one).
    NoAttachmentPass {
        /// `renderTargetWidth`.
        width: u32,
        /// `renderTargetHeight`.
        height: u32,
        /// `defaultRasterSampleCount`.
        samples: u32,
    },
    /// A render pass's sample positions (`setSamplePositions:count:`) other than the device's
    /// own: more positions than the pass's samples; a coordinate outside `[0, 1)`; positions in a
    /// pass of one sample; or positions on a device whose
    /// [`programmable_sample_positions_supported`](crate::Device::programmable_sample_positions_supported)
    /// answers no. A set that comes to the device's own positions is no such set
    /// ([`RenderPassDescriptor::sample_positions`](crate::RenderPassDescriptor::sample_positions)).
    ///
    /// Basis: metal-documented (`MTLRenderPass.h`: the positions are "to be used in MSAA rendering
    /// (i.e. when sample count > 1)" and the count "must be a valid sample count"; `MTLTypes.h`:
    /// a position's range is "[0,1) for both x and y"; `MTLDevice.h`'s
    /// `programmableSamplePositionsSupported`; Metal's validation stops a pass of more positions
    /// than samples, a coordinate outside the pixel and positions in a pass of one sample, and one
    /// position past the samples ends plain Metal's process on an Apple M4, the conformance
    /// suite's `sample_positions` module).
    SamplePositions {
        /// Which of them.
        kind: SamplePositionsKind,
        /// The positions set.
        count: u32,
        /// The pass's samples.
        samples: u32,
    },
    /// The default sample positions (`getDefaultSamplePositions:count:`) of a sample count the
    /// device does not render ([`supports_texture_sample_count`](crate::Device::supports_texture_sample_count)
    /// answers no).
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: plain Metal asserts "count (n) is not
    /// supported on this device." for 0, 3, 5, 6, 8, 16, 17, 32 and 33, with or without its
    /// validation layer, the conformance crate's `probes/default_sample_positions.m`).
    DefaultSamplePositions {
        /// The sample count asked for.
        count: u32,
    },
    /// A draw whose vertex descriptor reads a vertex buffer at an offset at or past the buffer's
    /// length.
    ///
    /// Basis: metal-documented (a buffer's offset lies inside it; Metal's validation stops the
    /// bind).
    VertexBufferOffset {
        /// The vertex buffer index.
        index: u32,
        /// The offset bound.
        offset: u64,
        /// The buffer's length.
        length: u64,
    },
    /// An indexed draw whose index buffer offset is not a multiple of the index size, or whose
    /// indices leave the buffer.
    ///
    /// Basis: metal-documented (the offset is a multiple of the index size and the indices lie in
    /// the buffer; Metal's validation stops the draw).
    IndexBufferOffset {
        /// The offset asked for.
        offset: u64,
        /// The buffer's length.
        length: u64,
    },
    /// A tessellation factor buffer whose factors, at its address plus the offset, start at an
    /// odd byte: a factor is a `half`. An offset 2 past a multiple of 4 is read at that byte, as
    /// plain Metal reads it (Metal probe case `factor_offset_2` on an M4).
    ///
    /// Basis: metal-documented (`setTessellationFactorBuffer:offset:instanceStride:`'s offset is a
    /// multiple of 4; Metal's validation stops a patch draw with any other).
    TessellationFactorOffset {
        /// The offset asked for.
        offset: u64,
    },
    /// A patch draw whose pipeline state steps the tessellation factors per instance, with the
    /// factor buffer bound at an odd `instanceStride`, which would start an instance's factors at
    /// an odd byte: a factor is a `half`.
    ///
    /// Basis: metal-documented (`setTessellationFactorBuffer:offset:instanceStride:`'s instance
    /// stride is a multiple of 4).
    TessellationFactorStride {
        /// The instance stride the factor buffer was bound with.
        stride: u64,
    },
    /// A patch draw's patch index buffer (`patchIndexBuffer`) at an offset that is not a multiple
    /// of 4: each patch index is a `uint`.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: Metal's validation stops a patch draw
    /// whose `patchIndexBufferOffset` is not a multiple of 4, directly and indirectly).
    PatchIndexBufferOffset {
        /// The offset asked for.
        offset: u64,
    },
    /// An indexed patch draw's control-point index buffer (`controlPointIndexBuffer`) at an
    /// offset that is not a multiple of the index size the state's control-point index type
    /// names.
    ///
    /// Basis: metal-measured (an Apple M3 Max, macOS 27.0.1: Metal's validation stops
    /// `drawIndexedPatches` whose `controlPointIndexBufferOffset` is not a multiple of the index
    /// size, directly and indirectly).
    ControlPointIndexBufferOffset {
        /// The offset asked for.
        offset: u64,
        /// The index size in bytes: 2 for `UInt16`, 4 for `UInt32`.
        index_size: u64,
    },
    /// An indirect dispatch's arguments, the range of an execution of indirect commands, an indexed
    /// draw's indices, a patch draw's patch or control-point indices, or a visibility result, at a
    /// byte of the allocation the buffer's block lies in (its device copy's, for a Managed buffer
    /// with one) that is not a multiple of 4, of the index size, or of 8.
    ///
    /// Metal's offset rules keep each at such a multiple of the buffer's start, so only a buffer
    /// that starts off it meets this: a no-copy buffer
    /// (`newBufferWithBytesNoCopy:length:options:deallocator:`) over a pointer that is not such a
    /// multiple, which documented Metal does not allow, its pointer being page-aligned. The
    /// consumer places every other buffer at an aligned byte. Such a buffer is still made, and
    /// every other use of it runs: only the dispatch, execution or draw that reads its arguments,
    /// range or indices, or the visibility result mode set at the offset, is refused.
    ///
    /// Basis: ours (`vkCmdDispatchIndirect` reads its arguments at a multiple of 4 in the
    /// `VkBuffer`, a kernel loads the range's words through its address at that alignment,
    /// `vkCmdBindIndexBuffer` takes indices at a multiple of their size in the memory, a patch
    /// draw's control stage loads its indices through their address at that alignment, and
    /// `vkCmdCopyQueryPoolResults` writes 64-bit results at a multiple of 8,
    /// `VUID-vkCmdCopyQueryPoolResults-flags-00823`; a Metal buffer starts at an aligned address,
    /// so Metal's offset rules alone keep each aligned there).
    ArgumentPlace {
        /// The byte of the allocation the arguments, indices or result start at: their block's
        /// offset there ([`BlockInfo::offset`](crate::BlockInfo::offset)) plus their place in the
        /// block.
        place: u64,
        /// The multiple Vulkan reads or writes them at: 4, the index size, or 8.
        alignment: u64,
    },
    /// A viewport with a field that is NaN or infinite (but its origin's x, which draws nothing).
    ///
    /// Basis: metal-measured (an Apple M4, macOS 27.0.1: Metal's validation stops a NaN or
    /// infinite origin; the other fields are taken by the same rule).
    ViewportNotFinite,
    /// A draw under a depth-stencil state that tests the stencil, in a pass without a stencil
    /// attachment.
    ///
    /// Basis: metal-measured (an Apple M4, macOS 27.0.1: Metal's validation stops the draw; plain
    /// Metal tests it against a hidden stencil of 0 that the runtime does not keep).
    StencilAttachment,
    /// A visibility result mode but `Disabled` (`setVisibilityResultMode:offset:`) in a pass
    /// with no visibility result buffer.
    ///
    /// Basis: metal-documented (Apple's page for `setVisibilityResultMode(_:offset:)`: "To create
    /// a render pass that can enable visibility testing, assign an MTLBuffer instance to the
    /// visibilityResultBuffer property of an MTLRenderPassDescriptor").
    NoVisibilityResultBuffer,
    /// A visibility result mode but `Disabled` at an offset that is not a multiple of 8, or whose
    /// 8 bytes run past the visibility result buffer.
    ///
    /// Basis: metal-documented (`MTLRenderCommandEncoder.h`: "offset must be a multiple of 8";
    /// Apple's page for `visibilityResultBuffer`: "The GPU stores visibility results as 64-bit
    /// integers, so you need to reserve 8 bytes for each visibility result").
    VisibilityResultOffset {
        /// The offset asked for.
        offset: u64,
        /// The visibility result buffer's length.
        length: u64,
    },
    /// A visibility result mode but `Disabled` at an offset a mode of the encoder took before,
    /// `Disabled` between them or not.
    ///
    /// Basis: metal-documented (Apple's page for `setVisibilityResultMode(_:offset:)`: "You can
    /// set a specific offset value only once per render pass"; Metal's validation stops it, "using
    /// the same offset (0) in the visibility buffer twice in the same command encoder is not
    /// allowed", an Apple M3 Max, macOS 27.0.1, the conformance case
    /// `visibility-counting-revisit`, where plain Metal adds the later draws to the result).
    VisibilityResultOffsetTaken {
        /// The offset asked for.
        offset: u64,
    },
}

/// A Metal feature the runtime does not build, with what it was asked. Metal has no counterpart:
/// Metal runs each.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gap {
    /// An indirect command buffer or its execution, of what the runtime does not build, `kind`
    /// naming it.
    ///
    /// Basis: ours (what `IndirectCommandsKind` lists).
    IndirectCommandBuffers {
        /// What is not built.
        kind: IndirectCommandsKind,
    },
    /// A kernel that reads something the compute encoder does not supply, `kind` naming what: an
    /// intersection-function table, a visible-function table an argument buffer holds, a parameter
    /// the runtime does not fill, or a specialization the runtime does not set, among others.
    /// Buffers, `setBytes` data, textures and sampler states by their resource IDs,
    /// visible-function tables at buffer indices, constexpr samplers by their indices, an integer
    /// write's channel widths, threadgroup memory lengths, an explicit imageblock's size, the
    /// dispatch's grid, the stage-in region, `[[stage_in]]` attributes of a fixed layout stride
    /// and a pinned subgroup size are supplied.
    /// Metal's counterpart is the compute pipeline state's make
    /// (`newComputePipelineStateWithDescriptor:options:reflection:error:` and its siblings), which
    /// makes each.
    ///
    /// Basis: ours (the encoder supplies only those).
    KernelInput {
        /// What the kernel reads, named where the runtime found it.
        kind: KernelInputKind,
    },
    /// An imageblock length Metal answers by a rule no case measures: a compute state's
    /// `imageblockMemoryLengthForDimensions:` where its kernel declares an imageblock (one
    /// recording answers one extent of one kernel, which settles no rule), or its
    /// compile kept no reflection to tell whether it declares one (a kernel that declares none
    /// answers 0, as Metal's does); a render state's `imageblockSampleLength` and
    /// `imageblockMemoryLengthForDimensions:` where a color format has no measured place in
    /// Metal's record of a pixel's colors.
    ///
    /// Basis: ours (no case measures Metal's rule for the length).
    ImageblockLength,
    /// A dispatch whose threadgroup is not whole SIMD groups of a kernel whose tier runs each SIMD
    /// group as one subgroup of `width` threads (a pinned subgroup of 32, or the device's own
    /// 32), where the state has no emulated-SIMD-group module to run it on: Metal runs the last
    /// SIMD group of such a threadgroup partly filled. A kernel the consumer compiled
    /// (`StageSource::Compiled`) keeps the variant it was compiled under, and the translator may
    /// refuse a kernel's emulated variant (where its static threadgroup memory and one SIMD
    /// group's scratch are past the device's). Refused at the dispatch; the state's other sizes
    /// run. Any other failure of the variant's lowering is reported as itself
    /// ([`Error::Translation`], or [`Gap::KernelInput`] for an input the encoder does not supply).
    ///
    /// Basis: ours (no emulated-SIMD-group module).
    PartialSimdgroups {
        /// The threadgroup size asked for.
        threads_per_threadgroup: [u32; 3],
        /// The threads every threadgroup must be a multiple of.
        width: u32,
    },
    /// `dispatchThreads` with a grid that is not a whole number of threadgroups on some axis, of
    /// a kernel that observes its threadgroup partition and whose partial-threadgroups variant the
    /// translator refused, or at a threadgroup that is not whole subgroups of a kernel whose tier
    /// runs only whole ones: Metal runs the last threadgroup of such an axis with the threads
    /// left. `site` names why: a structure the variant does not take, or a threadgroup that is not whole SIMD groups where the variant on emulated SIMD groups, which runs one, was
    /// refused too. Refused at the dispatch; the state's whole grids run. Any other failure of the variant's lowering is reported as itself
    /// ([`Error::Translation`], or [`Gap::KernelInput`] for an input the encoder does not supply).
    ///
    /// Basis: ours (the translator's partial-threadgroups variant does not take those kernels).
    PartialThreadgroups {
        /// The grid asked for.
        threads_per_grid: [u32; 3],
        /// The threadgroup size asked for.
        threads_per_threadgroup: [u32; 3],
        /// Why the variant does not run it.
        site: PartialThreadgroupsSite,
    },
    /// A draw or dispatch that would read a texture buffer (`MTLTextureTypeTextureBuffer`) made with
    /// a swizzle ([`Buffer::new_texture`](crate::Buffer::new_texture)), or a view of one made with
    /// one ([`Texture::new_texture_view_with_swizzle`](crate::Texture::new_texture_view_with_swizzle)),
    /// that changes its format's read (`metal::format::swizzle_reads_unchanged`), in a function the
    /// consumer compiled without `LoweringInputs::texel_swizzles`. Metal applies it to every read,
    /// past the texture buffer's width included.
    ///
    /// Basis: ours (a texel buffer view has no component mapping and its resource ID says nothing of
    /// its swizzle, so the runtime lowers a function again to look it up, which it cannot do to one
    /// the consumer compiled).
    TextureBufferSwizzle {
        /// The function's texture slot it is bound at; `None` where the function may read a texture
        /// buffer through a handle (an argument buffer's texture, a resource ID) while one that
        /// reads through a swizzle lives.
        slot: Option<u32>,
    },
    /// A texture of a pixel format the runtime makes no image of on this device for the
    /// descriptor's usage, `cause` naming the step that answered no: the device's format query
    /// lacks the format or one of the usages, its image format query does not make the image, or
    /// the format's texels need a conversion in the shader that the translator's identity domains
    /// do not make (an extended-range, bfloat, YCbCr, decoded or copies-only format, and 24-bit
    /// depth held as 32-bit float depth).
    ///
    /// Basis: ours (the device's format query, or the identity domains' shaders read every
    /// texture through its view alone).
    TextureFormat {
        /// The pixel format asked for.
        pixel_format: PixelFormat,
        /// The step that answered no.
        cause: TextureFormatCause,
    },
    /// A texture of `GBGR422` or `BGRG422` asked for a use the runtime does not build, `cause`
    /// naming it. Its image holds the texture's bytes as `R8G8_UNORM`, which only the functions
    /// the runtime lowers for it read as Metal's texels (`LoweringInputs::chroma_pairs`): a
    /// render pass's store and a swizzle would store or read the bytes
    /// themselves, and a function compiled outside the runtime is not lowered for the texture. A
    /// function's write of one is [`Gap::StorageElement`].
    ///
    /// Basis: ours (Metal's render pipelines refuse the formats as colour attachments, and the
    /// runtime builds reads, samples, gathers and copies of them).
    ChromaPairsUse {
        /// The use not built.
        cause: ChromaPairsGap,
    },
    /// A texture of a format Metal holds in two planes (`YCBCR10_420_2P`, `RGB10A8_2P_XR10`),
    /// whose second plane is its element of set 2, asked for a use the runtime does not build,
    /// `cause` naming it: only the functions the runtime lowers for such a texture read its second
    /// plane (`LoweringInputs::two_plane_slots`, `LoweringInputs::two_plane_handles`).
    ///
    /// Basis: ours (the runtime builds the reads the functions it lowers make, and a copy at a
    /// layout of 2-byte texels that the color words do not fill, `TwoPlaneGap::TexelPitch`, is
    /// not built).
    TwoPlaneUse {
        /// The use not built.
        cause: TwoPlaneGap,
    },
    /// A texture of a two-plane YCbCr format held as its planes
    /// ([`Buffer::new_ycbcr_texture`](crate::Buffer::new_ycbcr_texture)) asked
    /// for a use the runtime does not build, `cause` naming it. Its planes are two images of their
    /// codes, which only the functions the runtime lowers for the texture read and convert as
    /// Metal's texels, and which a render pass into an `RGB8_444_2P`, `RGB8_420_2P`,
    /// `YCBCR8_420_2P`, `YCBCR8_444_2P` or `YCBCR10_420_2P` texture stores from its image of
    /// floats.
    ///
    /// Basis: ours (the runtime builds the texture's reads and samples through its slots and
    /// handles, and the render passes of those five formats, a converted texture's where the
    /// device's linear tiling of its planes' formats keeps the store's storage and a 4:2:0 one's
    /// of an even width and height, and nothing else of it).
    YCbCrPlanes {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
        /// The use not built.
        cause: YCbCrPlanesGap,
    },
    /// [`BlitCommandEncoder::generate_mipmaps`](crate::BlitCommandEncoder::generate_mipmaps) of a
    /// texture whose image the device's blits do not filter, and whose levels the runtime's own
    /// draw does not make: the format query lacks blits from or to the image's format, or its
    /// linear filtering, or the texture is a view in another format than its image's, whose blit
    /// would filter the image's, or renders through its word (`metal::format::WordAttachment`),
    /// and its image takes no colour attachment (a 3D texture of a format the device renders, made
    /// without `PixelFormatView` or `RenderTarget` usage; an `R8Unorm_sRGB` view whose word its
    /// image does not list) or no read, or it is a cube, swizzled or a target made without
    /// `ShaderRead` on a device whose set 1 has no fetch tail, or a full one; or the image holds
    /// the pixel format through a conversion (an extended-range format but the `_sRGB` ones of one
    /// plane, or a YCbCr format) or beside a second plane. Also
    /// [`Buffer::new_tiled_texture`](crate::Buffer::new_tiled_texture) of more than one level,
    /// whose levels past the first are made by the same blits, of such an image or of a format
    /// other than an integer one and `RGB9E5Float` that `generate_mipmaps` refuses
    /// ([`Refusal::MipmapFormat`]), for whose levels Metal's answer is not recorded; and of an
    /// integer format whose levels are made by blits with the nearest filter, where the format
    /// query lacks blits from or to the image's format, or its image is held as above.
    ///
    /// Basis: ours (the device's format query; the levels are the device's blit chain, or the
    /// runtime's draws).
    MipmapFilter {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
        /// Its usage, as its descriptor gives it.
        usage: TextureUsage,
        /// Its type.
        texture_type: TextureType,
        /// The width, height and depth of its first level, in texels.
        size: [u32; 3],
        /// Its levels.
        levels: u32,
    },
    /// [`Texture::replace_region`](crate::Texture::replace_region),
    /// [`Texture::get_bytes`](crate::Texture::get_bytes) or a blit copy between a buffer and a
    /// texture
    /// ([`BlitCommandEncoder::copy_from_buffer`](crate::BlitCommandEncoder::copy_from_buffer)) of
    /// bytes the runtime does not move, `cause` naming why: a format of depth and stencil both but
    /// in a copy of a plane option ([`BlitOption`](crate::BlitOption)), a plane option of a format
    /// without the aspect it names, a 24-bit depth, and the multisample textures
    /// [`TextureBytesCause`] lists.
    ///
    /// Basis: ours (no copy between such an image and bytes is built).
    TextureBytes {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
        /// Why its bytes are not moved.
        cause: TextureBytesCause,
    },
    /// [`BlitCommandEncoder::copy_from_texture`](crate::BlitCommandEncoder::copy_from_texture)
    /// that the floor's `vkCmdCopyImage` does not make: one pixel format held in two Vulkan
    /// formats, which the two textures' usages chose; a 1D texture with one of another type; the
    /// stencil of a multisample texture on a driver that copies part of it
    /// ([`DriverBug::MultisampleStencilCopy`](crate::floor::DriverBug::MultisampleStencilCopy));
    /// two multisample textures of 4 bytes a texel or more whose images are of two formats, one of
    /// them a view in the other's, on a driver that loses the device at it
    /// ([`DriverBug::MultisampleFormatCopy`](crate::floor::DriverBug::MultisampleFormatCopy)); or
    /// a compressed region of whole blocks that ends inside one level's last block past its edge
    /// and not inside the other's (the one 4 x 4 block of a level of 4 x 2 texels into a level of
    /// 8 x 4), which plain Metal copies whole and one command's one extent cannot stop at one
    /// image's edge alone.
    ///
    /// Basis: ours (no one command of Vulkan 1.3 makes these copies right).
    TextureCopy {
        /// The source texture's pixel format.
        source: PixelFormat,
        /// The destination texture's pixel format.
        destination: PixelFormat,
    },
    /// A texture over a buffer ([`Buffer::new_texture`](crate::Buffer::new_texture)) the runtime
    /// does not make: other than 2D of one level, sample and slice, or a texture buffer; of a
    /// format of other than one color texel an element; whose first texel in the bytes shaders
    /// reach is not a whole number of texels in, which no copy addresses; or a texture buffer whose
    /// first texel there is not a multiple of the device's texel-buffer offset alignment for its
    /// format, where the buffer's own place in its memory is not. Of `RGB10A8_2P_XR10`, a format
    /// with a second plane of its own, a texture over one buffer that shaders read or a pass
    /// renders, and a texture over a surface's two planes
    /// ([`Buffer::new_ycbcr_texture`](crate::Buffer::new_ycbcr_texture)) that shaders write. A
    /// compressed, depth or stencil format is Metal's refusal ahead of this
    /// ([`Refusal::BufferTextureFormat`]). Metal makes no texture over a buffer of another type
    /// either, a 2D array of one slice included: `newTextureWithDescriptor:offset:bytesPerRow:`
    /// stops its process ("Linear texture: must be of type MTLTextureType2D"; an Apple M3 Max, an
    /// Intel UHD Graphics 630 and a Radeon Pro 5300M).
    ///
    /// Basis: ours (a texture buffer's view takes the texel-buffer offset alignment of Vulkan 1.3,
    /// and the in-place linear image and the copy form one color texel an element; the type is
    /// Metal's rule, measured as above).
    TextureOverBuffer {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
    },
    /// A heap texture the runtime does not place
    /// ([`Device::new_heap_texture`](crate::Device::new_heap_texture),
    /// [`Device::new_heap_texture_for_views`](crate::Device::new_heap_texture_for_views) and
    /// [`Device::heap_texture_size_and_align`](crate::Device::heap_texture_size_and_align)): in an
    /// exported block, whose memory is dedicated to its buffer
    /// (`VUID-vkBindImageMemory-memory-10926`), or, on a device with unified memory, in an imported
    /// one ([`Device::import_host_memory`](crate::Device::import_host_memory), and on Unix the
    /// dma-buf imports), a Shared block whose texture on a device without it is an image of its
    /// own, as a `Stencil8` one is in every block; or one whose image the device requires an
    /// allocation of its own for, or that does not take the memory type of its heap's class
    /// (`VkMemoryRequirements::memoryTypeBits`): the block's where it is placed, the Private type
    /// at the size query and at the placement of a texture that is an image of its own
    /// ([`Device::has_unified_memory`](crate::Device::has_unified_memory)).
    ///
    /// Basis: ours (heap textures are built for Private and Shared heaps of placeable images).
    HeapTexture {
        /// The texture's pixel format.
        pixel_format: PixelFormat,
    },
    /// A plane of a Direct3D 11 texture's import (`Device::import_d3d11_surface`, on Windows)
    /// whose texture's uses ask an image usage the texture's bind flags do not give, or that the
    /// import does not offer: storage, for one, of a texture made without
    /// `D3D11_BIND_UNORDERED_ACCESS`. An exported surface's plane whose image in place lacks a
    /// usage its texture asks takes the copy form instead
    /// ([`SurfaceCopy::Usage`](crate::SurfaceCopy::Usage)).
    ///
    /// Basis: device (the import's image format query and the texture's bind flags).
    SurfaceUsage {
        /// The plane's pixel format.
        pixel_format: PixelFormat,
        /// The `VkImageUsageFlags` bits the tiling lacks.
        missing: u32,
    },
    /// A render pipeline state of something the runtime does not build: what `kind` names.
    ///
    /// Basis: ours (what `RenderPipelineKind` lists).
    RenderPipeline {
        /// What the pipeline asks for.
        kind: RenderPipelineKind,
    },
    /// A draw or dispatch whose function declares `access::read_write` at texture slot `slot` and
    /// reads it, where the texture bound there has a swizzle other than each channel's own (a view made
    /// with one, [`Texture::new_texture_view_with_swizzle`](crate::Texture::new_texture_view_with_swizzle))
    /// and the runtime does not lower the function: one the consumer compiled, or an object or mesh
    /// function. Vulkan gives a storage image no component mapping
    /// (VUID-VkWriteDescriptorSet-descriptorType-00336), so the function applies the swizzle to what
    /// it reads, in a content the runtime lowers for the texture
    /// (`LoweringInputs::storage_swizzles`), and any other function would read the texel
    /// unswizzled, where Metal reads it through the swizzle. Found when the pipeline state or a
    /// binding changes, for the read-write slots a function reads alone
    /// (`TextureSlot::storage` with a read). A write is not swizzled: Apple defines the swizzle
    /// for reads and samples.
    ///
    /// Basis: ours (not built).
    SwizzledReadWrite {
        /// The function's texture slot.
        slot: u32,
    },
    /// A dispatch of a kernel of OpenCL mode
    /// ([`ComputePipelineDescriptor::open_cl_mode_enabled`](crate::ComputePipelineDescriptor::open_cl_mode_enabled))
    /// whose texture slot `slot` is bound to a 1D or 1D array texture. Apple's OpenCL binds an
    /// `image1d_t` as a 2D texture of height 1 and an `image1d_array_t` as a 2D array texture of
    /// that height, and binds a 1D texture for no image, so the kernel reads each 1D image as that
    /// 2D texture at row 0. What it reads from a 1D texture bound there is outside documented
    /// Metal, and Macs answer it differently: a Radeon Pro 5300M (macOS 26.7.1) reads the 1D
    /// texture's texels, an Intel UHD Graphics 630 layer 0 of an array, an M3 Max texel 0 at every
    /// coordinate. Found when the pipeline state or a binding changes.
    ///
    /// Basis: ours (no reading of it is documented Metal).
    OpenClLineTexture {
        /// The kernel's texture slot.
        slot: u32,
    },
    /// A draw or dispatch whose function writes a texture slot, or reads one through its storage
    /// image (`access::read_write`), bound to a texture made for shader writes with no storage
    /// element, or, at a slot declared without a format (`TextureSlot::declared_format`; a texture
    /// atomic's is declared with one), with one the device cannot write, or for a read cannot
    /// read, without a format. No storage element: the device does not store the texture's format
    /// through a storage image without a format, or holds it through a view of another, and its
    /// format has no storage alias the device's image format query makes the texture's image for
    /// (the crate's README, known gaps of textures: an 8-bit sRGB format where that query refuses
    /// the extended image, `RGB10A8_2P_XR10`), or the function is one the consumer
    /// compiled, which has no variant that writes a texture through its alias; a view of a format
    /// the device stores, of such a texture, has one where the device makes the texture's image
    /// extended for it (`StorageElementCase::Unextended` where it does not). Metal writes and
    /// reads such a texture; the runtime would drop the writes and read zeros. A texture written
    /// through its alias at a slot of a function the runtime lowers is written by the state's
    /// variant, and is not refused there. Not read without a format: the
    /// storage element's format lacks `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT`, which
    /// a device without `shaderStorageImageReadWithoutFormat` answers per format (`BGRA8Unorm`,
    /// `BGR10A2Unorm` and `RG11B10Float` among others on ANV before Gfx12.5): such a read is
    /// outside Vulkan's valid usage (`VUID-vkCmdDispatch-OpTypeImage-07028`), and those formats
    /// are outside Metal's read-write tiers, whose reads Metal's documentation defines. A texture
    /// buffer has a storage element wherever shaders write it, and its answers are its format's
    /// buffer features, of which Vulkan requires neither bit, whatever the device's features and
    /// the format: not written without a format where they lack
    /// `VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT`
    /// (`VUID-vkCmdDispatch-OpTypeImage-07029`), not read without one where they lack the read bit
    /// (`-07030`). A slot whose `ulong` texels a texture atomic updates asks the 64-bit views of an
    /// `RG32Uint` texture made for atomics (`StorageElementCase::WholeWords`), and no driver-bug row
    /// that leaves such a view's level out (`StorageElementCase::LowerLevelWords`). The UHD Graphics 630's
    /// Windows driver (101.2145) answers neither bit for any format, so there a texture buffer a
    /// function writes, or reads through `access::read_write`, is refused, `R32Uint` included, but
    /// at a slot a texture atomic updates. With no slot: a dispatch whose kernel, or a draw whose
    /// vertex or fragment function, may reach a texture through its storage image beyond its
    /// slots (an argument buffer's `access::write` or `access::read_write` texture, a resource
    /// ID), in an encoder where `use_resource` declared a write of a texture with no storage
    /// element (`StorageElementCase::SlotAlias` for one written through its alias by a function the
    /// consumer compiled), or with one the device cannot write without a format. A texture reached by its
    /// resource ID with no such declaration is not found: Metal documents no write to it
    /// (`useHeap:` declares its heap's resources read only); its writes are dropped, but a texture
    /// buffer's that the device cannot write without a format, which are outside Vulkan's valid
    /// usage (`VUID-vkCmdDispatch-OpTypeImage-07029`). A read there of a storage element the device cannot read without a format is not
    /// found either (the crate's README, known gaps).
    ///
    /// Basis: ours (the storage element through a view of the nearest format whose storage Vulkan
    /// requires of every device, with the translator's conversion, is the form to build).
    StorageElement {
        /// The function's texture slot; `None` for a texture `use_resource` declared written.
        slot: Option<u32>,
        /// The texture's pixel format.
        pixel_format: PixelFormat,
        /// Which it is: no storage element, none for a view of a texture the device did not make
        /// extended for it, or one the device cannot write or read without a format.
        case: StorageElementCase,
        /// What holds the texture's texels.
        backing: TextureBacking,
    },
    /// A dispatch or a draw whose function samples texture slot `slot` through a constexpr
    /// sampler with Metal's bicubic filter (`filter::bicubic`), where the texture bound there is
    /// of a pixel format whose treatment under that filter the runtime does not establish: a
    /// padded plane format (`R10Unorm_X6` and its kind, whose texels Metal's own filter reads as
    /// zero), or a format no filter samples (a stencil or an integer one). The function reads how
    /// the filter treats the bound format's texels (its inner taps, its clamp and its border
    /// texels) from a field the runtime writes from the bound texture
    /// (`metal2vulkan::metal::format::bicubic_texels_word`). Found when the pipeline state or a
    /// binding changes.
    ///
    /// Basis: ours (each refused format's treatment is not established).
    BicubicTexels {
        /// The function's texture slot.
        slot: u32,
        /// The bound texture's pixel format.
        pixel_format: PixelFormat,
    },
    /// [`Texture::new_texture_view`](crate::Texture::new_texture_view) of a kind Metal makes and
    /// the runtime does not build: what `kind` names.
    ///
    /// Basis: ours (what `TextureViewKind` lists).
    TextureView {
        /// What the view changes that is not built.
        kind: TextureViewKind,
    },
    /// A render pass of something the runtime does not build
    /// ([`CommandBuffer::render_command_encoder`](crate::CommandBuffer::render_command_encoder)):
    /// what `kind` names.
    ///
    /// Basis: ours (what `RenderPassKind` lists; `DepthStencilViews` and `ClearDepth` are what
    /// Vulkan's rendering under the floor takes no form of).
    RenderPass {
        /// What the pass asks for.
        kind: RenderPassKind,
    },
    /// A draw or render encoder state the runtime does not build
    /// ([`RenderCommandEncoder`](crate::RenderCommandEncoder)): what `kind` names.
    ///
    /// Basis: ours (what `DrawKind` lists; `DividedBaseInstance` is the device's, which does not
    /// report `supportsNonZeroFirstInstance`, `PrimitiveRestartIndex` that of one without
    /// `VK_EXT_primitive_restart_index`, and `PrimitiveRestartInLists` that of one without
    /// `VK_EXT_primitive_topology_list_restart`).
    Draw {
        /// What the draw asks for.
        kind: DrawKind,
    },
    /// A pipeline the device does not make for its heaviest stage's weight, for what `cause`
    /// names: a kernel whose module weighs more than the compiled stage bound
    /// (`metal2vulkan::pipeline::COMPILED_STAGE_WEIGHT`, 39,014), which this process never
    /// compiles, its `VkPipeline` made from its helper's cache data alone
    /// ([`Device::fill_stage`](crate::Device::fill_stage)), or a render pipeline with a stage that
    /// weighs more than 99,109, the render stages' own bound, as no helper compiles a render stage.
    /// Metal's counterpart is the pipeline state's make, which Metal's compiler service compiles.
    ///
    /// Basis: device (on the Iris Xe of RPL-P, ANV, Mesa 26.2.6, the consumer's helper compiles of
    /// entry weights 186,065 to 424,132 passed its 3 GiB cap; a driver whose helper's compile met
    /// its cap or time, or that keeps no pipeline cache data, gives no data to make the pipeline
    /// from).
    StageSize {
        /// The heaviest stage's entry weight (`ModuleStats::entry_weight`).
        weight: u64,
        /// Why it is not made.
        cause: StageGap,
    },
}

/// Why a pipeline past the stage bound is not made ([`Gap::StageSize`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StageGap {
    /// The kernel's entry holds a breach, what ended its helper's compile
    /// ([`Device::record_stage_breach`](crate::Device::record_stage_breach)), or the driver
    /// answered compile-required for the helper's cache data
    /// ([`StageBreach::CompileRequired`](crate::StageBreach::CompileRequired)), which this device
    /// alone holds. A breach is kept until the
    /// driver's version changes; a memory breach, until a device is given a higher
    /// [`DeviceOptions::stage_memory_ceiling`](crate::DeviceOptions::stage_memory_ceiling); a
    /// helper's own end before its reply ([`StageBreach::Ended`](crate::StageBreach::Ended)),
    /// until the runtime's helper code changes; that one and a time breach
    /// ([`StageBreach::Time`](crate::StageBreach::Time)), kept in one device life alone, in that
    /// life alone, as a later device asks the helper once more.
    Breach(crate::StageBreach),
    /// The device has no cache directory
    /// ([`DeviceOptions::pipeline_cache_dir`](crate::DeviceOptions::pipeline_cache_dir)) to keep a
    /// helper's cache data in.
    NoCacheDirectory,
    /// The device's driver writes no pipeline cache header, so its cache data holds no compile
    /// another process can hand it: lavapipe's (an empty cache's data is 20 bytes in Mesa 26.2.4).
    NoPipelineCache,
    /// A render pipeline's vertex or fragment stage past the render stages' bound, 99,109: no
    /// helper compiles render stages.
    RenderStage,
}

/// Which call of a tiled texture whose bytes are named later is refused, and why
/// ([`Refusal::TiledTextureSource`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TiledSourceCause {
    /// A commit of a command buffer whose encoders name such a texture before it was given bytes
    /// ([`Texture::set_tiled_source`](crate::Texture::set_tiled_source)) or contents
    /// ([`Texture::import_contents`](crate::Texture::import_contents)): its first use would read
    /// nothing. `tiled_textures_without_source` of the [`CommandBuffer`](crate::CommandBuffer)
    /// lists them.
    Never,
    /// `replace_region` or `get_bytes` of its first level, which Metal makes in the buffer: those
    /// bytes are the consumer's to write and read.
    Bytes,
    /// `did_modify_data` of it, where the consumer names the bytes again.
    Modified,
    /// `set_tiled_source` of a texture made otherwise, which takes no bytes so.
    Texture,
}

/// Why a texture's contents are not saved or restored ([`Refusal::NoTextureContents`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureContentsCause {
    /// A view: its parent's contents are the image's.
    View,
    /// A texture over a buffer or a surface's planes, or a texture buffer: its texels are the
    /// buffer's bytes, which the consumer saves with the buffer's block. A tiled texture
    /// ([`Buffer::new_tiled_texture`](crate::Buffer::new_tiled_texture)) is not one: its texels
    /// are its own.
    OverBuffer,
    /// A surface's plane, in memory another API shares.
    SurfacePlane,
    /// A drawable: its texels are the swapchain's.
    Drawable,
    /// An import into a texture of `Memoryless` storage, which holds nothing between passes
    /// ([`Texture::contents_info`](crate::Texture::contents_info) answers `None` for it).
    Memoryless,
}

/// What a texture is made as that contents given to it are not of
/// ([`Refusal::TextureContentsDiffer`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureContentsDiffers {
    /// The version of the runtime's form of the contents.
    Form,
    /// The pixel format.
    PixelFormat,
    /// The texture type.
    TextureType,
    /// The width, height or depth.
    Size,
    /// The mipmap levels.
    Levels,
    /// The slices, a cube's six faces each one.
    Slices,
    /// The samples.
    Samples,
    /// The Vulkan format that holds the texels, of the texture's image or of its second plane: the
    /// device, or the texture's usage, holds the pixel format in another.
    Held,
}

/// Why the runtime does not move a texture's bytes ([`Gap::TextureBytes`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureBytesCause {
    /// A format of depth and stencil both, in a copy of both: by
    /// [`Texture::replace_region`](crate::Texture::replace_region) or
    /// [`Texture::get_bytes`](crate::Texture::get_bytes), or by a blit copy of
    /// [`BlitOption::None`](crate::BlitOption::None). A copy of one plane option
    /// moves each aspect.
    BothAspects,
    /// A plane option ([`BlitOption`](crate::BlitOption)) of a depth or stencil format without the
    /// aspect it names.
    NoSuchAspect,
    /// The depth of `Depth24Unorm_Stencil8` where the device holds it in a 24-bit depth, whose
    /// bytes no copy is built for.
    PackedDepth,
    /// A multisample texture of a colour format held in two planes: Vulkan's copies between bytes
    /// and an image are single-sample, and the runtime's own copies move a texel of one plain block
    /// of 1, 2, 4, 8 or 16 bytes.
    Multisample,
    /// A copy out of a multisample texture with no usable element of set 1's sampled-image
    /// array: a depth or stencil made without `ShaderRead` usage, a swizzled texture, or a
    /// colour that is not held in the unsigned integer format of its texel's bytes, where the
    /// device has no fetch tail or it is full. The runtime's own kernel reads the samples through
    /// that element.
    MultisampleUnread,
    /// A texture held as its planes ([`Buffer::new_ycbcr_texture`](crate::Buffer::new_ycbcr_texture)),
    /// in a blit between two such textures whose region covers a part of a chroma pair's texels in
    /// either: it starts on an odd texel of an axis the format halves, or ends on one that is not
    /// the texture's last.
    YCbCrPlanes,
}

impl TextureBytesCause {
    /// Why a texture of `d` has no copy unit: it is held as its planes, it is multisample, or its
    /// format is of depth and stencil both (`crate::texture::copy_unit`).
    pub(crate) fn of_unit(d: &crate::TextureDescriptor) -> TextureBytesCause {
        if metal2vulkan::metal::format::plane_formats(d.pixel_format).is_some() {
            return TextureBytesCause::YCbCrPlanes;
        }
        match d.sample_count > 1 {
            true => TextureBytesCause::Multisample,
            false => TextureBytesCause::BothAspects,
        }
    }
}

/// What of an indirect command buffer the runtime does not build ([`Gap::IndirectCommandBuffers`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndirectCommandsKind {
    /// An execution of render commands of which a function may have chosen the pipeline states
    /// (`render_command::set_render_pipeline_state`, or `render_command::copy_command` of commands of
    /// several), or of which it may have encoded or copied an indexed strip
    /// (`render_command::draw_indexed_primitives`), in a pass that does not go on in another
    /// rendering, for the reason given ([`KeptWhole::AttachmentRead`], [`KeptWhole::Planes`]): the
    /// commands are drawn once the CPU read which state and which index buffer each has, in a
    /// rendering of their own.
    ChosenStates(KeptWhole),
    /// Any indirect command buffer, on a device with neither form of executions: without
    /// `VK_EXT_device_generated_commands` and `VK_KHR_maintenance5` with their features, and
    /// without `multiDrawIndirect` or `drawIndirectCount`, by which the commands run as multi-draws
    /// over their records.
    Extension,
    /// No command type, a type past Metal's, or dispatches (`MTLIndirectCommandTypeConcurrentDispatch`,
    /// `MTLIndirectCommandTypeConcurrentDispatchThreads`) beside any other type, which Metal's
    /// header forbids (`MTLIndirectCommandBuffer.h`, `commandTypes`).
    CommandTypes {
        /// The descriptor's `commandTypes`, Metal's bits.
        types: IndirectCommandType,
    },
    /// Draws (`MTLIndirectCommandTypeDraw`, `MTLIndirectCommandTypeDrawIndexed`,
    /// `MTLIndirectCommandTypeDrawPatches`, `MTLIndirectCommandTypeDrawIndexedPatches`) and mesh
    /// draws (`MTLIndirectCommandTypeDrawMeshThreadgroups`, `MTLIndirectCommandTypeDrawMeshThreads`)
    /// in one buffer, which Metal takes. The commands of a buffer have one record layout, and the
    /// two have each their own.
    DrawsAndMeshDraws,
    /// Mesh draws (`MTLIndirectCommandTypeDrawMeshThreadgroups`,
    /// `MTLIndirectCommandTypeDrawMeshThreads`) on a device without the mesh stages
    /// (`VK_EXT_mesh_shader`), where a mesh render pipeline state is refused too.
    MeshStages,
    /// Patch draws (`MTLIndirectCommandTypeDrawPatches`) or indexed patch draws
    /// (`MTLIndirectCommandTypeDrawIndexedPatches`), at the buffer's making where it holds no
    /// other kind and else at an execution of them, on a device whose
    /// `supportedIndirectCommandsShaderStages` lacks the tessellation control or evaluation stage,
    /// which their execution runs (`VUID-vkCmdExecuteGeneratedCommandsEXT-supportedIndirectCommandsShaderStages-11060`),
    /// or on one that runs commands as indirect draws and whose driver is one of
    /// [`DriverBug::IndirectPatchInstances`](crate::floor::DriverBug::IndirectPatchInstances).
    TessellationStages,
    /// A command given another pipeline state
    /// (`-[MTLIndirectRenderCommand setRenderPipelineState:]`), another primitive type
    /// (`drawPrimitives:...`, `drawIndexedPrimitives:...`), another index type of a strip's draw or
    /// its indices in another block, a barrier or none again (`setBarrier`,
    /// `clearBarrier`), a dispatch's kernel state, threadgroup size, threadgroup memory length,
    /// imageblock size or stride of a kernel buffer (`MTLIndirectComputeCommand`), or any of them
    /// by a blit's copy over it, while a command buffer that may run after it executes or copies it;
    /// or by a function what it may give a command that none before it could, a primitive type or a
    /// threadgroup size among it, while such a command buffer does. One may that is not yet
    /// committed, or that still waits, itself or behind another in its queue, for an event's value
    /// that neither the host has set nor a command buffer that can run signals, or for one enqueued
    /// and not yet committed. The execution was recorded with what the command had when it was
    /// encoded, where Metal draws with what it has when the GPU reaches it. An execution of
    /// dispatches over a range with a command that held none is recorded at the commit, and until
    /// then its commands take any
    /// ([`Metrics::indirect_deferred_executions`](crate::Metrics::indirect_deferred_executions)).
    /// The same set again is no change, and once every such command buffer can run the command takes
    /// any, however far the GPU is.
    StateAfterExecution,
    /// An execution of dispatches a kernel may have copied
    /// (`compute_command::copy_command`), or their copy out
    /// ([`BlitCommandEncoder::copy_indirect_commands_to_buffer`](crate::BlitCommandEncoder::copy_indirect_commands_to_buffer)),
    /// where one of the commands it may have copied, or the one it copied over, has a kernel
    /// buffer's stride, an imageblock size or more workgroups than the device dispatches: no record
    /// holds those.
    ///
    /// A buffer of mesh draws declared written (`useResource:usage:`) by an encoder whose functions
    /// copy render commands: no record holds a mesh draw's object threadgroup memory or its state.
    CommandCopies,
    /// More than 31 vertex, fragment, kernel, object or mesh buffers a command binds
    /// (`maxVertexBufferBindCount`, `maxFragmentBufferBindCount`, `maxKernelBufferBindCount`,
    /// `maxObjectBufferBindCount` or `maxMeshBufferBindCount`).
    BindCount,
    /// On a device that runs generated commands, a command count past its most commands of one
    /// execution (`maxIndirectSequenceCount`).
    Capacity,
    /// An execution with a pipeline state made without `supportIndirectCommandBuffers`, whose
    /// vertex function does not skip the commands outside the range, or a command given such a
    /// state (`-[MTLIndirectRenderCommand setRenderPipelineState:]`,
    /// `-[MTLIndirectComputeCommand setComputePipelineState:]`); and an execution of dispatches
    /// with the state of a kernel the consumer compiled, which has no content that reads a
    /// command's record.
    UnflaggedState,
    /// An execution whose pipeline state's buffer slots need more tokens than the device takes in
    /// one command (`maxIndirectCommandsTokenCount`): one per buffer slot of the command its
    /// functions read whose word their push constants hold, the sequence index, the index buffer and the draw. Multi-draws over the
    /// commands' records, on a device without generated commands, take none.
    Tokens,
    /// An execution whose pipeline state reads what a command cannot carry: on a device that runs
    /// generated commands, a fragment buffer slot the command binds placed outside the push constants
    /// (in a parameter block); on any, a fixed-function vertex binding, or a draw that must be at base
    /// instance 0.
    DrawInput,
    /// An execution of dispatches that bind their own buffers with the state of a kernel that has a
    /// texture or a sampler argument, which no command carries.
    DispatchInput,
    /// A command that dispatches more workgroups along an axis than the device's
    /// `maxComputeWorkGroupCount`: its counts lie in its record, which one `vkCmdDispatchIndirect`
    /// reads, where a direct dispatch past the limit is cut into several.
    DispatchCounts,
    /// What a function encodes of a mesh draw (`render_command::draw_mesh_threadgroups`) that the
    /// pipeline which runs it is made for, where only the command's record says it: a threadgroup
    /// size it finds as it runs, not one it names as a constant, on a device whose mesh stages run
    /// fewer threads than Metal's largest threadgroup, and such a length of the object threadgroup
    /// memory its state takes (`set_object_threadgroup_memory_length`). A dispatch of either runs.
    EncodedSizes,
    /// A dispatch of a kernel that encodes or copies dispatches, or a dispatch or draw of a function
    /// that encodes mesh draws, draws of another primitive type than triangles, or a render command's
    /// pipeline state, by an encoder that declares no
    /// indirect command buffer of that kind with a write (`useResource:usage:`): which buffer it
    /// writes only the GPU reads, and an execution of it would leave out a size or a type the
    /// runtime was not told of. And one of a function that copies render commands
    /// (`render_command::copy_command`) by such an encoder, while an indirect command buffer lives on
    /// the device whose commands set their own pipeline state, or of which one has a barrier or was
    /// given another primitive type than triangles.
    UndeclaredCommands,
}

/// What a render pipeline state asks that the runtime does not build ([`Gap::RenderPipeline`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderPipelineKind {
    /// A depth attachment format and a stencil attachment format that differ
    /// (`depthAttachmentPixelFormat` and `stencilAttachmentPixelFormat`, as of separate depth and
    /// stencil textures): Vulkan's pipeline takes one format for both
    /// (VUID-VkGraphicsPipelineCreateInfo-renderPass-06589), as its rendering takes one view for
    /// both ([`RenderPassKind::DepthStencilViews`]).
    DepthStencilFormats,
    /// A `rasterSampleCount` that is not a power of two from 1 to 64: Vulkan's rasterization
    /// takes one of its sample count bits (`VkSampleCountFlagBits`).
    SampleCount,
    /// Vertex amplification (`maxVertexAmplificationCount` above 1).
    VertexAmplification,
    /// A post-tessellation vertex function's tessellation state that the runtime does not build:
    /// under `supportIndirectCommandBuffers`, a per-instance factor step function
    /// (`MTLTessellationFactorStepFunctionPerInstance` or `PerPatchAndPerInstance`) or an enabled
    /// factor scale (`tessellationFactorScaleEnabled`), whose instance stride and scale no command
    /// of an indirect command buffer carries. A descriptor's tessellation state with a vertex
    /// function that is not post-tessellation is ignored, as Metal ignores it.
    Tessellation,
    /// Stages the translator synthesizes beside the functions' but a tessellation's: lines drawn as
    /// bands of triangles.
    SynthesizedStages,
    /// A specialization the draw would set, beside the sample and amplification counts.
    Specialization,
    /// Dynamic state the translator asks for that the runtime's render pipelines do not take:
    /// they take the state Vulkan 1.3 lets a draw set and, where a vertex buffer layout's stride
    /// is set per bind, the vertex binding stride (`VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE`).
    DynamicState,
    /// A Vulkan feature or extension the translator's pipeline needs (its `Requirements`) that
    /// device creation does not enable.
    DeviceFeature,
    /// A function that reads what a draw does not supply, `cause` naming what: a function
    /// table, a table of the translator's own, a parameter block longer than a parameter ring chunk
    /// (64 KiB), or a push field or bind-time fact the render encoder does not fill, among the rest
    /// [`DrawInputCause`] lists.
    DrawInput {
        /// What the function reads, named where the runtime found it.
        cause: DrawInputCause,
    },
}

/// What a render pipeline state's functions read that a draw does not supply
/// ([`RenderPipelineKind::DrawInput`]), named where the runtime finds it in the translator's render
/// pipeline. Metal supplies each: every variant names its Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrawInputCause {
    /// A descriptor set of the pipeline's layout that is not the device's: a binding of set 1
    /// that is not one of the device's texture and sampler arrays, or a binding of another set.
    /// Metal has no counterpart: it binds every argument by its index.
    DescriptorSet,
    /// A slot, fact, sampler or pushed parameter of a stage other than the vertex and fragment
    /// stages, the only stages a draw binds (a post-tessellation function's control stage states
    /// its parameters as the vertex stage's). Metal has no counterpart: a render pipeline state's
    /// functions are its vertex and fragment functions.
    Stage,
    /// A fact of the module the encoder does not supply: a `RuntimeFact` the runtime does not
    /// name, or an address alignment of a slot that is not a buffer or that is not a power of two.
    /// Metal's counterpart is the draw's state the fact stands for.
    RuntimeFact {
        /// The fact's name (`RuntimeFact::name`), such as `"PrivateArena"`.
        fact: &'static str,
    },
    /// An argument slot the encoder does not bind: an intersection function table at a buffer
    /// index, a visible function table at an object or mesh function's, where Metal has no call
    /// that binds one either, or at any function's of a state made for indirect command buffers,
    /// whose commands bind buffers alone; or a slot whose class and argument differ. Metal's
    /// counterpart is `setVertexIntersectionFunctionTable:atBufferIndex:` and
    /// `setFragmentIntersectionFunctionTable:atBufferIndex:`.
    Slot,
    /// A pushed parameter the encoder does not fill: a `PushField` or a placement the runtime does
    /// not name, one of a stage that does not take it, or one that a draw writes only into its
    /// push constants (the parameter block's address, the stencil bit) placed in the parameter
    /// block. Metal's counterpart is the draw's state the parameter stands for.
    PushField,
    /// A `constexpr sampler` the state does not hold: one Metal's numbering of the stage's
    /// samplers does not list, a constexpr sampler field that names a sampler of another kind, or
    /// one whose use the translator states no device sampler for. Metal's counterpart is the
    /// sampler the function's source declares.
    ConstexprSampler,
    /// A function's parameter block longer than one chunk of the runtime's parameter ring
    /// (64 KiB). Metal's counterpart is the function's arguments, which Metal binds however many
    /// there are.
    ArgumentBlock,
    /// A function's parameter block with no address among its pushed parameters, an address with
    /// no block, or a second block of one stage. Metal's counterpart is the function's arguments,
    /// which Metal binds however many there are.
    ArgumentBlockAddress,
    /// Pushed parameters past the device's push window (`DeviceProfile::push_window`, its
    /// `maxPushConstantsSize` up to 256 bytes). Metal's counterpart is the function's arguments,
    /// which Metal binds however many there are.
    PushBytes,
}

/// What a kernel reads that the compute encoder does not supply ([`Gap::KernelInput`]), named where
/// the runtime finds it in the translator's compute pipeline. Metal supplies each: every variant
/// names its Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelInputKind {
    /// A descriptor set of the pipeline's layout that is not the device's: a binding of set 1
    /// that is not one of the device's texture and sampler arrays, or a binding of another set.
    /// Metal has no counterpart: it binds every argument by its index.
    DescriptorSet,
    /// Shader stage flags other than full and varying subgroups
    /// (`VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` and
    /// `VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT`). Metal has no
    /// counterpart: it states no subgroup control.
    StageFlags,
    /// A fact of the module the encoder does not supply: a `RuntimeFact` the runtime does not
    /// name, or an address alignment of a slot that is not a kernel's buffer or that is not a power
    /// of two, at the state's make.
    /// Metal's counterpart is the dispatch's state the fact stands for: the bound resource's own
    /// state.
    RuntimeFact {
        /// The fact's name (`RuntimeFact::name`), such as `"PrivateArena"`.
        fact: &'static str,
    },
    /// An argument slot the encoder does not bind: an intersection function table at a buffer
    /// index, or a slot of another class or stage. Metal's counterpart is
    /// `setIntersectionFunctionTable:atBufferIndex:`.
    Slot,
    /// A pushed parameter the encoder does not fill: a `PushField` or a placement the runtime
    /// does not name, or one of another stage. Metal's counterpart is the dispatch's state the
    /// parameter stands for.
    PushField,
    /// A `constexpr sampler` the state does not hold: one Metal's numbering of the kernel's
    /// samplers does not list, or one a variant of the kernel samples that its module does not. Metal's counterpart is the
    /// sampler the kernel's source declares.
    ConstexprSampler,
    /// Arguments whose parameter block is past one chunk of the runtime's ring, or that have no
    /// address for it. Metal's counterpart is the kernel's arguments, which Metal binds however
    /// many there are.
    ArgumentBlock,
    /// Arguments whose pushed words are past the device's push window
    /// (`DeviceProfile::push_window`, its `maxPushConstantsSize` up to 256 bytes). Metal's
    /// counterpart is the kernel's arguments, which Metal binds however many there are.
    PushBytes,
    /// A specialization constant the runtime does not set: a sampler state's fields, a constant
    /// that is not 4 bytes, the threadgroup memory length of an argument the kernel does not take,
    /// or a kernel's threadgroup memory lengths past the 31 indices
    /// `setThreadgroupMemoryLength:atIndex:` sets. Metal's counterpart is the state the constant
    /// stands for: a sampler state's descriptor, or `setThreadgroupMemoryLength:atIndex:`.
    Specialization,
    /// A workgroup the module fixes in a shape the runtime does not run: a subgroup multiple
    /// outside a flattened local size, or a module that neither
    /// flattens its threadgroup nor runs a deep one as one row. Metal's counterpart is the
    /// dispatch's threadgroup size, which Metal runs in any shape within its limits.
    Workgroup,
    /// A constant-space buffer argument, at buffer index `index`, that a kernel the consumer
    /// compiled (`StageSource::Compiled`) reads through a uniform buffer
    /// (`LoweringInputs::uniform_constant_buffers`), refused at the state's make: a dispatch that
    /// binds it where no uniform range holds it (at an address off the device's uniform base
    /// alignment, past `maxUniformBufferRange` from there, or in memory whose length is not a
    /// multiple of 64 bytes) runs a variant of the kernel that reads
    /// it through a storage buffer, which the runtime lowers from the kernel's function, and a
    /// compiled kernel has none. A kernel compiled under the lowering inputs' default reads every
    /// buffer argument through a storage buffer and is made. Metal's counterpart is the constant
    /// buffer argument, which Metal binds at any length.
    UniformConstantBuffer {
        /// The buffer argument index.
        index: u32,
    },
}

/// Which sample positions a render pass refuses ([`Refusal::SamplePositions`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplePositionsKind {
    /// The device answers no
    /// [`programmable_sample_positions_supported`](crate::Device::programmable_sample_positions_supported).
    Unsupported,
    /// More positions than the pass's samples.
    Count,
    /// A coordinate outside `[0, 1)`, or NaN.
    Coordinate,
    /// Positions other than the device's own in a pass of one sample.
    OneSample,
}

/// What a draw asks that the runtime does not build ([`Gap::Draw`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrawKind {
    /// The triangle fill mode `Lines` (`setTriangleFillMode:`) on a device without
    /// `fillModeNonSolid`, which a pipeline's `polygonMode` `LINE` needs.
    FillMode,
    /// A primitive's last vertex as its provoking one (`setProvokingVertexMode:` 1,
    /// [`ProvokingVertexMode::LastVertex`](crate::ProvokingVertexMode::LastVertex)) on a device
    /// that does not list `VK_EXT_provoking_vertex` with `provokingVertexLast` and
    /// `provokingVertexModePerPipeline`
    /// ([`Device::supports_provoking_vertex_mode`](crate::Device::supports_provoking_vertex_mode)).
    ProvokingVertex,
    /// No viewport or scissor rectangle, or more than Metal's 16 (`setViewports:count:`,
    /// `setScissorRects:count:`), which Metal's validation stops.
    Viewports,
    /// An indexed strip, or a list under
    /// [`PrimitiveRestart::IndexInLists`](crate::PrimitiveRestart::IndexInLists), that restarts at
    /// an index other than its type's all-ones one (`setPrimitiveRestartEnabled:index:`,
    /// [`RenderCommandEncoder::set_primitive_restart`](crate::RenderCommandEncoder::set_primitive_restart))
    /// on a device without `VK_EXT_primitive_restart_index` or its feature.
    PrimitiveRestartIndex,
    /// An index that lists restart at too, as in a Metal render pass in OpenGL mode
    /// ([`PrimitiveRestart::AllOnesInLists`](crate::PrimitiveRestart::AllOnesInLists),
    /// [`PrimitiveRestart::IndexInLists`](crate::PrimitiveRestart::IndexInLists),
    /// [`RenderCommandEncoder::set_primitive_restart`](crate::RenderCommandEncoder::set_primitive_restart)),
    /// on a device without `VK_EXT_primitive_topology_list_restart` or its feature
    /// `primitiveTopologyListRestart`.
    PrimitiveRestartInLists,
    /// A draw through a viewport Vulkan's is not, which no twin of its state draws
    /// ([`RenderCommandEncoder::set_viewport`](crate::RenderCommandEncoder::set_viewport)): one of
    /// a negative width or past the bounds a draw records a viewport within, or one of a depth
    /// range past `[0, 1]` where the draw's pass has a depth attachment or its fragment function
    /// may read `[[position]]`'s z or w. No twin draws it for a vertex function that writes
    /// `[[viewport_array_index]]` where one of the viewports set has a depth range past `[0, 1]` and
    /// another a different range, or where they need different maps (they differ in direction, or
    /// one lies past the bounds), for a vertex function the consumer compiled, for a mesh draw, or, under the `Clamp`
    /// depth clip mode, for a depth range all of which lies past `[0, 1]` where the fragment
    /// function may read `[[position]]`'s z or w.
    Viewport,
    /// A pipeline state whose colour, depth or stencil formats are not its pass's attachments',
    /// or whose `rasterSampleCount` is not their sample count: Metal's validation stops such
    /// draws. A colour the state names between two its pass attaches, the pass leaving it unset,
    /// is among them: plain Metal writes the next colour's value into the attachment after it
    /// (`pass-pipeline-color-unattached-between`, an Apple M3 Max under macOS 27.0.1). Vulkan draws
    /// no other sample count (VUID-vkCmdDraw-multisampledRenderToSingleSampled-07285). A state
    /// whose colours past the pass's last colour attachment are the only difference is drawn, as
    /// plain Metal draws it, and so is one whose rasterization is disabled, whatever it names,
    /// where it is not a mesh state
    /// ([`RenderCommandEncoder::set_render_pipeline_state`](crate::RenderCommandEncoder::set_render_pipeline_state)).
    AttachmentFormats,
    /// A draw that binds a texture whose image the pass renders, where neither the attachment
    /// feedback loop nor a copy into the image's shadow reads it, `cause` naming why: written, of a
    /// depth or stencil the draw itself writes, of an image the device takes neither the feedback usage nor
    /// a shadow for, of storage another attachment renders too, through a shadow that cannot
    /// hold what it reads, and of a plane the pass renders in its stand-in or stores as it ends,
    /// among the rest [`AttachmentReadCause`] lists. A slot a function only queries (its width,
    /// height, depth, array length, level count or sample count) reads no texel and is never
    /// refused so. Metal reads a render target through a texture.
    AttachmentRead {
        /// Why the draw cannot read the attachment, named where the render encoder found it.
        cause: AttachmentReadCause,
    },
    /// A draw through a pipeline state whose fragment function reads a colour attachment
    /// (`[[color(n)]]`, framebuffer fetch) whose texture the draw cannot read it through: one that
    /// is of a 3D texture on a device without the feedback loop, that no shader reaches (made with no index), whose image another
    /// attachment of the pass shares (two planes of one surface), that the pass renders at another
    /// level or first slice than the texture's first, or as a cube's faces, where set 1 has no fetch
    /// tail, or a full one, or on a device that reads it through a copy, that
    /// the pass renders in a stand-in, as `AttachmentRead` says, or that the device reads no
    /// attachment through, as `AttachmentRead` says, a drawable's texture among them; and a read of
    /// an `RGB10A8_2P_XR10` texture's alpha over a surface's bytes with 256 other such textures so
    /// read alive. Metal reads the attachment at the fragment's pixel.
    FetchedAttachment,
    /// A draw at a base instance other than 0 through a pipeline state that steps a vertex layout
    /// per instance at a rate above 1, on a device that does not report
    /// `supportsNonZeroFirstInstance`: Vulkan's divisor takes `firstInstance` 0 alone there
    /// (VUID-vkCmdDraw-pNext-09461). Metal counts the step from any base instance. The same
    /// draw from base instance 0 runs; an indirect draw through such a state, whose base instance
    /// the GPU reads, is refused alike.
    DividedBaseInstance,
    /// On a device without `VK_EXT_shader_stencil_export`, a draw through a pipeline state whose
    /// fragment function writes `[[stencil]]`, which the runtime draws once and then once per
    /// stencil bit the depth-stencil state can replace (`Metrics::stencil_bit_draws`), under a
    /// stencil test whose compare function is other than `Always` and `Never` on a face, where
    /// those draws do not give Metal's answer, as the fragment's output is that test's reference.
    /// Metal tests and writes the stencil against the output in one draw.
    StencilOutput,
    /// A draw in a pass of custom sample positions
    /// ([`RenderPassDescriptor::sample_positions`](crate::RenderPassDescriptor::sample_positions))
    /// whose fragment function interpolates a varying at a sample (`interpolate_at_sample`, or a
    /// sample-qualified varying read in the loop over its covered samples), of a mesh render
    /// pipeline state, of a fragment function the consumer compiled
    /// ([`StageSource::Compiled`]) without `LoweringInputs::placed_samples`, or of a state a
    /// command of an indirect command buffer sets: its module uses `InterpolateAtSample`, which
    /// Vulkan forbids in a pipeline drawn at custom sample locations
    /// (`VUID-VkGraphicsPipelineCreateInfo-sampleLocationsEnable-01524`), and the runtime lowers
    /// none of these again for the pass. Every other state's draw reads at the sample's position in
    /// the pass, as Metal does.
    SamplePositions,
    /// A draw through a pipeline state whose vertex function the consumer compiled
    /// ([`StageSource::Compiled`]), whose vertex descriptor has a
    /// layout of `MTLBufferLayoutStrideDynamic`, at a stride its bind set
    /// ([`RenderCommandEncoder::set_vertex_buffer_with_attribute_stride`](crate::RenderCommandEncoder::set_vertex_buffer_with_attribute_stride))
    /// that Vulkan's vertex input does not fetch at: past the device's
    /// `maxVertexInputBindingStride` (`MTLAttributeStrideStatic` among them,
    /// `VUID-vkCmdBindVertexBuffers2-pStrides-03362`), not a multiple of the component size of an
    /// attribute the layout holds (of the whole format for a packed one,
    /// `VUID-vkCmdDraw-format-10390` and `-10389`), or other than 0 and below where an attribute
    /// ends (`VUID-vkCmdBindVertexBuffers2-pStrides-06209`). Metal draws at every such stride,
    /// reading the bytes it reaches (`vertex-stride-*-misaligned`), and so does a state whose
    /// vertex function the runtime lowers, which fetches in the shader there.
    VertexStride,
}

/// Why a pass does not render into a texture made without `RenderTarget` usage
/// ([`Refusal::AttachmentUsage`]): the first that holds. Metal renders into it in each case.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttachmentUsageCause {
    /// A depth or stencil texture: its image takes the attachment usage only where Metal's usage
    /// asks it, as the usage adds the device's depth compression to its memory.
    DepthStencil,
    /// A multisample texture: its image takes the attachment usage only where Metal's usage asks
    /// it.
    Samples,
    /// A colour texture whose image has no attachment usage or holds another format than its own:
    /// one of a type but 2D, a 2D array, a cube or a cube array, a format the device does not
    /// render, or an image over a buffer whose linear tiling does not render it.
    Image,
}

/// Why a draw cannot read an attachment of its own pass through a texture it binds
/// ([`DrawKind::AttachmentRead`]), named where the render encoder finds it: one cause, the first it
/// meets. Metal reads a render target through a texture in each case: every variant names its
/// Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttachmentReadCause {
    /// A plane of a surface that the pass renders in its stand-in: an optimal image of the
    /// runtime's that holds what the pass renders until the pass's end copies it into the plane
    /// (a plane whose format the device's `LINEAR` tiling renders only beside other such planes, in
    /// a pass that sets another attachment beside it or resolves into it), so the plane holds what
    /// the pass rendered only after its end. A draw reads what the plane held before the pass, and
    /// is refused after a memory barrier over render targets that follows a draw of the pass
    /// ([`memory_barrier_with_scope`](crate::RenderCommandEncoder::memory_barrier_with_scope)),
    /// which orders the read after what that draw rendered. A read of another plane of the surface
    /// is not refused. Metal's counterpart is a texture over an `IOSurface` plane that the pass
    /// renders.
    StandIn,
    /// A plane of a two-plane RGB or converted YCbCr texture that the pass renders through its
    /// image of floats: the pass's end stores that image into the planes. Refused as
    /// [`StandIn`](Self::StandIn)'s is, after a memory barrier over render targets that follows a
    /// draw of the pass.
    /// Metal's counterpart is a texture of the two-plane format that the pass renders.
    StoredPlane,
    /// The depth or the stencil of the pass's attachment, read by a draw whose own depth and
    /// stencil state writes it. A draw that does not write it reads it on every device, from any
    /// function. One that writes it samples the texture's other levels and slices all the same
    /// where Metal leaves the attached ones undefined to it: the pass's load wrote them whole
    /// (`Clear` or `DontCare`) and no memory barrier came in the pass. Elsewhere a program binds a
    /// texture view of the levels and slices the function reads, without the attached ones
    /// ([`Texture::new_texture_view`](crate::Texture::new_texture_view)), which reads them in every
    /// pass. Metal's counterpart is a depth or stencil render target bound as a texture under a
    /// state that writes it, where Metal orders no read of a texel against the draw's writes of it.
    DepthStencil,
    /// A colour attachment's image that takes neither the attachment feedback usage nor a shadow:
    /// the device's image format query does not make the image with the feedback usage or the
    /// shadow's usage at its sample count, a linear image in place over a buffer takes neither,
    /// or the image is a drawable's, a swapchain's image, which takes no feedback usage; and a
    /// texture buffer whose bytes meet those of a texture the pass renders in place over the same
    /// buffer. A texture over other bytes of that buffer reads no attachment and is not refused.
    /// Metal's counterpart is a colour render target bound as a texture.
    ImageWithoutReads,
    /// On a device without the attachment feedback loop, or for an image that takes no feedback
    /// usage, a texture with no view of its image's shadow: one with no sampled view, or with no
    /// index in the device's texture array. Metal's counterpart is a render target bound as a
    /// texture.
    NoShadowView,
    /// A function that writes the texture, a texture atomic's update included. Metal's counterpart
    /// is a texture argument the function writes, bound to a render target of its pass.
    Written,
    /// Two attachments of the pass that share the texture's hazards: two planes of one surface,
    /// two textures in place over one buffer whose bytes meet, two over one heap range, two depth
    /// planes of a 3D texture, or two attachments of one image that overlap. Two attachments at
    /// different levels or layers of one image are read through the feedback loop by any view, and
    /// without it by a view of one level and one slice that is no cube; another view is refused so
    /// there. Without the loop, also one attachment whose bytes in a buffer meet the texture's but
    /// whose rows are not the texture's own: a shadow of it holds its texels at its own places.
    /// Metal's counterpart is a texture bound beside a render target that shares its storage.
    SharedImage,
    /// Through a shadow, a layered attachment read by a cube or by a view of more than one level or
    /// slice: a shadow's copy is of one layer. Metal's counterpart is a render target of a layered
    /// pass (`renderTargetArrayLength` above 1) bound as a texture.
    LayeredShadow,
    /// Through a shadow, a 3D texture whose depth plane the pass renders: a shadow's copies are of
    /// layers. Metal's counterpart is a 3D render target (`depthPlane`) bound as a texture.
    DepthPlaneShadow,
}

/// What a render pass asks that the runtime does not build ([`Gap::RenderPass`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderPassKind {
    /// A depth attachment and a stencil attachment that are not one texture's same level and
    /// slice: Vulkan's rendering takes one image view for both
    /// (VUID-VkRenderingInfo-pDepthAttachment-06085).
    DepthStencilViews,
    /// A `Clear` load of a depth attachment whose `clearDepth` lies outside `[0, 1]`, or is NaN:
    /// Vulkan clears no such depth without `VK_EXT_depth_range_unrestricted`
    /// (VUID-VkClearDepthStencilValue-depth-00022), which the floor does not require.
    ClearDepth,
    /// Attachments of two sample counts: Vulkan renders one count into every attachment of a
    /// pass (VUID-VkRenderingInfo-multisampledRenderToSingleSampled-06857).
    SampleCounts,
    /// A resolve the runtime does not build: into a resolve texture of another pixel format than
    /// its attachment's (the format's sRGB twin among them), of more than one sample, or whose
    /// level is not the attachment level's width and height; of an attachment of one sample; of
    /// a bfloat or YCbCr color attachment, whose image Vulkan's average would read in its own
    /// encoding; of a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` one, whose samples the runtime's own draw
    /// averages, on a device whose set 1 has no fetch tail, or a full one, and of a view of one
    /// over samples of the linear format whose image takes no sampled usage; or of a depth and a
    /// stencil attachment into two views
    /// (VUID-VkRenderingInfo-pDepthAttachment-06086).
    Resolve,
    /// A resolve into a texture made without `RenderTarget` usage (and not of Metal's unknown
    /// usage) whose image has no attachment usage and that has no resolve image: a depth or
    /// stencil texture; a colour texture of a type but 2D, a 2D array, a cube or a cube array, or
    /// whose format the device's optimal image does not render, by its format features or its
    /// image format query at the texture's extent; a texture in place over a dma-buf's import (an
    /// imported surface's memory, whose bytes reach its image through the import's acquire); and
    /// a view whose format the resolve image does not list or the device cannot render into.
    /// A texture in place over a buffer of the
    /// runtime's own memory whose linear image takes none (of a format the device's linear tiling
    /// does not render, by its linear features or its image format query at the texture's extent,
    /// measured on the RTX 3090 and KosmicKrisp for every format, or whose attachment backing reaches
    /// past its own rows or its buffer, as a resolve "may read and write back any memory locations
    /// within the image subresource bound for that attachment", Vulkan's multisample resolve
    /// operations) stays in place and is resolved into: the pass resolves into the texture's
    /// resolve image, a one-sample optimal image of its plan made at the first such pass and
    /// freed with it. The image has one attachment view per format used for resolves.
    /// The pass's end copies the render area into the buffer's bytes at the texture's
    /// pitch, the bytes past each row's texels untouched (`Metrics::resolve_copies`, a copy Metal
    /// does not make).
    /// Metal resolves into a texture of any usage: probe `resolve_texture_usage.m` in the
    /// conformance crate (an Apple M3 Max, macOS 27.0.1) resolved a 4-sample `BGRA8Unorm_sRGB`
    /// attachment into a texture of `ShaderRead` usage and of `ShaderRead | ShaderWrite` usage,
    /// plain and under Metal's validation layer, each reading the texels of a `RenderTarget` one;
    /// and a 600 x 600 pass that loads its colour, depth and stencil into a `ShaderRead` texture
    /// over a Shared buffer, its rows 2,400 and 2,560 bytes apart, whose buffer then read the
    /// resolved texels and kept every byte past them. Vulkan resolves only into a view with the
    /// attachment usage (VUID-VkRenderingInfo-colorAttachmentCount-09476), so every one-sample
    /// colour texture of an optimal image, 2D, a 2D array, a cube or a cube array, takes that usage
    /// on every device where its format renders, whatever Metal's usage. It grows memory on RADV:
    /// of optimal `RGBA8Unorm`, `BGRA8Unorm_sRGB`, `RGBA16Float`, `R32Float` and `RG11B10Float`
    /// images of 256 x 256 and 1920 x 1080, one level and a full chain, with `ShaderRead` and
    /// `ShaderRead | ShaderWrite` usage, adding the attachment usage grows the size of 18 of 36 on
    /// the Radeon 780M (every 1920 x 1080 one; `RGBA8Unorm` of one level from 8,847,360 to
    /// 8,896,512 bytes, 1.0056 times) and 14 of 36 on the RX 550 (8,847,360 to 8,882,200),
    /// alignments equal, and none on the Iris Xe, the RTX 3090, llvmpipe or KosmicKrisp. A
    /// texture's linear image in place over a buffer of the runtime's own memory takes it too,
    /// where the device's linear tiling renders its format and its query makes the image with it:
    /// of each colour format a texture over a buffer is made of, at 600 x 600 and 1920 x 1080, of
    /// `ShaderRead` and `ShaderRead | ShaderWrite` usage, adding the attachment usage changed no
    /// linear image's row pitch, offset, size, alignment or memory types on the Radeon 780M, the RX
    /// 550, the RX 7900 XTX, the Iris Xe, the RTX 3090 (where its query makes the image) and
    /// llvmpipe, so no texture leaves its place for it; the linear tiling features of the RTX 3090
    /// and of KosmicKrisp hold the attachment for none of them, so there no such texture takes it.
    /// A depth or stencil texture takes no attachment usage for a resolve alone, since that costs
    /// memory on a card whose program never resolves so: of optimal `Depth16Unorm`, `Depth32Float`
    /// and `Depth32Float_Stencil8` images of `ShaderRead` usage, 256 x 256 and 1920 x 1080 of one
    /// level and a full chain and 2048 x 2048 of one, adding it grew all 15 on the RX 7900 XTX
    /// (`Depth32Float` at 1920 x 1080 of one level from 8,847,360 to 9,175,296 bytes, 1.037 times,
    /// and at 256 x 256 with a full chain from 393,216 to 786,688) and doubled their alignment to
    /// 128 KiB. It grew no `Stencil8` one there and none of any format on the RTX 2080. So a pass
    /// resolves into a resolve image of the level, made at the first such pass and freed with the
    /// texture, and its end copies the render area of the aspects it resolved into the texture,
    /// the other aspect untouched: a copy Metal does not make (`Metrics::resolve_copies`).
    ResolveUsage,
    /// A depth or stencil resolve the device's resolve modes do not offer
    /// (`VkPhysicalDeviceDepthStencilResolveProperties`): a depth attachment's `Min` or `Max`
    /// filter where `supportedDepthResolveModes` lacks its mode; or the two aspects of one
    /// depth-stencil attachment resolving where the device pairs no such resolves (`independentResolveNone` for one aspect alone,
    /// `independentResolve` for two modes; VUID-VkRenderingInfo-pDepthAttachment-06104 and
    /// -06105). Without the attachment feedback loop, whose passes are render pass objects, one
    /// aspect alone is such a pair too where the pass attaches no other
    /// (VUID-VkSubpassDescriptionDepthStencilResolve-pDepthStencilResolveAttachment-03185).
    ResolveFilter,
    /// The stencil filter `DepthResolvedSample`, the stencil of the sample the depth resolve keeps,
    /// beside a depth that resolves by `Min` or `Max`, or does not resolve. No Vulkan resolve mode
    /// is it, and no query says which sample a depth resolve kept. Beside a depth that resolves by
    /// `Sample0` it is sample 0's stencil, which every device resolves.
    DepthResolvedSample,
    /// A store action an encoder sets that does not resolve (`setColorStoreAction:atIndex:` and
    /// its depth and stencil siblings), for an attachment whose pass left its store action
    /// `Unknown` with a resolve texture: the rendering began resolving into the texture, as Vulkan
    /// fixes the resolve as the rendering begins.
    LateStore,
    /// Custom sample positions
    /// ([`RenderPassDescriptor::sample_positions`](crate::RenderPassDescriptor::sample_positions))
    /// at a sample count the device's `sampleLocationSampleCounts` lacks (a count past those
    /// [`Device::supports_texture_sample_count`](crate::Device::supports_texture_sample_count)
    /// answers), or in a pass with a multisample depth attachment: Vulkan draws such a pass only
    /// into a depth image made sample-locations-compatible
    /// (`VUID-vkCmdDraw-sampleLocationsEnable-02689`), whose depth reads with other locations than
    /// its last writes', and whose layout transitions without those locations, leave it undefined,
    /// which Metal's depth after a pass at custom positions is not.
    SamplePositions,
    /// A pass in OpenGL mode
    /// ([`RenderPassDescriptor::open_gl_mode_enabled`](crate::RenderPassDescriptor::open_gl_mode_enabled))
    /// on a device without `VK_EXT_depth_clip_control` or its feature
    /// ([`Device::supports_open_gl_depth_mode`](crate::Device::supports_open_gl_depth_mode)).
    OpenGlMode,
    /// An attachment that is neither a level of a 2D texture, a 2D array, a cube, a cube array or a
    /// 2D multisample texture or array, nor depth planes of a 3D texture's level that a color
    /// attachment renders or resolves into: a 1D texture's; a 3D texture's as a depth or stencil
    /// attachment.
    TextureType,
    /// `MTLStoreActionCustomSampleDepthStore`, set on the pass or by the encoder's
    /// `setColorStoreAction:atIndex:` family.
    StoreAction,
    /// A `Clear` load action on an attachment whose format the runtime clears only through a
    /// shader: an extended-range format but `BGR10_XR` and `BGRA10_XR`, or a bfloat or YCbCr
    /// format.
    ClearFormat,
    /// A pass with no attachment wider or taller than the device's `maxFramebufferWidth` or
    /// `maxFramebufferHeight`: Vulkan's rendering covers at most that
    /// (VUID-VkRenderingInfo-pNext-07815 and -07816). Every venue dumped reports 16384 or more,
    /// Metal's largest side.
    NoAttachment,
    /// An attachment of a format Metal holds in two planes (`RGB10A8_2P_XR10`) whose texture holds
    /// no second plane: a texture of another format, viewed as one. Its alpha plane renders as a
    /// color attachment of its own beside it (`metal::format::second_plane_attachments`), which a
    /// 2D texture of the format made with `RenderTarget` usage holds.
    SecondPlane,
    /// A `renderTargetArrayLength` past the device's `maxFramebufferLayers`: Vulkan's rendering
    /// renders at most that many layers (VUID-VkRenderingInfo-layerCount-07817), and requires 256
    /// of it, where Metal's arrays hold 2048 slices.
    ArrayLength,
    /// More colour attachments than a rendering takes, `count` of them: the pass's colours up to
    /// the last one set, then the alpha plane of each attachment of a format Metal holds in two
    /// planes (`RGB10A8_2P_XR10`), a colour attachment of its own. The device's
    /// `maxColorAttachments` bounds them
    /// (VUID-VkRenderingInfo-colorAttachmentCount-06106), 8 on every device measured, all of which
    /// Metal's own colours may take. A render pipeline state of as many is refused as it is made;
    /// this refuses the pass, which may only clear.
    ColorAttachments {
        /// The attachments the pass would have.
        count: u32,
    },
}

/// What a texture view changes that the runtime does not build ([`Gap::TextureView`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureViewKind {
    /// Another pixel format Metal takes that the texture's image does not list: the device holds
    /// it in no viewed form of the image format's compatibility class.
    PixelFormat,
    /// Another pixel format Metal takes that a surface plane's image does not list: in place
    /// ([`Device::new_exported_surface`](crate::Device::new_exported_surface)), the device's
    /// linear image does not sample that format or its export does not take the list; over a
    /// Direct3D 11 texture (`Device::import_d3d11_surface`, on Windows), the image lists only its
    /// own format, the plane's texture's and that one's sRGB sibling, as Direct3D 11 made the
    /// texture in one format.
    SurfacePixelFormat,
    /// Another texture type than the casts built
    /// ([`Texture::new_texture_view`](crate::Texture::new_texture_view)).
    TextureType,
    /// A cube view of a 2D array whose image is not cube-compatible, one of Metal's casts: Vulkan
    /// views an image as a cube only where the image was made cube-compatible, which a square 2D
    /// array of six slices or more is where the device's image format query takes the flag for
    /// its format and usage. A non-square array's image is not
    /// (`VUID-VkImageCreateInfo-flags-08865`).
    CubeOfArray,
    /// A view of a texture buffer as another texture type, which Apple documents no cast of and
    /// Metal ends the process at for a 1D one (probe `texture_buffer_view_rules.m` in the
    /// conformance crate): its texels are its buffer's bytes, read through a buffer view. A view as
    /// a texture buffer is built
    /// ([`Texture::new_texture_view`](crate::Texture::new_texture_view)).
    TextureBuffer,
    /// A view shaders read or a pass renders, of a format Metal holds in two planes
    /// (`RGB10A8_2P_XR10`, whose alpha Metal holds in its second plane) or of a texture of one,
    /// in another pixel format than the texture's, or of a texture that holds no second plane.
    /// A view in the texture's own format takes the texture's second plane of its own levels
    /// and slices, including a surface's alpha plane
    /// ([`Texture::new_texture_view`](crate::Texture::new_texture_view)).
    SecondPlane,
}

/// The class of pixel format Metal makes no texture over a buffer of
/// ([`Refusal::BufferTextureFormat`]), as Metal's API validation names it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferTextureClass {
    /// A block-compressed format: BC, ETC2, EAC, ASTC or PVRTC.
    Compressed,
    /// A format with a depth aspect, one with a stencil aspect too among them.
    Depth,
    /// A format with a stencil aspect alone: `Stencil8`, `X32_Stencil8` and `X24_Stencil8`.
    Stencil,
}

/// Which of Metal's rules for a `GBGR422` or `BGRG422` texture a descriptor or a view breaks
/// ([`Refusal::ChromaPairs`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChromaPairsRule {
    /// A texture type other than `Type2D`.
    TextureType,
    /// An odd width.
    OddWidth,
    /// More than one mipmap level.
    Levels,
    /// A view of the texture, of any format, type or range.
    View,
}

/// What use of a `GBGR422` or `BGRG422` texture the runtime does not build
/// ([`Gap::ChromaPairsUse`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChromaPairsGap {
    /// A render pass attaches the texture, whatever its usage names: its image holds the texels'
    /// bytes, which a pass would store its colours over. Metal documents no rendering into one.
    RenderTarget,
    /// A swizzle other than each channel from itself.
    Swizzle,
    /// A draw or dispatch binds the texture at a slot a function compiled outside the runtime
    /// reads, or, while one lives on the device, runs such a function that may reach a `float`
    /// colour texture through a handle: no lowering for the texture made that function.
    CompiledFunction,
}

/// What of a texture of a format Metal holds in two planes the runtime does not build
/// ([`Gap::TwoPlaneUse`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TwoPlaneGap {
    /// A draw or dispatch binds the texture at a slot a function compiled outside the runtime
    /// reads, or, while one lives on the device, runs such a function that may reach a `float`
    /// colour texture through a handle: no lowering for the texture made that function.
    CompiledFunction,
    /// An `RGB10A8_2P_XR10` texture that shaders read, made with a swizzle other than each channel
    /// from itself: a function's read takes its alpha lane from the alpha plane, which the
    /// swizzle would move.
    Swizzle,
    /// A copy between a buffer and an `RGB10A8_2P_XR10` texture at a layout of 2-byte texels that
    /// its 4-byte color words do not fill: an offset or a row stride of no whole word, or rows
    /// closer together than the region's words are long. Metal describes the format at 2 bytes a
    /// texel ([`Device::pixel_format_info`](crate::Device::pixel_format_info)'s first word, and the
    /// rows of [`Device::texture_level_info`](crate::Device::texture_level_info)), so its layouts
    /// of a level hold such rows, which then overlap; one Vulkan copy region takes no row stride
    /// below its width (`VUID-VkBufferImageCopy-bufferRowLength-09101`) and an offset of whole
    /// texels.
    TexelPitch,
}

/// The step that answered no to a texture of a pixel format ([`Gap::TextureFormat`]), by the
/// structure met, so that a refusal's line names it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureFormatCause {
    /// The translator's identity domains have no texture word for the format (and swizzle), so no
    /// shader reads it through its view: a format the runtime makes no texture of on any device.
    Word,
    /// The device's format query (`metal::format::vk_format`, its format features) holds the
    /// format for none of the forms the runtime takes of it with the usages asked.
    FormatQuery,
    /// The device holds the format only in a form whose texels need a conversion in the shader
    /// that the identity domains do not make; or, of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, that a function the consumer
    /// compiled, or a mesh state's, does not: a draw or dispatch binds such a texture at a slot
    /// that function reads, or, while one shaders may read lives on the device, runs such a
    /// function that may reach a `float` colour texture through a handle.
    Conversion,
    /// A render target the device renders only through its word (`metal::format::WordAttachment`)
    /// whose own format the device holds other than directly, which the word's view could not
    /// read.
    WordOwnFormat,
    /// The device's image format query (`vkGetPhysicalDeviceImageFormatProperties2`) makes no
    /// optimal image of the format with the usage, flags and format list the texture takes: for
    /// a render target that renders through its word, its own format with mutable format,
    /// extended usage, the word's format listed and the colour attachment usage.
    ImageQuery,
    /// The second plane's image: the device's image format query does not make it, or the
    /// texture is not 2D, or shaders read it on a device that holds no set 2 layout.
    SecondPlane,
    /// A view of another pixel format that the format's features do not render, attached to a
    /// pass.
    ViewNotRendered,
    /// A texture over two planes of a format that has no planes.
    NotPlanes,
    /// A texture buffer of a format the device holds in no texel buffer form.
    TexelBuffer,
    /// A surface plane that would render through its word, which no surface's image lists.
    PlaneWord,
    /// The descriptor's swizzle names a source the runtime does not know.
    Swizzle,
}

/// What of a two-plane YCbCr texture held as its planes the runtime does not build
/// ([`Gap::YCbCrPlanes`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum YCbCrPlanesGap {
    /// The device's limits hold no second-plane array for set 1 (`DeviceProfile::second_planes`),
    /// whose element is the chroma plane a function reads: a device can meet the runtime's floor
    /// and not hold it.
    SecondPlaneArray,
    /// A render pass into a texture held as its planes that has no image of floats, refused at
    /// the pass's start: a view of one; one whose usage has no `RenderTarget` (Metal's unknown usage has it),
    /// which Metal's validation refuses too, and a converted 4:2:0 one (`YCBCR8_420_2P`,
    /// `YCBCR10_420_2P`) of an odd width or height, which Metal makes and whose pass's answer is
    /// not recorded. Also any `RGB10_420_2P` one, whose store is not built; Metal makes it of an
    /// even size. A converted one whose planes take no store is [`Self::LinearStorage`].
    RenderTarget,
    /// A swizzle other than each channel from itself, which would apply to the converted texel.
    Swizzle,
    /// A view of the texture of a type that is neither its own nor, of 8-bit codes, a 2D array of
    /// its slice, and one of its own type that
    /// [`Texture::retarget_views`](crate::Texture::retarget_views) would move onto it.
    View,
    /// A render pass into a two-plane RGB or converted texture whose index a later texture took
    /// ([`Device::grant_indices`](crate::Device::grant_indices)): the pass's own draws read the
    /// texture's planes and its image of floats through the index's elements, which are the
    /// later texture's.
    Displaced,
    /// A render pass into a converted texture of unknown usage (`YCBCR8_420_2P`,
    /// `YCBCR8_444_2P`, `YCBCR10_420_2P`) on a device whose linear tiling of a plane lacks what the
    /// store's storage view asks of it that its optimal tiling has (the storage image, and its
    /// reads and writes without a format), refused at the pass's start: its planes are made
    /// without storage, so a texture that is only sampled reads them in place, and no store writes
    /// them ([`Metrics::ycbcr_unstored_textures`](crate::Metrics::ycbcr_unstored_textures)
    /// counts such textures). Metal renders into the planes.
    LinearStorage,
}

/// Why an observing kernel's partial-threadgroups variant does not run a grid that ends in
/// partial threadgroups ([`Gap::PartialThreadgroups`]). Metal has no counterpart: Metal runs every
/// partial threadgroup.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PartialThreadgroupsSite {
    /// The translator refused the variant for a structure of the kernel's that it names: compute
    /// derivatives or a tile function.
    Structure {
        /// The structure.
        cause: PartialThreadgroupsCause,
    },
    /// The translator refused the variant with a refusal that names no structure of the
    /// kernel's: another refusal of the variant's lowering or compile.
    Translator,
    /// The threadgroup is not whole SIMD groups of the variant, whose tier runs only whole ones,
    /// and the translator refused the variant on emulated SIMD groups that runs such a
    /// threadgroup (`KernelVariant::EmulatedPartialThreadgroups`).
    SimdGroups {
        /// The threads every threadgroup must be a multiple of.
        width: u32,
    },
}

/// Which storage element a function's storage use of a texture lacks
/// ([`Gap::StorageElement`]). Metal has no counterpart: Metal writes and reads such a texture.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StorageElementCase {
    /// The texture, made for shader writes, has no storage element on this device: its format
    /// has no storage image here, or the runtime holds it through a view of another format.
    Absent,
    /// A view, of a format the device stores, of a texture made for shader writes whose own format
    /// it does not store, has no storage element: the device's image format query does not make
    /// the texture's image with `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` and the storage usage for its
    /// views of another format beside every other usage it makes it with (the optimal image's
    /// query, or, in place over a buffer, the linear image's).
    Unextended,
    /// A texture buffer whose format's buffer features lack
    /// `VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT`, which a function writes without a
    /// format.
    WriteWithoutFormat,
    /// A texture whose storage element's format lacks
    /// `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT`, which a function reads as storage
    /// without a format (`access::read_write`).
    ReadWithoutFormat,
    /// A texture written through a view of its format's storage alias, by a function that converts
    /// no write through a resource ID: one the consumer compiled. Or a padded 10-bit plane
    /// (`R10Unorm_X6`, `RG10Unorm_X12`) on a device that does not write its unsigned format
    /// without a format, which a slot alone reaches.
    SlotAlias,
    /// A texture at a slot whose `ulong` texels a texture atomic updates, made with `ShaderAtomic`
    /// usage, whose image has no 64-bit view: an `RG32Uint` view of a texture of another format, or
    /// a texture of a format that holds no `ulong` texel.
    WholeWords,
    /// A texture view of a level other than its image's first, whose `ulong` texels a texture atomic
    /// updates, or may through an argument buffer, on a driver whose 64-bit image atomics leave the
    /// view's level out ([`DriverBug::WordAtomicLevels`](crate::floor::DriverBug::WordAtomicLevels)).
    LowerLevelWords,
}

/// What holds a texture's texels ([`Gap::StorageElement`]). Metal's counterpart is what the
/// texture's `buffer` and `iosurface` answer.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureBacking {
    /// Memory of its own or a heap's ([`Device::new_texture`](crate::Device::new_texture),
    /// [`Device::new_heap_texture`](crate::Device::new_heap_texture)), or a view of such a
    /// texture.
    Texture,
    /// A buffer's bytes ([`Buffer::new_texture`](crate::Buffer::new_texture)): a texture buffer,
    /// or a texture over the buffer, in place or through an image the runtime copies them into.
    Buffer,
    /// A plane of an exported surface
    /// ([`Device::new_exported_surface`](crate::Device::new_exported_surface)).
    SurfacePlane,
    /// A plane of a Direct3D 11 texture's import (`Device::import_d3d11_surface`, on Windows).
    D3d11,
    /// The consumer's swapchain image
    /// ([`Device::new_drawable_texture`](crate::Device::new_drawable_texture)).
    Drawable,
}

/// A Vulkan limit on a task or a mesh workgroup ([`Limit::MeshThreadgroupThreads`]), of the
/// stage the limit names: the task stage's for an object function, the mesh stage's for a mesh
/// function. No Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkGroupLimit {
    /// `maxTaskWorkGroupInvocations` or `maxMeshWorkGroupInvocations`.
    Invocations,
    /// `maxTaskWorkGroupSize[0]` or `maxMeshWorkGroupSize[0]`: the stage's workgroup runs its
    /// threads in one row.
    Width,
}

impl WorkGroupLimit {
    /// The limit's name in `VkPhysicalDeviceMeshShaderPropertiesEXT` for `stage`'s workgroup:
    /// the task stage's for [`Stage::Object`], the mesh stage's otherwise.
    pub fn vulkan_name(self, stage: Stage) -> &'static str {
        match (stage, self) {
            (Stage::Object, WorkGroupLimit::Invocations) => "maxTaskWorkGroupInvocations",
            (Stage::Object, WorkGroupLimit::Width) => "maxTaskWorkGroupSize[0]",
            (_, WorkGroupLimit::Invocations) => "maxMeshWorkGroupInvocations",
            (_, WorkGroupLimit::Width) => "maxMeshWorkGroupSize[0]",
        }
    }
}

/// No Metal counterpart: a limit of the device or of the runtime a call ran into, with what it was
/// asked.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    /// A block longer than one allocation and one buffer hold on the device
    /// ([`Device::take_block`](crate::Device::take_block) past `maxMemoryAllocationSize` or
    /// `maxBufferSize`). Metal's counterpart is `maxBufferLength`, past which it answers nil.
    ///
    /// Basis: device (the device's `maxMemoryAllocationSize` and `maxBufferSize`).
    BlockLen {
        /// The length asked for, rounded up to the allocation granule.
        len: u64,
        /// The most the device holds in one block.
        max: u64,
    },
    /// A dispatch whose threadgroup memory, the kernel's own and the lengths set (each rounded up
    /// to 16 bytes), is past the device's `maxComputeSharedMemorySize`; for a threadgroup that
    /// runs the emulated-SIMD-group module, with the scratch of its SIMD groups. Metal's
    /// counterpart is `maxThreadgroupMemoryLength`, past which its validation stops the dispatch.
    ///
    /// Basis: device (the device's `maxComputeSharedMemorySize`).
    ThreadgroupMemory {
        /// The threadgroup memory the dispatch takes, in bytes: `static_length`, the lengths set,
        /// and what the runtime adds beside them (a predicated walk's 4-byte vote word, an
        /// emulated SIMD group's scratch).
        length: u64,
        /// The device's most.
        max: u32,
        /// The kernel's own threadgroup memory, in bytes: the state's
        /// `staticThreadgroupMemoryLength`.
        static_length: u32,
    },
    /// A dispatch whose threadgroup is within Metal's `maxTotalThreadsPerThreadgroup` for the
    /// kernel and past the state's on this device: the state answers the least of Metal's and
    /// the device's limits for the kernel (`maxComputeWorkGroupSize`, its subgroups' count, and
    /// for emulated SIMD groups their scratch beside `maxComputeSharedMemorySize`). Metal runs
    /// the threadgroup; a threadgroup past Metal's own answer is [`Refusal::ThreadgroupSize`].
    ///
    /// Basis: device (the device's compute work-group and shared-memory limits).
    ThreadgroupThreads {
        /// The threadgroup size asked for.
        size: [u32; 3],
        /// The state's `maxTotalThreadsPerThreadgroup` on this device.
        max: u32,
    },
    /// A mesh draw whose object or mesh threadgroup is within Metal's maximum for its stage and
    /// past the mesh render pipeline state's on this device
    /// ([`RenderPipelineState::max_total_threads_per_object_threadgroup`](crate::RenderPipelineState::max_total_threads_per_object_threadgroup),
    /// [`max_total_threads_per_mesh_threadgroup`](crate::RenderPipelineState::max_total_threads_per_mesh_threadgroup)):
    /// the state answers the least of Metal's maximum and the stage's Vulkan limits, and `limit`
    /// is the one that holds it, `device` its value on this device. Metal runs the threadgroup; one
    /// past Metal's own maximum is [`Refusal::ThreadgroupSize`].
    ///
    /// Basis: device (the device's task and mesh work-group limits).
    MeshThreadgroupThreads {
        /// The stage: [`Stage::Object`] or [`Stage::Mesh`].
        stage: Stage,
        /// The threadgroup size the draw asked for.
        size: [u32; 3],
        /// The state's maximum for the stage on this device.
        max: u32,
        /// The Vulkan limit that holds the state's maximum there.
        limit: WorkGroupLimit,
        /// That limit's value on this device.
        device: u32,
    },
    /// A mesh draw whose mesh function writes `[[render_target_array_index]]`, in a pass of more
    /// layers (`renderTargetArrayLength`) than a mesh function may choose among on this device:
    /// Vulkan leaves every layer of the framebuffer undefined where one chooses a layer at or past
    /// the limit, and the index is the GPU's. Metal draws it. A function that only chooses layers
    /// below the limit is refused in such a pass too.
    ///
    /// Basis: device (the device's `maxMeshOutputLayers`).
    MeshOutputLayers {
        /// The pass's layers.
        layers: u32,
        /// The device's `maxMeshOutputLayers`.
        max: u32,
    },
    /// A direct dispatch cut into more pieces than one call records. A grid past the device's
    /// `maxComputeWorkGroupCount` along an axis, or whose kernel's private memory passes the share
    /// the runtime gives one dispatch, runs as several Vulkan dispatches, each recorded in the
    /// call. Refused before anything of the dispatch is recorded. Metal states no limit on a grid.
    ///
    /// Basis: ours (1,048,576 pieces).
    DispatchPieces {
        /// The threadgroups the dispatch runs, or the workgroups of the runtime's own shape a
        /// kernel that does not observe its threadgroups runs in.
        groups: [u32; 3],
        /// The pieces they are cut into, `u64::MAX` where that passes 64 bits.
        pieces: u64,
        /// The most one call records.
        max: u64,
    },
    /// A mesh draw of an object function over more object threadgroups than one draw launches on
    /// this device: a grid past the device's task limits (`maxTaskWorkGroupCount`,
    /// `maxTaskWorkGroupTotalCount`) runs in pieces of one multi-draw, whose records lie in one
    /// parameter ring chunk, so `max` is those records' count times the threadgroups of a piece.
    /// Metal states no limit on an object grid.
    ///
    /// Basis: ours (a ring chunk is 64 KiB).
    ObjectThreadgroups {
        /// The object threadgroups the draw asked for.
        groups: [u32; 3],
        /// The most one draw launches on this device.
        max: u64,
    },
    /// A grant of no indices, or one past its class's range
    /// ([`Device::grant_indices`](crate::Device::grant_indices), [`IndexClass::range`]). Metal
    /// has no counterpart.
    ///
    /// Basis: ours (the descriptor arrays are 65,536 sampled and 65,536 storage textures, one
    /// index of both a texture's, and 4,000 samplers of each use, and index 0 is nil).
    IndexRange {
        /// The class asked for.
        class: IndexClass,
        /// The first index asked for.
        first: u32,
        /// How many indices.
        count: u32,
    },
    /// A texture whose extent or array layers are past what the device makes of its format,
    /// type, usage and sample count. A cube's layers are six a cube. A texture buffer's width past
    /// the device's texel buffer elements, its extent `[width, 1, 1]` in 1 layer. A Direct3D 11
    /// plane's extent past what the device makes of its image imported from the plane's handle
    /// (`Device::import_d3d11_surface`, on Windows).
    ///
    /// Basis: device (the image format query's `maxExtent` and `maxArrayLayers`, an import's with
    /// its handle type, and `maxTexelBufferElements`).
    TextureSize {
        /// The extent asked for.
        extent: [u32; 3],
        /// The array layers asked for.
        layers: u32,
        /// The device's most.
        max_extent: [u32; 3],
        /// The device's most layers.
        max_layers: u32,
    },
    /// A sampler state whose device samplers would take the device past its
    /// `maxSamplerAllocationCount`, less the sampler arrays' two defaults
    /// ([`Device::new_sampler_state`](crate::Device::new_sampler_state)). Equal create infos share
    /// one sampler, so it bounds distinct samplers, not sampler states.
    ///
    /// Basis: device (the device's `maxSamplerAllocationCount`).
    DeviceSamplers {
        /// The most samplers the device's states hold.
        max: u32,
    },
    /// A sampler state bound with LOD clamps of its own past the variants the runtime holds at
    /// once: each such bind's clamps are a variant of the state, at a variant element of set 1's
    /// sampler arrays, and every one of them is held, by a state or by work not yet retired
    /// ([`ComputeCommandEncoder::set_sampler_state_with_lod_clamps`](crate::ComputeCommandEncoder::set_sampler_state_with_lod_clamps)
    /// and the render encoder's vertex and fragment forms). Nothing is bound.
    ///
    /// Basis: ours (the runtime's 4,000 variant elements).
    LodClampVariants {
        /// The most variants live at once.
        max: u32,
    },
    /// A dispatch or a draw that binds a texture of more than one level to a slot its function
    /// writes or reads at a level other than the constant 0 (MSL `write(color, coord, lod)` at a
    /// level the function computes), or a texture written through its storage alias (the crate's
    /// README, known gaps of textures) to a slot its function writes or reads through
    /// `access::read_write`; or a dispatch or a draw of a function that writes or reads textures at
    /// such a level through a handle (an argument buffer's texture, a resource ID), whose encoder
    /// declares (`useResource:usage:`) or binds a texture of more than one level made for shader
    /// writes: where no free run of set 1's level elements holds the texture's
    /// levels: each such texture holds the shortest run of 1, 2, 4, 8 or 16 elements that holds a
    /// single-level storage view of each of its levels, from its first such bind until it is
    /// released and its work retired, so 4,096 textures of 9 to 15 levels fill them, and 32,760 of
    /// two; or the texture has more than 15 levels, past the 16,384 texels a side every device
    /// answers (`MetalDeviceProperties::max_texture_dimension_2d`). Nothing is recorded.
    ///
    /// Basis: ours (the runtime's 65,536 level elements).
    LevelElements {
        /// The level elements of the device, which every such texture's levels share.
        max: u32,
    },
    /// A copy between two buffers over the same memory whose ranges meet
    /// ([`BlitCommandEncoder::copy_from_buffer_to_buffer`](crate::BlitCommandEncoder::copy_from_buffer_to_buffer)),
    /// or of an indirect command buffer's commands onto commands of its own
    /// ([`BlitCommandEncoder::copy_indirect_command_buffer`](crate::BlitCommandEncoder::copy_indirect_command_buffer)),
    /// that takes more commands than the runtime records for one: it copies in chunks no longer
    /// than the shift between the ranges, as no Vulkan copy reads a byte it writes, so 1 MiB moved
    /// by 4 bytes takes 262,144. Metal copies them.
    ///
    /// Basis: ours (the runtime's 65,536 commands for one copy).
    OverlappingCopy {
        /// The bytes to copy.
        size: u64,
        /// The bytes between the ranges' starts.
        shift: u64,
        /// The most commands of one copy.
        max: u64,
    },
    /// A `VkDeviceMemory` allocation past the device's `maxMemoryAllocationCount` live ones,
    /// refused before the driver is called: each block, each imported block, each texture's own
    /// memory, the staging regions of [`Texture::replace_region`](crate::Texture::replace_region)
    /// and [`Texture::get_bytes`](crate::Texture::get_bytes), the parameter ring's blocks and the
    /// zero source count one while they live ([`Gauges::blocks`](crate::Gauges::blocks)). Vulkan
    /// leaves an allocation past the count undefined, so the runtime counts its own. An idle
    /// allocation of the pool counts too: a block's allocation, or a texture's own, that meets the
    /// count is refused only where the count is still reached once the pool has freed its idle
    /// allocations whose work completed. Metal has no counterpart: its allocations are bounded by
    /// memory alone.
    ///
    /// Basis: device (the device's `maxMemoryAllocationCount`).
    MemoryAllocations {
        /// The most allocations the device holds at once.
        max: u32,
    },
    /// An allocation that would take the bytes the runtime holds in host memory past the
    /// consumer's limit, refused before the driver is called: an allocation of the pool's Shared
    /// memory, or one of Private memory, a block's or a texture's own, on a device with unified
    /// memory ([`Device::has_unified_memory`](crate::Device::has_unified_memory)) or spilling out
    /// of the Private memory type ([`Gauges::host_bytes`](crate::Gauges::host_bytes),
    /// [`DeviceOptions::host_memory_limit`](crate::DeviceOptions::host_memory_limit)). It is
    /// refused only where the limit is still passed once the pool has freed its idle allocations
    /// whose work completed; without unified memory a Private allocation meets it only once its
    /// own type is out of device memory. Metal has no counterpart: its allocations are bounded by memory alone.
    ///
    /// Basis: ours (the consumer's host-memory limit, a contract value it gives the device).
    HostMemory {
        /// The consumer's limit, in bytes.
        limit: u64,
        /// The bytes the runtime held in host memory as the allocation was refused.
        held: u64,
        /// The bytes the allocation would have added.
        len: u64,
    },
    /// A take that no free range fits made an allocation that the consumer's
    /// [`BlockMappings::map`](crate::BlockMappings::map) did not map: the runtime freed it, and
    /// hands out none of its blocks. Metal has no counterpart: its memory has no second mapping.
    ///
    /// Basis: ours (the consumer's hook gave the allocation no place in its own address range).
    AllocationNotMapped {
        /// The class of the allocation.
        class: MemoryClass,
        /// The length of the block the take asked for.
        len: u64,
    },
    /// A take that no free range fits made an allocation whose device address the device placed
    /// off a multiple of 16 ([`Device::take_block`](crate::Device::take_block), and the runtime's
    /// own takes of the pool): the runtime freed it, and hands out none of its blocks. Vulkan
    /// places a buffer's address only at a multiple of the largest of its memory requirements'
    /// alignment and its usages' minimum offset alignments (`vkGetBufferDeviceAddress`), none of
    /// which has a lower bound of 16. A block's buffers take its allocation's address as their
    /// base, and its images are bound at memory offsets beside them, so no offset in the
    /// allocation puts both on their alignment. Metal's counterpart is the memory behind
    /// `newBufferWithLength:options:` and `newHeapWithDescriptor:`, which Metal places itself; its
    /// offset rule for a device buffer (the offset aligned to the data type's size, at most 16)
    /// asks a base at a multiple of 16, which the translator's accesses take. Where Metal answers
    /// a buffer or a heap, a device that places the memory off 16 gets this refusal.
    ///
    /// Basis: device (the address `vkGetBufferDeviceAddress` gives the allocation's buffer).
    AllocationAddress {
        /// The class of the allocation.
        class: MemoryClass,
        /// The device address the device gave the allocation's first byte.
        address: u64,
    },
    /// An import of a handle the device does not take
    /// (`Device::import_dma_buf` and `Device::import_dma_bufs` on Unix,
    /// [`Device::import_host_memory`](crate::Device::import_host_memory), and
    /// `Device::import_d3d11_surface` on Windows): it does not list the handle's extensions
    /// (`VK_KHR_external_memory_fd` and `VK_EXT_external_memory_dma_buf` for a dma-buf,
    /// `VK_EXT_external_memory_host` for host memory, `VK_KHR_external_memory_win32` for a Direct3D
    /// 11 texture), or its buffers do not import the handle
    /// (`vkGetPhysicalDeviceExternalBufferProperties`); for a Direct3D 11 texture, its optimal
    /// images of the plane's formats import the handle with no usage the plane's view format holds,
    /// or not with all of them (`vkGetPhysicalDeviceImageFormatProperties2`). For several dma-bufs,
    /// also where the device does not bind them into one sparse buffer: it lacks `sparseBinding`,
    /// its queue family binds no sparse memory, its sparse buffers import no dma-buf or only
    /// dedicated, or such a buffer does not take every host-visible, host-coherent type a plain one
    /// takes (`Device::dma_buf_granule`, on Unix, is `None`). Metal's counterpart,
    /// `newBufferWithBytesNoCopy:length:options:deallocator:`, takes any page-aligned memory.
    ///
    /// Basis: device (the device's extensions, features, queue family and external buffer
    /// properties).
    NoImport {
        /// The handle asked for.
        handle: ImportHandle,
    },
    /// An import whose handle's memory type query offers no type the import takes, so nothing is
    /// imported: for a dma-buf, the first type the fd's query offers is neither host-visible and
    /// host-coherent with the buffer's memory requirements listing it, nor device-local with a
    /// device-local, host-visible and host-coherent type of its heap offered and listed (the
    /// dma-buf rule, `Device::import_dma_buf`); for several, that holds of one fd, or one fd's
    /// type is not the first fd's, which `listed` then names alone; for
    /// host memory, the pointer's query offers no type that is both and that the requirements
    /// list; for a Direct3D 11 texture, the handle's properties
    /// (`vkGetMemoryWin32HandlePropertiesKHR`) and the plane image's requirements share no type.
    /// Metal's counterpart, `newBufferWithBytesNoCopy:length:options:deallocator:`, takes any
    /// page-aligned memory.
    ///
    /// Basis: device (the handle's memory type query and the buffer's or image's memory
    /// requirements).
    ImportType {
        /// The handle asked for.
        handle: ImportHandle,
        /// The types the handle's query offered, one bit each.
        offered: u32,
        /// The types the buffer's (or plane image's) memory requirements list, one bit each.
        listed: u32,
    },
    /// An import of a dma-buf (`Device::import_dma_buf` and `Device::import_dma_bufs`, on Unix) on
    /// a device whose Shared memory type, the first host-visible, host-cached type a buffer can
    /// use, is not host-coherent, whatever type the fd's query offers: nothing is imported. The
    /// device then lacks a dma-buf import coherent with the host's cached mappings. The consumer
    /// writes the pages through its own cached mapping, which no Vulkan flush reaches, and no
    /// Vulkan query says whether the driver's GPU mapping of a dma-buf from another driver sees the
    /// host's caches, so the Shared type's flag is a proxy and the refusal its safe side: on one
    /// such device (a Meteor Lake GPU under Mesa's Intel driver and the i915 kernel driver) the
    /// kernel driver's source maps such a dma-buf with no cache coherency. A pointer import of the
    /// same pages
    /// ([`Device::import_host_memory`](crate::Device::import_host_memory)) takes a host-coherent
    /// type by its flag. Metal's counterpart,
    /// `newBufferWithBytesNoCopy:length:options:deallocator:`, takes any page-aligned memory.
    ///
    /// Basis: device (the Shared memory type's `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`).
    ImportCoherence {
        /// The handle asked for.
        handle: ImportHandle,
    },
    /// An import of no bytes, or one whose address or length is not a multiple of `alignment`:
    /// for host memory the device's `minImportedHostPointerAlignment`, for several dma-bufs each
    /// one's length against `Device::dma_buf_granule` on Unix (or the
    /// sparse buffer's alignment where the granule is no multiple of it), and for one handle the
    /// alignment of the buffer's memory requirements where their size is past the length. Metal's
    /// counterpart, `newBufferWithBytesNoCopy:length:options:deallocator:`, takes memory of a
    /// whole number of pages at a page's first byte.
    ///
    /// Basis: device (`minImportedHostPointerAlignment` and the buffer's memory requirements).
    ImportAlignment {
        /// The handle asked for.
        handle: ImportHandle,
        /// The length asked for.
        len: u64,
        /// The multiple the device takes.
        alignment: u64,
    },
    /// An import over several dma-bufs (`Device::import_dma_bufs`, on Unix), or a replayed one
    /// (`Device::import_dma_bufs_replayed`), whose sparse buffer would take the device's sparse
    /// address space past its `sparseAddressSpaceSize`, with the sparse buffers still live
    /// (`VUID-vkCreateBuffer-flags-00911`): nothing is imported. Metal's counterpart,
    /// `newBufferWithBytesNoCopy:length:options:deallocator:`, takes any page-aligned memory.
    ///
    /// Basis: device (`sparseAddressSpaceSize`).
    SparseAddressSpace {
        /// The bytes the import's buffer takes.
        len: u64,
        /// The bytes the live sparse buffers take.
        live: u64,
        /// The device's `sparseAddressSpaceSize`.
        max: u64,
    },
    /// An export of a handle the device does not give
    /// ([`Device::new_exported_block`](crate::Device::new_exported_block)): it does not list the
    /// handle's extensions (`VK_KHR_external_memory_fd` for an opaque fd, and with it
    /// `VK_EXT_external_memory_dma_buf` for a dma-buf; `VK_KHR_external_memory_win32` for a
    /// Windows handle), or its buffers do not export the handle
    /// (`vkGetPhysicalDeviceExternalBufferProperties`). Metal has no counterpart.
    ///
    /// Basis: device (the device's extensions and its external buffer properties).
    NoExport {
        /// The handle asked for.
        handle: ExportHandle,
    },
    /// An export of a handle the device gives, but not in the one form an export takes
    /// ([`Device::new_exported_block`](crate::Device::new_exported_block)): a dma-buf on a device
    /// without `VK_EXT_queue_family_foreign`, whose ownership transfers with another driver have
    /// no queue family to name (`VUID-VkBufferMemoryBarrier2-srcQueueFamilyIndex-09099`), or a
    /// buffer exporting the handle whose memory requirements do not list the device's Private
    /// memory type, the one type an export is made in. Metal has no counterpart.
    ///
    /// Basis: device (its extensions and the buffer's memory requirements).
    ExportType {
        /// The handle asked for.
        handle: ExportHandle,
        /// The types the buffer's memory requirements list, one bit each; `None` for a dma-buf on
        /// a device without the foreign queue family, refused before a buffer is made.
        listed: Option<u32>,
    },
    /// A multisample texture of a sample count the device does not make for its format, type and
    /// usage.
    ///
    /// Basis: device (the image format query's `sampleCounts`).
    TextureSamples {
        /// The sample count asked for.
        sample_count: u32,
        /// The counts the device makes, one bit each (`VkSampleCountFlags`).
        counts: u32,
    },
    /// The contents of a multisample texture
    /// ([`Texture::contents_info`](crate::Texture::contents_info)) of a sample count at which the
    /// device does not make the images its samples pass through: of a colour, the unsigned
    /// integer format of the texel's bytes, sampled and as a colour attachment; of a depth or a
    /// stencil, the texture's own format, sampled and as an attachment. Or of a stencil, at any
    /// count, on a driver that copies part of it between two such images
    /// ([`DriverBug::MultisampleStencilCopy`](crate::floor::DriverBug::MultisampleStencilCopy)).
    /// Metal has no counterpart.
    ///
    /// Basis: device (the image format query's `sampleCounts`, and its driver's row in the
    /// driver-bug table).
    TextureContentsSamples {
        /// The texture's sample count.
        sample_count: u32,
        /// The counts the device makes those images of, one bit each (`VkSampleCountFlags`); 0 for
        /// a stencil on a driver of the driver-bug row.
        counts: u32,
    },
    /// A replay of a block's address
    /// ([`Device::take_block_replayed`](crate::Device::take_block_replayed), and
    /// `Device::import_dma_bufs_replayed`, on Unix) on a device that does
    /// not enable `bufferDeviceAddressCaptureReplay`
    /// ([`Device::buffer_device_address_capture_replay`](crate::Device::buffer_device_address_capture_replay)
    /// is false): nothing is made. Metal has no counterpart: Metal takes no buffer at an address.
    ///
    /// Basis: device (its `bufferDeviceAddressCaptureReplay` feature, and its driver's row in the
    /// driver-bug table).
    NoCaptureReplay {
        /// Why the device does not enable it.
        gap: ReplayGap,
    },
    /// A replay of a block's address
    /// ([`Device::take_block_replayed`](crate::Device::take_block_replayed), and
    /// `Device::import_dma_bufs_replayed`, on Unix) whose allocation, or an import's sparse buffer,
    /// the device made at another device address than the capture's: the runtime freed it, and
    /// hands out no block of it. Vulkan's capture-replay addresses are opaque, and a device that
    /// takes them gives the buffer the address it had where it returns success; one that cannot
    /// returns `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS` instead ([`Error::Vulkan`]), or, Mesa's
    /// Intel driver, `VK_ERROR_OUT_OF_DEVICE_MEMORY`. Metal has no counterpart: Metal takes no
    /// buffer at an address.
    ///
    /// Basis: device (the address `vkGetBufferDeviceAddress` gives the replayed allocation's
    /// buffer, or the import's).
    ReplayAddress {
        /// The device address of the capture's allocation.
        wanted: u64,
        /// The device address the device gave the allocation made for it.
        address: u64,
    },
}

/// No Metal counterpart: what a capture was made by that the device asked to replay it is not of
/// ([`Refusal::ReplayIdentity`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayDiffers {
    /// A build of the runtime that reads or makes captures otherwise, or bytes that are no
    /// identity. A build that does both alike is not another, whatever else changed in it.
    Version,
    /// Another physical device: its model, or the `deviceUUID` its driver gives it.
    Device,
    /// Another driver, or another version of it.
    Driver,
}

/// No Metal counterpart: why a block cannot be taken again at its device address
/// ([`Refusal::Unreplayable`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unreplayable {
    /// Its memory is an import's, which Vulkan replays at no address
    /// (`VUID-VkMemoryAllocateInfo-opaqueCaptureAddress-03333`): host memory's, or dma-bufs' on a
    /// device whose `Device::dma_buf_replay_granule` (on Unix) is `None`.
    Imported,
    /// It is a dma-buf's import whose bytes are no multiple of `Device::dma_buf_replay_granule` (on
    /// Unix), so no sparse buffer takes them.
    ImportLength,
    /// It is a dma-buf's import that found the device's sparse address space
    /// (`sparseAddressSpaceSize`) full of the live imports' buffers.
    AddressSpace,
    /// Its memory is shared with another API: an exported block's.
    Exported,
    /// The capture holds no opaque address of the block's memory, or, of an import, of its buffer.
    NoAddress,
}

/// No Metal counterpart: why blocks do not move into another block's dma-buf
/// (`Device::move_blocks`, on Unix; [`Refusal::BlockMove`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockMoveRefused {
    /// A submission of the runtime's has not completed. The same call may go once it has.
    InFlight,
    /// The block to move into is not over one dma-buf (`Device::import_dma_buf`, on Unix).
    Onto,
    /// No block has the number: the last thing that held it is gone, or it was never one of this
    /// device's, or its memory is not dma-bufs' and its handle is gone.
    Gone,
    /// The block's buffer is bound to its memory for good: a block of no dma-buf, or one over a
    /// single dma-buf (`Device::import_dma_buf`, on Unix) whose address no later device gives
    /// again ([`Refusal::Unreplayable`]). A block over several dma-bufs is never refused so.
    NotSparse,
    /// The call names the block twice, or as the block to move into too.
    Repeated,
    /// The offset is no multiple of the granule.
    Offset {
        /// The offset asked for.
        offset: u64,
        /// `Device::dma_buf_granule`.
        granule: u64,
    },
    /// The block's bytes, its padding included, end past the dma-buf's.
    Range {
        /// The offset asked for.
        offset: u64,
        /// The block's dma-bufs' bytes.
        bytes: u64,
        /// The bytes of the dma-buf to move into.
        len: u64,
    },
    /// The two blocks' imports are of different memory types.
    MemoryType,
}

/// No Metal counterpart: why a pipeline state takes no binary function added to it
/// ([`Refusal::AddedFunctions`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddedFunctionsCause {
    /// A function that is not compiled to a binary (`LinkedFunction::precompiled`).
    NotPrecompiled {
        /// Its place among the functions added to its stage.
        index: usize,
    },
    /// A mesh pipeline state, of which plain Metal ends the process at the call.
    MeshState,
    /// A stage the consumer compiled (`StageSource::Compiled`), whose linked functions are fixed.
    /// Metal's stages are functions, so it has no such call.
    CompiledStage,
}

/// No Metal counterpart: why a pipeline state does not get a number
/// ([`Refusal::PipelineStateId`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineStateIdCause {
    /// 0, which no state has, or a number past `i32::MAX`.
    OutOfRange,
    /// A state has it, or it is granted already.
    Taken,
    /// The state has a number: one it was given, or one it took as its ID was asked for or as a
    /// command was given it.
    Numbered,
    /// The state was made without `supportIndirectCommandBuffers`, so its ID is 0.
    Unflagged,
}

/// No Metal counterpart: why a device takes no zeros of another's indirect command buffers again
/// ([`Refusal::IndirectCommandZeros`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZerosRefused {
    /// The device's indirect command buffers have zeros already: one was made, or
    /// [`Device::replay_indirect_command_zeros`](crate::Device::replay_indirect_command_zeros) was
    /// called before.
    Made,
    /// The capture is of no Private block of 64 KiB, as
    /// [`Device::indirect_command_zeros`](crate::Device::indirect_command_zeros)'s is.
    Capture,
}

/// No Metal counterpart: why a device takes no block again at its device address
/// ([`Limit::NoCaptureReplay`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayGap {
    /// The device does not report `bufferDeviceAddressCaptureReplay`.
    Feature,
    /// Its driver is one of [`DriverBug::CaptureReplay`](crate::floor::DriverBug::CaptureReplay).
    DriverBug,
}

impl Error {
    /// Where the belief that this call must be refused comes from, by which a consumer's census
    /// of the refusals its guests meet tells Metal's own refusals from this crate's gaps. Metal has
    /// no counterpart: Metal's `NSError` carries no basis.
    ///
    /// - [`Error::Refused`], [`Error::Limit`] and [`Error::Unsupported`]: the one its variant
    ///   declares.
    /// - [`Error::BelowFloor`] and [`Error::NoDirectDriverLoading`]: [`RefusalBasis::Device`], as
    ///   the device lacks what the floor needs, or the loader the extension that loads drivers.
    /// - [`Error::Translation`]: the translator error's own
    ///   ([`metal2vulkan::error::Error::basis`]), a refusal's from what it needs of the device.
    /// - [`Error::Loader`], [`Error::Vulkan`] and [`Error::Thread`]: `None`, as
    ///   the platform or a Vulkan call failed, which refuses no Metal input.
    /// - [`Error::NoSuchBlock`], [`Error::StageUnfilled`] and [`Error::Quiesced`]: `None`, as the
    ///   consumer's own block, stage or quiesce stops the call, which refuses no Metal input.
    pub fn basis(&self) -> Option<RefusalBasis> {
        match self {
            Error::Refused(refusal) => Some(refusal.basis()),
            Error::Limit(limit) => Some(limit.basis()),
            Error::Unsupported(gap) => Some(gap.basis()),
            Error::BelowFloor(_) | Error::NoDirectDriverLoading => Some(RefusalBasis::Device),
            Error::Translation { error, .. } => error.basis(),
            Error::Loader(_) | Error::Vulkan { .. } | Error::Thread(_) => None,
            Error::NoSuchBlock(_) | Error::StageUnfilled(_) | Error::Quiesced => None,
        }
    }

    /// The translator's `error` ([`Error::Translation`]), naming no function, for `map_err`.
    pub(crate) fn translation(error: metal2vulkan::error::Error) -> Error {
        Error::Translation {
            error,
            functions: Box::default(),
        }
    }

    /// This error, where it is the translator's ([`Error::Translation`]), naming each function of
    /// `stages` by its own name in its library; any other error as it is.
    pub(crate) fn of_stages<'a>(self, stages: impl IntoIterator<Item = &'a StageSource>) -> Error {
        match self {
            Error::Translation { error, .. } => Error::Translation {
                error,
                functions: (stages.into_iter())
                    .filter_map(|stage| match stage {
                        StageSource::Function(function) => Some(function.function.info().name),
                        StageSource::Compiled(_) => None,
                    })
                    .map(str::to_owned)
                    .collect(),
            },
            other => other,
        }
    }

    /// The error of a failed Vulkan `call`, for `map_err`.
    pub(crate) fn vulkan(call: &'static str) -> impl FnOnce(vk::Result) -> Error {
        move |result| Error::Vulkan { call, result }
    }

    /// An allocation's out-of-device-memory error.
    pub(crate) fn out_of_device_memory() -> Error {
        Error::Vulkan {
            call: "vkAllocateMemory",
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    }

    /// Whether it is an allocation's out-of-device-memory error.
    pub(crate) fn is_out_of_device_memory(&self) -> bool {
        matches!(
            self,
            Error::Vulkan {
                result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                ..
            }
        )
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Loader(error) => write!(f, "no Vulkan loader: {error}"),
            Error::NoDirectDriverLoading => f.write_str(
                "the Vulkan loader does not offer VK_LUNARG_direct_driver_loading, so it takes no driver of the consumer's",
            ),
            Error::BelowFloor(below) => write!(f, "{below}"),
            Error::Vulkan { call, result } => write!(f, "{call} failed: {result}"),
            Error::Refused(refusal) => write!(f, "{refusal}"),
            Error::Limit(limit) => write!(f, "{limit}"),
            Error::NoSuchBlock(block) => {
                write!(f, "block {} is not one the consumer holds", block.get())
            }
            Error::Thread(error) => write!(f, "a runtime thread did not start: {error}"),
            Error::Quiesced => f.write_str("the device is quiesced"),
            Error::Translation { error, functions } if functions.is_empty() => {
                write!(f, "the translator made no pipeline: {error}")
            }
            Error::Translation { error, functions } => write!(
                f,
                "the translator made no pipeline of {}: {error}",
                functions.join(", ")
            ),
            Error::Unsupported(gap) => write!(f, "{gap}"),
            Error::StageUnfilled(request) => write!(
                f,
                "a kernel of entry weight {} is past the stage bound, and the cache directory \
                 holds no helper's compile of it",
                request.weight()
            ),
        }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::EmptyBuffer => f.write_str("Metal makes no buffer of length 0"),
            Refusal::BufferTooLong { length, max } => {
                write!(f, "a buffer of {length} bytes is longer than {max}")
            }
            Refusal::BufferPastBlock {
                offset,
                length,
                block_len,
            } => write!(
                f,
                "a buffer of {length} bytes at offset {offset} leaves its block of {block_len} bytes"
            ),
            Refusal::PlacedBlock { block, class } => {
                write!(f, "{block:?} is no {class:?} block of the pool")
            }
            Refusal::PlacedAlignment { offset, align } => {
                write!(f, "offset {offset} is not a multiple of {align}")
            }
            Refusal::IndirectCommandZeros { cause } => write!(
                f,
                "the zeros of indirect command buffers cannot be taken again: {}",
                match cause {
                    ZerosRefused::Made => "the device has its own already",
                    ZerosRefused::Capture => "the capture is another block's",
                }
            ),
            Refusal::HeapBufferPlace {
                offset,
                length,
                heap_len,
            } => write!(
                f,
                "a heap buffer of {length} bytes at offset {offset} leaves its heap of {heap_len} bytes"
            ),
            Refusal::BuffersOnlyBlock { block } => write!(
                f,
                "block {} was taken for buffers alone, and takes no heap",
                block.get()
            ),
            Refusal::ManagedBlockPrivate { block } => write!(
                f,
                "a Managed buffer's bytes are in block {}, which is Private",
                block.get()
            ),
            Refusal::ManagedCopyMissing => write!(
                f,
                "a Managed buffer on a device without unified memory needs a place for its device copy"
            ),
            Refusal::ManagedCopyOnUnified => write!(
                f,
                "a Managed buffer on a device with unified memory keeps no device copy to place"
            ),
            Refusal::ManagedCopyNotPrivate { block } => write!(
                f,
                "a Managed buffer's device copy is placed in block {}, which is not Private",
                block.get()
            ),
            Refusal::ManagedCopyExported { block } => write!(
                f,
                "a Managed buffer's device copy is placed in block {}, which is exported",
                block.get()
            ),
            Refusal::ZeroRangePastBlock {
                offset,
                length,
                block_len,
            } => write!(
                f,
                "a zero fill of {length} bytes at offset {offset} leaves its block of {block_len} bytes"
            ),
            Refusal::NotExported { block } => write!(
                f,
                "another API's access of block {}, which is not exported",
                block.get()
            ),
            Refusal::SurfacePlanes {
                planes,
                pitch_multiple,
                start_multiple,
            } => write!(
                f,
                "a surface of {planes} planes, pitch multiple {pitch_multiple} and start multiple \
                 {start_multiple}"
            ),
            Refusal::SurfaceModifiers { planes, handle } => write!(
                f,
                "DRM format modifiers for a surface of {planes} planes shared as {handle:?}: only \
                 a dma-buf of one plane takes them"
            ),
            Refusal::ZeroRangeShared { block } => write!(
                f,
                "a zero fill of block {}, which is Shared: the host zeroes its bytes",
                block.get()
            ),
            Refusal::ModifiedRange {
                start,
                length,
                buffer_length,
            } => write!(
                f,
                "a changed range of {length} bytes from {start} leaves its buffer of \
                 {buffer_length} bytes"
            ),
            Refusal::Committed => f.write_str("the command buffer is already committed"),
            Refusal::WaitOnOwnThread => f.write_str(
                "this wait, in a handler, is for what comes only once that handler returned",
            ),
            Refusal::OtherDevice => f.write_str("the object is another device's"),
            Refusal::ReplayIdentity { differs } => write!(
                f,
                "the block was captured {}",
                match differs {
                    ReplayDiffers::Version => "by a build whose captures mean something else",
                    ReplayDiffers::Device => "on another physical device",
                    ReplayDiffers::Driver => "on another driver or another version of it",
                }
            ),
            Refusal::ReplayRange {
                offset,
                len,
                alloc_len,
            } => write!(
                f,
                "a block of {len} bytes at {offset} in an allocation of {alloc_len} bytes is no \
                 block of the pool"
            ),
            Refusal::ReplayKind { imported } => f.write_str(match imported {
                true => "the capture is an import's, which the call for imports takes again",
                false => "the capture is a block of the pool's, which the call for blocks takes again",
            }),
            Refusal::ReplayLength { len, captured } => write!(
                f,
                "dma-bufs of {len} bytes together for the capture of an import of {captured} bytes"
            ),
            Refusal::ImportLength {
                handle,
                length,
                len,
                granule,
            } => write!(
                f,
                "an import ({handle:?}) of {len} bytes as a block of {length} bytes: a block takes \
                 all but less than {granule} bytes of its import"
            ),
            Refusal::BlockMove { block, cause } => match cause {
                BlockMoveRefused::InFlight => f.write_str(
                    "blocks move into another's dma-buf only while no submission is in flight",
                ),
                BlockMoveRefused::Onto => write!(
                    f,
                    "{block:?} is not over one dma-buf, so no block moves into it"
                ),
                BlockMoveRefused::Gone => write!(f, "{block:?} does not move: it is gone"),
                BlockMoveRefused::NotSparse => write!(
                    f,
                    "{block:?} does not move: its buffer is bound to its memory for good"
                ),
                BlockMoveRefused::Repeated => {
                    write!(f, "{block:?} is named more than once in a move of blocks")
                }
                BlockMoveRefused::Offset { offset, granule } => write!(
                    f,
                    "{block:?} does not move to the byte {offset} of a dma-buf: no multiple of \
                     {granule}"
                ),
                BlockMoveRefused::Range { offset, bytes, len } => write!(
                    f,
                    "{block:?} does not move to the byte {offset} of a dma-buf: its {bytes} bytes \
                     end past the dma-buf's {len}"
                ),
                BlockMoveRefused::MemoryType => write!(
                    f,
                    "{block:?} does not move: the dma-buf to move into is imported into another \
                     memory type"
                ),
            },
            Refusal::Unreplayable { cause } => write!(
                f,
                "the block cannot be taken again at its device address: {}",
                match cause {
                    Unreplayable::Imported => "its memory is imported",
                    Unreplayable::ImportLength =>
                        "its dma-buf's length is no multiple of the device's replay granule",
                    Unreplayable::AddressSpace =>
                        "its import found the device's sparse address space full",
                    Unreplayable::Exported => "its memory is shared with another API",
                    Unreplayable::NoAddress =>
                        "the capture holds no opaque address of it",
                }
            ),
            Refusal::NoCommandBuffers => {
                f.write_str("a command queue must hold at least one command buffer")
            }
            Refusal::EncoderOpen => f.write_str("an encoder of the command buffer is open"),
            Refusal::NoPipeline => f.write_str("no pipeline state is set"),
            Refusal::CommandRange => f.write_str(
                "the range lies past the indirect command buffer's commands, or the range \
                 buffer's offset is not a multiple of 4 or leaves the buffer",
            ),
            Refusal::CommandKind => f.write_str(
                "a render command or encoder is given an indirect command buffer of dispatches, a \
                 compute one a buffer of draws, a command another kind of draw than its buffer's, a \
                 copy two of different kinds, or commands copied out are read as another kind",
            ),
            Refusal::CommandSlots {
                source: [vertex, fragment],
                destination: [into_vertex, into_fragment],
            } => write!(
                f,
                "commands of {vertex} vertex and {fragment} fragment buffer slots (of dispatches, \
                 kernel buffer slots and threadgroup memory indices) are copied over commands of \
                 {into_vertex} and {into_fragment}, or over ones that hold strides where they do not"
            ),
            Refusal::InheritedPipelineState => f.write_str(
                "a pipeline state is set on a command of an indirect command buffer whose \
                 commands inherit the encoder's",
            ),
            Refusal::CommandAttributeStride => f.write_str(
                "a buffer is bound with a stride on a command of an indirect command \
                 buffer made without support for one",
            ),
            Refusal::CommandStates => f.write_str(
                "commands are copied between an indirect command buffer whose commands inherit \
                 the encoder's pipeline state and one whose commands set their own",
            ),
            Refusal::PatchDraw => f.write_str(
                "patches are drawn with a post-tessellation vertex function's pipeline state, and \
                 only with one",
            ),
            Refusal::MeshDraw => f.write_str(
                "a mesh render pipeline state draws only mesh draws, and a mesh draw takes only \
                 such a state",
            ),
            Refusal::NoTessellationFactorBuffer => {
                f.write_str("a draw of patches needs a tessellation factor buffer")
            }
            Refusal::IndexedPatchDrawWithoutIndexType => f.write_str(
                "an indexed patch draw needs a pipeline state with a control-point index type",
            ),
            Refusal::PatchDrawWithIndexType { index_type } => write!(
                f,
                "a patch draw of a pipeline state with the control-point index type \
                 {index_type:?} needs control-point indices: draw indexed patches"
            ),
            Refusal::PointSizeTopology { class } => write!(
                f,
                "the vertex function writes a point size, which the {class:?} input primitive \
                 topology class does not take"
            ),
            Refusal::BufferIndex { index } => {
                write!(f, "buffer index {index} is past the table's entries")
            }
            Refusal::NoBufferAtIndex { index } => write!(f, "no buffer is bound at index {index}"),
            Refusal::TextureArgumentIndex { index } => {
                write!(f, "texture index {index} is past the 128 entries")
            }
            Refusal::SamplerArgumentIndex { index } => {
                write!(f, "sampler index {index} is past the 16 entries")
            }
            Refusal::FunctionTableIndex { index, count } => {
                write!(f, "function table entry {index} is past its {count} entries")
            }
            Refusal::AddedFunctions { cause } => match cause {
                AddedFunctionsCause::NotPrecompiled { index } => {
                    write!(f, "added function {index} is not compiled to a binary")
                }
                AddedFunctionsCause::MeshState => {
                    write!(f, "a mesh pipeline state takes no additional functions")
                }
                AddedFunctionsCause::CompiledStage => write!(
                    f,
                    "a stage the consumer compiled takes no additional functions"
                ),
            },
            Refusal::SamplerIds { numbered, given } => write!(
                f,
                "{given} sampler indices were given for the {numbered} samplers the state numbers"
            ),
            Refusal::ThreadgroupSize { size, max } => write!(
                f,
                "a threadgroup of {size:?} threads is empty or past the state's {max}"
            ),
            Refusal::ImageblockSize { width, height } => write!(
                f,
                "an imageblock of {width} by {height} is not powers of two of at most 1024 cells"
            ),
            Refusal::IndirectOffset { offset, length } => write!(
                f,
                "indirect arguments at offset {offset} of a {length}-byte buffer are not at a multiple of 4"
            ),
            Refusal::IndirectArgumentsPastEnd {
                offset,
                length,
                needed,
            } => write!(
                f,
                "{needed} bytes of indirect arguments at offset {offset} run past a {length}-byte buffer's end"
            ),
            Refusal::BufferOffsetAlignment {
                index,
                offset,
                alignment,
            } => write!(
                f,
                "the buffer at index {index}, bound at offset {offset}, is not at a multiple of {alignment} bytes, the alignment its function holds it to"
            ),
            Refusal::IndicesGranted { class, index } => {
                write!(f, "{class:?} index {index} is granted already")
            }
            Refusal::IndicesNotGranted { class, index } => {
                write!(f, "{class:?} index {index} is not granted")
            }
            Refusal::PipelineStateId { id, cause } => match cause {
                PipelineStateIdCause::OutOfRange => write!(
                    f,
                    "{id} is no pipeline state's number, which are 1 to {}",
                    i32::MAX
                ),
                PipelineStateIdCause::Taken => {
                    write!(f, "a pipeline state has the number {id}, or it is granted")
                }
                PipelineStateIdCause::Numbered => write!(
                    f,
                    "the pipeline state has a number already, so it does not take {id}"
                ),
                PipelineStateIdCause::Unflagged => write!(
                    f,
                    "a pipeline state made without supportIndirectCommandBuffers does not take the number {id}"
                ),
            },
            Refusal::TextureIndex { index: Some(index) } => write!(
                f,
                "a texture no shader reaches takes no index, and {index} was given"
            ),
            Refusal::TextureIndex { index: None } => f.write_str(
                "a texture shaders read or write, or a colour render target, takes an index, and \
                 none was given",
            ),
            Refusal::TextureWithoutIndex { index } => write!(
                f,
                "the texture bound at texture index {index} is reached through its views alone, \
                 with no index of its own; bind a view of it"
            ),
            Refusal::TextureUsageAtSlot {
                stage,
                index,
                usage,
            } => write!(
                f,
                "the {stage:?} function uses texture slot {index}, whose texture's usage \
                 {usage:?} lacks what its access there asks (ShaderRead to sample, read or query, \
                 ShaderWrite to write)"
            ),
            Refusal::TextureZeroExtent => f.write_str("a texture has a width, height or depth of 0"),
            Refusal::TextureExtentForType => {
                f.write_str("the texture's height or depth is not 1 where its type needs 1")
            }
            Refusal::TextureCubeNotSquare => f.write_str("a cube texture's width and height differ"),
            Refusal::DepthStencilTextureType {
                pixel_format,
                texture_type,
            } => write!(
                f,
                "a texture of the depth or stencil format {pixel_format:?} is of the type \
                 {texture_type:?}, where it takes a 2D or cube type"
            ),
            Refusal::TextureArrayLength { array_length } => write!(
                f,
                "an array length of {array_length} does not suit the texture's type"
            ),
            Refusal::TextureLevelCount { levels, max } => write!(
                f,
                "{levels} mipmap levels are none or past the texture's {max}"
            ),
            Refusal::TextureSampleCount { sample_count } => write!(
                f,
                "a sample count of {sample_count} does not suit the texture's type"
            ),
            Refusal::TextureSwizzleWithWrites => f.write_str(
                "a swizzled texture takes no shader-write usage (nor a texture buffer \
                 render-target usage)",
            ),
            Refusal::ChromaPairs { pixel_format, rule } => write!(
                f,
                "a {pixel_format:?} texture breaks Metal's rule of the format: {rule:?}"
            ),
            Refusal::YCbCrTargetExtent {
                pixel_format,
                width,
                height,
            } => write!(
                f,
                "Metal makes no {pixel_format:?} render target of {width} x {height}: its chroma \
                 is halved on both axes"
            ),
            Refusal::TextureBytesPrivate => {
                f.write_str("the CPU reaches no Private or Memoryless texture")
            }
            Refusal::MemorylessView => f.write_str("a Memoryless texture has no views"),
            Refusal::NotATextureView => {
                f.write_str("the texture to retarget is no view of another texture")
            }
            Refusal::TextureRegion { level, slice } => write!(
                f,
                "the region of level {level}, slice {slice} is not inside the texture"
            ),
            Refusal::TextureBytesLayout {
                bytes_per_row,
                bytes_per_image,
                len,
            } => write!(
                f,
                "rows {bytes_per_row} and images {bytes_per_image} bytes apart in {len} bytes do not hold the region"
            ),
            Refusal::NoTextureContents { cause } => write!(
                f,
                "the texture's contents are not its own to save or restore: {}",
                match cause {
                    TextureContentsCause::View => "it is a view, and they are its parent's",
                    TextureContentsCause::OverBuffer => "its texels are a buffer's bytes",
                    TextureContentsCause::SurfacePlane => {
                        "it is a surface's plane, in memory another API shares"
                    }
                    TextureContentsCause::Drawable => "it is a drawable's",
                    TextureContentsCause::Memoryless => "it is Memoryless and holds none",
                }
            ),
            Refusal::TextureContentsDiffer { differs } => write!(
                f,
                "the contents are of a texture of another {}",
                match differs {
                    TextureContentsDiffers::Form => "version of the runtime's form",
                    TextureContentsDiffers::PixelFormat => "pixel format",
                    TextureContentsDiffers::TextureType => "type",
                    TextureContentsDiffers::Size => "size",
                    TextureContentsDiffers::Levels => "level count",
                    TextureContentsDiffers::Slices => "slice count",
                    TextureContentsDiffers::Samples => "sample count",
                    TextureContentsDiffers::Held => "Vulkan format",
                }
            ),
            Refusal::TextureContentsPiece {
                piece,
                len,
                needs: Some(needs),
            } => write!(
                f,
                "piece {piece} of the texture's contents is {needs} bytes, not {len}"
            ),
            Refusal::TextureContentsPiece {
                piece, needs: None, ..
            } => write!(f, "the texture's contents have no piece {piece}"),
            Refusal::ContentsInFlight { command_buffers } => write!(
                f,
                "{command_buffers} command buffers are in flight, which may write the contents"
            ),
            Refusal::BufferCopyLayout {
                offset,
                bytes_per_row,
                bytes_per_image,
                len,
            } => write!(
                f,
                "a region at {offset} with rows {bytes_per_row} and images {bytes_per_image} bytes apart is no layout Metal takes in a buffer of {len} bytes"
            ),
            Refusal::FillRange { start, end, len } => write!(
                f,
                "a fill of {start}..{end} is empty or past the buffer's {len} bytes"
            ),
            Refusal::TextureViewRange {
                level,
                level_count,
                slice,
                slice_count,
            } => write!(
                f,
                "a view of {level_count} levels from {level} and {slice_count} slices from {slice} is empty or leaves the texture"
            ),
            Refusal::TextureViewSlices {
                texture_type,
                slice_count,
            } => write!(
                f,
                "a {texture_type:?} view of {slice_count} slices, which Metal does not make of that type"
            ),
            Refusal::TextureViewFormat { texture, view } => write!(
                f,
                "a {view:?} view of a {texture:?} texture, which Metal does not view it as with \
                 its usage"
            ),
            Refusal::MipmapFormat { pixel_format } => write!(
                f,
                "mipmaps of a {pixel_format:?} texture, which is not a colour-renderable, \
                 filterable format"
            ),
            Refusal::TextureCopyMismatch {
                source,
                destination,
            } => write!(
                f,
                "a copy from {source:?} to {destination:?} is between two formats or two sample counts, which Metal refuses"
            ),
            Refusal::TextureCopySize {
                source: [sw, sh, sd],
                destination: [dw, dh, dd],
            } => write!(
                f,
                "a copy of whole levels from one of {sw} x {sh} x {sd} texels to one of {dw} x {dh} x {dd} is between two sizes, which Metal refuses"
            ),
            Refusal::AliasingCopy { pixel_format } => write!(
                f,
                "a copy between a heap texture of {pixel_format:?} and a resource over its memory is not a whole level into a whole level of two heap textures, which Metal refuses"
            ),
            Refusal::BufferTextureLayout {
                offset,
                bytes_per_row,
                len,
            } => write!(
                f,
                "a texture at offset {offset}, rows {bytes_per_row} bytes apart, does not lie in whole texels inside a buffer of {len} bytes"
            ),
            Refusal::BufferTextureFormat {
                pixel_format,
                class,
            } => write!(
                f,
                "a texture of {pixel_format:?} over a buffer is of the {class:?} class, which Metal \
                 makes only as a texture of its own"
            ),
            Refusal::TextureBufferAlignment {
                pixel_format,
                offset,
                alignment,
            } => write!(
                f,
                "a texture buffer of {pixel_format:?} at offset {offset} is off the device's texture-buffer alignment of {alignment} bytes"
            ),
            Refusal::TextureNotInPlace { cause } => write!(
                f,
                "a texture over a buffer asked in place would be a counted copy here, for {cause:?}"
            ),
            Refusal::TiledTextureNotShared { storage_mode } => write!(
                f,
                "a tiled texture over a {storage_mode:?} buffer, where Metal makes one only over a \
                 Shared buffer, or a Managed buffer with unified memory"
            ),
            Refusal::TiledTextureSource { cause } => f.write_str(match cause {
                TiledSourceCause::Never => {
                    "the command buffer uses a tiled texture whose bytes were never named \
                     (Texture::set_tiled_source)"
                }
                TiledSourceCause::Bytes => {
                    "the first level's bytes of a tiled texture made with them to come are the \
                     consumer's to reach"
                }
                TiledSourceCause::Modified => {
                    "a tiled texture made with its bytes to come is told of a change by naming \
                     them again (Texture::set_tiled_source)"
                }
                TiledSourceCause::Texture => {
                    "only a tiled texture made with its bytes to come (Device::new_tiled_texture) \
                     takes them named"
                }
            }),
            Refusal::RestoreFenceRefused { reason } => write!(
                f,
                "the caller's restore fence refused the make of a texture in place over host \
                 memory: {reason}"
            ),
            Refusal::TextureBufferNotOverBuffer => f.write_str(
                "a texture buffer is made over a buffer the consumer places (Buffer::new_texture)",
            ),
            Refusal::HeapTexturePlace {
                offset,
                size,
                align,
                heap_len,
            } => write!(
                f,
                "a heap texture of {size} bytes aligned to {align} does not lie at offset {offset} of a heap of {heap_len} bytes"
            ),
            Refusal::DrawableDescriptor => f.write_str(
                "a drawable's texture is a 2D texture of one level of its swapchain's image extent, over images of one layer",
            ),
            Refusal::DrawableFormat {
                pixel_format,
                held,
                swapchain,
            } => write!(
                f,
                "{pixel_format:?} is held in VkFormat {held}, and the swapchain's images are of VkFormat {swapchain}"
            ),
            Refusal::DrawableUsage { missing } => write!(
                f,
                "the swapchain's images lack usage {missing:#x} the drawable's texture takes"
            ),
            Refusal::NotDrawable => f.write_str("the texture is not over a swapchain's image"),
            Refusal::DrawableAcquired => {
                f.write_str("the drawable is acquired and not presented since")
            }
            Refusal::DrawableNotAcquired => f.write_str(
                "the drawable is not acquired since its last present, or a command buffer presents it already",
            ),
            Refusal::DrawableSemaphoreRepeated => f.write_str(
                "the command buffer already uses the semaphore for another drawable's acquire or present",
            ),
            Refusal::BufferCopyRange { offset, size, len } => write!(
                f,
                "a copy of {size} bytes at {offset} leaves a buffer of {len} bytes"
            ),
            Refusal::BufferCopyOverlap {
                source_offset,
                destination_offset,
                size,
            } => write!(
                f,
                "a copy of {size} bytes from {source_offset} to {destination_offset} reads bytes it writes"
            ),
            Refusal::AttachmentUsage {
                pixel_format,
                cause,
            } => write!(
                f,
                "an attachment's texture of {pixel_format:?} was made without RenderTarget usage, and {}",
                match cause {
                    AttachmentUsageCause::DepthStencil => "is of depth or stencil",
                    AttachmentUsageCause::Samples => "is multisample",
                    AttachmentUsageCause::Image => "its image has no attachment usage",
                }
            ),
            Refusal::AttachmentPlace { level, slice } => write!(
                f,
                "an attachment's level {level}, slice {slice} is past its texture's"
            ),
            Refusal::AttachmentFormat { pixel_format } => write!(
                f,
                "an attachment of {pixel_format:?} is not of its kind's formats"
            ),
            Refusal::NoAttachmentPass {
                width,
                height,
                samples,
            } => write!(
                f,
                "a pass with no attachment of {width} by {height} pixels at {samples} samples"
            ),
            Refusal::SamplePositions {
                kind,
                count,
                samples,
            } => {
                let why = match kind {
                    SamplePositionsKind::Unsupported => {
                        "the device answers programmableSamplePositionsSupported no"
                    }
                    SamplePositionsKind::Count => "more positions than samples",
                    SamplePositionsKind::Coordinate => "a coordinate outside [0, 1)",
                    SamplePositionsKind::OneSample => "positions in a pass of one sample",
                };
                write!(
                    f,
                    "{count} sample positions for a pass of {samples} samples: {why}"
                )
            }
            Refusal::DefaultSamplePositions { count } => write!(
                f,
                "default sample positions of {count} samples, a count the device does not render"
            ),
            Refusal::ResolveTexture => {
                write!(f, "a store action resolves an attachment with no resolve texture")
            }
            Refusal::ResolveFormat { pixel_format } => write!(
                f,
                "a color attachment of {pixel_format:?} resolves, which an integer format does not"
            ),
            Refusal::VertexBufferOffset {
                index,
                offset,
                length,
            } => write!(
                f,
                "vertex buffer {index} at offset {offset} lies past its {length} bytes"
            ),
            Refusal::IndexBufferOffset { offset, length } => write!(
                f,
                "indices at offset {offset} of a {length}-byte buffer are misaligned or past its end"
            ),
            Refusal::TessellationFactorOffset { offset } => write!(
                f,
                "tessellation factors at offset {offset} start at an odd byte"
            ),
            Refusal::TessellationFactorStride { stride } => write!(
                f,
                "tessellation factors {stride} bytes apart start at an odd byte"
            ),
            Refusal::PatchIndexBufferOffset { offset } => write!(
                f,
                "patch indices at offset {offset} are not at a multiple of 4"
            ),
            Refusal::ControlPointIndexBufferOffset { offset, index_size } => write!(
                f,
                "control-point indices at offset {offset} are not at a multiple of their \
                 {index_size}-byte size"
            ),
            Refusal::ArgumentPlace { place, alignment } => write!(
                f,
                "arguments at byte {place} of their block are not at a multiple of {alignment}"
            ),
            Refusal::ViewportNotFinite => f.write_str("a viewport field is NaN or infinite"),
            Refusal::StencilAttachment => {
                f.write_str("a draw tests the stencil in a pass without a stencil attachment")
            }
            Refusal::NoVisibilityResultBuffer => {
                f.write_str("a visibility result mode is set in a pass without a visibility result buffer")
            }
            Refusal::VisibilityResultOffset { offset, length } => write!(
                f,
                "a visibility result at offset {offset} of a {length}-byte buffer is misaligned or past its end"
            ),
            Refusal::VisibilityResultOffsetTaken { offset } => write!(
                f,
                "the visibility result offset {offset} is taken a second time in one encoder"
            ),
        }
    }
}

impl fmt::Display for Gap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // The command types stay out of the text, which the conformance ledger's rows record.
            Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::CommandTypes { .. },
            } => f.write_str(
                "indirect command buffers of CommandTypes are not built: no type, or dispatches beside another, which Metal forbids",
            ),
            Gap::IndirectCommandBuffers { kind } => {
                write!(f, "indirect command buffers of {kind:?} are not built")
            }
            Gap::KernelInput { kind } => write!(
                f,
                "the kernel reads an input the compute encoder does not supply yet: {kind:?}"
            ),
            Gap::ImageblockLength => {
                f.write_str("the state's imageblock length is not measured against Metal's")
            }
            Gap::PartialSimdgroups {
                threads_per_threadgroup,
                width,
            } => write!(
                f,
                "a threadgroup of {threads_per_threadgroup:?} is not whole SIMD groups of {width} threads, and the state has no emulated module for it"
            ),
            Gap::PartialThreadgroups {
                threads_per_grid,
                threads_per_threadgroup,
                ..
            } => write!(
                f,
                "a grid of {threads_per_grid:?} threads in threadgroups of {threads_per_threadgroup:?} ends in partial threadgroups, which this kernel's variant does not run"
            ),
            Gap::TextureBufferSwizzle { slot: Some(slot) } => write!(
                f,
                "the function the consumer compiled reads the swizzled texture buffer at texture slot {slot} and applies no swizzle"
            ),
            Gap::TextureBufferSwizzle { slot: None } => write!(
                f,
                "the function the consumer compiled may read a texture buffer through a handle while a swizzled one lives, and applies no swizzle"
            ),
            // The cause stays out of the text, which the conformance ledger's rows record.
            Gap::TextureFormat { pixel_format, .. } => write!(
                f,
                "no texture of {pixel_format:?} is made on this device for the usage"
            ),
            Gap::ChromaPairsUse { cause } => {
                write!(f, "a 4:2:2 texture's {cause:?} is not built")
            }
            Gap::TwoPlaneUse { cause } => {
                write!(f, "a two-plane texture's {cause:?} is not built")
            }
            Gap::YCbCrPlanes {
                pixel_format,
                cause,
            } => write!(
                f,
                "a {pixel_format:?} texture held as its planes: its {cause:?} is not built"
            ),
            Gap::MipmapFilter {
                pixel_format,
                usage,
                texture_type,
                size: [width, height, depth],
                levels,
            } => write!(
                f,
                "mipmaps of a {pixel_format:?} texture, whose image this device's blits do not \
                 filter ({texture_type:?}, {width}x{height}x{depth}, {levels} levels, usage {:#x})",
                usage.as_raw()
            ),
            Gap::TextureBytes {
                pixel_format,
                cause,
            } => write!(
                f,
                "bytes are not copied to or from this texture of {pixel_format:?}, for {cause:?}"
            ),
            Gap::TextureCopy {
                source,
                destination,
            } => write!(
                f,
                "this copy from a texture of {source:?} to one of {destination:?} is not built"
            ),
            Gap::TextureOverBuffer { pixel_format } => write!(
                f,
                "this texture of {pixel_format:?} over a buffer is not held in place on this device"
            ),
            Gap::HeapTexture { pixel_format } => write!(
                f,
                "a heap texture of {pixel_format:?} is not placed in this heap on this device"
            ),
            Gap::SurfaceUsage {
                pixel_format,
                missing,
            } => write!(
                f,
                "a surface plane of {pixel_format:?} in place lacks image usage {missing:#x} on \
                 this device"
            ),
            Gap::SwizzledReadWrite { slot } => write!(
                f,
                "a read_write texture slot {slot} bound to a swizzled texture is not built for a \
                 function the runtime does not lower"
            ),
            Gap::OpenClLineTexture { slot } => write!(
                f,
                "an OpenCL-mode kernel's texture slot {slot} bound to a 1D texture, which Apple's \
                 OpenCL never binds, is not built"
            ),
            Gap::StorageElement {
                slot,
                case: StorageElementCase::LowerLevelWords,
                ..
            } => {
                f.write_str("the update of a texture view's `ulong` texels by a texture atomic")?;
                if let Some(slot) = slot {
                    write!(f, " at texture slot {slot}")?;
                }
                f.write_str(
                    " is not built where the view starts at a level other than its texture's \
                     first: this driver updates the first level in its place \
                     (DriverBug::WordAtomicLevels)",
                )
            }
            Gap::StorageElement {
                slot: Some(slot),
                pixel_format,
                ..
            } => write!(
                f,
                "texture slot {slot}, which a function writes or reads as storage, bound to a \
                 {pixel_format:?} texture with no storage element on this device, or one it \
                 cannot read without a format, is not built"
            ),
            Gap::StorageElement {
                slot: None,
                pixel_format,
                ..
            } => write!(
                f,
                "a kernel or a draw's function that may write or read as storage a texture \
                 beyond its slots, where useResource declared a write of a {pixel_format:?} \
                 texture with no storage element on this device, is not built"
            ),
            Gap::BicubicTexels { slot, pixel_format } => write!(
                f,
                "texture slot {slot}, which a function samples through a bicubic filter, bound to \
                 a {pixel_format:?} texture, whose bicubic sample is not built"
            ),
            Gap::RenderPipeline { kind } => {
                write!(f, "a render pipeline state with {kind:?} is not built")
            }
            Gap::TextureView {
                kind: TextureViewKind::CubeOfArray,
            } => f.write_str(
                "a cube view of a 2D array whose image is not cube-compatible is not built: Vulkan views an image as a cube only where the image was made cube-compatible, which a non-square array's, or one whose format the device does not make so, is not",
            ),
            Gap::TextureView {
                kind: TextureViewKind::SecondPlane,
            } => f.write_str(
                "a texture view shaders read or a pass renders involving RGB10A8_2P_XR10 needs the texture's own format and both planes",
            ),
            Gap::TextureView {
                kind: TextureViewKind::TextureBuffer,
            } => f.write_str(
                "a view of a texture buffer as another texture type is not built: its texels are read through a buffer view",
            ),
            Gap::TextureView { kind } => write!(f, "a texture view that changes {kind:?} is not built"),
            Gap::RenderPass {
                kind: RenderPassKind::ResolveFilter,
            } => f.write_str(
                "a render pass with ResolveFilter is not made: this device's resolve modes offer no such depth or stencil resolve",
            ),
            Gap::RenderPass { kind } => write!(f, "a render pass with {kind:?} is not built"),
            Gap::Draw { kind } => write!(f, "a draw with {kind:?} is not built"),
            Gap::StageSize { weight, cause } => {
                write!(f, "a stage of entry weight {weight} past the stage bound is not made: ")?;
                match cause {
                    StageGap::Breach(breach) => write!(f, "its helper's compile met {breach:?}"),
                    StageGap::NoCacheDirectory => f.write_str("the device has no cache directory"),
                    StageGap::NoPipelineCache => {
                        f.write_str("the device's driver keeps no pipeline cache data")
                    }
                    StageGap::RenderStage => f.write_str("no helper compiles a render stage"),
                }
            }
        }
    }
}

impl fmt::Display for Limit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Limit::BlockLen { len, max } => write!(
                f,
                "a block of {len} bytes is past the device's largest, {max} bytes"
            ),
            Limit::ThreadgroupMemory { length, max, .. } => write!(
                f,
                "{length} bytes of threadgroup memory are past the device's {max}"
            ),
            Limit::ThreadgroupThreads { size, max } => write!(
                f,
                "a threadgroup of {size:?} threads is within Metal's limit for the kernel and past \
                 this device's {max}"
            ),
            Limit::MeshThreadgroupThreads {
                stage,
                size,
                max,
                limit,
                device,
            } => write!(
                f,
                "a mesh draw's {stage:?} threadgroup of {size:?} threads is within Metal's limit \
                 and past this device's {max}, which its {} of {device} holds",
                limit.vulkan_name(*stage)
            ),
            Limit::MeshOutputLayers { layers, max } => write!(
                f,
                "a mesh function that chooses its layer draws in a pass of {layers} layers, past \
                 this device's maxMeshOutputLayers of {max}"
            ),
            Limit::DispatchPieces {
                groups,
                pieces,
                max,
            } => write!(
                f,
                "a dispatch of {groups:?} threadgroups is cut into {pieces} on this device, past \
                 the {max} one call records"
            ),
            Limit::ObjectThreadgroups { groups, max } => write!(
                f,
                "a mesh draw of {groups:?} object threadgroups is past the {max} one draw \
                 launches on this device"
            ),
            Limit::IndexRange {
                class,
                first,
                count,
            } => write!(
                f,
                "{count} {class:?} indices from {first} are none or leave the class's range"
            ),
            Limit::TextureSize {
                extent,
                layers,
                max_extent,
                max_layers,
            } => write!(
                f,
                "a texture of {extent:?} in {layers} layers is past the device's {max_extent:?} in {max_layers}"
            ),
            Limit::DeviceSamplers { max } => {
                write!(f, "the device holds {max} samplers for sampler states already")
            }
            Limit::LodClampVariants { max } => write!(
                f,
                "{max} sampler states bound with LOD clamps of their own are live already"
            ),
            Limit::LevelElements { max } => write!(
                f,
                "no free run of the {max} level elements holds the texture's levels"
            ),
            Limit::OverlappingCopy { size, shift, max } => write!(
                f,
                "a copy of {size} bytes to {shift} bytes on in the same memory takes more than the \
                 {max} commands of one copy"
            ),
            Limit::MemoryAllocations { max } => {
                write!(f, "the device holds {max} memory allocations already")
            }
            Limit::HostMemory { limit, held, len } => write!(
                f,
                "the runtime holds {held} bytes of host memory, and {len} more would pass the \
                 consumer's limit of {limit}"
            ),
            Limit::AllocationNotMapped { class, len } => write!(
                f,
                "the consumer did not map the {class:?} allocation made for a block of {len} bytes"
            ),
            Limit::AllocationAddress { class, address } => write!(
                f,
                "the device placed the {class:?} allocation made for a block at {address:#x}, \
                 off a multiple of 16"
            ),
            Limit::NoImport { handle } => write!(f, "the device imports no {handle:?}"),
            Limit::ImportType {
                handle,
                offered,
                listed,
            } => write!(
                f,
                "the {handle:?}'s query offers types {offered:#x}, and no host-visible, \
                 host-coherent type the import takes of the buffer's {listed:#x}"
            ),
            Limit::ImportCoherence { handle } => write!(
                f,
                "the device has no {handle:?} import coherent with the host's cached mappings: \
                 its host-cached memory is not host-coherent"
            ),
            Limit::ImportAlignment {
                handle,
                len,
                alignment,
            } => write!(
                f,
                "an import of {len} bytes of {handle:?} at no multiple of {alignment} bytes"
            ),
            Limit::SparseAddressSpace { len, live, max } => write!(
                f,
                "a sparse buffer of {len} bytes beside {live} bytes of live ones, past the \
                 device's sparse address space of {max}"
            ),
            Limit::NoExport { handle } => write!(f, "the device exports no {handle:?}"),
            Limit::ExportType {
                handle,
                listed: None,
            } => write!(
                f,
                "the device has no foreign queue family for a {handle:?}'s ownership transfers"
            ),
            Limit::ExportType {
                handle,
                listed: Some(listed),
            } => write!(
                f,
                "a buffer of {handle:?} lists types {listed:#x}, not the type its memory is in"
            ),
            Limit::TextureSamples {
                sample_count,
                counts,
            } => write!(
                f,
                "a sample count of {sample_count} is not among the device's ({counts:#x})"
            ),
            Limit::TextureContentsSamples {
                sample_count,
                counts,
            } => write!(
                f,
                "the device moves no contents of {sample_count} samples (its counts are {counts:#x})"
            ),
            Limit::NoCaptureReplay { gap } => f.write_str(match gap {
                ReplayGap::Feature => {
                    "the device does not report bufferDeviceAddressCaptureReplay, which a replay \
                     needs"
                }
                ReplayGap::DriverBug => {
                    "memory made for a replay reads wrong on this version of the device's driver \
                     (DriverBug::CaptureReplay)"
                }
            }),
            Limit::ReplayAddress { wanted, address } => write!(
                f,
                "the device made the replayed allocation at {address:#x}, not at {wanted:#x}"
            ),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Loader(error) => Some(error),
            Error::BelowFloor(below) => Some(below),
            Error::Vulkan { result, .. } => Some(result),
            Error::Thread(error) => Some(error),
            Error::Translation { error, .. } => Some(error),
            Error::NoDirectDriverLoading
            | Error::Refused(_)
            | Error::Limit(_)
            | Error::NoSuchBlock(_)
            | Error::Quiesced
            | Error::Unsupported(_)
            | Error::StageUnfilled(_) => None,
        }
    }
}

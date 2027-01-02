//! Buffers: views of a range of a block, with no Vulkan object of their own; a Managed buffer's
//! device copy, where the device has one, is a range of a Private block the consumer placed it in.

use crate::alias::Placement;
use crate::capture::Modified;
use crate::command::CommandBuffer;
use crate::counters::{Gauge, Metric, Part};
use crate::device::{Core, Device};
use crate::error::{Error, Refusal};
use crate::hazard::HeapId;
use crate::memory::{Block, BlockId, Mapping, Memory, MemoryClass};
use crate::over::{ManagedOvers, Span};
use crate::submit::Held;
use crate::texture::{HeapRange, SizeAndAlign};
use ash::vk;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

/// The longest buffer [`Device::new_buffer`] makes: 2 GiB. A shader reaches a buffer argument's
/// bytes by 32-bit offsets from its bind address, which the translator may read as signed, 2 GiB
/// either side of it; a byte of a longer buffer could lie where no access reaches it. Metal
/// answers nil past a device's `maxBufferLength`; the consumer states one no larger than this.
pub const MAX_BUFFER_LENGTH: u64 = 1 << 31;

/// The longest Managed buffer whose copy-in may take it whole in place of the ranges named
/// ([`Buffer::did_modify_range`]): 64 KiB.
pub const WHOLE_COPY_IN: u64 = 1 << 16;

/// What a buffer's offset in a heap is a multiple of ([`Device::heap_buffer_size_and_align`]):
/// 256 bytes on every device, Metal's answer (an Apple M3 Max, macOS 27.0.1, the conformance
/// recording `device-heap-buffer-sizes`).
///
/// The runtime takes a buffer at any byte of a block ([`Device::new_buffer`]); what it asks of
/// a buffer's place is per use, and every such rule holds for a buffer that starts at a multiple
/// of 256 of its block, whose own first byte lies at a multiple of 64 KiB of its allocation: a
/// bound argument's alignment, at most 16
/// ([`Refusal::BufferOffsetAlignment`]), indirect arguments at a multiple of 4 and indices at a
/// multiple of their size ([`Refusal::ArgumentPlace`]), a fill's 4-byte words and a copy's texel
/// block. It is also no less than any device may ask of a buffer's offset: Vulkan bounds
/// `minUniformBufferOffsetAlignment`, `minStorageBufferOffsetAlignment` and
/// `minTexelBufferOffsetAlignment` at 256. So it is a constant, not a device query: an answer
/// that moved with the host would buy nothing. A placement rule added later changes it here.
/// A kernel's bound buffer is described from its first byte rounded down to the device's buffer
/// base alignment (`DeviceProfile::buffer_base_alignment`, at most 256), so a buffer placed at a
/// multiple of 256 is bound from its own first byte, and its descriptor reaches no byte before
/// it (`encoder::view`).
const HEAP_BUFFER_ALIGNMENT: u64 = 256;

/// [`Device::heap_buffer_size_and_align`]'s answer for `length` bytes, which is the answer for
/// every object placed as a buffer is ([`Core::object_place`]).
pub(crate) fn heap_buffer_size_and_align(length: u64) -> SizeAndAlign {
    SizeAndAlign {
        size: length,
        align: HEAP_BUFFER_ALIGNMENT,
    }
}

/// `MTLBuffer`: `length` bytes at `offset` in a block the consumer took, with no `VkBuffer` or
/// memory of its own. Shaders reach it by its device address.
///
/// A cheap handle: clones share one buffer. A handle holds the buffer and the device; the buffer
/// holds its block, so a released block stays alive until its last buffer is gone. What a command
/// buffer keeps of it is the buffer alone, which holds no handle of the device.
#[derive(Clone)]
pub struct Buffer {
    inner: Arc<BufferInner>,
    device: Device,
}

/// The buffer itself: what a handle, a command buffer that uses it and a texture over it hold.
pub(crate) struct BufferInner {
    /// The list that keeps it (`crate::kept`).
    kept_by: crate::kept::KeptBy,
    core: Arc<Core>,
    /// Its resource id, for the hazard sets.
    id: u32,
    /// Whether a dispatch's use of it has nothing to look up: a dispatch used it and lies over no
    /// older one ([`BufferObject::older`]).
    alone: AtomicBool,
    /// Of one in no heap, from a dispatch's first use of it: the ids of the buffers and heaps over
    /// any of its bytes that a dispatch had used
    /// ([`Ids::first_use`](crate::hazard::Ids::first_use)). One in a heap takes the heap's.
    older: OnceLock<Box<[u32]>>,
    /// The heap the consumer placed it in ([`Device::new_heap_buffer`]), whose id its uses take in
    /// the hazard sets.
    heap: Option<Arc<HeapId>>,
    /// Its bytes in its heap, which the placements whose bytes meet them link (`crate::alias`).
    place: Option<Arc<Placement>>,
    /// The block the consumer placed it in: of a Managed buffer, the block of its bytes.
    block: Arc<Block>,
    offset: u64,
    length: u64,
    /// The address of the first byte shaders reach ([`Buffer::gpu_address`]): a draw or a dispatch
    /// reads it for each slot, and it is the block's and its memory's for the buffer's life.
    address: u64,
    contents: Option<Mapping>,
    /// A Managed buffer's device copy, on a device whose Shared memory is not device-local.
    copy: Option<Arc<DeviceCopy>>,
    /// Whether it is a Managed buffer ([`Device::new_managed_buffer`]), with a device copy or,
    /// with unified memory, none: the storage mode a texture over it reports.
    managed: bool,
    /// Its textures over it in images of their own, as a Managed buffer with a device copy keeps
    /// them (`crate::over::ManagedOvers`), from the first that asks; a capture of its ranges holds
    /// them too.
    overs: OnceLock<Arc<ManagedOvers>>,
}

/// A Managed buffer's device copy: `len` bytes at `offset` in a Private block the consumer placed
/// it in, which shaders reach. The buffer, each command buffer that uses it and each upload that
/// copies into it hold it, and so the block. Where the block spilled to another memory type than
/// the Private one, its bytes count in
/// [`Gauges::managed_spilled_bytes`](crate::Gauges::managed_spilled_bytes) while it lives.
pub(crate) struct DeviceCopy {
    core: Arc<Core>,
    block: Arc<Block>,
    offset: u64,
    len: u64,
    /// Whether a command recorded so far may write it ([`written`](Self::written)), or did before
    /// it was made again ([`Device::restore_managed_buffer`]): it may then
    /// hold bytes the consumer's block does not. Set once, for the buffer's life.
    written: AtomicBool,
}

impl DeviceCopy {
    /// A command recorded may write the copy, or one about to commit may through an address: from
    /// here on a copy-in takes the ranges named alone ([`BufferInner::whole`]). Relaxed: the
    /// commit that lets the command run takes the work lock after it, and so does each later
    /// commit's capture, which reads it.
    pub(crate) fn note_written(&self) {
        self.written.store(true, Ordering::Relaxed);
    }

    /// Whether [`note_written`](Self::note_written) was called.
    fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// The `VkBuffer` commands reach the copy's byte `offset` through, and that byte's offset in
    /// it ([`Memory::range`]).
    pub(crate) fn range(&self, offset: u64) -> (vk::Buffer, u64) {
        self.block.memory.range(self.offset + offset)
    }

    /// The address of the copy's block, which no other block has while the copy lives.
    pub(crate) fn block_address(&self) -> usize {
        Arc::as_ptr(&self.block) as usize
    }

    /// The copy block's memory.
    pub(crate) fn memory(&self) -> &Memory {
        &self.block.memory
    }

    /// The copy's offset in its block.
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }
}

impl Drop for DeviceCopy {
    fn drop(&mut self) {
        if self.block.memory.spilled() {
            (self.core.counters).fall_by(Gauge::ManagedSpilledBytes, self.len);
        }
    }
}

impl BufferInner {
    /// Records into `command` the copy of the bytes `[start, start + length)` of its device copy
    /// into the consumer's; nothing where it has none.
    ///
    /// # Safety
    ///
    /// `command` is a command buffer of `device`, recording outside any render pass, behind a
    /// barrier that orders what wrote the device copy, and what records it keeps the buffer until
    /// it retires.
    pub(crate) unsafe fn copy_back(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        start: u64,
        length: u64,
    ) {
        let Some(copy) = &self.copy else {
            return;
        };
        let ((from, src_offset), (to, dst_offset)) = (
            copy.range(start),
            self.block.memory.range(self.offset + start),
        );
        let region = vk::BufferCopy {
            src_offset,
            dst_offset,
            size: length,
        };
        // SAFETY: the caller's contract; the copy's place and the buffer's range of its block are
        // each `length` bytes, and do not overlap.
        unsafe { device.cmd_copy_buffer(command, from, to, &[region]) };
    }

    /// Whether a copy-in may take the whole buffer in place of the ranges named of it
    /// ([`Buffer::did_modify_range`]): it has a device copy no command recorded may write, which
    /// no texture over it in an image of its own follows, and is at most [`WHOLE_COPY_IN`] bytes.
    fn whole(&self) -> bool {
        self.length <= WHOLE_COPY_IN
            && !self.has_overs()
            && (self.copy.as_ref()).is_some_and(|copy| !copy.written())
    }

    /// Names `start..end` to the device copy, those bytes alone.
    pub(crate) fn modify_only(self: &Arc<Self>, start: u64, end: u64) -> Result<(), Error> {
        let range = ModifiedRange {
            buffer: self,
            named: (start, end),
            whole: false,
        };
        range.did_modify()
    }

    /// Names `height` rows of `row` bytes to the device copy, `pitch` apart from `start`, that a
    /// texture over the buffer took from the CPU. A command that may have written the device copy
    /// may have written what lies between the rows, so each is then named alone; before the first
    /// one the block's bytes there are the device copy's, or the program's own newer ones, and one
    /// range from the first row to the last is one copy.
    pub(crate) fn modify_rows(
        self: &Arc<Self>,
        start: u64,
        row: u64,
        pitch: u64,
        height: u64,
    ) -> Result<(), Error> {
        let Some(copy) = &self.copy else {
            return Ok(());
        };
        if !copy.written() {
            return self.modify_only(start, start + (height - 1) * pitch + row);
        }
        for start in (0..height).map(|y| start + y * pitch) {
            self.modify_only(start, start + row)?;
        }
        Ok(())
    }

    /// The heap it was placed in ([`Device::new_heap_buffer`]), whose id its uses take in the
    /// hazard sets.
    pub(crate) fn heap(&self) -> Option<&Arc<HeapId>> {
        self.heap.as_ref()
    }

    /// Its bytes' placement in its heap, where it was placed in one (`crate::alias`).
    pub(crate) fn placement(&self) -> Option<&Arc<Placement>> {
        self.place.as_ref()
    }

    /// A capture's take of `ranges` of the buffer ([`crate::capture::Changes::take`]), holding its
    /// blocks from here: the whole buffer in their place where `whole`, which a call that named
    /// one of them answered, and the buffer still takes it ([`BufferInner::whole`]). None where it
    /// has no device copy.
    pub(crate) fn modified(
        self: &Arc<Self>,
        ranges: Vec<(u64, u64)>,
        whole: bool,
    ) -> Option<Modified> {
        let copy = self.copy.as_ref()?;
        let (ranges, named) = match whole && self.whole() {
            true => (vec![(0, self.length)], Some(ranges)),
            false => (ranges, None),
        };
        Some(Modified {
            buffer: Arc::downgrade(self),
            copy: Arc::clone(copy),
            cpu: Arc::clone(&self.block),
            offset: self.offset,
            overs: Arc::clone(self.overs()),
            ranges,
            named,
        })
    }
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        let core = &self.core;
        if self.older.get().is_some() {
            let (block, start) = self.reached();
            core.ids.last_use(self.id, block, start);
        }
        core.ids.give_back(self.id);
        core.counters.fall(Gauge::Buffers);
        let gauge = self.block.memory.class.buffer_gauge();
        core.counters.fall_by(gauge, self.length);
    }
}

impl Device {
    /// `heapBufferSizeAndAlignWithLength:options:`: the bytes and alignment a buffer of `length`
    /// bytes takes in a heap, `length` itself at a multiple of 256, whatever the options (Metal's
    /// raw `MTLResourceOptions`, which the answer does not read). It is Metal's answer: an Apple
    /// M3 Max under macOS 27.0.1 answers the length unrounded and 256 for lengths from 1 to
    /// 1,048,576 and the default, Private, Managed, write-combined and untracked options (the
    /// conformance recording `device-heap-buffer-sizes`). What differs: nothing, but that it is
    /// the same on every device, where Metal's answer is its GPU's. The alignment is the runtime's
    /// placement rule: every rule a use of a buffer has (an argument's alignment, indirect
    /// arguments' and indices' places, a fill's words, a copy's texel blocks) holds for a buffer
    /// that starts at a multiple of 256 of its block, and Vulkan bounds every buffer offset
    /// alignment a device may ask at 256. So a buffer the consumer places by these answers
    /// ([`Device::new_buffer`]) meets every use the runtime makes of it. No Vulkan call is made.
    pub fn heap_buffer_size_and_align(&self, length: u64, _options: u64) -> SizeAndAlign {
        heap_buffer_size_and_align(length)
    }

    /// `newBufferWithLength:options:offset:` of a placement heap, over a block the consumer
    /// holds. The consumer chooses the range; it reuses a range only once the work that named the
    /// buffer there before has completed, as Metal frees a buffer's memory only then.
    ///
    /// A block's bytes are undefined ([`Device::take_block`]). `zero_from` zeroes the buffer's
    /// bytes from that offset in it to its end: `Some(0)` all of them, as
    /// `newBufferWithLength:options:` zeroes a new buffer in Metal, and `None` none, for a buffer
    /// placed in a heap, whose memory Metal does not zero, or one whose bytes the consumer writes
    /// itself. An offset at or past the length zeroes nothing. In a block the runtime maps (Shared,
    /// or host memory imported by its address) the bytes are zeroed through the mapping, before the
    /// call returns; in a Private one by a GPU fill in the upload of the next commit, which is
    /// submitted ahead of every command buffer committed after this call, the last upload of its
    /// submission ending with a barrier that orders the fill before every later command (a copy
    /// into the buffer among them), and which holds the block until it completes. In an imported
    /// dma-buf, whose pages the consumer maps and the runtime does not, no bytes are zeroed and the
    /// call is refused ([`Refusal::ZeroRangeShared`]): the consumer writes the zeros, as a fill of
    /// the next commit's would run over what its CPU wrote after the call. The bytes zeroed are
    /// counted in [`Metrics::bytes_zeroed`](crate::Metrics::bytes_zeroed).
    ///
    /// Err: [`Refusal::EmptyBuffer`] for a length of 0, [`Refusal::BufferTooLong`] for a length
    /// past [`MAX_BUFFER_LENGTH`] and [`Refusal::BufferPastBlock`] for a range that leaves the
    /// block, where Metal answers nil; [`Error::NoSuchBlock`] for a block the
    /// consumer does not hold; for a buffer zeroed by a GPU fill, [`Error::Quiesced`], and
    /// [`Error::Vulkan`] where the upload's command buffer cannot be made, or what making the zero
    /// source returns where a fill copies from it and the block-maker thread made none.
    pub fn new_buffer(
        &self,
        block: BlockId,
        offset: u64,
        length: u64,
        zero_from: Option<u64>,
    ) -> Result<Buffer, Error> {
        self.placed_buffer(block, offset, length, zero_from, None)
    }

    /// `MTLHeap`'s `newBufferWithLength:options:offset:`: a buffer of `length` bytes at `offset`
    /// in `heap`, where the consumer's own placement put it
    /// ([`Device::heap_buffer_size_and_align`]), made as [`Device::new_buffer`] makes one at the
    /// heap's offset plus `offset` in its block, with none of its bytes zeroed: Metal does not zero
    /// a heap's memory. Its uses take the heap's id in the compute encoders' hazard sets, as the
    /// uses of a texture placed in the heap do ([`Device::new_heap_texture`]): Metal tracks a
    /// heap's resources as one, so within a command buffer a write through any of them orders
    /// every later use of any other, whatever bytes each reaches. The heap is the one at its
    /// offset in its block; its id lives while a resource placed in it does.
    ///
    /// Err: [`Refusal::HeapBufferPlace`] for a range that leaves the heap; as
    /// [`Device::new_buffer`] otherwise.
    pub fn new_heap_buffer(
        &self,
        heap: HeapRange,
        offset: u64,
        length: u64,
    ) -> Result<Buffer, Error> {
        if offset.checked_add(length).is_none_or(|end| end > heap.len) {
            return Err(Error::Refused(Refusal::HeapBufferPlace {
                offset,
                length,
                heap_len: heap.len,
            }));
        }
        let id = (self.core().heap_ids).of(self.core(), &heap);
        let at = heap.offset.saturating_add(offset);
        self.placed_buffer(heap.block, at, length, None, Some(id))
    }

    /// [`Device::new_buffer`], the buffer taking `heap`'s id in the hazard sets where it has one.
    fn placed_buffer(
        &self,
        block: BlockId,
        offset: u64,
        length: u64,
        zero_from: Option<u64>,
        heap: Option<Arc<HeapId>>,
    ) -> Result<Buffer, Error> {
        check_length(length)?;
        let block = self.core().placed(block, offset, length)?;
        if heap.is_some() {
            block.memory.check_heap()?;
        }
        let end = offset + length;
        let contents = contents_at(&block, offset);
        if let Some(from) = zero_from.filter(|&from| from < length) {
            // Shared and not mapped here: a dma-buf's import, whose pages the consumer's CPU
            // writes from the call on.
            if contents.is_none() && block.memory.class == MemoryClass::Shared {
                return Err(Error::Refused(Refusal::ZeroRangeShared {
                    block: block.memory.id,
                }));
            }
            match contents {
                Some(contents) => {
                    let started = crate::host_time();
                    // SAFETY: `from..length` lies in the new buffer, whose range is in the block.
                    unsafe {
                        (contents.get().as_ptr())
                            .add(from as usize)
                            .write_bytes(0, (length - from) as usize)
                    };
                    let nanos = crate::host_time() - started;
                    (self.core().counters).timed(Part::ZeroWrite, length - from, nanos, false);
                    if block.memory.len > MemoryClass::Shared.block_len() {
                        let part = Part::LongTakeZeroWrite;
                        (self.core().counters).timed(part, length - from, nanos, false);
                    }
                }
                None => (self.core().work).zero(self.core(), &block, offset + from, end)?,
            }
            (self.core().counters).count_by(Metric::BytesZeroed, length - from);
        }
        Ok(self.buffer(block, offset, length, contents, None, heap))
    }

    /// `newBufferWithLength:options:`, `newBufferWithBytes:length:options:` and
    /// `newBufferWithBytesNoCopy:length:options:deallocator:` with
    /// `MTLResourceStorageModeManaged`: `length` bytes at `bytes` (a Shared block the consumer
    /// holds and the offset in it) are the consumer's bytes, which [`Buffer::contents`] answers
    /// where the runtime maps the block (a block it took from the pool), and `None` where it does
    /// not (an imported block, whose pages the consumer reaches through its own mapping, as for
    /// [`Device::new_buffer`]). Which form the buffer takes is the device's memory-type query's
    /// answer:
    ///
    /// - where Vulkan's device type is integrated or CPU ([`Device::has_unified_memory`]), the
    ///   buffer is its bytes, as a Shared buffer is (a texture over it reports the Managed storage
    ///   mode, as Metal's takes the buffer's), its [`Buffer::gpu_address`] the bytes' block's
    ///   address plus their offset, and [`Buffer::did_modify_range`] does nothing. `copy` is
    ///   `None`;
    /// - elsewhere shaders reach a device copy at `copy`, `length` bytes at that offset in a
    ///   Private block the consumer holds, its [`Buffer::gpu_address`] that block's address plus
    ///   the offset. The rest past its first `copied` bytes is zeroed, ahead of every command
    ///   buffer committed after this call, and those first bytes (all of them where `copied` is
    ///   the length or more) are copied from the consumer's bytes on the GPU at the first commit,
    ///   on any queue, whose encoders name the buffer, as a range
    ///   [`Buffer::did_modify_range`] names is: they reach the GPU as the consumer wrote them by
    ///   then, a write after this call that no range names among them, which Metal's header leaves
    ///   undefined. A shader may reach the buffer at its address before that commit, so the next
    ///   commit of commands that may reach a resource so copies them too, ahead of those commands;
    ///   where they may write one, that copy is the last, and only a range named is copied from
    ///   then on. The consumer's own bytes are as it wrote them. The consumer's block lives until
    ///   every copy from it has run.
    ///
    /// Metal keeps such a copy on a Mac with a discrete GPU, and places it itself. Here the
    /// consumer places both, as it places every buffer ([`Device::new_buffer`]): any byte offset,
    /// and it reuses either range only once the work that named the buffer there before has
    /// completed. The runtime writes the copy's `length` bytes and no byte past them, so the
    /// slack the consumer leaves after either range is the consumer's. A buffer a command buffer
    /// uses holds its device copy's block until the command buffer retires. A copy placed in a
    /// Private block that spilled to another memory type is still the buffer's second copy, so
    /// the two-copy rule holds on every such device; its kernels then read host memory, its bytes
    /// counted in [`Gauges::managed_spilled_bytes`](crate::Gauges::managed_spilled_bytes) while the
    /// buffer lives.
    ///
    /// Err: as [`Device::new_buffer`], for either range; [`Refusal::ManagedBlockPrivate`] for bytes
    /// in a Private block; [`Refusal::ManagedCopyMissing`] for no `copy` where the device keeps
    /// one, [`Refusal::ManagedCopyOnUnified`] for a `copy` where it keeps none
    /// [`Refusal::ManagedCopyNotPrivate`] for a `copy` in a Shared block and
    /// [`Refusal::ManagedCopyExported`] for one in an exported block; for a device copy,
    /// [`Error::Quiesced`], and [`Error::Vulkan`] where the upload's command buffer cannot be made,
    /// or what making the zero source returns where the fill copies from it and the block-maker
    /// thread made none; for one whose first bytes are copied, [`Error::Quiesced`].
    pub fn new_managed_buffer(
        &self,
        bytes: (BlockId, u64),
        copy: Option<(BlockId, u64)>,
        length: u64,
        copied: u64,
    ) -> Result<Buffer, Error> {
        let buffer = self.placed_managed_buffer(bytes, copy, length)?;
        let Some(copy) = buffer.held().1 else {
            return Ok(buffer);
        };
        let core = self.core();
        let copied = copied.min(length);
        if copied < length {
            let (copy_buffer, start) = copy.range(copied);
            let end = start + (length - copied);
            let held = Held::Copy(Arc::clone(copy));
            core.work.fill(core, held, copy_buffer, start, end)?;
            core.counters.count_by(Metric::BytesZeroed, length - copied);
        }
        if copied > 0 {
            core.work.made(&buffer.inner, copied)?;
        }
        Ok(buffer)
    }

    /// No Metal counterpart: a Managed buffer made again over bytes it held before: as
    /// [`Device::new_managed_buffer`] of the same `bytes`, `copy` and `length`, but that its
    /// device copy, where the device keeps one, is left as it is, and nothing is owed to it. For a
    /// consumer that ends a device with its buffers live and makes them again on a later one (a
    /// VM's suspend and resume): it calls [`Device::settle_managed_copies`] on the first and saves
    /// both blocks, and gives both their bytes back on the second, before this call or after it,
    /// ahead of the first commit that names the buffer.
    ///
    /// `written` is what [`Buffer::device_copy_written`] answered of the buffer it stands for: true,
    /// its device copy may hold bytes the consumer's block does not, a GPU write's never
    /// synchronized, and a copy-in takes the ranges [`Buffer::did_modify_range`] names alone; false,
    /// a copy-in may take the whole buffer in their place, as before the save. A consumer that does
    /// not know gives true, which loses no byte of the GPU's.
    ///
    /// Err: as [`Device::new_managed_buffer`]'s of its arguments and of the moment. It submits and
    /// records nothing.
    pub fn restore_managed_buffer(
        &self,
        bytes: (BlockId, u64),
        copy: Option<(BlockId, u64)>,
        length: u64,
        written: bool,
    ) -> Result<Buffer, Error> {
        let buffer = self.placed_managed_buffer(bytes, copy, length)?;
        if let Some(copy) = buffer.held().1.filter(|_| written) {
            copy.note_written();
        }
        Ok(buffer)
    }

    /// No Metal counterpart: brings the device copy of every live Managed buffer up to what a
    /// commit that names the buffer would make it, so that its block's bytes are the buffer's: for
    /// a consumer that reads its blocks out with nothing running (a VM's suspend), once
    /// [`Device::wait_idle`] answered true. Two things wait for such a commit, and a device's end
    /// would lose them:
    /// - the copies back that textures over a Managed buffer in images of their own owe for the
    ///   GPU's writes of them ([`Buffer::new_texture`]), those of textures released since among
    ///   them;
    /// - the copies in of the ranges [`Buffer::did_modify_range`] named that no commit has taken,
    ///   or that one took whose command buffer ended without running, none submitted since, and of
    ///   a new buffer's first bytes, where no commit has named it since its making
    ///   ([`Device::new_managed_buffer`]).
    ///
    /// It makes one commit of its own that names each buffer that owes one, whose submission makes
    /// them in that order, as any commit that names the buffers does, and waits for it. Where none
    /// owes one, and on a device that keeps no device copy, it submits nothing. A range named or a
    /// commit made during the call is the consumer's race.
    ///
    /// Err: [`Refusal::WaitOnOwnThread`] in a handler or a listener; [`Refusal::ContentsInFlight`]
    /// while a command buffer is in flight, whose writes may owe more; [`Error::Vulkan`] where the
    /// commit's command buffer cannot be made, where its submission fails for want of memory, and
    /// with the loss's call and result where the device is lost; [`Error::Quiesced`].
    pub fn settle_managed_copies(&self) -> Result<(), Error> {
        let core = self.core();
        if crate::device::on_completion_thread(core) || crate::device::on_submit_thread(core) {
            return Err(Error::Refused(Refusal::WaitOnOwnThread));
        }
        let command_buffers = core.pool.in_flight();
        if command_buffers > 0 {
            return Err(Error::Refused(Refusal::ContentsInFlight {
                command_buffers,
            }));
        }
        let owing: Vec<Buffer> = (core.work.managed_owing().into_iter())
            .map(|buffer| Buffer::of(buffer, self.clone()))
            .collect();
        if owing.is_empty() {
            return Ok(());
        }
        let command_buffer = self.new_command_queue(1)?.command_buffer()?;
        command_buffer.read_managed(&owing)?;
        command_buffer.commit()?;
        command_buffer.wait_until_completed()?;
        self.ran(&command_buffer)
    }

    /// Whether `command_buffer`, one of the runtime's own that completed or ended, ran.
    ///
    /// Err: [`Error::Vulkan`] with the loss's call and result where the device is lost, and
    /// where its submission failed for want of memory.
    pub(crate) fn ran(&self, command_buffer: &CommandBuffer) -> Result<(), Error> {
        match (command_buffer.error(), self.loss()) {
            (None, _) => Ok(()),
            (Some(_), Some(loss)) => Err(Error::Vulkan {
                call: loss.call,
                result: loss.result,
            }),
            (Some(_), None) => Err(Error::Vulkan {
                call: "vkQueueSubmit2",
                result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            }),
        }
    }

    /// A Managed buffer over `bytes` and, where the device keeps one, its device copy at `copy`,
    /// which it writes nothing of and owes nothing.
    ///
    /// Err: as [`Device::new_managed_buffer`]'s of its arguments and of the moment.
    fn placed_managed_buffer(
        &self,
        bytes: (BlockId, u64),
        copy: Option<(BlockId, u64)>,
        length: u64,
    ) -> Result<Buffer, Error> {
        check_length(length)?;
        let (block, offset) = bytes;
        let block = self.core().placed(block, offset, length)?;
        if block.memory.class == MemoryClass::Private {
            return Err(Error::Refused(Refusal::ManagedBlockPrivate {
                block: block.memory.id,
            }));
        }
        let core = self.core();
        let copy = match (core.unified_memory(), copy) {
            (true, None) => None,
            (true, Some(_)) => return Err(Error::Refused(Refusal::ManagedCopyOnUnified)),
            (false, None) => return Err(Error::Refused(Refusal::ManagedCopyMissing)),
            (false, Some((copy_block, copy_offset))) => {
                let copy_block = self.core().placed(copy_block, copy_offset, length)?;
                if copy_block.memory.class != MemoryClass::Private {
                    return Err(Error::Refused(Refusal::ManagedCopyNotPrivate {
                        block: copy_block.memory.id,
                    }));
                }
                if copy_block.memory.exported() {
                    return Err(Error::Refused(Refusal::ManagedCopyExported {
                        block: copy_block.memory.id,
                    }));
                }
                // The copy's writes change the block's bytes unseen by the copies over buffers
                // (`crate::over::PrivateOvers`).
                copy_block.unseen_writer(copy_offset, copy_offset + length);
                Some((copy_block, copy_offset))
            }
        };
        let contents = contents_at(&block, offset);
        let Some((copy_block, copy_offset)) = copy else {
            return Ok(self.buffer(block, offset, length, contents, Some(None), None));
        };
        if copy_block.memory.spilled() {
            core.counters.rise_by(Gauge::ManagedSpilledBytes, length);
        }
        let copy = Arc::new(DeviceCopy {
            core: Arc::clone(core),
            block: copy_block,
            offset: copy_offset,
            len: length,
            written: AtomicBool::new(false),
        });
        Ok(self.buffer(block, offset, length, contents, Some(Some(copy)), None))
    }

    /// Nearest Metal counterpart: the zeroed contents of a new buffer of
    /// `newBufferWithLength:options:`, for `length` bytes at `offset` of a Private block the
    /// consumer holds, where the consumer places such a buffer.
    ///
    /// What differs: the consumer asks, and the runtime infers nothing. A take zeroes no block,
    /// and this zeroes only the range named. The range is zeroed by a GPU fill in the upload, as
    /// [`Device::new_buffer`]'s zeroing of a Private buffer is: submitted ahead of every command
    /// buffer committed after this call, ending with a barrier that orders the fill before every
    /// later command, and holding the block until it completes. The call never waits for the
    /// GPU. Metal owes zeros for that call's buffers only, not for a heap's memory or a
    /// texture's. [`Metrics::block_zero_fills`](crate::Metrics::block_zero_fills) and
    /// [`Metrics::block_zero_fill_bytes`](crate::Metrics::block_zero_fill_bytes) count the fills
    /// and their bytes. A length of 0 zeroes nothing.
    ///
    /// Err: [`Error::NoSuchBlock`] for a
    /// block the consumer does not hold; [`Refusal::ZeroRangePastBlock`] for a range that leaves
    /// the block;
    /// [`Refusal::ZeroRangeShared`] for a Shared block, whose bytes the consumer writes through
    /// the mapping; [`Error::Quiesced`], and [`Error::Vulkan`] where the upload's command buffer
    /// cannot be made, or what making the zero source returns where the fill copies from it and
    /// the block-maker thread made none.
    pub fn zero_block_range(&self, block: BlockId, offset: u64, length: u64) -> Result<(), Error> {
        let block = self.block(block)?;
        let block_len = block.memory.len;
        let end = offset
            .checked_add(length)
            .filter(|&end| end <= block_len)
            .ok_or(Error::Refused(Refusal::ZeroRangePastBlock {
                offset,
                length,
                block_len,
            }))?;
        if block.memory.class != MemoryClass::Private {
            return Err(Error::Refused(Refusal::ZeroRangeShared {
                block: block.memory.id,
            }));
        }
        if length == 0 {
            return Ok(());
        }
        (self.core().work).zero(self.core(), &block, offset, end)?;
        self.core().counters.zero_filled(length);
        Ok(())
    }

    /// A new buffer's handle, counted in [`Gauges::buffers`](crate::Gauges::buffers), placed in
    /// `heap` where it has one.
    /// `managed` is `Some` for a Managed buffer, holding its device copy where it has one.
    pub(crate) fn buffer(
        &self,
        block: Arc<Block>,
        offset: u64,
        length: u64,
        contents: Option<Mapping>,
        managed: Option<Option<Arc<DeviceCopy>>>,
        heap: Option<Arc<HeapId>>,
    ) -> Buffer {
        Buffer {
            inner: BufferInner::new(self.core(), block, offset, length, contents, managed, heap),
            device: self.clone(),
        }
    }
}

impl Core {
    /// The block of the pool `block` of `class`, which the consumer holds, where an object of
    /// `length` bytes that is no `MTLBuffer` lies at `offset` in it, a multiple of
    /// [`HEAP_BUFFER_ALIGNMENT`]: an indirect command buffer's records or a visible function
    /// table's words.
    ///
    /// Err: [`Error::NoSuchBlock`]; [`Refusal::PlacedBlock`]; [`Refusal::PlacedAlignment`];
    /// [`Refusal::BufferPastBlock`].
    pub(crate) fn object_place(
        &self,
        class: MemoryClass,
        block: BlockId,
        offset: u64,
        length: u64,
    ) -> Result<Arc<Block>, Error> {
        let held = self.claimed(block)?;
        if held.memory.class != class || !held.memory.pooled() {
            return Err(Error::Refused(Refusal::PlacedBlock { block, class }));
        }
        if !offset.is_multiple_of(HEAP_BUFFER_ALIGNMENT) {
            return Err(Error::Refused(Refusal::PlacedAlignment {
                offset,
                align: HEAP_BUFFER_ALIGNMENT,
            }));
        }
        self.placed(block, offset, length)
    }

    /// The block `block`, which the consumer holds, where `length` bytes at `offset` lie in it.
    ///
    /// Err: [`Error::NoSuchBlock`]; [`Refusal::BufferPastBlock`].
    fn placed(&self, block: BlockId, offset: u64, length: u64) -> Result<Arc<Block>, Error> {
        let block = self.claimed(block)?;
        check_place(block.memory.len, offset, length)?;
        Ok(block)
    }
}

/// The host's address of byte `offset` of `block`, inside it, where the host maps the block.
fn contents_at(block: &Block, offset: u64) -> Option<Mapping> {
    // SAFETY: `offset` is inside the block.
    (block.memory.mapping).map(|mapping| Mapping::new(unsafe { mapping.at(offset) }))
}

/// Whether Metal makes a buffer of `length` bytes.
///
/// Err: [`Refusal::EmptyBuffer`]; [`Refusal::BufferTooLong`].
pub(crate) fn check_length(length: u64) -> Result<(), Error> {
    if length == 0 {
        return Err(Error::Refused(Refusal::EmptyBuffer));
    }
    if length > MAX_BUFFER_LENGTH {
        return Err(Error::Refused(Refusal::BufferTooLong {
            length,
            max: MAX_BUFFER_LENGTH,
        }));
    }
    Ok(())
}

/// Whether `length` bytes at `offset` lie in a block of `block_len` bytes.
///
/// Err: [`Refusal::BufferPastBlock`].
pub(crate) fn check_place(block_len: u64, offset: u64, length: u64) -> Result<(), Error> {
    match offset.checked_add(length) {
        Some(end) if end <= block_len => Ok(()),
        _ => Err(Error::Refused(Refusal::BufferPastBlock {
            offset,
            length,
            block_len,
        })),
    }
}

impl BufferInner {
    /// A new buffer of `core`'s device, counted in [`Gauges::buffers`](crate::Gauges::buffers):
    /// what [`Device::buffer`] makes a handle of, and a visible-function table's words
    /// (`crate::function_table`). `managed` is `Some` for a Managed buffer, holding its device
    /// copy where it has one.
    pub(crate) fn new(
        core: &Arc<Core>,
        block: Arc<Block>,
        offset: u64,
        length: u64,
        contents: Option<Mapping>,
        managed: Option<Option<Arc<DeviceCopy>>>,
        heap: Option<Arc<HeapId>>,
    ) -> Arc<BufferInner> {
        core.counters.rise(Gauge::Buffers);
        let gauge = block.memory.class.buffer_gauge();
        core.counters.rise_by(gauge, length);
        let place = (heap.as_ref())
            .map(|heap| Placement::new(heap, offset, offset.saturating_add(length), None));
        let copy = managed.as_ref().and_then(Option::as_ref);
        let (reached, start) = copy.map_or((&block, offset), |copy| (&copy.block, copy.offset));
        let address = reached.memory.address + start;
        Arc::new(BufferInner {
            kept_by: crate::kept::KeptBy::default(),
            core: Arc::clone(core),
            id: core.ids.take(),
            alone: AtomicBool::new(false),
            older: OnceLock::new(),
            heap,
            place,
            block,
            offset,
            length,
            address,
            contents,
            managed: managed.is_some(),
            copy: managed.flatten(),
            overs: OnceLock::new(),
        })
    }

    /// Its textures over it in images of their own, as it keeps them.
    fn overs(&self) -> &Arc<ManagedOvers> {
        let made = || Arc::new(ManagedOvers::new(self.core.counters.clone()));
        self.overs.get_or_init(made)
    }

    /// Whether it keeps one.
    fn has_overs(&self) -> bool {
        self.overs.get().is_some_and(|overs| overs.any())
    }

    /// Where the bytes shaders reach start: in its device copy, where it has one.
    fn reached(&self) -> (BlockId, u64) {
        match &self.copy {
            Some(copy) => (copy.block.memory.id, copy.offset),
            None => (self.block.memory.id, self.offset),
        }
    }

    /// [`BufferObject::used`], but for one found alone before.
    #[cold]
    #[inline(never)]
    fn lies_over(&self) -> bool {
        let older = match &self.heap {
            Some(heap) => heap.older(),
            None => self.older.get_or_init(|| {
                let (block, start) = self.reached();
                let end = start.saturating_add(self.length);
                (self.core.ids).first_use(self.id, block, start, end)
            }),
        };
        if older.is_empty() {
            self.alone.store(true, Ordering::Relaxed);
        }
        !older.is_empty()
    }
}

impl crate::kept::Handle for Buffer {
    type Kept = Arc<BufferInner>;

    fn object(&self) -> &Arc<BufferInner> {
        &self.inner
    }

    fn address_of(object: &Arc<BufferInner>) -> usize {
        Arc::as_ptr(object) as *const () as usize
    }

    fn kept_by(object: &Arc<BufferInner>) -> Option<&crate::kept::KeptBy> {
        Some(&object.kept_by)
    }
}

impl Buffer {
    /// `gpuAddress`: the block's device address plus the buffer's offset; of a Managed buffer with
    /// a device copy, the copy block's device address plus the copy's offset. The first call that
    /// answers an address in an exported block counts in
    /// [`Metrics::exported_blocks_addressed`](crate::Metrics::exported_blocks_addressed): from
    /// then on a write through an address makes the textures over that block owe their copies in
    /// ([`Buffer::new_texture`]).
    pub fn gpu_address(&self) -> u64 {
        BufferObject::address_out(self);
        BufferObject::gpu_address(self)
    }

    /// `didModifyRange:`: the consumer changed `length` bytes from `start` of the buffer's bytes.
    /// Of a Managed buffer with a device copy, the range is named, merged with the buffer's others
    /// where they overlap or touch, and the first commit, on any queue, of a command buffer whose
    /// encoders name the buffer takes them, once each. An encoder names it by binding it in a slot
    /// of any stage, by [`use_resource`](crate::ComputeCommandEncoder::use_resource), in a blit, as
    /// an index, indirect, tessellation factor or visibility result buffer, or through a texture
    /// over it. GPU copies from the consumer's block into the device copy, and into the images of
    /// its textures over the range in images of their own, go ahead of that command buffer's
    /// commands in its submission. One with nothing for the GPU (no commands, or only dispatches
    /// that record none) submits the copies alone and completes after them. A commit of a command
    /// buffer that does not name the buffer takes nothing of it, so a shader that reaches the
    /// buffer through its address alone reads the bytes the device copy last took: Metal's
    /// contract has a resource reached through an address declared by `useResource:`.
    ///
    /// So a command buffer that names the buffer, committed after this call, reads the bytes the
    /// consumer's block holds when the copy runs: those written before this call, as Metal owes,
    /// and those written after it and before that commit, where Metal leaves the range undefined
    /// for the GPU. That is Metal's answer on a discrete Mac GPU: an AMD Radeon Pro 5300M under
    /// macOS 26.7.1, 8 rounds each, takes a named range at the first commit whose encoders bind
    /// the buffer in a compute or a vertex slot (with a draw), declare it by `useResource:` or read
    /// it in a blit's copy, with its bytes as of that commit; an unrelated commit takes nothing;
    /// and a buffer no encoder names, reached through its address, keeps its last synced bytes. The
    /// other ways of naming it hold to the same rule unaudited on Metal. The copy reads the
    /// consumer's bytes as it runs, so a write made after the commit may reach it, where Metal
    /// leaves the range undefined for the GPU. Of any other buffer it does nothing, as the GPU
    /// reads the consumer's bytes, as it does on an Intel UHD Graphics 630, whose Managed buffers
    /// are one copy. It allocates nothing.
    ///
    /// The copy-in takes the whole buffer in place of the ranges named, up to
    /// [`WHOLE_COPY_IN`] bytes of buffer, while no command recorded so far may have written the
    /// device copy: then every byte of it is one the consumer's block held, and a byte the
    /// consumer changed and never named is there too. Metal's contract leaves such a byte
    /// undefined for the GPU. The 5300M uploads the whole of a buffer of 4 KiB and of 64 MiB for a
    /// range of 256 bytes named, and the named bytes alone once the GPU wrote the buffer, and a
    /// program Apple ships names its matrices so. What may write the device copy: a slot a function
    /// writes, a declaration by `useResource:` for writing, a blit's destination, a visibility
    /// result buffer, a texture over the buffer that a command writes or renders, and every buffer
    /// named in a command buffer that may write through an address or that executes an indirect
    /// command buffer. From the first of them on, the ranges are taken alone for the buffer's life,
    /// and so while a texture over the buffer in an image of its own lives
    /// ([`Buffer::new_texture`]). A consumer that keeps more of its bytes elsewhere asks first
    /// ([`modified_range`](Self::modified_range)), and one that knows no other byte changed says so
    /// ([`did_modify_range_only`](Self::did_modify_range_only)).
    ///
    /// Err: [`Refusal::ModifiedRange`] for a range that leaves the buffer; for a copy,
    /// [`Error::Quiesced`].
    pub fn did_modify_range(&self, start: u64, length: u64) -> Result<(), Error> {
        self.modified_range(start, length)?.did_modify()
    }

    /// No Metal counterpart: [`did_modify_range`](Self::did_modify_range) by a consumer that
    /// changed nothing else of the buffer since it last named it: the copy-in takes the range
    /// alone.
    ///
    /// Err: as [`did_modify_range`](Self::did_modify_range).
    pub fn did_modify_range_only(&self, start: u64, length: u64) -> Result<(), Error> {
        self.modified_range(start, length)?.only().did_modify()
    }

    /// No Metal counterpart: the first half of [`did_modify_range`](Self::did_modify_range), for a
    /// consumer that brings the bytes to the block itself: which of the block's bytes the copy-in
    /// may read for `length` bytes from `start` named ([`ModifiedRange::range`]). It names
    /// nothing; [`ModifiedRange::did_modify`] does, once those bytes are there.
    ///
    /// Err: [`Refusal::ModifiedRange`] for a range that leaves the buffer.
    pub fn modified_range(&self, start: u64, length: u64) -> Result<ModifiedRange<'_>, Error> {
        let inner = &self.inner;
        let end = (start.checked_add(length))
            .filter(|&end| end <= inner.length)
            .ok_or(Error::Refused(Refusal::ModifiedRange {
                start,
                length,
                buffer_length: inner.length,
            }))?;
        Ok(ModifiedRange {
            buffer: inner,
            named: (start, end),
            whole: start < end && inner.whole(),
        })
    }

    /// No Metal counterpart: whether a command recorded so far may have written a Managed buffer's
    /// device copy, which may then hold bytes the consumer's block does not: from then on
    /// [`did_modify_range`](Self::did_modify_range) takes the range named alone (its documentation
    /// lists the commands). False for any other buffer, and on a device that keeps one copy.
    ///
    /// For a consumer that saves the device copy's bytes and makes the buffer again in a later
    /// process: it reads this beside the bytes, once every command buffer that uses the buffer is
    /// committed, as some writes are known at the commit alone, and gives it to
    /// [`Device::restore_managed_buffer`].
    pub fn device_copy_written(&self) -> bool {
        (self.inner.copy.as_ref()).is_some_and(|copy| copy.written())
    }

    /// `length`.
    pub fn length(&self) -> u64 {
        BufferObject::length(self)
    }

    /// `contents`: the block's mapping plus the buffer's offset in a Shared block; `None` in a
    /// Private one, where Metal answers `NULL`.
    pub fn contents(&self) -> Option<NonNull<u8>> {
        BufferObject::contents(self)
    }

    /// No Metal counterpart: the block the buffer is in.
    pub fn block(&self) -> BlockId {
        self.inner.block.memory.id
    }

    /// No Metal counterpart: the buffer's offset in its block.
    pub fn offset(&self) -> u64 {
        self.inner.offset
    }

    /// The buffer for another program of its device: a handle of the same buffer, of which a texture
    /// made through it belongs to the program of `device`
    /// ([`Device::for_program`](crate::Device::for_program),
    /// [`Device::for_host`](crate::Device::for_host)), as the texture a process makes over an
    /// `IOSurface` or a shared buffer is its own. The buffer itself is no program's: an address
    /// reaches it from any.
    ///
    /// Err: [`Refusal::OtherDevice`] for a handle of another device.
    pub fn in_program(&self, device: &Device) -> Result<Buffer, Error> {
        if !Arc::ptr_eq(&self.inner.core, device.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        Ok(Buffer::of(Arc::clone(&self.inner), device.clone()))
    }

    /// The device it was made on.
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// A handle of `inner`, a buffer of `device`.
    pub(crate) fn of(inner: Arc<BufferInner>, device: Device) -> Buffer {
        Buffer { inner, device }
    }
}

/// A range of a buffer the consumer changed, before it is named to the device copy
/// ([`Buffer::modified_range`]). Dropped, it names nothing.
#[derive(Clone, Copy)]
#[must_use = "a range is named by `did_modify`"]
pub struct ModifiedRange<'a> {
    buffer: &'a Arc<BufferInner>,
    /// `start..end`, as named.
    named: (u64, u64),
    /// The copy-in may take the whole buffer in place of the ranges named.
    whole: bool,
}

impl ModifiedRange<'_> {
    /// The bytes the copy-in may read of the consumer's for this naming, a start and a length in
    /// the buffer: the range named, or the whole buffer where the copy-in may take it whole
    /// ([`Buffer::did_modify_range`]). The commit that takes it may read less, where a command that
    /// may write the device copy was recorded meanwhile, and never more, whatever completed or was
    /// synchronized since.
    pub fn range(&self) -> (u64, u64) {
        match self.whole {
            true => (0, self.buffer.length),
            false => (self.named.0, self.named.1 - self.named.0),
        }
    }

    /// Names the range, as [`Buffer::did_modify_range`] does: every byte of
    /// [`range`](Self::range) is in the consumer's block now.
    ///
    /// Err: for a buffer with a device copy, [`Error::Quiesced`].
    pub fn did_modify(self) -> Result<(), Error> {
        let (start, end) = self.named;
        if self.buffer.copy.is_none() || start == end {
            return Ok(());
        }
        let work = &self.buffer.core.work;
        work.modify(self.buffer, start, end, self.whole)
    }

    /// The range named alone ([`Buffer::did_modify_range_only`]).
    pub(crate) fn only(self) -> Self {
        ModifiedRange {
            whole: false,
            ..self
        }
    }
}

/// What the runtime reads of a buffer, through the consumer's handle ([`Buffer`]) or through the
/// buffer as a command buffer, a texture over it or the submit thread keeps it
/// ([`BufferInner`]), which holds no handle of the device.
pub(crate) trait BufferObject {
    /// The buffer itself.
    fn object(&self) -> &Arc<BufferInner>;

    /// The block shaders reach the buffer's bytes in (a Managed buffer's device copy's, where it
    /// has one) and where they begin in it.
    #[inline]
    fn reached(&self) -> (&Arc<Block>, u64) {
        let inner = self.object();
        match &inner.copy {
            Some(copy) => (&copy.block, copy.offset),
            None => (&inner.block, inner.offset),
        }
    }

    /// [`Buffer::gpu_address`].
    fn gpu_address(&self) -> u64 {
        self.object().address
    }

    /// A public call put the bytes shaders reach (a Managed buffer's device copy, where it has
    /// one) where a shader may write them outside every bound slot: their block is marked where it
    /// is exported ([`Block::address_out`]).
    fn address_out(&self) {
        self.reached().0.address_out();
    }

    /// [`Buffer::length`].
    fn length(&self) -> u64 {
        self.object().length
    }

    /// [`Buffer::contents`].
    fn contents(&self) -> Option<NonNull<u8>> {
        self.object().contents.map(Mapping::get)
    }

    /// The bytes commands reach in it where they are Shared memory the runtime maps, widened to
    /// whole atoms of `atom` bytes: what the flushes and invalidates of Shared memory name
    /// (`crate::coherence`). `None` in Private memory, an import or an export, and for a Managed
    /// buffer with a device copy, whose commands reach the copy: only its copy-ins and its
    /// synchronize touch the block of its bytes, and each flushes or invalidates its own bytes
    /// there.
    fn shared_range(&self, atom: u64) -> Option<crate::coherence::Range> {
        self.shared_span(0, u64::MAX, atom)
    }

    /// Its block, where shaders reach its bytes in Shared memory ([`is_shared`](Self::is_shared)):
    /// what a command that writes it writes (`crate::CommandBuffer::wrote_block`).
    fn shared_block(&self) -> Option<crate::memory::BlockId> {
        self.is_shared().then(|| self.object().block.memory.id)
    }

    /// Of [`shared_range`](Self::shared_range), the `len` bytes at `offset` in the buffer, cut at
    /// its end.
    fn shared_span(&self, offset: u64, len: u64, atom: u64) -> Option<crate::coherence::Range> {
        let inner = self.object();
        if inner.copy.is_some() {
            return None;
        }
        let len = len.min(inner.length.saturating_sub(offset));
        crate::coherence::Range::of_block(&inner.block.memory, inner.offset + offset, len, atom)
    }

    /// Whether shaders reach the buffer in Shared memory, which the host reads.
    fn is_shared(&self) -> bool {
        let inner = self.object();
        inner.copy.is_none() && inner.block.memory.class == MemoryClass::Shared
    }

    /// Its textures over its device copy in images of their own, where it is a Managed buffer
    /// with a device copy and has one (`crate::over::ManagedOvers`).
    fn managed_overs(&self) -> Option<&ManagedOvers> {
        let inner = self.object();
        (inner.copy.is_some() && inner.has_overs()).then(|| &**inner.overs())
    }

    /// Its textures over it in images of their own, as it keeps them.
    fn over_entries(&self) -> &ManagedOvers {
        self.object().overs()
    }

    /// Whether it is a Managed buffer, with a device copy or, with unified memory, none.
    fn managed(&self) -> bool {
        self.object().managed
    }

    /// The block, and a Managed buffer's device copy, for a command buffer to keep.
    fn held(&self) -> (&Arc<Block>, Option<&Arc<DeviceCopy>>) {
        let inner = self.object();
        (&inner.block, inner.copy.as_ref())
    }

    /// The bytes from the buffer's first byte to the end of the block shaders reach it in: its
    /// block's, or a Managed buffer's device copy's.
    fn device_tail(&self) -> u64 {
        let (block, offset) = self.reached();
        block.memory.len.saturating_sub(offset)
    }

    /// Whether the memory shaders reach the buffer in, its block's or a Managed buffer's device
    /// copy's, is of a length that is not a multiple of
    /// `metal2vulkan::device::CONSTANT_COPY_ALIGNMENT`, of whatever kind: a uniform view of it,
    /// whose range robust buffer access 2 rounds up to the device's
    /// `robustUniformBufferAccessSizeAlignment` (at most that alignment), could read past that
    /// memory (`crate::bound`), so a kernel reaches it through a storage view
    /// (`LoweringInputs::storage_constant_buffers`). A block starts at a multiple of the alignment
    /// in its allocation (at 0, or at a multiple of the pool's granule), so the rounded range of a
    /// view in a block of a length that is one stays within the block. The pool's blocks are
    /// multiples of its granule; imported and exported memory is the length its handle gives.
    fn unpadded(&self) -> bool {
        !(self.reached().0.memory.len).is_multiple_of(metal2vulkan::device::CONSTANT_COPY_ALIGNMENT)
    }

    /// The `VkBuffer` shaders reach the buffer through and the buffer's offset in it.
    fn device_range(&self) -> (vk::Buffer, u64) {
        let (block, offset) = self.reached();
        block.memory.range(offset)
    }

    /// The `VkBuffer` shaders reach the buffer through and byte `offset` of the buffer in it,
    /// which a command reads values of `alignment` bytes at.
    ///
    /// Err: [`Refusal::ArgumentPlace`] for a place that is no multiple of `alignment`.
    fn argument_place(&self, offset: u64, alignment: u64) -> Result<(vk::Buffer, u64), Error> {
        let (buffer, at) = self.device_range();
        let place = at + offset;
        match place.is_multiple_of(alignment) {
            true => Ok((buffer, place)),
            false => Err(Error::Refused(Refusal::ArgumentPlace { place, alignment })),
        }
    }

    /// Its own resource id, whatever heap it is in.
    fn id(&self) -> u32 {
        self.object().id
    }

    /// The memory it lies in, as the copies over buffers track it (`crate::over`): its bytes of
    /// the block the consumer placed it in (of a Managed buffer, the block of its bytes).
    fn span(&self) -> Span {
        let inner = self.object();
        Span {
            block: inner.block.memory.id,
            start: inner.offset,
            end: inner.offset + inner.length,
        }
    }

    /// Its id in the compute encoders' hazard sets: its heap's where the consumer placed it in a
    /// heap ([`Device::new_heap_buffer`]), its own elsewhere.
    fn tracked_id(&self) -> u32 {
        let inner = self.object();
        (inner.heap.as_ref()).map_or(inner.id, |heap| heap.get())
    }

    /// A dispatch may use it from here on: whether its bytes belong to a buffer one used before it
    /// too, whose ids [`older`](Self::older) then has. Every buffer a dispatch marks in the hazard
    /// sets passes here first, as it is bound or declared.
    #[inline(always)]
    fn used(&self) -> bool {
        let inner = self.object();
        !inner.alone.load(Ordering::Relaxed) && inner.lies_over()
    }

    /// The ids of the buffers and heaps over any of its bytes, or of its heap's, that a dispatch
    /// used before it.
    fn older(&self) -> &[u32] {
        let inner = self.object();
        if let Some(heap) = &inner.heap {
            return heap.older();
        }
        let older = inner.older.get();
        debug_assert!(
            older.is_some(),
            "a buffer a dispatch reaches was looked up at its first use"
        );
        older.map_or(&[], |older| older)
    }

    /// Whether `core` is the device this buffer was made on.
    fn is_of(&self, core: &Arc<Core>) -> bool {
        Arc::ptr_eq(&self.object().core, core)
    }
}

impl BufferObject for Buffer {
    fn object(&self) -> &Arc<BufferInner> {
        &self.inner
    }
}

impl BufferObject for Arc<BufferInner> {
    fn object(&self) -> &Arc<BufferInner> {
        self
    }
}

//! Visible-function tables of compute and render pipeline states (`MTLVisibleFunctionTable`).
//!
//! A kernel, a vertex or a fragment function reads a `visible_function_table` argument as the words `metal2vulkan` lays out
//! ([`function_table_header`], then one word per entry at [`function_table_entry_offset`]), at the
//! address its buffer index's slot pushes, or at the table's resource ID, that address, where an
//! argument buffer holds it. A table is those words in a Shared block the runtime
//! takes, or one the consumer names ([`ComputePipelineState::new_visible_function_table_in`]),
//! written through the block's mapping, so a dispatch or a draw reads the entries as they stand when
//! it runs: an entry set after the dispatch is encoded and before its command buffer commits is the
//! one it calls. An entry holds the word of a function handle a state answered
//! ([`ComputePipelineState::function_handle`], or [`RenderPipelineState::function_handle`] for one of
//! its stages), and a call through it calls the function that has
//! that word among the linked functions of the state the dispatch runs (the translator's switch
//! over them); a null entry, or a word none of them has, calls nothing and yields zero. A table or
//! a handle another state answered calls whichever function has its word among the dispatch's
//! state's, or nothing.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use ash::vk;
use metal2vulkan::bind::{function_table_entry_offset, function_table_header};
use metal2vulkan::pipeline::{FunctionHandle, LinkedFunction, Stage};

use crate::buffer::{heap_buffer_size_and_align, BufferInner, BufferObject, MAX_BUFFER_LENGTH};
use crate::counters::Site;
use crate::device::Core;
use crate::error::{Error, Refusal};
use crate::memory::{Block, BlockId, Mapping};
use crate::pipeline::ComputePipelineState;
use crate::render::RenderPipelineState;
use crate::{MemoryClass, SizeAndAlign};

/// `MTLVisibleFunctionTableDescriptor`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisibleFunctionTableDescriptor {
    /// `functionCount`: the table's entries, 0 by default.
    pub function_count: u64,
}

impl VisibleFunctionTableDescriptor {
    /// A descriptor of `function_count` entries.
    pub fn new(function_count: u64) -> VisibleFunctionTableDescriptor {
        VisibleFunctionTableDescriptor { function_count }
    }
}

/// `MTLVisibleFunctionTable` of a compute pipeline state
/// ([`ComputePipelineState::new_visible_function_table`]), which a compute encoder binds at a
/// buffer index
/// ([`ComputeCommandEncoder::set_visible_function_table`](crate::ComputeCommandEncoder::set_visible_function_table)),
/// or of a render pipeline state ([`RenderPipelineState::new_visible_function_table`]), which a
/// render encoder binds at one of its vertex or fragment function's
/// ([`RenderCommandEncoder::set_vertex_visible_function_table`](crate::RenderCommandEncoder::set_vertex_visible_function_table),
/// [`RenderCommandEncoder::set_fragment_visible_function_table`](crate::RenderCommandEncoder::set_fragment_visible_function_table)).
/// A cheap handle: clones share one table, and a command buffer that binds it keeps its words until
/// it retires. Its words are a buffer of the runtime's own, counted among the device's buffers
/// ([`Gauges::buffers`](crate::Gauges::buffers)), in a Shared block of its own, 64 KiB at the least
/// (the runtime's smallest block), or in one the consumer names
/// ([`ComputePipelineState::new_visible_function_table_in`]).
#[derive(Clone)]
pub struct VisibleFunctionTable {
    pub(crate) words: Arc<BufferInner>,
    mapping: Mapping,
    count: u32,
}

impl ComputePipelineState {
    /// `functionHandleWithFunction:`: the handle of `function` (the library function with the
    /// constant values and name it was made with) among the kernel's linked functions, numbered
    /// as `LinkedFunctions::function_handle` numbers them; `None`, Metal's nil, for a function the
    /// kernel does not link in `functions` or `binary_functions` (a private function, the kernel
    /// itself, any other). A state whose kernel the consumer compiled (`StageSource::Compiled`)
    /// holds no linked functions and answers `None` for every function.
    pub fn function_handle(&self, function: &LinkedFunction) -> Option<FunctionHandle> {
        self.inner.compiled.linked.function_handle(function)
    }

    /// `newVisibleFunctionTableWithDescriptor:`: a table of `descriptor.function_count` null
    /// entries, whatever the kernel links.
    ///
    /// Err: [`Refusal::BufferTooLong`] for a table whose words pass
    /// [`MAX_BUFFER_LENGTH`]; [`Error::Quiesced`]; what taking the
    /// words' block returns ([`Device::take_block`](crate::Device::take_block)).
    pub fn new_visible_function_table(
        &self,
        descriptor: &VisibleFunctionTableDescriptor,
    ) -> Result<VisibleFunctionTable, Error> {
        new_table(self.inner.core(), descriptor)
    }

    /// `newVisibleFunctionTableWithDescriptor:` with the words at `offset` of `block`, a Shared
    /// block of the state's device that the consumer took
    /// ([`Device::take_block`](crate::Device::take_block),
    /// [`Device::take_block_replayed`](crate::Device::take_block_replayed)): the table
    /// [`new_visible_function_table`](Self::new_visible_function_table) makes, of null entries, at
    /// a place of the consumer's own, as [`Device::new_buffer`](crate::Device::new_buffer) places
    /// a buffer. Metal places no function table. The words are
    /// [`visible_function_table_size_and_align`](Self::visible_function_table_size_and_align)'s
    /// bytes, written before the call returns. They hold no address: a consumer that keeps a table
    /// across the end of its process keeps those bytes and writes them back through the block's
    /// mapping after the call, for a state of the same linked functions in the same order, whose
    /// handles are the same.
    ///
    /// Err: as [`new_visible_function_table`](Self::new_visible_function_table), but what taking a
    /// block returns; [`Error::NoSuchBlock`]; [`Refusal::PlacedBlock`] for a block that is not a
    /// Shared block of the pool (a Private, imported or exported one); [`Refusal::PlacedAlignment`]
    /// for an offset that is not a multiple of the alignment; [`Refusal::BufferPastBlock`] for
    /// words that leave the block.
    pub fn new_visible_function_table_in(
        &self,
        descriptor: &VisibleFunctionTableDescriptor,
        block: BlockId,
        offset: u64,
    ) -> Result<VisibleFunctionTable, Error> {
        new_table_in(self.inner.core(), descriptor, block, offset)
    }

    /// Nearest Metal counterpart: the `allocatedSize` of a table of
    /// `newVisibleFunctionTableWithDescriptor:`, before it is made. The bytes the words of a table
    /// of `descriptor` take in a block
    /// ([`new_visible_function_table_in`](Self::new_visible_function_table_in)), on every device
    /// the same, and the alignment of their offset, 256. A block of that size holds them at offset
    /// 0. Nothing is made. A table of a render pipeline state takes the same.
    ///
    /// Err: [`Refusal::BufferTooLong`] for a table whose words pass [`MAX_BUFFER_LENGTH`].
    pub fn visible_function_table_size_and_align(
        &self,
        descriptor: &VisibleFunctionTableDescriptor,
    ) -> Result<SizeAndAlign, Error> {
        let (_, length) = table_of(descriptor)?;
        Ok(heap_buffer_size_and_align(length))
    }
}

impl RenderPipelineState {
    /// `functionHandleWithFunction:stage:`: the handle of `function` among the functions the
    /// state's function of `stage` links, as
    /// [`ComputePipelineState::function_handle`] answers a kernel's; `None`, Metal's nil, for a
    /// function that stage does not link, a stage the state has no function of, and a kernel's.
    /// Metal takes the stage as an option set and answers nil for more than one, which its
    /// consumer answers.
    pub fn function_handle(
        &self,
        function: &LinkedFunction,
        stage: Stage,
    ) -> Option<FunctionHandle> {
        self.inner.linked(stage)?.function_handle(function)
    }

    /// `newVisibleFunctionTableWithDescriptor:stage:`: the table
    /// [`ComputePipelineState::new_visible_function_table`] makes. Metal's `stage` changes nothing
    /// of a table: one is made for a stage the state has no function of too, and none, nil, for
    /// more than one stage, which its consumer answers (measured on an Apple M3 Max).
    ///
    /// Err: as [`ComputePipelineState::new_visible_function_table`].
    pub fn new_visible_function_table(
        &self,
        descriptor: &VisibleFunctionTableDescriptor,
    ) -> Result<VisibleFunctionTable, Error> {
        new_table(self.inner.core(), descriptor)
    }

    /// `newVisibleFunctionTableWithDescriptor:stage:` with the words at `offset` of `block`, as
    /// [`ComputePipelineState::new_visible_function_table_in`] places them.
    ///
    /// Err: as [`ComputePipelineState::new_visible_function_table_in`].
    pub fn new_visible_function_table_in(
        &self,
        descriptor: &VisibleFunctionTableDescriptor,
        block: BlockId,
        offset: u64,
    ) -> Result<VisibleFunctionTable, Error> {
        new_table_in(self.inner.core(), descriptor, block, offset)
    }
}

/// A table of `descriptor` whose words take a Shared block of their own.
fn new_table(
    core: &Arc<Core>,
    descriptor: &VisibleFunctionTableDescriptor,
) -> Result<VisibleFunctionTable, Error> {
    if core.closed() {
        return Err(Error::Quiesced);
    }
    let (count, length) = table_of(descriptor)?;
    let memory = core.take_memory(MemoryClass::Shared, length, Site::SharedTake)?;
    let block = Arc::new(Block::new(memory, Arc::clone(core)));
    table(core, (block, 0), count, length)
}

/// A table of `descriptor` whose words lie at `offset` of `block`, a Shared block of the pool.
fn new_table_in(
    core: &Arc<Core>,
    descriptor: &VisibleFunctionTableDescriptor,
    block: BlockId,
    offset: u64,
) -> Result<VisibleFunctionTable, Error> {
    if core.closed() {
        return Err(Error::Quiesced);
    }
    let (count, length) = table_of(descriptor)?;
    let block = core.object_place(MemoryClass::Shared, block, offset, length)?;
    table(core, (block, offset), count, length)
}

/// The entries of a table of `descriptor`, and its words' bytes.
///
/// Err: [`Refusal::BufferTooLong`] for words past [`MAX_BUFFER_LENGTH`].
fn table_of(descriptor: &VisibleFunctionTableDescriptor) -> Result<(u32, u64), Error> {
    let entries = descriptor.function_count.saturating_mul(4);
    let length = function_table_entry_offset(0).saturating_add(entries);
    if length > MAX_BUFFER_LENGTH {
        return Err(Error::Refused(Refusal::BufferTooLong {
            length,
            max: MAX_BUFFER_LENGTH,
        }));
    }
    // Within `MAX_BUFFER_LENGTH`, so the count is a `u32`.
    Ok((descriptor.function_count as u32, length))
}

/// The table of `count` null entries whose `length` bytes of words lie at `offset` of `block`, a
/// Shared block that holds them there.
///
/// Err: [`Error::Vulkan`] for a block whose memory was not mapped.
fn table(
    core: &Arc<Core>,
    (block, offset): (Arc<Block>, u64),
    count: u32,
    length: u64,
) -> Result<VisibleFunctionTable, Error> {
    // A Shared block is mapped for its life; an unmapped one is a failed map.
    let Some(mapped) = block.memory.mapping else {
        return Err(Error::Vulkan {
            call: "vkMapMemory",
            result: vk::Result::ERROR_MEMORY_MAP_FAILED,
        });
    };
    // SAFETY: the block holds `length` bytes at `offset` of its mapping, the table's alone.
    let mapping = unsafe {
        let mapping = Mapping::new(mapped.at(offset));
        mapping.get().as_ptr().write_bytes(0, length as usize);
        mapping
    };
    let words = BufferInner::new(core, block, offset, length, Some(mapping), None, None);
    let table = VisibleFunctionTable {
        words,
        mapping,
        count,
    };
    for (at, word) in function_table_header(count).into_iter().enumerate() {
        table.write(at as u64 * 4, word);
    }
    Ok(table)
}

impl VisibleFunctionTable {
    /// `setFunction:atIndex:`: entry `index` calls `function`, or is null (`None`).
    ///
    /// Err: [`Refusal::FunctionTableIndex`] for an index at or past the table's size.
    pub fn set_function(&self, function: Option<FunctionHandle>, index: u32) -> Result<(), Error> {
        self.set_functions(&[function], index)
    }

    /// `setFunctions:withRange:`: entry `first + i` calls `functions[i]`, or is null.
    ///
    /// Err: [`Refusal::FunctionTableIndex`] for a range that passes the table's size, which sets
    /// none of them.
    pub fn set_functions(
        &self,
        functions: &[Option<FunctionHandle>],
        first: u32,
    ) -> Result<(), Error> {
        let end = u64::from(first) + functions.len() as u64;
        if end > u64::from(self.count) {
            return Err(Error::Refused(Refusal::FunctionTableIndex {
                index: end.saturating_sub(1),
                count: self.count,
            }));
        }
        for (index, function) in (first..).zip(functions) {
            let word = function.map_or(FunctionHandle::NULL_WORD, FunctionHandle::word);
            self.write(function_table_entry_offset(index), word);
        }
        Ok(())
    }

    /// `gpuResourceID`: the device address of the table's words (Metal states no value). A kernel
    /// reads a table whose ID an argument buffer holds at that address, and the ID 0 as a null
    /// table; the consumer keeps the table until its command buffer has completed.
    pub fn gpu_resource_id(&self) -> u64 {
        self.words.gpu_address()
    }

    /// Writes `word` at byte `offset` of the table's words.
    fn write(&self, offset: u64, word: u32) {
        // SAFETY: `offset` is a multiple of 4 inside the table's words, which lie at its mapping,
        // aligned past 4, for the table's life; every write to them is atomic, and a dispatch
        // reading a word as it is written reads the old or the new one.
        let at = unsafe { mapping_word(self.mapping, offset) };
        at.store(word.to_le(), Ordering::Relaxed);
    }
}

/// The word at byte `offset` of `mapping`.
///
/// # Safety
///
/// `offset` is a multiple of 4 inside the mapped memory, which lives past the reference's use and
/// is written only atomically meanwhile.
unsafe fn mapping_word<'a>(mapping: Mapping, offset: u64) -> &'a AtomicU32 {
    // SAFETY: as the caller states.
    unsafe { AtomicU32::from_ptr(mapping.at(offset).as_ptr().cast::<u32>()) }
}

//! Places: the Private blocks the runtime places textures' images in, taken as the consumer takes
//! blocks. A texture block holds images alone, so no buffer lies beside an optimal image in one
//! block.
//!
//! A place is a resource's bytes at a multiple of its alignment. One no longer than the class's
//! block length ([`MemoryClass::block_len`]) is the first that fits in the blocks of that length,
//! in the order they were taken; where none fits, the next such block comes from the pool, and goes
//! back where a block of the set came to have room during the take, so a block of the set always
//! holds a place. A longer one takes a block of its own length from the pool, which holds no other
//! place, not even in the bytes past it, so its memory goes back with it. A place is free again
//! once its resource is freed, after every command buffer and upload that used it retired. A block
//! that empties goes back to the pool, whose free ranges its bytes join: the pool's idle rule keeps
//! it for the next take while the device is in use (`crate::memory::idle_due`).
//! A place's bytes are what its last resource left; a new texture's move home zeroes its image
//! ([`crate::texture::Zero`]), unless the place answers that its bytes read zero: a place in a
//! block the pool handed out zeroed, past every place the block held before.
//!
//! An image in a texture block is optimal. The `VkBuffer` of the block's allocation, which spans
//! it, aliases the images (Vulkan's memory aliasing), and nothing records through it in a texture
//! block. Writes through it in other blocks touch no page of a texture block's: blocks start and
//! end on the pool's granule, at least the device's `bufferImageGranularity`.

use crate::counters::{Gauge, Site};
use crate::device::{lock, Core};
use crate::error::{Error, Limit};
use crate::memory::{BlockId, Memory, MemoryClass, SPARSE};
use std::sync::Mutex;

/// What the length of an image's memory is a multiple of, on every device, in a texture block and in
/// a heap ([`crate::Device::heap_texture_size_and_align`]): 256 bytes.
///
/// A device may write past the bytes an image asks for. Mesa's ANV (26.2.4 and 26.2.6, on Iris Xe
/// and UHD Graphics 770) puts a compressed image's compression data after its texels, 1 byte for
/// each 256 of theirs, and answers a size that ends with the last of them: 4,112 bytes for a
/// one-tile image. The device reads and writes that data by the whole 64-byte line, so another
/// resource bound at the image's end lost what was written to the rest of the line. A device keeps
/// that data for 64 KiB of texels in 256 bytes that start at a multiple of 256, so with the length
/// rounded up to this no other resource has a byte in any of it. An image of 4 KiB tiles, or of a
/// larger unit, with no such data has such a length already.
pub(crate) const IMAGE_UNIT: u64 = 256;

/// The length of the blocks a set takes for places no longer than it.
const BLOCK_LEN: u64 = MemoryClass::Private.block_len();

/// One set of blocks.
pub(crate) struct Places {
    blocks: Mutex<Vec<PlaceBlock>>,
}

struct PlaceBlock {
    memory: Memory,
    free: Ranges,
    /// The places taken in it.
    live: usize,
    /// Their bytes.
    placed: u64,
}

impl PlaceBlock {
    /// Whether it is sparse: it holds a place, and its places' bytes are less than a sixteenth
    /// of its length
    /// ([`Gauges::texture_block_sparse_bytes`](crate::Gauges::texture_block_sparse_bytes)).
    fn sparse(&self) -> bool {
        self.live > 0 && self.placed < self.memory.len / SPARSE
    }

    /// A place of `len` bytes at a multiple of `align` in it, and its memory; `None` where it has no
    /// room.
    fn take(&mut self, core: &Core, len: u64, align: u64) -> Option<(Place, Memory)> {
        // The image's alignment holds in the allocation the block is a range of.
        let offset = self.free.take_from(len, align, self.memory.base())?;
        self.count(core, len, true);
        let block = self.memory.id;
        Some((Place { block, offset, len }, self.memory))
    }

    /// Takes or frees a place of `len` bytes (`taken`), moving the sparse gauges with it.
    fn count(&mut self, core: &Core, len: u64, taken: bool) {
        let was = self.sparse();
        match taken {
            true => {
                self.live += 1;
                self.placed += len;
                core.counters.rise_by(Gauge::TextureBlockBytes, len);
            }
            false => {
                self.live -= 1;
                self.placed -= len;
                core.counters.fall_by(Gauge::TextureBlockBytes, len);
            }
        }
        count_unit(core, len, taken);
        let counters = &core.counters;
        match (was, self.sparse()) {
            (false, true) => {
                counters.rise(Gauge::TextureBlockSparseBlocks);
                counters.rise_by(Gauge::TextureBlockSparseBytes, self.memory.len);
            }
            (true, false) => {
                counters.fall(Gauge::TextureBlockSparseBlocks);
                counters.fall_by(Gauge::TextureBlockSparseBytes, self.memory.len);
            }
            _ => {}
        }
    }
}

/// The first place of `len` bytes at a multiple of `align` in `blocks`, a set's, in the order they
/// were taken, and its memory: in one of the block length, as a longer block is its one place's
/// alone.
fn place_in(
    blocks: &mut [PlaceBlock],
    core: &Core,
    len: u64,
    align: u64,
) -> Option<(Place, Memory)> {
    (blocks.iter_mut())
        .filter(|block| block.memory.len == BLOCK_LEN)
        .find_map(|block| block.take(core, len, align))
}

/// Moves [`Gauges::private_unit_used_bytes`](crate::Gauges::private_unit_used_bytes) with a place
/// of `len` bytes taken or freed (`taken`), where it lies in a block of the block length, which
/// fills a unit of the pool: a place no longer than that length.
fn count_unit(core: &Core, len: u64, taken: bool) {
    match (len <= BLOCK_LEN, taken) {
        (true, true) => core.counters.rise_by(Gauge::PrivateUnitUsedBytes, len),
        (true, false) => core.counters.fall_by(Gauge::PrivateUnitUsedBytes, len),
        (false, _) => {}
    }
}

/// A resource's place: `len` bytes at `offset` in a block of a set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    block: BlockId,
    pub(crate) offset: u64,
    len: u64,
}

impl Place {
    /// For the device tests: the block it is in.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn block(&self) -> BlockId {
        self.block
    }
}

impl Places {
    pub(crate) fn new() -> Places {
        Places {
            blocks: Mutex::new(Vec::new()),
        }
    }

    /// A place of `len` bytes, rounded up to [`IMAGE_UNIT`], at a multiple of `align`, a power of
    /// two, and its block: in a block of the block length, or, where the length is longer, alone in
    /// the block taken for it. Every place of a block has such a length, so each starts at a
    /// multiple of the unit too. Where no block has room, a Private block is taken from the pool,
    /// without the lock: of the block length, or of the place's where that is longer. It joins the set with the place in it; where a
    /// block of the set came to have room meanwhile, by a place freed or by another thread's take,
    /// the place goes there and the block taken goes back to the pool, so the set holds no block
    /// without a place, which no [`release`](Self::release) would give back.
    ///
    /// Err: what [`Core::take_memory`] returns.
    pub(crate) fn place(
        &self,
        core: &Core,
        len: u64,
        align: u64,
    ) -> Result<(Place, Memory), Error> {
        let len = len.next_multiple_of(IMAGE_UNIT);
        if let Some(placed) = place_in(&mut lock(&self.blocks), core, len, align) {
            return Ok(placed);
        }
        let taken = core.take_memory(MemoryClass::Private, len.max(BLOCK_LEN), Site::TextureBlock);
        let memory = match taken {
            Ok(memory) => memory,
            // Refused by the consumer's host-memory limit: no place, and the texture's memory of
            // its own, shorter than a block, may stay within it.
            Err(Error::Limit(Limit::HostMemory { .. })) => {
                return Err(Error::out_of_device_memory());
            }
            Err(error) => return Err(error),
        };
        // A block that spilled out of device-local memory holds no place: textures then take
        // memory of their own, and a Managed buffer's device copy a Private block of its own.
        let mut placed = None;
        if !memory.spilled() {
            let mut blocks = lock(&self.blocks);
            placed = place_in(&mut blocks, core, len, align);
            if placed.is_none() {
                let mut block = PlaceBlock {
                    memory,
                    free: Ranges::new(memory.len),
                    live: 0,
                    placed: 0,
                };
                if let Some(first) = block.take(core, len, align) {
                    (core.counters).rise_by(Gauge::TextureBlockHeldBytes, memory.len);
                    blocks.push(block);
                    return Ok(first);
                }
            }
        }
        core.pool.give_back(memory);
        placed.ok_or_else(Error::out_of_device_memory)
    }

    /// Frees `place`. Where its block empties, the block goes back to the pool.
    pub(crate) fn release(&self, core: &Core, place: Place) {
        let mut blocks = lock(&self.blocks);
        let Some(index) = (blocks.iter()).position(|block| block.memory.id == place.block) else {
            core.counters.fall_by(Gauge::TextureBlockBytes, place.len);
            count_unit(core, place.len, false);
            return;
        };
        let block = &mut blocks[index];
        block.free.give(place.offset, place.len);
        block.count(core, place.len, false);
        if block.live == 0 {
            let emptied = blocks.remove(index);
            drop(blocks);
            (core.counters).fall_by(Gauge::TextureBlockHeldBytes, emptied.memory.len);
            core.pool.give_back(emptied.memory);
        }
    }

    /// For the device tests: the blocks of the set.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn blocks(&self) -> usize {
        lock(&self.blocks).len()
    }

    /// For the device tests: `place`'s memory, as its block's allocation and the place's offset
    /// there, which a block given back to the pool and taken again keeps where its range is the
    /// same; `None` where its block is not in the set.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn memory_of(&self, place: Place) -> Option<(crate::AllocationId, u64)> {
        let blocks = lock(&self.blocks);
        let block = blocks.iter().find(|block| block.memory.id == place.block)?;
        Some((
            block.memory.info().allocation,
            block.memory.base() + place.offset,
        ))
    }
}

/// A block's free ranges, `start..end` by offset, no two adjacent.
pub(crate) struct Ranges {
    free: Vec<(u64, u64)>,
}

impl Ranges {
    /// `len` bytes, all free.
    pub(crate) fn new(len: u64) -> Ranges {
        Ranges {
            free: vec![(0, len)],
        }
    }

    /// Takes `len` bytes, more than 0, at the first offset that is a multiple of `align`, a power
    /// of two, with the bytes free from it; `None` where there is none.
    pub(crate) fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        self.take_from(len, align, 0)
    }

    /// The first offset that lies `base` bytes past a multiple of `align`, a power of two, less
    /// `base`, with `len` bytes, more than 0, free from it, and the index of the range it lies in.
    fn first_fit(&self, len: u64, align: u64, base: u64) -> Option<(usize, u64)> {
        (self.free.iter().enumerate()).find_map(|(index, &(start, end))| {
            let at = start.checked_add(base)?.checked_next_multiple_of(align)? - base;
            (at.checked_add(len)? <= end).then_some((index, at))
        })
    }

    /// Takes `len` bytes, more than 0, at the first offset that lies `base` bytes past a multiple
    /// of `align`, a power of two, less `base`, with the bytes free from it: the first offset
    /// aligned where the ranges start `base` bytes into something larger. `None` where there is
    /// none.
    pub(crate) fn take_from(&mut self, len: u64, align: u64, base: u64) -> Option<u64> {
        let (index, at) = self.first_fit(len, align, base)?;
        let (start, end) = self.free[index];
        let stop = at + len;
        match (start < at, stop < end) {
            (false, false) => {
                self.free.remove(index);
            }
            (true, false) => self.free[index] = (start, at),
            (false, true) => self.free[index] = (stop, end),
            (true, true) => {
                self.free[index] = (start, at);
                self.free.insert(index + 1, (stop, end));
            }
        }
        Some(at)
    }

    /// Takes the range `at..at + len` where it lies wholly in one free range: true; false,
    /// changing nothing, where it does not.
    pub(crate) fn take_at(&mut self, at: u64, len: u64) -> bool {
        let Some(stop) = at.checked_add(len) else {
            return false;
        };
        let Some(index) = self
            .free
            .iter()
            .position(|&(start, end)| start <= at && stop <= end)
        else {
            return false;
        };
        let (start, end) = self.free[index];
        match (start < at, stop < end) {
            (false, false) => {
                self.free.remove(index);
            }
            (true, false) => self.free[index] = (start, at),
            (false, true) => self.free[index] = (stop, end),
            (true, true) => {
                self.free[index] = (start, at);
                self.free.insert(index + 1, (stop, end));
            }
        }
        true
    }

    /// Frees `offset..offset + len`, taken before, joining it to the free ranges beside it.
    pub(crate) fn give(&mut self, offset: u64, len: u64) {
        let end = offset + len;
        let index = self.free.partition_point(|&(start, _)| start < offset);
        let before = index > 0 && self.free[index - 1].1 == offset;
        let after = index < self.free.len() && self.free[index].0 == end;
        match (before, after) {
            (true, true) => {
                self.free[index - 1].1 = self.free[index].1;
                self.free.remove(index);
            }
            (true, false) => self.free[index - 1].1 = end,
            (false, true) => self.free[index].0 = offset,
            (false, false) => self.free.insert(index, (offset, end)),
        }
    }

    /// For the tests: the free ranges.
    #[cfg(test)]
    pub(crate) fn free(&self) -> &[(u64, u64)] {
        &self.free
    }
}

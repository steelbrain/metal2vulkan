//! Indices in host memory of the consumer's that draws read again, read from a copy in device
//! memory.
//!
//! On a device without unified memory the pages of an import of host memory (`crate::import`) stay
//! where they are. A draw's index fetch that finds the bytes an earlier draw read a moment ago
//! waits there for another trip over the bus, before the draw's first vertex: on a GeForce RTX
//! 4060 Laptop 0.55 us a draw, for the same 138 indices over and over, where the same indices in a
//! Shared block of the runtime's own take 0.03 us. Nothing the runtime can state of the import or
//! the draw was found to take the wait away (the README has what was measured), so a frame that
//! draws one mesh some thousand times reads its indices from a copy.
//!
//! A copy costs the segment some 8 us of the GPU, once, for the command buffer it lies in and the
//! barrier behind it, and little for each one more. So the first [`AGAIN`] draws of a segment that
//! read again one of the latest [`RECENT`] ranges read the buffer, as every draw does that is the
//! first or second of its range. Past them the third draw of a range in the segment's sight has it
//! copied, and it and the later ones read the copy. Before a copy the bus carried its bytes twice,
//! and the copy saves a third time, so it never carries more than without.
//!
//! The copy goes ahead of the segment's commands, with the copies between buffers that go there
//! ([`Segment::ahead`](crate::command::Segment::ahead), `crate::joined`): behind every command
//! submitted before the segment, whose writes it so reads, and behind the program's own writes,
//! which Metal has made before the commit, or before the event the segment waits for. What it does
//! not see is a write by an earlier command of the same segment, so a draw takes a copy only where
//! every command before it in the segment is known to have written none of the bytes
//! (`Uses::unwritten`); any other reads the buffer itself.

use crate::blit::{CopyRun, Reach};
use crate::buffer::{Buffer, BufferObject};
use crate::command::Building;
use crate::counters::{Metric, Site};
use crate::error::Error;
use crate::memory::{Block, MemoryClass};
use ash::vk;
use std::sync::Arc;

/// The ranges of indices a segment has in sight: the latest its draws read.
const RECENT: usize = 16;

/// The draws of a segment that read a range in its sight again before one has its range copied.
const AGAIN: u32 = 64;

/// The draws of a range that read the buffer before one reads a copy.
const FIRST: u32 = 2;

/// The most bytes of indices a segment copies.
const BYTES: u64 = 16 << 20;

/// The bytes of a block that holds copies, where no copy asks for more.
const BLOCK: u64 = 64 << 10;

/// Where a copy starts in its block: at a multiple of this, which each index size divides.
const ALIGNED: u64 = 16;

/// A place indices are read from: a buffer and the offset there.
type Place = (vk::Buffer, u64);

/// The range of indices a draw reads: its offset and its bytes, and the buffer they lie in.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Range {
    offset: u64,
    bytes: u64,
    buffer: vk::Buffer,
}

/// Where the next draw of a range reads it.
#[derive(Clone, Copy)]
enum Reads {
    /// In the buffer, which so many draws read, [`FIRST`] at most.
    Buffer(u32),
    /// In a copy, which held its bytes as the segment's command buffer had been taken so many
    /// times ([`Uses::taken`](crate::joined::Uses::taken)).
    Copy(Place, u64),
    /// In the buffer from here on: a command wrote the bytes, or no copy has room for them.
    Stays,
}

/// The ranges of indices in the current segment's sight, and its copies.
#[derive(Default)]
pub(crate) struct IndexCopies {
    /// The latest ranges its draws read, [`RECENT`] at most.
    recent: Vec<(Range, Reads)>,
    /// Which of them the last draw read, and which one the next range takes the place of.
    last: usize,
    oldest: usize,
    /// The draws that read one of them in its buffer again, [`AGAIN`] at most.
    again: u32,
    /// The block the next copy goes into, and its bytes taken.
    block: Option<(Arc<Block>, u64)>,
    /// The bytes copied.
    copied: u64,
}

impl IndexCopies {
    /// The segment ends: the next one's copies go ahead of that one. The block goes on, behind
    /// the copies there.
    pub(crate) fn clear(&mut self) {
        self.recent.clear();
        (self.last, self.oldest, self.again, self.copied) = (0, 0, 0, 0);
    }

    /// Whether `range` is in sight: the last draw's from here on, in the place of the oldest where
    /// it was not.
    #[inline]
    fn finds(&mut self, range: Range) -> bool {
        if (self.recent.get(self.last)).is_some_and(|(held, _)| *held == range) {
            return true;
        }
        self.looks_for(range)
    }

    /// [`finds`](Self::finds) for another range than the last draw's.
    #[inline(never)]
    fn looks_for(&mut self, range: Range) -> bool {
        if let Some(at) = self.recent.iter().position(|(held, _)| *held == range) {
            self.last = at;
            return true;
        }
        let first = (range, Reads::Buffer(1));
        if self.recent.len() < RECENT {
            self.recent.reserve_exact(RECENT - self.recent.len());
            self.last = self.recent.len();
            self.recent.push(first);
        } else {
            self.last = self.oldest;
            self.oldest = (self.oldest + 1) % RECENT;
            self.recent[self.last] = first;
        }
        false
    }
}

impl Building {
    /// Where a draw reads the `bytes` bytes of indices it finds at `place` of `buffer`: there, or
    /// in the segment's copy of them, recorded now where this draw is the first to read one.
    /// `listed` is the takings of the segment's command buffer by which every command before the
    /// draw is accounted for ([`Uses`](crate::joined::Uses)), the draw's encoder having written
    /// no memory; `None` where one is not.
    ///
    /// The command buffer keeps `buffer`, and the device has no unified memory.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer of the copies cannot begin.
    #[inline]
    pub(crate) fn index_near(
        &mut self,
        buffer: &Buffer,
        place: Place,
        bytes: u64,
        listed: Option<u64>,
    ) -> Result<Place, Error> {
        if !buffer.is_shared_import() {
            return Ok(place);
        }
        let taken = self.uses().0.taken();
        let range = Range {
            offset: place.1,
            bytes,
            buffer: place.0,
        };
        let copies = &mut self.index_copies;
        if listed != Some(taken) || !copies.finds(range) {
            return Ok(place);
        }
        match &mut copies.recent[copies.last].1 {
            Reads::Copy(copy, at) if *at == taken => Ok(*copy),
            Reads::Stays => Ok(place),
            Reads::Buffer(draws) if *draws < FIRST || copies.again < AGAIN => {
                *draws = FIRST.min(*draws + 1);
                copies.again = AGAIN.min(copies.again + 1);
                Ok(place)
            }
            _ => self.index_copy(buffer, range, taken),
        }
    }

    /// [`index_near`](Self::index_near) for a draw whose range, the last one found, is copied now,
    /// or was before another encoder's commands came.
    #[inline(never)]
    fn index_copy(&mut self, buffer: &Buffer, range: Range, taken: u64) -> Result<Place, Error> {
        let last = self.index_copies.last;
        let found = match self.index_copies.recent[last].1 {
            Reads::Copy(copy, _) => self.index_unwritten(range).then_some(copy),
            _ => self.index_copied(buffer, range)?,
        };
        self.index_copies.recent[last].1 = match found {
            Some(copy) => Reads::Copy(copy, taken),
            None => Reads::Stays,
        };
        Ok(found.unwrap_or((range.buffer, range.offset)))
    }

    /// Whether no command of the segment wrote the bytes of `range`, every one accounted for.
    fn index_unwritten(&mut self, range: Range) -> bool {
        if self.writes_past_kept() {
            return false;
        }
        let (uses, kept) = self.uses();
        let end = range.offset + range.bytes;
        uses.unwritten(kept, (range.buffer, range.offset, end))
    }

    /// Records the copy of `range`, bytes of `source`, ahead of the segment's commands: where it
    /// is; `None` where the draws read the buffer itself.
    fn index_copied(&mut self, source: &Buffer, range: Range) -> Result<Option<Place>, Error> {
        let (from, start, bytes) = (range.buffer, range.offset, range.bytes);
        let goes = bytes <= BYTES - self.index_copies.copied
            && !self.opens_command_buffer()
            // A heap's texture over its bytes may owe moves, whose place among the segments is
            // their own (`crate::alias`).
            && !(source.object().placement()).is_some_and(|place| place.linked())
            && self.index_unwritten(range);
        if !goes {
            return Ok(None);
        }
        let Some((to, at)) = self.index_room(bytes) else {
            return Ok(None);
        };
        let reach = |buffer, start, written| Reach {
            buffer,
            start,
            end: start + bytes,
            written,
        };
        let command = self.copy_ahead([reach(from, start, false), reach(to, at, true)])?;
        let region = vk::BufferCopy::default()
            .src_offset(start)
            .dst_offset(at)
            .size(bytes);
        let core = Arc::clone(self.device.core());
        // SAFETY: the command buffer is recording outside any rendering; the source's bytes lie in
        // `source`, which the caller's draw had the recording keep, and the copy's in a block it
        // keeps, both until it retires, and no other copy writes those.
        unsafe { (core.device).cmd_copy_buffer(command, from, to, &[region]) };
        self.index_copies.copied += bytes;
        self.count(Metric::IndexCopies);
        self.count_by(Metric::IndexCopyBytes, bytes);
        Ok(Some((to, at)))
    }

    /// Room for `bytes` of indices in a block the command buffer keeps; `None` where the device
    /// has no memory for one.
    fn index_room(&mut self, bytes: u64) -> Option<Place> {
        let held = (self.index_copies.block.as_mut())
            .filter(|(block, used)| block.memory.len - used >= bytes);
        let (block, used) = match held {
            Some(held) => held,
            None => {
                let core = Arc::clone(self.device.core());
                let len = bytes.max(BLOCK);
                let memory =
                    (core.take_memory(MemoryClass::Private, len, Site::PrivateTake)).ok()?;
                let block = Arc::new(Block::new(memory, core));
                self.keep_block(&block);
                self.index_copies.block.insert((block, 0))
            }
        };
        let (buffer, base) = block.memory.range(0);
        let at = base + *used;
        *used = (*used + bytes)
            .next_multiple_of(ALIGNED)
            .min(block.memory.len);
        Some((buffer, at))
    }

    /// The command buffer that goes ahead of the current segment's, for a copy that reaches
    /// `sides`, ordered behind those there it meets.
    ///
    /// Err: [`Error::Vulkan`] where that command buffer cannot begin.
    pub(crate) fn copy_ahead(&mut self, sides: [Reach; 2]) -> Result<vk::CommandBuffer, Error> {
        if let Some(run) = &mut self.ahead {
            let command = run.command;
            if !run.takes(sides) {
                // It meets a copy there, or is one range too many: behind them all.
                *run = CopyRun::of(command, sides);
                let core = Arc::clone(self.device.core());
                crate::joined::copies_between(&core.device, command);
                self.count(Metric::BlitBarriers);
            }
            return Ok(command);
        }
        let command = self.begin_ahead()?;
        self.ahead = Some(CopyRun::of(command, sides));
        Ok(command)
    }
}

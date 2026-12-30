//! Shared memory's host coherence: the flushes and invalidates Vulkan asks of mapped memory of a
//! Shared type that is not host-coherent. The README's "Shared memory's coherence" states at which
//! points they are made, over what, and what counts them; this names what holds it.
//!
//! The device's make reads the chosen type's `HOST_COHERENT` flag once ([`Coherence::of`]): where
//! the type is host-coherent, the device holds no [`Coherence`], keeps no ranges and makes neither
//! call.
//!
//! - **Before each submission**, what its command buffers reach is flushed as their commits found
//!   it ([`Ranges::of`]), the bytes each Managed copy-in it carries reads among it
//!   (`crate::capture`).
//! - **Before the host can see the GPU's progress**, what a command buffer may write ([`Writes`])
//!   is flushed, then invalidated ([`Coherence::settle`]). The flush first keeps the host's own
//!   writes to those ranges, which Vulkan leaves undefined when a range written by the host is
//!   invalidated without a flush.
//! - **Around the runtime's own host accesses** of the Shared type, the staging spans of
//!   `replace_region` and `get_bytes`.
//!
//! A texture over a Shared buffer counts as the whole buffer it lies over
//! (`TextureObject::shared_range`), not only its own bytes in it. One in an image of its own needs
//! no rule of its own: the copy back that brings its image to its buffer is owed only by a command
//! of the command buffer that wrote it, which names the texture, and is recorded in that command's
//! segment, before the next command that reaches the buffer or at the segment's end
//! (`crate::over`).
//!
//! A Shared buffer reached only through ranged blits (buffer copies, buffer-texture copies, fills
//! and `copy_indirect_commands_to_buffer`) counts as the byte spans those blits touch
//! (`Building::keep_ranged`), up to [`SEPARATE`] of them apart; one more, or any non-ranged use (a
//! shader binding, `use_resource`, an index or indirect buffer, or a multisample blit), counts as
//! the whole buffer.
//!
//! Ranges are of the pool's Shared allocations and the runtime's own, which it maps whole, widened
//! to whole multiples of the device's `nonCoherentAtomSize`: within a block, since a block starts
//! and ends at multiples of 64 KiB and the atom is a power of two of at most 256. An import is
//! never flushed, and Vulkan maps none of it (`crate::import`).
//!
//! Each flush's bytes are counted once more by its [`Point`], a settle's flush once at its point,
//! and the host time inside each call is read by [`host_time`] at its call and at its return.

use crate::command::{CbInner, END_SEEN};
use crate::device::{lock, Core};
use crate::kept::AddressHasher;
use crate::memory::{Memory, MemoryClass};
use crate::times::host_time;
use ash::vk;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, Weak};

/// The most ranges a call names from an array on the stack; a call naming more collects them.
const ON_STACK: usize = 8;

/// A range of mapped memory: its allocation, and its first and end bytes there, each a multiple
/// of the device's `nonCoherentAtomSize` or the allocation's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Range {
    memory: vk::DeviceMemory,
    start: u64,
    end: u64,
}

impl Range {
    /// The `len` bytes at `offset` of `memory`, widened to whole atoms of `atom` bytes and cut at
    /// `limit`, a multiple of `atom` or the allocation's end; `None` for no bytes.
    pub(crate) fn widened(
        memory: vk::DeviceMemory,
        offset: u64,
        len: u64,
        limit: u64,
        atom: u64,
    ) -> Option<Range> {
        if len == 0 {
            return None;
        }
        Some(Range {
            memory,
            start: offset - offset % atom,
            end: (offset + len).next_multiple_of(atom).min(limit),
        })
    }

    /// Of a block's memory, the `len` bytes at `offset` in the block: where the block is Shared
    /// memory of the pool, which the runtime maps whole; `None` for a Private block, an import's
    /// or an export's, or no bytes.
    pub(crate) fn of_block(memory: &Memory, offset: u64, len: u64, atom: u64) -> Option<Range> {
        if memory.class != MemoryClass::Shared || memory.own.is_some() || memory.mapping.is_none() {
            return None;
        }
        let base = memory.base();
        let len = len.min(memory.len.saturating_sub(offset));
        Range::widened(
            memory.device_memory(),
            base + offset,
            len,
            base + memory.len,
            atom,
        )
    }

    fn bytes(self) -> u64 {
        self.end - self.start
    }

    fn mapped(self) -> vk::MappedMemoryRange<'static> {
        vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(self.start)
            .size(self.end - self.start)
    }
}

/// Puts `ranges` in order, in place, each pair that meets or touches in one allocation made one.
pub(crate) fn merge(ranges: &mut Vec<Range>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        let meets = last.memory == next.memory && next.start <= last.end;
        if meets {
            last.end = last.end.max(next.end);
        }
        meets
    });
}

/// The Shared memory a recording's commands may write, as they name it: a range named again
/// right after itself is held once, and the ranges are merged each time their count reaches a
/// power of two from 64, so a recording that names a few ranges over and over holds each about
/// once.
#[derive(Default)]
pub(crate) struct Writes {
    ranges: Vec<Range>,
}

impl Writes {
    /// A command may write `range`; nothing for `None`.
    fn add(&mut self, range: Option<Range>) {
        let Some(range) = range else {
            return;
        };
        if self.ranges.last() == Some(&range) {
            return;
        }
        let len = self.ranges.len();
        if len >= 64 && len.is_power_of_two() {
            merge(&mut self.ranges);
        }
        self.ranges.push(range);
    }
}

/// The most separate ranges [`Reached`] holds of one buffer, read or written.
pub(crate) const SEPARATE: usize = 64;

/// The bytes of one buffer that ranged accesses name, in order, no two ranges meeting: at most
/// [`SEPARATE`].
#[derive(Debug, Default)]
struct Spans {
    ranges: Vec<Range>,
}

impl Spans {
    /// Puts `range` among them, made one with those it meets or touches: whether it has a place,
    /// which one apart from [`SEPARATE`] others does not.
    fn add(&mut self, range: Range) -> bool {
        let ranges = &mut self.ranges;
        let from = ranges.partition_point(|held| held.end < range.start);
        let meeting = ranges[from..].partition_point(|held| held.start <= range.end);
        if meeting == 0 {
            let place = ranges.len() < SEPARATE;
            if place {
                ranges.insert(from, range);
            }
            return place;
        }
        let last = ranges[from + meeting - 1];
        ranges[from].start = ranges[from].start.min(range.start);
        ranges[from].end = last.end.max(range.end);
        ranges.drain(from + 1..from + meeting);
        true
    }
}

/// What a command buffer reaches of one buffer through ranged accesses (`Building::keep_ranged`).
#[derive(Debug, Default)]
struct Reached {
    /// The buffer is reached whole, by another use of it or by more separate reads than
    /// [`SEPARATE`], and `reads` holds nothing.
    whole: bool,
    /// Its bytes read, where it is not.
    reads: Spans,
    /// The buffer is written whole, by more separate writes than [`SEPARATE`]: the command buffer's
    /// writes hold it, and `writes` nothing.
    written: bool,
    /// Its bytes written, where it is not.
    writes: Spans,
}

/// What a command buffer holds of Shared memory, only where the device's Shared type is not
/// host-coherent ([`Coherence::recording`]): a device whose type is holds none, and its command
/// buffers name no range.
pub(crate) struct Recorded {
    /// The device's `nonCoherentAtomSize`, which its ranges widen to.
    pub(crate) atom: u64,
    /// What its commands may write, as they name it, but for ranged accesses' writes.
    pub(crate) writes: Writes,
    /// What ranged accesses reach of each buffer they name, by the buffer's address
    /// (`Handle::address_of`).
    ranged: HashMap<usize, Reached, BuildHasherDefault<AddressHasher>>,
    /// What its commands reach, as its commit found it: each submission that carries a segment of
    /// it flushes it all first, and its retirement settles what they may write. `None` before its
    /// commit and where it reaches none.
    pub(crate) reach: Option<Arc<Ranges>>,
}

impl Recorded {
    /// A command may write `range`; nothing for `None`.
    pub(crate) fn wrote(&mut self, range: Option<Range>) {
        self.writes.add(range);
    }

    /// The command buffer keeps `buffer` first through a ranged access.
    pub(crate) fn ranged_buffer(&mut self, buffer: usize) {
        self.ranged.entry(buffer).or_default();
    }

    /// The command buffer reaches `buffer` whole: whether ranged accesses reach it too.
    pub(crate) fn whole_buffer(&mut self, buffer: usize) -> bool {
        let Some(reached) = self.ranged.get_mut(&buffer) else {
            return false;
        };
        reached.whole = true;
        reached.reads = Spans::default();
        true
    }

    /// A ranged access may read `range` of `buffer`; nothing for `None`, nor where the command
    /// buffer reaches the buffer whole, as it does from one range past [`SEPARATE`] on.
    pub(crate) fn read_span(&mut self, buffer: usize, range: Option<Range>) {
        let (Some(reached), Some(range)) = (self.ranged.get_mut(&buffer), range) else {
            return;
        };
        if !reached.whole && !reached.reads.add(range) {
            self.whole_buffer(buffer);
        }
    }

    /// A ranged access may write `range` of `buffer`, `whole` of which is its whole range; nothing
    /// for `None`. The buffer is written whole from one range past [`SEPARATE`] on.
    pub(crate) fn wrote_span(
        &mut self,
        buffer: usize,
        range: Option<Range>,
        whole: impl FnOnce() -> Option<Range>,
    ) {
        let Some(range) = range else {
            return;
        };
        // One that no ranged access kept first is reached whole.
        let reached = self.ranged.entry(buffer).or_insert_with(|| Reached {
            whole: true,
            ..Reached::default()
        });
        if !reached.written && !reached.writes.add(range) {
            reached.written = true;
            reached.writes = Spans::default();
            self.writes.add(whole());
        }
    }
}

/// What a committed command buffer's commands reach of Shared memory, merged: every range, which
/// each submission that carries one of its segments flushes first, and those they may write,
/// which the host's sight of their progress settles first ([`Coherence::settle`]).
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Ranges {
    pub(crate) reached: Vec<Range>,
    pub(crate) written: Vec<Range>,
}

impl Ranges {
    /// Of a recording: each buffer and texture it keeps (`kept`), a buffer that ranged accesses
    /// alone reach at the bytes they name (`recorded`), each heap's block it keeps
    /// (`ByKind::blocks`: written, where Shared), each block declared read
    /// (`ByKind::read_blocks`: reached, not written), and what its commands may write
    /// (`recorded`); where a command may write through something other than its bound slots
    /// (`writes_unbound`), every texture over a Shared buffer in an image of its own it keeps
    /// counts as written. `None` where it reaches no Shared memory.
    pub(crate) fn of(
        kept: &crate::kept::ByKind,
        recorded: &Recorded,
        writes_unbound: bool,
    ) -> Option<Ranges> {
        use crate::buffer::BufferObject;
        use crate::kept::Handle;
        use crate::texture::TextureObject;
        let atom = recorded.atom;
        let mut written = recorded.writes.ranges.clone();
        let heaps = (kept.blocks.iter())
            .filter_map(|block| Range::of_block(&block.memory, 0, block.memory.len, atom));
        written.extend(heaps);
        let mut reached = Vec::new();
        for spans in recorded.ranged.values() {
            reached.extend_from_slice(&spans.reads.ranges);
            written.extend_from_slice(&spans.writes.ranges);
        }
        for buffer in kept.buffers.iter() {
            let ranged = (recorded.ranged).get(&<crate::Buffer as Handle>::address_of(buffer));
            if ranged.is_none_or(|spans| spans.whole) {
                reached.extend(buffer.shared_range(atom));
            }
        }
        let read_heaps = (kept.read_blocks.iter())
            .filter_map(|block| Range::of_block(&block.memory, 0, block.memory.len, atom));
        reached.extend(read_heaps);
        for texture in kept.textures.iter() {
            let range = texture.shared_range(atom);
            if writes_unbound && texture.copied_shared() {
                written.extend(range);
            }
            reached.extend(range);
        }
        reached.extend_from_slice(&written);
        if reached.is_empty() {
            return None;
        }
        merge(&mut reached);
        merge(&mut written);
        Some(Ranges { reached, written })
    }
}

/// The device's side of coherence, held only where its Shared type is not host-coherent: the atom
/// ranges widen to, and the written ranges of each command buffer committed and not yet retired
/// that may write Shared memory, which a shared event's signal seen settles.
pub(crate) struct Coherence {
    /// The device's `nonCoherentAtomSize`.
    pub(crate) atom: u64,
    flight: Mutex<Vec<Flying>>,
}

/// A command buffer committed and not yet retired that may write Shared memory
/// ([`Coherence::committed`]).
struct Flying {
    ranges: Weak<Ranges>,
    /// Which command buffer it is: its address, its own while it is in flight.
    command: usize,
}

impl Coherence {
    /// The device's coherence, where its Shared type (`types.shared` of `memory`) lacks
    /// `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`; `None` where it has it. `atom` is the device's
    /// `nonCoherentAtomSize`.
    pub(crate) fn of(
        memory: &vk::PhysicalDeviceMemoryProperties,
        types: crate::floor::MemoryTypes,
        atom: u64,
    ) -> Option<Coherence> {
        let shared = memory.memory_types_as_slice()[types.shared as usize];
        let coherent = (shared.property_flags).contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        (!coherent).then(|| Coherence {
            atom: atom.max(1),
            flight: Mutex::new(Vec::new()),
        })
    }

    /// What a command buffer holds of Shared memory as its recording starts, nothing written yet:
    /// boxed, so a command buffer of a device whose Shared type is host-coherent holds one `None`
    /// pointer in its place.
    pub(crate) fn recording(&self) -> Box<Recorded> {
        Box::new(Recorded {
            atom: self.atom,
            writes: Writes::default(),
            ranged: HashMap::default(),
            reach: None,
        })
    }

    /// The command buffer at `command` committed with `ranges`: while it lives in flight, a shared
    /// event's signal seen settles its written ranges, and so does its own end seen. One that writes
    /// none is not held.
    pub(crate) fn committed(&self, ranges: &Arc<Ranges>, command: usize) {
        if ranges.written.is_empty() {
            return;
        }
        let mut flight = lock(&self.flight);
        flight.retain(|held| held.ranges.strong_count() > 0);
        flight.push(Flying {
            ranges: Arc::downgrade(ranges),
            command,
        });
    }

    /// A command buffer committed with `ranges` retires, before it lets go of the blocks they lie
    /// in: once this returns, no shared event's signal seen settles them. A settle under way
    /// finishes first, as it runs under the same lock ([`signal_seen`](Self::signal_seen)), so
    /// no call names memory a retired command buffer gave back.
    pub(crate) fn retired(&self, ranges: &Arc<Ranges>) {
        if ranges.written.is_empty() {
            return;
        }
        let mut flight = lock(&self.flight);
        flight.retain(|held| {
            held.ranges.strong_count() > 0 && held.ranges.as_ptr() != Arc::as_ptr(ranges)
        });
    }

    /// Before the host sees a value a GPU signal raised: flushes, then invalidates, the written
    /// ranges of every command buffer committed and not yet retired (`settle`), under the lock
    /// that keeps each of them from retiring meanwhile ([`retired`](Self::retired)).
    pub(crate) fn signal_seen(&self, core: &Core) {
        let mut flight = lock(&self.flight);
        flight.retain(|held| held.ranges.strong_count() > 0);
        let mut ranges = Vec::new();
        for held in flight.iter().filter_map(|held| held.ranges.upgrade()) {
            ranges.extend_from_slice(&held.written);
        }
        merge(&mut ranges);
        self.settle(core, Point::EventSeen, &ranges);
    }

    /// Before the host is told that the GPU passed the end of `cb`, which it has
    /// ([`CommandBuffer::reached_end`](crate::CommandBuffer::reached_end)): flushes, then
    /// invalidates, the ranges it may write, and marks its end as seen; nothing where another thread
    /// did. Under the lock that keeps it from retiring meanwhile ([`retired`](Self::retired)), so
    /// its blocks stand. One not held has retired past its own settle, or writes none. Its
    /// retirement settles the ranges once more, and keeps what the host wrote there since: its
    /// flush, ahead of its invalidate, writes those bytes out.
    pub(crate) fn end_seen(&self, core: &Core, cb: &CbInner) {
        let flight = lock(&self.flight);
        if cb.end.load(Ordering::Acquire) == END_SEEN {
            return;
        }
        let command = std::ptr::from_ref(cb) as usize;
        for held in flight.iter().filter(|held| held.command == command) {
            // One whose ranges are gone was another's, at the same address before.
            if let Some(ranges) = held.ranges.upgrade() {
                self.settle(core, Point::Retirement, &ranges.written);
            }
        }
        cb.end.store(END_SEEN, Ordering::Release);
    }

    /// Flushes `ranges` (`vkFlushMappedMemoryRanges`) at `point`, counted and timed; nothing for
    /// none.
    pub(crate) fn flush(&self, core: &Core, point: Point, ranges: &[Range]) {
        if ranges.is_empty() {
            return;
        }
        // SAFETY: each range is of an allocation the runtime maps whole and keeps while the range
        // is named (a block a command buffer or upload keeps, a staging region),
        // its ends at atoms or the allocation's end.
        let (failed, nanos) = with_mapped(ranges, |mapped| unsafe {
            let called = host_time();
            let failed = core.device.flush_mapped_memory_ranges(mapped).is_err();
            (failed, host_time().saturating_sub(called))
        });
        let call = Call::Flush(point);
        core.counters.coherence(call, bytes(ranges), nanos, failed);
    }

    /// Flushes `ranges`, then invalidates them (`vkInvalidateMappedMemoryRanges`), at `point`,
    /// counted and each call timed: the GPU's writes there are visible to the host's reads after
    /// it, and the host's own writes made before it are kept. Nothing for none.
    pub(crate) fn settle(&self, core: &Core, point: Point, ranges: &[Range]) {
        if ranges.is_empty() {
            return;
        }
        // SAFETY: as in `flush`.
        let [(flushed, flush_nanos), (invalidated, invalidate_nanos)] =
            with_mapped(ranges, |mapped| unsafe {
                let called = host_time();
                let flushed = core.device.flush_mapped_memory_ranges(mapped).is_err();
                let returned = host_time();
                let invalidated = core.device.invalidate_mapped_memory_ranges(mapped).is_err();
                let after = host_time();
                [
                    (flushed, returned.saturating_sub(called)),
                    (invalidated, after.saturating_sub(returned)),
                ]
            });
        let bytes = bytes(ranges);
        let counters = &core.counters;
        counters.coherence(Call::Flush(point), bytes, flush_nanos, flushed);
        counters.coherence(Call::Invalidate, bytes, invalidate_nanos, invalidated);
    }
}

/// `call` with `ranges` as Vulkan names them: from an array on the stack for up to [`ON_STACK`]
/// of them, else collected.
fn with_mapped<R>(ranges: &[Range], call: impl FnOnce(&[vk::MappedMemoryRange]) -> R) -> R {
    if ranges.len() <= ON_STACK {
        let mut mapped = [vk::MappedMemoryRange::default(); ON_STACK];
        for (slot, range) in mapped.iter_mut().zip(ranges) {
            *slot = range.mapped();
        }
        return call(&mapped[..ranges.len()]);
    }
    let mapped: Vec<vk::MappedMemoryRange> = ranges.iter().map(|range| range.mapped()).collect();
    call(&mapped)
}

/// Which call was made: a flush at its point, or an invalidate, which only a settle makes, after
/// its flush of the same ranges.
#[derive(Clone, Copy)]
pub(crate) enum Call {
    Flush(Point),
    Invalidate,
}

/// Where a flush, or a settle's flush and invalidate, is made: each counts its bytes in its own
/// field of [`Metrics`](crate::Metrics).
#[derive(Clone, Copy)]
pub(crate) enum Point {
    /// Before a submission, over the Shared memory its command buffers reach and its Managed
    /// copy-ins read (`shared_reach_flushed_bytes`).
    Reach,
    /// As a command buffer retires, over what its commands may write, and as its end is first seen
    /// before that ([`Coherence::end_seen`]) (`shared_retire_flushed_bytes`).
    Retirement,
    /// Before the host sees a shared event's value a GPU signal raised, over what every command
    /// buffer in flight may write (`shared_event_flushed_bytes`).
    EventSeen,
    /// The runtime's own host accesses: `replace_region`'s staging span and `get_bytes`'s staging
    /// span (`shared_staging_flushed_bytes`).
    Staging,
}

/// The bytes `ranges` name.
fn bytes(ranges: &[Range]) -> u64 {
    ranges.iter().map(|range| range.bytes()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes `start` to `end` of an allocation.
    fn range((start, end): (u64, u64)) -> Range {
        Range {
            memory: vk::DeviceMemory::null(),
            start,
            end,
        }
    }

    fn recorded() -> Recorded {
        Recorded {
            atom: 64,
            writes: Writes::default(),
            ranged: HashMap::default(),
            reach: None,
        }
    }

    /// A buffer's ranges are held in order, one that meets or touches others made one with them.
    #[test]
    fn a_buffers_ranges_are_held_in_order_and_made_one_where_they_meet() {
        let mut spans = Spans::default();
        let mut holds = |add: (u64, u64), held: &[(u64, u64)]| {
            assert!(spans.add(range(add)), "{add:?}");
            let held: Vec<Range> = held.iter().copied().map(range).collect();
            assert_eq!(spans.ranges, held, "after {add:?}");
        };
        holds((256, 320), &[(256, 320)]);
        holds((0, 64), &[(0, 64), (256, 320)]);
        holds((512, 576), &[(0, 64), (256, 320), (512, 576)]);
        holds((256, 320), &[(0, 64), (256, 320), (512, 576)]);
        holds((320, 384), &[(0, 64), (256, 384), (512, 576)]);
        holds((192, 256), &[(0, 64), (192, 384), (512, 576)]);
        holds((640, 704), &[(0, 64), (192, 384), (512, 576), (640, 704)]);
        holds((128, 600), &[(0, 64), (128, 600), (640, 704)]);
        holds((0, 1024), &[(0, 1024)]);
    }

    /// A buffer holds [`SEPARATE`] separate ranges read and as many written; one more makes it
    /// reached whole, or written whole, and it holds no range of it from then on.
    #[test]
    fn a_buffer_of_more_separate_ranges_is_reached_or_written_whole() {
        const BUFFER: usize = 0x1000;
        let all = range((0, 1 << 20));
        let nth = |n: usize| range((n as u64 * 128, n as u64 * 128 + 64));
        let mut held = recorded();
        held.ranged_buffer(BUFFER);
        for n in 0..SEPARATE {
            held.read_span(BUFFER, Some(nth(n)));
            held.wrote_span(BUFFER, Some(nth(n)), || {
                unreachable!("{n} ranges have a place")
            });
        }
        let state = |held: &Recorded| {
            let spans = &held.ranged[&BUFFER];
            let counts = [spans.reads.ranges.len(), spans.writes.ranges.len()];
            (spans.whole, spans.written, counts)
        };
        assert_eq!(state(&held), (false, false, [SEPARATE; 2]));
        // One that meets those held has a place still.
        held.read_span(BUFFER, Some(range((0, 192))));
        assert_eq!(state(&held), (false, false, [SEPARATE - 1, SEPARATE]));
        held.read_span(BUFFER, Some(nth(SEPARATE)));
        assert_eq!(state(&held), (false, false, [SEPARATE; 2]));

        for past in 1..200 {
            held.read_span(BUFFER, Some(nth(SEPARATE + past)));
            assert_eq!(state(&held), (true, false, [0, SEPARATE]), "{past} past");
        }
        assert!(held.writes.ranges.is_empty(), "nothing is written whole");
        for past in 0..200 {
            held.wrote_span(BUFFER, Some(nth(SEPARATE + past)), || Some(all));
            assert_eq!(state(&held), (true, true, [0, 0]), "{past} past");
        }
        assert_eq!(held.writes.ranges, [all], "written whole once");
        assert_eq!(held.ranged.len(), 1);
    }

    /// A buffer that ranged accesses reach is reached whole from its first whole use on; one that
    /// they write after a whole use is written at their bytes, and reached whole.
    #[test]
    fn a_whole_use_makes_a_ranged_buffer_reached_whole() {
        let mut held = recorded();
        assert!(!held.whole_buffer(0x1000), "no ranged access reaches it");
        held.ranged_buffer(0x1000);
        held.read_span(0x1000, Some(range((0, 64))));
        assert!(held.whole_buffer(0x1000) && held.ranged[&0x1000].whole);
        held.ranged_buffer(0x1000);
        held.read_span(0x1000, Some(range((0, 64))));
        assert!(
            held.ranged[&0x1000].whole,
            "a later ranged access leaves it"
        );
        assert!(held.ranged[&0x1000].reads.ranges.is_empty());

        held.read_span(0x2000, Some(range((0, 64))));
        assert!(!held.ranged.contains_key(&0x2000), "kept whole first");
        held.wrote_span(0x2000, Some(range((0, 64))), || unreachable!("one range"));
        assert!(held.ranged[&0x2000].whole && !held.ranged[&0x2000].written);
        assert_eq!(held.ranged[&0x2000].writes.ranges, [range((0, 64))]);
    }
}

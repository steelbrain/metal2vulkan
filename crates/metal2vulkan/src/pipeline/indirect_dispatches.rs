//! The records of an indirect command buffer of dispatches under the identity domains: what a
//! consumer's encoding or a kernel's (`lower::access::icb`) writes, one record a command, and what
//! its execution reads: the workgroup
//! counts of its `vkCmdDispatchIndirect`, by the device, and the rest, by the command's kernel,
//! lowered under `LoweringInputs::indirect_records`.
//!
//! The buffer's memory starts with the header a buffer of draws has
//! ([`IndirectDrawLayout::header`](super::IndirectDrawLayout::header)'s fields: the capacity, the
//! kernel buffer slots a command holds, its threadgroup memory lengths, the stride, and the nil
//! buffer's address twice). Command
//! `i` starts at `HEADER_BYTES + i * stride`: each slot's word (the `SlotGuestBase` form of the
//! buffer's address), then the dispatch, then the lengths, which no kernel reads: a consumer that
//! does not know what a function gave a command finds them there, as it finds the threadgroup's
//! size in the region.
//!
//! A command's kernel is its pipeline state's. Its record names the state by a word alone
//! ([`IndirectDispatchLayout::state`]): the consumer binds the pipelines, and where a function chose
//! a command's state, or may have copied one, runs the commands once under each it may have. A
//! kernel that does not observe its threadgroup partition runs in tiles of the grid
//! (`RuntimeFact::GridTiles`), any other at the command's threadgroup size. So a dispatch is there
//! in both forms, each its workgroup counts and its region (`PushField::DispatchRegion`'s bytes),
//! and the consumer runs the one its kernel takes ([`IndirectDispatchLayout::push_word`]). A reset
//! command's counts are 0 in both, which dispatches nothing.

use super::IndirectDrawLayout;

/// The bytes of a command past its slots' words: the counts of the tiles and of the threadgroups,
/// each a `VkDispatchIndirectCommand` and the word of the command's pipeline state, then their
/// regions, 32 bytes each, then the stage-in region, 24.
const TAIL_BYTES: u32 = 16 + 16 + 32 + 32 + 24;

/// Where each field of a command lies, for a buffer of `slots` kernel buffer slots per command
/// (Metal's `maxKernelBufferBindCount`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndirectDispatchLayout {
    slots: u32,
    lengths: u32,
}

impl IndirectDispatchLayout {
    /// The header's bytes, a buffer of draws' own.
    pub const HEADER_BYTES: u32 = IndirectDrawLayout::HEADER_BYTES;
    /// The bytes of a slot's word.
    pub const SLOT_BYTES: u32 = IndirectDrawLayout::SLOT_BYTES;
    /// The most buffer slots a command holds: Metal's buffer indices below 31.
    pub const MAX_SLOTS: u32 = IndirectDrawLayout::MAX_SLOTS;

    /// The most threadgroup memory lengths a command holds: Metal's indices below 31.
    pub const MAX_LENGTHS: u32 = 31;
    /// The offset in the header of the threadgroup memory lengths a command holds.
    pub(crate) const LENGTHS_AT: u32 = IndirectDrawLayout::FRAGMENT_SLOTS_AT;

    /// The bytes of a command past its slots' words, up to its lengths.
    pub(crate) const PAST_SLOTS: u32 = TAIL_BYTES;
    /// The offset past a command's slot words of the tiles' counts, the threadgroups' after them.
    pub(crate) const TILES_PAST_SLOTS: u32 = 0;
    /// The offset past a command's slot words of the threadgroups' counts.
    pub(crate) const GROUPS_PAST_SLOTS: u32 = 16;
    /// The offset past the counts of either form of the command's pipeline state's word.
    pub(crate) const STATE_PAST_COUNTS: u32 = 12;
    /// The offset past a command's slot words of the tiles' region.
    pub(crate) const TILE_REGION_PAST_SLOTS: u32 = 32;
    /// The offset past a command's slot words of the threadgroups' region.
    pub(crate) const REGION_PAST_SLOTS: u32 = 64;
    /// The offset past a command's slot words of its stage-in region.
    pub(crate) const STAGE_IN_REGION_PAST_SLOTS: u32 = 96;
    /// The bit of [`Self::push_word`] set for a dispatch in tiles.
    pub(crate) const TILES_BIT: u32 = 24;

    /// The layout of commands holding `slots` slots; `None` past [`Self::MAX_SLOTS`].
    pub fn new(slots: u32) -> Option<IndirectDispatchLayout> {
        (slots <= Self::MAX_SLOTS).then_some(IndirectDispatchLayout { slots, lengths: 0 })
    }

    /// The same, of commands that hold a threadgroup memory length at each of `indices` indices
    /// (Metal's `maxKernelThreadgroupMemoryBindCount`), [`Self::MAX_LENGTHS`] at most.
    pub fn with_lengths(self, indices: u32) -> IndirectDispatchLayout {
        IndirectDispatchLayout {
            lengths: indices.min(Self::MAX_LENGTHS),
            ..self
        }
    }

    /// The kernel buffer slots a command holds.
    pub fn slots(self) -> u32 {
        self.slots
    }

    /// The threadgroup memory lengths a command holds.
    pub fn lengths(self) -> u32 {
        self.lengths
    }

    /// The bytes of one command, a multiple of 8, at most 496.
    pub fn stride(self) -> u32 {
        self.length(self.lengths.next_multiple_of(2))
    }

    /// The offset in a command of its threadgroup memory length at `index`
    /// (`setThreadgroupMemoryLength:atIndex:`), a `u32` of bytes as the call stated it, 0 where none
    /// did.
    pub fn length(self, index: u32) -> u32 {
        Self::SLOT_BYTES * self.slots + TAIL_BYTES + 4 * index
    }

    /// The offset in a command of slot `slot`'s word.
    pub fn slot(self, slot: u32) -> u32 {
        Self::SLOT_BYTES * slot
    }

    /// The offset in a command of its `VkDispatchIndirectCommand`: of the tiles that cover its
    /// grid where `tiles`, else of its threadgroups.
    pub fn counts(self, tiles: bool) -> u32 {
        let past = match tiles {
            true => Self::TILES_PAST_SLOTS,
            false => Self::GROUPS_PAST_SLOTS,
        };
        Self::SLOT_BYTES * self.slots + past
    }

    /// The offset in a command of the word of its pipeline state, beside the counts of its tiles
    /// where `tiles`, else of its threadgroups; both hold it. It is the low 32 bits of the state's
    /// `gpuResourceID`, which the consumer numbers its states by, none of them 0: what the
    /// consumer's encoding or a kernel's (`compute_command::set_compute_pipeline_state`) wrote,
    /// 0 in a command reset.
    pub fn state(self, tiles: bool) -> u32 {
        self.counts(tiles) + Self::STATE_PAST_COUNTS
    }

    /// The offset in a command of the region its kernel reads (`PushField::DispatchRegion`'s 32
    /// bytes): of the tiles that cover its grid where `tiles`, else of its threadgroups.
    pub fn region(self, tiles: bool) -> u32 {
        let past = match tiles {
            true => Self::TILE_REGION_PAST_SLOTS,
            false => Self::REGION_PAST_SLOTS,
        };
        Self::SLOT_BYTES * self.slots + past
    }

    /// The offset in a command of its stage-in region, the 24 bytes a kernel reads at
    /// `PushField::StageInRegionAddress`: its origin `xyz`, then its size `xyz`.
    pub fn stage_in_region(self) -> u32 {
        Self::SLOT_BYTES * self.slots + Self::STAGE_IN_REGION_PAST_SLOTS
    }

    /// The word a consumer pushes at `PushField::IndirectLayout`: the slot words of a command in
    /// bits 0 to 7; the slots it binds itself in bits 8 to 15, none where the buffer inherits the
    /// encoder's (`inheritBuffers`); and bit 24 for a command it dispatches in tiles.
    pub fn push_word(self, inherits_buffers: bool, tiles: bool) -> u32 {
        let own = match inherits_buffers {
            true => 0,
            false => self.slots << IndirectDrawLayout::PUSHED_BITS,
        };
        self.slots | own | u32::from(tiles) << Self::TILES_BIT
    }

    /// The offset in the buffer's memory of command `command`.
    pub fn command(self, command: u32) -> u64 {
        u64::from(Self::HEADER_BYTES) + u64::from(command) * u64::from(self.stride())
    }

    /// The bytes of a buffer of `capacity` commands.
    pub fn bytes(self, capacity: u32) -> u64 {
        self.command(capacity)
    }

    /// The header of a buffer of `capacity` commands whose nil buffer's address is `nil_address`.
    pub fn header(self, capacity: u32, nil_address: u64) -> [u8; Self::HEADER_BYTES as usize] {
        let mut header = [0; Self::HEADER_BYTES as usize];
        for (at, word) in [
            (IndirectDrawLayout::CAPACITY_AT, capacity),
            (IndirectDrawLayout::VERTEX_SLOTS_AT, self.slots),
            (Self::LENGTHS_AT, self.lengths),
            (IndirectDrawLayout::STRIDE_AT, self.stride()),
        ] {
            header[at as usize..][..4].copy_from_slice(&word.to_le_bytes());
        }
        for at in [
            IndirectDrawLayout::RESET_INDEX_AT,
            IndirectDrawLayout::NIL_AT,
        ] {
            header[at as usize..][..8].copy_from_slice(&nil_address.to_le_bytes());
        }
        header
    }

    /// A command as a reset leaves it: every slot's word `slot_word`, and a dispatch of nothing.
    pub fn reset_command(self, slot_word: u64) -> Vec<u8> {
        let mut command = vec![0; self.stride() as usize];
        for slot in 0..self.slots {
            let at = self.slot(slot) as usize;
            command[at..at + 8].copy_from_slice(&slot_word.to_le_bytes());
        }
        command
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three slots: a command of 144 bytes, its fields in order, none over another.
    #[test]
    fn a_command_places_its_fields_in_order() {
        let layout = IndirectDispatchLayout::new(3).expect("a layout");
        assert_eq!(layout.stride(), 24 + 120);
        assert_eq!((layout.slot(0), layout.slot(2)), (0, 16));
        assert_eq!((layout.counts(true), layout.counts(false)), (24, 40));
        assert_eq!((layout.state(true), layout.state(false)), (36, 52));
        assert_eq!((layout.region(true), layout.region(false)), (56, 88));
        assert_eq!(layout.stage_in_region(), 120);
        assert_eq!(layout.command(2), 32 + 2 * 144);
        assert_eq!(layout.bytes(2), layout.command(2));
        assert_eq!(layout.push_word(false, true), 3 | 3 << 8 | 1 << 24);
        assert_eq!(layout.push_word(true, false), 3);
        let most = IndirectDispatchLayout::MAX_SLOTS;
        assert_eq!(
            IndirectDispatchLayout::new(most).map(IndirectDispatchLayout::stride),
            Some(368)
        );
        assert_eq!(IndirectDispatchLayout::new(most + 1), None);
        // Three lengths, in 16 bytes.
        let lengths = layout.with_lengths(3);
        assert_eq!((lengths.lengths(), layout.lengths()), (3, 0));
        assert_eq!((lengths.length(0), lengths.length(2)), (144, 152));
        assert_eq!(lengths.stride(), 160);
        assert_eq!(lengths.stage_in_region(), layout.stage_in_region());
        let all = IndirectDispatchLayout::new(most).map(|layout| layout.with_lengths(u32::MAX));
        assert_eq!(
            all.map(|all| (all.lengths(), all.stride())),
            Some((31, 496))
        );
    }

    /// The header is read at a buffer of draws' places, and a reset command dispatches nothing.
    #[test]
    fn the_header_and_a_reset_command_hold_their_words() {
        let layout = IndirectDispatchLayout::new(2).expect("a layout");
        let header = layout.header(9, 0x0fed_cba9_8765_4320);
        let word = |at: u32| u32::from_le_bytes(header[at as usize..][..4].try_into().unwrap());
        assert_eq!(
            [
                word(IndirectDrawLayout::CAPACITY_AT),
                word(IndirectDrawLayout::VERTEX_SLOTS_AT),
                word(IndirectDrawLayout::FRAGMENT_SLOTS_AT),
                word(IndirectDrawLayout::STRIDE_AT),
            ],
            [9, 2, 0, 16 + 120]
        );
        let nil = IndirectDrawLayout::NIL_AT as usize;
        assert_eq!(header[nil..nil + 8], 0x0fed_cba9_8765_4320u64.to_le_bytes());
        let lengths = layout.with_lengths(5).header(9, 0);
        let at = IndirectDispatchLayout::LENGTHS_AT as usize;
        assert_eq!(lengths[at..at + 4], 5u32.to_le_bytes());
        let reset = layout.reset_command(0x40);
        assert_eq!(reset.len(), layout.stride() as usize);
        assert_eq!(reset[..8], 0x40u64.to_le_bytes());
        assert!(reset[16..].iter().all(|&byte| byte == 0));
    }
}

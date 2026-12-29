//! The records of an indirect command buffer of mesh draws under the identity domains: what a
//! consumer's or a function's encoding writes, one record a command, and what its execution reads:
//! the workgroup counts of its `vkCmdDrawMeshTasksIndirectEXT`, by the device, the grid, by the
//! pipeline's launcher or its object function (`PushField::GroupCountsAddress`), and the rest, by
//! the command's object, mesh and fragment functions, lowered under `LoweringInputs::mesh_records`.
//!
//! The buffer's memory starts with the header a buffer of draws has
//! ([`IndirectDrawLayout::header`](super::IndirectDrawLayout::header)'s fields), of no vertex slots
//! and with a mark in the reset index address's place, by which a function that encodes a
//! mesh draw tells it from a buffer of other commands, whose address there is a multiple of 4.
//! Command `i` starts at `HEADER_BYTES + i * stride`: the object and the mesh function's regions,
//! then each slot's word (the `SlotGuestBase` form of the buffer's address), the object function's,
//! then the mesh's, then the fragment's, then the draw's counts. The fragment's words and the draw
//! lie where a buffer of draws has them, so that a function's `set_fragment_buffer` and `reset`,
//! which do not say what the command draws, write either buffer alike: a reset's zeros are the
//! draw's counts. The strips' words are past the last command here too, for the same reason, and no
//! execution reads them.
//!
//! Whether a command's pipeline state has an object function its record does not hold, as the
//! state may be the executing encoder's. So a draw is there in both forms: with one its counts are
//! the object threadgroups the device launches and the function's grid, and without one the
//! launcher's one workgroup, whose grid the mesh threadgroups' counts are
//! ([`IndirectMeshLayout::draw`], [`IndirectMeshLayout::grid`]). A reset command's counts are 0 in
//! each, which draws nothing.

use super::IndirectDrawLayout;

/// The bytes of the two regions a command starts with.
const REGION_BYTES: u32 = 2 * 32;

/// The bytes of a draw's counts: those of its object threadgroups, of its launcher's and of its
/// mesh threadgroups, each a `VkDrawMeshTasksIndirectCommandEXT`.
const COUNT_BYTES: u32 = 3 * 12;

/// Where each field of a command lies, for a buffer of the buffer slots its commands hold
/// (Metal's `maxObjectBufferBindCount`, `maxMeshBufferBindCount` and `maxFragmentBufferBindCount`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndirectMeshLayout {
    slots: [u32; 3],
}

const _: () =
    assert!(IndirectMeshLayout::COUNTS_PAST_SLOTS + COUNT_BYTES <= IndirectDrawLayout::TAIL_BYTES);

impl IndirectMeshLayout {
    /// The header's bytes, a buffer of draws' own.
    pub const HEADER_BYTES: u32 = IndirectDrawLayout::HEADER_BYTES;
    /// The bytes of a slot's word.
    pub const SLOT_BYTES: u32 = IndirectDrawLayout::SLOT_BYTES;
    /// The bytes that each command has past the last one: a draw's, which a function may write.
    pub const STRIP_BYTES: u32 = IndirectDrawLayout::STRIP_BYTES;
    /// The most buffer slots a command holds of a function: Metal's buffer indices below 31.
    pub const MAX_SLOTS: u32 = IndirectDrawLayout::MAX_SLOTS;
    /// The bytes of the regions a command starts with: what a direct draw of a state made for
    /// indirect command buffers holds for its functions to read, with a layout word of 0.
    pub const REGION_BYTES: u32 = REGION_BYTES;
    /// The bytes of a draw's counts.
    pub const COUNT_BYTES: u32 = COUNT_BYTES;

    /// Where the counts lie past a command's slot words: over the words of the indexed and of the
    /// plain draw that a reset of a buffer of draws makes 0.
    pub(crate) const COUNTS_PAST_SLOTS: u32 = 28;
    /// The bit that marks a buffer of mesh draws, in the word at its header's reset index address.
    /// The slots its commands hold are above it: the object function's from [`Self::SLOTS_FROM`]
    /// on, then the mesh's, [`Self::SLOTS_BITS`] each.
    pub(crate) const MARK: u32 = 1;
    /// The first bit of the mark's word that holds slots.
    pub(crate) const SLOTS_FROM: u32 = 8;
    /// The bits of each count of slots.
    pub(crate) const SLOTS_BITS: u32 = 8;
    /// The offsets of the object and the mesh function's regions.
    pub(crate) const REGIONS: [u32; 2] = [0, 32];

    /// The layout of commands holding `slots` slots of the object, the mesh and the fragment
    /// function; `None` past [`Self::MAX_SLOTS`] of one.
    pub fn new(slots: [u32; 3]) -> Option<IndirectMeshLayout> {
        (slots.iter().all(|&of| of <= Self::MAX_SLOTS)).then_some(IndirectMeshLayout { slots })
    }

    /// The buffer slots a command holds of the object, the mesh and the fragment function.
    pub fn slots(self) -> [u32; 3] {
        self.slots
    }

    /// The bytes of one command, a multiple of 8, at most 872.
    pub fn stride(self) -> u32 {
        self.past_slots() + IndirectDrawLayout::TAIL_BYTES
    }

    /// The offset in a command of the word of slot `slot` of function `of`: 0 the object function's,
    /// 1 the mesh's, 2 the fragment's.
    pub fn slot(self, of: usize, slot: u32) -> u32 {
        let before: u32 = self.slots[..of].iter().sum();
        REGION_BYTES + Self::SLOT_BYTES * (before + slot)
    }

    /// The offset in a command of the first byte past its slots' words.
    fn past_slots(self) -> u32 {
        REGION_BYTES + Self::SLOT_BYTES * self.slots.iter().sum::<u32>()
    }

    /// The offset in a command of its draw's counts ([`count_bytes`](Self::count_bytes)).
    pub fn counts(self) -> u32 {
        self.past_slots() + Self::COUNTS_PAST_SLOTS
    }

    /// The offset in a command of its `VkDrawMeshTasksIndirectCommandEXT`: its object threadgroups
    /// for a state with an object function, else its launcher's one workgroup.
    pub fn draw(self, object: bool) -> u32 {
        match object {
            true => self.counts(),
            false => self.counts() + 12,
        }
    }

    /// The offset in a command of the counts `PushField::GroupCountsAddress` names: its object
    /// threadgroups for a state with an object function, else its mesh threadgroups.
    pub fn grid(self, object: bool) -> u32 {
        match object {
            true => self.counts(),
            false => self.counts() + 24,
        }
    }

    /// The word a consumer pushes at `PushField::IndirectLayout`: the slots a command binds itself,
    /// the object function's in bits 0 to 7, the mesh's in bits 8 to 15 and the fragment's in bits
    /// 16 to 23, none where the buffer inherits the encoder's (`inheritBuffers`).
    pub fn push_word(self, inherits_buffers: bool) -> u32 {
        let [object, mesh, fragment] = self.slots;
        let bits = IndirectDrawLayout::PUSHED_BITS;
        match inherits_buffers {
            true => 0,
            false => object | mesh << bits | fragment << (2 * bits),
        }
    }

    /// The offset in the buffer's memory of command `command`.
    pub fn command(self, command: u32) -> u64 {
        u64::from(Self::HEADER_BYTES) + u64::from(command) * u64::from(self.stride())
    }

    /// The offset in the memory of a buffer of `capacity` commands of command `command`'s
    /// [`Self::STRIP_BYTES`], past the last command, a multiple of 8.
    pub fn strips(self, capacity: u32, command: u32) -> u64 {
        self.command(capacity) + u64::from(command) * u64::from(Self::STRIP_BYTES)
    }

    /// The bytes of a buffer of `capacity` commands.
    pub fn bytes(self, capacity: u32) -> u64 {
        self.strips(capacity, capacity)
    }

    /// The offset in the memory of a buffer of `capacity` commands of the word of command `command`'s
    /// pipeline state, as [`IndirectDrawLayout::state`] has it.
    pub fn state(self, capacity: u32, command: u32) -> u64 {
        self.strips(capacity, command) + u64::from(IndirectDrawLayout::STATE_OF_STRIPS)
    }

    /// The header of a buffer of `capacity` commands whose nil buffer's address is `nil_address`.
    pub fn header(self, capacity: u32, nil_address: u64) -> [u8; Self::HEADER_BYTES as usize] {
        let mut header = [0; Self::HEADER_BYTES as usize];
        let [object, mesh, fragment] = self.slots;
        let slots = object | mesh << Self::SLOTS_BITS;
        for (at, word) in [
            (IndirectDrawLayout::CAPACITY_AT, capacity),
            (IndirectDrawLayout::FRAGMENT_SLOTS_AT, fragment),
            (IndirectDrawLayout::STRIDE_AT, self.stride()),
            (
                IndirectDrawLayout::RESET_INDEX_AT,
                Self::MARK | slots << Self::SLOTS_FROM,
            ),
        ] {
            header[at as usize..][..4].copy_from_slice(&word.to_le_bytes());
        }
        let at = IndirectDrawLayout::NIL_AT as usize;
        header[at..at + 8].copy_from_slice(&nil_address.to_le_bytes());
        header
    }

    /// The [`REGION_BYTES`](Self::REGION_BYTES) a command starts with: its object function's region,
    /// then its mesh function's (`PushField::DispatchRegion`'s 32 bytes each).
    pub fn region_bytes(regions: [[u8; 32]; 2]) -> [u8; REGION_BYTES as usize] {
        let mut bytes = [0; REGION_BYTES as usize];
        for (at, region) in Self::REGIONS.into_iter().zip(regions) {
            bytes[at as usize..][..32].copy_from_slice(&region);
        }
        bytes
    }

    /// The counts of a command that draws `object` object threadgroups for a state with an object
    /// function and `mesh` mesh threadgroups for one without.
    pub fn count_bytes(object: [u32; 3], mesh: [u32; 3]) -> [u8; COUNT_BYTES as usize] {
        let mut bytes = [0; COUNT_BYTES as usize];
        let launcher = [u32::from(!mesh.contains(&0)); 3];
        let words = [object, launcher, mesh].into_iter().flatten();
        for (at, count) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *at = count.to_le_bytes();
        }
        bytes
    }

    /// A command as a reset leaves it: every slot's word `slot_word`, and a draw of nothing.
    pub fn reset_command(self, slot_word: u64) -> Vec<u8> {
        let mut command = vec![0; self.stride() as usize];
        let slots = REGION_BYTES as usize..self.past_slots() as usize;
        for word in command[slots].as_chunks_mut::<8>().0 {
            *word = slot_word.to_le_bytes();
        }
        command
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slots of three functions: a command's fields in order, none over another.
    #[test]
    fn a_command_places_its_fields_in_order() {
        let layout = IndirectMeshLayout::new([1, 2, 3]).expect("a layout");
        assert_eq!(layout.stride(), 64 + 48 + 64);
        assert_eq!(
            [layout.slot(0, 0), layout.slot(1, 1), layout.slot(2, 2)],
            [64, 80, 104]
        );
        assert_eq!((layout.draw(true), layout.draw(false)), (140, 152));
        assert_eq!((layout.grid(true), layout.grid(false)), (140, 164));
        assert_eq!(layout.command(2), 32 + 2 * 176);
        assert_eq!(layout.strips(2, 1), 32 + 2 * 176 + 16);
        assert_eq!(layout.state(2, 1), layout.strips(2, 1) + 8);
        assert_eq!(layout.bytes(2), 32 + 2 * 192);
        assert_eq!(layout.push_word(false), 1 | 2 << 8 | 3 << 16);
        assert_eq!(layout.push_word(true), 0);
        let most = IndirectMeshLayout::MAX_SLOTS;
        assert_eq!(
            IndirectMeshLayout::new([most; 3]).map(IndirectMeshLayout::stride),
            Some(872)
        );
        assert_eq!(IndirectMeshLayout::new([0, most + 1, 0]), None);
    }

    /// The words of `bytes`.
    fn words(bytes: &[u8]) -> Vec<u32> {
        (bytes.as_chunks::<4>().0.iter())
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }

    /// A draw holds its counts in each form, the launcher's one workgroup where there is a mesh
    /// grid to launch, and a reset command nothing but its slots' words.
    #[test]
    fn a_draw_and_a_reset_command_hold_their_words() {
        let regions = IndirectMeshLayout::region_bytes([[0x11; 32], [0x22; 32]]);
        assert_eq!((regions[0], regions[31]), (0x11, 0x11));
        assert_eq!((regions[32], regions[63]), (0x22, 0x22));
        let counts = words(&IndirectMeshLayout::count_bytes([2, 3, 4], [5, 6, 7]));
        assert_eq!(counts, [2, 3, 4, 1, 1, 1, 5, 6, 7]);
        let empty = words(&IndirectMeshLayout::count_bytes([1, 1, 1], [0, 1, 1]));
        assert_eq!(empty[3..6], [0; 3]);
        let layout = IndirectMeshLayout::new([1, 0, 1]).expect("a layout");
        let reset = layout.reset_command(0x40);
        assert_eq!(reset.len(), layout.stride() as usize);
        assert_eq!(reset[64..80], [0x40u64.to_le_bytes(); 2].concat());
        let rest = reset[..64].iter().chain(&reset[80..]);
        assert!(rest.into_iter().all(|&byte| byte == 0));
        let header = words(&layout.header(9, 0x40));
        assert_eq!(header, [9, 0, 1, 144, 1 | 1 << 8, 0, 0x40, 0]);
    }

    /// What a function that does not know which commands a buffer holds writes of one of either
    /// kind lies in a mesh command: a fragment buffer's word at its slot's, and a reset's zeros
    /// over its counts.
    #[test]
    fn a_command_of_draws_and_one_of_mesh_draws_agree() {
        let mesh = IndirectMeshLayout::new([2, 1, 3]).expect("a layout");
        let draws = IndirectDrawLayout::new(0, 3).expect("a layout");
        let before = mesh.stride() - draws.stride();
        assert_eq!(mesh.slot(2, 1), before + draws.fragment_slot(1));
        let reset = draws.reset_command(u64::MAX, u64::MAX);
        let counts = (mesh.counts() - before) as usize;
        let bytes = IndirectMeshLayout::COUNT_BYTES as usize;
        assert!(reset[counts..counts + bytes].iter().all(|&byte| byte == 0));
        assert_eq!(
            IndirectMeshLayout::STRIP_BYTES,
            IndirectDrawLayout::STRIP_BYTES
        );
        let mark = IndirectDrawLayout::RESET_INDEX_AT as usize;
        assert_eq!(mesh.header(1, 0x40)[mark] & 1, 1);
        assert_eq!(draws.header(1, 0x40, 0x40)[mark] & 1, 0);
    }
}

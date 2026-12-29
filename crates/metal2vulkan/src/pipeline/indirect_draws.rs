//! The records of an indirect command buffer of plain, indexed, patch or indexed patch draws under
//! the identity
//! domains: what a kernel's encoding writes (the lowering of `render_command`'s setters, draws and
//! reset) and what a consumer's execution reads, one `VkIndirectCommandsLayoutEXT` sequence per
//! command. Every kind of buffer takes the same records, so an encoding writes one shape whatever
//! buffer it reaches.
//!
//! The buffer's memory starts with a header of [`IndirectDrawLayout::HEADER_BYTES`]: its capacity, the vertex and the
//! fragment buffer slots each command holds, the stride (a `u32` each), the index address a reset
//! command binds and the nil buffer's address, which an encoding writes for a nil buffer (a `u64`
//! each). Command `i` starts at `HEADER_BYTES + i * stride`, every field at
//! the offset its [`IndirectDrawLayout`] names: each slot's word (the `SlotGuestBase` form of the
//! buffer's address, the address less 2^31), the attribute stride of each vertex slot (a `u32`)
//! between the vertex and the fragment slots' words where the buffer takes strides
//! (`supportDynamicAttributeStride`), the index buffer token's data
//! (`VkBindIndexBufferIndirectCommandEXT`: the indices' address, their bytes and their
//! `VkIndexType`), an indexed patch draw's control-point indices' address (a `u64`), a patch draw's
//! factor scale and its count of control points ([`IndirectDrawLayout::patch_word`]), whose place the
//! sequence index token shares, the indexed draw's `VkDrawIndexedIndirectCommand`, and
//! a plain draw's `VkDrawIndirectCommand` past it, at a place of its own, so that a buffer of plain
//! and indexed draws executes each kind through a layout of its own over the same commands: each
//! draw's encoding writes its own arguments and a count of 0 at the other kind's place, which that
//! kind's layout reads as a draw of nothing, and a plain draw's writes a reset's index token
//! ([`IndirectDrawLayout::RESET_INDEX_AT`]), which the indexed layout binds. In a buffer of patch draws the draw's
//! `VkDrawIndirectCommand` (the patch count, the instances, the patch start and the base instance)
//! lies at the indexed draw's place, which a patch draw's execution never shares with an indexed
//! draw's (a pipeline draws patches or not), and the index token's 16 bytes hold the patch draw's
//! tessellation factors' address and its patch indices' address (a `u64` each, the second 0 for a
//! draw without them), which an execution pushes where the pipeline's control stage reads them; a
//! buffer of indexed patch draws holds the same and its control-point indices' address too, which
//! an execution pushes as well. A patch draw's factor scale is the value the control stage
//! multiplies its factors by (`bind::tessellation_factor_scale` of the encoding's, 1 where it states
//! none); an encoding whose scale draws no patch writes 1 and no instances. The control points of
//! each patch, the call's own, lie in the same word, and a function that states no count of them
//! reads it there. A plain and
//! an indexed draw's encoding write a word (a `u32`) for each primitive type, 1 for the one the
//! draw names ([`IndirectDrawLayout::draws`]): the lists' in the places of the control-point
//! indices and of the factor scale, and the strips' past the last command, where the
//! [`IndirectDrawLayout::STRIP_BYTES`] of each command follow one another. The word of a command's
//! pipeline state ([`IndirectDrawLayout::state`]) lies there too.
//! Every field an execution reads as a token lies before the draw, which a command layout's token
//! order asks (each token's offset at or past the one before it,
//! `VUID-VkIndirectCommandsLayoutCreateInfoEXT-pTokens-11103`, the draw token last,
//! `VUID-VkIndirectCommandsLayoutCreateInfoEXT-pTokens-11100`). A buffer's `gpuResourceID` is the
//! address of its header.

use crate::metal::PrimitiveType;

/// The index token's data, the control-point indices' address, the factor scale, the indexed (or
/// patch) draw's arguments and the plain draw's.
const TAIL_BYTES: u32 = 16 + 8 + 4 + 20 + 16;

// A slot count and a record's slot words fit their bits of the pushed word.
const _: () = assert!(
    2 * IndirectDrawLayout::MAX_SLOTS + IndirectDrawLayout::MAX_SLOTS.div_ceil(2)
        < 1 << IndirectDrawLayout::PUSHED_BITS
        && 3 * IndirectDrawLayout::PUSHED_BITS <= IndirectDrawLayout::INDEXED_BIT
);

/// Where each field of a command lies, for a buffer of `vertex_slots` vertex and
/// `fragment_slots` fragment buffer slots per command (Metal's `maxVertexBufferBindCount` and
/// `maxFragmentBufferBindCount`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndirectDrawLayout {
    /// The slots' words of a command, its strides' among them, its vertex slots and its fragment
    /// slots, [`Self::PUSHED_BITS`] each from bit 0 up: what [`Self::push_word`] pushes, and one word
    /// for a consumer that finds an execution's pipelines and layouts by the layout to hash.
    counts: u32,
}

/// Where the word of a primitive type lies ([`IndirectDrawLayout::draws`]).
pub(crate) enum TypeWord {
    /// So many bytes past the command's slot words.
    PastSlots(u32),
    /// So many bytes into the command's [`IndirectDrawLayout::STRIP_BYTES`].
    OfStrips(u32),
}

/// Where the word of `primitive_type` lies.
pub(crate) const fn type_word(primitive_type: PrimitiveType) -> TypeWord {
    match primitive_type {
        PrimitiveType::Point => TypeWord::PastSlots(16),
        PrimitiveType::Line => TypeWord::PastSlots(20),
        PrimitiveType::Triangle => TypeWord::PastSlots(24),
        PrimitiveType::LineStrip => TypeWord::OfStrips(0),
        PrimitiveType::TriangleStrip => TypeWord::OfStrips(4),
    }
}

impl IndirectDrawLayout {
    /// The header's bytes: the capacity at [`Self::CAPACITY_AT`], the vertex slots at
    /// [`Self::VERTEX_SLOTS_AT`], the fragment slots at [`Self::FRAGMENT_SLOTS_AT`], the stride at [`Self::STRIDE_AT`]
    /// (a `u32` each), the reset index address at [`Self::RESET_INDEX_AT`] and the nil buffer's
    /// address at [`Self::NIL_AT`] (a `u64` each).
    pub const HEADER_BYTES: u32 = 32;
    /// The header's capacity: the commands the buffer holds.
    pub const CAPACITY_AT: u32 = 0;
    /// The header's vertex buffer slots per command.
    pub const VERTEX_SLOTS_AT: u32 = 4;
    /// The header's fragment buffer slots per command.
    pub const FRAGMENT_SLOTS_AT: u32 = 8;
    /// The header's stride: the bytes of one command.
    pub const STRIDE_AT: u32 = 12;
    /// The header's reset index address: a valid device address, a multiple of 4, that the index
    /// buffer token of a reset command or of a plain draw binds with no bytes.
    pub const RESET_INDEX_AT: u32 = 16;
    /// The header's nil buffer address: the device address of 64 KiB of zeros that an encoding
    /// writes in place of a nil buffer's address of 0 (a vertex or fragment buffer, an indexed
    /// draw's indices, a patch draw's factors or control-point indices), so that no execution
    /// reads at address 0. A read 64 KiB or more past it reads past the zeros.
    pub const NIL_AT: u32 = 24;
    /// The bytes of a slot's word.
    pub const SLOT_BYTES: u32 = 8;
    /// The bytes that each command has past the last one: the words of its line and its triangle
    /// strips ([`Self::draws`]), the word of its pipeline state ([`Self::state`]) and one of 0.
    pub const STRIP_BYTES: u32 = 16;
    /// The most buffer slots of a stage a command holds: Metal's buffer indices below 31.
    pub const MAX_SLOTS: u32 = 31;
    /// `VkIndexType`'s `VK_INDEX_TYPE_UINT16` and `VK_INDEX_TYPE_UINT32`, as the index token holds them.
    pub const INDEX_UINT16: u32 = 0;
    /// See [`Self::INDEX_UINT16`].
    pub const INDEX_UINT32: u32 = 1;

    /// The bytes of a command past its slots' words.
    pub(crate) const TAIL_BYTES: u32 = TAIL_BYTES;
    /// The offset in a command's [`Self::STRIP_BYTES`] of the word of its pipeline state.
    pub(crate) const STATE_OF_STRIPS: u32 = 8;
    /// The offset past a command's slot words of its factor scale.
    pub(crate) const FACTOR_SCALE_PAST_SLOTS: u32 = 24;
    /// The offset past a command's slot words of its indexed draw's first instance.
    pub(crate) const FIRST_INSTANCE_PAST_SLOTS: u32 = 28 + 16;
    /// The bits of [`Self::patch_word`] that hold the control points.
    pub(crate) const PATCH_POINTS: u32 = 0x3f;
    /// The bits of each count of [`Self::push_word`].
    pub(crate) const PUSHED_BITS: u32 = 8;
    /// The bit of [`Self::push_word`] set for indexed draws.
    pub(crate) const INDEXED_BIT: u32 = 24;

    /// The layout of commands holding `vertex_slots` and `fragment_slots` slots; `None` past
    /// [`Self::MAX_SLOTS`] of either.
    pub fn new(vertex_slots: u32, fragment_slots: u32) -> Option<IndirectDrawLayout> {
        (vertex_slots <= Self::MAX_SLOTS && fragment_slots <= Self::MAX_SLOTS).then_some(
            IndirectDrawLayout::of(vertex_slots + fragment_slots, vertex_slots, fragment_slots),
        )
    }

    /// The layout of commands of `words` slot words.
    const fn of(words: u32, vertex_slots: u32, fragment_slots: u32) -> IndirectDrawLayout {
        IndirectDrawLayout {
            counts: words
                | vertex_slots << Self::PUSHED_BITS
                | fragment_slots << (2 * Self::PUSHED_BITS),
        }
    }

    /// The slots' words of a command, its strides' among them.
    const fn words(self) -> u32 {
        self.counts & ((1 << Self::PUSHED_BITS) - 1)
    }

    /// The layout of commands that hold an attribute stride a vertex slot too, where `strides`:
    /// those of a buffer made with `supportDynamicAttributeStride`.
    pub fn with_strides(self, strides: bool) -> IndirectDrawLayout {
        let (vertex, fragment) = (self.vertex_slots(), self.fragment_slots());
        // A stride is half a word.
        let words = match strides {
            true => vertex.div_ceil(2),
            false => 0,
        };
        IndirectDrawLayout::of(vertex + words + fragment, vertex, fragment)
    }

    /// Whether a command holds an attribute stride for each of its vertex slots.
    pub fn holds_strides(self) -> bool {
        self.words() != self.vertex_slots() + self.fragment_slots()
    }

    /// The vertex buffer slots a command holds.
    pub fn vertex_slots(self) -> u32 {
        self.counts >> Self::PUSHED_BITS & ((1 << Self::PUSHED_BITS) - 1)
    }

    /// The fragment buffer slots a command holds.
    pub fn fragment_slots(self) -> u32 {
        self.counts >> (2 * Self::PUSHED_BITS)
    }

    /// The bytes of one command, a multiple of 8, at most 560, or 688 with strides.
    pub fn stride(self) -> u32 {
        self.index() + TAIL_BYTES
    }

    /// The offset in a command of vertex slot `slot`'s word.
    pub fn vertex_slot(self, slot: u32) -> u32 {
        Self::SLOT_BYTES * slot
    }

    /// The offset in a command of fragment slot `slot`'s word.
    pub fn fragment_slot(self, slot: u32) -> u32 {
        Self::SLOT_BYTES * (self.words() - self.fragment_slots() + slot)
    }

    /// The offset in a command of vertex slot `slot`'s attribute stride (a `u32`), in a layout that
    /// [holds strides](Self::holds_strides).
    pub fn vertex_stride(self, slot: u32) -> u32 {
        Self::SLOT_BYTES * self.vertex_slots() + 4 * slot
    }

    /// The offset in a command of the index buffer token's data, a multiple of 8.
    pub fn index(self) -> u32 {
        Self::SLOT_BYTES * self.words()
    }

    /// The offset in a command of a patch draw's tessellation factors' address (a `u64`), in the
    /// index buffer token's place, which a buffer of patch draws does not read as a token.
    pub fn factors(self) -> u32 {
        self.index()
    }

    /// The offset in a command of a patch draw's patch indices' address (a `u64`, 0 for a draw
    /// without them), in the index buffer token's place past the factors' address.
    pub fn patch_indices(self) -> u32 {
        self.index() + 8
    }

    /// The offset in a command of an indexed patch draw's control-point indices' address (a
    /// `u64`), past the index buffer token's place.
    pub fn control_point_indices(self) -> u32 {
        self.index() + 16
    }

    /// The offset in a command of a patch or indexed patch draw's [`patch_word`](Self::patch_word),
    /// past the control-point indices' place.
    pub fn factor_scale(self) -> u32 {
        self.index() + Self::FACTOR_SCALE_PAST_SLOTS
    }

    /// The word (a `u32`) of a patch draw of factor scale `scale`, a value of
    /// `bind::tessellation_factor_scale`, and of patches of `control_points`
    /// (`numberOfPatchControlPoints`), from 1 to 32: the bits of `scale`, whose low 13 are 0, as a
    /// `half`'s and 2^32's are, and the count in the low 6.
    pub fn patch_word(scale: f32, control_points: u32) -> u32 {
        scale.to_bits() & !Self::PATCH_POINTS | control_points & Self::PATCH_POINTS
    }

    /// The control points of each patch that `word`, a [`patch_word`](Self::patch_word), holds.
    pub fn patch_points(word: u32) -> u32 {
        word & Self::PATCH_POINTS
    }

    /// The offset in a command of the sequence index token's place, which an execution does not
    /// read: the factor scale's.
    pub fn sequence(self) -> u32 {
        self.factor_scale()
    }

    /// The offset in a command of the indexed draw's `VkDrawIndexedIndirectCommand`, or of a
    /// patch or indexed patch draw's `VkDrawIndirectCommand`.
    pub fn draw(self) -> u32 {
        self.index() + 28
    }

    /// The offset in a command of a plain draw's `VkDrawIndirectCommand`, past the indexed draw's
    /// arguments: a place of its own, so that one command is a draw of one kind ([`Self::draw`]'s
    /// count 0 under a plain draw, and this one's under any other).
    pub fn plain_draw(self) -> u32 {
        self.index() + 48
    }

    /// The offset in the memory of a buffer of `capacity` commands of the word that is 1 where the
    /// draw of command `command` names `primitive_type`, and 0 where it names another: the count a
    /// consumer that draws commands of several types gives a command's execution of that type. A
    /// plain and an indexed draw's encoding write it for each type: the lists' in the command, in
    /// the places of the control-point indices and of the factor scale, which no such draw reads,
    /// and the strips' at [`Self::strips`].
    pub fn draws(self, capacity: u32, command: u32, primitive_type: PrimitiveType) -> u64 {
        match type_word(primitive_type) {
            TypeWord::PastSlots(at) => self.command(command) + u64::from(self.index() + at),
            TypeWord::OfStrips(at) => self.strips(capacity, command) + u64::from(at),
        }
    }

    /// The offset in the memory of a buffer of `capacity` commands of the word of command `command`'s
    /// pipeline state: the low 32 bits of the state's `gpuResourceID`, which the consumer numbers its
    /// states by, none of them 0. The consumer's encoding or a function's
    /// (`render_command::set_render_pipeline_state`) writes it, a copy takes it along, and a
    /// function's reset leaves it as it is.
    pub fn state(self, capacity: u32, command: u32) -> u64 {
        self.strips(capacity, command) + u64::from(Self::STATE_OF_STRIPS)
    }

    /// The offset in the memory of a buffer of `capacity` commands of command `command`'s
    /// [`Self::STRIP_BYTES`], past the last command, a multiple of 8.
    pub fn strips(self, capacity: u32, command: u32) -> u64 {
        self.command(capacity) + u64::from(command) * u64::from(Self::STRIP_BYTES)
    }

    /// The word a consumer that runs commands of the layout as the draws of a multi-draw pushes at
    /// `PushField::IndirectLayout`: the slot words of a command, its strides' among them, in bits 0
    /// to 7; the vertex and the fragment slots it binds itself in bits 8 to 15 and 16 to 23, none
    /// where the buffer inherits the encoder's (`inheritBuffers`); and bit 24 for a multi-draw of
    /// its indexed draws ([`Self::draw`]), which it makes without an index buffer.
    pub fn push_word(self, inherits_buffers: bool, indexed: bool) -> u32 {
        let counts = match inherits_buffers {
            true => self.words(),
            false => self.counts,
        };
        counts | u32::from(indexed) << Self::INDEXED_BIT
    }

    /// The offset in the buffer's memory of command `command`.
    pub fn command(self, command: u32) -> u64 {
        u64::from(Self::HEADER_BYTES) + u64::from(command) * u64::from(self.stride())
    }

    /// The bytes of a buffer of `capacity` commands.
    pub fn bytes(self, capacity: u32) -> u64 {
        self.strips(capacity, capacity)
    }

    /// The header of a buffer of `capacity` commands whose reset commands bind
    /// `reset_index_address` and whose encodings write `nil_address` for a nil buffer.
    pub fn header(
        self,
        capacity: u32,
        reset_index_address: u64,
        nil_address: u64,
    ) -> [u8; Self::HEADER_BYTES as usize] {
        let mut header = [0; Self::HEADER_BYTES as usize];
        let words = [
            capacity,
            self.vertex_slots(),
            self.fragment_slots(),
            self.stride(),
        ];
        for (at, word) in words.into_iter().enumerate() {
            header[4 * at..4 * at + 4].copy_from_slice(&word.to_le_bytes());
        }
        let at = Self::RESET_INDEX_AT as usize;
        header[at..at + 8].copy_from_slice(&reset_index_address.to_le_bytes());
        let at = Self::NIL_AT as usize;
        header[at..at + 8].copy_from_slice(&nil_address.to_le_bytes());
        header
    }

    /// A command as a reset leaves it: every slot's word `slot_word`, the index token binding
    /// `reset_index_address` with no bytes, and draws of no indices, no vertices and no instances
    /// at both draws' places, which draw nothing, read as any kind's draw. A kernel's reset writes
    /// the index token and the draws alone.
    pub fn reset_command(self, slot_word: u64, reset_index_address: u64) -> Vec<u8> {
        let mut command = vec![0; self.stride() as usize];
        let vertex = (0..self.vertex_slots()).map(|slot| self.vertex_slot(slot));
        let fragment = (0..self.fragment_slots()).map(|slot| self.fragment_slot(slot));
        for at in vertex.chain(fragment) {
            let at = at as usize;
            command[at..at + 8].copy_from_slice(&slot_word.to_le_bytes());
        }
        let at = self.index() as usize;
        command[at..at + 8].copy_from_slice(&reset_index_address.to_le_bytes());
        command[at + 12..at + 16].copy_from_slice(&Self::INDEX_UINT32.to_le_bytes());
        command
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Seven vertex and seven fragment slots: a command of 176 bytes, its fields in order and
    /// every `u64` 8-aligned.
    #[test]
    fn a_command_places_its_fields_in_order() {
        let layout = IndirectDrawLayout::new(7, 7).expect("a layout");
        assert_eq!(layout.stride(), 176);
        assert_eq!(
            (
                layout.vertex_slot(6),
                layout.fragment_slot(0),
                layout.fragment_slot(6)
            ),
            (48, 56, 104)
        );
        assert_eq!(
            (
                layout.index(),
                layout.sequence(),
                layout.draw(),
                layout.plain_draw()
            ),
            (112, 136, 140, 160)
        );
        assert_eq!(
            (
                layout.factors(),
                layout.patch_indices(),
                layout.control_point_indices(),
                layout.factor_scale()
            ),
            (112, 120, 128, 136)
        );
        assert_eq!(layout.command(0), 32);
        assert_eq!(layout.command(3), 32 + 3 * 176);
        assert_eq!(layout.bytes(2), 32 + 2 * (176 + 16));
        let widest =
            IndirectDrawLayout::new(IndirectDrawLayout::MAX_SLOTS, IndirectDrawLayout::MAX_SLOTS)
                .expect("a layout");
        assert_eq!(widest.stride(), 560);
        assert!(IndirectDrawLayout::new(IndirectDrawLayout::MAX_SLOTS + 1, 0).is_none());
        assert!(IndirectDrawLayout::new(0, IndirectDrawLayout::MAX_SLOTS + 1).is_none());
        // With strides, a word for each two of them, before the fragment slots'.
        let strided = IndirectDrawLayout::new(7, 7).expect("a layout");
        let strided = strided.with_strides(true);
        assert_eq!(strided.stride(), 176 + 32);
        assert_eq!(
            (
                strided.vertex_slot(6),
                strided.vertex_stride(0),
                strided.vertex_stride(6),
                strided.fragment_slot(0),
                strided.index()
            ),
            (48, 56, 80, 88, 144)
        );
        assert_eq!(widest.with_strides(true).stride(), 688);
        let none = IndirectDrawLayout::new(0, 0).expect("a layout");
        assert!(!none.with_strides(true).holds_strides());
        assert_eq!(
            (none.stride(), none.index(), none.draw(), none.plain_draw()),
            (64, 0, 28, 48)
        );
    }

    /// A patch draw's word holds its scale and its count apart: of the least and the most of each
    /// that a draw may state.
    #[test]
    fn a_patch_word_holds_a_scale_and_a_count() {
        for scale in [
            1.0 / 16_777_216.0,
            1.0,
            1.0 + 1.0 / 1024.0,
            65_504.0,
            4_294_967_296.0,
        ] {
            assert_eq!(crate::bind::tessellation_factor_scale(scale), Some(scale));
            for points in [1, 4, 32] {
                let word = IndirectDrawLayout::patch_word(scale, points);
                assert_eq!(IndirectDrawLayout::patch_points(word), points);
                assert_eq!(
                    f32::from_bits(word & !IndirectDrawLayout::PATCH_POINTS),
                    scale
                );
            }
        }
    }

    /// The lists' words lie in a command where a plain and an indexed draw write nothing an
    /// execution reads, and the strips' past the last command, no two of them at one place.
    #[test]
    fn a_draw_s_type_words_lie_where_no_draw_reads() {
        let layout = IndirectDrawLayout::new(2, 1).expect("a layout");
        let lists = [
            PrimitiveType::Point,
            PrimitiveType::Line,
            PrimitiveType::Triangle,
        ];
        let strips = [PrimitiveType::LineStrip, PrimitiveType::TriangleStrip];
        for command in 0..3 {
            let word = |of| layout.draws(3, command, of);
            let free = layout.command(command) + u64::from(layout.control_point_indices());
            assert_eq!(lists.map(word), [0, 4, 8].map(|at| free + at));
            let past = layout.command(3) + 16 * u64::from(command);
            assert_eq!(strips.map(word), [past, past + 4]);
            assert_eq!(layout.state(3, command), past + 8);
        }
        assert_eq!(layout.sequence(), layout.control_point_indices() + 8);
        assert_eq!(layout.state(3, 2) + 8, layout.bytes(3));
    }

    /// The pushed word holds the slot words, the slots a command binds itself, and whether its
    /// draws are indexed; a direct draw's is 0.
    #[test]
    fn the_pushed_word_holds_the_slots_and_the_kind() {
        let layout = IndirectDrawLayout::new(31, 7).expect("a layout");
        assert_eq!(
            layout.push_word(false, true),
            38 | 31 << 8 | 7 << 16 | 1 << 24
        );
        assert_eq!(layout.push_word(true, false), 38);
        let none = IndirectDrawLayout::new(0, 0).expect("a layout");
        assert_eq!(none.push_word(false, false), 0);
        assert_eq!(
            layout.draw() + 16,
            layout.index() + IndirectDrawLayout::FIRST_INSTANCE_PAST_SLOTS
        );
    }

    /// The header holds the capacity, the counts, the stride, the reset index address and the nil
    /// buffer's address; a
    /// reset command holds the slot word in every slot, the index token at that address with no
    /// bytes, and a draw of nothing.
    #[test]
    fn the_header_and_a_reset_command_hold_their_words() {
        let layout = IndirectDrawLayout::new(2, 1).expect("a layout");
        let header = layout.header(9, 0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4320);
        let word = |at: u32| u32::from_le_bytes(header[at as usize..][..4].try_into().unwrap());
        assert_eq!(
            (
                word(IndirectDrawLayout::CAPACITY_AT),
                word(IndirectDrawLayout::VERTEX_SLOTS_AT),
                word(IndirectDrawLayout::FRAGMENT_SLOTS_AT),
                word(IndirectDrawLayout::STRIDE_AT)
            ),
            (9, 2, 1, 88)
        );
        let at = IndirectDrawLayout::RESET_INDEX_AT as usize;
        assert_eq!(
            u64::from_le_bytes(header[at..at + 8].try_into().unwrap()),
            0x1234_5678_9abc_def0
        );
        let at = IndirectDrawLayout::NIL_AT as usize;
        assert_eq!(
            u64::from_le_bytes(header[at..at + 8].try_into().unwrap()),
            0x0fed_cba9_8765_4320
        );
        let command = layout.reset_command(0xaaaa_bbbb_cccc_dddd, 0x40);
        assert_eq!(command.len(), 88);
        for slot in 0..3 {
            let at = (8 * slot) as usize;
            assert_eq!(
                u64::from_le_bytes(command[at..at + 8].try_into().unwrap()),
                0xaaaa_bbbb_cccc_dddd
            );
        }
        let at = layout.index() as usize;
        assert_eq!(
            u64::from_le_bytes(command[at..at + 8].try_into().unwrap()),
            0x40
        );
        assert_eq!(&command[at + 8..at + 12], &[0; 4]);
        assert_eq!(
            u32::from_le_bytes(command[at + 12..at + 16].try_into().unwrap()),
            IndirectDrawLayout::INDEX_UINT32
        );
        let at = layout.control_point_indices() as usize;
        assert_eq!(&command[at..at + 8], &[0; 8]);
        assert!(command[layout.sequence() as usize..]
            .iter()
            .all(|&b| b == 0));
    }
}

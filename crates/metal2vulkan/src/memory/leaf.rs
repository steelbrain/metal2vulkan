//! Leaf accesses and word composition.
//!
//! Every AIR `load`/`store` of a scalar or a vector is one **leaf**: `n` bytes (the type's store
//! size, so a `<3 x T>` never touches its padding) at a byte offset of a word memory
//! ([`WordMem`]: a descriptor view, later the PSB and arena forms). Memory holds the
//! little-endian bytes of the value under the AIR datalayout; the register value is the
//! arithmetic family's representation ([`Form`]): an `iN` zero-extended in a `u32` or `u64`, `i1`
//! as `bool` (one byte, `byte != 0`), floats native. A store masks an integer narrower than its
//! container to its width before placing it ([`words_of`]): a poison value (a `nuw` operation's,
//! `ops::int_binary`) may carry bits above the width, and the store writes only its own bytes.
//!
//! A vector of more than four whole-byte lanes is held **chunked**: its register value is the
//! arithmetic family's composite of 4-lane chunks, the last holding the remaining 1 to 4 lanes.
//! Every chunk but the last spans `4 × lane` bytes, a whole number of words, so chunk `c` is the
//! ordinary leaf of its lanes at word `c × lane` of the vector's words ([`Leaf::chunks`]): the
//! access reads or writes the vector's words as one leaf, and only the conversion between the words
//! and the register value goes chunk by chunk.
//!
//! No narrow storage type is used: a leaf is composed from the 32-bit words covering it. The
//! **path** depends only on the access's alignment `a` and the alignment its offset is proven to
//! have ([`Path`]):
//!
//! - [`Path::Vec4`] (`n == 16`, `a >= 16`, and the offset proven a multiple of 16): the leaf is
//!   `uvec4` unit `off/16` where the memory has one ([`Units::vec4`]), else [`Path::Aligned`]'s
//!   four words.
//! - [`Path::Vec2`] (`n == 8`, `a >= 8`, and the offset proven a multiple of 8): the leaf is
//!   `uvec2` unit `off/8` where the memory has one ([`Units::vec2`]), else [`Path::Aligned`]'s two
//!   words.
//! - [`Path::Aligned`] (`a >= 4` and `n > 2`, or the offset proven a multiple of 4 and the leaf
//!   not [`Path::OneWord`]): the leaf is words `off/4 .. off/4 + ceil(n/4)`.
//! - [`Path::OneWord`] (`n <= 2` and `a >= n`, and not both `a >= 4` and the offset proven a
//!   multiple of 4): the leaf lies inside one word at a dynamic byte shift. Metal's compiler states
//!   the alignment of a whole packed vector on an access of one of its lanes, whichever lane it is
//!   (`c[i] = x` of a `packed_uchar4 c` is a `store i8` of `align 4`), so an alignment of 4 or
//!   more says nothing of a leaf this narrow.
//! - [`Path::Bytes`] (anything less aligned): the `ceil(n/4)` words at the offset's word and bit
//!   shift, and the word after them only when the leaf reaches into it (decided at translation
//!   time for a constant offset, else by a branch on the shift), each value word joined from two
//!   memory words by a funnel shift. A store writes its first and last words' leaf bytes through
//!   [`WordMem::write_bits`] and whole interior words plainly. No word without a byte of the leaf
//!   is read or written (NVIDIA faults on misaligned wide accesses, and a word beyond the leaf may
//!   be beyond the descriptor).
//!
//! Every word read or written holds at least one byte of the leaf, so an in-bounds leaf never
//! touches a word past the padded range (sizes are multiples of 16).
//!
//! **Whole words**. A memory at a device address ([`WordMem::whole`]: a `PhysicalStorageBuffer`
//! place, `lower::access::psb`) moves a [`Path::Vec4`], [`Path::Vec2`] or [`Path::Aligned`] leaf's
//! words in one access per 16 bytes, not one per word: a leaf whose register value is its words'
//! bits in 32-bit lanes (a `float`, an `int`, or a vector of 2 to 4 of them) is loaded and stored
//! as that type, any other as one `u32` or `uvecN` converted as its words are. The access reads or
//! writes exactly the words the word path does, at the word holding the leaf's first byte (the
//! multiple of 4 at or below its offset, the placement below), and its `Aligned` operand is what
//! the offset is proven to be: 16 or 8 for [`Path::Vec4`] and [`Path::Vec2`] where the memory's
//! base is the slot's own address, 4 otherwise. Vulkan asks an `Aligned` operand to be a multiple
//! of the access type's widest scalar (`VUID-StandaloneSpirv-PhysicalStorageBuffer64-06314`),
//! which 4 is for every type the form uses (a 64-bit lane goes through a `uvecN`). A store whose
//! bytes end inside a word keeps the word path, which merges that word.
//!
//! **Size**. Address arithmetic on translation-time constants is folded ([`u32_op`]), so a constant
//! offset costs no instruction. A vector's lanes are converted to or from their words as one
//! vector (a bitcast, an exact narrow-float conversion, a shift placing sub-word lanes), except
//! that the builder splits each 64-bit integer lane into its two words by conversion and shift.
//!
//! **Sub-word stores** without a narrow unit replace only the leaf's bits of a word through
//! [`WordMem::write_bits`]: two relaxed word atomics in shared memory, `and(~mask | v)` then
//! `or(v)`, so neighbouring bytes written concurrently by other invocations are never lost and
//! no loop is emitted. Whole words are stored plainly.
//!
//! **Narrow units**. A word memory may also load and store 1- and 2-byte units through typed narrow
//! views ([`WordMem::units`]; a descriptor slot's `u8[]`/`u16[]` views, or a device address's
//! `u8`/`u16` `PhysicalStorageBuffer` places, where the profile has the storage access,
//! `memory::views` and `lower::access::psb`). There a [`Path::OneWord`] leaf of 1 or 2 bytes is its
//! one unit at index `off / bytes` (its alignment makes the offset a multiple of its size), loaded
//! or stored plainly, and the partial last word of an aligned store is stored as its units (a
//! 2-byte part at its 4-aligned start, then a 1-byte part), instead of the word's shift and the
//! sub-word store's two atomics. A unit holds exactly the leaf's bytes, so no byte outside the leaf
//! is read or written, as on the word path; [`leaf_units`] names the units an access uses. Where
//! another store to the same word still takes the sub-word path (a profile with one of the two
//! widths, a [`Path::Bytes`] leaf, a 3-byte tail without both widths), a unit store and that
//! store's atomics overlap at the unit's bytes: the Vulkan memory model calls such a pair from two
//! invocations a data race, as it does a whole-word load beside a sub-word store. The atomics
//! change no byte outside their mask, so either order keeps both stores' bytes where the device
//! performs each atomic as one read-modify-write; the model does not promise that, and no device
//! run has measured it.
//!
//! **Vector units**. A word memory may also load and store 16-byte units through a typed `uvec4`
//! view and 8-byte units through a typed `uvec2` view ([`WordMem::read_vec`]; a descriptor slot's
//! `{ uvec4[] }` and `{ uvec2[] }` views, `memory::views`).
//! There a [`Path::Vec4`] leaf is one unit at index `off / 16` and a [`Path::Vec2`] leaf one at
//! `off / 8`. The builder converts between the register value and the vector of words on either
//! side of one load or store where the aligned path moves four or two words. A
//! device that merges neighbouring word accesses only where it can prove the wider alignment
//! (RADV under `robustBufferAccess2`, Mesa 26.2.6) then moves the leaf in one access, not two or
//! four.
//! The unit holds exactly the leaf's bytes, so no byte outside the leaf is read or written, as on
//! the word path.
//!
//! **Tested 16-byte stores**. A memory that stores 16-byte units also answers, for each invocation,
//! whether the 16 bytes at a byte offset are one such unit ([`WordMem::sixteen`]: a descriptor
//! slot's `uvec4` view tests the offset, a device address its low word) and stores one there
//! ([`WordMem::write_sixteen`]). Only four word stores of one block at consecutive words ask
//! (`lower::access::quad`): no leaf of the AIR's is stored on a test of its offset.
//!
//! **Volatile**. A volatile access is the same leaf through a word memory whose [`WordOps`] carry
//! `volatile`: every word or unit it loads or stores has the `Volatile` memory operand.
//!
//! **Placement**. Metal does not place an access at the alignment its AIR states. Measured with
//! rows of 21 elements, one thread a row (`probes/vector_access_placement.m` in the conformance
//! crate), on an Apple M3 Max under macOS 27.0.1, and for the first row on an AMD Radeon Pro
//! 5300M under macOS 26.7.1 too, the same answer from the same library:
//!
//! | Access | Its address | Where Metal reads or writes it |
//! |---|---|---|
//! | `float4` (`align 16`) load and store: device (both GPUs) | 4, 8 or 12 mod 16 | at the address |
//! | the same in threadgroup and constant memory (M3 Max) | 4, 8 or 12 mod 16 | at the address |
//! | `half4` store (`align 8`): device (M3 Max) | 2 mod 4 | the multiple of 4 below |
//! | `uchar4` store (`align 4`): device (M3 Max) | odd | the multiple of 4 below |
//! | `float4 *` buffer bound at offset 4 (M3 Max) | 4 mod 16 | at the address |
//!
//! Metal's API validation fails that last bind ("must be a multiple of 16"): a buffer's bind
//! offset is a multiple of its argument's `air.arg_type_align_size`. An alignment of at least 4
//! carries to the offset in a word memory, because every word memory's base is 4-byte aligned in
//! the Metal address space (the consumer's descriptor bases are): the words at `off/4` are those
//! Metal reads, for each row of the table. A `uvec4` unit at `off/16` is exact only where `off` is
//! a multiple of 16, and a `uvec2` unit at `off/8` only where it is a multiple of 8, which the
//! access's `align` does not say (the `half4` row), so each is taken only where the offset is
//! proven one (`MemoryPlan::proven_align`: the structure of the pointer's offset and its roots'
//! bases, a buffer's from its argument's alignment); elsewhere the leaf is its words at `off/4`.
//! Where the offset is proven a multiple of 4, those words are the leaf's own bytes whatever
//! alignment the access states.

use crate::air::ir::{Type, TypeId as AirTypeId, TypeLayouts};
use crate::air::Entry;
use crate::device::DeviceProfile;
use crate::error::{AccessCause, Error, Unsupported};
use crate::lower::arith::legal::{self, form_on};
use crate::lower::arith::narrow;
use crate::lower::arith::ops;
use crate::lower::arith::{FloatFmt, Form, Held};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::{BResult, BuildError, Dangling};
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{BinOp, Constant, ConvOp, MemAccess, Scope, TexelMemory, Type as SType};

/// How a word access of shared memory takes part in the memory model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Coherence {
    /// The `GLSL450` model: plain memory operands.
    #[default]
    Plain,
    /// The Vulkan model: `NonPrivatePointer`, so barriers and fences order the access with
    /// other invocations' as they do under `GLSL450` (Metal's default for shared memory).
    NonPrivate,
    /// A `*_coherent` access: `NonPrivatePointer` with `MakePointerVisible` (a load) or
    /// `MakePointerAvailable` (a store) at `Device` scope. A load is `Volatile` too, on every
    /// device: "This access cannot be eliminated, duplicated, or combined with other accesses"
    /// (SPIR-V 3.2.25, "Memory Operands"; 3.2.13 says the same of `VolatileTexel`), an operand
    /// either section allows beside the visibility and the non-private ones. Without it
    /// Mesa (its `nir_opt_access`, read in 26.2.6 to 26.3.3) takes a load of memory the module
    /// never writes for one it may move and combine, `MakePointerVisible` or not: its Radeon
    /// driver then reads through the cache another threadgroup's store does not reach, and gives
    /// two loads around an acquire one answer.
    Device,
}

impl Coherence {
    /// `base` with this coherence's memory operands, for a load or (`store`) a store.
    pub fn access(
        self,
        fb: &mut FunctionBuilder<'_>,
        base: MemAccess,
        store: bool,
    ) -> BResult<MemAccess> {
        match self {
            Coherence::Plain => Ok(base),
            Coherence::NonPrivate => Ok(MemAccess {
                non_private: true,
                ..base
            }),
            Coherence::Device => {
                let scope = fb.scope_id(Scope::Device)?;
                Ok(MemAccess {
                    make_available: store.then_some(scope),
                    make_visible: (!store).then_some(scope),
                    non_private: true,
                    volatile: base.volatile || !store,
                    ..base
                })
            }
        }
    }

    /// This coherence's texel operands for a storage-image read or (`store`) a write, of an image
    /// that is `volatile` or not: none for [`Coherence::Plain`], `NonPrivateTexel` under the
    /// Vulkan model, and with it `MakeTexelVisible` (a read) or `MakeTexelAvailable` (a write) at
    /// `Device` scope for [`Coherence::Device`] (the access's opcode decides which), whose reads
    /// are `VolatileTexel` as its loads are `Volatile`.
    pub fn texel(
        self,
        fb: &mut FunctionBuilder<'_>,
        store: bool,
        volatile: bool,
    ) -> BResult<TexelMemory> {
        Ok(match self {
            Coherence::Plain => TexelMemory::Private { volatile },
            Coherence::NonPrivate => TexelMemory::NonPrivate { volatile },
            Coherence::Device => TexelMemory::made(fb.scope_id(Scope::Device)?, volatile || !store),
        })
    }

    /// This coherence's texel operands for the fetch of a sampled image. SPIR-V has no
    /// `MakeTexelVisible` for one, so a [`Coherence::Device`] fetch is `NonPrivateTexel`, which an
    /// acquire fence that makes images visible orders behind another invocation's write, and
    /// `VolatileTexel`, so that it is made where it stands. Mesa 26.3.2 passes both over
    /// (`vtn_handle_texture`) and combines two such fetches. Any other fetch is private: nothing
    /// Metal defines writes the texels of a sampled image while a function reads them.
    pub fn fetched(self) -> TexelMemory {
        match self {
            Coherence::Device => TexelMemory::NonPrivate { volatile: true },
            Coherence::Plain | Coherence::NonPrivate => TexelMemory::PRIVATE,
        }
    }
}

/// The memory operands of a word memory's loads and stores: its [`Coherence`], and `Volatile` on
/// the words of a volatile access. `Volatile` is the same operand under both memory models: the
/// access is performed, once, and never combined with another; it adds no availability or
/// visibility operation and does not make the access non-private.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WordOps {
    pub coherence: Coherence,
    pub volatile: bool,
}

impl WordOps {
    /// The operands of a plain access with `coherence`.
    pub fn of(coherence: Coherence) -> WordOps {
        WordOps {
            coherence,
            volatile: false,
        }
    }

    /// `base` with these memory operands, for a load or (`store`) a store.
    pub fn access(
        self,
        fb: &mut FunctionBuilder<'_>,
        base: MemAccess,
        store: bool,
    ) -> BResult<MemAccess> {
        let base = MemAccess {
            volatile: base.volatile || self.volatile,
            ..base
        };
        self.coherence.access(fb, base, store)
    }
}

/// The access family's refusal of the structure `cause` names.
fn not_lowered(cause: AccessCause) -> Error {
    Unsupported::access(cause).into()
}

/// How a leaf is composed from words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Path {
    /// A 16-byte leaf at an offset proven a multiple of 16: one `uvec4` unit where the memory
    /// has one ([`Units::vec4`]), else [`Path::Aligned`]'s four words.
    Vec4,
    /// An 8-byte leaf at an offset proven a multiple of 8: one `uvec2` unit where the memory has
    /// one ([`Units::vec2`]), else [`Path::Aligned`]'s two words.
    Vec2,
    /// The words from the one at the offset on: the offset is a multiple of 4, or the leaf is of
    /// more than 2 bytes and stated to lie at one.
    Aligned,
    /// A 1- or 2-byte leaf inside one word.
    OneWord,
    /// Joined from the words the leaf's bytes touch at a dynamic shift.
    Bytes,
}

/// One leaf access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Leaf {
    /// The register form of the value. More than four lanes (only [`leaf_of`] gives them) is a
    /// chunked vector, whose register value is its chunk composite ([`Leaf::chunks`]).
    pub form: Form,
    /// Bytes in memory (the store size).
    pub bytes: u32,
    pub path: Path,
    /// The offset is proven a multiple of 4 (`MemoryPlan::proven_align`), where [`Path::Aligned`]
    /// may stand on the access's stated alignment alone: a device address takes such an offset as
    /// it is and rounds any other down to the word Metal reads.
    pub on_word: bool,
}

impl Leaf {
    /// The words the leaf's bytes occupy when composed from offset 0.
    pub fn words(&self) -> u32 {
        self.bytes.div_ceil(4)
    }

    /// Whether the leaf is whole, aligned `float` words: a `float` or a vector of 2 to 4 of them
    /// at an offset its alignment makes a multiple of 4 (an arena of `float` words holds it as
    /// they are, `memory::arena::TgWords`).
    pub fn float_words(&self) -> bool {
        self.form.held == Held::Float(FloatFmt::F32)
            && (1..=4).contains(&self.form.lanes)
            && self.bytes == 4 * u32::from(self.form.lanes)
            && matches!(self.path, Path::Vec4 | Path::Vec2 | Path::Aligned)
    }

    /// Whether the value is a chunked vector.
    pub fn chunked(&self) -> bool {
        self.form.lanes > 4
    }

    /// The chunks of a chunked leaf, in order: each chunk's own leaf and the index of its first
    /// word among the vector's words. A full chunk holds four lanes of whole bytes, so every
    /// chunk starts on a word, and the chunks' words together are the vector's words.
    pub fn chunks(&self) -> Vec<(Leaf, usize)> {
        let lane = u32::from(self.form.bits() / 8);
        legal::chunk_lanes(u32::from(self.form.lanes))
            .into_iter()
            .enumerate()
            .map(|(c, k)| {
                let leaf = Leaf {
                    form: Form {
                        lanes: k,
                        ..self.form
                    },
                    bytes: u32::from(k) * lane,
                    // A chunk is shorter than the vector: its words start on a word.
                    path: match self.path {
                        Path::Vec4 | Path::Vec2 => Path::Aligned,
                        p => p,
                    },
                    on_word: self.on_word,
                };
                (leaf, c * lane as usize)
            })
            .collect()
    }

    /// An upper estimate of the SPIR-V words one access emits, before containment: about five words
    /// per instruction, with a sub-word store's two atomics on every word.
    pub fn cost(&self) -> u32 {
        let per = match self.path {
            Path::Vec4 | Path::Vec2 | Path::Aligned => 48 * self.words(),
            Path::OneWord => 96,
            Path::Bytes => 96 * self.bytes,
        };
        // Conversion between the words and the register form: a few instructions per lane, plus
        // the exact format-bit sequence of a narrow float held widened.
        let lane = 32
            + narrow::bits_words(Form {
                lanes: 1,
                ..self.form
            });
        // A chunked vector also constructs or extracts each chunk.
        let chunks = if self.chunked() {
            8 * u32::from(self.form.lanes).div_ceil(4)
        } else {
            0
        };
        per + lane * u32::from(self.form.lanes) + 32 + chunks
    }
}

/// The leaf of an access of AIR type `ty` with alignment `align` bytes (1 when unstated) at an
/// offset proven a multiple of `proven` bytes (`MemoryPlan::proven_align`; the module doc's
/// placement), or the refusal of a type that is not a scalar or vector the arithmetic family holds
/// on `p`. A vector's lanes must be whole bytes (`<N x i1>` and odd widths are bit-packed in LLVM);
/// one of 5 to 255 lanes is chunked, and a `<1 x T>` (a chunked composite of one scalar) or a
/// vector of more lanes is not implemented.
pub fn leaf_of(
    e: &Entry,
    p: &DeviceProfile,
    layouts: &TypeLayouts,
    ty: AirTypeId,
    align: u64,
    proven: u64,
) -> Result<Leaf, Error> {
    // An aggregate that holds a pointer, which no form holds: refused naming its load.
    crate::lower::arith::aggregate::refuse_load(e.module.types(), ty)?;
    let form = match legal::chunked(e.module.types(), ty) {
        Some((held, lanes)) => Form {
            held: legal::held_on(p, held)?,
            lanes: u8::try_from(lanes)
                .ok()
                .filter(|l| *l > 4)
                .ok_or_else(|| not_lowered(AccessCause::AccessType))?,
        },
        None => form_on(e, p, ty)?,
    };
    let bytes = layouts
        .store_size(ty)
        .ok_or_else(|| not_lowered(AccessCause::AccessType))?;
    let bytes = u32::try_from(bytes).map_err(|_| not_lowered(AccessCause::AccessType))?;
    if form.lanes > 1 {
        let lane_bits = match form.held {
            Held::Int { bits, .. } => bits,
            Held::Float(f) => f.bits(),
            Held::Bool => return Err(not_lowered(AccessCause::AccessType)),
        };
        if !matches!(lane_bits, 8 | 16 | 32 | 64)
            || u32::from(lane_bits / 8) * u32::from(form.lanes) != bytes
        {
            return Err(not_lowered(AccessCause::AccessType));
        }
    } else {
        let bits = form.bits();
        if bytes == 0
            || bytes > 8
            || (form.held != Held::Bool && u32::from(bits).div_ceil(8) != bytes)
        {
            return Err(not_lowered(AccessCause::AccessType));
        }
    }
    // Refuse a non-scalar AIR type that `form_on` accepted (it only accepts scalars and vectors).
    if !matches!(
        e.module.types().get(ty),
        Some(
            Type::Int(_)
                | Type::Half
                | Type::BFloat
                | Type::Float
                | Type::Double
                | Type::Vector { .. }
        )
    ) {
        return Err(not_lowered(AccessCause::AccessType));
    }
    let path = if bytes == 16 && align >= 16 && proven >= 16 {
        Path::Vec4
    } else if bytes == 8 && align >= 8 && proven >= 8 {
        Path::Vec2
    } else if align >= 4 && (bytes > 2 || proven >= 4) {
        Path::Aligned
    } else if bytes <= 2 && u64::from(bytes) <= align {
        Path::OneWord
    } else if proven >= 4 {
        Path::Aligned
    } else {
        Path::Bytes
    };
    Ok(Leaf {
        form,
        bytes,
        path,
        on_word: proven >= 4,
    })
}

/// The units a word memory also loads and stores directly: narrow 1- and 2-byte units, 8-byte
/// `uvec2` units and 16-byte `uvec4` units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Units {
    /// 2-byte units (a `u16` view).
    pub u16: bool,
    /// 1-byte units (a `u8` view).
    pub u8: bool,
    /// 8-byte units (a `uvec2` view).
    pub vec2: bool,
    /// 16-byte units (a `uvec4` view).
    pub vec4: bool,
}

impl Units {
    /// No unit: every access goes through words.
    pub const NONE: Units = Units {
        u16: false,
        u8: false,
        vec2: false,
        vec4: false,
    };

    /// Whether `bytes`-byte units (1, 2, 8, or 16) are available.
    pub fn has(self, bytes: u32) -> bool {
        match bytes {
            1 => self.u8,
            2 => self.u16,
            8 => self.vec2,
            16 => self.vec4,
            _ => false,
        }
    }

    /// Both sets' units.
    pub fn union(self, other: Units) -> Units {
        Units {
            u16: self.u16 || other.u16,
            u8: self.u8 || other.u8,
            vec2: self.vec2 || other.vec2,
            vec4: self.vec4 || other.vec4,
        }
    }

    /// The units both sets have.
    pub fn intersect(self, other: Units) -> Units {
        Units {
            u16: self.u16 && other.u16,
            u8: self.u8 && other.u8,
            vec2: self.vec2 && other.vec2,
            vec4: self.vec4 && other.vec4,
        }
    }

    /// Whether no unit is set.
    pub fn is_empty(self) -> bool {
        !self.u16 && !self.u8 && !self.vec2 && !self.vec4
    }

    /// The units profile `p` can declare as storage-buffer views: a narrow width needs its
    /// storage access and, since requirement derivation asks a declared 8- or 16-bit integer type
    /// for its arithmetic capability (`spirv::requirements`), its integer feature; a `uvec2` or
    /// `uvec4` view needs nothing.
    pub fn storage_on(p: &DeviceProfile) -> Units {
        let l = &p.fields().leaf;
        Units {
            u16: l.storage_buffer_16bit && l.int16,
            u8: l.storage_buffer_8bit && l.int8,
            vec2: true,
            vec4: true,
        }
    }
}

/// The units an access of `leaf` (a `store` or a load) uses where its memory has them: a
/// [`Path::Vec4`] leaf's `uvec4` unit, a [`Path::Vec2`] leaf's `uvec2` unit, a [`Path::OneWord`]
/// leaf's one narrow unit of its size, and an aligned store's partial last word's 2-byte and 1-byte
/// parts. A load of an aligned leaf reads whole words, and a [`Path::Bytes`] leaf joins words, so
/// neither uses one.
pub fn leaf_units(leaf: &Leaf, store: bool) -> Units {
    match leaf.path {
        Path::Vec4 => Units {
            vec4: true,
            ..Units::NONE
        },
        Path::Vec2 => Units {
            vec2: true,
            ..Units::NONE
        },
        Path::OneWord => Units {
            u16: leaf.bytes == 2,
            u8: leaf.bytes == 1,
            ..Units::NONE
        },
        Path::Aligned if store => {
            let tail = leaf.bytes % 4;
            Units {
                u16: tail >= 2,
                u8: tail % 2 == 1,
                ..Units::NONE
            }
        }
        Path::Aligned | Path::Bytes => Units::NONE,
    }
}

/// A memory of 32-bit words addressed by `u32` word index.
pub trait WordMem {
    /// Load word `word`.
    fn read(&mut self, fb: &mut FunctionBuilder<'_>, word: Value) -> BResult<Value>;
    /// Store the whole word `word`.
    fn write(&mut self, fb: &mut FunctionBuilder<'_>, word: Value, value: Value) -> BResult<()>;
    /// Replace the bits `mask` of word `word` by `bits` (which has no bit outside `mask`),
    /// leaving every other bit as another invocation may concurrently write it.
    fn write_bits(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        word: Value,
        mask: Value,
        bits: Value,
    ) -> BResult<()>;
    /// The narrow units this memory also loads and stores directly; none unless it has typed narrow
    /// views.
    fn units(&self) -> Units {
        Units::NONE
    }
    /// Load the `bytes`-byte unit `index` (a `u32` index of such units), zero-extended to a `u32`.
    /// Called only for a unit [`WordMem::units`] has.
    fn read_unit(
        &mut self,
        _fb: &mut FunctionBuilder<'_>,
        _bytes: u32,
        _index: Value,
    ) -> BResult<Value> {
        Err(dangling())
    }
    /// Store the low `8 · bytes` bits of `value` (a `u32`) to the `bytes`-byte unit `index`.
    /// Called only for a unit [`WordMem::units`] has.
    fn write_unit(
        &mut self,
        _fb: &mut FunctionBuilder<'_>,
        _bytes: u32,
        _index: Value,
        _value: Value,
    ) -> BResult<()> {
        Err(dangling())
    }
    /// Load the `uvecN` unit `index` of `N = lanes` words (2 or 4; a `u32` index of `4N`-byte
    /// units): the little-endian words of its bytes. Called only where [`WordMem::units`] has
    /// units of `4N` bytes.
    fn read_vec(
        &mut self,
        _fb: &mut FunctionBuilder<'_>,
        _lanes: u32,
        _index: Value,
    ) -> BResult<Value> {
        Err(dangling())
    }
    /// Store the `uvecN` `value` (`N = lanes`, 2 or 4) to the `4N`-byte unit `index`. Called only
    /// where [`WordMem::units`] has units of `4N` bytes.
    fn write_vec(
        &mut self,
        _fb: &mut FunctionBuilder<'_>,
        _lanes: u32,
        _index: Value,
        _value: Value,
    ) -> BResult<()> {
        Err(dangling())
    }
    /// Whether this memory also loads and stores a leaf's whole words directly
    /// ([`WordMem::read_whole`]): a device address, where one `PhysicalStorageBuffer` access of a
    /// type of up to 16 bytes moves them.
    fn whole(&self) -> bool {
        false
    }
    /// Load the value of type `ty` (a `u32`, a `uvecN`, or a type of their bits; at most 16
    /// bytes, its scalars at most 4 bytes wide) at byte `at` (a multiple of 16) past the word
    /// that holds byte `off`, the first word of a leaf at offset `off` (a multiple of 4 by its
    /// alignment: an offset that is not one reads the word below it, the module doc's placement).
    /// The leaf's offset is proven a multiple of `align` (1, 4, 8 or 16). Called only where
    /// [`WordMem::whole`].
    fn read_whole(
        &mut self,
        _fb: &mut FunctionBuilder<'_>,
        _off: Value,
        _at: u32,
        _ty: TypeId,
        _align: u32,
    ) -> BResult<Value> {
        Err(dangling())
    }
    /// Store `value` (as [`WordMem::read_whole`]'s `ty`) at byte `at` past the word that holds
    /// byte `off`. Called only where [`WordMem::whole`].
    fn write_whole(
        &mut self,
        _fb: &mut FunctionBuilder<'_>,
        _off: Value,
        _at: u32,
        _value: Value,
        _align: u32,
    ) -> BResult<()> {
        Err(dangling())
    }
    /// The test, run by each invocation, of whether the 16 bytes at byte offset `off` are one
    /// 16-byte unit this memory stores in one access ([`WordMem::write_sixteen`]): a `bool` that
    /// holds where the unit's index or device address is a multiple of 16. `None` where the memory
    /// has no such unit.
    fn sixteen(&mut self, _fb: &mut FunctionBuilder<'_>, _off: Value) -> BResult<Option<Value>> {
        Ok(None)
    }
    /// Store `value`, a `uvec4`, as the 16 bytes at byte offset `off`, where
    /// [`WordMem::sixteen`]'s test holds.
    fn write_sixteen(
        &mut self,
        _fb: &mut FunctionBuilder<'_>,
        _off: Value,
        _value: Value,
    ) -> BResult<()> {
        Err(dangling())
    }
}

/// A `uvecN` constant of `lanes` (2 to 4 of them).
fn kvec(fb: &mut FunctionBuilder<'_>, lanes: &[u32]) -> BResult<Value> {
    let u = fb.uint_ty(32)?;
    let len = u8::try_from(lanes.len()).map_err(|_| dangling())?;
    let ty = fb.module().ty(SType::Vector { elem: u, len })?;
    let mut parts = Vec::with_capacity(lanes.len());
    for l in lanes {
        parts.push(fb.u32_const(*l)?);
    }
    let c = fb.module().constant(Constant::Composite {
        ty,
        parts: parts.into(),
    })?;
    fb.module().const_value(c)
}

/// The value of `v` when it is a plain `u32` constant: address arithmetic on values known at
/// translation time is done then, not emitted.
pub fn known(fb: &mut FunctionBuilder<'_>, v: Value) -> BResult<Option<u32>> {
    let Some(bits) = fb.const_scalar(v)? else {
        return Ok(None);
    };
    let ty = fb.value_ty(v)?;
    let is_u32 = matches!(
        fb.module().types().get(ty)?,
        SType::Int {
            width: 32,
            signed: false
        }
    );
    Ok(if is_u32 {
        u32::try_from(bits).ok()
    } else {
        None
    })
}

/// `a op b` on `u32` values: an operand when the other is the operation's identity, zero when the
/// other is its absorbing zero, and otherwise the builder's answer, which is a constant when both
/// are known.
pub fn u32_op(fb: &mut FunctionBuilder<'_>, op: BinOp, a: Value, b: Value) -> BResult<Value> {
    let (x, y) = (known(fb, a)?, known(fb, b)?);
    let shift = matches!(op, BinOp::ShiftLeftLogical | BinOp::ShiftRightLogical);
    match (op, x, y) {
        (BinOp::IAdd | BinOp::ISub | BinOp::BitwiseOr | BinOp::BitwiseXor, _, Some(0)) => Ok(a),
        (BinOp::IAdd | BinOp::BitwiseOr | BinOp::BitwiseXor, Some(0), _) => Ok(b),
        (_, _, Some(0)) if shift => Ok(a),
        (_, Some(0), _) if shift => Ok(a),
        (BinOp::IMul, _, Some(1)) | (BinOp::BitwiseAnd, _, Some(u32::MAX)) => Ok(a),
        (BinOp::IMul, Some(1), _) | (BinOp::BitwiseAnd, Some(u32::MAX), _) => Ok(b),
        (BinOp::IMul | BinOp::BitwiseAnd, Some(0), _)
        | (BinOp::IMul | BinOp::BitwiseAnd, _, Some(0)) => fb.u32_value(0),
        // A sum of a value and a constant is noted, for a consumer that folds the constant
        // (`psb`'s biased offsets).
        (BinOp::IAdd, None, Some(c)) | (BinOp::IAdd, Some(c), None) => {
            let x = if y.is_some() { a } else { b };
            let r = fb.binary(op, a, b)?;
            fb.note_sum(r, x, c);
            Ok(r)
        }
        _ => fb.binary(op, a, b),
    }
}

fn uvec_ty(fb: &mut FunctionBuilder<'_>, len: u8) -> BResult<TypeId> {
    let u = fb.uint_ty(32)?;
    fb.module().ty(SType::Vector { elem: u, len })
}

/// `x >> by` (logical), omitted for 0.
fn shr(fb: &mut FunctionBuilder<'_>, x: Value, by: u32) -> BResult<Value> {
    let s = fb.u32_value(by)?;
    u32_op(fb, BinOp::ShiftRightLogical, x, s)
}

/// `x << by`, omitted for 0.
fn shl(fb: &mut FunctionBuilder<'_>, x: Value, by: u32) -> BResult<Value> {
    let s = fb.u32_value(by)?;
    u32_op(fb, BinOp::ShiftLeftLogical, x, s)
}

fn and(fb: &mut FunctionBuilder<'_>, x: Value, m: u32) -> BResult<Value> {
    let m = fb.u32_value(m)?;
    u32_op(fb, BinOp::BitwiseAnd, x, m)
}

fn or(fb: &mut FunctionBuilder<'_>, a: Value, b: Value) -> BResult<Value> {
    u32_op(fb, BinOp::BitwiseOr, a, b)
}

/// The low `bytes` bytes set (`bytes <= 4`).
fn byte_mask(bytes: u32) -> u32 {
    if bytes >= 4 {
        u32::MAX
    } else {
        (1u32 << (8 * bytes)) - 1
    }
}

/// The 64-bit value of words `lo`, `hi`, bitcast to `to` (a 64-bit scalar).
fn join64(fb: &mut FunctionBuilder<'_>, lo: Value, hi: Value, to: TypeId) -> BResult<Value> {
    let v2 = uvec_ty(fb, 2)?;
    let pair = fb.composite_construct(v2, &[lo, hi])?;
    fb.convert(ConvOp::Bitcast, pair, to)
}

/// The two words of a 64-bit scalar.
fn split64(fb: &mut FunctionBuilder<'_>, x: Value) -> BResult<(Value, Value)> {
    let v2 = uvec_ty(fb, 2)?;
    let pair = fb.convert(ConvOp::Bitcast, x, v2)?;
    Ok((
        fb.composite_extract(pair, &[0])?,
        fb.composite_extract(pair, &[1])?,
    ))
}

/// The SPIR-V type of the chunked vector of `form`'s element and lanes.
fn chunked_ty(fb: &mut FunctionBuilder<'_>, form: Form) -> BResult<TypeId> {
    let d = legal::chunked_demote(form.held, u32::from(form.lanes));
    legal::spirv_type(fb.module(), &d)?.ok_or_else(dangling)
}

/// A word index outside the leaf: an internal invariant failure, reported as a dangling value.
fn dangling() -> BuildError {
    BuildError::Dangling(Dangling::Value(Value::new(u32::MAX)))
}

/// Word `i` of `words`.
fn word(words: &[Value], i: usize) -> BResult<Value> {
    words.get(i).copied().ok_or_else(dangling)
}

/// The bytes of one lane of a vector leaf (its lanes are whole bytes, [`leaf_of`]).
fn lane_bytes(form: Form) -> u32 {
    u32::from(form.bits() / 8)
}

/// Lane `i` of a vector leaf sits at byte `at(i)`: the word holding it and the bit shift of its
/// first byte in that word.
fn lane_at(form: Form, i: u32) -> (usize, u32) {
    let at = i * lane_bytes(form);
    ((at / 4) as usize, 8 * (at % 4))
}

/// The register value of `leaf` from its little-endian `words` (`leaf.words()` of them; bytes
/// past `leaf.bytes` may hold anything).
pub fn value_of(fb: &mut FunctionBuilder<'_>, leaf: &Leaf, words: &[Value]) -> BResult<Value> {
    let form = leaf.form;
    if leaf.chunked() {
        let mut parts = Vec::new();
        for (chunk, first) in leaf.chunks() {
            let ws = words
                .get(first..first + chunk.words() as usize)
                .ok_or_else(dangling)?;
            parts.push(value_of(fb, &chunk, ws)?);
        }
        let ty = chunked_ty(fb, form)?;
        return fb.composite_construct(ty, &parts);
    }
    if form.lanes > 1 {
        if let Some(v) = vector_of(fb, form, words)? {
            return Ok(v);
        }
    }
    let scalar = Form { lanes: 1, ..form };
    let elem = ops::elem_ty(fb, form.held)?;
    let lane = |fb: &mut FunctionBuilder<'_>, i: u32| -> BResult<Value> {
        match form.held {
            Held::Bool => {
                let b = and(fb, word(words, 0)?, 0xFF)?;
                let zero = fb.u32_value(0)?;
                fb.binary(BinOp::INotEqual, b, zero)
            }
            Held::Int {
                bits,
                container: 32,
            } => {
                let lane_bytes = if form.lanes == 1 {
                    leaf.bytes
                } else {
                    u32::from(bits / 8)
                };
                let at = i * lane_bytes;
                let w = word(words, (at / 4) as usize)?;
                let x = shr(fb, w, 8 * (at % 4))?;
                if bits >= 32 {
                    Ok(x)
                } else {
                    and(fb, x, (1u32 << bits) - 1)
                }
            }
            Held::Int { bits, .. } => {
                // A 64-bit container: an `i33..i64` scalar or an `i64` lane.
                let at = (i * 8 / 4) as usize;
                let lo = word(words, at)?;
                let hi = match words.get(at + 1) {
                    Some(h) => *h,
                    None => fb.u32_value(0)?,
                };
                let hi_bits = u32::from(bits.saturating_sub(32));
                let hi = if hi_bits >= 32 {
                    hi
                } else {
                    and(fb, hi, (1u32 << hi_bits) - 1)?
                };
                join64(fb, lo, hi, elem)
            }
            Held::Float(FloatFmt::Half | FloatFmt::BFloat) => {
                // A narrow float is held widened: its 16 format bits (`from_bits` reads only the
                // low 16 bits), a `half` widened from its word where the device widens it.
                let at = 2 * i;
                let w = (at / 4) as usize;
                let h = shr(fb, word(words, w)?, 8 * (at % 4))?;
                let tail = words.get(w..).ok_or_else(dangling)?;
                narrow::from_word_halves(fb, scalar, tail, (at % 4) / 2, h)
            }
            Held::Float(FloatFmt::F64) => {
                let lo = word(words, (2 * i) as usize)?;
                let hi = word(words, (2 * i + 1) as usize)?;
                join64(fb, lo, hi, elem)
            }
            Held::Float(FloatFmt::F32) => {
                let w = word(words, i as usize)?;
                fb.convert(ConvOp::Bitcast, w, elem)
            }
        }
    };
    if form.lanes == 1 {
        return lane(fb, 0);
    }
    let mut lanes = Vec::with_capacity(usize::from(form.lanes));
    for i in 0..u32::from(form.lanes) {
        lanes.push(lane(fb, i)?);
    }
    let ty = ops::ty(fb, form)?;
    fb.composite_construct(ty, &lanes)
}

/// A vector leaf's register value, its lanes converted as one vector: each lane's word gathered
/// into a `uvecN`, then one shift and mask for sub-word lanes, one exact narrow-float decode, or
/// one bitcast. `None` for the lane types converted lane by lane (64-bit lanes of a 3- or 4-lane
/// vector, whose words do not fit one SPIR-V vector).
fn vector_of(fb: &mut FunctionBuilder<'_>, form: Form, words: &[Value]) -> BResult<Option<Value>> {
    let n = form.lanes;
    let gathered = |fb: &mut FunctionBuilder<'_>| -> BResult<(Value, Vec<u32>)> {
        let mut src = Vec::with_capacity(usize::from(n));
        let mut shifts = Vec::with_capacity(usize::from(n));
        for i in 0..u32::from(n) {
            let (w, sh) = lane_at(form, i);
            src.push(word(words, w)?);
            shifts.push(sh);
        }
        let ty = uvec_ty(fb, n)?;
        Ok((fb.composite_construct(ty, &src)?, shifts))
    };
    // The low `bits` of each lane of `v`, moved down from their shifts.
    let low_bits = |fb: &mut FunctionBuilder<'_>, v: Value, shifts: &[u32], bits: u8| {
        let v = if shifts.iter().all(|s| *s == 0) {
            v
        } else {
            let s = kvec(fb, shifts)?;
            fb.binary(BinOp::ShiftRightLogical, v, s)?
        };
        if bits >= 32 {
            return Ok(v);
        }
        let u = Form {
            held: Held::Int {
                bits: 32,
                container: 32,
            },
            lanes: n,
        };
        let m = ops::splat(fb, u, (1u64 << bits) - 1)?;
        fb.binary(BinOp::BitwiseAnd, v, m)
    };
    Ok(Some(match form.held {
        Held::Int {
            bits,
            container: 32,
        } => {
            let (v, shifts) = gathered(fb)?;
            low_bits(fb, v, &shifts, bits)?
        }
        Held::Float(FloatFmt::Half | FloatFmt::BFloat) => {
            // A narrow float is held widened: one decode of every lane's bits, which reads only
            // each lane's low 16 bits, or a `half` vector widened from its words at once where the
            // device widens it (its lanes are the words' halves in order).
            let (v, shifts) = gathered(fb)?;
            let h = low_bits(fb, v, &shifts, 32)?;
            narrow::from_word_halves(fb, form, words, 0, h)?
        }
        Held::Float(FloatFmt::F32) => {
            let (v, _) = gathered(fb)?;
            let ty = ops::ty(fb, form)?;
            fb.convert(ConvOp::Bitcast, v, ty)?
        }
        Held::Int { container: 64, .. } | Held::Float(FloatFmt::F64) if n == 2 => {
            let ty = uvec_ty(fb, 4)?;
            let mut src = Vec::with_capacity(4);
            for i in 0..4 {
                src.push(word(words, i)?);
            }
            let v = fb.composite_construct(ty, &src)?;
            let ty = ops::ty(fb, form)?;
            fb.convert(ConvOp::Bitcast, v, ty)?
        }
        _ => return Ok(None),
    }))
}

/// The little-endian words of register value `v` of `leaf` (`leaf.words()` of them; bytes past
/// `leaf.bytes` are zero).
pub fn words_of(fb: &mut FunctionBuilder<'_>, leaf: &Leaf, v: Value) -> BResult<Vec<Value>> {
    let form = leaf.form;
    if leaf.chunked() {
        let mut out = Vec::with_capacity(leaf.words() as usize);
        for (c, (chunk, _)) in leaf.chunks().into_iter().enumerate() {
            let x = fb.composite_extract(v, &[c as u32])?;
            out.extend(words_of(fb, &chunk, x)?);
        }
        return Ok(out);
    }
    if form.lanes > 1 {
        if let Some(ws) = vector_words(fb, leaf, v)? {
            return Ok(ws);
        }
    }
    let scalar = Form { lanes: 1, ..form };
    let n = leaf.words() as usize;
    let lane_of = |fb: &mut FunctionBuilder<'_>, i: u32| -> BResult<Value> {
        if form.lanes == 1 {
            Ok(v)
        } else {
            fb.composite_extract(v, &[i])
        }
    };
    let mut out: Vec<Option<Value>> = vec![None; n];
    for i in 0..u32::from(form.lanes) {
        let x = lane_of(fb, i)?;
        match form.held {
            Held::Bool => {
                let one = fb.u32_value(1)?;
                let zero = fb.u32_value(0)?;
                let b = fb.select(x, one, zero)?;
                put(fb, &mut out, 0, b)?;
            }
            Held::Int {
                bits,
                container: 32,
            } => {
                let lane_bytes = if form.lanes == 1 {
                    leaf.bytes
                } else {
                    u32::from(bits / 8)
                };
                let x = ops::mask(fb, scalar, x)?;
                put(fb, &mut out, i * lane_bytes, x)?;
            }
            Held::Int { .. } | Held::Float(FloatFmt::F64) => {
                let x = ops::mask(fb, scalar, x)?;
                let (lo, hi) = split64(fb, x)?;
                put(fb, &mut out, 8 * i, lo)?;
                if 8 * i + 4 < leaf.bytes {
                    put(fb, &mut out, 8 * i + 4, hi)?;
                }
            }
            Held::Float(FloatFmt::Half | FloatFmt::BFloat) => {
                // A narrow float is held widened: its 16 format bits, a `half`'s by the device's
                // narrowing (`narrow::to_bits`).
                let w = narrow::to_bits(fb, scalar, x)?;
                put(fb, &mut out, 2 * i, w)?;
            }
            Held::Float(FloatFmt::F32) => {
                let u = fb.uint_ty(32)?;
                let w = fb.convert(ConvOp::Bitcast, x, u)?;
                put(fb, &mut out, 4 * i, w)?;
            }
        }
    }
    filled(fb, out)
}

/// OR `x` (a `u32` whose bits sit at byte `at % 4` of word `at / 4`) into `out`.
fn put(fb: &mut FunctionBuilder<'_>, out: &mut [Option<Value>], at: u32, x: Value) -> BResult<()> {
    let x = shl(fb, x, 8 * (at % 4))?;
    match out.get_mut((at / 4) as usize) {
        Some(Some(prev)) => {
            let merged = or(fb, *prev, x)?;
            *prev = merged;
        }
        Some(s @ None) => *s = Some(x),
        None => return Err(dangling()),
    }
    Ok(())
}

/// The words of `out`, a word no lane reached being zero.
fn filled(fb: &mut FunctionBuilder<'_>, out: Vec<Option<Value>>) -> BResult<Vec<Value>> {
    let mut words = Vec::with_capacity(out.len());
    for w in out {
        words.push(match w {
            Some(w) => w,
            None => fb.u32_value(0)?,
        });
    }
    Ok(words)
}

/// A vector leaf's words, its lanes converted as one vector: one bitcast, one exact narrow-float
/// encode, or one shift placing every sub-word lane at its byte, then the lanes extracted and
/// merged into their words. `None` as for [`vector_of`].
fn vector_words(
    fb: &mut FunctionBuilder<'_>,
    leaf: &Leaf,
    v: Value,
) -> BResult<Option<Vec<Value>>> {
    let form = leaf.form;
    let n = form.lanes;
    // `u` (a `uvecN` of zero-extended lane bits) placed at each lane's byte and merged per word.
    let placed = |fb: &mut FunctionBuilder<'_>, u: Value| -> BResult<Vec<Value>> {
        let shifts: Vec<u32> = (0..u32::from(n)).map(|i| lane_at(form, i).1).collect();
        let u = if shifts.iter().all(|s| *s == 0) {
            u
        } else {
            let s = kvec(fb, &shifts)?;
            fb.binary(BinOp::ShiftLeftLogical, u, s)?
        };
        let mut out: Vec<Option<Value>> = vec![None; leaf.words() as usize];
        for i in 0..u32::from(n) {
            let x = fb.composite_extract(u, &[i])?;
            let (w, _) = lane_at(form, i);
            match out.get_mut(w) {
                Some(Some(prev)) => {
                    let merged = or(fb, *prev, x)?;
                    *prev = merged;
                }
                Some(s @ None) => *s = Some(x),
                None => return Err(dangling()),
            }
        }
        filled(fb, out)
    };
    Ok(Some(match form.held {
        Held::Int { container: 32, .. } => {
            let v = ops::mask(fb, form, v)?;
            placed(fb, v)?
        }
        Held::Float(FloatFmt::Half | FloatFmt::BFloat) => {
            // A narrow float is held widened: one encode of every lane, a `half`'s by the
            // device's narrowing (`narrow::to_bits`).
            let bits = narrow::to_bits(fb, form, v)?;
            placed(fb, bits)?
        }
        Held::Float(FloatFmt::F32) => {
            let ty = uvec_ty(fb, n)?;
            let u = fb.convert(ConvOp::Bitcast, v, ty)?;
            placed(fb, u)?
        }
        Held::Int { container: 64, .. } | Held::Float(FloatFmt::F64) if n == 2 => {
            let v = ops::mask(fb, form, v)?;
            let ty = uvec_ty(fb, 4)?;
            let u = fb.convert(ConvOp::Bitcast, v, ty)?;
            let mut out = Vec::with_capacity(4);
            for i in 0..4 {
                out.push(fb.composite_extract(u, &[i])?);
            }
            out
        }
        _ => return Ok(None),
    }))
}

/// Whether a vector unit's leaf (8 or 16 bytes) has a register value of the `uvecN`'s bits:
/// 32-bit lanes, or 64-bit ones, filling its bytes, held natively (not chunked).
fn vec_bits(leaf: &Leaf) -> bool {
    let form = leaf.form;
    let lanes = u32::from(form.lanes);
    !leaf.chunked()
        && match form.held {
            Held::Int {
                bits: 32,
                container: 32,
            }
            | Held::Float(FloatFmt::F32) => 4 * lanes == leaf.bytes,
            Held::Int {
                bits: 64,
                container: 64,
            }
            | Held::Float(FloatFmt::F64) => 8 * lanes == leaf.bytes,
            _ => false,
        }
}

/// `v` as type `to` of the same bits. The builder splits 64-bit integer lanes into words
/// with a shift and two conversions per lane.
fn as_bits(fb: &mut FunctionBuilder<'_>, v: Value, to: TypeId) -> BResult<Value> {
    if fb.value_ty(v)? == to {
        return Ok(v);
    }
    fb.convert(ConvOp::Bitcast, v, to)
}

/// The register value of 8- or 16-byte `leaf` from `v`, the `uvec2` or `uvec4` of its
/// little-endian words: one bitcast where its bits are the vector's ([`vec_bits`]), else
/// [`value_of`] of the words.
fn value_of_vec(fb: &mut FunctionBuilder<'_>, leaf: &Leaf, v: Value) -> BResult<Value> {
    if vec_bits(leaf) {
        let ty = ops::ty(fb, leaf.form)?;
        return as_bits(fb, v, ty);
    }
    let mut words = Vec::with_capacity(leaf.words() as usize);
    for i in 0..leaf.words() {
        words.push(fb.composite_extract(v, &[i])?);
    }
    value_of(fb, leaf, &words)
}

/// The `uvec2` or `uvec4` of 8- or 16-byte `leaf`'s register value `v`, its little-endian words:
/// [`as_bits`] where its bits are the vector's ([`vec_bits`]), else [`words_of`] gathered.
fn vec_of(fb: &mut FunctionBuilder<'_>, leaf: &Leaf, v: Value) -> BResult<Value> {
    let lanes = u8::try_from(leaf.words()).map_err(|_| dangling())?;
    let ty = uvec_ty(fb, lanes)?;
    if vec_bits(leaf) {
        return as_bits(fb, v, ty);
    }
    let words = words_of(fb, leaf, v)?;
    fb.composite_construct(ty, &words)
}

/// `off + c` in `u32`, omitted for 0.
fn add(fb: &mut FunctionBuilder<'_>, off: Value, c: u32) -> BResult<Value> {
    let c = fb.u32_value(c)?;
    u32_op(fb, BinOp::IAdd, off, c)
}

/// The index of the `bytes`-byte unit (1 or 2) at byte offset `off`, a multiple of `bytes`.
fn unit_index(fb: &mut FunctionBuilder<'_>, off: Value, bytes: u32) -> BResult<Value> {
    shr(fb, off, bytes / 2)
}

/// `(word index, bit shift)` of byte offset `off`.
fn locate(fb: &mut FunctionBuilder<'_>, off: Value) -> BResult<(Value, Value)> {
    let two = fb.u32_value(2)?;
    let three = fb.u32_value(3)?;
    let w = u32_op(fb, BinOp::ShiftRightLogical, off, two)?;
    let b = u32_op(fb, BinOp::BitwiseAnd, off, three)?;
    let s = u32_op(fb, BinOp::ShiftLeftLogical, b, three)?;
    Ok((w, s))
}

/// A word memory as the context of a construct's arms.
struct Mem<'m>(&'m mut dyn WordMem);

/// Whether a leaf at byte shift `sh` (`8 · (off mod 4)`) reaches the word after its
/// `leaf.words()` words.
#[derive(Clone, Copy)]
enum Reach {
    Never,
    Always,
    When(Value),
}

/// Whether a [`Path::Bytes`] leaf at bit shift `sh` reaches into the word after its words: when
/// its first byte's position in its word exceeds the slack `4 · words - bytes`.
fn reaches(fb: &mut FunctionBuilder<'_>, leaf: &Leaf, sh: Value) -> BResult<Reach> {
    let slack = 4 * leaf.words() - leaf.bytes;
    if slack >= 3 {
        return Ok(Reach::Never);
    }
    if let Some(s) = known(fb, sh)? {
        return Ok(if s / 8 > slack {
            Reach::Always
        } else {
            Reach::Never
        });
    }
    let limit = fb.u32_value(8 * slack)?;
    Ok(Reach::When(fb.binary(BinOp::UGreaterThan, sh, limit)?))
}

/// `(lo >> sh) | (hi << (32 - sh))` for a bit shift `sh` in `0..32` (only `lo` for 0). SPIR-V
/// leaves a shift by 32 undefined, so the high part shifts by `1` then `31 - sh`.
fn funnel_down(fb: &mut FunctionBuilder<'_>, lo: Value, hi: Value, sh: Value) -> BResult<Value> {
    if let Some(s) = known(fb, sh)? {
        let x = shr(fb, lo, s)?;
        if s == 0 {
            return Ok(x);
        }
        let y = shl(fb, hi, 32 - s)?;
        return or(fb, x, y);
    }
    let x = u32_op(fb, BinOp::ShiftRightLogical, lo, sh)?;
    let y = shl(fb, hi, 1)?;
    let k31 = fb.u32_value(31)?;
    let back = fb.binary(BinOp::ISub, k31, sh)?;
    let y = u32_op(fb, BinOp::ShiftLeftLogical, y, back)?;
    or(fb, x, y)
}

/// `(cur << sh) | (prev >> (32 - sh))` for a bit shift `sh` in `0..32` (only `cur` for 0), with
/// the high part shifted by `1` then `31 - sh` as in [`funnel_down`].
fn funnel_up(fb: &mut FunctionBuilder<'_>, prev: Value, cur: Value, sh: Value) -> BResult<Value> {
    if let Some(s) = known(fb, sh)? {
        let x = shl(fb, cur, s)?;
        if s == 0 {
            return Ok(x);
        }
        let y = shr(fb, prev, 32 - s)?;
        return or(fb, x, y);
    }
    let x = u32_op(fb, BinOp::ShiftLeftLogical, cur, sh)?;
    let y = shr(fb, prev, 1)?;
    let k31 = fb.u32_value(31)?;
    let back = fb.binary(BinOp::ISub, k31, sh)?;
    let y = u32_op(fb, BinOp::ShiftRightLogical, y, back)?;
    or(fb, x, y)
}

/// What a whole leaf's offset is proven a multiple of: 16 or 8 ([`Path::Vec4`], [`Path::Vec2`]), 4
/// ([`Leaf::on_word`]) or nothing (1).
fn whole_align(leaf: &Leaf) -> u32 {
    match leaf.path {
        Path::Vec4 => 16,
        Path::Vec2 => 8,
        _ if leaf.on_word => 4,
        _ => 1,
    }
}

/// Whether `leaf`'s register value is its words' own bits in a type of 32-bit lanes (a `float`,
/// a `u32` of an `i32`, or a vector of 2 to 4 of them, filling its bytes): its whole access loads
/// and stores that type, with no conversion.
fn native32(leaf: &Leaf) -> bool {
    vec_bits(leaf) && leaf.form.bits() == 32
}

/// The pieces of `words` words a whole leaf moves in: up to four words each, at byte `16 · k`
/// of piece `k`.
fn pieces(words: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..words.div_ceil(4)).map(move |k| (16 * k, (words - 4 * k).min(4)))
}

/// The type of a piece of `n` words (1 to 4): `u32` or `uvecN`.
fn piece_ty(fb: &mut FunctionBuilder<'_>, n: u32) -> BResult<TypeId> {
    match n {
        1 => fb.uint_ty(32),
        n => uvec_ty(fb, u8::try_from(n).map_err(|_| dangling())?),
    }
}

/// Load the leaf of whole words at `off` of a memory that moves them directly
/// ([`WordMem::whole`]): one access of its register type where that is its words' bits in 32-bit
/// lanes ([`native32`]), else one `u32` or `uvecN` per 16 bytes, converted.
fn load_whole(
    fb: &mut FunctionBuilder<'_>,
    mem: &mut dyn WordMem,
    leaf: &Leaf,
    off: Value,
) -> BResult<Value> {
    let align = whole_align(leaf);
    if native32(leaf) {
        let ty = ops::ty(fb, leaf.form)?;
        return mem.read_whole(fb, off, 0, ty, align);
    }
    let mut words = Vec::with_capacity(leaf.words() as usize);
    for (at, n) in pieces(leaf.words()) {
        let ty = piece_ty(fb, n)?;
        let v = mem.read_whole(fb, off, at, ty, align)?;
        if n == leaf.words() && vec_bits(leaf) {
            let ty = ops::ty(fb, leaf.form)?;
            return as_bits(fb, v, ty);
        }
        match n {
            1 => words.push(v),
            _ => {
                for i in 0..n {
                    words.push(fb.composite_extract(v, &[i])?);
                }
            }
        }
    }
    value_of(fb, leaf, &words)
}

/// Store `v` as the leaf of whole words (its bytes a multiple of 4) at `off` of a memory that moves
/// them directly ([`WordMem::whole`]), as [`load_whole`] loads it.
fn store_whole(
    fb: &mut FunctionBuilder<'_>,
    mem: &mut dyn WordMem,
    leaf: &Leaf,
    off: Value,
    v: Value,
) -> BResult<()> {
    let align = whole_align(leaf);
    if native32(leaf) {
        return mem.write_whole(fb, off, 0, v, align);
    }
    if leaf.words() <= 4 && vec_bits(leaf) {
        let ty = piece_ty(fb, leaf.words())?;
        let x = as_bits(fb, v, ty)?;
        return mem.write_whole(fb, off, 0, x, align);
    }
    let words = words_of(fb, leaf, v)?;
    for (at, n) in pieces(leaf.words()) {
        let first = (at / 4) as usize;
        let part = words.get(first..first + n as usize).ok_or_else(dangling)?;
        let x = match part {
            [w] => *w,
            _ => {
                let ty = piece_ty(fb, n)?;
                fb.composite_construct(ty, part)?
            }
        };
        mem.write_whole(fb, off, at, x, align)?;
    }
    Ok(())
}

/// Load `leaf` at byte offset `off` (a `u32`) of `mem`; the register value.
pub fn load(
    fb: &mut FunctionBuilder<'_>,
    mem: &mut dyn WordMem,
    leaf: &Leaf,
    off: Value,
) -> BResult<Value> {
    if mem.whole() && matches!(leaf.path, Path::Vec4 | Path::Vec2 | Path::Aligned) {
        return load_whole(fb, mem, leaf, off);
    }
    let words = match leaf.path {
        // The leaf's one `uvec4` unit at `off / 16`, or `uvec2` unit at `off / 8`.
        Path::Vec4 | Path::Vec2 if mem.units().has(leaf.bytes) => {
            let index = shr(fb, off, leaf.bytes.trailing_zeros())?;
            let v = mem.read_vec(fb, leaf.words(), index)?;
            return value_of_vec(fb, leaf, v);
        }
        Path::Vec4 | Path::Vec2 | Path::Aligned => {
            let two = fb.u32_value(2)?;
            let w = u32_op(fb, BinOp::ShiftRightLogical, off, two)?;
            let mut words = Vec::with_capacity(leaf.words() as usize);
            for j in 0..leaf.words() {
                let at = add(fb, w, j)?;
                words.push(mem.read(fb, at)?);
            }
            words
        }
        // The leaf's one narrow unit, at `off / bytes`.
        Path::OneWord if mem.units().has(leaf.bytes) => {
            let index = unit_index(fb, off, leaf.bytes)?;
            vec![mem.read_unit(fb, leaf.bytes, index)?]
        }
        Path::OneWord => {
            let (w, s) = locate(fb, off)?;
            let x = mem.read(fb, w)?;
            vec![u32_op(fb, BinOp::ShiftRightLogical, x, s)?]
        }
        Path::Bytes => {
            // The leaf's words at `off`'s word and bit shift, and the word after them when the
            // leaf reaches into it; each value word joins two memory words.
            let (w0, sh) = locate(fb, off)?;
            let k = leaf.words();
            let mut m = Vec::with_capacity(k as usize + 1);
            for j in 0..k {
                let at = add(fb, w0, j)?;
                m.push(mem.read(fb, at)?);
            }
            let at = add(fb, w0, k)?;
            let last = match reaches(fb, leaf, sh)? {
                Reach::Never => fb.u32_value(0)?,
                Reach::Always => mem.read(fb, at)?,
                Reach::When(c) => {
                    let then: ArmFn<'_, Mem<'_>> = Box::new(move |fb, mem| {
                        Ok(ArmEnd::FallThrough(vec![mem.0.read(fb, at)?]))
                    });
                    let otherwise: ArmFn<'_, Mem<'_>> =
                        Box::new(|fb, _| Ok(ArmEnd::FallThrough(vec![fb.u32_value(0)?])));
                    let merged = fb.if_(&mut Mem(mem), c, then, Some(otherwise))?;
                    merged.0.first().copied().ok_or_else(dangling)?
                }
            };
            m.push(last);
            let mut out = Vec::with_capacity(k as usize);
            for j in 0..k as usize {
                out.push(funnel_down(fb, word(&m, j)?, word(&m, j + 1)?, sh)?);
            }
            out
        }
    };
    value_of(fb, leaf, &words)
}

/// Store register value `v` as `leaf` at byte offset `off` (a `u32`) of `mem`. Returns whether
/// the store merges a partial word into `mem` through [`WordMem::write_bits`] (the sub-word
/// store). In a buffer slot those are two word atomics, which read the word they modify (the
/// Vulkan memory model's "reads"), so the slot's reported access includes a read.
pub fn store(
    fb: &mut FunctionBuilder<'_>,
    mem: &mut dyn WordMem,
    leaf: &Leaf,
    off: Value,
    v: Value,
) -> BResult<bool> {
    // Whole words moved directly: no partial word to merge.
    if mem.whole()
        && matches!(leaf.path, Path::Vec4 | Path::Vec2 | Path::Aligned)
        && leaf.bytes % 4 == 0
    {
        store_whole(fb, mem, leaf, off, v)?;
        return Ok(false);
    }
    // The leaf's one `uvec4` unit at `off / 16`, or `uvec2` unit at `off / 8`.
    if matches!(leaf.path, Path::Vec4 | Path::Vec2) && mem.units().has(leaf.bytes) {
        let x = vec_of(fb, leaf, v)?;
        let index = shr(fb, off, leaf.bytes.trailing_zeros())?;
        mem.write_vec(fb, leaf.words(), index, x)?;
        return Ok(false);
    }
    let mut merged = false;
    let words = words_of(fb, leaf, v)?;
    match leaf.path {
        Path::Vec4 | Path::Vec2 | Path::Aligned => {
            let two = fb.u32_value(2)?;
            let w = u32_op(fb, BinOp::ShiftRightLogical, off, two)?;
            let units = mem.units().intersect(leaf_units(leaf, true));
            for j in 0..leaf.words() {
                let at = add(fb, w, j)?;
                let x = word(&words, j as usize)?;
                let covered = leaf.bytes - 4 * j;
                if covered >= 4 {
                    mem.write(fb, at, x)?;
                } else if units == leaf_units(leaf, true) {
                    // The partial word's bytes as narrow units: a 2-byte part at the word's start,
                    // then a 1-byte part.
                    let mut done = 0;
                    for size in [2u32, 1] {
                        if covered - done >= size {
                            let byte = add(fb, off, 4 * j + done)?;
                            let index = unit_index(fb, byte, size)?;
                            let part = shr(fb, x, 8 * done)?;
                            mem.write_unit(fb, size, index, part)?;
                            done += size;
                        }
                    }
                } else {
                    let m = fb.u32_value(byte_mask(covered))?;
                    mem.write_bits(fb, at, m, x)?;
                    merged = true;
                }
            }
        }
        // The leaf's one narrow unit, at `off / bytes`.
        Path::OneWord if mem.units().has(leaf.bytes) => {
            let index = unit_index(fb, off, leaf.bytes)?;
            mem.write_unit(fb, leaf.bytes, index, word(&words, 0)?)?;
        }
        Path::OneWord => {
            let (w, s) = locate(fb, off)?;
            let m = fb.u32_value(byte_mask(leaf.bytes))?;
            let x = word(&words, 0)?;
            let x = u32_op(fb, BinOp::BitwiseAnd, x, m)?;
            let mask = u32_op(fb, BinOp::ShiftLeftLogical, m, s)?;
            let bits = u32_op(fb, BinOp::ShiftLeftLogical, x, s)?;
            mem.write_bits(fb, w, mask, bits)?;
            merged = true;
        }
        Path::Bytes => {
            // Memory word `j` takes value word `j`'s low bytes and word `j - 1`'s high bytes at
            // `off`'s bit shift; the word after the leaf's words only when the leaf reaches into
            // it.
            let (w0, sh) = locate(fb, off)?;
            let k = leaf.words();
            let reach = reaches(fb, leaf, sh)?;
            let zero = fb.u32_value(0)?;
            let part = |fb: &mut FunctionBuilder<'_>, j: u32| -> BResult<(Value, Value)> {
                if j >= k {
                    return Ok((zero, zero));
                }
                let m = fb.u32_value(byte_mask(leaf.bytes - 4 * j))?;
                Ok((word(&words, j as usize)?, m))
            };
            for j in 0..=k {
                let (cur, cur_mask) = part(fb, j)?;
                let (prev, prev_mask) = match j.checked_sub(1) {
                    Some(i) => part(fb, i)?,
                    None => (zero, zero),
                };
                let bits = funnel_up(fb, prev, cur, sh)?;
                let mask = funnel_up(fb, prev_mask, cur_mask, sh)?;
                let at = add(fb, w0, j)?;
                // A word between the first and the last holds four of the leaf's bytes.
                let whole = j > 0 && leaf.bytes >= 4 * (j + 1);
                match (j < k, reach) {
                    (true, _) if whole => mem.write(fb, at, bits)?,
                    (true, _) | (false, Reach::Always) => {
                        mem.write_bits(fb, at, mask, bits)?;
                        merged = true;
                    }
                    (false, Reach::Never) => {}
                    (false, Reach::When(c)) => {
                        let then: ArmFn<'_, Mem<'_>> = Box::new(move |fb, mem| {
                            mem.0.write_bits(fb, at, mask, bits)?;
                            Ok(ArmEnd::FallThrough(Vec::new()))
                        });
                        fb.if_(&mut Mem(mem), c, then, None)?;
                        merged = true;
                    }
                }
            }
        }
    }
    Ok(merged)
}

/// The zero of `leaf`'s register form (the value of a contained out-of-bounds load).
pub fn zero(fb: &mut FunctionBuilder<'_>, leaf: &Leaf) -> BResult<Value> {
    let ty = if leaf.chunked() {
        chunked_ty(fb, leaf.form)?
    } else {
        ops::ty(fb, leaf.form)?
    };
    let c = fb.module().constant(Constant::Null { ty })?;
    fb.module().const_value(c)
}

/// The contained load of `leaf`: its loaded value `v` where `inb` holds, else its [`zero`]. A
/// narrow float keeps the bits it was decoded from ([`narrow::select_zero`]), each chunk its own
/// for a chunked leaf, so a store of the contained value writes the loaded bits.
pub fn contained(
    fb: &mut FunctionBuilder<'_>,
    leaf: &Leaf,
    inb: Value,
    v: Value,
) -> BResult<Value> {
    if narrow_float(leaf) && leaf.chunked() {
        let mut parts = Vec::new();
        for (i, (chunk, _)) in (0u32..).zip(leaf.chunks()) {
            let part = fb.composite_extract(v, &[i])?;
            parts.push(contained(fb, &chunk, inb, part)?);
        }
        let ty = chunked_ty(fb, leaf.form)?;
        return fb.composite_construct(ty, &parts);
    }
    let z = zero(fb, leaf)?;
    narrow::select_zero(fb, leaf.form, inb, v, z)
}

/// The values an arm of a merge (a switch over a pointer's candidate buffers) carries for `leaf`'s
/// value `v`, or for its [`zero`] where `v` is `None`: the value, and for a narrow float its parts
/// (each chunk of a chunked leaf, else the value) followed by the bits each part moves
/// ([`narrow::moved_bits`]). [`merged`] makes the merged value from them, so a store of it writes
/// the bits each arm carried, a NaN's payload included, as a store of a [`contained`] load does.
pub fn carried(fb: &mut FunctionBuilder<'_>, leaf: &Leaf, v: Option<Value>) -> BResult<Vec<Value>> {
    if !narrow_float(leaf) {
        return Ok(vec![match v {
            Some(v) => v,
            None => zero(fb, leaf)?,
        }]);
    }
    let parts = moved_parts(leaf);
    let mut out = Vec::with_capacity(2 * parts.len());
    for (i, part) in (0u32..).zip(&parts) {
        out.push(match v {
            Some(v) if leaf.chunked() => fb.composite_extract(v, &[i])?,
            Some(v) => v,
            None => zero(fb, part)?,
        });
    }
    for (i, part) in parts.iter().enumerate() {
        let x = word(&out, i)?;
        let bits = narrow::moved_bits(fb, part.form, x)?;
        out.push(bits);
    }
    Ok(out)
}

/// The value of `leaf` that a merge of [`carried`] arms yields from its merged `values`: each
/// part's merged bits noted for its merged part ([`narrow::note_moved`]), and the parts of a
/// chunked leaf rebuilt into its value.
pub fn merged(fb: &mut FunctionBuilder<'_>, leaf: &Leaf, values: &[Value]) -> BResult<Value> {
    if !narrow_float(leaf) {
        return word(values, 0);
    }
    let parts = moved_parts(leaf);
    if values.len() != 2 * parts.len() {
        return Err(dangling());
    }
    let (xs, bits) = values.split_at(parts.len());
    for ((part, x), b) in parts.iter().zip(xs).zip(bits) {
        narrow::note_moved(fb, part.form, *x, *b);
    }
    if !leaf.chunked() {
        return word(xs, 0);
    }
    let ty = chunked_ty(fb, leaf.form)?;
    fb.composite_construct(ty, xs)
}

/// Whether `leaf` holds a narrow float (`half`, `bfloat`), whose moves carry its bits.
fn narrow_float(leaf: &Leaf) -> bool {
    matches!(
        leaf.form.float_fmt(),
        Some(FloatFmt::Half | FloatFmt::BFloat)
    )
}

/// The parts a narrow leaf's moves carry with their bits: each chunk of a chunked leaf, else the
/// leaf.
fn moved_parts(leaf: &Leaf) -> Vec<Leaf> {
    if leaf.chunked() {
        leaf.chunks().into_iter().map(|(chunk, _)| chunk).collect()
    } else {
        vec![*leaf]
    }
}

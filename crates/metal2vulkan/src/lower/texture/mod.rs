//! `lower::texture`: image reads, writes, atomics, queries, fences, and null checks.
//!
//! **Handles** (`memory::handles`). A texture operand is resolved to its static candidates: a
//! parameter bound to one `[[texture(n)]]` slot, an element of a texture array, or a handle
//! selected or merged by a phi from those and the null texture. One candidate is that slot's
//! binding; several are a switch-at-use on the handle index ([`TextureStrategy::Switch`]), one arm
//! per slot and a null arm (a read or query is 0, a write dropped, `is_null` true).
//!
//! **Heap handles** (`memory::handles`). A texture handle loaded from an argument buffer is a set-1
//! heap element. The handles `phi`, `select`, and `freeze` merge, and the loads of one
//! argument-buffer member, form a group ([`HeapPlan`], `memory::handles::HeapGroups`), declared
//! once, from all of its uses, as one runtime array of the heap class its shape, texel class, and
//! member access name, like a slot ([`ImageRef::Heap`]). A group that is only queried has no texel
//! class and is declared `Float`: its element is the texture its resource ID names, and a query
//! reads that element whatever its numeric type (a query accesses no texel). An operation indexes
//! that array with the handle, `NonUniform`, and behaves as the static null arm for the null handle
//! (element 0, also every missed id): a read or query is 0, a write is dropped, `is_null` is
//! `handle == 0`. A texture atomic there changes nothing (Vulkan discards an atomic on a null
//! descriptor); where it is guarded it answers 0, the null element's size being 0, and where the
//! device's robustness takes it unguarded its answer is the device's, which Vulkan does not state
//! and Metal leaves undefined for a null texture. The arrays need descriptor indexing
//! (`runtimeDescriptorArray`, `descriptorBindingPartiallyBound`, the class's non-uniform indexing
//! and update-after-bind features), and a storage class formatless access (also one a texture
//! atomic updates, whose reads and writes stay on its formatless class); without them the group is
//! `Unsupported{ArgumentBufferTextures}` naming what is missing, its cause `HeapFeatures`. A depth
//! texture is read through
//! the float class of its shape, declared without `Depth`, and one compared anywhere through the
//! depth-comparison class of its shape, declared `Depth`. A heap texture is sampled through a
//! separate heap sampler (`lower::sampler`); a sampled cube group is a cube class when it is only
//! sampled. A texture buffer group is a texel-buffer class: a uniform texel buffer array where its
//! members are read only, a formatless storage texel buffer array where they are written, each of
//! its numeric type. Reads, writes and atomics of a heap cube by its face are not implemented.
//!
//! **Slots** ([`SlotPlan`]). Every texture slot the function uses is declared once, as one
//! `OpTypeImage` derived from the typed operand positions of the intrinsics that use it (the ABI
//! spells no shape, `air::abi`) and the parameter's declared access: `sample`/`read` textures are
//! sampled images (`Sampled = 1`, format `Unknown`), `write`/`read_write` textures storage images
//! (`Sampled = 2`) whose format is the slot's `StorageImageChoice` (`LowerInputs`). A storage cube
//! is declared as the 2D array of its faces (layer = face + 6 · cube), because Vulkan fetches no
//! cube by face; a sampled cube's read by face, a depth cube's included, samples its cube view at
//! the texel's centre (`slot::samples_cube_element`). Texture buffers are texel buffers, elements
//! of set 1's texel-buffer arrays.
//!
//! **Operations.** `read` is `OpImageFetch` on a sampled image and `OpImageRead` on a storage
//! image; `write` is `OpImageWrite`; `get_*` are `OpImageQuery*`; `fence` is no instruction, as
//! program order orders a thread's own texels; `is_null` tests the slot's resource ID's element for
//! nil. Texels move between the
//! image's 32-bit `vec4` and AIR's held forms: a slot's `half` texels are the device's texels
//! rounded to nearest even (`PrecisionNote::HalfTexelConversion`; a texture buffer's included), and
//! a heap element's `half` texels are rounded exactly, half subnormals and the decoded NaN kept
//! (`narrow::round_texel`; the NaN is the device's decode, `PrecisionNote::DeviceNanEncoding`),
//! 16-bit integers are held zero-extended and written sign-extended, and a storage image of class
//! `SwizzleBgra` or `SrgbEncode` converts in the shader, the latter by the device's sRGB transfer
//! (`PrecisionNote::SrgbTexelDecode` for a read, `PrecisionNote::DevicePackConversion` for a
//! write).
//!
//! **Containment**. A write is discarded out of bounds (Metal's semantics) by a builder-closed
//! bounds check unless the profile's robustness discards it already (`robustImageAccess`;
//! `robustBufferAccess2` for texel buffers). A read out of bounds returns Metal's texel, zero with
//! the pixel format's missing alpha read as 1 ([`ReadCheck`]): the device's under
//! `robustImageAccess2` (`robustBufferAccess2` for texel buffers), otherwise, under containment,
//! the shader clamps the level, coordinate, layer, and sample index into the bound image and
//! selects that texel where one was out of range, its alpha from the texture's resource ID's word
//! when the function observes it (`alpha`). A heap read's alpha is its handle's: a module with such
//! a read takes `memory::handles::Lookup::Flagged` handles, which carry the resource ID word's
//! out-of-bounds-alpha flag in the handle's top bit (masked off before indexing). A cube face or cube index out of range addresses a layer past the 2D-array
//! view, never another cube's face.
//!
//! **Reads through a sampler** (MSL 4.1 §6.13, [`Through`]). Metal 4.1's `read(sampler s, coord
//! [, offset][, lod])` is addressed by `s`'s state: a constexpr sampler's fields, a runtime
//! `[[sampler(n)]]`'s word (its pushed resource ID's), or an
//! argument buffer's sampler's. Measured on an Apple M3 Max (macOS 27.0.1, Apple metal
//! 32023.922, `-std=metal4.1`), each texel naming itself, over 2D (`RGBA32Float`, `RG32Float`,
//! `R32Float`, `R32Uint`, `RGBA32Uint`, `RGBA32Sint`, `R8Unorm`, `A8Unorm`, `BGRA8Unorm`,
//! `Depth32Float`, two swizzled views), 2D array, 3D, 1D, `read_write` 2D and texture buffer
//! textures of one or two levels, through every address mode, border color and mip filter, per axis
//! and mixed, constexpr, runtime and argument-buffer samplers alike:
//! - Its level, under a mip filter (nearest or linear alike), is its own; without one, the base
//!   level. A level past the texture's, or an array layer past its layers, reads zero in every
//!   lane: not the out-of-bounds texel, whose alpha is the format's, and not through a swizzle.
//! - Its signed coordinate plus its offset is tested per axis against that level's extent.
//!   Outside it, an axis whose address mode is `clamp_to_zero` or `clamp_to_border` reads the
//!   border texel, the sampler's border color (under `clamp_to_zero` too) in the format's channels
//!   through the texture's swizzle (`metal::sampler::border_texels`), which a slot's resource
//!   ID's word states; every other mode (`clamp_to_edge`, `repeat`,
//!   `mirrored_repeat`, `mirror_clamp_to_edge`) clamps the index into the level.
//! - A texture buffer's index outside it is addressed as the first texel of a row past its one row:
//!   it reads the border texel where the `t` axis's mode is a border mode, else its first texel,
//!   whatever the `s` and `r` axes' modes; but a runtime `[[sampler(n)]]` whose `s` mode is
//!   `clamp_to_edge` clamps the index (an argument buffer's sampler's reads as a constexpr one's).
//!   The axes were told apart through runtime samplers (the conformance family `read_through`),
//!   constexpr samplers with every axis alike.
//! - The filters, coordinates, comparison, anisotropy, reduction and LOD clamp change nothing.
//!
//! So the level, plane coordinate and layer are addressed before the access, and only a sample
//! index can be out of bounds as a plain read's, contained as above. A heap element's border
//! texels are bits 0-11 of its resource ID's word, which its handle carries (`HANDLE_WORD`), as a
//! slot's are its resource ID's, for a constexpr sampler's color or a runtime or argument-buffer
//! sampler's word's alike. A `ulong` texel's border is not implemented. A sparse read through a
//! sampler reads as the plain one does, its observed residency the constant word (status words,
//! below). A cube's read through a sampler (unclamped on the M3) and a `read_write` texture's at a
//! computed level (Metal 4.1 has no such overload) are refused.
//!
//! **Storage levels**. A storage access reaches its view's base level only
//! (`OpImageRead`/`OpImageWrite` take no `Lod`). A storage slot that is read or written at a level
//! other than the constant 0 is declared as an array of `N` storage images, `N` the most levels a
//! texture of its type can have on the device (`⌊log2 maxImageDimension⌋ + 1`), which the consumer
//! fills with single-level views of the bound texture's levels and neutrals past them. Every access
//! of such a slot indexes the array: by a constant level below `N` as is (the neutral where the
//! texture lacks that level), else by the level clamped below the bound texture's level count
//! (`PushField::TextureLevels`), a `NonUniform` index. A read or write at a level the texture lacks
//! is out of bounds (MSL 4.1 §6.13): Metal ignores the write, and the write is dropped; Metal reads
//! zero components (alpha 1 where the format has none), and the read selects that texel on every
//! profile, whatever the device's robustness, since the element it read is another level or a
//! neutral (the out-of-bounds texel, its alpha from the slot's resource ID's word where the
//! function observes it). `get_num_mip_levels` of a storage texture is the pushed count, 0 for a
//! neutral; of a 1D texture or 1D texture array, sampled or storage, always 0 (Metal has no
//! mipmapped 1D textures). A heap storage image's access at such a level finds the same views and
//! count in a table of the device by the texture's index ([`levels`]). A texture atomic on a slot with
//! level views is not implemented. A heap element's level count is
//! the level count of the sampled view at the same element of the set-1 sampled array
//! (`HeapPlan::levels`): the group declares that sampled class beside its storage class (a query
//! of a storage image needs a sampled one, VUID-StandaloneSpirv-OpImageQuerySizeLod-04659). A
//! `read_write` one is a texture made for shader reads, as Metal requires (Apple's
//! `MTLTextureUsage.shaderWrite` documentation: a read-write texture also accessed with `read()`
//! sets `shaderRead`); a `write` one, made for shader writes alone, has that view where it has
//! more than one level, so its count is one at least where its storage view has a size. A heap
//! texture atomic goes through the `R32ui` / `R32i` class of the group's shape. The group's reads
//! and writes stay on its formatless class (the descriptor holds the member's own view, which only
//! a formatless access reads in its format), and the group is
//! `Unsupported{ArgumentBufferTextures}` (`HeapFeatures`) where the device lacks a feature they
//! need.
//!
//! Why the two classes are safe over one descriptor (Vulkan 1.4.366):
//!
//! - They are two variables of one binding. Every storage-image class is a variable of set 1's one
//!   storage-image binding, and every storage texel-buffer class of its one storage texel-buffer
//!   binding (`pipeline::link`'s identity set), as variables of one set and binding may be
//!   ("DescriptorSet and Binding Assignment"). Where the module writes through either, the
//!   serializer decorates both `Aliased`, without which a consumer may take a read after the atomic
//!   for the read before it (SPIR-V 2.18.2).
//! - Each element holds its texture's own view: the consumer writes element `i` once, with the
//!   storage view of the texture at index `i` in that texture's own format, so a group member of
//!   another format (an `RGBA8Uint` texture beside the atomic's `R32Uint` one) is, through the
//!   `R32ui` variable, a view of `R8G8B8A8_UINT`.
//! - Vulkan ties an `OpTypeImage`'s Image Format to the view only at the access. Neither the
//!   descriptor write (`VkWriteDescriptorSet`, whose valid usage names no format of the shader's)
//!   nor static use binds it: the descriptor validity a dispatch asks of what it accesses
//!   (`VUID-vkCmdDispatch-None-08114`) is of its descriptor type, and the valid usage that ties
//!   the format to the descriptor at `OpLoad` and at `OpImageTexelPointer`
//!   (`VUID-RuntimeSpirv-Result-11343`, `VUID-RuntimeSpirv-Image-11380`) is for variables
//!   decorated `ResourceHeapEXT`, which no module declares. The rule is a texel input
//!   validation of the accessing instruction ("Instruction/Format/Sampler/Image View Validation":
//!   "The SPIR-V Image Format is not compatible with the image view's or buffer view's format"
//!   makes the texel poison), and the atomic needs its view's format to have the atomic feature
//!   (`VUID-vkCmdDispatch-None-02691`, `-07888`), which the `R32` format query grants
//!   (`slot::declare_heap`).
//! - The module reaches the `R32` variable only for the atomic's own texture, which Metal requires
//!   to be `R32Uint` or `R32Sint`: its `OpImageTexelPointer`, and the guard's or compare-exchange's
//!   size query (`atomic::emit`); and, in a group with atomics and queries but no read or write,
//!   whose class is the `R32` one, for size queries, which access no texel. A read or write of a
//!   member never goes through it.
//!
//! The two variables index one array, so their accesses count together where the device decides
//! the array volatile (`slot::finish`): a read through the formatless variable may meet the
//! atomic's out-of-bounds store through the `R32` one.
//!
//! Under the identity domains the level views are no array of the slot's own: they are a run of
//! the set-1 storage array, each element a single-level view of the bound texture's level, in
//! order from its first, and the consumer pushes the run's first element
//! (`PushField::TextureLevelBase`) beside the level count, with no fact. An access at level `l`
//! takes element `first + min(l, max(n, 1) − 1)` within the `l < n` check, `NonUniform` where `l`
//! is not a constant, and the level 0 the first element. A texture of one level is its own run
//! (its resource ID's element), and nil's run is element 0, the null descriptor, of count 0. An
//! access through a handle finds the texture's run in a table of the device by the index of its
//! resource ID ([`levels`]). A `ulong` texture a texture atomic updates is reached so at every
//! level, its first too, in a run of its own of 64-bit views, and a `ulong` texture buffer as the
//! memory it is ([`atomic`], [`memory_words`]).
//!
//! **Size queries at a level** (`emit::level_extent`). A width, height, or depth query at a level
//! that is not the constant 0, of a sampled or storage texture, answers Metal's
//! `max(1, e >> (l & 255))` of the extent `e` of the texture's first level, at every level `l`,
//! past its level count too: it queries no other level, so a storage slot needs no level views
//! for it, and a heap storage element, its texture's first level, answers it too.
//!
//! **Sampling.** Samples, gathers, and LOD queries take a sampler: they are the sampler family's
//! (`lower::sampler`), selected here once the texture's candidates are known, as
//! [`TextureStrategy::Sampling`] (or a switch of them).
//!
//! **Status words** (`status`). A `{T, i8}` result's status word is Metal's residency status: bit 0
//! set when the access touched a texel that is not resident, the only bit MSL reads
//! (`sparse_color::resident()`). A word nothing observes is built as 0; its texel may be taken
//! through `phi`, `select`, and `freeze` copies of the whole result. A word whose effects depend on
//! bit 0 alone (`status::observed`'s demanded bits) is 0 too, resident, of a slot and a heap
//! element alike: a texture that is not sparse is resident throughout, and the runtime makes no
//! sparse texture. Over a texture that is not sparse, Metal's `sparse_sample`, `sparse_gather` and
//! `sparse_read` answer resident on the M3 Max (macOS 27.0.1) and the Radeon Pro 5300M (macOS
//! 26.7.1), and not resident on the UHD Graphics 630 (macOS 26.7.1), each with the texel's colour:
//! both answers are Metal's, and the word is the first. Metal 4.1's `sparse_read` through a sampler
//! answers resident on the M3 Max at each coordinate and level measured, inside the texture, past
//! each edge and past its last level, through edge, border and repeat addressing alike, with the
//! colour a read through that sampler reads. A word with another bit observed, or a whole
//! `{T, i8}` value exposed, is refused.
//!
//! **Atomics** (`atomic`). `atomic_fetch_max` is `OpAtomic{U,S}Max` on the texel pointer of an
//! `R32ui` / `R32i` storage image: a slot's, or a heap group's R32 class element
//! (`slot::declare_heap`); only lane 0 of its result may be read.

pub(crate) mod alias;
mod alpha;
mod atomic;
pub(crate) mod chroma;
mod cooperative;
mod emit;

pub(crate) mod extended_unorm;
mod levels;
pub(crate) mod memory_words;
pub(crate) mod planes;
mod rows;
mod slice;
mod slot;
mod status;
mod swizzles;
mod words;

/// The marks of a handle to a padded plane (`docs/RESOURCE-ID.md`, "A heap handle's marks"), in a
/// function lowered under `LoweringInputs::padded_handles`: the bit of the formats held as codes,
/// and the word's blue border texels reading 1 at opaque black and 0 at opaque white, which no
/// texture's word holds, as a channel that reads 1 at opaque black reads 1 at opaque white too.
/// Neither plane has a blue channel, so its own word holds 0 there.
pub(crate) const PADDED_MARK: u32 =
    extended_unorm::HANDLE_EXTENDED | (0b010 << (HANDLE_WORD_SHIFT + 6));
/// The bits [`PADDED_MARK`] is tested in: its own, the other blue border texels, and the 4:2:2
/// mark, which a handle whose word's bits another kind of texture replaced holds.
pub(crate) const PADDED_MASK: u32 =
    extended_unorm::HANDLE_EXTENDED | chroma::HANDLE_CHROMA | (0b111 << (HANDLE_WORD_SHIFT + 6));
/// The word's green border texel at opaque white in a handle: set for `RG10Unorm_X12`, clear for
/// `R10Unorm_X6`.
pub(crate) const PADDED_GREEN: u32 = 1 << (HANDLE_WORD_SHIFT + 5);

pub use atomic::TexAtomic;
pub(crate) use emit::{
    dispatch, heap_element_index, identity_id, identity_word, padded_image, padded_mark,
    pushed_size, rgb9e5_word, sampled_heap_element, slot_image, with_word, HeapElement, NullLeaf,
    SRGB_DECODE_WORDS, SWIZZLE_WORDS,
};
pub use emit::{emit, held_texel};
pub(crate) use slot::depth_comparison;
pub use status::StatusUse;
#[cfg(test)]
pub(crate) use words::written_words;
pub(crate) use words::{gate as words_gate, rg11b10f_word, HANDLE_WORD, HANDLE_WORD_SHIFT};

use crate::lower::access::handle::{heap_target, static_target, HandleTarget};
use crate::memory::handles::{Candidate, HeapGroups};
use crate::memory::leaf::Coherence;
use crate::memory::provenance::HandleClass;
use crate::pipeline::lower_inputs::{LoweringInputs, StorageImageClass};
use crate::pipeline::sym::{ImageAccess, ImageHandleClass};
#[cfg(test)]
pub use slot::max_levels;
pub use slot::{
    finish, heap_layout_features, HeapPlan, ImageDecl, ReadCheck, SlotPlan, TexelClass,
};
pub(crate) use slot::{identity_class, image_class};
use std::borrow::Cow;

use std::collections::{BTreeMap, BTreeSet};

use crate::air::abi::{AbiInt, Access as AbiAccess, ParamBinding, ParamRole};
use crate::air::intrinsics::{
    AirIntrinsic, AtomicOp, Elem, ImageDim, ImageShape, Layout, Query, SamplerOp, Sign, TexOp,
    TexRole,
};
use crate::air::ir::{Callee, Const, Inst, InstId, InstKind, Users, Value, ValueId};
use crate::budget::Meter;
use crate::error::{
    invariant, ArgumentBufferCause, Error, Feature, FormatCause, ImageblockCause, LowerFamily,
    Unsupported,
};
use crate::lower::arith::{FloatFmt, Form, Held};
use crate::lower::emit::EmitCx;
use crate::lower::sampler::Sampling;
use crate::lower::select::{FamilyPlans, Plan, SelectCx};
use crate::lower::simd::uniform::Uniformity;
use crate::lower::strategy::FamilyStrategy;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::{PushField, SlotClass, SlotRef};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, GlobalId, TypeId, Value as SValue};
use crate::spirv::ir::{ExecMode, Type as SType};

fn refuse() -> Error {
    Unsupported::not_implemented(Feature::Lowering(LowerFamily::Texture)).into()
}

/// How a texel moves between the image's 32-bit `vec4` and AIR's held value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TexelConv {
    /// `float`: as is.
    F32,
    /// `half`, held widened: rounded exactly when read, half subnormals and the decoded NaN kept
    /// (`narrow::round_texel`).
    F16,
    /// A 32-bit integer, held in a `u32`: bitcast.
    I32,
    /// A 16-bit integer, held zero-extended in a `u32`: masked to 16 bits when read, and
    /// sign-extended when written to a signed image (an out-of-range integer texel is undefined
    /// in Vulkan).
    I16 { signed: bool },
    /// Metal's `ulong` texel as the two 32-bit words of an `RG32` image texel, the low word in R
    /// (measured on Apple M3 Max): a read is `(R | G << 32, 0, 0, 1)` (Metal's lanes, the same out
    /// of bounds, where R and G are 0), and a write stores lane 0's low word in R and its high word
    /// in G. Held in `u64`s.
    U64Words,
}

/// The texel an operation reads or writes: its conversion and lane count (4, or 1 for a depth
/// read).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TexelForm {
    pub conv: TexelConv,
    pub lanes: u8,
}

impl TexelForm {
    /// The held form of this texel's lanes as `half`s.
    pub fn half(self) -> Form {
        Form {
            held: Held::Float(FloatFmt::Half),
            lanes: self.lanes,
        }
    }

    /// Whether this texel's lanes are `half`s.
    pub fn is_half(self) -> bool {
        self.conv == TexelConv::F16
    }

    /// The estimated words of converting an image texel to this form ([`held_texel`]) beyond a
    /// strategy's base words: a `half`'s exact rounding.
    pub fn read_words(self) -> u32 {
        match self.conv {
            TexelConv::F16 => crate::lower::arith::narrow::round_texel_words(self.half()),
            _ => 0,
        }
    }
}

/// An image coordinate: the plane coordinate (a held `u32` or `uvecN`), and the array layer or
/// cube face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Coord {
    pub plane: ValueId,
    /// The number of plane components.
    pub lanes: u8,
    pub layer: Option<ValueId>,
    pub face: Option<ValueId>,
}

/// The image an operation reads, writes, or queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageRef {
    /// The texture slot `[[texture(n)]]`.
    Slot(u32),
    /// Element `handle` (a heap handle's value) of the heap array of heap group `group`.
    Heap { group: u32, handle: ValueId },
}

impl ImageRef {
    pub(crate) fn heap(&self) -> bool {
        matches!(self, ImageRef::Heap { .. })
    }
}

/// Whether a `float` access of shape `shape` through a handle may reach a padded plane, a
/// single-level 2D texture, in a function lowered for them (`LoweringInputs::padded_handles`).
pub(crate) fn padded_shape(inputs: &LoweringInputs, shape: ImageShape) -> bool {
    inputs.padded_handles && plain_2d(shape)
}

/// Whether `shape` is a plain 2D texture's.
fn plain_2d(shape: ImageShape) -> bool {
    shape.dim == ImageDim::D2 && !shape.array && !shape.ms && !shape.depth
}

/// A `read`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    pub image: ImageRef,
    pub at: Coord,
    /// The level of a sampled, single-sampled, non-buffer image; of a storage slot, the level of
    /// its level views when it is not the constant 0.
    pub level: Option<ValueId>,
    /// `level` indexes the slot's level views: past the bound level count the read selects Metal's
    /// out-of-bounds texel on every profile, whatever its [`ReadCheck`].
    pub level_views: bool,
    /// The sample index of a multisampled image.
    pub sample: Option<ValueId>,
    pub texel: TexelForm,
    /// The result is `{T, i8}`, with this lowered type.
    pub result: DemoteTy,
    /// The function reads a depth texture, whose value the device's texel is: a heap element's
    /// image is declared one of any `float` format.
    pub depth: bool,
    /// How an out-of-bounds read returns Metal's texel.
    pub check: ReadCheck,
    /// Where the shader selects the out-of-bounds texel (under [`ReadCheck::Shader`], or past a
    /// level-view read's level count), its alpha is the bound format's (the function observes the
    /// alpha): a slot's resource ID's word, or a heap element's out-of-bounds-alpha flag, which its
    /// handle carries; otherwise it is 0.
    pub alpha: bool,
    /// A Metal 4.1 read through a sampler ([`Through`]).
    pub through: Option<Through>,
    /// The read, of a storage slot whose class is `SrgbEncode`, takes the codes of an 8-bit sRGB
    /// format from its UNORM alias and decodes them by the device's transfer
    /// (`emit::srgb_texel`).
    pub srgb_codes: bool,
    /// The slot's variant binds a texture that reads through a swizzle
    /// (`LoweringInputs::storage_swizzles`), which the read applies (`emit::from_image`).
    pub swizzled: bool,
    /// The read, of a texture buffer, takes its texel's channels as the texture buffer's entry of
    /// the swizzle table names them ([`swizzles`]).
    pub by_entry: bool,
    /// The slot's variant binds a texture of this extended-range format: the read decodes the
    /// raw texel ([`extended_range::decode`](crate::lower::arith::extended_range::decode)), and
    /// selects Metal's out-of-bounds texel (zero, alpha the format's) in the shader.
    pub extended: Option<crate::metal::format::ExtendedRange>,
    /// The handle may name a padded plane ([`padded_shape`]), whose codes one arm of the access
    /// reaches.
    pub padded: bool,
    /// A read of a texture of MSL's `memory_coherence_device` (`Texture::device_coherent`): its
    /// coherence, as a buffer's `*_coherent` access takes it ([`device_coherent`]), in place of
    /// the function's.
    pub coherent: Option<Coherence>,
}

/// The words a read or write of `texel` adds, at most, where the function may update a texel of
/// `image` as one 64-bit word: the same access of its 64-bit view in a second arm, or in its memory.
fn word_view_words(image: ImageRef, texel: TexelForm) -> u32 {
    match (texel.conv, image.heap()) {
        (TexelConv::U64Words, true) => 192 + levels::WORDS,
        (TexelConv::U64Words, false) => memory_words::WORDS,
        _ => 0,
    }
}

/// The estimated words of read `r`: coordinate assembly, the access, the texel conversion, and the
/// status composite; the clamps, the in-bounds test, and the out-of-bounds select (with its
/// alpha); the level views' count, index clamp, level test, and select; a heap element's access
/// chain, load, and null select or guard; a read through a sampler's addressing
/// ([`Through::words`]), and a heap element's border texels from the word its handle carries (a
/// shift and two masks, with their constants); and a `half` texel's exact rounding, or an sRGB
/// texel's raw decode.
fn read_words(r: &Read) -> u32 {
    64 + if r.checked() { 80 } else { 0 }
        + if r.alpha { 12 } else { 0 }
        + if r.level_views { 48 } else { 0 }
        + if r.level_views && r.image.heap() {
            levels::WORDS
        } else {
            0
        }
        + if r.image.heap() { 32 } else { 0 }
        + word_view_words(r.image, r.texel)
        + if r.padded {
            // The format test, unsigned fetch, check and conversion in the second arm.
            224 + crate::lower::arith::extended_range::DECODE_WORDS
                + r.texel.read_words()
                + r.through.map_or(0, Through::words)
        } else {
            0
        }
        + r.through.map_or(0, Through::words)
        + match r.through {
            Some(t) if r.image.heap() && t.sampler.bordered() => 32,
            _ => 0,
        }
        + match r.texel.conv {
            // A `float` sampled colour image's decode of an extended-range texture's codes.
            TexelConv::F16 | TexelConv::F32 if !r.depth => extended_unorm::ARM_WORDS,
            _ => 0,
        }
        + if r.swizzled { SWIZZLE_WORDS } else { 0 }
        + if r.by_entry {
            swizzles::TEXEL_SWIZZLE_WORDS
        } else {
            0
        }
        + if r.srgb_codes {
            SRGB_DECODE_WORDS
        } else if r.extended.is_some() {
            crate::lower::arith::extended_range::DECODE_WORDS + r.texel.read_words()
        } else {
            r.texel.read_words()
        }
}

/// A Metal 4.1 `read(sampler s, ...)` (MSL 4.1 §6.13), measured on the M3 Max (macOS 27.0.1,
/// module docs): its signed plane coordinate, plus `offset` where it has one, is addressed by
/// `sampler`'s state at the level it reads ([`ReadSampler`]); a level or layer outside the image
/// reads zero in every lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Through {
    /// The per-component offset (2D, 2D array, and 3D; Metal requires `-8..=7`), where not zero.
    pub offset: Option<ValueId>,
    pub sampler: ReadSampler,
}

/// The sampler state a read through a sampler addresses by: per plane axis (`s`, `t`, `r`)
/// whether an index outside the level reads the border texel (`clamp_to_zero` and
/// `clamp_to_border`) or the edge (every other mode), the border color, and whether it has a mip
/// filter, which reads at the read's level rather than the base level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadSampler {
    /// A constexpr sampler's state; `color` is `MTLSamplerBorderColor`'s value.
    Constant {
        border: [bool; 3],
        color: u32,
        mip: bool,
    },
    /// Runtime sampler slot `n`'s word, its pushed resource ID's (`PushField::SlotGuestBase`).
    Slot(u32),
    /// An argument buffer's sampler, by its handle's value: its sampler table entry's word.
    Heap(ValueId),
}

impl Through {
    /// The estimated words a read through a sampler adds to a plain read: the level's test and
    /// choice, the size query, the offset, the signed clamp and each lane's test, the zero
    /// texel's selection; a runtime sampler's word fields; and where it may read the border, the
    /// border texel's lanes and their selection.
    pub fn words(self) -> u32 {
        let state = match self.sampler {
            ReadSampler::Constant { .. } => 0,
            ReadSampler::Slot(_) => 40,
            ReadSampler::Heap(_) => 40 + crate::memory::handles::SAMPLER_FIELD_WORDS,
        };
        let border = if self.sampler.bordered() { 64 } else { 0 };
        96 + state + border
    }
}

impl ReadSampler {
    /// Whether an index outside the level may read the border texel.
    pub fn bordered(self) -> bool {
        match self {
            ReadSampler::Constant { border, .. } => border.contains(&true),
            ReadSampler::Slot(_) | ReadSampler::Heap(_) => true,
        }
    }
}

impl Read {
    /// The shader clamps the read and selects Metal's out-of-bounds texel.
    pub(crate) fn checked(&self) -> bool {
        self.check == ReadCheck::Shader
    }
}

/// A `write`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Write {
    pub image: ImageRef,
    pub at: Coord,
    /// The level of the slot's level views when it is not the constant 0.
    pub level: Option<ValueId>,
    pub value: ValueId,
    pub texel: TexelForm,
    /// Discard an out-of-bounds write in the shader (no robustness discards it).
    pub guard: bool,
    /// The slot's variant binds a texture of this extended-range format: the write encodes the
    /// raw texel ([`extended_range::encode`](crate::lower::arith::extended_range::encode)).
    pub extended: Option<crate::metal::format::ExtendedRange>,
    /// The handle may name a padded plane ([`padded_shape`]), whose codes one arm of the access
    /// reaches.
    pub padded: bool,
    /// The handle may name a texture stored through a view of another format ([`alias`]), each form
    /// of which one arm of the access reaches.
    pub aliased: bool,
    /// The slot's storage class ([`storage_class`]): a converting one moves or encodes the
    /// written channels (`RotateArgb`'s rotation, `SrgbEncode`'s codes).
    pub class: StorageImageClass,
    /// How an integer texel's lanes are saturated to the bound format's channels ([`int_range`]).
    pub saturate: IntRange,
    /// A fragment function's write in a pipeline of `textureWriteRoundingMode` 2
    /// ([`mode_rounded_write`]): an `RGB9E5Float` word the module computes rounds its mantissas
    /// half up, as Metal's mode 2 stores it (`emit::rgb9e5_word`), else toward zero.
    pub half_up: bool,
    /// A write to a texture of MSL's `memory_coherence_device` (`Texture::device_coherent`): its
    /// coherence, as a buffer's `*_coherent` access takes it ([`device_coherent`]), in place of
    /// the function's.
    pub coherent: Option<Coherence>,
}

/// How an integer texel's write saturates each lane to its channel's range, as the image's
/// signedness reads the 32-bit word (`emit::saturated`): Metal stores the nearest value the
/// channel holds (`uint` 300 into `R8Uint` stores 255, `int` -200 into `R8Sint` -128), where a
/// Vulkan write of a value the format cannot represent is undefined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntRange {
    /// Not an integer texel's write, or every channel holds the written word: stored as it is.
    Full,
    /// The width of each channel (red to alpha) of the format the slot's storage choice declares.
    Widths([u32; 4]),
    /// A slot whose storage choice declares no format: the widths the consumer pushes for the bound
    /// texture (`PushField::TextureIntegerChannels`).
    SlotWord(SlotRef),
}

impl IntRange {
    /// The words of the saturation: a clamp against constants, or the word's load, the bounds'
    /// derivation and the clamp.
    pub(crate) fn words(self) -> u32 {
        match self {
            IntRange::Full => 0,
            IntRange::Widths(_) => 24,
            IntRange::SlotWord(_) => 24 + 48,
        }
    }
}

/// What a `get_*` query reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryKind {
    /// Component `component` of the image size (width 0, height 1, depth 2).
    Size {
        component: u8,
    },
    /// The number of array elements (cubes of a cube array).
    ArraySize,
    Levels,
    /// A 1D texture's or 1D texture array's level count: always 0 (Metal has no mipmapped 1D
    /// textures).
    NoLevels,
    Samples,
}

/// A `get_*` query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryOp {
    pub image: ImageRef,
    pub kind: QueryKind,
    /// The level of a size query of a single-sampled image other than a texel buffer, sampled or
    /// storage, when it is not the constant 0: the query answers from the image's first level
    /// (`emit::level_extent`).
    pub level: Option<ValueId>,
    /// The query is of a slot whose variant binds a two-plane extended-range 3D texture, whose
    /// depth and level count Metal answers otherwise (`emit::planes_volume`).
    pub volume: bool,
    /// The query is the level count of a heap element whose texture may be made for shader writes
    /// alone: the runtime keeps a sampled view of such a texture where it has more than one level,
    /// so one whose storage view has a size has one level at least.
    pub written: bool,
    /// The query is a size of a heap element that may be of a sampled texture or of a storage one
    /// (`HeapGroups::either`): the larger of what the two arrays' elements answer, of which the one
    /// that does not hold the texture is null and answers 0.
    pub either: bool,
}

/// Whether strategy `s` is an imageblock slice write every invocation of the workgroup shares
/// (`cooperative`), which ends in a workgroup barrier. A predicated walk takes it as one of its
/// synchronizations, so every invocation reaches the barrier and the invocations live there write
/// the slice's cells among them (`emit`'s slice), but never as a reason to walk: its guard's branch,
/// at a workgroup-uniform point, is taken by every invocation.
pub fn shared_slice(s: &crate::lower::strategy::Strategy) -> bool {
    matches!(
        s.texture(),
        Some(TextureStrategy::ImageblockSlice(slice))
            if slice.cooperative
    )
}

/// The texture strategies.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextureStrategy {
    Read(Read),
    Write(Write),
    /// A texture atomic.
    Atomic(TexAtomic),
    Query(QueryOp),
    /// `fence`: nothing, as program order orders a thread's own texels.
    Fence,
    /// `is_null`: whether the slot's resource ID's element is nil.
    IsNull {
        index: u32,
    },
    /// `is_null` of a heap handle: the handle is the null (neutral) element.
    HeapIsNull {
        handle: ValueId,
    },
    /// A sample, gather, or LOD query: the sampler family's.
    Sampling(Box<crate::lower::sampler::Sampling>),
    /// `get_null_texture`: the null handle (`memory::handles`).
    NullHandle,
    /// An operation on a multi-candidate texture or sampler: a switch-at-use over the
    /// candidates.
    Switch(Box<Switch>),
    /// A slice write of the kernel's imageblock.
    ImageblockSlice(Box<slice::Slice>),
    /// A sample of a texture slot bound in an extended-range format, emulated by fetches of its
    /// raw texels (`sampler::extended`).
    ExtendedSample(Box<crate::lower::sampler::extended::Sample>),
    /// An operation on the absent handle: a texture or sampler a function constant removed
    /// (`memory::handles::Candidate::Absent`).
    AbsentArgument(AbsentArgument),
    /// Under the identity domains, a texture buffer slot's read, write or width query, whose
    /// texture may be held as words (`words`).
    Words(Box<words::Words>),
    /// Under `LoweringInputs::texture_rows`, a plain 2D texture's read, write or width or height
    /// query, whose texture may be rows of its buffer (`rows`).
    Rows(Box<rows::Rows>),
}

/// An operation on the absent handle, alone or as a switch-at-use's arm. Metal gives a read through
/// a removed texture or sampler no value, so a read, query, sample, gather, atomic, or `is_null` is
/// the absent read: it yields zero. A write or fence of a removed texture is dropped, as Metal
/// drops one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbsentArgument {
    /// What it yields: zero of its result's lowered type, or nothing.
    pub value: NullArm,
}

impl AbsentArgument {
    /// The census name.
    const NAME: &'static str = "texture.absent_argument";

    /// The absent operation of call `at` (`inst`).
    pub(crate) fn select(
        cx: &mut SelectCx<'_>,
        at: InstId,
        inst: &Inst,
    ) -> Result<TextureStrategy, Error> {
        let value = match cx.entry.module.types().get(inst.ty) {
            Some(crate::air::ir::Type::Void) | None => NullArm::Nothing,
            _ => NullArm::Zero(cx.lowered_repr(Value::Inst(at), inst.ty)?),
        };
        Ok(TextureStrategy::AbsentArgument(AbsentArgument { value }))
    }
}

/// What the null arm of a switch-at-use yields: Metal's null texture reads and samples 0, drops
/// writes, and is null (the value is ours, Metal's is open question Q7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NullArm {
    /// The zero value of the result's lowered type.
    Zero(DemoteTy),
    /// `true` (`is_null`).
    True,
    /// No value (a write).
    Nothing,
}

/// An operation on a texture or sampler with several static candidates: nested switches-at-use on
/// each handle, one arm per candidate combination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Switch {
    /// The handle indices dispatched on, outermost first (the texture's, then the sampler's).
    pub handles: Vec<ValueId>,
    /// Each arm: its case literal per handle (the candidates' handle indices), and the
    /// operation on that candidate combination, a static-slot strategy.
    pub arms: Vec<(Vec<u32>, TextureStrategy)>,
    pub null: NullArm,
    /// What the switch computes before it dispatches, in the use's own position.
    pub prelude: Prelude,
}

/// What a switch-at-use computes before its dispatch, in the use's own position, so that no
/// tangled instruction lies inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prelude {
    /// Nothing: no arm is tangled.
    Nothing,
    /// The implicit-LOD sample's gradients, which its sampling arms read.
    Gradients(crate::lower::sampler::Hoist),
    /// Every arm's value, a fragment LOD query (which has no gradient form), each candidate's query
    /// at the call's own position with the call's coordinate; the dispatch selects the handles'
    /// one.
    Arms,
}

impl Switch {
    /// The census name of the switch: its arms' operation, with the check they take. The arms are
    /// one operation selected for one image shape on different candidates, so they take one check
    /// (`slot::read_check` and `slot::write_guard` read only the profile and the shape, a query's
    /// clamp its level operand), which the first arm names: a texel buffer's clamp or guard follows
    /// the buffer encoding and an image's the image encoding, so without it a read switch over
    /// texel buffers and one over images were one name under one coverage key. A texture buffer's
    /// arm, a `words` access, is named by its access through its own view (`Words::native`), whose
    /// check it takes.
    fn name(&self) -> Cow<'static, str> {
        let hoisted = matches!(self.prelude, Prelude::Gradients(_));
        let first = self.arms.first().map(|(_, s)| match s {
            TextureStrategy::Words(w) => &w.native,
            TextureStrategy::Rows(r) => &r.native,
            s => s,
        });
        Cow::Borrowed(match first {
            Some(TextureStrategy::Read(r)) if r.checked() => "texture.read_clamped.switch",
            Some(TextureStrategy::Read(_)) => "texture.read.switch",
            Some(TextureStrategy::Write(w)) if w.guard => "texture.write_guarded.switch",
            Some(TextureStrategy::Write(_)) => "texture.write.switch",
            Some(TextureStrategy::Atomic(a)) => return Cow::Owned(format!("{}.switch", a.name())),
            Some(TextureStrategy::Query(q)) if q.level.is_some() => "texture.query_level.switch",
            Some(TextureStrategy::Query(_)) => "texture.query.switch",
            Some(TextureStrategy::IsNull { .. }) => "texture.is_null.switch",
            Some(TextureStrategy::Sampling(_)) if hoisted => "sampler.sample_hoisted_grad.switch",
            Some(TextureStrategy::Sampling(_)) if self.prelude == Prelude::Arms => {
                "sampler.query_lod.switch"
            }
            Some(TextureStrategy::Sampling(_)) => "sampler.sample.switch",
            Some(TextureStrategy::AbsentArgument(_)) => "texture.absent_argument.switch",
            _ => "texture.null.switch",
        })
    }

    /// The arms' sampling where the switch emulates once (SEMANTICS 1012): two or more arms, each
    /// the same emulated sampling ([`Sampling::shared_shape`]) on its own texture slot, and no LOD
    /// query evaluated before the dispatch. The emulation then runs once, outside the dispatch, and
    /// each arm reads only its own image: its size, its format's bits, its taps, and the device's
    /// access (`sampler::shared_value`).
    pub(crate) fn shared(&self) -> Option<Vec<(&[u32], &Sampling)>> {
        if self.prelude == Prelude::Arms || self.arms.len() < 2 {
            return None;
        }
        let mut out = Vec::with_capacity(self.arms.len());
        let mut shape: Option<Sampling> = None;
        for (lits, s) in &self.arms {
            let TextureStrategy::Sampling(x) = s else {
                return None;
            };
            let k = x.shared_shape()?;
            match &shape {
                None => shape = Some(k),
                Some(first) if *first == k => {}
                Some(_) => return None,
            }
            out.push((lits.as_slice(), x.as_ref()));
        }
        Some(out)
    }

    fn words(&self) -> u32 {
        // The hoisted derivatives, and with a bias their scaling (`bias_gradients`). Arms evaluated
        // first are the arms' words, each selected by a phi operand.
        let hoist = match &self.prelude {
            Prelude::Nothing | Prelude::Arms => 0,
            Prelude::Gradients(h) if h.bias.is_some() => crate::lower::sampler::BIAS_GRADIENT_WORDS,
            Prelude::Gradients(_) => 32,
        };
        // The shared form (SEMANTICS 1012): the emulation once, and per arm its image's reads.
        if let Some(arms) = self.shared() {
            let (once, per_arm) = arms
                .first()
                .map_or((0, 0), |(_, s)| (s.words(), s.shared_arm_words()));
            return once
                .saturating_add(per_arm.saturating_mul(arms.len() as u32))
                .saturating_add(crate::lower::sampler::SHARED_WORDS)
                .saturating_add(hoist);
        }
        let arms = self.arms.iter().fold(0u32, |n, (_, s)| {
            n.saturating_add(s.words()).saturating_add(8)
        });
        arms.saturating_add(24).saturating_add(hoist)
    }
}

impl FamilyStrategy for TextureStrategy {
    /// A read, write, atomic, or query names the in-shader check it takes (`_clamped`,
    /// `_guarded`) on a slot, a heap element (`.heap`), or a switch's arms (`.switch`).
    fn name(&self, _: &FamilyPlans) -> Cow<'static, str> {
        self.base_name()
    }

    fn words(&self) -> u32 {
        self.base_words()
    }
}

impl TextureStrategy {
    /// The census name ([`FamilyStrategy::name`]).
    fn base_name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            TextureStrategy::Read(r) if r.image.heap() && r.checked() => {
                "texture.read_clamped.heap"
            }
            TextureStrategy::Read(r) if r.image.heap() => "texture.read.heap",
            TextureStrategy::Read(r) if r.checked() => "texture.read_clamped",
            TextureStrategy::Read(_) => "texture.read",
            TextureStrategy::Write(w) if w.image.heap() && w.guard => "texture.write_guarded.heap",
            TextureStrategy::Write(w) if w.image.heap() => "texture.write.heap",
            TextureStrategy::Write(w) if w.guard => "texture.write_guarded",
            TextureStrategy::Write(_) => "texture.write",
            TextureStrategy::Atomic(a) => return Cow::Owned(a.name()),
            TextureStrategy::Query(q) if q.image.heap() && q.level.is_some() => {
                "texture.query_level.heap"
            }
            TextureStrategy::Query(q) if q.image.heap() => "texture.query.heap",
            TextureStrategy::Query(q) if q.level.is_some() => "texture.query_level",
            TextureStrategy::Query(_) => "texture.query",
            TextureStrategy::Fence => "texture.fence",
            TextureStrategy::IsNull { .. } => "texture.is_null",
            TextureStrategy::HeapIsNull { .. } => "texture.is_null.heap",
            TextureStrategy::Sampling(s) => s.name(),
            TextureStrategy::NullHandle => "texture.null_handle",
            TextureStrategy::Switch(s) => return s.name(),
            TextureStrategy::ImageblockSlice(s) if s.guard => "texture.imageblock_slice_guarded",
            TextureStrategy::ImageblockSlice(_) => "texture.imageblock_slice",
            TextureStrategy::ExtendedSample(e) => e.name(),
            TextureStrategy::AbsentArgument(_) => AbsentArgument::NAME,
            TextureStrategy::Words(w) => w.name(),
            TextureStrategy::Rows(r) => r.name(),
        })
    }

    /// The estimated words.
    fn base_words(&self) -> u32 {
        match self {
            TextureStrategy::Read(r) => read_words(r),
            // The sRGB encode is the longest conversion.
            TextureStrategy::Write(w) => {
                96 + if w.guard { 48 } else { 0 }
                    + if w.image.heap() { 40 } else { 0 }
                    + if w.padded {
                        224 + crate::lower::arith::extended_range::ENCODE_WORDS
                    } else if w.extended.is_some() {
                        crate::lower::arith::extended_range::ENCODE_WORDS
                    } else {
                        0
                    }
                    + if w.aliased { alias::WRITE_WORDS } else { 0 }
                    + word_view_words(w.image, w.texel)
                    + match (w.image.heap(), w.level) {
                        (true, Some(_)) => levels::WORDS,
                        _ => 0,
                    }
                    // A two-plane 3D texture's first-slice coordinate and its test.
                    + if matches!(
                        w.extended,
                        Some(crate::metal::format::ExtendedRange::Planes { .. })
                    ) {
                        64
                    } else {
                        0
                    }
                    + emit::class_write_words(w.class)
                    + w.saturate.words()
            }
            TextureStrategy::Atomic(a) => a.words(),
            TextureStrategy::Query(q) => {
                24 + if q.image.heap() { 32 } else { 0 }
                    + if q.volume { 72 } else { 0 }
                    + if q.level.is_some() { 24 } else { 0 }
            }
            TextureStrategy::Fence => 0,
            TextureStrategy::IsNull { .. } => 8,
            TextureStrategy::HeapIsNull { .. } => 12,
            TextureStrategy::Sampling(s) => s.words(),
            TextureStrategy::NullHandle => 4,
            TextureStrategy::Switch(s) => s.words(),
            TextureStrategy::ImageblockSlice(s) => s.words(),
            TextureStrategy::ExtendedSample(e) => e.words(),
            // The zero, a constant.
            TextureStrategy::AbsentArgument(_) => 0,
            TextureStrategy::Words(w) => {
                w.native.base_words() + words::SITE_WORDS + w.through_words()
            }
            TextureStrategy::Rows(r) => r.native.base_words() + rows::SITE_WORDS,
        }
    }
}

/// The texture family's part of the per-function plan (`select::FamilyPlans`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TexturePlan {
    /// Every texture slot the function uses, by slot index.
    pub slots: BTreeMap<u32, SlotPlan>,
    /// The texture slots a fragment function reads only at the fragment's own pixel that it
    /// reads in place where its resource ID's low word says so (`LoweringInputs::input_attachments`,
    /// `fragment::input`), by slot index: the colors whose input attachments the word may name,
    /// those of the slot's numeric class. Set before emission, from the own-pixel proof of the
    /// module emitted without it (`pipeline::compile::stage_bound`).
    pub in_place: BTreeMap<u32, Vec<u32>>,
    /// Texture calls whose `{T, i8}` status word is observed, by how (`status::observed`):
    /// computed on the first query while selecting.
    pub status_read: Option<BTreeMap<InstId, StatusUse>>,
    /// Four-lane reads whose texel's alpha is observed (`alpha::observed`): computed on the first
    /// read the shader checks while selecting.
    pub alpha_read: Option<BTreeSet<InstId>>,
    /// The function's heap texture handles, grouped: computed on the first heap use while
    /// selecting.
    pub heap_groups: Option<HeapGroups>,
    /// Every heap group an operation uses, by group.
    pub heap: BTreeMap<u32, HeapPlan>,
    /// The guard conditions of the slice writes every invocation shares (`cooperative`): each
    /// one's branch is taken by every invocation, so its condition is emitted as `true`.
    pub cooperative: BTreeSet<ValueId>,
    /// The heap operations the function selects (texture and sampling): each masks its handle
    /// where the handle-table search carries flags in it (`AccessPlan::lookup`).
    pub heap_uses: u32,
    /// The texture buffers held as words the function's accesses reach (`words`).
    pub words: words::WordsPlan,
    /// The textures that are rows of their buffers the function's accesses reach (`rows`).
    pub rows: rows::RowsPlan,
    /// The slots whose first level's size is pushed (`PushField::TextureSize`), set by
    /// [`push_sizes`].
    pub sizes: BTreeSet<u32>,
    /// The function writes a `float` texture through a handle, which may be a padded plane, or one
    /// stored through a view of another format (`StageInterface::handle_float_writes`).
    pub handle_float_writes: bool,
    /// The function reads a texture buffer through a handle and applies no swizzle to it
    /// (`StageInterface::handle_texel_reads`): it is not lowered under
    /// `LoweringInputs::texel_swizzles`.
    pub handle_texel_reads: bool,
    /// Under `LoweringInputs::alias_handles`, the forms such a texture is stored in, each with its
    /// pixel formats ([`alias`]), set by [`finish`].
    pub aliases: Vec<(
        crate::metal::format::StoredForm,
        Vec<crate::metal::PixelFormat>,
    )>,
    /// The texture of a slot held as its planes may be of an `_sRGB` format
    /// (`LoweringInputs::two_plane_srgb`).
    pub srgb_planes: bool,
}

impl TexturePlan {
    /// Whether `image` is volatile, once [`finish`] has run: its slot's, or its heap group's
    /// class's.
    fn volatile(&self, image: &ImageRef) -> bool {
        match image {
            ImageRef::Slot(index) => self.slots.get(index).is_some_and(|s| s.volatile),
            ImageRef::Heap { group, .. } => self.heap.get(group).is_some_and(|h| h.volatile),
        }
    }
}

/// Whether `plan`'s accesses of `image` carry the Vulkan memory model's volatile operand
/// (`VolatileTexel`, or an atomic's `Volatile` semantics): a volatile image under that model, which
/// bans the `Volatile` decoration `GLSL450` takes ([`declare`]).
pub(crate) fn volatile_texel(plan: &Plan, image: &ImageRef) -> bool {
    plan.families.memory_model.model == crate::lower::sync::barrier::BarrierModel::Vulkan
        && plan.families.texture.volatile(image)
}

/// Whether `plan` decorates its volatile images `Volatile`: under `GLSL450`.
pub(super) fn volatile_decorated(plan: &Plan) -> bool {
    plan.families.memory_model.model == crate::lower::sync::barrier::BarrierModel::Glsl450
}

/// The texture family's module-scope objects.
#[derive(Clone, Debug, Default)]
pub struct Declared {
    /// The image variable and image type of each declared slot (the element type of a slot's
    /// level views).
    pub images: BTreeMap<u32, (GlobalId, TypeId)>,
    /// The set-1 heap array of each declared heap class.
    pub heap: BTreeMap<ImageHandleClass, GlobalId>,
    /// The second-plane array, where the function reads a texture held as its planes
    /// (`planes::declare`).
    pub planes: Option<GlobalId>,
    /// The sRGB curve's knots, where such a texture may be of an `_sRGB` format, or a slot writes
    /// one's planes (`planes::knots`).
    pub knots: Option<GlobalId>,
    /// The arrays and routines of the texture buffers held as words (`words`).
    pub words: words::WordsDecl,
    /// The arrays of the textures that are rows of their buffers (`rows`).
    pub rows: rows::RowsDecl,
    /// The input attachment of each color the function reads in place, by color
    /// (`FragmentPlan::inputs`, `fragment::input`).
    pub inputs: BTreeMap<u32, GlobalId>,
}

/// Declare the set-1 heap arrays the plan's texture slots, sampled classes, fetched colour
/// attachments, heap groups and texture buffers held as words read through, and each slot's image
/// type.
pub fn declare(
    mb: &mut ModuleBuilder,
    plan: &Plan,
    _modes: &mut Vec<ExecMode>,
) -> BResult<Declared> {
    let mut d = Declared::default();
    // A slot's texture is an element of its class's set-1 array (`slot::identity_class`),
    // declared once per class, and the slot has no constant: its presence and its format's
    // missing alpha are its resource ID's (`emit::identity_id`).
    let mut decorated = std::collections::BTreeSet::new();
    for (index, s) in &plan.families.texture.slots {
        let Some(decl) = &s.decl else { continue };
        let Some(class) = slot::identity_class(decl) else {
            continue;
        };
        let g = match d.heap.get(&class) {
            Some(g) => *g,
            None => {
                let g = heap_array(mb, plan.stage, class, *decl)?;
                d.heap.insert(class, g);
                g
            }
        };
        if s.volatile && volatile_decorated(plan) && decorated.insert(g) {
            mb.volatile(g)?;
        }
        d.images.insert(*index, (g, decl.declare(mb)?));
    }
    // The chroma planes of the textures held as their planes the function reads or samples, at a
    // slot or through a handle, and the alpha planes of the color attachments it reads so
    // (`fragment::color`'s `PushField::FetchedPlane`).
    let slots = &plan.families.texture.slots;
    let samplers = &plan.families.sampler;
    let sampled = |index: u32| samplers.sampled_slots().any(|(slot, _)| slot == index);
    if plan.families.access.heap_two_plane
        || (slots.iter()).any(|(&i, s)| s.two_plane && (s.decl.is_some() || sampled(i)))
        || !plan.families.fragment.plane_fetches.is_empty()
    {
        d.planes = Some(planes::declare(mb, plan.stage)?);
        if plan.families.texture.srgb_planes || plan.families.access.heap_srgb_planes {
            d.knots = Some(planes::knots(mb)?);
        }
    }
    // The curve's knots are also those of a write of an `_sRGB` texture's planes.
    if d.knots.is_none()
        && slots
            .values()
            .any(|s| s.decl.is_some_and(emit::encodes_planes))
    {
        d.knots = Some(planes::knots(mb)?);
    }
    // And each sampled slot's class (`sampler::IdentitySampling`), which no read declares.
    for (_, i) in samplers.sampled_slots() {
        if let std::collections::btree_map::Entry::Vacant(e) = d.heap.entry(i.class) {
            e.insert(heap_array(mb, plan.stage, i.class, i.image)?);
        }
    }
    // And each color's input attachment the function reads in place (`fragment::input`), of a
    // multisampled pipeline's samples where it reads its colors at its sample.
    let inputs = &plan.families.fragment.inputs;
    let multisampled = plan.families.fragment.fetch_sample.is_some();
    let tile_image = plan.families.fragment.tile_image_inputs;
    d.inputs = crate::lower::fragment::input::declare(mb, inputs, multisampled, tile_image)?;
    // And each class a fetched color attachment is read through (`fragment::color`'s
    // `PushField::FetchedColor`).
    for &class in plan.families.fragment.texture_fetches.values() {
        if let std::collections::btree_map::Entry::Vacant(e) = d.heap.entry(class) {
            let decl = crate::lower::fragment::texture_decl(class);
            e.insert(heap_array(mb, plan.stage, class, decl)?);
        }
    }
    for h in plan.families.texture.heap.values() {
        let (Some(class), Some(decl)) = (h.class(), h.decl) else {
            continue;
        };
        // And the `R32` class a group's texture atomic goes through.
        for (class, decl) in std::iter::once((class, decl))
            .chain(h.atomic)
            .chain(h.padded)
            .chain(h.aliased)
        {
            if d.heap.contains_key(&class) {
                continue;
            }
            let g = heap_array(mb, plan.stage, class, decl)?;
            if h.volatile && volatile_decorated(plan) {
                mb.volatile(g)?;
            }
            d.heap.insert(class, g);
        }
    }
    // And the sampled class of each storage group whose level count is queried.
    for h in plan.families.texture.heap.values() {
        let Some((class, decl)) = h.levels else {
            continue;
        };
        if let std::collections::btree_map::Entry::Vacant(e) = d.heap.entry(class) {
            e.insert(heap_array(mb, plan.stage, class, decl)?);
        }
    }
    // The texel-buffer arrays the texture buffers held as words and the textures that are rows of
    // their buffers share, volatile where a storage texture buffer slot is.
    let volatile = plan.families.texture.slots.values().any(|s| {
        s.volatile
            && s.decl.is_some_and(|d| {
                d.dim == crate::spirv::ir::Dim::Buffer
                    && d.usage == crate::spirv::ir::ImageUsage::Storage
            })
    });
    let stage = plan.stage;
    let mut array = |mb: &mut ModuleBuilder, class, decl| {
        let g = heap_array(mb, stage, class, decl)?;
        if volatile && volatile_decorated(plan) {
            mb.volatile(g)?;
        }
        Ok(g)
    };
    // The texture buffers held as words: the unsigned integer texel-buffer arrays and the
    // routines. Their storage accesses take the function's coherence.
    let w = &plan.families.texture.words;
    if w.uniform || w.storage {
        let coherence = crate::lower::sync::memory_model::coherence(plan);
        let operands = (coherence, volatile && !volatile_decorated(plan));
        d.words = words::declare(mb, w, &mut d.heap, &mut array, operands)?;
    }
    // The textures that are rows of their buffers: the texel-buffer arrays of their classes,
    // shared with the texture buffers'.
    let r = &plan.families.texture.rows;
    if !(r.uniform.is_empty() && r.storage.is_empty()) {
        d.rows = rows::declare(mb, r, &mut d.heap, &mut array, volatile)?;
    }
    Ok(d)
}

/// The set-1 runtime array of heap class `class`, of `decl`'s image type, for stage `stage`.
fn heap_array(
    mb: &mut ModuleBuilder,
    stage: crate::pipeline::sym::Stage,
    class: ImageHandleClass,
    decl: ImageDecl,
) -> BResult<GlobalId> {
    let ty = decl.declare(mb)?;
    let array = mb.ty(SType::RuntimeArray {
        elem: ty,
        stride: None,
    })?;
    mb.resource(
        crate::pipeline::sym::ResourceSlot {
            stage,
            kind: crate::pipeline::sym::ResourceKind::Heap(
                crate::pipeline::sym::HandleClass::Image(class),
            ),
            index: 0,
        },
        crate::spirv::ir::StorageClass::UniformConstant,
        array,
    )
}

/// Plan a used texture parameter: a static handle, or an array of `N` handles in slots
/// `n .. n + N`. Its uses declare each slot's shape.
pub fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<(), Error> {
    let ParamRole::Texture(t) = &b.role else {
        return Err(refuse());
    };
    let (AbiInt::Const(first), AbiInt::Const(count)) = (t.location.index, t.location.count) else {
        return Err(refuse());
    };
    for k in 0..count {
        let index = first.checked_add(k).ok_or_else(refuse)?;
        let slot = SlotRef {
            stage: cx.stage,
            class: SlotClass::Texture,
            index,
        };
        let chroma = cx.inputs.chroma_pairs.contains(&slot);
        let two_plane = cx.inputs.two_plane_slots.contains(&slot);
        let xr_srgb = cx.inputs.xr_srgb_slots.contains(&slot);
        let coded = !cx.inputs.no_extended_slots || two_plane || xr_srgb;
        cx.families.texture.srgb_planes |= two_plane && cx.inputs.two_plane_srgb;
        cx.families
            .texture
            .slots
            .entry(index)
            .or_insert_with(|| SlotPlan {
                chroma,
                two_plane,
                xr_srgb,
                coded,
                ..SlotPlan::new(slot, t.access)
            });
    }
    Ok(())
}

/// The value of a texture parameter: its handle index, or offset 0 into a handle array
/// (`memory::handles`). Texture operations name slots; this value feeds only handle selects, phis,
/// and array element loads.
pub fn param_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: &ParamBinding,
) -> BResult<SValue> {
    let v = match crate::memory::handles::binding_slots(b) {
        Some((_, first, 1))
            if crate::memory::provenance::handle_array_of(cx.entry, b).is_none() =>
        {
            Candidate::Texture(first).handle()
        }
        // An array's offsets count from slot 0, so that one is told from another.
        Some((_, first, _)) => crate::memory::handles::array_offset(first),
        None => return Err(cx.fail(format!("parameter {} is no texture slot", b.param))),
    };
    fb.u32_value(v)
}

/// How the `{T, i8}` status word of texture call `at` is observed ([`status::observed`]); `None`
/// where it is not.
fn status_use(
    cx: &mut SelectCx<'_>,
    at: InstId,
    m: &mut Meter,
) -> Result<Option<StatusUse>, Error> {
    if cx.families.texture.status_read.is_none() {
        let users = Users::of(cx.body, m)?;
        let observed = status::observed(cx, (cx.body, &users));
        m.release(users.ledger_bytes());
        cx.families.texture.status_read = Some(observed);
    }
    let observed = cx.families.texture.status_read.as_ref();
    Ok(observed.and_then(|s| s.get(&at).copied()))
}

/// Record what a read, gather, or sample of `image`, of shape `shape`, with a `float` result that
/// may read one texel (`one`) answers: the device's conversion of the texel's codes,
/// `PrecisionNote::DeviceTexelConversion`; of a heap's texture buffer, which no class reaches, a
/// half-float texel's NaN the device's decode, `PrecisionNote::DeviceNanEncoding`.
pub(crate) fn float_texel_notes(
    cx: &mut SelectCx<'_>,
    image: ImageRef,
    shape: ImageShape,
    one: bool,
) {
    if !one {
        return;
    }
    let note = match image.heap() && shape.dim == ImageDim::Buffer {
        true => PrecisionNote::DeviceNanEncoding,
        false => PrecisionNote::DeviceTexelConversion,
    };
    cx.precision.insert(note);
}

/// A read, sample, or gather of `image` (shape `shape`) with a `half` or `float` result, which an
/// 8-bit sRGB format bound to it would decode: of a sampled color texture
/// (not a texture buffer, a depth texture, or a storage slot), whose bound format is never known,
/// the access reads the device's decode through its view, and the module records
/// `PrecisionNote::SrgbTexelDecode`.
pub(crate) fn srgb_texels(
    cx: &mut SelectCx<'_>,
    image: ImageRef,
    shape: ImageShape,
) -> Result<(), Error> {
    if shape.dim == ImageDim::Buffer || shape.depth {
        return Ok(());
    }
    if let ImageRef::Slot(index) = image {
        if slot_of(cx, index)?.storage() {
            return Ok(());
        }
    }
    cx.precision.insert(PrecisionNote::SrgbTexelDecode);
    Ok(())
}

/// The value id of an operand (constants included: emission materializes them).
fn id(cx: &SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    cx.values
        .id(v)
        .ok_or_else(|| cx.invariant("a texture operand out of the value range"))
}

/// Whether `v` is the zero constant (scalar or vector).
fn is_zero(cx: &SelectCx<'_>, v: Value) -> bool {
    let Value::Const(c) = v else { return false };
    match cx.entry.module.consts().get(c).map(|k| &k.value) {
        Some(Const::Null) | Some(Const::Int(0)) => true,
        Some(Const::Aggregate(parts)) => parts.iter().all(|p| {
            cx.entry
                .module
                .consts()
                .get(*p)
                .is_some_and(|k| matches!(k.value, Const::Null | Const::Int(0)))
        }),
        _ => false,
    }
}

/// The texel conversion of texel element `elem` with sign `sign`, and its numeric class.
pub(crate) fn texel_conv(elem: Elem, sign: Option<Sign>) -> Result<(TexelConv, TexelClass), Error> {
    Ok(match (elem, sign) {
        (Elem::F32, None) => (TexelConv::F32, TexelClass::Float),
        (Elem::F16, None) => (TexelConv::F16, TexelClass::Float),
        (Elem::I32, Some(Sign::Signed)) => (TexelConv::I32, TexelClass::Sint),
        (Elem::I32, Some(Sign::Unsigned)) => (TexelConv::I32, TexelClass::Uint),
        (Elem::I16, Some(Sign::Signed)) => (TexelConv::I16 { signed: true }, TexelClass::Sint),
        (Elem::I16, Some(Sign::Unsigned)) => (TexelConv::I16 { signed: false }, TexelClass::Uint),
        _ => return Err(refuse()),
    })
}

/// [`texel_conv`] of a read, write, or atomic, which also takes Metal's `ulong` texel (no sampling
/// takes it).
fn image_texel_conv(elem: Elem, sign: Option<Sign>) -> Result<(TexelConv, TexelClass), Error> {
    if (elem, sign) == (Elem::I64, Some(Sign::Unsigned)) {
        return Ok((TexelConv::U64Words, TexelClass::Uint64));
    }
    texel_conv(elem, sign)
}

/// The number of plane coordinates of `dim` for reads and writes (a cube addresses a face by
/// `(x, y)` and a face index).
fn plane_lanes(dim: ImageDim) -> u8 {
    match dim {
        ImageDim::D1 | ImageDim::Buffer => 1,
        ImageDim::D2 | ImageDim::Cube => 2,
        ImageDim::D3 => 3,
    }
}

/// The operands of a texture call, by role.
struct Operands<'a> {
    layout: Layout<TexRole>,
    args: &'a [Value],
}

impl Operands<'_> {
    fn get(&self, role: TexRole) -> Option<Value> {
        let i = self.layout.index(role)?;
        self.args.get(i).copied()
    }
}

/// Select the strategy of texture instruction `inst`.
pub fn select(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
    m: &mut Meter,
) -> Result<TextureStrategy, Error> {
    let InstKind::Call(call) = &inst.kind else {
        return Err(cx.invariant("a texture instruction that is no call"));
    };
    let Callee::Air {
        op: AirIntrinsic::Texture(t),
        ..
    } = &call.callee
    else {
        return Err(cx.invariant("a texture call without a texture intrinsic"));
    };
    let ops = Operands {
        layout: t.layout(),
        args: &call.args,
    };
    let sampling = matches!(
        t.op,
        TexOp::Sample { .. }
            | TexOp::SampleGrad { .. }
            | TexOp::Gather { .. }
            | TexOp::CalculateLod { .. }
    );
    match t.op {
        // Sampling, gathers, and LOD queries take a sampler: the sampler family's, below.
        TexOp::Sample { .. }
        | TexOp::SampleGrad { .. }
        | TexOp::Gather { .. }
        | TexOp::CalculateLod { .. } => {}
        // The null handle (`memory::handles`).
        TexOp::GetNull => return Ok(TextureStrategy::NullHandle),
        // "Ensures that writes to the texture by a thread become visible to subsequent reads from
        // that texture by the same thread" (MSL 6.13.17). The write and the read go through one
        // descriptor, a read's class and an atomic's other one of the same element decorated
        // `Aliased`, so Vulkan's program order alone makes the write visible: X is location-ordered
        // before Y where "AX == AY and RX == RY and X->Y", with no availability or visibility
        // operation (Memory Model, "Location-Ordered", "Reference").
        TexOp::Fence => return Ok(TextureStrategy::Fence),
        // A block read canonicalization did not make reads (`canon::block_read`): its size is
        // not a literal one Metal takes, or it reads another texture than a 2D one through a
        // sampler.
        TexOp::BlockRead => return Err(refuse()),
        TexOp::WriteImageblockSlice
        | TexOp::Read
        | TexOp::Write
        | TexOp::Atomic(_)
        | TexOp::Query(_)
        | TexOp::IsNull => {}
    }
    let tex = ops
        .get(TexRole::Texture)
        .ok_or_else(|| cx.invariant("a texture operation without a texture"))?;
    // A status word with a bit other than residency observed, or a whole `{T, i8}` value
    // exposed, is not established, whatever the texture. One observed for its residency alone is
    // 0, resident (the module docs). The null texture's word is 0, as its texel is (the null arm,
    // Q7).
    if status_use(cx, at, m)? == Some(StatusUse::Other) {
        return Err(refuse());
    }
    let slice = t.op == TexOp::WriteImageblockSlice;
    if let Some(handle) = heap_target(cx, tex, HandleClass::Texture)? {
        let group = heap_group(cx, tex, t, m)?;
        if slice {
            // A slice write to a heap element writes it as a heap write does.
            return slice::select(cx, (at, t), &ops, ImageRef::Heap { group, handle }, m);
        }
        if sampling {
            // The heap element through a separate heap sampler.
            return crate::lower::sampler::select_heap_sampling(
                cx, at, inst, t, &call.args, group, handle, m,
            );
        }
        return select_image(cx, (at, inst), t, &ops, ImageRef::Heap { group, handle }, m);
    }
    let target = static_target(cx, tex, HandleClass::Texture, m)?;
    // A slot bound in an extended-range format is read, written, and sampled (the sampler
    // family's selection); its imageblock slices are not built yet.
    if slice {
        let slots: Vec<u32> = match &target {
            HandleTarget::One(Candidate::Texture(index)) => vec![*index],
            HandleTarget::Switch { cands, .. } => cands
                .iter()
                .filter_map(|c| match c {
                    Candidate::Texture(index) => Some(*index),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        for index in slots {
            if extended_range(cx, ImageRef::Slot(index))?.is_some() {
                return Err(Unsupported::format_use(FormatCause::ExtendedRangeTexture).into());
            }
        }
    }
    if slice {
        return match target {
            HandleTarget::One(Candidate::Texture(index)) => {
                slice::select(cx, (at, t), &ops, ImageRef::Slot(index), m)
            }
            // A slice write to a switched or null texture is not modelled yet.
            _ => Err(Unsupported::imageblocks(ImageblockCause::SliceWrite).into()),
        };
    }
    if sampling {
        return crate::lower::sampler::select_sampling(cx, at, inst, t, &call.args, target, m);
    }
    let null = |cx: &SelectCx<'_>| -> Result<NullArm, Error> {
        Ok(match t.op {
            TexOp::IsNull => NullArm::True,
            TexOp::Write | TexOp::Atomic(AtomicOp::Store) => NullArm::Nothing,
            _ => NullArm::Zero(cx.lowered_repr(Value::Inst(at), inst.ty)?),
        })
    };
    match target {
        HandleTarget::One(Candidate::Texture(index)) => {
            select_image(cx, (at, inst), t, &ops, ImageRef::Slot(index), m)
        }
        HandleTarget::One(Candidate::Absent) => AbsentArgument::select(cx, at, inst),
        HandleTarget::One(_) => Err(cx.invariant("a texture operand with a sampler candidate")),
        // The constant null handle: the null arm alone, with nothing to dispatch on.
        HandleTarget::Null => Ok(TextureStrategy::Switch(Box::new(Switch {
            handles: Vec::new(),
            arms: Vec::new(),
            null: null(cx)?,
            prelude: Prelude::Nothing,
        }))),
        HandleTarget::Switch { handle, cands } => {
            let mut arms = Vec::with_capacity(cands.len());
            for c in cands {
                let arm = match c {
                    // A switch-at-use's arm reads its slot's image.
                    Candidate::Texture(index) => {
                        select_image(cx, (at, inst), t, &ops, ImageRef::Slot(index), m)?
                    }
                    Candidate::Absent => AbsentArgument::select(cx, at, inst)?,
                    _ => return Err(cx.invariant("a texture operand with a sampler candidate")),
                };
                arms.push((vec![c.handle()], arm));
            }
            Ok(TextureStrategy::Switch(Box::new(Switch {
                handles: vec![handle],
                arms,
                null: null(cx)?,
                prelude: Prelude::Nothing,
            })))
        }
    }
}

/// The groups of the function's heap texture handles, made once (`memory::handles::HeapGroups`),
/// metered by `m`.
pub(crate) fn heap_groups<'s>(
    cx: &'s mut SelectCx<'_>,
    m: &mut Meter,
) -> Result<&'s HeapGroups, Error> {
    if cx.families.texture.heap_groups.is_none() {
        let quads =
            (cx.profile.fields().subgroup).quad_instructions(crate::pipeline::sym::Stage::Fragment);
        let mut alike = |v: Value, m: &mut Meter| cx.alike(v, m);
        let groups = HeapGroups::analyze(cx.entry, cx.body, cx.memory, quads, &mut alike, m)?;
        cx.families.texture.heap_groups = Some(groups);
    }
    (cx.families.texture.heap_groups.as_ref())
        .ok_or_else(|| crate::error::invariant("heap handle groups"))
}

/// The array of the heap group of texture handle `tex` that operation `t` goes through
/// ([`HeapPlan`]), planned for its first use.
fn heap_group(
    cx: &mut SelectCx<'_>,
    tex: Value,
    t: &crate::air::intrinsics::Texture,
    m: &mut Meter,
) -> Result<u32, Error> {
    heap_groups(cx, m)?;
    let groups = (cx.families.texture.heap_groups.as_ref())
        .ok_or_else(|| cx.invariant("heap handle groups"))?;
    let Value::Inst(i) = tex else {
        return Err(cx.invariant("a heap handle that is no instruction"));
    };
    let group = groups
        .group(i)
        .ok_or_else(|| cx.invariant("a heap handle outside every group"))?;
    // A handle's marks say how a storage image holds its texture or how a sampled one does.
    if cx.inputs.alias_handles && groups.both(group) {
        return Err(Unsupported::argument_buffer(ArgumentBufferCause::MixedAccess).into());
    }
    let shape = t.image;
    // A query of a texture of either access is the storage array's ([`QueryOp::either`]): no depth or
    // multisampled texture is a storage image.
    let queried = matches!(t.op, TexOp::Query(_));
    let access = match queried {
        true if shape.depth || shape.ms => Some(ImageAccess::Sampled),
        true if groups.either(group) => Some(ImageAccess::Storage),
        _ => groups.access_of(group, t),
    };
    let access = access.ok_or_else(|| cx.invariant("a heap group without an access"))?;
    // A slice write's texel is the group's from another operation (`slice::select`).
    let texel = match (t.op, t.texel) {
        (TexOp::WriteImageblockSlice, _) | (_, None) => None,
        (_, Some(x)) => Some(image_texel_conv(x.ty.elem, x.sign)?.1),
    };
    let (first, heap) = (groups.count(), &mut cx.families.texture.heap);
    let array = (heap.iter())
        .find(|(_, h)| h.handles == group && h.access == access && h.takes(shape, texel))
        .map(|(array, _)| *array);
    let array = match array {
        Some(array) => array,
        None => {
            // The first has the group's number, and any other one past every group's.
            let more = (heap.last_key_value()).map_or(first, |(last, _)| first.max(last + 1));
            let array = if heap.contains_key(&group) {
                more
            } else {
                group
            };
            m.charge(crate::budget::tree_bytes(
                1,
                std::mem::size_of::<HeapPlan>(),
            ))?;
            heap.insert(array, HeapPlan::new(group, access));
            array
        }
    };
    cx.families.texture.heap_uses = cx.families.texture.heap_uses.saturating_add(1);
    Ok(array)
}

/// The heap group of texture `tex`, a static handle of the candidates `cands`, some of them slots'
/// textures, that operation `t` samples, gathers or queries the level of, and
/// the handle it reaches the group's array by: the element of the resource ID the slot the handle
/// names pushes. A slot whose texture's own element holds none of what the operation reads
/// (`slot::aliased`'s forms) is refused as its own sampling is (`IdentityCause::TextureState`).
pub(crate) fn chosen_texture(
    cx: &mut SelectCx<'_>,
    (tex, t): (Value, &crate::air::intrinsics::Texture),
    cands: &[Candidate],
    m: &mut Meter,
) -> Result<(u32, ValueId), Error> {
    for c in cands {
        let Candidate::Texture(index) = *c else {
            continue;
        };
        if let Some(form) = extended_range(cx, ImageRef::Slot(index))? {
            if !(form.linear_padded_plane() && plain_2d(t.image)) {
                let slot = slot_of(cx, index)?.slot;
                return Err(crate::lower::select::refuse_texture_state(slot));
            }
        }
    }
    let group = heap_group(cx, tex, t, m)?;
    Ok((
        group,
        crate::lower::access::handle::plan_chosen(cx, tex, m)?,
    ))
}

/// `inputs`, which name what is bound at a function's texture slots and what its handles may
/// reach, with the handles' half said of each slot whose texture a handle may hold (a merge with an
/// argument buffer's texture, or a texture a sampling chooses among slots:
/// `HeapGroups::every_slot`; `quads` is whether a fragment has quad operations), as such an
/// operation reaches the slot's texture as a handle's.
pub(crate) fn handle_inputs<'i>(
    (e, body, mp): (
        &crate::air::Entry,
        &crate::air::ir::Body,
        &crate::memory::plan::MemoryPlan,
    ),
    (stage, quads): (crate::pipeline::sym::Stage, bool),
    inputs: &'i crate::pipeline::LoweringInputs,
    m: &mut Meter,
) -> Result<std::borrow::Cow<'i, crate::pipeline::LoweringInputs>, Error> {
    use std::borrow::Cow;
    let padded = || {
        (inputs.extended_range.iter())
            .filter_map(|(s, form)| form.linear_padded_plane().then_some(s))
    };
    let named = (!inputs.chroma_handles && !inputs.chroma_pairs.is_empty())
        || (!inputs.two_plane_handles && !inputs.two_plane_slots.is_empty())
        || (!inputs.xr_srgb_handles && !inputs.xr_srgb_slots.is_empty())
        || (!inputs.padded_handles && padded().next().is_some())
        || (inputs.no_extended_handles && !inputs.no_extended_slots);
    if !named {
        return Ok(Cow::Borrowed(inputs));
    }
    let mut known: Option<Uniformity> = None;
    let mut alike = |v: Value, m: &mut Meter| {
        let among = match known.take() {
            Some(among) => among,
            None if stage == crate::pipeline::sym::Stage::Fragment => {
                Uniformity::among_quad(e, body, m)?
            }
            None => Uniformity::of(e, body, m)?,
        };
        Ok(known.insert(among).is_uniform_value(e, v))
    };
    let groups = HeapGroups::analyze(e, body, mp, quads, &mut alike, m);
    m.release(known.as_ref().map_or(0, Uniformity::ledger_bytes));
    let slots = match groups {
        Ok(groups) => groups.every_slot(),
        // Refused where the operation is selected.
        Err(Error::Unsupported(_)) => return Ok(Cow::Borrowed(inputs)),
        Err(error) => return Err(error),
    };
    if slots.is_empty() {
        return Ok(Cow::Borrowed(inputs));
    }
    let held = |s: &SlotRef| {
        s.stage == stage
            && s.class == crate::pipeline::sym::SlotClass::Texture
            && slots.contains(&s.index)
    };
    let mut out = inputs.clone();
    out.chroma_handles |= inputs.chroma_pairs.iter().any(held);
    out.two_plane_handles |= inputs.two_plane_slots.iter().any(held);
    out.xr_srgb_handles |= inputs.xr_srgb_slots.iter().any(held);
    out.padded_handles |= padded().any(held);
    out.no_extended_handles &= inputs.no_extended_slots;
    Ok(Cow::Owned(out))
}

/// The words of the flag a heap handle carries: where it carries the out-of-bounds alpha, every
/// heap operation masks its handle to its element (an `OpBitwiseAnd`), and a read that selects the
/// out-of-bounds alpha also tests that flag (an `OpBitwiseAnd` and an `OpINotEqual`), with their
/// constants once, under `texture.read_clamped.heap`; and those that make the heap handle of a
/// texture chosen among slots at each of its samplings, under `texture.chosen`.
pub fn routine_words(
    texture: &TexturePlan,
    access: &crate::lower::access::AccessPlan,
) -> impl Iterator<Item = (&'static str, u64)> {
    let flags = access.heap_alpha.then(|| {
        let words = 16 + 16 * u64::from(texture.heap_uses);
        ("texture.read_clamped.heap", words)
    });
    // The routines of the texture buffers held as words, once each.
    let words = (!texture.words.routines.is_empty()).then(|| {
        (
            words::CENSUS_NAME,
            words::ROUTINE_WORDS * texture.words.routines.len() as u64,
        )
    });
    let chosen =
        (access.chosen_words > 0).then(|| ("texture.chosen", u64::from(access.chosen_words)));
    flags.into_iter().chain(words).chain(chosen)
}

/// What a `float` write to texture `image` (of storage class `class`) records where it may reach a
/// half-float image ([`may_store_half`]), which the device converts whole. Its rounding of each
/// channel to `half` (Metal rounds toward zero, a finite value past 65504 to 65504) is the device's
/// (`PrecisionNote::DeviceColorConversion`). Its NaN is the device's encoding of it, where
/// Metal's is `0x7e00` (`PrecisionNote::DeviceNanEncoding`). A write that may reach a packed small
/// float image ([`small_float_storage`]) stores its NaN as the device converts it too: Metal stores
/// every NaN there as its canonical one, and RADV and NVIDIA keep another NaN's payload bits. A
/// texel that holds no NaN (`nans` false: a constant none of whose lanes is one) records neither
/// NaN's note. A slot declared without a format, and a heap element, record each note wherever
/// the bound format may reach it.
pub(super) fn half_storage_facts(
    cx: &mut SelectCx<'_>,
    image: ImageRef,
    (class, nans): (StorageImageClass, bool),
) -> Result<(), Error> {
    let half = match class {
        StorageImageClass::Identity => may_store_half(cx, image)?,
        // Two planes' codes, which hold no NaN.
        StorageImageClass::Planes(_) => return Ok(()),
        _ => false,
    };
    if half {
        cx.precision.insert(PrecisionNote::DeviceColorConversion);
        if nans {
            cx.precision.insert(PrecisionNote::DeviceNanEncoding);
        }
    }
    let small = small_float_storage(cx, image)?;
    if small && nans {
        cx.precision.insert(PrecisionNote::DeviceNanEncoding);
    }
    Ok(())
}

/// Where a write to texture `image` may store into a packed small float format (`RG11B10Float`;
/// `RGB9E5Float` is written through its word alias, whose word is Metal's), as the clauses of
/// [`stored_where`]: a heap element's where the stage's handles can name one, a slot's whose
/// storage choice declares one, and a slot's declared without a format where the texture bound
/// there is one.
fn small_float_storage(cx: &SelectCx<'_>, image: ImageRef) -> Result<bool, Error> {
    stored_where(cx, image, |f| {
        f == crate::vk::Format::B10G11R11_UFLOAT_PACK32
    })
}

/// Whether a write to texture `image` left to the device's conversion may store into a format
/// `declared` accepts: a heap element's, whose handle may name any format; a slot's whose storage
/// choice declares a format `declared` accepts; and a slot's declared without a format (a
/// formatless choice, or a variant that states no choice, which `slot::storage_format` declares
/// formatless), whose bound format is unknown.
fn stored_where(
    cx: &SelectCx<'_>,
    image: ImageRef,
    declared: impl Fn(crate::vk::Format) -> bool,
) -> Result<bool, Error> {
    let ImageRef::Slot(index) = image else {
        return Ok(true);
    };
    let slot = slot_of(cx, index)?.slot;
    Ok(
        match cx.inputs.storage_images.get(&slot).map(|c| c.vk_format) {
            None | Some(crate::vk::Format::UNDEFINED) => true,
            Some(f) => declared(f),
        },
    )
}

/// What a `half` texel's write to texture `image` records of its NaN. Metal stores a written
/// half's NaN as the half's own bits in a 16-bit float channel and as its conversion of the
/// canonical `0x7fc00000` in any other (the M3 Max under macOS 26.7, measured by the consumer; the
/// M4 under macOS 27.0.1: every NaN class, both signs, `write` and `read_write`, `Shared` and
/// `Private`). The write stores the half widened, its NaN's payload in the significand's top bits,
/// which the device converts: a 32-bit float channel's NaN is the widened `float`'s bits as
/// written, the device's widening's, and every other float channel's (a 16-bit or packed small
/// float one's included) is the device's conversion's.
///
/// The write records `PrecisionNote::DeviceNanEncoding` wherever the stored NaN may be the
/// device's: every float channel's (a format that may hold a NaN), a slot's whose choice declares
/// no format (or a variant that states none), and a heap element's. A normalized or integer channel
/// stores no NaN.
pub(super) fn half_write_nans(cx: &mut SelectCx<'_>, image: ImageRef) -> Result<(), Error> {
    use crate::vk::NumericFormat as N;
    // Whether the texture's format, known here, is one that stores no NaN of the device's.
    let exact = match image {
        // An element of any family the stage's handles can name.
        ImageRef::Heap { .. } => false,
        ImageRef::Slot(index) => {
            let slot = slot_of(cx, index)?.slot;
            cx.inputs
                .storage_images
                .get(&slot)
                .is_some_and(|c| match c.class {
                    StorageImageClass::Identity => (c.vk_format.block())
                        .is_some_and(|b| !matches!(b.color, Some(N::Sfloat | N::Ufloat))),
                    _ => true,
                })
        }
    };
    if !exact {
        cx.precision.insert(PrecisionNote::DeviceNanEncoding);
    }
    Ok(())
}

/// Whether texel `value` is a constant none of whose lanes is a NaN: a `half` or `float` scalar or
/// vector constant whose every lane's bits are not a NaN's. Its write stores no NaN, so no device's
/// encoding of one can show. An `undef` texel, a composite, and any computed value may hold one.
pub(crate) fn holds_no_nan(cx: &SelectCx<'_>, value: Value) -> bool {
    use crate::lower::arith::legal::LoweredConst as C;
    use crate::spirv::ids::ScalarTy;
    let nan = |ty: ScalarTy, bits: u64| match ty {
        ScalarTy::Float { bits: 16 } => bits & 0x7c00 == 0x7c00 && bits & 0x3ff != 0,
        ScalarTy::Float { bits: 32 } => bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x7f_ffff != 0,
        _ => true,
    };
    match cx.constant(value) {
        Some(C::Scalar { ty, bits }) => !nan(ty, bits),
        Some(C::Vector { elem, lanes }) => lanes.iter().all(|&bits| !nan(elem, bits)),
        _ => false,
    }
}

/// What a `float` (or `half`, held widened) texel's write to texture `image` records where the
/// texture's format may be a normalized one, whose conversion the device makes: Metal stores each
/// channel's value clamped to its range (a NaN 0) times its maximum code exactly, rounded to
/// nearest with a tie away from zero, a 1-bit channel 1 only above one half, and every such write
/// records `PrecisionNote::DeviceColorConversion` (ANV and lavapipe round the `f32` product with
/// ties to even, and RADV rounds a 1-bit channel's half up). A slot whose storage choice declares a
/// format that is not normalized, or encodes it by its class (sRGB, a YCbCr write, the half and
/// small floats), records nothing.
pub(super) fn norm_storage_facts(cx: &mut SelectCx<'_>, image: ImageRef) -> Result<(), Error> {
    use crate::vk::NumericFormat as N;
    // Whether the write may reach a normalized format.
    let reached = match image {
        ImageRef::Heap { .. } => true,
        ImageRef::Slot(index) => {
            let s = slot_of(cx, index)?;
            match cx.inputs.storage_images.get(&s.slot) {
                None => true,
                Some(c) => {
                    let formatless = c.vk_format == crate::vk::Format::UNDEFINED;
                    let normalized = formatless
                        || c.vk_format
                            .block()
                            .is_some_and(|b| matches!(b.color, Some(N::Unorm | N::Snorm)));
                    let converted = matches!(
                        c.class,
                        StorageImageClass::Identity
                            | StorageImageClass::SwizzleBgra
                            | StorageImageClass::AlphaInRed
                            | StorageImageClass::RotateArgb
                            | StorageImageClass::Planes(_)
                    );
                    normalized && converted
                }
            }
        }
    };
    if reached {
        cx.precision.insert(PrecisionNote::DeviceColorConversion);
    }
    Ok(())
}

/// A fragment function's write of a texel of form `texel` to texture `image` (`extended`: an
/// extended-range texture's raw texels, never such) that Apple's `textureWriteRoundingMode` 2
/// stores otherwise than the default, under the pipeline's mode (`LoweringInputs::
/// texture_write_rounding`): a `float` texel into a half-float texture, and a `float` or `half`
/// texel into a packed small-float one. Kernel, vertex, object, mesh and tile functions write alike
/// at every mode. Measured (an Apple M3 Max under macOS 27.0.1, the conformance crate's probe
/// `texture_write_rounding_storage`; and on an Apple M4 under macOS 27.0.1 for the half-float and
/// `RG11B10Float` writes of a `float` texel): the default rounds every channel toward zero; mode 2
/// rounds a half-float channel to nearest even (a finite value from the midpoint past 65504 to the
/// infinity), an `RG11B10Float` one to nearest even held at the largest finite value, and an
/// `RGB9E5Float` texel's mantissas half up under its shared exponent, moved up where the largest
/// rounds to 512 (`emit::rgb9e5_word`). A write that may be such records the mode in
/// `StageIo::texture_write_rounding`, for link to match against the pipeline's. Under
/// `NearestEven` a half-float or `RG11B10Float` channel is the device's conversion, as at the
/// default mode, which rounds toward zero on every measured driver
/// (`PrecisionNote::DeviceColorConversion`: a half-float format's from `half_storage_facts`, which
/// every `float` write runs, and `RG11B10Float`'s from here, where the write may store one), and an
/// `RGB9E5Float` word, which the module computes, is Metal's mode-2 word. The function answers
/// whether the write's `RGB9E5Float` words round half up (`Write::half_up`). A write to any other
/// texture draws as Metal's at either mode.
fn mode_rounded_write(
    cx: &mut SelectCx<'_>,
    image: ImageRef,
    (texel, extended): (TexelForm, bool),
) -> Result<bool, Error> {
    use crate::metal::TextureWriteRoundingMode as Mode;
    use crate::vk::Format as F;
    let float = match texel.conv {
        TexelConv::F32 => true,
        TexelConv::F16 => false,
        _ => return Ok(false),
    };
    if cx.stage != crate::pipeline::sym::Stage::Fragment || extended {
        return Ok(false);
    }
    // Where the write may store a channel the device converts otherwise at mode 2: always (a
    // declared `RG11B10Float`), never (a declared half-float, from `half_storage_facts`, or
    // `RGB9E5Float`, whose word is the module's), or where the bound texture or the heap's member
    // is a small float (`None`).
    let device: Option<bool> = match image {
        ImageRef::Heap { .. } => None,
        ImageRef::Slot(index) => {
            let slot = slot_of(cx, index)?.slot;
            match cx.inputs.storage_images.get(&slot) {
                None => None,
                Some(c) => match c.class {
                    StorageImageClass::Identity if c.vk_format == F::UNDEFINED => None,
                    StorageImageClass::Identity => {
                        let half = matches!(
                            c.vk_format,
                            F::R16_SFLOAT | F::R16G16_SFLOAT | F::R16G16B16A16_SFLOAT
                        );
                        let rg11 = c.vk_format == F::B10G11R11_UFLOAT_PACK32;
                        let e5 = c.vk_format == F::E5B9G9R9_UFLOAT_PACK32;
                        if !(rg11 || e5 || (half && float)) {
                            return Ok(false);
                        }
                        Some(rg11)
                    }
                    // `RGB9E5Float` through its word alias.
                    StorageImageClass::SharedExponentBits => Some(false),
                    _ => return Ok(false),
                },
            }
        }
    };
    let mode = cx.inputs.texture_write_rounding;
    cx.families.stage_io.interface.texture_write_rounding = Some(mode);
    if mode == Mode::TowardZero {
        return Ok(false);
    }
    let when = match device {
        Some(device) => device,
        None => small_float_storage(cx, image)?,
    };
    cx.note_when(PrecisionNote::DeviceColorConversion, when);
    Ok(true)
}

/// Where a write to `image` left to the device's conversion may store a half-float texel, as the
/// clauses of [`stored_where`]: a heap element's where the stage's handles can name a 16-bit float
/// texture, a slot's whose storage choice declares a half-float format
/// does, and a slot's declared without a format does where the texture bound there has half-float
/// channels.
fn may_store_half(cx: &SelectCx<'_>, image: ImageRef) -> Result<bool, Error> {
    use crate::vk::Format as F;
    stored_where(cx, image, |f| {
        matches!(f, F::R16_SFLOAT | F::R16G16_SFLOAT | F::R16G16B16A16_SFLOAT)
    })
}

/// The class of texture slot `image`'s storage choice, where its variant states one, else
/// `Identity`: a write through a converting class moves or encodes the written channels
/// (`RotateArgb`'s rotation, `SrgbEncode`'s codes). A heap element's is `Identity`.
pub(crate) fn storage_class(
    cx: &SelectCx<'_>,
    image: ImageRef,
) -> Result<StorageImageClass, Error> {
    let ImageRef::Slot(index) = image else {
        return Ok(StorageImageClass::Identity);
    };
    let s = slot_of(cx, index)?;
    Ok(cx
        .inputs
        .storage_images
        .get(&s.slot)
        .map_or(StorageImageClass::Identity, |c| c.class))
}

/// The extended-range format of texture slot `image`'s variant (`LoweringInputs::extended_range`),
/// if it binds one: the function then reads and writes the bound texture's raw texels. A heap
/// element has no fixed format. A padded plane's handle selects its conversion at run time.
pub(crate) fn extended_range(
    cx: &SelectCx<'_>,
    image: ImageRef,
) -> Result<Option<crate::metal::format::ExtendedRange>, Error> {
    let ImageRef::Slot(index) = image else {
        return Ok(None);
    };
    let slot = slot_of(cx, index)?.slot;
    Ok(cx.inputs.extended_range.get(&slot).copied())
}

/// Record an operation of shape `shape` and texel class `texel` on `image`'s declaration.
fn observe(
    cx: &mut SelectCx<'_>,
    image: ImageRef,
    shape: ImageShape,
    texel: Option<TexelClass>,
) -> Result<(), Error> {
    let t = &mut cx.families.texture;
    match image {
        ImageRef::Slot(index) => match t.slots.get_mut(&index) {
            Some(s) => s.observe(shape, texel),
            None => Err(invariant("an unplanned texture slot")),
        },
        ImageRef::Heap { group, .. } => match t.heap.get_mut(&group) {
            Some(h) => h.observe(shape, texel),
            None => Err(invariant("an unplanned heap group")),
        },
    }
}

/// Whether `image` is a storage image, and whether it is write-only (a heap group's members
/// say only sampled or storage).
fn image_access(cx: &SelectCx<'_>, image: ImageRef) -> Result<(bool, bool), Error> {
    match image {
        ImageRef::Slot(index) => {
            let s = slot_of(cx, index)?;
            Ok((s.storage(), s.access == AbiAccess::Write))
        }
        ImageRef::Heap { group, .. } => match cx.families.texture.heap.get(&group) {
            Some(h) => Ok((h.access == ImageAccess::Storage, false)),
            None => Err(cx.invariant("an unplanned heap group")),
        },
    }
}

/// Whether `image` is a heap element of a group some member of which is declared `write` alone.
fn heap_write_only(cx: &SelectCx<'_>, image: ImageRef) -> bool {
    let ImageRef::Heap { group, .. } = image else {
        return false;
    };
    let t = &cx.families.texture;
    (t.heap.get(&group).zip(t.heap_groups.as_ref()))
        .is_some_and(|(h, groups)| groups.write_only(h.handles))
}

/// Whether `image` is a heap element of a group whose textures may be sampled or storage images
/// (`HeapGroups::either`).
fn heap_either(cx: &SelectCx<'_>, image: ImageRef) -> bool {
    let ImageRef::Heap { group, .. } = image else {
        return false;
    };
    let t = &cx.families.texture;
    (t.heap.get(&group).zip(t.heap_groups.as_ref()))
        .is_some_and(|(h, groups)| h.access == ImageAccess::Storage && groups.either(h.handles))
}

/// Note that the function reads the first level's width or height of texture `image`, of shape
/// `shape`: a slot's is pushed where [`push_sizes`] finds it room, but for a 3D texture, whose
/// depth no word holds beside them, and a texture buffer, whose width passes sixteen bits.
pub(crate) fn reads_size(cx: &mut SelectCx<'_>, image: ImageRef, shape: ImageShape) {
    if matches!(image, ImageRef::Slot(_)) && !matches!(shape.dim, ImageDim::D3 | ImageDim::Buffer) {
        mark(cx, image, |u| u.size = true);
    }
}

/// Push the size of each texture slot the function reads it of (`PushField::TextureSize`), once
/// every other field is known: one word for each, where a query of the image makes some drivers
/// name its type again. The words never make a function's fields spill into its parameter block,
/// which costs each draw or dispatch a block and each reader a load: a function whose fields fit
/// without them and not with them queries its images. One that spills anyway takes them there.
pub(crate) fn push_sizes(cx: &mut SelectCx<'_>) {
    let slots = &cx.families.texture.slots;
    let asked: BTreeMap<u32, SlotRef> = (slots.iter())
        .filter(|(_, s)| s.uses.size)
        .map(|(&index, s)| (index, s.slot))
        .collect();
    if asked.is_empty() {
        return;
    }
    let mut push = cx.push.clone();
    push.extend(asked.values().map(|&slot| PushField::TextureSize(slot)));
    let (base, window) = (crate::lower::push::base(cx), cx.profile.push_window());
    let spills = |fields| crate::lower::push::spills(cx.stage, base, window, fields);
    if spills(&push) && !spills(&cx.push) {
        return;
    }
    cx.push = push;
    cx.families.texture.sizes = asked.into_keys().collect();
}

/// Mark a use of `image`.
fn mark(cx: &mut SelectCx<'_>, image: ImageRef, f: impl FnOnce(&mut slot::Uses)) {
    let t = &mut cx.families.texture;
    let uses = match image {
        ImageRef::Slot(index) => t.slots.get_mut(&index).map(|s| &mut s.uses),
        ImageRef::Heap { group, .. } => t.heap.get_mut(&group).map(|h| &mut h.uses),
    };
    if let Some(u) = uses {
        f(u);
    }
}

/// Select texture operation `inst` (not a sampling one) on `image`: a static texture slot, or a
/// heap element.
fn select_image(
    cx: &mut SelectCx<'_>,
    (at, inst): (InstId, &Inst),
    t: &crate::air::intrinsics::Texture,
    ops: &Operands<'_>,
    image: ImageRef,
    m: &mut Meter,
) -> Result<TextureStrategy, Error> {
    let shape = t.image;
    let texel = match t.texel {
        Some(x) if matches!(t.op, TexOp::Read | TexOp::Write | TexOp::Atomic(_)) => {
            Some(image_texel_conv(x.ty.elem, x.sign).map(|(c, class)| {
                let lanes = u8::try_from(x.ty.lanes).unwrap_or(0);
                (TexelForm { conv: c, lanes }, class)
            })?)
        }
        _ => None,
    };
    observe(cx, image, shape, texel.map(|(_, c)| c))?;
    if let Some(form) = extended_range(cx, image)? {
        // Metal binds an extended-range texture only to a `float` or `half` parameter; a read or
        // write of a whole texel of a texture (not a texel buffer) is built.
        let whole = texel
            .is_none_or(|(f, _)| matches!(f.conv, TexelConv::F32 | TexelConv::F16) && f.lanes == 4);
        if !whole || shape.dim == ImageDim::Buffer || matches!(t.op, TexOp::Atomic(_)) {
            return Err(Unsupported::format_use(FormatCause::ExtendedRangeTexture).into());
        }
        if matches!(t.op, TexOp::Read | TexOp::Write) {
            cx.families.arith.converts(form);
        }
    }
    let s = select_image_op(cx, (at, inst), t, ops, (image, texel), m)?;
    let s = device_coherent(cx, t, s)?;
    let s = words::wrap(cx, (image, shape.dim), texel.map(|(_, c)| c), s)?;
    Ok(rows::wrap(cx, (image, shape), s))
}

/// `s`, the strategy of `t`, with the coherence of a read or write of a texture of MSL's
/// `memory_coherence_device` (`Texture::device_coherent`): coherent at device scope, as a buffer's
/// `*_coherent` access is (`sync::memory_model::coherent_access`: `MakeTexelVisible` on a read
/// and `MakeTexelAvailable` on a write, at `Device`, under the Vulkan model; elsewhere `GLSL450`
/// with every storage image `Coherent`).
fn device_coherent(
    cx: &mut SelectCx<'_>,
    t: &crate::air::intrinsics::Texture,
    s: TextureStrategy,
) -> Result<TextureStrategy, Error> {
    if !t.device_coherent {
        return Ok(s);
    }
    let coherence = crate::lower::sync::memory_model::coherent_access(cx);
    match s {
        TextureStrategy::Read(mut r) => {
            r.coherent = Some(coherence);
            Ok(TextureStrategy::Read(r))
        }
        TextureStrategy::Write(mut w) => {
            w.coherent = Some(coherence);
            Ok(TextureStrategy::Write(w))
        }
        _ => Err(cx.invariant("a device-coherent texture access that is no read or write")),
    }
}

/// [`select_image`]'s strategy of `t`'s operation on `image`, of texel `texel` where it has one.
fn select_image_op(
    cx: &mut SelectCx<'_>,
    (at, inst): (InstId, &Inst),
    t: &crate::air::intrinsics::Texture,
    ops: &Operands<'_>,
    (image, texel): (ImageRef, Option<(TexelForm, TexelClass)>),
    m: &mut Meter,
) -> Result<TextureStrategy, Error> {
    let shape = t.image;
    match t.op {
        TexOp::IsNull => {
            let index = match image {
                ImageRef::Slot(index) => index,
                ImageRef::Heap { handle, .. } => {
                    return Ok(TextureStrategy::HeapIsNull { handle });
                }
            };
            // The slot's resource ID says it (`emit::identity_id`).
            Ok(TextureStrategy::IsNull { index })
        }
        TexOp::Query(q) => select_query(cx, ops, image, shape, q),
        TexOp::Read => {
            let (form, _) = texel.ok_or_else(refuse)?;
            select_read(cx, (at, inst), ops, (image, shape, form), m).map(TextureStrategy::Read)
        }
        TexOp::Write => {
            let (form, _) = texel.ok_or_else(refuse)?;
            select_write(cx, ops, (image, shape, form))
        }
        TexOp::Atomic(op) => {
            let texel = texel.ok_or_else(refuse)?;
            atomic::select(cx, (at, inst), op, ops, (image, shape), texel)
        }
        _ => Err(refuse()),
    }
}

fn coord(cx: &SelectCx<'_>, ops: &Operands<'_>, shape: ImageShape) -> Result<Coord, Error> {
    let plane = ops
        .get(TexRole::Coord)
        .ok_or_else(|| cx.invariant("a texture access without a coordinate"))?;
    let layer = match ops.get(TexRole::Layer) {
        Some(v) => Some(id(cx, v)?),
        None => None,
    };
    let face = match ops.get(TexRole::Face) {
        Some(v) => Some(id(cx, v)?),
        None => None,
    };
    Ok(Coord {
        plane: id(cx, plane)?,
        lanes: plane_lanes(shape.dim),
        layer,
        face,
    })
}

/// A level operand that must be the constant 0: a multisampled image and a texture buffer have
/// one level.
fn level_zero(cx: &SelectCx<'_>, ops: &Operands<'_>) -> Result<(), Error> {
    match ops.get(TexRole::Lod) {
        None => Ok(()),
        Some(v) if cx.entry.module.int(v) == Some(0) => Ok(()),
        Some(_) => Err(refuse()),
    }
}

/// The level operand of a storage access on `image`: `None` for the constant 0 (or none), which
/// every view's base level is; any other level indexes the slot's level views, which it marks, or
/// those of a heap handle's texture ([`levels`]).
fn storage_level(
    cx: &mut SelectCx<'_>,
    ops: &Operands<'_>,
    image: ImageRef,
) -> Result<Option<ValueId>, Error> {
    let Some(v) = ops.get(TexRole::Lod) else {
        return Ok(None);
    };
    let constant = cx.entry.module.int(v);
    if constant == Some(0) {
        return Ok(None);
    }
    let level = id(cx, v)?;
    if image.heap() {
        cx.push.insert(PushField::HandleLevels);
        return Ok(Some(level));
    }
    mark(cx, image, |u| {
        u.level_views = true;
        match constant {
            Some(k) => u.top_level = u.top_level.max(k),
            None => u.dynamic_level = true,
        }
    });
    Ok(Some(level))
}

/// The read of `image`.
fn select_read(
    cx: &mut SelectCx<'_>,
    (at, inst): (InstId, &Inst),
    ops: &Operands<'_>,
    (image, shape, texel): (ImageRef, ImageShape, TexelForm),
    m: &mut Meter,
) -> Result<Read, Error> {
    // The depth word's only observed value is 1; any other is not modelled.
    if let Some(w) = ops.get(TexRole::DepthWord) {
        if cx.entry.module.int(w) != Some(1) {
            return Err(refuse());
        }
    }
    let through = read_through(cx, ops, m)?;
    // A cube's read through a sampler clamps nothing: the M3 reads zero at a coordinate past the
    // face's extent at the read's level, and the base level's texel at one within it. That read
    // is not built, so it is refused.
    if through.is_some() && shape.dim == ImageDim::Cube {
        return Err(refuse());
    }
    if let Some(t) = through {
        select_through(cx, image, texel, t)?;
        mark(cx, image, |u| u.through = true);
    }
    let (storage, write_only) = image_access(cx, image)?;
    if write_only {
        return Err(refuse());
    }
    // A heap element's `float` read of a sampled colour image maps an extended-range texture's
    // codes where its word names one (`AccessPlan::heap_extended`).
    let float = matches!(texel.conv, TexelConv::F16 | TexelConv::F32);
    if image.heap() && !storage && float && !shape.depth && shape.dim != ImageDim::Buffer {
        cx.families.access.reads_float_handles(cx.inputs);
    }
    let texels = !storage && shape.dim == ImageDim::Buffer;
    cx.families.texture.handle_texel_reads |= image.heap() && texels && !cx.inputs.texel_swizzles;
    let level = if shape.ms || shape.dim == ImageDim::Buffer {
        level_zero(cx, ops)?;
        None
    } else if storage {
        storage_level(cx, ops, image)?
    } else {
        match ops.get(TexRole::Lod) {
            Some(v) => Some(id(cx, v)?),
            None => return Err(cx.invariant("a sampled read without a level")),
        }
    };
    let sample = match ops.get(TexRole::SampleIndex) {
        Some(v) => Some(id(cx, v)?),
        None => None,
    };
    let at_ = coord(cx, ops, shape)?;
    let result = cx.lowered_repr(Value::Inst(at), inst.ty)?;
    // An extended-range texel is decoded from its raw code, so the device's out-of-bounds texel
    // (raw zero) is not Metal's (zero, measured): the shader selects it.
    let extended = extended_range(cx, image)?;
    // A read that samples its cube element is clamped by the sample, never left to the device's
    // robustness.
    let cube_element = slot::samples_cube_element(storage, shape);
    let padded = image.heap() && float && padded_shape(cx.inputs, shape);
    let check = match slot::read_check(cx, shape.dim == ImageDim::Buffer) {
        ReadCheck::Device if extended.is_some() || cube_element => ReadCheck::Shader,
        c => c,
    };
    // A storage read at a level reads the slot's level views, and past the bound level count
    // selects Metal's out-of-bounds texel on every profile.
    let level_views = storage && level.is_some();
    // Metal 4.1's reads of a `read_write` texture through a sampler take no level (AIR passes the
    // constant 0), so one at a level its function computes is not built.
    if level_views && through.is_some() {
        return Err(refuse());
    }
    // Metal's out-of-bounds alpha is the bound format's (1 where it has none): a read the shader
    // checks, or tests against its level views, whose alpha the function observes takes it from the
    // slot's resource ID's word, or from a heap element's handle. A `ulong` read's lanes past the
    // first are Metal's constants `(0, 0, 1)` in and out of bounds, never the image's.
    // A swizzle may read the alpha in any lane.
    let swizzled = match image {
        ImageRef::Slot(index) if storage => {
            let slot = slot_of(cx, index)?.slot;
            cx.inputs.storage_swizzles.contains_key(&slot)
        }
        _ => false,
    };
    let by_entry = cx.inputs.texel_swizzles && texels;
    if by_entry {
        cx.push.insert(PushField::TexelSwizzles);
    }
    let observed = (check == ReadCheck::Shader || level_views)
        && texel.lanes == 4
        && !matches!(texel.conv, TexelConv::U64Words)
        && (swizzled || by_entry || alpha_read(cx, at, m)?);
    let alpha = match image {
        ImageRef::Slot(index) if observed => {
            if let Some(s) = cx.families.texture.slots.get_mut(&index) {
                s.oob_alpha = true;
            }
            // The slot's resource ID's word says it (`TextureWord::OUT_OF_BOUNDS_ALPHA_ONE`).
            true
        }
        // A heap element's format is the resident texture's: its handle-table entry's flags say
        // whether it has alpha, which the search then carries in the handle.
        ImageRef::Heap { .. } if observed => {
            cx.families.access.heap_alpha = true;
            true
        }
        _ => false,
    };
    // An 8-bit sRGB texel the device decodes through its view; another `half` texel converts by
    // the bound format's class, and its NaN is the device's decode.
    if matches!(texel.conv, TexelConv::F16 | TexelConv::F32) {
        srgb_texels(cx, image, shape)?;
    }
    // A storage slot's 8-bit sRGB codes, through its UNORM alias, decoded by the device's
    // transfer.
    let srgb_codes = storage
        && matches!(texel.conv, TexelConv::F16 | TexelConv::F32)
        && matches!(
            storage_class(cx, image)?,
            StorageImageClass::SrgbEncode | StorageImageClass::SrgbEncodeBgra
        );
    if srgb_codes {
        cx.precision.insert(PrecisionNote::SrgbTexelDecode);
    }
    // An `RGB9E5Float` slot's word through its `R32_UINT` alias, decoded exactly (the slot's
    // planning declares it).
    let words = storage
        && matches!(texel.conv, TexelConv::F16 | TexelConv::F32)
        && storage_class(cx, image)? == StorageImageClass::SharedExponentBits;
    // The shader decodes these texels itself, recording its own notes. An extended-range texel is
    // decoded exactly to `f32`, which a `half` result rounds to nearest even, as Metal answers. A
    // read is one texel.
    let decoded = srgb_codes || words;
    // A `half` texel is the device's `f32` texel rounded to nearest even.
    if texel.conv == TexelConv::F16 && !decoded && extended.is_none() {
        cx.precision.insert(PrecisionNote::HalfTexelConversion);
        cx.precision.insert(PrecisionNote::DeviceNanEncoding);
    }
    if texel.conv == TexelConv::F32 && !decoded && extended.is_none() {
        float_texel_notes(cx, image, shape, true);
    }
    mark(cx, image, |u| u.read = true);
    Ok(Read {
        image,
        at: at_,
        level,
        level_views,
        sample,
        texel,
        result,
        depth: shape.depth,
        check,
        alpha,
        through,
        srgb_codes,
        swizzled,
        by_entry,
        extended,
        padded,
        coherent: None,
    })
}

/// The addressing of read `ops`. Metal's sampler-less `read` passes the front end's read sampler
/// (`air.get_read_sampler`), which addresses nothing, and a zero offset. Metal 4.1's `read(sampler
/// s, ...)` passes `s` and its offset, a [`Through`] read of `s`'s state: a constexpr sampler's
/// fields, a runtime `[[sampler(n)]]`'s word, or an argument buffer's sampler's table entry. A
/// sampler of several candidates, or the null or absent one, is refused. The specification's
/// overloads take `int` coordinates and offsets; a narrower lane, which lowering holds
/// zero-extended, has no overload whose meaning it could take, so it is refused too.
fn read_through(
    cx: &SelectCx<'_>,
    ops: &Operands<'_>,
    m: &mut Meter,
) -> Result<Option<Through>, Error> {
    let offset = ops.get(TexRole::Offset).filter(|o| !is_zero(cx, *o));
    let sampler = match ops.get(TexRole::Sampler) {
        None => None,
        Some(s) if read_sampler(cx, s) => None,
        Some(s) => {
            let sampler = match heap_target(cx, s, HandleClass::Sampler)? {
                Some(h) => ReadSampler::Heap(h),
                None => match static_target(cx, s, HandleClass::Sampler, m)? {
                    HandleTarget::One(Candidate::Constexpr { global, .. }) => {
                        let Some((_, state)) =
                            cx.entry.static_samplers.iter().find(|(g, _)| *g == global)
                        else {
                            return Err(cx.invariant("a constexpr sampler without its state"));
                        };
                        constant_read_sampler(state)
                    }
                    HandleTarget::One(Candidate::Sampler(n)) => ReadSampler::Slot(n),
                    _ => return Err(refuse()),
                },
            };
            let int = |v: Value| {
                cx.value_ty(v)
                    .and_then(|t| cx.entry.module.types().int_bits(t))
                    == Some(32)
            };
            let coordinate = ops.get(TexRole::Coord).is_some_and(int);
            if !coordinate || ops.get(TexRole::Offset).is_some_and(|o| !int(o)) {
                return Err(refuse());
            }
            Some(sampler)
        }
    };
    match (sampler, offset) {
        (Some(sampler), o) => Ok(Some(Through {
            offset: o.map(|o| id(cx, o)).transpose()?,
            sampler,
        })),
        (None, None) => Ok(None),
        // A sampler-less read has no offset.
        (None, Some(_)) => Err(refuse()),
    }
}

/// The addressing of constexpr sampler state `state` for a read: its fields that address one
/// texel. Its filters, coordinates, comparison, anisotropy, reduction, LOD clamp and bias change
/// nothing (module docs). AIR holds `clamp_to_border` with a transparent black border as
/// `clamp_to_zero`, which reads that color.
fn constant_read_sampler(state: &crate::air::abi::SamplerState) -> ReadSampler {
    use crate::air::abi::{AddressMode, BorderColor, MipFilter};
    use crate::metal::SamplerBorderColor;
    let border = [state.address_s, state.address_t, state.address_r]
        .map(|a| matches!(a, AddressMode::ClampToZero | AddressMode::ClampToBorder));
    let color = match state.border_color {
        BorderColor::TransparentBlack => SamplerBorderColor::TransparentBlack,
        BorderColor::OpaqueBlack => SamplerBorderColor::OpaqueBlack,
        BorderColor::OpaqueWhite => SamplerBorderColor::OpaqueWhite,
    };
    ReadSampler::Constant {
        border,
        color: color.as_raw(),
        mip: state.mip_filter != MipFilter::None,
    }
}

/// Plan what read through a sampler `t` of `image` reads besides the image: a runtime slot's
/// word, and where an index outside the level may read the border texel, a
/// slot's border texels, which its resource ID's word holds (`emit::identity_id`), or a heap
/// element's, which its resource ID's word holds and its handle then carries
/// (`AccessPlan::heap_border`). A `ulong`
/// texel's border, which is not measured, is not implemented.
fn select_through(
    cx: &mut SelectCx<'_>,
    image: ImageRef,
    texel: TexelForm,
    t: Through,
) -> Result<(), Error> {
    if let ReadSampler::Slot(n) = t.sampler {
        if !cx.families.sampler.slots.contains_key(&n) {
            return Err(cx.invariant("an unplanned sampler slot"));
        }
    }
    if !t.sampler.bordered() {
        return Ok(());
    }
    if matches!(texel.conv, TexelConv::U64Words) {
        return Err(Unsupported::not_implemented(Feature::Lowering(LowerFamily::Texture)).into());
    }
    match image {
        ImageRef::Slot(_) => Ok(()),
        ImageRef::Heap { .. } => {
            cx.families.access.heap_border = true;
            Ok(())
        }
    }
}

/// Whether `v` is the front end's read sampler (`air.get_read_sampler`).
fn read_sampler(cx: &SelectCx<'_>, v: Value) -> bool {
    let Value::Inst(i) = v else {
        return false;
    };
    cx.body.insts.get(i).is_some_and(|inst| {
        matches!(
            &inst.kind,
            InstKind::Call(c) if matches!(
                c.callee,
                Callee::Air { op: AirIntrinsic::Sampler(SamplerOp::GetReadSampler), .. }
            )
        )
    })
}

/// Whether the alpha of four-lane read `at` is observed ([`alpha::observed`]).
fn alpha_read(cx: &mut SelectCx<'_>, at: InstId, m: &mut Meter) -> Result<bool, Error> {
    if cx.families.texture.alpha_read.is_none() {
        let users = Users::of(cx.body, m)?;
        let observed = alpha::observed(cx, (cx.body, &users));
        m.release(users.ledger_bytes());
        cx.families.texture.alpha_read = Some(observed);
    }
    let observed = cx.families.texture.alpha_read.as_ref();
    Ok(observed.is_some_and(|s| s.contains(&at)))
}

fn slot_of<'a>(cx: &'a SelectCx<'_>, index: u32) -> Result<&'a SlotPlan, Error> {
    cx.families
        .texture
        .slots
        .get(&index)
        .ok_or_else(|| cx.invariant("an unplanned texture slot"))
}

fn select_write(
    cx: &mut SelectCx<'_>,
    ops: &Operands<'_>,
    (image, shape, texel): (ImageRef, ImageShape, TexelForm),
) -> Result<TextureStrategy, Error> {
    if !image_access(cx, image)?.0 {
        return Err(refuse());
    }
    let level = if shape.ms || shape.dim == ImageDim::Buffer {
        level_zero(cx, ops)?;
        None
    } else {
        storage_level(cx, ops, image)?
    };
    slot::stage_stores(cx)?;
    // A write a padded plane, or a texture stored through a view of another format, may take,
    // whichever inputs the function is lowered under (`StageInterface::handle_float_writes`).
    let float = matches!(texel.conv, TexelConv::F16 | TexelConv::F32);
    let plane = image.heap() && float && plain_2d(shape);
    cx.families.texture.handle_float_writes |=
        image.heap() && float && shape.dim != ImageDim::Buffer;
    let value = ops
        .get(TexRole::Value)
        .ok_or_else(|| cx.invariant("a texture write without a value"))?;
    if matches!(value, Value::Const(_)) && cx.constant(value).is_none() {
        return Err(Unsupported::not_implemented(Feature::Lowering(LowerFamily::Arith)).into());
    }
    let at = coord(cx, ops, shape)?;
    let guard = slot::write_guard(cx, shape.dim == ImageDim::Buffer);
    let extended = extended_range(cx, image)?;
    let class = storage_class(cx, image)?;
    let half_up = mode_rounded_write(cx, image, (texel, extended.is_some()))?;
    // A constant texel none of whose lanes is a NaN stores none, whatever the device's encoding.
    let nans = !holds_no_nan(cx, value);
    if texel.conv == TexelConv::F32 {
        half_storage_facts(cx, image, (class, nans))?;
    }
    if texel.conv == TexelConv::F16 && extended.is_none() && nans {
        half_write_nans(cx, image)?;
    }
    // A `half` texel's too, held widened: Metal stores its value by the same rule.
    if matches!(texel.conv, TexelConv::F32 | TexelConv::F16) && extended.is_none() {
        norm_storage_facts(cx, image)?;
    }
    let saturate = match extended {
        Some(_) => IntRange::Full,
        None => int_range(cx, image, texel)?,
    };
    mark(cx, image, |u| u.write = true);
    Ok(TextureStrategy::Write(Write {
        image,
        at,
        level,
        value: id(cx, value)?,
        texel,
        guard,
        extended,
        padded: plane && cx.inputs.padded_handles,
        aliased: float && alias::reached(cx.inputs, image, shape),
        class,
        saturate,
        half_up,
        coherent: None,
    }))
}

/// How a write of `texel` (the image's own class's form) to `image` saturates its lanes
/// ([`IntRange`]): an integer texel's to the widths of the format the slot's storage choice
/// declares, or, where it declares none, to those the consumer pushes for the bound texture. A
/// 16-bit lane, held extended to the word by the image's signedness, needs no saturation into a
/// channel of 16 bits or more. A heap element's write is not saturated: its handle names no
/// integer format's widths (the classes), so the device's conversion stores its out-of-range lanes
/// (`PrecisionNote::DeviceColorConversion`).
fn int_range(cx: &mut SelectCx<'_>, image: ImageRef, texel: TexelForm) -> Result<IntRange, Error> {
    let narrowest = match texel.conv {
        TexelConv::I32 => 32,
        TexelConv::I16 { .. } => 16,
        _ => return Ok(IntRange::Full),
    };
    let ImageRef::Slot(index) = image else {
        cx.precision.insert(PrecisionNote::DeviceColorConversion);
        return Ok(IntRange::Full);
    };
    let slot = slot_of(cx, index)?.slot;
    let declared = cx
        .inputs
        .storage_images
        .get(&slot)
        .map(|c| c.alias.map_or(c.vk_format, |a| a.image_format))
        .filter(|f| *f != crate::vk::Format::UNDEFINED);
    let Some(format) = declared else {
        mark(cx, image, |u| u.int_channels = true);
        return Ok(IntRange::SlotWord(slot));
    };
    let lanes = usize::from(texel.lanes).min(4);
    Ok(match crate::metal::format::integer_channel_bits(format) {
        Some(bits) if bits.iter().take(lanes).any(|b| *b < narrowest) => IntRange::Widths(bits),
        _ => IntRange::Full,
    })
}

fn select_query(
    cx: &mut SelectCx<'_>,
    ops: &Operands<'_>,
    image: ImageRef,
    shape: ImageShape,
    q: Query,
) -> Result<TextureStrategy, Error> {
    let storage = image_access(cx, image)?.0;
    let kind = match q {
        Query::Width => QueryKind::Size { component: 0 },
        Query::Height => QueryKind::Size { component: 1 },
        Query::Depth => QueryKind::Size { component: 2 },
        Query::ArraySize => QueryKind::ArraySize,
        // Metal has no mipmapped 1D textures: `get_num_mip_levels` of a 1D texture or 1D texture
        // array always returns 0 (MSL 4.1, their member functions), sampled or not.
        Query::NumMipLevels if shape.dim == ImageDim::D1 => QueryKind::NoLevels,
        // A storage image's level count is not queryable (VUID-StandaloneSpirv-
        // OpImageQuerySizeLod-04659), and a heap element has no slot to push it for: a heap
        // element's count is the sampled view's at the same element (`HeapPlan::levels`).
        Query::NumMipLevels if storage => {
            mark(cx, image, |u| u.levels = true);
            QueryKind::Levels
        }
        Query::NumMipLevels => QueryKind::Levels,
        Query::NumSamples => QueryKind::Samples,
        // Canonicalization reads each from the third hidden buffer of a kernel compiled in OpenCL
        // mode (`air::canon::opencl`); no other pipeline has the table, and Metal makes no other
        // pipeline of a function that queries it.
        Query::ChannelOrder | Query::ChannelDataType => return Err(refuse()),
    };
    // A size query at a level that is not the constant 0 answers from the image's first level
    // (`emit::level_extent`), as Metal does at every level: it queries no level the image may
    // lack, and a storage slot no level view. A heap storage element is that first level.
    let level = match kind {
        QueryKind::Size { .. } if !shape.ms && shape.dim != ImageDim::Buffer => {
            match ops.get(TexRole::Lod) {
                Some(v) if cx.entry.module.int(v) == Some(0) => None,
                Some(v) => Some(id(cx, v)?),
                None if storage => None,
                None => return Err(cx.invariant("a size query without a level")),
            }
        }
        QueryKind::Size { .. } => {
            level_zero(cx, ops)?;
            None
        }
        // No other query reads a level. An array-size query's, which its alternate form states,
        // would not change the answer: the array length is the same at every level.
        _ => None,
    };
    let volume = shape.dim == ImageDim::D3
        && !shape.array
        && matches!(
            extended_range(cx, image)?,
            Some(crate::metal::format::ExtendedRange::Planes { .. })
        );
    let unsaid = heap_either(cx, image);
    let either = unsaid && matches!(kind, QueryKind::Size { .. } | QueryKind::ArraySize);
    mark(cx, image, |u| {
        u.query = true;
        u.levels |= either;
        u.either |= unsaid;
    });
    if matches!(kind, QueryKind::Size { component: 0 | 1 }) {
        reads_size(cx, image, shape);
    }
    Ok(TextureStrategy::Query(QueryOp {
        image,
        kind,
        level,
        volume,
        written: matches!(kind, QueryKind::Levels)
            && storage
            && (heap_write_only(cx, image) || unsaid),
        either,
    }))
}

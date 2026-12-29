//! `lower::sampler`: samplers and sampling.
//!
//! **Samplers.** A sampler operand is a runtime `[[sampler(n)]]` parameter (a static slot), an
//! element of a sampler array, or a constexpr sampler's address (`air::abi::StaticSampler`), or a
//! handle selected or merged from those (`memory::handles`), or a sampler loaded from an argument
//! buffer (the heap).
//!
//! **Bindings**. Every sampling operation (sample, gather, LOD query) reads `OpSampledImage` of
//! an image and a sampler that are elements of set 1's arrays ([`IdentitySampling`]): a texture
//! slot's image is the element of its class's array at the index its resource ID holds
//! (`texture::identity_class`, `PushField::SlotGuestBase`), and its sampler the element of the
//! sampler array of its use (plain, comparison or integer texel) at the index the sampler slot's
//! pushed resource ID holds, or at a constexpr sampler's pushed index
//! (`PushField::ConstexprSampler`). Selecting a sampling operation records the texture's use
//! (sampled, with comparison) in the texture family's slot.
//!
//! **Heap images**. A texture loaded from an argument buffer (a heap element) is sampled through
//! the same arrays: the element its resource ID's index names, `NonUniform`, and its runtime or
//! constexpr sampler's element of the sampler array of its use, as a texture slot's sampling
//! reads it; the sample of the null element (the null or a missed handle) is zero, as a heap
//! read's. A sampler of several constexpr candidates beside a heap image (a table of constexpr
//! samplers read at an index the run knows), their handles consecutive, each candidate's sampling
//! the same but for its sampler, reads the set-1 sampler array's element, `NonUniform`, at the
//! pushed index of the candidate the handle names (`emit::identity_element`), where it reads a
//! float class without comparison and in normalized coordinates. Any other sampler of several
//! static candidates beside a heap image is a switch-at-use over them, one arm per candidate.
//!
//! **Argument buffers' samplers** (the sampler half). A heap image sampled through a sampler loaded
//! from an argument buffer reads `OpSampledImage` of its heap element and of the sampler's element
//! in the set-1 sampler array of the use, both `NonUniform`, the sampler's resource ID its handle
//! (`access::handle::identity_sampler_id`); the sampling reads the sampler's word
//! (`metal::sampler::SamplerWord`) where it tests its pixel coordinates ([`Pixel::Heap`]). A texture
//! slot sampled through such a sampler ([`Source::SlotSampler`]) reads the slot's element as any
//! sampling of it does, and the sampler's element, `NonUniform`, of the same array.
//!
//! **The read sampler** (`air.get_read_sampler`) is what Metal's front end passes as the sampler
//! operand of a texture `read`, which ignores it: it denotes no sampler state and carries no
//! runtime value, so its strategy yields none ([`SamplerStrategy::ReadSampler`]) and it is never
//! carried between blocks. A `read` in any block may use it, and canonicalization made a choice
//! among read samplers alone the read sampler; every other use (a sample, gather, or LOD query
//! through it, a merge with another sampler, a store) is refused where it is selected, so no
//! emitted instruction reads it.
//!
//! **Several candidates**. A texture chosen among many slots, and alike in the invocations beside
//! it (`memory::handles::chosen_by_element`), is one element of the set-1 arrays, by the resource
//! ID the slot its handle names pushes, sampled as an argument buffer's texture is
//! (`lower::texture::chosen_texture`): one sampling, in the call's own position, whatever the
//! number of slots. An LOD query is one too where the texture may differ between the pixels of a
//! fragment's quad (`simd::uniform::Among::Quad`): Vulkan leaves its answer undefined there and
//! Metal does not, so it is a query for each of the quad's lanes, whose texture its handle,
//! broadcast, names ([`Mixed::Levels`]). An argument buffer's texture is asked so too. Its sample,
//! and one through an argument buffer's sampler, takes the coordinate's own derivatives as
//! gradients ([`Mixed::Slopes`]).
//!
//! Every other texture of several slots is a switch-at-use over them, as is one sampled through Metal's bicubic
//! filter, whose routine reads one slot's image, and a sampler of several static candidates: over
//! every (texture, sampler) combination, each arm the sampling of its pair. A switch-at-use holds no
//! tangled instruction: a fragment's implicit-LOD sample takes the coordinate's derivatives before
//! the switch, scaled by `2^bias` (the whole bias, as Metal applies it), and samples with those
//! gradients in every arm ([`Hoist`], `PrecisionNote::GradFromBias`) unless every arm fetches. An
//! LOD query has no gradient form: every candidate's query runs before the switch, at the call's
//! own position with the call's coordinate, and the switch selects the handles' one. Runtime and
//! constexpr samplers mix freely among the candidates. The binding-array rule (rule 1) is not
//! implemented.
//!
//! **Level of detail**. In a fragment function an implicit-LOD sample (with its bias) and
//! `calculate_*_lod` use the fragment's implicit derivatives and are tangled. Metal reads a bias as
//! `B = clamp(floor(half_rne(bias) * 64) / 64, -32, 31.984375)` and applies it whole, where Vulkan
//! clamps a `Bias` operand to `maxSamplerLodBias`. Through a sampler without a bias of its own the
//! `Bias` operand is the bias as given, which the device's sampler reads its own way and stops at
//! its limit (`PrecisionNote::CappedLodBias` for a bias the run states); a constant one past the
//! limit scales the derivatives instead. Through a constexpr sampler with a bias of its own the
//! shader forms `B` (`emit::metal_bias`): the `Bias` operand within the limit, and a bias that may
//! reach past it also samples with the derivatives scaled by `2^B` ([`BiasReach`],
//! `bias_gradients`). Through an anisotropic sampler of a 2D texture Metal's `B` shifts the
//! footprint's minor axis alone, which the axis gradients give (`emit::axis_gradients`): a
//! constexpr sampler's always, a runtime or argument buffer's sampler's where its word states
//! anisotropy, chosen per invocation. Outside a fragment function, Metal's sample without a level
//! or gradients reads the default level 0, shifted by its bias and bounded below by its
//! `min_lod_clamp`: an explicit level ([`Lod::Base`]), and `calculate_*_lod` is undefined in Metal
//! (`NotRepresentable`). Gradients, explicit levels, and gathers (which read the base level) are
//! not tangled.
//!
//! **Pixel coordinates**. Metal reads a pixel sampler's coordinate `x` as it is given: its nearest
//! texel is `floor(x)`, and its linear filter's footprint and weights, and its gather's block, are
//! its sampler's own reading of `x`. What the device is handed of `x` is the access's
//! [`PixelPosition`]:
//!
//! - The device's normalized sampler reads the coordinate over the level-0 size: always for a
//!   constexpr pixel sampler, whose element of the identity sampler arrays is a normalized sampler,
//!   and selected by the word of a runtime sampler's pushed resource ID
//!   (`PushField::SlotGuestBase`) or of an argument buffer's sampler's. A nearest
//!   sample is handed the centre of its texel, `(floor(x) + 0.5) / N`, half a texel from every
//!   edge, where the device reads exactly that texel, adds its offset and applies its own address
//!   mode and border ([`PixelPosition::Texel`]); through a runtime sampler or an argument buffer's
//!   where its word states a nearest pixel sampler (`SamplerWord::nearest_pixel`,
//!   [`PixelPosition::TexelBySpec`], [`PixelPosition::TexelByWord`]). The `floor` reads a
//!   subnormal `x` as the device does (`PrecisionNote::DeviceDenormals`).
//! - Every other access is handed `x / N`, from which the device reads its texels and weights in
//!   its own arithmetic ([`PixelPosition::Scaled`], `PrecisionNote::PixelSamplerScaling`,
//!   `PrecisionNote::ArgumentPixelSamplerScaling`): a linear filter's sample or a gather through
//!   any pixel sampler; a comparison's linear filter; and a level query.
//!
//! A constexpr pixel sampler with nearest filtering and clamp-to-edge addressing instead fetches
//! its texel, `OpImageFetch(clamp(floor(coord) + offset))` ([`SampleOp::PixelFetch`]), which also
//! takes a dynamic offset on any profile. A constexpr pixel sampler's sample handed its texel's
//! centre ([`PixelPosition::Texel`]: nearest filtering under any other addressing, clamp to zero
//! among them) takes a dynamic offset on any profile too: the offset moves the centre
//! ([`Offset::Centred`]), `(floor(x) + offset + 0.5) / N`.
//!
//! **Texel offsets**. Metal reads each component of an offset as the two's-complement value of its
//! low four bits ([`metal_offset`]), which is the identity on its documented range
//! [`METAL_TEXEL_OFFSET`]. A constant offset is that value as `ConstOffset` within the device's
//! range. A dynamic offset is the `Offset` operand of that value (`OpBitFieldSExtract(v, 0, 4)`):
//! on a gather it needs `shaderImageGatherExtended`, on a sample also `maintenance8`
//! (`VK_KHR_maintenance8`); a nearest pixel fetch adds it to the texel coordinate, and a constexpr
//! pixel sampler's sample at its texel's centre to that centre, on any profile.
//! Without those features the access takes the offset's arms ([`OffsetArms`]): a switch over the
//! values Metal reads on its dynamic lanes, each arm the access with its value as `ConstOffset`,
//! which reads what the `Offset` operand of that value reads; a fragment's implicit-level sample
//! takes its derivatives before the switch (`PrecisionNote::GradFromBias`), and a function past
//! [`OFFSET_ARMS_PER_FUNCTION`] arms is refused as without them. A sample or an alpha gather of a
//! function lowered for a texture held as its planes counts its arms twice: an `RGB10A8_2P_XR10`
//! texture's alpha plane takes the access again with its operands, a switch of its own.
//! Both operands are signed `int` vectors, as Metal's are (the builder admits no other: SPIRV-Cross
//! would pass an unsigned one to MSL, which rejects it). A cube takes no offset in Metal or SPIR-V:
//! a nonzero one there is `NotRepresentable(TexelOffset)`.
//!
//! **Bicubic filtering**. A sample through a constexpr sampler with Metal's bicubic filter is
//! [`SampleOp::Bicubic`]: Metal's measured filter emulated by fetches of the base level
//! ([`bicubic`]), whose treatment of the bound format is the texture slot's
//! `PushField::BicubicTexels`, or an argument buffer's texture's by the format its resource ID
//! names; a gather through one is an ordinary gather.
//!
//! **The device's sampler**. Every other sample, gather and comparison of a format the device
//! samples is the device's own (`VkProperty::DeviceSampling`, recorded as
//! `PrecisionNote::DeviceSampling`); the module requires the property. A cube's direction reaches
//! it as given: the device selects the face, a tie's and a zero, subnormal or huge direction's
//! included. Every footprint Metal's rule decides in the shader (the emulated filters the device
//! has no form for) reads Metal's position ([`position`]): the coordinate wrapped into one period
//! first on a repeating or mirrored axis, then scaled with ties away from zero. Metal reads a
//! cube's coordinate as a direction through a pixel sampler too, so a cube's pixel sampler is a
//! normalized one here.
//!
//! Not lowered yet: the binding-array rule, and the bicubic forms [`bicubic`] refuses.

pub mod bicubic;
mod border;
mod chroma;
mod constexpr;
mod emit;
pub mod extended;
pub mod level;
pub mod linear;
mod planes;
pub mod position;
mod query;
pub mod routine;
mod select;
mod shared;
pub(crate) mod xr_srgb;

pub use constexpr::{constexpr_desc, state_of, state_words};
pub use emit::{hoisted_gradients, sampling_value};
pub(crate) use emit::{sampler_array, sampler_word};
pub(crate) use select::argument_form;
pub use select::{select_heap_sampling, select_sampling};
pub(crate) use shared::{shared_value, Candidates};

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::air::abi::{AbiInt, ParamBinding, ParamRole};
use crate::air::intrinsics::{AirIntrinsic, SamplerOp};
use crate::air::ir::{Callee, Inst, InstId, InstKind, ValueId};
use crate::device::requirements::VkFeature;
use crate::error::{
    invariant, Capability, Error, Feature, IdentityCause, LowerFamily, Unsupported,
};
use crate::lower::emit::EmitCx;
use crate::lower::select::{FamilyPlans, Plan, SelectCx};
use crate::lower::strategy::FamilyStrategy;
use crate::lower::texture::{ImageDecl, TexelClass, TexelConv, TexelForm};
use crate::memory::handles::SAMPLER_FIELD_WORDS;
use crate::metal::sampler::SamplerUse;
use crate::pipeline::interface::SamplerSlot;
use crate::pipeline::lower_inputs::StorageImageClass;
use crate::pipeline::sym::{
    CombinedSampler, HandleClass, ResourceKind, ResourceSlot, SamplerRef, SlotRef,
};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, GlobalId, Value as SValue};
use crate::spirv::ir::{Dim, ExecMode, ImageUsage, StorageClass, Type as SType};

fn refuse() -> Error {
    Unsupported::not_implemented(Feature::Lowering(LowerFamily::Sampler)).into()
}

/// The sampler strategies of the family's own instructions.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SamplerStrategy {
    /// `air.get_read_sampler`: no value.
    ReadSampler,
}

impl FamilyStrategy for SamplerStrategy {
    fn name(&self, _: &FamilyPlans) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            SamplerStrategy::ReadSampler => "sampler.read_sampler",
        })
    }

    fn words(&self) -> u32 {
        match self {
            SamplerStrategy::ReadSampler => 0,
        }
    }

    /// The read sampler has no value.
    fn yields_value(&self) -> bool {
        match self {
            SamplerStrategy::ReadSampler => false,
        }
    }
}

/// One combined image-sampler binding of the function, before its texture's numeric type is
/// final: the texture slot index, the sampler, and whether it samples with comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BindingKey {
    pub texture: u32,
    pub sampler: SamplerRef,
    pub compare: bool,
}

/// One separate heap sampler use: heap group `group` sampled through `sampler`, with comparison or
/// without. Its binding is final once the group's numeric type is ([`finish`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeapKey {
    pub group: u32,
    pub sampler: SamplerRef,
    pub compare: bool,
}

/// One use of an argument buffer's sampler: heap group `group` sampled through a heap sampler
/// handle, with comparison or without. Its sampler array is final once the group's numeric type
/// is ([`finish`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeapSamplerKey {
    pub group: u32,
    pub compare: bool,
}

/// One use of an argument buffer's sampler on a texture slot: slot `texture` sampled through a heap
/// sampler handle, with comparison or without. Its image and its sampler array are final once the
/// slot's numeric type is ([`finish`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotSamplerKey {
    pub texture: u32,
    pub compare: bool,
}

/// One use of a constexpr sampler array: heap group `group` sampled, with comparison or without,
/// through the element of array `array` ([`SamplerPlan::arrays`]) a sampler handle chooses. Its
/// binding is final once the group's numeric type is ([`finish`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeapArrayKey {
    pub group: u32,
    pub compare: bool,
    pub array: u32,
}

/// The constexpr samplers a sampler handle chooses among in one heap sampling: element `i` is the
/// candidate of handle `first + i` (`memory::handles::CONSTEXPR_SAMPLER_BASE` plus the entry's
/// ordinal), every handle of `first..first + samplers.len()` one candidate's.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConstexprArray {
    pub first: u32,
    /// Each element's canonical state words (`SamplerRef::Constexpr`).
    pub samplers: Vec<[u64; 2]>,
}

/// The SPIR-V words of one element of a constexpr sampler array's word selection: its comparison,
/// its select, and their constants.
const TABLE_ELEMENT_WORDS: u32 = 5 + 6 + 2 * 4;

/// The SPIR-V words of one reading of a constexpr sampler array's element index
/// (`emit::array_element`): the handle less the first candidate's, its range test, and the select
/// of a valid index.
pub(crate) const ELEMENT_WORDS: u32 = 5 + 5 + 6;

/// The SPIR-V words a sampling through a constexpr sampler array adds to a heap element's: the
/// element index read for the sampler and again for the result, their constants (the first
/// handle, the length, zero), the access chain and the sampler's load, and the select of the
/// result or zero (a handle outside the array is the switch's null arm) with its constant.
pub(crate) const ARRAY_WORDS: u32 = 2 * ELEMENT_WORDS + 3 * 4 + 5 + 4 + 6 + 4;

/// The SPIR-V words the identity domains' selection of a constexpr sampler array's element adds
/// for each candidate (`emit::identity_element`): its pushed index's read, and its comparison and
/// select with their constants.
pub(crate) const IDENTITY_ELEMENT_WORDS: u32 = 12 + TABLE_ELEMENT_WORDS;

/// The sampled image a sampling operation reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// A combined image-sampler binding.
    Combined(BindingKey),
    /// Texture slot `key.texture`'s image, through element `sampler` (a heap sampler handle's
    /// value) of the sampler array of `key`'s use.
    SlotSampler {
        key: SlotSamplerKey,
        sampler: ValueId,
    },
    /// Element `handle` (a heap handle's value) of the heap array of `key.group`, through the
    /// separate heap sampler of `key`.
    Heap { handle: ValueId, key: HeapKey },
    /// Element `handle` of the heap array of `key.group`, through element `sampler` (a heap
    /// sampler handle's value) of the sampler array of `key`'s use.
    HeapSampler {
        handle: ValueId,
        sampler: ValueId,
        key: HeapSamplerKey,
    },
    /// Element `handle` of the heap array of `key.group`, through element `sampler - first` (a
    /// constexpr sampler handle's value, [`ConstexprArray::first`]) of the constexpr sampler array
    /// of `key`, whose elements are the candidates' samplers. A handle outside the array reads
    /// zero, as a switch over the candidates' null arm does.
    HeapArray {
        handle: ValueId,
        sampler: ValueId,
        key: HeapArrayKey,
        /// Under the identity domains the candidates whose pushed indices the element's selection
        /// reads one by one (`emit::identity_element`); 0 outside them.
        pushed: u32,
    },
}

impl Source {
    /// The heap group and handle of an argument buffer's texture; `None` for a texture slot.
    pub(super) fn heap_element(&self) -> Option<(u32, ValueId)> {
        match *self {
            Source::Combined(_) | Source::SlotSampler { .. } => None,
            Source::Heap { handle, key } => Some((key.group, handle)),
            Source::HeapSampler { handle, key, .. } => Some((key.group, handle)),
            Source::HeapArray { handle, key, .. } => Some((key.group, handle)),
        }
    }
}

/// How a fragment's nonzero bias reaches the level. Metal shifts the level by its own reading of
/// the bias `b`, `B = clamp(floor(half(b) · 64) / 64, -32, 31.984375)` (`emit::metal_bias`; an
/// Apple M4, every quad of five samplers alike), the whole of it: Vulkan clamps the `Bias` operand,
/// with the sampler's own `mipLodBias`, into `±maxSamplerLodBias` (2 to 16 on the committed
/// profiles), where Metal does not (an Apple M3 Max magnifies with a bias of -17.5, -100, and -1000
/// at a level of 17 before it, authored case `a2_fragment_bias_clamp`). Through an isotropic
/// sampler Metal's level is the derivatives' level plus `B`: within the limit the `Bias` operand
/// `B`; past it only explicit gradients reach the level, the coordinate's derivatives scaled by
/// `2^B` (`bias_gradients`). Through an anisotropic sampler `B` shifts only the footprint's minor
/// axis: Metal's level is `max(log2 minor + B, log2 major - log2 maxAnisotropy)`, which neither the
/// `Bias` operand nor `2^B` derivatives give, but the axis gradients do (`emit::axis_gradients`).
/// Every route but `Metal`'s takes `B` from the module and the device's level arithmetic,
/// `PrecisionNote::GradFromBias` where gradients carry it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BiasReach {
    /// A sampler without a bias of its own: the `Bias` operand as given, which the device's
    /// sampler reads its own way, and stops at its limit where the run states a bias past it
    /// (`PrecisionNote::CappedLodBias`).
    Metal,
    /// No bias, or a constant whose `B`, with the sampler's bias, is within the limit, through an
    /// isotropic constexpr sampler: the `Bias` operand `B` alone.
    Within,
    /// A constant whose `B`, with a constexpr sampler's bias, is past the limit, through a sampler
    /// without a bias of its own or an isotropic constexpr one: the derivatives scaled by `2^B`
    /// alone.
    Beyond,
    /// Through an anisotropic constexpr sampler of a 2D plane: the axis gradients alone.
    Axes,
    /// Decided per invocation: the `Bias` operand `B` where `|B + sampler| <= maxSamplerLodBias`,
    /// and the derivatives scaled by `2^B` past the limit (both from the sample's own position, so
    /// the implicit sample and the derivatives stay in the fragment's uniform control flow). A
    /// dynamic bias through a constexpr sampler with a bias of its own.
    Either {
        /// The profile's `maxSamplerLodBias` (`f32` bits).
        max_bias_bits: u32,
        /// The sampler's own bias (`f32` bits): the constexpr sampler's `mipLodBias`.
        sampler_bias_bits: u32,
    },
}

/// How a sample chooses its level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lod {
    /// The fragment's implicit derivatives, shifted by a nonzero bias that reaches `reach`.
    Implicit {
        bias: Option<ValueId>,
        reach: BiasReach,
    },
    /// An explicit level; `None` is level 0.
    Level(Option<ValueId>),
    /// Outside a fragment function, a sample without a level or gradients reads Metal's default
    /// level 0, shifted by its whole bias and clamped from below by its `min_lod_clamp`: the
    /// explicit level `max(bias, min)`.
    Base {
        bias: Option<ValueId>,
        min: Option<ValueId>,
    },
    /// Explicit gradients `(dPdx, dPdy)`.
    Grad(ValueId, ValueId),
    /// Explicit gradients `(dPdx, dPdy)` of a cube direction, sampled with Metal's footprint
    /// in the form [`CubeFootprint`] names: emission gives the device gradients from which its cube
    /// derivative rule reads it (`emit::cube_footprint`), and the module records
    /// `PrecisionNote::CubeGradientFootprint`.
    CubeGrad(ValueId, ValueId, CubeFootprint),
    /// The fragment's implicit derivatives of the coordinate, hoisted before a switch-at-use by
    /// the enclosing [`Hoist`]: an explicit-gradient sample.
    Hoisted,
}

/// The footprint a cube's explicit gradients take, Metal's under macOS 27 (the oracle, the Apple
/// M3 Max), in the form Vulkan's cube derivative rule reads (`emit::cube_footprint`): the
/// device's reading of it is its own (`PrecisionNote::CubeGradientFootprint`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CubeFootprint {
    /// Metal's isotropic footprint, through an isotropic constexpr sampler: the Metal length of
    /// each gradient's two tangent components, on one tangent.
    Length,
    /// Metal's anisotropic face gradients through an anisotropic constexpr sampler: each gradient
    /// without its normal component, mirrored on the faces Metal mirrors, for Vulkan's rule.
    Face,
    /// A runtime or argument buffer's sampler's, by its word: [`Face`] where the word states
    /// `SamplerWord::ANISOTROPIC`, else [`Length`] (`emit::word_footprint`).
    ///
    /// [`Face`]: CubeFootprint::Face
    /// [`Length`]: CubeFootprint::Length
    Word,
}

/// For an implicit-LOD sample through a multi-candidate texture or sampler: the coordinate's
/// derivatives, taken before the switch-at-use in the sample's own position, scaled by `2^bias`
/// with the whole bias, as Metal applies it (`bias_gradients`; a constexpr arm's sampler adds its
/// own `mipLodBias`), are the gradients of every arm's sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hoist {
    /// The plane coordinate: `lanes` floats.
    pub coord: ValueId,
    pub lanes: u8,
    /// A nonzero bias.
    pub bias: Option<ValueId>,
}

/// The estimated words of `bias_gradients` with the two derivatives it scales: the derivatives, the
/// largest magnitude, its exponent, the two normalizations, the clamped exponent sum, `Exp2`, and
/// the two products, with their constants.
pub const BIAS_GRADIENT_WORDS: u32 = 120;

/// The estimated words of `emit::metal_bias`: the clamp into `±64`, the bits' rounding to a
/// `half`'s precision, the small-magnitude select, the floor at `1/64` and the clamp into Metal's
/// range, and the NaN select, with their constants.
pub const METAL_BIAS_WORDS: u32 = 110;

/// The estimated words of `emit::axis_gradients` beyond the derivatives: the level-0 size, the two
/// texel-space lengths, the minor axis's scale, its floor at a sixteenth of the major (the lift and
/// the perpendicular) and the major axis's raise, and the selects that place them.
pub const AXIS_GRADIENT_WORDS: u32 = 250;

/// The estimated words a switch-at-use that emulates once adds besides its arms (SEMANTICS 1012,
/// `sampler::shared_value`): per dispatch (the facts, the taps' reads, a linear sample's device
/// sample) its selection, default arm, and merge, the facts' null values, and the selection of the
/// switch's null value.
pub const SHARED_WORDS: u32 = 160;

/// Metal's texel offset range, inclusive: "This integer value must be in the range -8 to +7"
/// (MSL 4.1 §6.13, for `sample`, `sample_compare`, `gather`, and `gather_compare`). Every Vulkan
/// device's offset and gather-offset ranges must contain it (the spec's required limits), and
/// selection checks that the profile's do.
pub const METAL_TEXEL_OFFSET: (i32, i32) = (-8, 7);

/// The bits of an offset component Metal reads: the low four, as a two's-complement value.
pub const METAL_TEXEL_OFFSET_BITS: u32 = 4;

/// The texel offset Metal applies for offset component `x`: the two's-complement value of its
/// low [`METAL_TEXEL_OFFSET_BITS`] bits, always in [`METAL_TEXEL_OFFSET`] and the identity there.
/// An Apple M3 Max applies exactly this to every dynamic `sample` and `gather` offset of authored
/// case `a2_dynamic_texel_offset` (8 as -8, -9 as 7, 16 as 0, `i32::MAX` as -1, 128 of 128 words),
/// where the clamp answered 7 for 8.
pub fn metal_offset(x: i32) -> i32 {
    let unused = 32 - METAL_TEXEL_OFFSET_BITS;
    x.wrapping_shl(unused).wrapping_shr(unused)
}

/// A texel offset.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Offset {
    /// A constant within the device's range (`ConstOffset`).
    Const(Vec<i32>),
    /// A dynamic offset, read as [`metal_offset`] reads it: the `Offset` operand of a gather
    /// (`ImageGatherExtended`) or a sample (also `maintenance8`), or where the profile lacks that
    /// operand's features its [`OffsetArms`]; a pixel fetch adds the value to the texel
    /// coordinate.
    Dynamic(ValueId, Option<OffsetArms>),
    /// A dynamic offset of a sample handed its texel's centre through a constexpr pixel sampler
    /// ([`PixelPosition::Texel`]), read as [`metal_offset`] reads it and added to that centre, with
    /// no image operand and so on any profile. It reads the texel the `Offset` operand reads:
    /// Vulkan adds the operand to the texel the coordinate selects and applies the address mode to
    /// the sum, and the moved centre, half a texel from every edge, selects that sum itself, inside
    /// the texture or outside it, under the same address mode and border. The sum is exact in `f32`
    /// wherever a texel can be, below `2^22`. Such a sampler has no mip filter and one filter for
    /// minification and magnification, so derivatives of the moved coordinate select nothing.
    Centred(ValueId),
}

/// A dynamic texel offset on a profile without the `Offset` operand's features: the access is a
/// switch over the values Metal reads on the offset's dynamic lanes, each arm the access with that
/// value as `ConstOffset` (`spirv::builder::ops::image::ArmedOffset`), which reads the texels the
/// `Offset` operand of the value reads. A lane the IR states as a constant takes its constant in
/// every arm, so an offset of one dynamic lane has 16 arms and one of two 256.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OffsetArms {
    /// Each plane lane's offset as Metal reads it ([`metal_offset`]) where the IR states it
    /// constant, else `None`.
    pub lanes: Vec<Option<i32>>,
}

impl OffsetArms {
    /// The number of arms: 16 to the power of the dynamic lanes.
    pub fn arms(&self) -> u32 {
        self.lanes
            .iter()
            .filter(|l| l.is_none())
            .fold(1u32, |n, _| n.saturating_mul(OFFSET_ARM_VALUES))
    }
}

/// The values one dynamic offset lane takes, Metal's range [`METAL_TEXEL_OFFSET`].
pub const OFFSET_ARM_VALUES: u32 = 1 << METAL_TEXEL_OFFSET_BITS;

/// The most arms of armed offsets ([`OffsetArms`]) one function's accesses take together: two
/// accesses of two dynamic lanes, or 32 of one; past it the access is refused as without the arms.
/// A driver's pipeline making grows faster than the arms: ANV
/// (Mesa 26.2.4, Iris Xe) made a kernel of 512 arms in 0.63 s (0.02 s with the `Offset` operand),
/// of 1056 in 3.2 s and of 1536 in 5.9 s, past the 5-s making ceiling.
pub const OFFSET_ARMS_PER_FUNCTION: u32 = 512;

/// The estimated words of one arm of an armed offset: its case literal and label, its sampled
/// image, the access with its `ConstOffset`, its branch, and its merge operands.
pub const OFFSET_ARM_WORDS: u32 = 24;

/// The level, in sixty-fourths, a clamped LOD query outside a fragment function answers before
/// the texture's last level bounds it ([`SampleOp::QueryLevel`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MinLevel {
    /// A constexpr sampler's, known when the function is compiled.
    Const(u32),
    /// The runtime sampler of slot `n`'s: 0 where the word of its pushed resource ID states no mip
    /// filter, else the whole level a nearest mip filter reads at its `lodMinClamp` (`SamplerWord::LEVEL_MIN`):
    /// Metal's answer under a nearest mip filter and none, and under a linear one where the clamp
    /// is a whole level or past the texture's last level. MSL leaves the query undefined outside a
    /// fragment function (MSL 6.13).
    Slot(u32),
}

/// The sampling operation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SampleOp {
    /// `OpImageSample*`: with a comparison reference (`dref`), a `MinLod` clamp, and an offset.
    Sample {
        lod: Lod,
        dref: Option<ValueId>,
        min_lod: Option<ValueId>,
        offset: Option<Offset>,
    },
    /// `OpImageGather` of `component` (0 for a depth gather), or `OpImageDrefGather` with a
    /// comparison reference (`dref`).
    Gather {
        component: u32,
        dref: Option<ValueId>,
        offset: Option<Offset>,
    },
    /// `OpImageQueryLod`: the clamped (`x`) or unclamped (`y`) level, tied to its quad where
    /// nothing in its own block uses it ([`query`]).
    Lod { clamped: bool, tied: bool },
    /// Metal's `calculate_clamped_lod` or `calculate_unclamped_lod` outside a fragment function,
    /// measured on the M3 Max and an M4: the level of detail is 0, so the unclamped level (`min`
    /// `None`) is 0, and the clamped one is the sampler's `metal::sampler::query_min_level` bounded
    /// by the texture's last level (`OpImageQueryLevels` less 1).
    QueryLevel { min: Option<MinLevel> },
    /// A sample through a nearest, clamp-to-edge constexpr pixel sampler: the exact texel
    /// `OpImageFetch(clamp(floor(coord) + offset, 0, size - 1))` of the base level, whose offset
    /// may be dynamic.
    PixelFetch { offset: Option<Offset> },
    /// A sample through a constexpr sampler with Metal's bicubic filter, emulated by fetches of
    /// the base level.
    Bicubic(bicubic::Bicubic),
}

/// Whether the coordinate is in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pixel {
    /// Normalized.
    None,
    /// A constexpr pixel-coordinate sampler: always in pixels.
    Always,
    /// A runtime sampler in slot `n`: in pixels where its `SamplerState` specialization's word
    /// states pixel coordinates.
    Spec(u32),
    /// An argument buffer's sampler of heap handle `handle`, the index of its sampler table
    /// entry: in pixels where the entry's word states pixel coordinates.
    Heap(ValueId),
}

/// What the device's sampler is handed of a pixel coordinate `x` (where [`Sampling::pixel`] says it
/// is one), over the texture's level-0 size `N` to a normalized sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelPosition {
    /// `x / N`: the device reads its texels and weights from the quotient in its own arithmetic
    /// (`PrecisionNote::PixelSamplerScaling`, `PrecisionNote::ArgumentPixelSamplerScaling`). A
    /// linear filter's sample, a gather, and a level query.
    Scaled,
    /// `(floor(x) + 0.5) / N`, the centre of the texel Metal's nearest filter reads at `x`: a
    /// sample through a sampler that filters nearest (or of an integer texture, which every filter
    /// reads nearest), whose device reads exactly that texel, plus any offset, under its own
    /// address mode and border.
    Texel,
    /// A runtime sampler slot's sample: [`Texel`](Self::Texel) where the slot's word states a
    /// nearest pixel sampler of one isotropic level (`SamplerWord::nearest_pixel`),
    /// [`Scaled`](Self::Scaled) where it states another pixel sampler.
    TexelBySpec,
    /// An argument buffer's sampler's sample: [`Texel`](Self::Texel) where the table entry's word
    /// states a nearest pixel sampler of one isotropic level (`SamplerWord::nearest_pixel`),
    /// [`Scaled`](Self::Scaled) where it states another pixel sampler.
    TexelByWord,
}

/// A sampling operation on a combined image sampler, or on a heap element through a heap sampler.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Sampling {
    pub source: Source,
    /// The handle may name a padded plane (`LoweringInputs::padded_handles`), whose texels are
    /// these: the site then takes its routine's value (`extended::padded_sample`).
    pub padded: Option<routine::PlaneTaps>,
    pub op: SampleOp,
    /// The plane coordinate: `lanes` floats.
    pub coord: ValueId,
    pub lanes: u8,
    /// The array layer (an integer).
    pub layer: Option<ValueId>,
    /// The held texel (`None` for an LOD query).
    pub texel: Option<TexelForm>,
    /// The texture is a depth texture (its sample reads one component).
    pub depth: bool,
    /// The lowered type of the result (`{T, i8}` or the LOD query's `float`).
    pub result: DemoteTy,
    pub pixel: Pixel,
    /// What the device is handed of the coordinate where it is in pixels.
    pub position: PixelPosition,
    /// It reads a cube by a direction, handed to the device as given: its face is the device's.
    pub cube: bool,
    /// The function maps the border the sampler may read past the edge of its extended-range texture
    /// (`border`), by a second value of the site.
    pub border: bool,
    /// A fragment function's depth comparison whose reference the pipeline's private
    /// `fragmentDepthCompareClampMask` clamps (`LoweringInputs::depth_compare_clamp_mask`): the
    /// reference is clamped to `[0, 1]`, a NaN taken as 0, before every comparison
    /// ([`emit::reference`]).
    pub clamp_reference: bool,
    /// What a fragment's sampling with a level from its derivatives does where its texture may
    /// differ between the pixels of a quad.
    pub mixed: Mixed,
}

/// A fragment's sampling whose level comes from the derivatives of its coordinate and whose texture
/// or sampler may differ between the pixels of a quad. Vulkan leaves one image instruction's level
/// undefined there without `quadDivergentImplicitLod` (a Radeon RX 7900 XTX samples level 6 for 2),
/// where Metal samples each pixel's own texture at the level its coordinate and the texture's size
/// make.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Mixed {
    /// One texture over the quad, or a sampling that takes no level from derivatives.
    #[default]
    No,
    /// An LOD query: the query of each pixel's texture, the pixel's own taken (`emit`'s
    /// `quad_query`).
    Levels,
    /// An implicit-level sample: the derivatives of its own coordinate, taken in the call's own
    /// position and scaled by its bias, as gradients ([`Lod::Hoisted`]).
    Slopes(Hoist),
}

impl Sampling {
    /// Whether the result's texel is of `half`s.
    pub(crate) fn half(&self) -> bool {
        self.texel.is_some_and(TexelForm::is_half)
    }

    /// The shape the arms of a switch-at-use share where it emulates once (SEMANTICS 1012,
    /// `sampler::shared_value`): this sampling with its texture slot and sampler taken out, where
    /// it is an emulation on a combined binding: a bicubic sample of a texture held as one image.
    /// Arms of one shape differ only in the binding they read: each emulation states its sampler's
    /// addressing in its own fields.
    pub(crate) fn shared_shape(&self) -> Option<Sampling> {
        let Source::Combined(key) = self.source else {
            return None;
        };
        let mut k = self.clone();
        k.source = Source::Combined(BindingKey {
            texture: 0,
            sampler: SamplerRef::Slot(0),
            ..key
        });
        let SampleOp::Bicubic(b) = &mut k.op else {
            return None;
        };
        if b.planes {
            return None;
        }
        b.texture = crate::lower::texture::chroma::Bound::Slot(0);
        Some(k)
    }

    /// The estimated words each arm of a switch-at-use that emulates once adds (SEMANTICS 1012):
    /// per dispatch its case, label, branch, and merge operands, and its binding's load, and in it
    /// the reads of the candidate's own image: the facts' size query and the bicubic filter's tap
    /// fetches. [`Sampling::words`] counts the emulation once.
    pub(crate) fn shared_arm_words(&self) -> u32 {
        // A dispatch's arm: its case, label, branch, and merge operands, the binding's loads,
        // `OpSampledImage` of a separate binding, and `OpImage`.
        const ARM: u32 = 48;
        // A read in an arm: the fetch or access with its operands, and its merge operands.
        const READ: u32 = 16;
        let facts = ARM + 3 * READ;
        let SampleOp::Bicubic(b) = &self.op else {
            return facts;
        };
        // A 1D texture's one row of two taps, else each row of four and the half sum's row its
        // loop reads.
        let (rows, taps) = if b.address.len() == 1 { (2, 2) } else { (5, 4) };
        facts + rows * (ARM + taps * READ)
    }

    /// The census name; a heap element's names its operation, and one through an argument buffer's
    /// sampler its operation too.
    pub fn name(&self) -> &'static str {
        let compares = matches!(self.op, SampleOp::Gather { dref: Some(_), .. });
        if let Source::HeapSampler { .. } | Source::SlotSampler { .. } = self.source {
            return match &self.op {
                SampleOp::Sample { .. } => "sampler.argument_sampler.sample",
                SampleOp::PixelFetch { .. } => "sampler.argument_sampler.pixel_fetch",
                SampleOp::Bicubic(_) => "sampler.argument_sampler.bicubic",
                SampleOp::Gather { .. } => "sampler.argument_sampler.gather",
                SampleOp::Lod { .. } => "sampler.argument_sampler.query_lod",
                SampleOp::QueryLevel { .. } => "sampler.argument_sampler.query_level",
            };
        }
        if let Source::HeapArray { .. } = self.source {
            return match &self.op {
                SampleOp::Sample { .. } => "sampler.sampler_array.sample",
                SampleOp::PixelFetch { .. } => "sampler.sampler_array.pixel_fetch",
                SampleOp::Bicubic(_) => "sampler.sampler_array.bicubic",
                SampleOp::Gather { .. } => "sampler.sampler_array.gather",
                SampleOp::Lod { .. } => "sampler.sampler_array.query_lod",
                SampleOp::QueryLevel { .. } => "sampler.sampler_array.query_level",
            };
        }
        if let Source::Heap { .. } = self.source {
            return match &self.op {
                SampleOp::Sample { .. } => "sampler.heap.sample",
                SampleOp::PixelFetch { .. } => "sampler.heap.pixel_fetch",
                SampleOp::Bicubic(_) => "sampler.heap.bicubic",
                SampleOp::Gather { .. } => "sampler.heap.gather",
                SampleOp::Lod { .. } => "sampler.heap.query_lod",
                SampleOp::QueryLevel { .. } => "sampler.heap.query_level",
            };
        }
        // A constexpr pixel sampler's nearest sample at its texel's centre.
        if let (SampleOp::Sample { .. }, Pixel::Always, PixelPosition::Texel) =
            (&self.op, self.pixel, self.position)
        {
            return "sampler.pixel_texel";
        }
        match &self.op {
            SampleOp::Sample {
                lod:
                    Lod::Implicit {
                        reach: BiasReach::Within | BiasReach::Metal,
                        ..
                    },
                ..
            } => "sampler.sample_implicit",
            // The `Bias` operand within the limit, the scaled derivatives past it, the axis
            // gradients through an anisotropic word.
            SampleOp::Sample {
                lod:
                    Lod::Implicit {
                        reach: BiasReach::Either { .. },
                        ..
                    },
                ..
            } => "sampler.sample_implicit.bias_gradients",
            SampleOp::Sample {
                lod:
                    Lod::Implicit {
                        reach: BiasReach::Beyond | BiasReach::Axes,
                        ..
                    },
                ..
            } => "sampler.sample_bias_gradients",
            SampleOp::Sample {
                lod: Lod::Grad(..), ..
            } => "sampler.sample_grad",
            SampleOp::Sample {
                lod: Lod::CubeGrad(..),
                ..
            } => "sampler.sample_cube_grad",
            SampleOp::Sample {
                lod: Lod::Hoisted, ..
            } => "sampler.sample_hoisted_grad",
            SampleOp::Sample {
                lod: Lod::Base { .. },
                ..
            } => "sampler.sample_base_level",
            SampleOp::Sample { .. } => "sampler.sample",
            SampleOp::PixelFetch { .. } => "sampler.pixel_fetch",
            SampleOp::Bicubic(_) => "sampler.bicubic",
            SampleOp::Gather { .. } if compares => "sampler.gather_compare",
            SampleOp::Gather { .. } => "sampler.gather",
            SampleOp::Lod { .. } => "sampler.query_lod",
            SampleOp::QueryLevel { .. } => "sampler.query_level",
        }
    }

    /// The estimated words: the load, the coordinate, the operation, and the texel conversion, plus
    /// the pixel scaling, the reading of a dynamic `Offset` operand, a heap element's access chain,
    /// sampled image, and null select, a bias past the limit's derivatives,
    /// `bias_gradients`, and (for a dynamic bias) the test, the selection, and the second sample, a
    /// `half` texel's exact rounding outside the bicubic filter, an sRGB texel's raw decode, a cube
    /// gradient's footprint, a pixel coordinate's texel or block centre, the lanes Metal reads as
    /// constants, a cube direction's broken ties, and
    /// a raw heap sample's decode.
    pub fn words(&self) -> u32 {
        let (base, offset) = match &self.op {
            SampleOp::Sample {
                lod: Lod::Implicit { reach, .. },
                offset,
                ..
            } => (
                match reach {
                    BiasReach::Metal => 64,
                    BiasReach::Within => 64 + METAL_BIAS_WORDS,
                    BiasReach::Beyond => 64 + METAL_BIAS_WORDS + BIAS_GRADIENT_WORDS,
                    BiasReach::Axes => 64 + METAL_BIAS_WORDS + AXIS_GRADIENT_WORDS,
                    BiasReach::Either { .. } => 64 + METAL_BIAS_WORDS + BIAS_GRADIENT_WORDS + 96,
                },
                offset.as_ref(),
            ),
            // The major axis and, per gradient, its two counted components, their length, and
            // the gradient on one tangent; Metal's own gradients are handed as they are. A
            // footprint by the word computes both forms, the word's bit, and their selects.
            SampleOp::Sample {
                lod: Lod::CubeGrad(_, _, CubeFootprint::Word),
                offset,
                ..
            } => (64 + 200 + 200 + 48, offset.as_ref()),
            SampleOp::Sample {
                lod: Lod::CubeGrad(..),
                offset,
                ..
            } => (64 + 200, offset.as_ref()),
            SampleOp::Sample { offset, .. } => (64, offset.as_ref()),
            // The size query, the floor, the clamp, and the fetch.
            SampleOp::PixelFetch { offset } => (96, offset.as_ref()),
            SampleOp::Gather { offset, .. } => (56, offset.as_ref()),
            // Tied, a derivative, a magnitude, a sum and a minimum more.
            SampleOp::Lod { tied, .. } => (if *tied { 48 } else { 24 }, None),
            // The image, its level count, the subtraction, two conversions, the scale, and the
            // minimum.
            SampleOp::QueryLevel { .. } => (40, None),
            SampleOp::Bicubic(b) => (b.words(), None),
        };
        // The bitcast, the `OpBitFieldSExtract`, and its two constants; an armed offset's
        // selector and arms (each swizzled gather's own, `words`).
        let wrap = match offset {
            Some(Offset::Dynamic(_, None)) => 24,
            // Also the conversion and the addition.
            Some(Offset::Centred(_)) => 24 + 12,
            Some(Offset::Dynamic(_, Some(a))) => 24 + 16 + a.arms() * OFFSET_ARM_WORDS,
            _ => 0,
        };
        // Its own derivatives, scaled by its bias.
        let slopes = match self.mixed {
            Mixed::Slopes(hoist) => match hoist.bias {
                Some(_) => BIAS_GRADIENT_WORDS + METAL_BIAS_WORDS,
                None => 32,
            },
            Mixed::No | Mixed::Levels => 0,
        };
        // An argument buffer's sampler adds its entry's element, the access chain, and the load.
        let heap = match self.source {
            Source::Combined(_) => 0,
            Source::Heap { .. } => 32,
            Source::HeapArray { pushed, .. } => {
                32 + ARRAY_WORDS + pushed.saturating_mul(IDENTITY_ELEMENT_WORDS)
            }
            Source::HeapSampler { .. } | Source::SlotSampler { .. } => 56 + 2 * SAMPLER_FIELD_WORDS,
        };
        // A `half` texel's exact rounding; the bicubic routines round their `half` result
        // themselves.
        let half = match (&self.op, self.texel) {
            (SampleOp::Bicubic(_), _) | (_, None) => 0,
            (_, Some(f)) => f.read_words(),
        };
        // A pixel coordinate's texel centre: the floor, the shift, and their constants; by a
        // runtime slot's specialization or an argument buffer's word, also the test and the
        // selection.
        let centre = match (self.pixel, self.position) {
            (Pixel::None, _) | (_, PixelPosition::Scaled) => 0,
            (_, PixelPosition::Texel) => 24,
            (_, PixelPosition::TexelBySpec | PixelPosition::TexelByWord) => 24 + 32,
        };
        // An argument buffer's sampler reads its entry's word for each test of it: its pixel
        // coordinates and its nearest filters.
        let word = match self.pixel {
            Pixel::Heap(_) => {
                (1 + u32::from(self.position == PixelPosition::TexelByWord)) * SAMPLER_FIELD_WORDS
            }
            _ => 0,
        };
        // A `float` colour texture's decode of an extended-range texture's codes.
        let float = matches!(
            self.texel.map(|f| f.conv),
            Some(TexelConv::F16 | TexelConv::F32)
        );
        let coded = match &self.op {
            SampleOp::Sample { dref: None, .. }
            | SampleOp::PixelFetch { .. }
            | SampleOp::Gather { dref: None, .. }
                if float && !self.depth =>
            {
                crate::lower::texture::extended_unorm::ARM_WORDS
            }
            SampleOp::Bicubic(b) if float && !self.depth => b.coded_words(),
            _ => 0,
        };
        base + wrap
            + slopes
            + heap
            + coded
            + u32::from(self.border) * border::SITE_WORDS
            + match self.padded {
                Some(_) => routine::CALL_WORDS + extended::PADDED_SITE_WORDS,
                None => 0,
            }
            + half
            + centre
            + word
            + match (self.pixel, self.position) {
                (Pixel::None, _) => 0,
                _ => 48,
            }
    }
}

/// A runtime sampler slot the function samples with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RuntimeSlot {
    pub slot: SlotRef,
    /// It samples with depth comparison.
    pub compare: bool,
}

impl RuntimeSlot {
    /// The slot's interface entry.
    pub fn interface(&self) -> SamplerSlot {
        SamplerSlot {
            compare: self.compare,
        }
    }
}

/// The sampler family's part of the per-function plan (`select::FamilyPlans`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SamplerPlan {
    /// Every runtime sampler slot the function uses, by slot index.
    pub slots: BTreeMap<u32, RuntimeSlot>,
    /// The arms of the entry's armed offsets together ([`OffsetArms`]), at most
    /// [`OFFSET_ARMS_PER_FUNCTION`].
    pub offset_arms: u32,
    /// The level queries tied to their quad ([`query::tied`]), found at the first query.
    pub tied: Option<BTreeSet<InstId>>,
    /// Every combined binding the sampling operations read.
    pub combined: BTreeSet<BindingKey>,
    /// Every separate heap sampler use.
    pub heap: BTreeSet<HeapKey>,
    /// Every use of an argument buffer's sampler.
    pub heap_samplers: BTreeSet<HeapSamplerKey>,
    /// Every use of an argument buffer's sampler on a texture slot.
    pub slot_samplers: BTreeSet<SlotSamplerKey>,
    /// The constexpr sampler arrays heap samplings choose among, by [`HeapArrayKey::array`].
    pub arrays: Vec<ConstexprArray>,
    /// Every use of a constexpr sampler array.
    pub heap_arrays: BTreeSet<HeapArrayKey>,
    /// The runtime sampler slots merged with argument buffers' samplers
    /// (`access::handle::plan_sides`).
    pub merged_slots: BTreeSet<u32>,
    /// The constexpr samplers so merged, by their state words, each with a use whose pushed index
    /// is the sampler's, set by [`finish`].
    pub merged_constexprs: BTreeMap<[u64; 2], Option<CombinedSampler>>,
    /// The texture slots a bicubic sample reads, each with its `PushField::BicubicTexels` field.
    pub bicubic: BTreeSet<u32>,
    /// A bicubic sample reads an argument buffer's texture, whose treatment the module's table of
    /// the formats' holds ([`bicubic::treatments`]).
    pub bicubic_formats: bool,
    /// The bicubic routines the samples call, by dimension.
    pub bicubic_routines: BTreeSet<bicubic::routines::Routine>,
    /// The samples that filter a `BGR10_XR_sRGB` texture's decoded texels (`xr_srgb`), where the
    /// function has any, no more than `xr_srgb::MOST_SITES`, and its module stays under the stage
    /// bound with them (`pipeline::compile`'s stage bound).
    pub decoded_filter: Option<xr_srgb::DecodedFilter>,
    /// The function maps the border of an extended-range texture at some sample or gather
    /// (`border`), and reads the sampler array of another border colour there.
    pub borders: bool,
    /// The function may sample or gather a `float` colour texture, no cube, through a sampler it
    /// reaches through a handle (`StageInterface::handle_samplers`).
    pub handle_samplers: bool,
    /// A sample, gather or comparison goes to the device's sampler: the module requires
    /// `VkProperty::DeviceSampling` and records `PrecisionNote::DeviceSampling`.
    pub device_sampling: bool,
    /// The sampling routines the samples call, each shape once (`routine::note`): the census counts
    /// each one's words once.
    pub routines: Vec<routine::Shape>,
    /// The image and the sampler array's use each sampling of a texture slot reads, by the slot
    /// and whether it samples with comparison, set by [`finish`].
    pub slot_samplings: BTreeMap<(u32, bool), IdentitySampling>,
    /// The sampler array's use each sampling of a heap group reads, by the group and whether it
    /// samples with comparison, set by [`finish`].
    pub heap_uses: BTreeMap<(u32, bool), SamplerUse>,
}

impl SamplerPlan {
    /// The texture slots the function samples, each with what the sampling reads: the combined
    /// bindings', then the argument buffers' samplers', each in its keys' order, which is the
    /// order set 1's arrays are declared in.
    pub fn sampled_slots(&self) -> impl Iterator<Item = (u32, &IdentitySampling)> {
        let combined = self.combined.iter().map(|k| (k.texture, k.compare));
        let held = self.slot_samplers.iter().map(|k| (k.texture, k.compare));
        (combined.chain(held)).filter_map(|k| Some((k.0, self.slot_samplings.get(&k)?)))
    }
}

/// Under the identity domains, a texture slot sampled through a runtime sampler slot: the slot's
/// texture is the element of its class's set-1 array at the index its resource ID holds, as a
/// read's is (`texture::identity_class`), and the sampler the element of the set-1 sampler array
/// of its use at the index the sampler's resource ID holds (`docs/RESOURCE-ID.md`), each taken
/// from its slot's push field: the use is plain, compare or integer, by the instruction and the
/// texture's numeric type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdentitySampling {
    /// The texture's image, sampled.
    pub image: ImageDecl,
    /// The set-1 class of [`IdentitySampling::image`].
    pub class: crate::pipeline::sym::ImageHandleClass,
    /// The sampler array's use.
    pub use_: SamplerUse,
}

impl IdentitySampling {
    /// The image facts emission reads of [`IdentitySampling::image`].
    pub fn combined(&self) -> CombinedImage {
        CombinedImage {
            plane: plane_of(self.image.dim),
            arrayed: self.image.arrayed,
            texel: self.image.texel,
        }
    }
}

/// The image facts emission reads for a combined binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CombinedImage {
    /// Plane size components (a cube's size has 2).
    pub plane: u8,
    pub arrayed: bool,
    pub texel: TexelClass,
}

/// The plane size components of an image of dimension `dim` (a cube's size has 2).
fn plane_of(dim: Dim) -> u8 {
    match dim {
        Dim::D1 | Dim::Buffer => 1,
        Dim::D2 | Dim::Cube | Dim::SubpassData | Dim::TileImageDataEXT => 2,
        Dim::D3 => 3,
    }
}

/// The sampler family's module-scope objects.
#[derive(Clone, Debug, Default)]
pub struct Declared {
    /// The 2D bicubic samples' routine, when the module has one.
    pub bicubic_plane: Option<bicubic::routines::Plane>,
    /// The 1D bicubic samples' routine, when the module has one.
    pub bicubic_line: Option<bicubic::routines::Line>,
    /// The formats' treatments under the bicubic filter, when a sample of an argument buffer's
    /// texture reads them ([`bicubic::treatments`]).
    pub treatments: Option<crate::spirv::ids::GlobalId>,
    /// The set-1 sampler array of each use.
    pub arrays: BTreeMap<SamplerUse, GlobalId>,
}

/// Complete the sampler family's plan: each sampling's image (from the texture slot's final shape
/// and numeric type) and each heap sampler's use (from the heap group's final numeric type), read
/// through the set-1 sampler arrays ([`IdentitySampling`]), the constexpr feature checks, and the
/// push fields the samplers read.
pub fn finish(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    xr_srgb::note(&mut cx.precision, &mut cx.families.sampler.decoded_filter);
    let mut slot_samplings = BTreeMap::new();
    for key in &cx.families.sampler.combined {
        let sampling = slot_sampling(&cx.families, key.texture, key.compare)?;
        if let SamplerRef::Constexpr(words) = key.sampler {
            let use_ = sampling.use_;
            constexpr_desc(words, use_, cx.profile)?;
            let c = CombinedSampler::new(key.sampler, use_.compare, use_.integer_texture);
            cx.push
                .insert(crate::pipeline::sym::PushField::ConstexprSampler(c));
        }
        slot_samplings.insert((key.texture, key.compare), sampling);
    }
    // The sampler's element of the set-1 array is read at an index of the invocation's own, as an
    // argument buffer's texture is.
    if !cx.families.sampler.slot_samplers.is_empty()
        && !cx.profile.fields().descriptors.non_uniform_sampled_image
    {
        return Err(Unsupported::needs(
            Feature::ArgumentBufferTextures,
            Capability::Feature(VkFeature::ShaderSampledImageArrayNonUniformIndexing),
        )
        .into());
    }
    // The uses the function makes of the argument buffers' samplers.
    let mut held = BTreeSet::new();
    for key in &cx.families.sampler.slot_samplers {
        let sampling = slot_sampling(&cx.families, key.texture, key.compare)?;
        slot_samplings.insert((key.texture, key.compare), sampling);
        held.insert(sampling.use_);
    }
    let mut heap_uses = BTreeMap::new();
    for key in &cx.families.sampler.heap {
        let use_ = heap_use(&cx.families, key.group, key.compare)?;
        // A runtime heap sampler is the sampler bound at its slot, which the consumer writes for
        // this use.
        if let SamplerRef::Constexpr(words) = key.sampler {
            constexpr_desc(words, use_, cx.profile)?;
        }
        // The sampler is the element of the set-1 sampler array of its use that a texture slot's
        // sampling reads ([`IdentitySampling`]): no binding of its own, a constexpr sampler's
        // index pushed.
        if let SamplerRef::Constexpr(_) = key.sampler {
            let c = CombinedSampler::new(key.sampler, use_.compare, use_.integer_texture);
            cx.push
                .insert(crate::pipeline::sym::PushField::ConstexprSampler(c));
        }
        heap_uses.insert((key.group, key.compare), use_);
    }
    for key in &cx.families.sampler.heap_arrays {
        let use_ = heap_use(&cx.families, key.group, key.compare)?;
        let array = usize::try_from(key.array)
            .ok()
            .and_then(|a| cx.families.sampler.arrays.get(a))
            .ok_or_else(|| invariant("a constexpr sampler array out of range"))?;
        for words in &array.samplers {
            constexpr_desc(*words, use_, cx.profile)?;
        }
        // No binding: each candidate is the set-1 sampler array's element at its pushed index, as a
        // constexpr sampler beside a heap image is.
        for &words in &array.samplers {
            let c = CombinedSampler::new(
                SamplerRef::Constexpr(words),
                key.compare,
                use_.integer_texture,
            );
            cx.push
                .insert(crate::pipeline::sym::PushField::ConstexprSampler(c));
        }
        heap_uses.insert((key.group, key.compare), use_);
    }
    // An argument buffer's sampler reads the set-1 sampler array of its use: its image's heap array
    // needs the same descriptor-indexing features (runtime array, partially bound,
    // `shaderSampledImageArrayNonUniformIndexing`, which covers arrays of samplers, and
    // `descriptorBindingSampledImageUpdateAfterBind`, which covers `SAMPLER` bindings), which the
    // group's declaration already required. Set 1 is counted by link.
    for key in &cx.families.sampler.heap_samplers {
        let use_ = heap_use(&cx.families, key.group, key.compare)?;
        heap_uses.insert((key.group, key.compare), use_);
        held.insert(use_);
    }
    // A slot's sampler or a constexpr one merged with an argument buffer's is read through the
    // sampler arrays of every use the function makes of one: each holds a constexpr sampler at the
    // one index pushed for it.
    if held.is_empty() {
        held.insert(SamplerUse::new(false, false));
    }
    let compare = held.iter().any(|u| u.compare);
    let sampler = &mut cx.families.sampler;
    for index in &sampler.merged_slots {
        let r = (sampler.slots.get_mut(index))
            .ok_or_else(|| invariant("a merged sampler slot is not planned"))?;
        r.compare |= compare;
    }
    for (words, pushed) in &mut sampler.merged_constexprs {
        for use_ in &held {
            constexpr_desc(*words, *use_, cx.profile)?;
            let c = CombinedSampler::new(
                SamplerRef::Constexpr(*words),
                use_.compare,
                use_.integer_texture,
            );
            cx.push
                .insert(crate::pipeline::sym::PushField::ConstexprSampler(c));
            pushed.get_or_insert(c);
        }
    }
    // The bound format's treatment under the bicubic filter: a push field the consumer writes from
    // the bound texture, as for any slot's push field.
    for index in &cx.families.sampler.bicubic {
        let s = cx
            .families
            .texture
            .slots
            .get(index)
            .ok_or_else(|| invariant("a bicubic sample of an unplanned texture slot"))?;
        cx.push
            .insert(crate::pipeline::sym::PushField::BicubicTexels(s.slot));
    }
    // A runtime sampler slot's resource ID is pushed, and the shader reads the sampler's word from
    // it (`emit::sampler_word`): the consumer makes the device's sampler of the descriptor, its
    // reduction included.
    for r in cx.families.sampler.slots.values() {
        cx.push
            .insert(crate::pipeline::sym::PushField::SlotGuestBase(r.slot));
    }
    cx.families.sampler.slot_samplings = slot_samplings;
    cx.families.sampler.heap_uses = heap_uses;
    Ok(())
}

/// The sampler array's use a sampling of heap group `group`, with comparison or without, reads:
/// from the group's final numeric type.
fn heap_use(families: &FamilyPlans, group: u32, compare: bool) -> Result<SamplerUse, Error> {
    let groups = &families.texture.heap;
    let h = (groups.get(&group).filter(|h| h.decl.is_some()))
        .ok_or_else(|| invariant("a sampling of an undeclared heap group"))?;
    let texel = h.texel.unwrap_or(TexelClass::Float);
    Ok(SamplerUse::new(compare, texel != TexelClass::Float))
}

/// The image and the sampler array's use a sampling of texture slot `texture`, with comparison or
/// without, reads: from the slot's final shape and numeric type.
fn slot_sampling(
    families: &FamilyPlans,
    texture: u32,
    compare: bool,
) -> Result<IdentitySampling, Error> {
    use crate::air::intrinsics::ImageDim as D;
    let s = (families.texture.slots.get(&texture))
        .ok_or_else(|| invariant("a sampling of an unplanned texture slot"))?;
    let shape = s
        .shape
        .ok_or_else(|| invariant("a sampled texture slot without a shape"))?;
    let texel = crate::lower::texture::image_class(s);
    let dim = match shape.dim {
        D::D1 => Dim::D1,
        D::D2 => Dim::D2,
        D::D3 => Dim::D3,
        D::Cube => Dim::Cube,
        D::Buffer => return Err(invariant("a sampled texture buffer")),
    };
    let image = ImageDecl {
        dim,
        arrayed: shape.array,
        multisampled: false,
        depth: shape.depth,
        usage: ImageUsage::Sampled,
        format: crate::spv::ImageFormat::Unknown,
        texel,
        cube_as_array: false,
        class: StorageImageClass::Identity,
        level_views: None,
        extended: None,
        x_channel: false,
        swizzle: None,
    };
    let class = crate::lower::texture::identity_class(&image)
        .ok_or_else(|| Unsupported::identity(IdentityCause::TextureState))?;
    Ok(IdentitySampling {
        image,
        class,
        use_: SamplerUse::new(compare, texel != TexelClass::Float),
    })
}

/// The set-1 heap features a function's argument-buffer samplers need besides the module's own
/// (the layout's binding flags): `descriptorBindingPartiallyBound` and
/// `descriptorBindingSampledImageUpdateAfterBind`. `compile` adds them to the artifact's
/// requirements.
pub fn heap_layout_features(plan: &Plan) -> Vec<VkFeature> {
    let samplers = &plan.families.sampler;
    if samplers.heap_samplers.is_empty() && samplers.slot_samplers.is_empty() {
        return Vec::new();
    }
    vec![
        VkFeature::DescriptorBindingPartiallyBound,
        VkFeature::DescriptorBindingSampledImageUpdateAfterBind,
    ]
}

/// Declare the set-1 sampler arrays the samplings read, and the runtime samplers' specialization
/// constants.
pub fn declare(
    mb: &mut ModuleBuilder,
    plan: &Plan,
    _modes: &mut Vec<ExecMode>,
) -> BResult<Declared> {
    let mut d = Declared::default();
    // One set-1 sampler array per use: an argument buffer's sampler's, a texture slot's sampling's,
    // a heap element's or a sampled cube's read by face (element 0, the default sampler:
    // `texture::SlotPlan::face_sampler`), and a slot's word is its pushed resource ID's
    // (`emit::sampler_word`).
    let sampling = &plan.families.sampler;
    let held = (sampling.heap_samplers.iter()).map(|k| (k.group, k.compare));
    let named = (sampling.heap.iter()).map(|k| (k.group, k.compare));
    let chosen = (sampling.heap_arrays.iter()).map(|k| (k.group, k.compare));
    let heap_use = |k: (u32, bool)| sampling.heap_uses.get(&k).copied();
    let texture = &plan.families.texture;
    let face_uses = (texture.slots.values().filter_map(|s| s.face_sampler()))
        .chain(texture.heap.values().filter_map(|h| h.face_sampler()));
    let uses = (held.filter_map(heap_use))
        .chain(sampling.sampled_slots().map(|(_, i)| i.use_))
        .chain(named.chain(chosen).filter_map(heap_use))
        .chain(face_uses);
    let border = sampling.borders.then(SamplerUse::with_other_border);
    for use_ in uses.chain(border) {
        if d.arrays.contains_key(&use_) {
            continue;
        }
        let sampler = mb.ty(SType::Sampler)?;
        let array = mb.ty(SType::RuntimeArray {
            elem: sampler,
            stride: None,
        })?;
        let g = mb.resource(
            ResourceSlot {
                stage: plan.stage,
                kind: ResourceKind::Heap(HandleClass::sampler(use_)),
                index: 0,
            },
            StorageClass::UniformConstant,
            array,
        )?;
        d.arrays.insert(use_, g);
    }
    if plan.families.sampler.bicubic_formats {
        d.treatments = Some(bicubic::treatments(mb)?);
    }
    for r in &plan.families.sampler.bicubic_routines {
        match r {
            bicubic::routines::Routine::Plane => {
                d.bicubic_plane = Some(bicubic::routines::define_plane(mb)?);
            }
            bicubic::routines::Routine::Line => {
                d.bicubic_line = Some(bicubic::routines::define_line(mb)?);
            }
        }
    }
    Ok(d)
}

/// The words of the bicubic routines `plan` defines, by census name: each module's once, and of
/// each sampling routine its samples call.
pub fn routine_words(plan: &SamplerPlan) -> impl Iterator<Item = (&'static str, u64)> + '_ {
    plan.bicubic_routines
        .iter()
        .map(|r| (r.census_name(), u64::from(r.words())))
        // And each sampling routine's, once.
        .chain(
            plan.routines
                .iter()
                .map(|r| (r.census_name(), u64::from(r.words()))),
        )
        // And the formats' treatments, where a sample reads them.
        .chain(plan.bicubic_formats.then_some((
            "sampler.bicubic.formats",
            u64::from(bicubic::TREATMENTS_TABLE_WORDS),
        )))
}

/// Plan a used sampler parameter: a runtime sampler slot, or an array of `N` samplers in slots
/// `n .. n + N`. Its uses decide each slot's facts.
pub fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<(), Error> {
    let ParamRole::Sampler { location } = &b.role else {
        return Err(refuse());
    };
    let (AbiInt::Const(first), AbiInt::Const(count)) = (location.index, location.count) else {
        return Err(refuse());
    };
    for k in 0..count {
        let index = first.checked_add(k).ok_or_else(refuse)?;
        let slot = select::sampler_slot(cx.stage, index);
        cx.families
            .sampler
            .slots
            .entry(index)
            .or_insert(RuntimeSlot {
                slot,
                compare: false,
            });
    }
    Ok(())
}

/// The value of a sampler parameter: its handle index, or offset 0 into a sampler array
/// (`memory::handles`). Sampling operations name bindings; this value feeds only handle selects,
/// phis, and array element loads.
pub fn param_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: &ParamBinding,
) -> BResult<SValue> {
    let v = match crate::memory::handles::binding_slots(b) {
        Some((_, first, 1))
            if crate::memory::provenance::handle_array_of(cx.entry, b).is_none() =>
        {
            crate::memory::handles::Candidate::Sampler(first).handle()
        }
        // An array's offsets count from slot 0, so that one is told from another.
        Some((_, first, _)) => crate::memory::handles::array_offset(first),
        None => return Err(cx.fail(format!("parameter {} is no sampler slot", b.param))),
    };
    fb.u32_value(v)
}

/// Select the strategy of instruction `inst` of this family.
pub fn select(_cx: &mut SelectCx<'_>, _at: InstId, inst: &Inst) -> Result<SamplerStrategy, Error> {
    match &inst.kind {
        InstKind::Call(c)
            if matches!(
                c.callee,
                Callee::Air {
                    op: AirIntrinsic::Sampler(SamplerOp::GetReadSampler),
                    ..
                }
            ) =>
        {
            Ok(SamplerStrategy::ReadSampler)
        }
        _ => Err(refuse()),
    }
}

/// Emit strategy `s` of instruction `at` into the open block.
pub fn emit(
    _cx: &mut EmitCx<'_>,
    _fb: &mut FunctionBuilder<'_>,
    _at: InstId,
    s: &SamplerStrategy,
) -> BResult<()> {
    match s {
        SamplerStrategy::ReadSampler => Ok(()),
    }
}

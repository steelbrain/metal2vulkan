//! Metal's bicubic filter (`filter::bicubic`), emulated by fetches.
//!
//! **The filter Metal applies** (Apple M3 Max, macOS 26.7; authored `bcu_*` cases and probes). Per
//! plane axis of a sample through a constexpr bicubic sampler, the texel-space coordinate `x`
//! (Metal's position of the normalized coordinate on the level-0 size, wrapped into one period
//! first on a repeating axis and scaled with ties away from zero, `position`; or the pixel
//! coordinate) is read as `q = floor(256 (x - 1/2) + 1/2)`: the footprint's base texel `i = q >> 8`
//! and the fraction `f = (q & 255) / 256`, a fraction rounded half up to 1/256. The four taps `i -
//! 1 .. i + 2` (plus any constant texel offset, which a repeating axis of 3, 5, 6, or 7 texels
//! drops as Metal's other filters do: `placed_offset`; the round-3 offset probe, the M3 Max and an
//! M4 byte-identical) take the Catmull-Rom weights of `f` (`a = -1/2`), the 2D filter is their
//! product, and each tap is addressed on its own: `clamp_to_edge` clamps its index into the level,
//! `repeat` wraps it, and `clamp_to_zero` and `clamp_to_border` replace an out-of-range tap by the
//! sampler's border color seen through the bound format's channels (`metal::bicubic`;
//! `clamp_to_zero` reads the border color too). The level is always the base level (Metal's bicubic
//! sampler has no mip filter, so the level, bias, gradients, and fragment derivatives select
//! nothing), a 2D array's layer is clamped into the array, and what is done with the sum depends on
//! the bound format: the bits the slot's `PushField::BicubicTexels` carries, read at run time,
//! or, of an argument buffer's texture, the ones a table of the module holds for the format the
//! texture's resource ID names ([`treatments`]), select the bilinear inner 2x2 instead (32-bit float channels), clamps the sum into `[0, 1]` or
//! `[-1, 1]` (normalized channels), or rounds it to `half` (half and small-float channels). A 1D
//! texture is filtered bilinearly over taps `i` and `i + 1` whatever its format, with the same
//! fraction.
//!
//! **Small levels and mirrored axes** (Apple M3 Max, macOS 26.7, the primary Metal reference; every
//! lane of each run with and without Metal's validation layer, `r8Unorm`, `rgba8Unorm`, and
//! `rgba16Float` on random texels at dyadic coordinates from 2.5 periods below to 3.5 above):
//! - A 2D level below four texels on either axis (1x1 to 13x4, 15 sizes) is filtered by Metal's
//!   linear filter under the sampler's address modes: its sample equals a linear sampler's with
//!   the same modes on all 4,096 lanes of each run, under `clamp_to_edge`, `repeat`,
//!   `mirrored_repeat`, `clamp_to_zero`, and one mirrored axis beside a clamped one. The
//!   emulation takes the linear 2D sample there ([`routines::Plane`]'s `bilinear` form) over the
//!   footprint's inner taps, which are the linear filter's (the bicubic and linear footprints
//!   share `q`).
//! - On a level of at least four texels each way, a mirrored axis of a format Metal filters
//!   bicubically reads texel 1 at fraction 0 whatever the coordinate: with both axes mirrored
//!   every lane is texel `(1, 1)` exactly, and with one the sample varies with the other axis
//!   alone and equals a clamping sampler's at texel 1's centre (17 sizes from 4x4 to 64x64, odd and
//!   even, square and not, private and shared storage). The emulation pins the axis's base tap to
//!   1 and its fraction to 0. A 32-bit float format, whose bicubic filter is bilinear, mirrors as
//!   the linear filter does (its sample equals a linear mirrored sampler's on every lane at every
//!   size): there the axis keeps the mirrored position and its taps reflect.
//! - The M4 (macOS 27.0.1, the secondary, whose bicubic family its claim excludes) answers the
//!   small levels and the 32-bit float formats alike, but on larger levels its mirrored axis reads
//!   no texel 1: a power-of-two extent clamps as `clamp_to_edge` would, and any other wraps the
//!   footprint's first tap into `[0, 2n)` and clamps the rest at the far edge. The translation
//!   follows the primary.
//! - A constant offset on a mirrored axis moves the linear filter's taps, reflected about the
//!   mirrored position as without one, and nothing of the bicubic filter, whose axis reads texel 1
//!   all the same; a 1D texture's sample is the linear filter's with mirrored taps in every format;
//!   and a gather through a mirrored bicubic sampler is the linear sampler's (macOS 27.0.1,
//!   `RGBA16Float` and `RGBA32Float`: every point of the conformance case
//!   `bicubic-samples-mirrored-and-held` is this rule's). A 1D sample's own offset on a mirrored
//!   axis is taken by the same rule, which no reading covers.
//! - Pixel coordinates, which Metal's front end admits only with clamping modes, are refused
//!   (below).
//!
//! **The arithmetic after the fetches** is the device's, in module routines every sample calls
//! ([`routines`]): the Catmull-Rom weights computed in `f32` from the fraction, the sixteen taps
//! summed by the device's multiply and add, the bilinear inner taps by its `FMix` where Metal's rule
//! filters bilinearly (a 32-bit float format, a level under four texels), the normalized formats'
//! clamps, and a `half` result the device's narrowing of the `f32` sum (`arith::narrow::round`).
//! Metal's own datapath (its fixed-point weight table, exact integer sums rounded half up onto the
//! format's grid, its float accumulators and its `half` rounding of a half format's sum) is not
//! reproduced: the sample records `PrecisionNote::BicubicFilterArithmetic`. A tap of an 8-bit sRGB
//! texture is the device's decoded texel, and one of an extended-range texture the value of its
//! code ([`Texels::Coded`]), whose sum is clamped into the values the format's codes have.
//!
//! Everything else above is Metal's reading, except inferences:
//! - The signed clamp's lower bound comes from the format's range (no reading went below `-1`).
//! - The small-level and mirrored-axis rules of the formats our probes did not read
//!   (all but `R8Unorm`, `RGBA8Unorm`, `RGBA16Float`, and `R32Float`) are their families'.
//! - `RG8Unorm`, `RG8Snorm`, `RG16Unorm`, `BGRA8Unorm`, and `A8Unorm` take their families'
//!   treatment, which no case reads on them.
//!
//! A depth texture's sample is the first component of its format's filter: `Depth16Unorm` takes the
//! 16-bit unorm sum clamped into `[0, 1]`, and `Depth32Float`, with a stencil or without, the
//! bilinear one of the 32-bit float formats (macOS 27.0.1, the conformance case
//! `bicubic-samples-of-depths`).
//!
//! **Refused** (`NotImplemented(SamplerBicubicFilter)`): `min_lod_clamp` (Apple's device compiler
//! fails to build a pipeline that samples a bicubic sampler with it, so Metal gives no reference);
//! `mirrored_repeat` with pixel coordinates (Metal's front end takes none); a dynamic texel offset, a depth comparison, an LOD query, a 3D or
//! cube texture, an integer texture, an argument buffer's texture whose resource ID is not kept
//! where it is sampled (`access::handle::plan_treated`), anisotropy above 1, and one sampler clamping to zero on one axis and to a
//! non-transparent-black border on another: none is measured. A gather through a bicubic sampler
//! is an ordinary gather (measured), through the sampler [`constexpr_desc`] makes.
//!
//! [`constexpr_desc`]: super::constexpr_desc

use crate::air::abi::{AddressMode, BorderColor, Filter, SamplerState};
use crate::air::intrinsics::ImageDim;
use crate::error::{Error, Feature, Unsupported};
use crate::lower::emit::EmitCx;
use crate::lower::texture::chroma::Bound;
use crate::lower::texture::extended_unorm::{self, decoded, Lanes, Source, Word};
use crate::lower::texture::planes::{self, Flag};
use crate::lower::texture::TexelConv;
use crate::metal::bicubic::BicubicTexels;
use crate::metal::resource_word::TextureWord;
use crate::metal::sampler::SamplerWord;
use crate::metal::{PixelFormat, SamplerAddressMode, SamplerBorderColor};
use crate::pipeline::sym::PushField;
use crate::spirv::builder::ops::arith::RemainderSign;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::{BResult, BuildError, OperandRule};
use crate::spirv::ids::{ConstId, GlobalId, TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, Constant, ConvOp, GlslOp, ImageOperands, ImageQuery, MemAccess, StorageClass,
    Type as SType, UnOp,
};

use super::{CombinedImage, SampleOp, Sampling};

pub mod routines;

fn refuse() -> Error {
    Unsupported::not_implemented(Feature::SamplerBicubicFilter).into()
}

/// How a tap outside the level is addressed on one plane axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TapAddress {
    /// `clamp_to_edge`: the index clamped into the level.
    Edge,
    /// `repeat`: the index wrapped into the level.
    Repeat,
    /// `clamp_to_zero` or `clamp_to_border`: the tap replaced by the border color.
    Border,
    /// `mirrored_repeat`: the index reflected into the level, `-1 - i` for a negative `i`, then
    /// taken modulo twice the extent `n` and reflected back from `n` on (Metal's linear filter; the
    /// bicubic filter's where it filters linearly, and texel 1 elsewhere: the module docs).
    Mirror,
}

/// A sample through a bicubic sampler: the fetches, weights, and per-format treatment the module
/// docs state.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Bicubic {
    /// Where the texture is bound: a slot, whose `BicubicTexels` push field states the bound
    /// format's treatment, or an argument buffer's member, whose resource ID names the format.
    pub(crate) texture: Bound,
    /// The addressing of each plane axis (`s`, then `t` for a 2D texture).
    pub address: Vec<TapAddress>,
    /// The sampler's border color, which every axis clamping to zero or to the border reads.
    pub border: BorderColor,
    /// Pixel coordinates: the plane coordinate is already in texels.
    pub pixel: bool,
    /// The constant texel offset Metal applies, per plane axis.
    pub offset: Option<Vec<i32>>,
    /// The slot may hold a texture as its planes (`LoweringInputs::two_plane_slots`), whose taps
    /// are read of both (`super::planes::filtered`).
    pub planes: bool,
    /// The handle may name a padded plane (`LoweringInputs::padded_handles`), whose texels Metal's
    /// bicubic filter reads as zero: its taps are the null element's.
    pub padded: bool,
}

impl Bicubic {
    /// A 1D texture, filtered bilinearly whatever its format.
    fn linear_only(&self) -> bool {
        self.address.len() == 1
    }

    /// The census words: the footprint (each axis's position, which a pixel coordinate does not
    /// take), per tap its addressing and fetch, and the calls of the filter's routines, whose own
    /// words the module counts once ([`routines::Routine::words`]); for a 2D texture the small
    /// level's test and linear sample ([`SMALL_WORDS`]) and each mirrored axis's pinned footprint
    /// ([`PINNED_WORDS`]), and Metal's offset rule on each axis a constant offset moves
    /// (`position::OFFSET_RULE_WORDS`).
    pub(super) fn words(&self) -> u32 {
        let base = if self.linear_only() {
            448
        } else {
            768 + SMALL_WORDS
        };
        let position = if self.pixel {
            0
        } else {
            self.address.len() as u32 * super::position::POSITION_WORDS
        };
        let mirrored = self
            .address
            .iter()
            .filter(|a| **a == TapAddress::Mirror)
            .count() as u32;
        // Metal's offset rule on each axis the offset moves.
        let format = match self.texture {
            Bound::Slot(_) => 0,
            Bound::Handle(_) => FORMAT_WORDS,
        };
        let offset = self
            .offset
            .as_deref()
            .map_or(0, |o| o.iter().filter(|o| **o != 0).count() as u32)
            * super::position::OFFSET_RULE_WORDS;
        base + position + mirrored * PINNED_WORDS + offset + format
    }

    /// The census words each tap's decode of an extended-range texture's codes and the sum's clamp
    /// add, in a function whose slot may hold one ([`Texels::Coded`]).
    pub(super) fn coded_words(&self) -> u32 {
        let taps = self.span().len().pow(self.address.len() as u32) as u32;
        taps * extended_unorm::ARM_WORDS + CLAMP_WORDS
    }
}

/// The census words of an extended-range texture's clamp of the sum ([`extended_clamped`]).
const CLAMP_WORDS: u32 = 192;

/// The census words of a 2D sample's small-level path ([`Bicubic::words`]): the level's test, the
/// four inner taps' fetches, the merged fractions, the linear routines' calls, and the selects.
const SMALL_WORDS: u32 = 256;

/// The census words of a mirrored axis's pinned footprint ([`Bicubic::words`]): the format's and
/// the level's tests and the selects of the fraction and the four taps.
const PINNED_WORDS: u32 = 96;

/// Whether a constexpr sampler's state has Metal's bicubic filter.
pub(crate) fn filters(s: &SamplerState) -> bool {
    s.min_filter == Filter::Bicubic || s.mag_filter == Filter::Bicubic
}

/// The checks every operation through bicubic sampler `s` passes, on a texture of dimension
/// `dim` (`depth`, `integer`: its kind): what the module docs refuse of the sampler and the texture.
pub(super) fn check(
    s: &SamplerState,
    dim: ImageDim,
    (depth, integer): (bool, bool),
) -> Result<(), Error> {
    let axes = match dim {
        ImageDim::D1 => 1,
        ImageDim::D2 => 2,
        ImageDim::D3 | ImageDim::Cube | ImageDim::Buffer => return Err(refuse()),
    };
    // Metal's front end admits a bicubic sampler only with both filters bicubic and no mip
    // filter; anything else is not the filter measured.
    let bicubic_only = s.min_filter == Filter::Bicubic
        && s.mag_filter == Filter::Bicubic
        && s.mip_filter == crate::air::abi::MipFilter::None;
    if !bicubic_only || depth || integer || s.max_anisotropy > 1 {
        return Err(refuse());
    }
    let modes = plane_modes(s, axes);
    // A mirrored axis is measured at normalized coordinates alone (module docs).
    let pixel = s.coordinates == crate::air::abi::Coordinates::Pixel;
    if pixel && modes.contains(&AddressMode::MirroredRepeat) {
        return Err(refuse());
    }
    Ok(())
}

/// The address modes of the first `axes` plane axes (`s`, then `t`).
fn plane_modes(s: &SamplerState, axes: usize) -> Vec<AddressMode> {
    [s.address_s, s.address_t].into_iter().take(axes).collect()
}

/// The bicubic sample of the texture bound at `texture` (dimension `dim`) through sampler `s`, which
/// passed [`check`], with constant texel offset `offset`.
pub(super) fn plan(
    s: &SamplerState,
    texture: Bound,
    dim: ImageDim,
    offset: Option<Vec<i32>>,
) -> Result<Bicubic, Error> {
    let axes = if dim == ImageDim::D1 { 1 } else { 2 };
    let modes = plane_modes(s, axes);
    let address = modes
        .iter()
        .map(|m| match m {
            AddressMode::ClampToEdge => Ok(TapAddress::Edge),
            AddressMode::Repeat => Ok(TapAddress::Repeat),
            AddressMode::ClampToZero | AddressMode::ClampToBorder => Ok(TapAddress::Border),
            AddressMode::MirroredRepeat => Ok(TapAddress::Mirror),
        })
        .collect::<Result<Vec<_>, Error>>()?;
    Ok(Bicubic {
        texture,
        address,
        border: s.border_color,
        pixel: s.coordinates == crate::air::abi::Coordinates::Pixel,
        offset,
        planes: false,
        padded: false,
    })
}

/// Scalar and vector types and constants the emission uses.
pub(super) struct Tys {
    pub(super) f32_: TypeId,
    pub(super) i32_: TypeId,
    pub(super) u32_: TypeId,
    pub(super) vec4: TypeId,
}

impl Tys {
    pub(super) fn new(fb: &mut FunctionBuilder<'_>) -> BResult<Tys> {
        let m = fb.module();
        let f32_ = m.f32_ty()?;
        let i32_ = m.ty(SType::Int {
            width: 32,
            signed: true,
        })?;
        let u32_ = m.uint_ty(32)?;
        // Declared here, so the module keeps the order of its type declarations.
        m.ty(SType::Bool)?;
        let vec4 = m.ty(SType::Vector { elem: f32_, len: 4 })?;
        Ok(Tys {
            f32_,
            i32_,
            u32_,
            vec4,
        })
    }
}

pub(super) fn value(fb: &mut FunctionBuilder<'_>, c: ConstId) -> BResult<SValue> {
    fb.module().const_value(c)
}

pub(super) fn i32_value(fb: &mut FunctionBuilder<'_>, t: &Tys, x: i32) -> BResult<SValue> {
    fb.scalar_value(t.i32_, u64::from(x as u32))
}

/// A texture's format bits as an emulation reads them: the slot's pushed field
/// (`PushField::BicubicTexels`), an argument buffer's texture's from the word of its resource ID
/// ([`format_bits`]), or, in the shared emulation of a switch-at-use (SEMANTICS 1012),
/// the bits of the candidate its handle names, which the switch's arms yield.
#[derive(Clone, Copy)]
pub(super) struct Bits(pub(super) SValue);

impl Bits {
    /// The bits as a `u32` value.
    pub(super) fn value(self) -> SValue {
        self.0
    }

    /// Whether any bit of `bit` is set: `0 < (bits & bit)`, tested in the function.
    pub(super) fn test(self, fb: &mut FunctionBuilder<'_>, t: &Tys, bit: u32) -> BResult<SValue> {
        let mask = fb.scalar_value(t.u32_, u64::from(bit))?;
        let zero = fb.scalar_value(t.u32_, 0)?;
        let and = fb.binary(BinOp::BitwiseAnd, self.0, mask)?;
        fb.binary(BinOp::ULessThan, zero, and)
    }
}

/// One plane axis of the footprint: the base tap's index (offset applied), the fraction's
/// 1/256 steps `k`, and the level's extent, as `int`, `uint`, and `int`.
struct Axis {
    base: SValue,
    k: SValue,
    extent: SValue,
}

/// The footprint of axis coordinate `c` on an extent of `n` texels (`u32`): Metal's 1/256
/// fraction rounded half up, `q = floor(256 x - 127.5)`, exact for every finite `x` whose `q`
/// fits an `i32` (`-2^23 + 1/2 <= x <= 2^23`).
///
/// - `y = 256 x` is exact (a power of two), and so is `floor(y)`. `r = y - floor(y)` is exact
///   too, except for `y` in `(-1/2, 0)`. There `r` rounds into `[1/2, 1]` while its real value
///   lies in `(1/2, 1)`; rounding is monotonic and `1/2` is an `f32`, so `r >= 1/2` holds either
///   way. Then `q = floor(y) - 128 + (r >= 1/2)` is computed in integers after the conversion.
/// - `floor(y)` is clamped into `±(2^31 - 128)`, both ends `f32` values, before `OpConvertFToS`.
///   Inside the range above, `floor(y)` lies within the clamp except at `x = 2^23`, where
///   `floor(y) = 2^31`: a separate `floor(y) > 2^31 - 128` test adds back the 128 the clamp took
///   (there `y` is a whole number, so `r = 0` and nothing else is added). No integer step
///   overflows: `q` stays in `[-2^31, 2^31 - 128]`.
/// - Past the range, a coordinate whose `256 x` is finite (`|x| < 2^120`) saturates `q` to
///   `-2^31` or `2^31 - 128`: the translation's choice, and Metal's value there is not measured.
/// - A non-finite `x`, or one whose `256 x` overflows, gives an unspecified footprint. Vulkan
///   lets a device assume no float operand or result is an infinity or a NaN unless
///   `SignedZeroInfNanPreserve` is requested, which this lowering does not request. `NClamp`,
///   the comparisons, and `OpConvertFToS` of an unrepresentable value then give undefined
///   values. Whatever `i32` `q` holds, each tap is clamped (`SClamp`) or wrapped (the remainder by
///   the positive extent, with its sign) into the level, and integer adds wrap, so every fetch stays in bounds.
/// - A normalized coordinate's `x` is Metal's position on an axis addressed by `address`
///   ([`super::position`]): `c` wrapped into one period first where the axis repeats or mirrors,
///   then times the extent, rounded to `f32` with ties away from zero. A repeating axis's `x` lies
///   in `[0, n]` and a mirrored one's in `[0, 2n]`, so only a clamping axis reaches the bounds
///   above. A runtime sampler's axis takes the position under the mode its word states, and the
///   coordinate itself where the word states pixel coordinates.
///
/// A constant texel `offset` moves the base tap as Metal places it ([`placed_offset`]), on a
/// level of size `n` whose base level's size is `base` (`None`: `n` is the base level's); a
/// sampling routine's offset is its call's value, placed by the same rule, so a 0 adds nothing.
fn axis(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (c, n, base): (SValue, SValue, Option<SValue>),
    (address, from): (AxisAddress, TapBase),
    offset: Option<TapOffset>,
) -> BResult<Axis> {
    let x = match address {
        AxisAddress::Mode { pixel: true, .. } => c,
        AxisAddress::Mode { address, .. } => super::position::position(fb, c, n, address)?.0,
        AxisAddress::Word { mode, pixel } => {
            let x = super::position::position_by_mode(fb, c, n, mode)?.0;
            fb.select(pixel, c, x)?
        }
    };
    let offset = match offset {
        None | Some(TapOffset::Const(0)) => None,
        Some(o) => Some(placed_offset(fb, t, o, (address, n, base))?),
    };
    let (base, k) = match from {
        TapBase::Quantized => quantize(fb, t, x, offset)?,
        TapBase::Floor => {
            let zero = fb.module().scalar_const(t.u32_, 0)?;
            (floor_index(fb, t, x, offset)?, value(fb, zero)?)
        }
    };
    let extent = fb.convert(ConvOp::Bitcast, n, t.i32_)?;
    Ok(Axis { base, k, extent })
}

/// The texel offset `o` an axis's base tap moves by (an `int`), as Metal places it, on an axis
/// addressed by `address` of level size `n` (a `u32`) and base-level size `base` (`None`: `n`):
/// `o` itself, added before the taps are addressed, but 0 on a repeating or mirrored axis whose
/// sizes drop it (`position::offset_dropped`; the linear and bicubic filters, gathers and nearest
/// samples alike), a runtime sampler's axis by the mode its word states, under which a
/// `MirrorClampToEdge` axis's sizes drop it too, its pixel coordinates' as its normalized ones'.
fn placed_offset(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    o: TapOffset,
    (address, n, base): (AxisAddress, SValue, Option<SValue>),
) -> BResult<SValue> {
    let v = match o {
        TapOffset::Const(o) => i32_value(fb, t, o)?,
        TapOffset::Value(v) => v,
    };
    let wraps = match address {
        AxisAddress::Mode {
            address: TapAddress::Repeat | TapAddress::Mirror,
            ..
        } => None,
        AxisAddress::Mode { .. } => return Ok(v),
        AxisAddress::Word { mode, .. } => Some(word_wraps(fb, t, mode)?),
    };
    let dropped = super::position::offset_dropped(fb, n, base)?;
    let dropped = match wraps {
        Some(w) => fb.binary(BinOp::LogicalAnd, w, dropped)?,
        None => dropped,
    };
    let zero = i32_value(fb, t, 0)?;
    fb.select(dropped, zero, v)
}

/// Whether an axis of address mode `mode` (a `u32`, `MTLSamplerAddressMode`'s value) repeats or
/// mirrors, once or again, so its sizes may drop an offset (a `bool`).
fn word_wraps(fb: &mut FunctionBuilder<'_>, t: &Tys, mode: SValue) -> BResult<SValue> {
    let repeat = fb.scalar_value(t.u32_, u64::from(SamplerAddressMode::Repeat.as_raw()))?;
    let mirror = fb.scalar_value(t.u32_, MIRROR_REPEAT)?;
    let mirror_clamp = fb.scalar_value(t.u32_, MIRROR_CLAMP_TO_EDGE)?;
    let repeats = fb.binary(BinOp::IEqual, mode, repeat)?;
    let mirrors = fb.binary(BinOp::IEqual, mode, mirror)?;
    let clamps_once = fb.binary(BinOp::IEqual, mode, mirror_clamp)?;
    let wraps = fb.binary(BinOp::LogicalOr, repeats, mirrors)?;
    fb.binary(BinOp::LogicalOr, wraps, clamps_once)
}

/// The texel offset `v` (an `int`) as Metal places it ([`placed_offset`]) on an axis of address
/// mode `mode`, level size `n` and base-level size `base` (`u32`s).
pub(super) fn word_placed_offset(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    v: SValue,
    (mode, n, base): (SValue, SValue, SValue),
) -> BResult<SValue> {
    let wraps = word_wraps(fb, t, mode)?;
    let dropped = super::position::offset_dropped(fb, n, Some(base))?;
    let dropped = fb.binary(BinOp::LogicalAnd, wraps, dropped)?;
    let zero = i32_value(fb, t, 0)?;
    fb.select(dropped, zero, v)
}

/// A nearest filter's texel `floor(x)` plus `offset` (an `int` value) of texel-space position
/// `x` (an `f32`), its floor clamped into `±(2^31 - 128)` before the conversion as [`quantize`]'s
/// is (a position past it, or a non-finite one, reads an unspecified texel within the level).
pub(super) fn floor_index(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    x: SValue,
    offset: Option<SValue>,
) -> BResult<SValue> {
    let fl = fb.glsl(GlslOp::Floor, &[x])?;
    let lo = fb.f32_value(-2_147_483_520.0)?;
    let hi = fb.f32_value(2_147_483_520.0)?;
    let fl = fb.glsl(GlslOp::NClamp, &[fl, lo, hi])?;
    let mut i = fb.convert(ConvOp::ConvertFToS, fl, t.i32_)?;
    if let Some(o) = offset {
        i = fb.binary(BinOp::IAdd, i, o)?;
    }
    Ok(i)
}

/// The base tap `i = q >> 8` plus `offset` (an `int` value) and the fraction's 1/256 steps
/// `k = q & 255` (a `uint`) of texel-space position `x` (an `f32`), `q = floor(256 x - 127.5)`
/// ([`axis`]).
pub(super) fn quantize(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    x: SValue,
    offset: Option<SValue>,
) -> BResult<(SValue, SValue)> {
    let k256 = fb.f32_value(256.0)?;
    let y = fb.binary_no_contraction(BinOp::FMul, x, k256)?;
    let fl = fb.glsl(GlslOp::Floor, &[y])?;
    let r = fb.binary_no_contraction(BinOp::FSub, y, fl)?;
    let half = fb.f32_value(0.5)?;
    let up = fb.binary(BinOp::FOrdGreaterThanEqual, r, half)?;
    // `2^31 - 128`, the largest `f32` below `2^31`.
    let lo = fb.f32_value(-2_147_483_520.0)?;
    let hi = fb.f32_value(2_147_483_520.0)?;
    let over = fb.binary(BinOp::FOrdGreaterThan, fl, hi)?;
    let fl = fb.glsl(GlslOp::NClamp, &[fl, lo, hi])?;
    let fl = fb.convert(ConvOp::ConvertFToS, fl, t.i32_)?;
    let one = i32_value(fb, t, 1)?;
    let zero = i32_value(fb, t, 0)?;
    let inc = fb.select(up, one, zero)?;
    // Past the clamp's top `r` is 0 (or NaN), so `inc` is 0 and the clamped 128 is the whole
    // adjustment.
    let k128 = i32_value(fb, t, 128)?;
    let inc = fb.select(over, k128, inc)?;
    let m128 = i32_value(fb, t, -128)?;
    let q = fb.binary(BinOp::IAdd, fl, m128)?;
    let q = fb.binary(BinOp::IAdd, q, inc)?;
    let eight = i32_value(fb, t, 8)?;
    let mut base = fb.binary(BinOp::ShiftRightArithmetic, q, eight)?;
    if let Some(o) = offset {
        base = fb.binary(BinOp::IAdd, base, o)?;
    }
    let mask = i32_value(fb, t, 255)?;
    let k = fb.binary(BinOp::BitwiseAnd, q, mask)?;
    let k = fb.convert(ConvOp::Bitcast, k, t.u32_)?;
    Ok((base, k))
}

/// The index of tap `i + d` on `axis` under `address`, as `uint` within the level, and for a
/// border axis (a runtime sampler's axis included, whose mode may be one) whether the tap lies
/// inside it.
fn tap(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    axis: &Axis,
    d: i32,
    address: AxisAddress,
) -> BResult<(SValue, Option<SValue>)> {
    let i = if d == 0 {
        axis.base
    } else {
        let d = i32_value(fb, t, d)?;
        fb.binary(BinOp::IAdd, axis.base, d)?
    };
    let zero = i32_value(fb, t, 0)?;
    let one = i32_value(fb, t, 1)?;
    let last = fb.binary(BinOp::ISub, axis.extent, one)?;
    let inside = |fb: &mut FunctionBuilder<'_>| {
        let lo = fb.binary(BinOp::SGreaterThanEqual, i, zero)?;
        let hi = fb.binary(BinOp::SLessThan, i, axis.extent)?;
        fb.binary(BinOp::LogicalAnd, lo, hi)
    };
    let (at, inside) = match address {
        AxisAddress::Mode {
            address: TapAddress::Edge,
            ..
        } => (fb.glsl(GlslOp::SClamp, &[i, zero, last])?, None),
        // The extent is positive, so the remainder with its sign lands in `[0, extent)`.
        AxisAddress::Mode {
            address: TapAddress::Repeat,
            ..
        } => (
            fb.signed_remainder(i, axis.extent, RemainderSign::Divisor)?,
            None,
        ),
        AxisAddress::Mode {
            address: TapAddress::Border,
            ..
        } => (
            fb.glsl(GlslOp::SClamp, &[i, zero, last])?,
            Some(inside(fb)?),
        ),
        AxisAddress::Mode {
            address: TapAddress::Mirror,
            ..
        } => {
            let m = reflected_once(fb, t, i)?;
            (mirrored(fb, t, m, axis.extent)?, None)
        }
        // Each mode's index, selected by the word's mode; a border mode's tap outside the level
        // reads the border. A `MirrorClampToEdge` axis (a runtime sampler's alone) reflects the
        // index once, `-1 - i` for a negative `i`, then clamps it into the level, as Metal
        // addresses each tap of a pixel or normalized sampler.
        AxisAddress::Word { mode, .. } => {
            let edge = fb.glsl(GlslOp::SClamp, &[i, zero, last])?;
            let wrapped = fb.signed_remainder(i, axis.extent, RemainderSign::Divisor)?;
            let m = reflected_once(fb, t, i)?;
            let reflected = mirrored(fb, t, m, axis.extent)?;
            let once = fb.glsl(GlslOp::SMin, &[m, last])?;
            let repeat = fb.scalar_value(t.u32_, u64::from(SamplerAddressMode::Repeat.as_raw()))?;
            let mirror = fb.scalar_value(t.u32_, MIRROR_REPEAT)?;
            let mirror_clamp = fb.scalar_value(t.u32_, MIRROR_CLAMP_TO_EDGE)?;
            let border = fb.scalar_value(t.u32_, CLAMP_TO_ZERO)?;
            let repeats = fb.binary(BinOp::IEqual, mode, repeat)?;
            let mirrors = fb.binary(BinOp::IEqual, mode, mirror)?;
            let clamps_once = fb.binary(BinOp::IEqual, mode, mirror_clamp)?;
            let at = fb.select(mirrors, reflected, edge)?;
            let at = fb.select(clamps_once, once, at)?;
            let at = fb.select(repeats, wrapped, at)?;
            let within = inside(fb)?;
            let unbordered = fb.binary(BinOp::ULessThan, mode, border)?;
            (at, Some(fb.binary(BinOp::LogicalOr, within, unbordered)?))
        }
    };
    Ok((fb.convert(ConvOp::Bitcast, at, t.u32_)?, inside))
}

/// The tap at texel `i` (a whole `f32`) of an axis of `n` texels (a `u32`) under address mode `mode`
/// (a `u32`, `MTLSamplerAddressMode`'s value).
pub(super) fn word_tap(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    i: SValue,
    (mode, n): (SValue, SValue),
) -> BResult<Tap> {
    let zero = fb.module().scalar_const(t.u32_, 0)?;
    let axis = Axis {
        base: floor_index(fb, t, i, None)?,
        k: value(fb, zero)?,
        extent: fb.convert(ConvOp::Bitcast, n, t.i32_)?,
    };
    let bool_ = fb.module().ty(SType::Bool)?;
    let no = fb.module().scalar_const(bool_, 0)?;
    let pixel = value(fb, no)?;
    tap(fb, t, &axis, 0, AxisAddress::Word { mode, pixel })
}

/// `MTLSamplerAddressModeMirrorRepeat`'s value.
pub(super) const MIRROR_REPEAT: u64 = SamplerAddressMode::MirrorRepeat.as_raw() as u64;
/// `MTLSamplerAddressModeMirrorClampToEdge`'s value.
const MIRROR_CLAMP_TO_EDGE: u64 = SamplerAddressMode::MirrorClampToEdge.as_raw() as u64;
/// `MTLSamplerAddressModeClampToZero`'s value, the least of the two border modes
/// (`ClampToBorderColor` is the next).
const CLAMP_TO_ZERO: u64 = SamplerAddressMode::ClampToZero.as_raw() as u64;

/// Index `i` (an `int`) reflected once about the level's start: `i`, or `-1 - i` (`!i`, never
/// overflowing) for a negative `i`, so never negative.
fn reflected_once(fb: &mut FunctionBuilder<'_>, t: &Tys, i: SValue) -> BResult<SValue> {
    let zero = i32_value(fb, t, 0)?;
    let neg = fb.binary(BinOp::SLessThan, i, zero)?;
    let flipped = fb.unary(UnOp::Not, i)?;
    fb.select(neg, flipped, i)
}

/// An index reflected once ([`reflected_once`]), `m` (a non-negative `int`), reflected into a
/// level of `extent` texels (an `int`) as Metal's mirrored repeat reflects it: `r = m mod 2n`, then
/// `r` or `2n - 1 - r`. The extent is positive and below `2^30`, so `2n` is too, and the remainder
/// of the non-negative `m` by it lands in `[0, 2n)`.
fn mirrored(fb: &mut FunctionBuilder<'_>, t: &Tys, m: SValue, extent: SValue) -> BResult<SValue> {
    let one = i32_value(fb, t, 1)?;
    let two_n = fb.binary(BinOp::IAdd, extent, extent)?;
    let r = fb.signed_remainder(m, two_n, RemainderSign::Divisor)?;
    let low = fb.binary(BinOp::SLessThan, r, extent)?;
    let top = fb.binary(BinOp::ISub, two_n, one)?;
    let back = fb.binary(BinOp::ISub, top, r)?;
    fb.select(low, r, back)
}

/// Metal's texel at the border for color `b` of the bound texture, whose treatment is `bits`:
/// channel `c` is 1 where its [`BicubicTexels::BORDER`] bit for `b` is set, else 0 (the format's
/// channels and the texture's swizzle, which the consumer states).
fn border_texel(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    bits: Bits,
    b: BorderColor,
) -> BResult<SValue> {
    let column = border_column(b);
    let one = fb.f32_value(1.0)?;
    let zero = fb.f32_value(0.0)?;
    let mut parts = Vec::with_capacity(4);
    for c in 0..4 {
        let set = bits.test(fb, t, 1 << (BicubicTexels::BORDER + 3 * c + column))?;
        parts.push(fb.select(set, one, zero)?);
    }
    fb.composite_construct(t.vec4, &parts)
}

/// The column of border color `b` among [`BicubicTexels::BORDER`]'s texels:
/// `MTLSamplerBorderColor`'s value, which a runtime sampler's word holds.
fn border_column(b: BorderColor) -> u32 {
    match b {
        BorderColor::TransparentBlack => SamplerBorderColor::TransparentBlack,
        BorderColor::OpaqueBlack => SamplerBorderColor::OpaqueBlack,
        BorderColor::OpaqueWhite => SamplerBorderColor::OpaqueWhite,
    }
    .as_raw()
}

/// The border texel a runtime sampler's taps read outside a border axis, as [`border_texel`] reads
/// a constant color's: that of the color word `word` states, whose value is the color's column,
/// under `ClampToZero` as under `ClampToBorderColor`.
pub(super) fn word_border_texel(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    bits: Bits,
    word: SValue,
) -> BResult<SValue> {
    let column = word_field(
        fb,
        t,
        word,
        SamplerWord::BORDER_SHIFT,
        SamplerWord::BORDER >> SamplerWord::BORDER_SHIFT,
    )?;
    let all = bits.value();
    let low = fb.scalar_value(t.u32_, 1)?;
    let one = fb.f32_value(1.0)?;
    let nil = fb.f32_value(0.0)?;
    let mut parts = Vec::with_capacity(4);
    for c in 0..4 {
        let first = fb.scalar_value(t.u32_, u64::from(BicubicTexels::BORDER + 3 * c))?;
        let shift = fb.binary(BinOp::IAdd, first, column)?;
        let bit = fb.binary(BinOp::ShiftRightLogical, all, shift)?;
        let bit = fb.binary(BinOp::BitwiseAnd, bit, low)?;
        let set = fb.binary(BinOp::IEqual, bit, low)?;
        parts.push(fb.select(set, one, nil)?);
    }
    fb.composite_construct(t.vec4, &parts)
}

/// How a filter emulated by fetches addresses its taps.
#[derive(Clone, Copy)]
pub(super) enum Addressing<'a> {
    /// A constexpr sampler's: per plane axis (`s`, then `t`, then `r`) the addressing of an index
    /// outside the level, the border color the [`TapAddress::Border`] axes read, and whether the
    /// coordinate is in pixels.
    Modes {
        address: &'a [TapAddress],
        border: BorderColor,
        pixel: bool,
    },
    /// A runtime sampler's [`SamplerWord`] (a `u32`) on `axes` plane axes: each axis's address
    /// mode, the border color, and the coordinates, read from it in the function.
    Word { word: SValue, axes: usize },
}

impl Addressing<'_> {
    /// The plane axes.
    pub(super) fn axes(&self) -> usize {
        match self {
            Addressing::Modes { address, .. } => address.len(),
            Addressing::Word { axes, .. } => *axes,
        }
    }
}

/// How one plane axis reads its position and addresses its taps ([`Addressing`]).
#[derive(Clone, Copy)]
enum AxisAddress {
    /// A constexpr sampler's: the axis's addressing, and whether the coordinate is in pixels.
    Mode { address: TapAddress, pixel: bool },
    /// A runtime sampler's: the axis's address mode (a `u32`, `MTLSamplerAddressMode`'s value)
    /// and whether the word states pixel coordinates (a `bool`).
    Word { mode: SValue, pixel: SValue },
}

/// The taps a filter emulated by fetches reads: their [`Addressing`], the constant texel offset
/// Metal applies per plane axis (placed as [`placed_offset`] says), the offsets `d` of the taps
/// `i + d` from the footprint's base texel `i`, how `i` follows from Metal's position, and the
/// level they are fetched from (a `u32`; `None`: the base level).
pub(super) struct Taps<'a> {
    pub(super) addressing: Addressing<'a>,
    pub(super) offset: Option<&'a [i32]>,
    pub(super) span: &'a [i32],
    pub(super) base: TapBase,
    pub(super) level: Option<SValue>,
}

/// How a footprint's base texel `i` follows from Metal's texel-space position `x` on an axis
/// ([`super::position`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TapBase {
    /// The linear and bicubic filters' and a gather's: `q >> 8` of the quantized
    /// `q = floor(256 x + 1/2) - 128` ([`quantize`]).
    Quantized,
    /// A nearest filter's: `floor(x)`.
    Floor,
}

/// One tap on one plane axis: its index within the level (`uint`), and for a border axis whether
/// it lies inside the level.
pub(super) type Tap = (SValue, Option<SValue>);

/// The footprint of a sample emulated by fetches (module docs): each plane axis's fraction steps
/// `k` (`uint`) and taps, and what a fetch of the base level at a tap reads.
pub(super) struct Footprint {
    layer: Option<SValue>,
    coord_ty: TypeId,
    border: Option<SValue>,
    lod: ImageOperands,
    /// Per plane axis, the fraction's 1/256 steps and the taps of [`Taps::span`].
    pub(super) axes: Vec<(SValue, Vec<Tap>)>,
    /// Per plane axis, whether its taps clamp to the edge whatever its address mode
    /// ([`edge_clamped`]); no entry: they do not.
    clamped: Vec<Flag>,
}

impl Footprint {
    /// The texel at `site` (a tap of each plane axis, `s` first) of the base level of `img`, the
    /// layer's, a tap outside a border axis replaced by the border color.
    pub(super) fn fetch(
        &self,
        fb: &mut FunctionBuilder<'_>,
        img: SValue,
        site: &[Tap],
    ) -> BResult<SValue> {
        let (at, inside) = self.site(fb, site)?;
        let texel = self.read(fb, img, at)?;
        self.border(fb, texel, inside)
    }

    /// The image coordinate of `site` (a tap of each plane axis, `s` first), the layer's, and on
    /// a border axis whether each of its taps lies inside the level.
    pub(super) fn site(
        &self,
        fb: &mut FunctionBuilder<'_>,
        site: &[Tap],
    ) -> BResult<(SValue, Option<SValue>)> {
        let mut parts = Vec::with_capacity(site.len() + 1);
        let mut inside: Option<SValue> = None;
        for &(at, tin) in site {
            parts.push(at);
            inside = match (inside, tin) {
                (Some(a), Some(b)) => Some(fb.binary(BinOp::LogicalAnd, a, b)?),
                (a, b) => a.or(b),
            };
        }
        if let Some(l) = self.layer {
            parts.push(l);
        }
        let at = match parts[..] {
            [x] => x,
            [] => return Err(missing_tap()),
            _ => fb.composite_construct(self.coord_ty, &parts)?,
        };
        Ok((at, inside))
    }

    /// The texel of `img`'s base level at image coordinate `at`.
    pub(super) fn read(
        &self,
        fb: &mut FunctionBuilder<'_>,
        img: SValue,
        at: SValue,
    ) -> BResult<SValue> {
        fb.fetch(img, at, &self.lod)
    }

    /// `texel`, or the border color where its tap lies outside a border axis (`inside`).
    pub(super) fn border(
        &self,
        fb: &mut FunctionBuilder<'_>,
        texel: SValue,
        inside: Option<SValue>,
    ) -> BResult<SValue> {
        match (inside, self.border) {
            (Some(c), Some(bt)) => fb.select(c, texel, bt),
            _ => Ok(texel),
        }
    }
}

/// Where an emulation reads its taps: the image of its own binding, or, in the shared emulation of
/// a switch-at-use, each candidate's image in its own arm, or a 4:2:2 texture's bytes, each tap
/// decoded (`super::chroma`). `Planes` is a texture held as its planes, its luma and its chroma
/// image, each tap Metal's texel of both (`lower::texture::planes`). `Coded` is the own image of
/// the texture whose word is `.1`, which may hold the codes of an extended-range format, each tap
/// decoded as the word says (`lower::texture::extended_unorm`).
#[derive(Clone, Copy)]
pub(super) enum Texels<'a> {
    Own(SValue),
    Coded(SValue, Word),
    Candidates(&'a super::Candidates<'a>),
    Chroma(&'a crate::lower::texture::chroma::Image),
    Planes(&'a planes::Held, [SValue; 2]),
}

/// How a tap of a coded texture is read: one texel, whose code is whole.
const CODED: (Lanes, Source) = (Lanes::Texel, Source::Texel);

impl Texels<'_> {
    /// The texels at `sites` (each a tap of every plane axis, `s` first), each passed through
    /// `post`: from the own image, a fetch per site in turn; from the candidates, one dispatch
    /// whose arms each fetch every site from their image (the null arm zeros), then each site's
    /// border color and `post` in turn.
    pub(super) fn fetch<S: AsRef<[Tap]>>(
        self,
        cx: &mut EmitCx<'_>,
        fb: &mut FunctionBuilder<'_>,
        (t, fp): (&Tys, &Footprint),
        sites: &[S],
        post: &dyn Fn(&mut EmitCx<'_>, &mut FunctionBuilder<'_>, SValue) -> BResult<SValue>,
    ) -> BResult<Vec<SValue>> {
        let mut out = Vec::with_capacity(sites.len());
        match self {
            Texels::Own(img) => {
                for site in sites {
                    let v = fp.fetch(fb, img, site.as_ref())?;
                    out.push(post(cx, fb, v)?);
                }
            }
            Texels::Coded(img, word) => {
                for site in sites {
                    let (at, inside) = fp.site(fb, site.as_ref())?;
                    let v = fp.read(fb, img, at)?;
                    let v = decoded(cx, fb, word, v.into(), CODED, false, None)?;
                    let v = fp.border(fb, v, inside)?;
                    out.push(post(cx, fb, v)?);
                }
            }
            Texels::Planes(held, [luma, chroma]) => {
                for site in sites {
                    let (at, inside) = fp.site(fb, site.as_ref())?;
                    let v = fp.read(fb, luma, at)?;
                    let v = planes::texel(fb, held, (v, chroma), at)?;
                    let v = fp.border(fb, v, inside)?;
                    out.push(post(cx, fb, v)?);
                }
            }
            Texels::Chroma(im) => {
                for site in sites {
                    let v = super::chroma::tap(fb, fp, im, site.as_ref())?;
                    out.push(post(cx, fb, v)?);
                }
            }
            Texels::Candidates(c) => {
                let mut at = Vec::with_capacity(sites.len());
                for site in sites {
                    at.push(fp.site(fb, site.as_ref())?);
                }
                let coords: Vec<SValue> = at.iter().map(|&(a, _)| a).collect();
                // Where a candidate's texture may hold an extended-range format's codes, its arm yields
                // its word after its taps, which are decoded once, past the arms.
                let coded = coded(cx, c);
                let read = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, s: &Sampling| {
                    let img = c.image(cx, fb, s)?;
                    let mut v = Vec::with_capacity(at.len());
                    for (a, _) in &at {
                        v.push(fp.read(fb, img, *a)?);
                    }
                    // A 4:2:2 candidate's taps decoded, where the stage decodes one.
                    let mut v = super::chroma::candidate_taps(cx, fb, s, img, &coords, v)?;
                    if coded.any {
                        v.push(match coded_slot(cx, s) {
                            Some(slot) => crate::lower::texture::identity_word(cx, fb, slot)?,
                            None => fb.u32_value(0)?,
                        });
                    }
                    Ok(v)
                };
                let vec4 = t.vec4;
                let n = at.len();
                let null = |_: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>| {
                    let z = fb.module().constant(Constant::Null { ty: vec4 })?;
                    let mut v = vec![value(fb, z)?; n];
                    if coded.any {
                        v.push(fb.u32_value(0)?);
                    }
                    Ok(v)
                };
                let mut texels = c.each(cx, fb, &read, &null)?;
                if coded.any {
                    let word = texels
                        .pop()
                        .ok_or_else(|| cx.fail("a shared emulation without its word"))?;
                    texels = extended_unorm::texels_decoded(cx, fb, (word, coded.srgb), texels)?;
                }
                if texels.len() != n {
                    return Err(cx.fail("a shared emulation's taps without their texels"));
                }
                for (v, (_, inside)) in texels.into_iter().zip(at) {
                    let v = fp.border(fb, v, inside)?;
                    out.push(post(cx, fb, v)?);
                }
            }
        }
        Ok(out)
    }
}

/// Which candidates of a shared emulation may hold an extended-range format's codes.
#[derive(Clone, Copy)]
struct Coded {
    /// One does.
    any: bool,
    /// One is of a slot lowered for the sRGB ones.
    srgb: bool,
}

/// What `c`'s candidates may hold.
fn coded(cx: &EmitCx<'_>, c: &super::Candidates<'_>) -> Coded {
    let mut coded = Coded {
        any: false,
        srgb: false,
    };
    for (_, arm) in &c.arms {
        if let Some(slot) = coded_slot(cx, arm) {
            coded.any = true;
            coded.srgb |= (cx.plan.families.texture.slots.get(&slot)).is_some_and(|s| s.xr_srgb);
        }
    }
    coded
}

/// The texture slot of candidate `s`, where it may hold an extended-range format's codes.
fn coded_slot(cx: &EmitCx<'_>, s: &Sampling) -> Option<u32> {
    let SampleOp::Bicubic(b) = &s.op else {
        return None;
    };
    let Bound::Slot(index) = b.texture else {
        return None;
    };
    let slot = cx.plan.families.texture.slots.get(&index)?;
    slot.coded.then_some(index)
}

/// The plain data a footprint reads of its sample: what a sampling routine's call passes, or the
/// open function's own values of the sample.
#[derive(Clone, Copy)]
pub(super) struct At {
    /// The plane coordinate as the sample states it (`lanes` floats).
    pub(super) coord: SValue,
    /// The array layer (an integer).
    pub(super) layer: Option<SValue>,
    /// A sampling routine's texel offset, its call's value (an `int` or `ivecN` of `N` plane axes),
    /// which the routine places in place of its taps' constant one (`None`: the taps' own).
    pub(super) offset: Option<(SValue, u8)>,
}

/// The texel offset one plane axis's base tap moves by, before [`placed_offset`] places it: a
/// constant, or a sampling routine's call's lane (an `int`).
#[derive(Clone, Copy)]
enum TapOffset {
    Const(i32),
    Value(SValue),
}

impl At {
    /// The plain data of sample `s` in the open block: its coordinate's and layer's values.
    pub(super) fn of(
        cx: &mut EmitCx<'_>,
        fb: &mut FunctionBuilder<'_>,
        s: &Sampling,
    ) -> BResult<At> {
        let coord = super::emit::plane_coord(cx, fb, s)?;
        let layer = match s.layer {
            Some(l) => Some(cx.operand(fb, l)?),
            None => None,
        };
        Ok(At {
            coord,
            layer,
            offset: None,
        })
    }
}

/// The footprint over `taps` of a sample at plane coordinate `coord` (and array layer `layer`)
/// of image `img` (image facts `image`) at the taps' level, whose taps are fetched from `img`, the
/// border color seen through the channels of the format's treatment `bits`: an extended-range
/// texture's emulated sample (`super::extended`), which reads its slot's own image, its offset
/// (its taps' constant one, or a sampling routine's call's value `offset`, as [`At::offset`])
/// placed by Metal's rule (a level's taps read its size, and the offset rule the base level's
/// too).
pub(super) fn footprint_of_image(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (coord, layer, offset): (SValue, Option<SValue>, Option<(SValue, u8)>),
    (img, image): (SValue, CombinedImage),
    bits: Bits,
    taps: &Taps<'_>,
) -> BResult<Footprint> {
    let at = At {
        coord,
        layer,
        offset,
    };
    let zero_u = fb.u32_value(0)?;
    let size = fb.query(ImageQuery::SizeLod(taps.level.unwrap_or(zero_u)), img)?;
    let offset = at.offset.is_some() || taps.offset.is_some_and(|o| o.iter().any(|o| *o != 0));
    let base = match (taps.level, offset) {
        (Some(_), true) => Some(fb.query(ImageQuery::SizeLod(zero_u), img)?),
        _ => None,
    };
    footprint_at(fb, t, &at, (size, base, image), bits, taps)
}

/// The footprint of sample `s` over `taps` on an image of level-0 size `size` (image facts
/// `image`), the border color seen through the channels of the bound format's treatment `bits`.
pub(super) fn footprint_on(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    s: &Sampling,
    (size, image): (SValue, CombinedImage),
    bits: Bits,
    taps: &Taps<'_>,
) -> BResult<Footprint> {
    let at = At::of(cx, fb, s)?;
    footprint_at(fb, t, &at, (size, None, image), bits, taps)
}

/// The footprint over `taps` of a sample whose plain data is `at` (its plane coordinate, array
/// layer, and the slot's offset tests) on a level of size `size` of an image whose level-0 size is
/// `base` (`None`: `size` is the level-0 size; image facts `image`), the border color seen through
/// the channels of the bound format's treatment `bits`.
fn footprint_at(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    at: &At,
    (size, base, image): (SValue, Option<SValue>, CombinedImage),
    bits: Bits,
    taps: &Taps<'_>,
) -> BResult<Footprint> {
    let zero_u = fb.u32_value(0)?;
    let size_lanes = image.plane + u8::from(image.arrayed);
    let coord = at.coord;
    let axes = taps.addressing.axes();
    // A runtime sampler's coordinates and each plane axis's address mode, from its word.
    let (pixel, modes) = match taps.addressing {
        Addressing::Modes { .. } => (None, Vec::new()),
        Addressing::Word { word, .. } => {
            let mut modes = Vec::with_capacity(axes);
            for shift in SamplerWord::ADDRESS_SHIFT.into_iter().take(axes) {
                modes.push(word_field(fb, t, word, shift, 0b111)?);
            }
            let bit = fb.scalar_value(t.u32_, u64::from(SamplerWord::PIXEL_COORDINATES))?;
            let p = fb.binary(BinOp::BitwiseAnd, word, bit)?;
            (Some(fb.binary(BinOp::INotEqual, p, zero_u)?), modes)
        }
    };
    // Each plane axis's footprint (`s`, then `t`), with its addressing.
    let mut ax = Vec::with_capacity(axes);
    for a in 0..axes {
        let lane = a as u32;
        let c = if axes == 1 {
            coord
        } else {
            fb.composite_extract(coord, &[lane])?
        };
        let n = if size_lanes == 1 {
            size
        } else {
            fb.composite_extract(size, &[lane])?
        };
        let nb = match base {
            Some(b) if size_lanes == 1 => Some(b),
            Some(b) => Some(fb.composite_extract(b, &[lane])?),
            None => None,
        };
        let address = match (taps.addressing, pixel) {
            (Addressing::Modes { address, pixel, .. }, _) => match address.get(a) {
                Some(&address) => AxisAddress::Mode { address, pixel },
                None => return Err(missing_tap()),
            },
            (Addressing::Word { .. }, Some(pixel)) => match modes.get(a) {
                Some(&mode) => AxisAddress::Word { mode, pixel },
                None => return Err(missing_tap()),
            },
            (Addressing::Word { .. }, None) => return Err(missing_tap()),
        };
        let off = match at.offset {
            Some((v, 1)) if a == 0 => Some(TapOffset::Value(v)),
            Some((v, lanes)) if a < usize::from(lanes) => {
                Some(TapOffset::Value(fb.composite_extract(v, &[lane])?))
            }
            Some(_) => None,
            None => taps
                .offset
                .and_then(|o| o.get(a).copied())
                .map(TapOffset::Const),
        };
        let read = (address, taps.base);
        ax.push((axis(fb, t, (c, n, nb), read, off)?, address));
    }
    // The layer, clamped into the array as sampling clamps it.
    let layer = match at.layer {
        Some(l) => {
            let layers = fb.composite_extract(size, &[axes as u32])?;
            let one = fb.u32_value(1)?;
            let last = fb.binary(BinOp::ISub, layers, one)?;
            Some(fb.glsl(GlslOp::UMin, &[l, last])?)
        }
        None => None,
    };
    let coord_len = axes + usize::from(layer.is_some());
    let coord_ty = if coord_len == 1 {
        t.u32_
    } else {
        fb.module().ty(SType::Vector {
            elem: t.u32_,
            len: coord_len as u8,
        })?
    };
    let border = match taps.addressing {
        Addressing::Modes {
            address, border, ..
        } if address.contains(&TapAddress::Border) => Some(border_texel(fb, t, bits, border)?),
        Addressing::Modes { .. } => None,
        Addressing::Word { word, .. } => Some(word_border_texel(fb, t, bits, word)?),
    };
    let lod = ImageOperands {
        lod: Some(taps.level.unwrap_or(zero_u)),
        ..ImageOperands::default()
    };
    // The taps `i + d` of each axis, with their in-range conditions.
    let mut out = Vec::with_capacity(axes);
    for (axis, address) in &ax {
        let mut row = Vec::with_capacity(taps.span.len());
        for d in taps.span {
            row.push(tap(fb, t, axis, *d, *address)?);
        }
        out.push((axis.k, row));
    }
    Ok(Footprint {
        layer,
        coord_ty,
        border,
        lod,
        axes: out,
        clamped: Vec::new(),
    })
}

/// The field of `word` (a `u32`) at bit `shift`, `mask` wide once shifted down.
pub(super) fn word_field(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    word: SValue,
    shift: u32,
    mask: u32,
) -> BResult<SValue> {
    let sh = fb.scalar_value(t.u32_, u64::from(shift))?;
    let m = fb.scalar_value(t.u32_, u64::from(mask))?;
    let f = fb.binary(BinOp::ShiftRightLogical, word, sh)?;
    fb.binary(BinOp::BitwiseAnd, f, m)
}

/// The treatment of the texture bound at `texture` under the bicubic filter, read in the open
/// block: a slot's push field, which the consumer writes from the bound texture; or, of an argument
/// buffer's texture, the bits [`treatments`] holds for the format its resource ID's word names, with
/// the word's border texels, which are the ones the field holds (`docs/RESOURCE-ID.md`). Nil's word
/// is 0, which names no format: no bit, and its element's texels are zero.
pub(super) fn format_bits(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    texture: Bound,
) -> BResult<Bits> {
    let handle = match texture {
        Bound::Slot(texture) => {
            let Some(slot) = cx.plan.families.texture.slots.get(&texture) else {
                return Err(cx.fail(format!("texture slot {texture} is not planned")));
            };
            let field = PushField::BicubicTexels(slot.slot);
            return Ok(Bits(cx.push_field(fb, field)?));
        }
        Bound::Handle(handle) => handle,
    };
    let Some(table) = cx.decl.families.sampler.treatments else {
        return Err(cx.fail("the formats' bicubic treatments are not declared"));
    };
    let id = crate::lower::access::handle::heap_id(cx, fb, handle)?;
    let word = fb.composite_extract(id, &[1])?;
    let shift = fb.u32_value(TextureWord::PIXEL_FORMAT_SHIFT)?;
    let format = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
    // The program writes the ID: a format past the table's reads its last word's bits.
    let four = fb.u32_value(TREATMENTS_PER_WORD.trailing_zeros())?;
    let at = fb.binary(BinOp::ShiftRightLogical, format, four)?;
    let last = fb.u32_value(TREATMENT_WORDS as u32 - 1)?;
    let at = fb.glsl(GlslOp::UMin, &[at, last])?;
    let table = fb.module().global_value(table)?;
    let held = fb.access_chain(table, &[at])?;
    let held = fb.load(held, MemAccess::default())?;
    let lane = fb.u32_value(TREATMENTS_PER_WORD - 1)?;
    let lane = fb.binary(BinOp::BitwiseAnd, format, lane)?;
    let width = fb.u32_value(TREATMENT_BITS)?;
    let shift = fb.binary(BinOp::IMul, lane, width)?;
    let held = fb.binary(BinOp::ShiftRightLogical, held, shift)?;
    let mask = fb.u32_value((1 << TREATMENT_BITS) - 1)?;
    let class = fb.binary(BinOp::BitwiseAnd, held, mask)?;
    // The classes' four bits are the field's own, and the two of an extended-range format its
    // `EXTENDED` and `SRGB`.
    let classes = fb.u32_value(CLASSES)?;
    let own = fb.binary(BinOp::BitwiseAnd, class, classes)?;
    let coded = fb.binary(BinOp::BitwiseXor, class, own)?;
    let up = fb.u32_value(BicubicTexels::EXTENDED.trailing_zeros() - CLASSES.count_ones())?;
    let coded = fb.binary(BinOp::ShiftLeftLogical, coded, up)?;
    let bits = fb.binary(BinOp::BitwiseOr, own, coded)?;
    let texels = fb.u32_value(TextureWord::BORDER_TEXELS)?;
    let border = fb.binary(BinOp::BitwiseAnd, word, texels)?;
    let up = fb.u32_value(BicubicTexels::BORDER)?;
    let border = fb.binary(BinOp::ShiftLeftLogical, border, up)?;
    Ok(Bits(fb.binary(BinOp::BitwiseOr, bits, border)?))
}

/// The bits of a class the filter tests by the format alone.
const CLASSES: u32 =
    BicubicTexels::LINEAR | BicubicTexels::UNORM | BicubicTexels::SNORM | BicubicTexels::HALF;

/// The bits a format takes in [`treatments`], and how many formats a word holds.
const TREATMENT_BITS: u32 = 8;
const TREATMENTS_PER_WORD: u32 = 4;

/// The words of [`treatments`]: every pixel format's raw value is below four times as many.
const TREATMENT_WORDS: usize = 164;

/// The census words of an argument buffer's texture's format bits: the ID, the table's read and
/// the bits' arithmetic.
const FORMAT_WORDS: u32 = 160;

/// The census words of [`treatments`]' table: its elements, and at most so many different ones.
pub(super) const TREATMENTS_TABLE_WORDS: u32 = 2 * TREATMENT_WORDS as u32 + 64;

/// What Metal's bicubic filter does with each pixel format's texels
/// (`metal::bicubic::texels`), four formats a word by their raw values: a format's bits 0 to 3 its
/// class ([`CLASSES`]), 4 and 5 `EXTENDED` and `SRGB`. A format without a treatment has none, and
/// its texels' sum is the answer.
fn treatment_words() -> [u32; TREATMENT_WORDS] {
    let mut words = [0; TREATMENT_WORDS];
    for &pf in PixelFormat::ALL {
        let Some(texels) = crate::metal::bicubic::texels(pf) else {
            continue;
        };
        let coded = texels.0 & (BicubicTexels::EXTENDED | BicubicTexels::SRGB);
        let up = BicubicTexels::EXTENDED.trailing_zeros() - CLASSES.count_ones();
        let bits = texels.0 & CLASSES | coded >> up;
        let raw = pf.as_raw();
        let at = (raw / TREATMENTS_PER_WORD) as usize;
        if let Some(word) = words.get_mut(at) {
            *word |= bits << (raw % TREATMENTS_PER_WORD * TREATMENT_BITS);
        }
    }
    words
}

/// [`treatment_words`] in private memory, which a sample of an argument buffer's texture reads.
pub(super) fn treatments(mb: &mut ModuleBuilder) -> BResult<GlobalId> {
    let u32_ = mb.uint_ty(32)?;
    let words = treatment_words();
    let mut parts = Vec::with_capacity(words.len());
    for word in words {
        parts.push(mb.scalar_const(u32_, u64::from(word))?);
    }
    let len = mb.scalar_const(u32_, words.len() as u64)?;
    let ty = mb.ty(SType::Array {
        elem: u32_,
        len,
        stride: None,
    })?;
    let init = mb.constant(Constant::Composite {
        ty,
        parts: parts.into(),
    })?;
    mb.plain_global(StorageClass::Private, ty, Some(init))
}

/// The `vec4` texel the bicubic sample `s` of sampled image `si` (image facts `image`) reads
/// (module docs), its `half` result the device's narrowing of the `f32` sum.
pub(super) fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    si: SValue,
    image: CombinedImage,
    b: &Bicubic,
) -> BResult<SValue> {
    let img = fb.image(si)?;
    let coded = match b.texture {
        Bound::Slot(index) => {
            let slot = cx.plan.families.texture.slots.get(&index);
            slot.is_some_and(|slot| slot.coded)
                .then_some(Word::Slot(index))
        }
        // Depth and integer textures are no extended-range ones.
        Bound::Handle(_) if s.depth || cx.plan.families.access.heap_uncoded => None,
        Bound::Handle(handle) => Some(Word::Heap(crate::lower::access::handle::heap_value(
            cx, fb, handle,
        )?)),
    };
    let texels = match coded {
        Some(word) => Texels::Coded(img, word),
        None => Texels::Own(img),
    };
    let coded = coded.is_some();
    summed(cx, fb, s, (img, image), b, (texels, coded))
}

/// The bicubic sample `s` over the taps `texels` of an image of `img`'s size (image facts
/// `image`), clamped as an extended-range format's where `coded`.
pub(super) fn summed(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    (img, image): (SValue, CombinedImage),
    b: &Bicubic,
    (texels, coded): (Texels<'_>, bool),
) -> BResult<SValue> {
    let bits = format_bits(cx, fb, b.texture)?;
    let half = half_result(cx, s)?;
    let t = Tys::new(fb)?;
    let span = b.span();
    let taps = b.taps(span);
    let zero_u = fb.u32_value(0)?;
    let size = fb.query(ImageQuery::SizeLod(zero_u), img)?;
    let mut fp = footprint_on(cx, fb, &t, s, (size, image), bits, &taps)?;
    if let Texels::Planes(held, _) = texels {
        let edge = Bicubic {
            address: vec![TapAddress::Edge; b.address.len()],
            ..b.clone()
        };
        let edge = footprint_on(cx, fb, &t, s, (size, image), bits, &edge.taps(span))?;
        fp = edge_clamped(fb, held, &b.address, fp, edge)?;
    }
    let x = filter(cx, fb, (&t, &fp, size), b, bits, texels)?;
    let x = match coded {
        true => extended_clamped(fb, &t, bits, x)?,
        false => x,
    };
    narrowed(fb, x, half)
}

/// Footprint `fp` of a texture held as its planes `held`, under the address modes `address`: on each
/// axis where Metal clamps that texture's taps to the edge in place of the mode
/// (`planes::Held::clamps`), the fraction and the taps of `edge`, the same sample's footprint
/// clamped to the edge on every axis.
fn edge_clamped(
    fb: &mut FunctionBuilder<'_>,
    held: &planes::Held,
    address: &[TapAddress],
    mut fp: Footprint,
    edge: Footprint,
) -> BResult<Footprint> {
    let mut clamped = Vec::with_capacity(address.len());
    for ((address, axis), edge) in address.iter().zip(&mut fp.axes).zip(edge.axes) {
        let clamps = match address {
            TapAddress::Edge => Flag::Known(false),
            TapAddress::Border => held.clamps(fb, true)?,
            TapAddress::Repeat | TapAddress::Mirror => held.clamps(fb, false)?,
        };
        match clamps {
            Flag::Known(false) => {}
            Flag::Known(true) => *axis = edge,
            Flag::Read(clamps) => {
                axis.0 = fb.select(clamps, edge.0, axis.0)?;
                for (tap, edge) in axis.1.iter_mut().zip(edge.1) {
                    let inside = match tap.1 {
                        Some(inside) => Some(fb.binary(BinOp::LogicalOr, inside, clamps)?),
                        None => None,
                    };
                    *tap = (fb.select(clamps, edge.0, tap.0)?, inside);
                }
            }
        }
        clamped.push(clamps);
    }
    Ok(Footprint { clamped, ..fp })
}

/// The least and the greatest value a color lane of an extended-range format reads as, codes 0 and
/// 1023, through the signed sRGB transfer to a step of `1 / 8192` where `srgb`.
fn extended_bounds(srgb: bool) -> [f32; 2] {
    [0.0, 1023.0].map(|code: f64| {
        let linear = (code - 384.0) / 510.0;
        if !srgb {
            return linear as f32;
        }
        let decoded = ((linear.abs() + 0.055) / 1.055).powf(2.4);
        ((decoded * 8192.0).round() / 8192.0).copysign(linear) as f32
    })
}

/// The filter's sum `x` (a `vec4` of `f32`) under treatment `bits`: of an extended-range format
/// (`BicubicTexels::EXTENDED`) each lane clamped into what a texel of it can read as, a lane that
/// holds alpha into `[0, 1]`; else `x`. A lane holds alpha where its border texel is 1 for opaque
/// black.
fn extended_clamped(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    bits: Bits,
    x: SValue,
) -> BResult<SValue> {
    let srgb = bits.test(fb, t, BicubicTexels::SRGB)?;
    let [plain_least, plain_greatest] = extended_bounds(false);
    let [srgb_least, srgb_greatest] = extended_bounds(true);
    let bound = |fb: &mut FunctionBuilder<'_>, plain: f32, twin: f32, unit: f32| {
        let f =
            |fb: &mut FunctionBuilder<'_>, v: f32| fb.scalar_value(t.f32_, u64::from(v.to_bits()));
        let (plain, twin, unit) = (f(fb, plain)?, f(fb, twin)?, f(fb, unit)?);
        let color = fb.select(srgb, twin, plain)?;
        let mut lanes = Vec::with_capacity(4);
        for lane in 0..4 {
            let opaque_black = 1 << (BicubicTexels::BORDER + 3 * lane + 1);
            let alpha = bits.test(fb, t, opaque_black)?;
            lanes.push(fb.select(alpha, unit, color)?);
        }
        fb.composite_construct(t.vec4, &lanes)
    };
    let least = bound(fb, plain_least, srgb_least, 0.0)?;
    let greatest = bound(fb, plain_greatest, srgb_greatest, 1.0)?;
    let clamped = fb.glsl(GlslOp::FClamp, &[x, least, greatest])?;
    let extended = bits.test(fb, t, BicubicTexels::EXTENDED)?;
    let all = fb.module().ty(SType::Bool)?;
    let all = fb.module().ty(SType::Vector { elem: all, len: 4 })?;
    let extended = fb.composite_construct(all, &[extended; 4])?;
    fb.select(extended, clamped, x)
}

/// The `vec4` texel of the bicubic sample `s` shared by the arms of a switch-at-use (SEMANTICS
/// 1012): the footprint on the named candidate's level-0 size `size` (image facts `image`), its
/// format's bits `bits`, and its taps read by `c`'s arms.
pub(super) fn emit_shared(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    (size, image): (SValue, CombinedImage),
    b: &Bicubic,
    bits: SValue,
    c: &super::Candidates<'_>,
) -> BResult<SValue> {
    let half = half_result(cx, s)?;
    let t = Tys::new(fb)?;
    let span = b.span();
    let taps = b.taps(span);
    let bits = Bits(bits);
    let fp = footprint_on(cx, fb, &t, s, (size, image), bits, &taps)?;
    let x = filter(cx, fb, (&t, &fp, size), b, bits, Texels::Candidates(c))?;
    let x = match coded(cx, c).any {
        true => extended_clamped(fb, &t, bits, x)?,
        false => x,
    };
    narrowed(fb, x, half)
}

/// Whether the bicubic sample `s` has a `half` result.
pub(super) fn half_result(cx: &mut EmitCx<'_>, s: &Sampling) -> BResult<bool> {
    match s.texel.map(|f| f.conv) {
        Some(TexelConv::F32) => Ok(false),
        Some(TexelConv::F16) => Ok(true),
        _ => Err(cx.fail("a bicubic sample without a float texel form")),
    }
}

/// Texel `x` (a `vec4` of `f32`) as a sample's result holds it: the device's narrowing to `half`
/// where `half` (`arith::narrow::round`), else as it is.
pub(super) fn narrowed(fb: &mut FunctionBuilder<'_>, x: SValue, half: bool) -> BResult<SValue> {
    use crate::lower::arith::legal::{FloatFmt, Form, Held};
    if !half {
        return Ok(x);
    }
    let form = Form {
        held: Held::Float(FloatFmt::Half),
        lanes: 4,
    };
    crate::lower::arith::narrow::round(fb, form, x)
}

impl Bicubic {
    /// The taps `i + d` of each axis: `i .. i + 1` for a 1D texture's bilinear filter,
    /// `i - 1 .. i + 2` otherwise.
    pub(super) fn span(&self) -> &'static [i32] {
        if self.linear_only() {
            &[0, 1]
        } else {
            &[-1, 0, 1, 2]
        }
    }

    /// The taps the filter reads over `span`.
    pub(super) fn taps<'a>(&'a self, span: &'a [i32]) -> Taps<'a> {
        Taps {
            addressing: Addressing::Modes {
                address: &self.address,
                border: self.border,
                pixel: self.pixel,
            },
            offset: self.offset.as_deref(),
            span,
            base: TapBase::Quantized,
            level: None,
        }
    }
}

/// The filter's `f32` texel over footprint `fp` (types `t`) on a base level of `size` (the `uint`
/// lanes `ImageQuerySizeLod` gives), under the bound format's treatment `bits`, its taps read from
/// `texels` (module docs): the routines' sum in the device's arithmetic ([`routines`]).
pub(super) fn filter(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (t, fp, size): (&Tys, &Footprint, SValue),
    b: &Bicubic,
    bits: Bits,
    texels: Texels<'_>,
) -> BResult<SValue> {
    let mut axes = fp.axes.iter();
    let Some((kx, xtaps)) = axes.next() else {
        return Err(cx.fail("a bicubic sample without a plane axis"));
    };
    let kx = *kx;
    let vertical = axes.next().map(|(k, row)| (*k, row));
    let post = |_: &mut EmitCx<'_>, _: &mut FunctionBuilder<'_>, v: SValue| Ok(v);
    let flags = bits.value();
    let call = |fb: &mut FunctionBuilder<'_>, f, args: &[SValue]| -> BResult<SValue> {
        fb.call(f, args)?.ok_or_else(missing_routine)
    };
    let Some((ky, ytaps)) = vertical else {
        // A 1D texture: bilinear over taps `i` and `i + 1`, whatever the format.
        let Some(line) = cx.decl.families.sampler.bicubic_line else {
            return Err(cx.fail("a 1D bicubic sample without its routines"));
        };
        let sites: Vec<[Tap; 1]> = xtaps.iter().map(|x| [*x]).collect();
        let mut args = texels.fetch(cx, fb, (t, fp), &sites, &post)?;
        args.extend([kx, flags]);
        return call(fb, line.sum, &args);
    };
    let Some(plane) = cx.decl.families.sampler.bicubic_plane else {
        return Err(cx.fail("a 2D bicubic sample without its routines"));
    };
    let (&[x0, x1, x2, x3], &[y0, y1, y2, y3]) = (xtaps.as_slice(), ytaps.as_slice()) else {
        return Err(cx.fail("a 2D bicubic sample's footprint is not four taps square"));
    };
    // A level below four texels on either plane axis takes Metal's linear filter, and so does a
    // 32-bit float format (module docs).
    let w = fb.composite_extract(size, &[0])?;
    let h = fb.composite_extract(size, &[1])?;
    let least = fb.glsl(GlslOp::UMin, &[w, h])?;
    let four = fb.scalar_value(t.u32_, 4)?;
    let small = fb.binary(BinOp::ULessThan, least, four)?;
    let is_linear = bits.test(fb, t, BicubicTexels::LINEAR)?;
    let bilinear = fb.binary(BinOp::LogicalOr, small, is_linear)?;
    // A mirrored axis reads texel 1 at fraction 0 where Metal takes its bicubic sum (a level of
    // at least four texels each way, a format not filtered bilinearly), else the linear filter's
    // mirrored taps (module docs).
    let pinned = if b.address.contains(&TapAddress::Mirror) {
        Some(fb.unary(UnOp::LogicalNot, bilinear)?)
    } else {
        None
    };
    let pin = |fb: &mut FunctionBuilder<'_>, axis: usize, k: SValue, taps: [Tap; 4]| {
        let (Some(p), Some(TapAddress::Mirror)) = (pinned, b.address.get(axis)) else {
            return Ok((k, taps));
        };
        let p = match fp.clamped.get(axis) {
            None | Some(Flag::Known(false)) => p,
            Some(Flag::Known(true)) => return Ok((k, taps)),
            Some(Flag::Read(clamped)) => {
                let mirrors = fb.unary(UnOp::LogicalNot, *clamped)?;
                fb.binary(BinOp::LogicalAnd, p, mirrors)?
            }
        };
        let zero = fb.scalar_value(t.u32_, 0)?;
        let k = fb.select(p, zero, k)?;
        let mut out = taps;
        for (index, tap) in (0u64..).zip(out.iter_mut()) {
            let at = fb.scalar_value(t.u32_, index)?;
            tap.0 = fb.select(p, at, tap.0)?;
        }
        BResult::Ok((k, out))
    };
    let (kx, [x0, x1, x2, x3]) = pin(fb, 0, kx, [x0, x1, x2, x3])?;
    let (ky, [y0, y1, y2, y3]) = pin(fb, 1, ky, [y0, y1, y2, y3])?;
    // The footprint row by row (the `t` axis), each by column (the `s` axis).
    let mut sites = Vec::with_capacity(16);
    for y in [y0, y1, y2, y3] {
        for x in [x0, x1, x2, x3] {
            sites.push([x, y]);
        }
    }
    let mut args = texels.fetch(cx, fb, (t, fp), &sites, &post)?;
    // The bilinear filter's fractions: a small level's merged ones (an axis whose two inner taps
    // read one texel takes fraction 0), else the sample's own.
    let mkx = super::linear::merged(fb, t, kx, [x1, x2])?;
    let mky = super::linear::merged(fb, t, ky, [y1, y2])?;
    let lkx = fb.select(small, mkx, kx)?;
    let lky = fb.select(small, mky, ky)?;
    args.extend([kx, ky, lkx, lky, bilinear, flags]);
    call(fb, plane.sum, &args)
}

/// A routine call without a result: every routine returns its texel.
pub(super) fn missing_routine() -> BuildError {
    BuildError::Operand {
        op: crate::spv::Op::FunctionCall,
        rule: OperandRule::Callee,
    }
}

/// A fetch at a site without a tap: every site has one per plane axis.
pub(super) fn missing_tap() -> BuildError {
    BuildError::Operand {
        op: crate::spv::Op::ImageFetch,
        rule: OperandRule::Arity,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One axis clamping to zero beside one clamping to a colored border reads the sampler's one
    /// border color on both, as Metal does. AIR cannot spell the state (an axis coded 0 takes the
    /// sampler's one border color), so it is built here from a decoded bicubic sampler.
    #[test]
    fn zero_beside_a_colored_border_reads_the_border_color() {
        // Bicubic min and mag, no mip filter, normalized, clamp to zero on every axis.
        let zero = SamplerState::from_words([0x007b_ff00_0008_1400, 0]).expect("decodes");
        assert_eq!(zero.address_s, AddressMode::ClampToZero);
        assert!(check(&zero, ImageDim::D2, (false, false)).is_ok());
        for border in [BorderColor::OpaqueBlack, BorderColor::OpaqueWhite] {
            let colored = SamplerState {
                address_t: AddressMode::ClampToBorder,
                border_color: border,
                ..zero
            };
            assert!(check(&colored, ImageDim::D2, (false, false)).is_ok());
            let slot = Bound::Slot(0);
            let planned = plan(&colored, slot, ImageDim::D2, None).expect("planned");
            assert_eq!(planned.border, border);
            assert_eq!(planned.address, vec![TapAddress::Border; 2]);
        }
    }

    /// The table holds every pixel format, each as the word a texture slot of it pushes says.
    #[test]
    fn the_treatments_hold_every_format_as_a_slot_pushes_it() {
        let words = treatment_words();
        let mut treated = 0;
        for &pf in PixelFormat::ALL {
            let raw = pf.as_raw();
            let word = words[(raw / TREATMENTS_PER_WORD) as usize];
            let held = word >> (raw % TREATMENTS_PER_WORD * TREATMENT_BITS) & 0xff;
            let up = BicubicTexels::EXTENDED.trailing_zeros() - CLASSES.count_ones();
            let bits = held & CLASSES | (held & !CLASSES) << up;
            let tested = CLASSES | BicubicTexels::EXTENDED | BicubicTexels::SRGB;
            let pushed = crate::metal::bicubic::texels(pf).map_or(0, |t| t.0 & tested);
            assert_eq!(bits, pushed, "{pf:?}");
            treated += u32::from(bits != 0);
        }
        assert!(treated > 100, "{treated} formats have a treatment");
    }
}

//! Samples of a linear padded plane: Metal's nearest and linear filters, and its gathers, of an
//! `R10Unorm_X6` or `RG10Unorm_X12` texture, emulated by fetches of the raw texels its unsigned
//! image holds: a texture slot's (`LoweringInputs::extended_range`), and one reached through a
//! handle (`LoweringInputs::padded_handles`).
//!
//! **Why fetches on every device.** The image holds the texels' bytes in an unsigned integer
//! format, which no device filters, so the shader reads the taps and filters them itself. Every
//! other extended-range form's slot, and every other shape's, is refused where it is sampled
//! (`IdentityCause::TextureState`: the identity arrays hold no element of its type), after the
//! refusals of what Metal's answer is not measured for (`select::select_extended`).
//!
//! **Metal's answers** (an Apple M4 and an Apple M3 Max, byte-identical): a nearest sample is the
//! read of the texel at Metal's position, decoded (`extended_range::decode`, the device's
//! arithmetic). A linear sample's footprint is the other formats' (`linear`, the position quantized
//! to 1/256 of a texel, each tap addressed on its own, a border tap the sampler's border color
//! through the format's channels). Its sum is the device's: the four taps' decoded values blended
//! by its `FMix` at the fractions `k / 256` ([`filtered`]), a `half` result the device's narrowing
//! of the `f32` value. Metal sums the taps' codes exactly on the field's grid `4 · 1023`, each term
//! of the 2D product weights truncated onto `2^-4` of a step (every channel of 303,104 samples at
//! 256 x 256, and of 110,592 at each of 1298 x 1298, 300 x 77, 17 x 9 and 1 x 1 under
//! clamp-to-edge, normalized and pixel coordinates), which the device's arithmetic does not
//! reproduce: the sample records `PrecisionNote::BicubicFilterArithmetic`, the emulated filters'
//! note. A `float` gather of a component is the four taps of the linear footprint, each the texel
//! its read gives or the border texel through the format's channels, that component of each in
//! Vulkan's order `(x0, y1)`, `(x1, y1)`, `(x1, y0)`, `(x0, y0)` (an Apple M4 under macOS 27.0.1,
//! at 540 positions of an 8 x 4 texture). A slot's `half` gather is not measured, and is refused.
//!
//! **A runtime sampler** reads its pushed resource ID's word (`PushField::SlotGuestBase`): the
//! sample takes the word's minification filter where its level is above 0 before the texture's
//! levels clamp it, else its magnification filter ([`word_filter`], the rule of `level`); the taps
//! follow the word's address modes, border color, and coordinates. A `Cubic` filter's word is the
//! nearest filter's (`docs/RESOURCE-ID.md`). Anisotropy, which Metal leaves to the device, is not
//! reproduced: the sample is the isotropic one (`PrecisionNote::BicubicFilterArithmetic`).
//!
//! **A plane reached through a handle** (one level, unswizzled) takes the same filters from its
//! sampler's word, a constexpr sampler's the word of its state (`chroma::sampler_word`), in one
//! routine for each filter, gather, result type and offset shape (`routine::Padded`), which every
//! site calls with its handle. The site keeps the device's sample of its float image, implicit
//! derivatives and all, at the null element where the handle names a plane
//! (`texture::sampled_heap_element`).
//!
//! **Levels.** A plane has one level, which every mip filter and clamp selects. A runtime sampler's
//! level only chooses its filter. A constexpr sampler with a mip filter reads the level Metal's
//! rule reads (`level`: the level rounded to `half`, clamped into the sampler's clamp, a `half`
//! each bound, and the texture's levels): the level `L + 1` past half a level under a nearest one,
//! and under a linear one levels `L` and `L + 1` of the level clamped in `f32`, blended by the
//! device's `FMix` at its `f32` fraction where the second weighs anything, else level `L`'s sample.
//! The level is the explicit level or a kernel's bias (level 0 without either); a fragment
//! function's implicit level, shifted by its bias, and explicit gradients take Vulkan's level of
//! detail, which the shader computes (`log2` of the longer of the coordinate's gradients in texels
//! of the base level, on each plane axis), as Metal's level from derivatives is not measured: the
//! sample records `PrecisionNote::DeviceSampleLevel`. A gather reads the base level.
//!
//! **The routine** (`routine::Extended`). A texture slot's sample is one routine per shape: the
//! slot, form, sampler state, gather, mip filter, result type and the lanes of a constant texel
//! offset. Every sample of the shape calls it with what its site computes (the coordinate, the
//! level its mip filter reads at, a level from the fragment's derivatives or the sample's gradients
//! taken at the site, and the offset, which the routine places as the footprint places a constant
//! one), and the site keeps the status word, so each answer is the one the code written at the site
//! gave. Every device takes the routine, a kept routine declared `DontInline`: a driver that keeps
//! such a call a call compiles it once (a guest fragment's 49 two-plane samples, at the defaults on
//! the RTX 5080 Laptop GPU, took its variant from 446,777 words made in 7.1 to 9.6 s with the code
//! at each site to 259,809 words made in 2.8 to 4.8 s), and a driver that inlines every call
//! compiles a copy per sample either way. The known loss: on ANV (the Iris Xe) the routine made the
//! same variant in 18.0 to 18.3 s against the site code's 17.6 to 17.7 s, 2 to 3% slower to create.

use crate::air::abi::{BorderColor, MipFilter, SamplerState};
use crate::air::ir::ValueId;
use crate::lower::emit::EmitCx;
use crate::metal::bicubic::BicubicTexels;
use crate::metal::format::ExtendedRange;
use crate::metal::sampler::SamplerWord;
use crate::metal::texel_format::PackedTexels;
use crate::metal::{PixelFormat, TextureSwizzleChannels};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, FuncId, TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, ConvOp, DerivOp, GlslOp, ImageQuery};

use super::bicubic::{
    footprint_of_image, missing_routine, scalar, value, Addressing, Bits, Footprint, Tap,
    TapAddress, TapBase, Taps, Tys,
};
use super::routine::{Extended, Padded, PlaneTaps, Shape};
use super::{CombinedImage, Pixel, Sampling};

/// A sample of a linear padded plane's texture slot, emulated by fetches of its raw texels (module
/// docs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    /// The texture slot, whose variant binds [`form`](Self::form).
    pub texture: u32,
    pub form: ExtendedRange,
    /// The sampler's state the sample follows.
    pub state: State,
    /// A `float` gather of this component (0 to 3, red first) instead of a sample.
    pub gather: Option<u32>,
    /// The constant texel offset Metal applies, per plane axis.
    pub offset: Option<Vec<i32>>,
    /// The plane coordinate: two floats.
    pub coord: ValueId,
    /// The level the sample reads by its sampler's mip filter.
    pub level: Level,
    /// The result is `half`, else `float`.
    pub half: bool,
    /// The lowered type of the result (`{T, i8}`, its status word 0).
    pub result: DemoteTy,
}

/// The state of the sampler an extended-range sample follows.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum State {
    /// A constexpr sampler's, known at translation.
    Constant {
        /// Linear minification and magnification, else nearest.
        linear: bool,
        /// The addressing of the `s` and `t` axes.
        address: Vec<TapAddress>,
        /// The border color every axis clamping to zero or to the border reads.
        border: BorderColor,
        /// Pixel coordinates: the plane coordinate is already in texels.
        pixel: bool,
    },
    /// The runtime sampler in slot `sampler`: the word of its pushed resource ID
    /// (`PushField::SlotGuestBase`) states the filter, the address modes, the border color, and the
    /// coordinates.
    Slot { sampler: u32 },
}

/// The level an extended-range sample reads (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// The base level: a constexpr sampler without a mip filter, a gather, or a runtime sampler at
    /// level 0.
    Base,
    /// A constexpr sampler's mip filter and level clamp, at the level `at` names.
    Stated { stated: Stated, at: LevelAt },
    /// The base level through a runtime sampler: the level `at`
    /// names only chooses between the word's filters ([`word_filter`]).
    Filter { at: LevelAt },
}

impl Level {
    /// The mip filter the level is read by, without where the level comes from.
    pub(super) fn mip(&self) -> Mip {
        match *self {
            Level::Base => Mip::Base,
            Level::Stated { stated, .. } => Mip::Stated(stated),
            Level::Filter { .. } => Mip::Filter,
        }
    }
}

/// The mip filter an extended-range sample's level is read by ([`Level`] without its operand),
/// as its routine takes it (`routine::Extended`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mip {
    /// The base level.
    Base,
    /// A constexpr sampler's mip filter and level clamp.
    Stated(Stated),
    /// The base level, with a level that chooses the filter ([`Level::Filter`]).
    Filter,
}

/// A constexpr sampler's mip filter (linear, else nearest) and level clamp, the bounds `half`s'
/// values as `f32` bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Stated {
    pub linear: bool,
    pub min: u32,
    pub max: u32,
}

impl Stated {
    /// The mip filter and clamp of constexpr sampler `s`, whose mip filter is nearest or linear,
    /// sampling `form`; `None` where its sample is refused before its slot is: a linear mip filter
    /// of a two-plane form or of `RGB10A2Unorm_sRGB`, a level bias of the sampler's own, and an
    /// empty or NaN clamp.
    pub(super) fn of(s: &SamplerState, form: ExtendedRange) -> Option<Stated> {
        let (min, max) = (s.lod_min_clamp.to_f32(), s.lod_max_clamp.to_f32());
        if s.lod_bias.to_f32() != 0.0 || min.is_nan() || max.is_nan() || min > max {
            return None;
        }
        let linear = match s.mip_filter {
            MipFilter::Nearest => false,
            MipFilter::Linear if form.bfloat() || form.blends_levels() => true,
            _ => return None,
        };
        Some(Stated {
            linear,
            min: min.to_bits(),
            max: max.to_bits(),
        })
    }
}

/// Where a mipmapped extended-range sample's level comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelAt {
    /// An explicit level, or a kernel's bias (`None`: level 0).
    Explicit(Option<ValueId>),
    /// A fragment function's implicit level shifted by its bias, or explicit gradients `(dPdx,
    /// dPdy)`: Vulkan's level of detail, which the shader takes (module docs).
    Derived {
        bias: Option<ValueId>,
        grad: Option<(ValueId, ValueId)>,
    },
    /// An implicit level in an arm of a switch-at-use, whose bias the gradients the switch hoisted
    /// (`super::Hoist`) hold: their level of detail.
    Hoisted,
}

impl LevelAt {
    /// Whether the level is Vulkan's level of detail, from derivatives or gradients.
    pub(super) fn takes_slopes(self) -> bool {
        matches!(self, LevelAt::Derived { .. } | LevelAt::Hoisted)
    }

    /// Whether the fragment's implicit derivatives give it, at the sample or before its switch.
    fn implicit(self) -> bool {
        matches!(self, LevelAt::Derived { grad: None, .. } | LevelAt::Hoisted)
    }
}

impl Level {
    /// Where the level comes from, `None` for the base level.
    pub(super) fn at(self) -> Option<LevelAt> {
        match self {
            Level::Base => None,
            Level::Stated { at, .. } | Level::Filter { at } => Some(at),
        }
    }

    /// Whether the fragment's implicit derivatives choose the level.
    pub(super) fn implicit(self) -> bool {
        self.at().is_some_and(LevelAt::implicit)
    }
}

/// The plane axes a sample reads.
pub(super) const AXES: usize = 2;

/// The census words of a nearest sample's tap beyond its position: the size query, the floors, the
/// tap's addressing, the coordinate, the fetch, and the border's select.
pub(super) const NEAREST_WORDS: u32 = 192;

/// The census words of a runtime sampler's branch: the filter's test and the merge.
pub(super) const BRANCH_WORDS: u32 = 48;

impl Sample {
    /// The census name.
    pub(crate) fn name(&self) -> &'static str {
        if self.gather.is_some() {
            return "sampler.extended_range.gather";
        }
        match self.state {
            State::Constant { linear: true, .. } => "sampler.extended_range.linear",
            State::Constant { linear: false, .. } => "sampler.extended_range.nearest",
            State::Slot { .. } => "sampler.extended_range.runtime",
        }
    }

    /// The estimated words at the sample's site: the routine's call (`routine::Extended`, whose
    /// own words the module counts once, [`body_words`](Self::body_words)), a level from
    /// derivatives or gradients, and the status composite.
    pub(crate) fn words(&self) -> u32 {
        let derived = self.level.at().is_some_and(LevelAt::takes_slopes);
        super::routine::CALL_WORDS + if derived { DERIVED_WORDS } else { 0 } + 16
    }

    /// The estimated words of the sample's code (its routine's body): per filter it takes, each
    /// axis's position (which a pixel coordinate does not take, and which a runtime sampler's word
    /// adds its mode to), the footprint and its taps' addressing (a runtime sampler's under every
    /// mode), the fetches and their decodes, and Metal's offset rule on each lane of an offset; a
    /// runtime sampler's word's tests and its branch.
    pub(crate) fn body_words(&self) -> u32 {
        let axes = AXES as u32;
        let decode = crate::lower::arith::extended_range::DECODE_WORDS;
        // A routine places its call's offset on each of its lanes (the site code, each lane off
        // zero).
        let moved = self.offset.as_deref().map_or(0, |o| o.len() as u32);
        let offset = moved * super::position::OFFSET_RULE_WORDS;
        // The footprint's four taps, each decoded.
        let linear = super::linear::PLANE_WORDS + 4 * decode + offset;
        let nearest = NEAREST_WORDS + decode + offset;
        let position = axes * super::position::POSITION_WORDS;
        let word = position + axes * super::position::MODE_POSITION_WORDS;
        let taps = axes * super::linear::WORD_TAP_WORDS;
        // A gather's footprint and four decodes under its addressing.
        if self.gather.is_some() {
            let addressing = match &self.state {
                State::Constant { pixel: true, .. } => 0,
                State::Constant { pixel: false, .. } => position,
                State::Slot { .. } => super::linear::WORD_WORDS + word + 2 * taps,
            };
            return linear + addressing;
        }
        let filters = match &self.state {
            State::Constant {
                linear: filtered,
                pixel,
                ..
            } => {
                let filter = if *filtered { linear } else { nearest };
                filter + if *pixel { 0 } else { position }
            }
            State::Slot { .. } => {
                super::linear::WORD_WORDS
                    + BRANCH_WORDS
                    + (linear + word + 2 * taps)
                    + (nearest + word + taps)
            }
        };
        let (level, blends) = self.level_words();
        let filters = match blends {
            // The two levels' filters and the one level's, the blend and the branch.
            true => 3 * filters + BLEND_WORDS + BRANCH_WORDS,
            false => filters,
        };
        filters + level
    }

    /// The estimated words of the sample's level ([`Level`]) in its routine: its arithmetic
    /// (`level::LEVEL_WORDS`), and whether it may blend two levels' filters.
    /// A level from derivatives or gradients is its site's ([`words`](Self::words)).
    fn level_words(&self) -> (u32, bool) {
        let blends = match self.level {
            Level::Base | Level::Filter { .. } => return (0, false),
            Level::Stated { stated, .. } => stated.linear,
        };
        let pair = if blends { super::level::LEVEL_WORDS } else { 0 };
        (super::level::LEVEL_WORDS + pair, blends)
    }
}

/// The census words of a level from derivatives or gradients: the derivatives, the size query
/// and its conversion, the gradients' lengths, their maximum and `log2`, and the bias.
const DERIVED_WORDS: u32 = 128;

/// The census words of the levels' blend: the weight's test, its broadcast and the `FMix`.
const BLEND_WORDS: u32 = 24;

/// What a sample's fetches read: the slot's image (image facts `image`), the format's bits for
/// the exact routine and the border texel ([`flags`]), and how its raw texels decode.
pub(super) struct Texture {
    pub img: SValue,
    pub image: CombinedImage,
    pub form: ExtendedRange,
    pub flags: SValue,
}

/// Where a sample reads: its plane coordinate (two floats), the
/// constant texel offset Metal applies, per plane axis (a heap element's), or a routine's call's
/// value of it (`passed`: an `int` or `ivecN` of `N` plane axes, `bicubic::At::offset`), the level
/// its taps are fetched from (a `u32`; `None`: the base level), and whether its result is `half`.
#[derive(Clone, Copy)]
pub(super) struct At<'a> {
    pub coord: SValue,
    pub offset: Option<&'a [i32]>,
    pub passed: Option<(SValue, u8)>,
    pub level: Option<SValue>,
    pub half: bool,
}

/// The texel of extended-range sample `e` in the open block, with its status word 0 (module
/// docs): its shape's routine's value (`routine::Extended`), called with the coordinate
/// and the level its mip filter reads at, each taken in the sample's own position (a level
/// from derivatives or gradients too, so no implicit derivative crosses a call).
pub(crate) fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    e: &Sample,
    grads: Option<(SValue, SValue)>,
) -> BResult<SValue> {
    let coord = cx.operand(fb, e.coord)?;
    let level = match e.level.at() {
        None => None,
        Some(at) => Some(level_at(cx, fb, e, (coord, grads), at)?),
    };
    // A constant texel offset is the call's value, so the samples at every offset call one
    // routine.
    let offset = match &e.offset {
        Some(k) => Some(super::emit::const_offset(fb, k)?),
        None => None,
    };
    let mut args = vec![coord];
    args.extend(level);
    args.extend(offset);
    let mut tys = Vec::with_capacity(args.len());
    for &v in &args {
        tys.push(fb.value_ty(v)?);
    }
    let shape = Shape::Extended(Box::new(Extended::of(e)));
    let f = match cx.sampling.get(&shape, &tys) {
        Some(f) => f,
        None => {
            let Shape::Extended(r) = &shape else {
                return Err(cx.fail("missing extended-range sampler shape"));
            };
            let mut rcx = cx.for_new_function();
            let made = define(&mut rcx, fb.module(), r, &tys);
            cx.adopt(rcx);
            let f = made?;
            cx.sampling.insert(shape, tys, f);
            f
        }
    };
    let x = fb.call(f, &args)?.ok_or_else(missing_routine)?;
    crate::lower::texture::with_word(cx, fb, &e.result, x, None)
}

/// The level sample `e` (its coordinate `coord`) reads at, as its sampler's mip filter takes it:
/// its explicit level or a kernel's bias (level 0 without either), or Vulkan's level of detail
/// from the fragment's derivatives or the sample's gradients ([`derived_level`]).
fn level_at(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    e: &Sample,
    (coord, grads): (SValue, Option<(SValue, SValue)>),
    at: LevelAt,
) -> BResult<SValue> {
    let t = Tys::new(fb)?;
    match at {
        LevelAt::Explicit(Some(v)) => cx.operand(fb, v),
        LevelAt::Explicit(None) => {
            let z = scalar(fb, t.f32_, 0)?;
            value(fb, z)
        }
        LevelAt::Derived { bias, grad } => {
            let (_, img) = crate::lower::texture::slot_image(cx, fb, e.texture)?;
            let grad = match grad {
                Some((dx, dy)) => (cx.operand(fb, dx)?, cx.operand(fb, dy)?),
                None => (
                    fb.derivative(DerivOp::DPdx, coord)?,
                    fb.derivative(DerivOp::DPdy, coord)?,
                ),
            };
            let bias = match bias {
                Some(b) => Some(cx.operand(fb, b)?),
                None => None,
            };
            derived_level(fb, &t, (AXES as u8, img), grad, bias)
        }
        LevelAt::Hoisted => {
            let Some(grad) = grads else {
                return Err(cx.fail("a hoisted level without its switch's gradients"));
            };
            let (_, img) = crate::lower::texture::slot_image(cx, fb, e.texture)?;
            derived_level(fb, &t, (AXES as u8, img), grad, None)
        }
    }
}

/// Define the routine of extended-range sample shape `r` (`routine::Extended`) in `mb`, its
/// parameters of types `tys` in [`emit`]'s order: the texel the sample's code gave at its site,
/// read from `r`'s slot.
fn define(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    r: &Extended,
    tys: &[TypeId],
) -> BResult<FuncId> {
    let f32_ = mb.ty(crate::spirv::ir::Type::Float { width: 32 })?;
    let ret = mb.ty(crate::spirv::ir::Type::Vector { elem: f32_, len: 4 })?;
    let mut fb = mb.kept_routine(ret)?;
    let mut params = Vec::with_capacity(tys.len());
    for &ty in tys {
        params.push(fb.param(ty)?);
    }
    let leveled = r.level != Mip::Base;
    let want = 1 + usize::from(leveled) + usize::from(r.offset.is_some());
    if params.len() != want {
        return Err(cx.fail("an extended-range routine without its parameters"));
    }
    let mut params = params.into_iter();
    let Some(coord) = params.next() else {
        return Err(cx.fail("an extended-range routine without its coordinate"));
    };
    let level = leveled.then(|| params.next()).flatten();
    let passed = match r.offset {
        Some(lanes) => params.next().map(|v| (v, lanes)),
        None => None,
    };
    let x = sampled(cx, &mut fb, r, (coord, level), passed)?;
    fb.ret(Some(x))?;
    fb.finish()
}

/// The census words the sample of a padded plane reached through a handle adds at its site beside
/// its routine's call: the handle's test, the null element's select, the level and the filter it
/// chooses, and the branch.
pub(super) const PADDED_SITE_WORDS: u32 = DERIVED_WORDS + 128;

/// The census words of routine `r`'s body: the plane's element, its channels' select, and the
/// taps of its gather or filters, each addressed by the sampler's word and decoded.
pub(super) fn padded_words(r: Padded) -> u32 {
    let decode = crate::lower::arith::extended_range::DECODE_WORDS;
    let position = 2
        * (super::position::POSITION_WORDS
            + super::position::MODE_POSITION_WORDS
            + super::position::OFFSET_RULE_WORDS);
    let tap = 2 * super::linear::WORD_TAP_WORDS;
    let quad = super::linear::PLANE_WORDS + 4 * decode + position + 2 * tap;
    let nearest = NEAREST_WORDS + decode + position + tap;
    let taps = match r.taps {
        PlaneTaps::Gather(_) | PlaneTaps::Linear => quad,
        PlaneTaps::Nearest => nearest,
        PlaneTaps::Either => quad + BRANCH_WORDS + nearest,
    };
    96 + super::linear::WORD_WORDS + taps
}

/// The gradients of a sample that takes its level from them, and the bias it adds.
#[derive(Clone, Copy)]
pub(super) struct Slopes {
    grad: (SValue, SValue),
    bias: Option<SValue>,
}

/// The gradients the filter of padded sampling `s` follows, taken in the sample's own position
/// (an implicit derivative needs the fragment's uniform control flow): the sample's own, `grads`
/// where its switch-at-use hoisted them, or the fragment's derivatives of its coordinate. `None`
/// where its sampler has one filter, or its level is explicit.
pub(super) fn padded_slopes(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    grads: Option<(SValue, SValue)>,
) -> BResult<Option<Slopes>> {
    use super::{Lod, SampleOp};
    let (Some(PlaneTaps::Either), SampleOp::Sample { lod, .. }) = (s.padded, &s.op) else {
        return Ok(None);
    };
    Ok(match *lod {
        Lod::Implicit { bias, .. } => {
            let coord = cx.operand(fb, s.coord)?;
            let bias = match bias {
                Some(b) => {
                    let b = cx.operand(fb, b)?;
                    Some(super::emit::metal_bias(fb, b)?)
                }
                None => None,
            };
            Some(Slopes {
                grad: (
                    fb.derivative(DerivOp::DPdx, coord)?,
                    fb.derivative(DerivOp::DPdy, coord)?,
                ),
                bias,
            })
        }
        Lod::Grad(dx, dy) => Some(Slopes {
            grad: (cx.operand(fb, dx)?, cx.operand(fb, dy)?),
            bias: None,
        }),
        Lod::Hoisted => grads.map(|grad| Slopes { grad, bias: None }),
        Lod::Level(_) | Lod::Base { .. } | Lod::CubeGrad(..) => None,
    })
}

/// The sample, gather or pixel fetch `s` of the padded plane its handle `h` of heap group `group`
/// names, its filter following `slopes` ([`padded_slopes`]): its shape's routine's value
/// (module docs), in the open block of the site's branch.
pub(super) fn padded_sample(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    (group, h): (u32, SValue),
    slopes: Option<Slopes>,
) -> BResult<SValue> {
    use super::{chroma, Lod, SampleOp};
    use crate::lower::texture::{padded_image, TexelConv};
    let Some(taps) = s.padded else {
        return Err(cx.fail("a padded sample without its taps"));
    };
    let offset = match &s.op {
        SampleOp::Sample { offset, .. }
        | SampleOp::PixelFetch { offset }
        | SampleOp::Gather { offset, .. } => offset,
        _ => return Err(cx.fail("a padded sampling of another operation")),
    };
    let t = Tys::new(fb)?;
    let word = match chroma::sampler_word(cx, fb, s)? {
        chroma::Word::Read(v) => v,
        chroma::Word::Known(w) => {
            let w = scalar(fb, t.u32_, u64::from(w))?;
            value(fb, w)?
        }
    };
    let mut args = vec![h, cx.operand(fb, s.coord)?, word];
    if let (PlaneTaps::Either, SampleOp::Sample { lod, min_lod, .. }) = (taps, &s.op) {
        let level = match (slopes, *lod) {
            (Some(Slopes { grad, bias }), _) => {
                let (_, img) = padded_image(cx, fb, group, h)?;
                Some(derived_level(fb, &t, (AXES as u8, img), grad, bias)?)
            }
            (None, Lod::Level(Some(l))) => Some(cx.operand(fb, l)?),
            (None, Lod::Base { bias, min }) => Some(super::emit::base_level(cx, fb, bias, min)?),
            _ => None,
        };
        let level = match (level, *min_lod) {
            (Some(l), Some(min)) => {
                let min = cx.operand(fb, min)?;
                Some(fb.glsl(GlslOp::FMax, &[l, min])?)
            }
            (l, _) => l,
        };
        args.push(word_filter(fb, &t, word, level)?);
    }
    let (constant, dynamic) = chroma::offsets(cx, fb, offset.as_ref(), AXES as u8)?;
    if let Some(k) = constant {
        args.push(super::emit::const_offset(fb, k)?);
    }
    args.extend(dynamic.map(|(v, _)| v));
    let mut tys = Vec::with_capacity(args.len());
    for &v in &args {
        tys.push(fb.value_ty(v)?);
    }
    let r = Padded {
        taps,
        half: s.texel.is_some_and(|v| v.conv == TexelConv::F16),
        offset: offset.is_some(),
    };
    let shape = Shape::Padded(r);
    let f = match cx.sampling.get(&shape, &tys) {
        Some(f) => f,
        None => {
            let mut rcx = cx.for_new_function();
            let made = define_padded(&mut rcx, fb.module(), (r, group), &tys);
            cx.adopt(rcx);
            let f = made?;
            cx.sampling.insert(shape, tys, f);
            f
        }
    };
    let x = fb.call(f, &args)?.ok_or_else(missing_routine)?;
    crate::lower::texture::with_word(cx, fb, &s.result, x, None)
}

/// Define routine `r` ([`Padded`]) in `mb`, its parameters of types `tys` in [`padded_sample`]'s
/// order. Every group a padded plane is reached through declares the one unsigned array, so
/// `group` is any of them.
fn define_padded(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    (r, group): (Padded, u32),
    tys: &[TypeId],
) -> BResult<FuncId> {
    let f32_ = mb.ty(crate::spirv::ir::Type::Float { width: 32 })?;
    let ret = mb.ty(crate::spirv::ir::Type::Vector { elem: f32_, len: 4 })?;
    let mut fb = mb.kept_routine(ret)?;
    let mut params = Vec::with_capacity(tys.len());
    for &ty in tys {
        params.push(fb.param(ty)?);
    }
    let x = padded_value(cx, &mut fb, (r, group), &params)?;
    fb.ret(Some(x))?;
    fb.finish()
}

/// The value of routine `r` ([`Padded`]) at its parameters `params`, in the open block.
fn padded_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (r, group): (Padded, u32),
    params: &[SValue],
) -> BResult<SValue> {
    let chosen = r.taps == PlaneTaps::Either;
    let want = 3 + usize::from(chosen) + usize::from(r.offset);
    let (&[h, coord, word], rest) = match params.split_first_chunk::<3>() {
        Some(split) if params.len() == want => split,
        _ => return Err(cx.fail("a padded plane's routine without its parameters")),
    };
    let linear = rest.first().copied().filter(|_| chosen);
    let passed = rest.last().filter(|_| r.offset).map(|&v| (v, AXES as u8));
    let t = Tys::new(fb)?;
    let (decl, img) = crate::lower::texture::padded_image(cx, fb, group, h)?;
    // Which channels the plane has decides its border texels alone: the image of a one-channel
    // plane reads a green of 0, which is its decoded texel's.
    let green = scalar(fb, t.u32_, u64::from(crate::lower::texture::PADDED_GREEN))?;
    let green = value(fb, green)?;
    let have = fb.binary(BinOp::BitwiseAnd, h, green)?;
    let rg = fb.binary(BinOp::IEqual, have, green)?;
    let form = ExtendedRange::Rg10X12;
    let both = scalar(fb, t.u32_, u64::from(flags(true)))?;
    let one = scalar(fb, t.u32_, u64::from(flags(false)))?;
    let (both, one) = (value(fb, both)?, value(fb, one)?);
    let tex = Texture {
        img,
        form,
        flags: fb.select(rg, both, one)?,
        image: CombinedImage {
            plane: AXES as u8,
            arrayed: false,
            texel: decl.texel,
        },
    };
    let at = At {
        coord,
        offset: None,
        passed,
        level: None,
        half: r.half,
    };
    let addressing = Addressing::Word { word, axes: AXES };
    match (r.taps, linear) {
        (PlaneTaps::Gather(c), _) => gathered(cx, fb, &t, &at, &tex, addressing, c),
        (PlaneTaps::Nearest, _) => nearest(cx, fb, &t, &at, &tex, addressing),
        (PlaneTaps::Linear, _) => filtered(cx, fb, &t, &at, &tex, addressing),
        (PlaneTaps::Either, Some(linear)) => either(cx, fb, &t, &at, &tex, (linear, addressing)),
        (PlaneTaps::Either, None) => Err(cx.fail("a padded plane's routine without its filter")),
    }
}

/// The texel of extended-range sample shape `r` at coordinate `coord` and the level `level` its mip
/// filter reads at (module docs), in the open block of its routine: its texel offset the routine's
/// call's value (`passed`).
fn sampled(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    r: &Extended,
    (coord, level): (SValue, Option<SValue>),
    passed: Option<(SValue, u8)>,
) -> BResult<SValue> {
    let (decl, img) = crate::lower::texture::slot_image(cx, fb, r.texture)?;
    let t = Tys::new(fb)?;
    let flags = flags(r.form == ExtendedRange::Rg10X12);
    let flags = scalar(fb, t.u32_, u64::from(flags))?;
    let tex = Texture {
        img,
        image: CombinedImage {
            plane: AXES as u8,
            arrayed: false,
            texel: decl.texel,
        },
        form: r.form,
        flags: value(fb, flags)?,
    };
    let at = At {
        coord,
        offset: None,
        passed,
        level: None,
        half: r.half,
    };
    // A gather follows no filter.
    if let Some(component) = r.gather {
        let addressing = match &r.state {
            State::Constant {
                address,
                border,
                pixel,
                ..
            } => Addressing::Modes {
                address,
                border: *border,
                pixel: *pixel,
            },
            State::Slot { sampler } => {
                let word = super::emit::sampler_word(cx, fb, Pixel::Spec(*sampler))?;
                Addressing::Word { word, axes: AXES }
            }
        };
        return gathered(cx, fb, &t, &at, &tex, addressing, component);
    }
    let x = match levels(cx, fb, &t, r, level, &tex)? {
        None => filters(cx, fb, &t, &at, &tex, (&r.state, level))?,
        Some(Levels { first, blend: None }) => {
            let at = At {
                level: Some(first),
                ..at
            };
            filters(cx, fb, &t, &at, &tex, (&r.state, level))?
        }
        // A linear mip filter's two levels, blended by the device's `FMix` where the second
        // weighs anything.
        Some(Levels {
            first,
            blend: Some((second, weight)),
        }) => {
            let zero = scalar(fb, t.f32_, 0)?;
            let zero = value(fb, zero)?;
            let blends = fb.binary(BinOp::FOrdNotEqual, weight, zero)?;
            let (t, tex, state) = (&t, &tex, &r.state);
            let both: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
                let mut x = [first, second].map(|taps| At {
                    level: Some(taps),
                    half: false,
                    ..at
                });
                for at in &mut x {
                    at.coord = filters(cx, fb, t, at, tex, (state, level))?;
                }
                let [a, b] = x.map(|at| at.coord);
                let w = fb.composite_construct(t.vec4, &[weight; 4])?;
                let x = fb.glsl(GlslOp::FMix, &[a, b, w])?;
                let x = super::bicubic::narrowed(fb, x, at.half)?;
                Ok(ArmEnd::FallThrough(vec![x]))
            });
            let one: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
                let at = At {
                    level: Some(first),
                    ..at
                };
                let x = filters(cx, fb, t, &at, tex, (state, level))?;
                Ok(ArmEnd::FallThrough(vec![x]))
            });
            let Merged(merged) = fb.if_(cx, blends, both, Some(one))?;
            match merged[..] {
                [x] => x,
                _ => return Err(cx.fail("an extended-range sample's levels without their texel")),
            }
        }
    };
    Ok(x)
}

/// The footprint over `taps` of the sample at `at` of `tex`, the border color seen through the
/// channels `bits` state: its size the image's query of the taps' level.
fn footprint_of(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    at: &At<'_>,
    tex: &Texture,
    bits: Bits,
    taps: &Taps<'_>,
) -> BResult<Footprint> {
    footprint_of_image(
        fb,
        t,
        (at.coord, None, at.passed),
        (tex.img, tex.image),
        bits,
        taps,
    )
}

/// The filtered texel at `at` of `tex` by `state`: a constexpr sampler's linear or
/// nearest filter, or the filter a runtime sampler's word states at the sample's level `level`
/// ([`word_filter`]).
pub(super) fn filters(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    at: &At<'_>,
    tex: &Texture,
    (state, level): (&State, Option<SValue>),
) -> BResult<SValue> {
    match state {
        State::Constant {
            linear,
            address,
            border,
            pixel,
        } => {
            let addressing = Addressing::Modes {
                address,
                border: *border,
                pixel: *pixel,
            };
            match linear {
                true => filtered(cx, fb, t, at, tex, addressing),
                false => nearest(cx, fb, t, at, tex, addressing),
            }
        }
        State::Slot { sampler } => {
            let word = super::emit::sampler_word(cx, fb, Pixel::Spec(*sampler))?;
            let addressing = Addressing::Word { word, axes: AXES };
            let linear = word_filter(fb, t, word, level)?;
            either(cx, fb, t, at, tex, (linear, addressing))
        }
    }
}

/// The linear sample at `at` of `tex` where `linear` (a `bool`), else the nearest one.
fn either(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    at: &At<'_>,
    tex: &Texture,
    (linear, addressing): (SValue, Addressing<'_>),
) -> BResult<SValue> {
    let filtered: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let x = filtered(cx, fb, t, at, tex, addressing)?;
        Ok(ArmEnd::FallThrough(vec![x]))
    });
    let nearest: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let x = nearest(cx, fb, t, at, tex, addressing)?;
        Ok(ArmEnd::FallThrough(vec![x]))
    });
    let Merged(merged) = fb.if_(cx, linear, filtered, Some(nearest))?;
    match merged[..] {
        [x] => Ok(x),
        _ => Err(cx.fail("an extended-range sample's branch without its texel")),
    }
}

/// The levels a mipmapped sample reads (module docs): the level (a `u32`), and under a linear mip
/// filter the next one (a `u32`, the last level past it) with its weight (an `f32`, the clamped
/// level's fraction; 0 where the sample reads one level).
struct Levels {
    first: SValue,
    blend: Option<(SValue, SValue)>,
}

/// The levels sample shape `r` of `tex` reads by its sampler's mip filter at level `x` (module
/// docs, [`level_at`]), or `None` for the base level ([`Mip::Base`], [`Mip::Filter`]).
fn levels(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    r: &Extended,
    x: Option<SValue>,
    tex: &Texture,
) -> BResult<Option<Levels>> {
    let Mip::Stated(stated) = r.level else {
        return Ok(None);
    };
    let Some(x) = x else {
        return Err(cx.fail("an extended-range sample's mip filter without its level"));
    };
    let count = fb.query(ImageQuery::Levels, tex.img)?;
    let one = scalar(fb, t.u32_, 1)?;
    let one = value(fb, one)?;
    let last = fb.binary(BinOp::ISub, count, one)?;
    let last_f = fb.convert(ConvOp::ConvertUToF, last, t.f32_)?;
    let min = scalar(fb, t.f32_, u64::from(stated.min))?;
    let min = value(fb, min)?;
    let max = scalar(fb, t.f32_, u64::from(stated.max))?;
    let max = value(fb, max)?;
    if !stated.linear {
        let grid = super::level::clamped_on_grid(fb, x, (min, Some(max)), last_f)?;
        let n = super::level::nearest_on_grid(fb, grid)?;
        return Ok(Some(Levels {
            first: fb.convert(ConvOp::ConvertFToU, n, t.u32_)?,
            blend: None,
        }));
    }
    // A linear mip filter's two levels and the next one's weight: the level clamped into the
    // sampler's clamp and the texture's levels, in `f32`, its floor and fraction.
    let h = fb.glsl(GlslOp::NMax, &[x, min])?;
    let h = fb.glsl(GlslOp::NMin, &[h, max])?;
    let zero = scalar(fb, t.f32_, 0)?;
    let zero = value(fb, zero)?;
    let h = fb.glsl(GlslOp::NMax, &[h, zero])?;
    let h = fb.glsl(GlslOp::NMin, &[h, last_f])?;
    let l = fb.glsl(GlslOp::Floor, &[h])?;
    let weight = fb.binary(BinOp::FSub, h, l)?;
    let first = fb.convert(ConvOp::ConvertFToU, l, t.u32_)?;
    let next = fb.binary(BinOp::IAdd, first, one)?;
    let next = fb.glsl(GlslOp::UMin, &[next, last])?;
    Ok(Some(Levels {
        first,
        blend: Some((next, weight)),
    }))
}

/// Vulkan's level of detail of a sample of `axes` plane axes of image `img` whose coordinate has
/// the gradients `(dx, dy)` (module docs): `log2` of the longer of the two in texels of the base
/// level, plus `bias`.
pub(super) fn derived_level(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (axes, img): (u8, SValue),
    (dx, dy): (SValue, SValue),
    bias: Option<SValue>,
) -> BResult<SValue> {
    let zero = scalar(fb, t.u32_, 0)?;
    let zero = value(fb, zero)?;
    let size = fb.query(ImageQuery::SizeLod(zero), img)?;
    // The plane axes' sizes (a 2D array's layer count left out).
    let mut scaled = Vec::with_capacity(usize::from(axes));
    for lane in 0..u32::from(axes) {
        let n = fb.composite_extract(size, &[lane])?;
        scaled.push(fb.convert(ConvOp::ConvertUToF, n, t.f32_)?);
    }
    let vec = fb.module().ty(crate::spirv::ir::Type::Vector {
        elem: t.f32_,
        len: axes,
    })?;
    let size = fb.composite_construct(vec, &scaled)?;
    let gx = fb.binary(BinOp::FMul, dx, size)?;
    let gy = fb.binary(BinOp::FMul, dy, size)?;
    let gx = fb.glsl(GlslOp::Length, &[gx])?;
    let gy = fb.glsl(GlslOp::Length, &[gy])?;
    let rho = fb.glsl(GlslOp::FMax, &[gx, gy])?;
    let lambda = fb.glsl(GlslOp::Log2, &[rho])?;
    match bias {
        Some(b) => fb.binary(BinOp::FAdd, lambda, b),
        None => Ok(lambda),
    }
}

/// The linear sample at `at` of `tex` under `addressing`: the device's `FMix` of the four taps'
/// decoded values by the fractions `k / 256`, a merged axis's fraction taken as 0; its `half`
/// result the device's narrowing.
pub(super) fn filtered(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    at: &At<'_>,
    tex: &Texture,
    addressing: Addressing<'_>,
) -> BResult<SValue> {
    let [t00, t01, t10, t11, kx, ky] = quad_taps(cx, fb, t, at, tex, addressing)?;
    let fx = fraction(fb, t, kx)?;
    let fy = fraction(fb, t, ky)?;
    let x = bilinear(fb, [t00, t01, t10, t11], (fx, fy))?;
    super::bicubic::narrowed(fb, x, at.half)
}

/// The fraction `k / 256` of `k` (a `u32`, below 256) in every lane of a `vec4`, exact.
pub(super) fn fraction(fb: &mut FunctionBuilder<'_>, t: &Tys, k: SValue) -> BResult<SValue> {
    let x = fb.convert(ConvOp::ConvertUToF, k, t.f32_)?;
    let step = scalar(fb, t.f32_, u64::from((1f32 / 256.0).to_bits()))?;
    let step = value(fb, step)?;
    let f = fb.binary(BinOp::FMul, x, step)?;
    fb.composite_construct(t.vec4, &[f; 4])
}

/// The device's bilinear filter of taps `(i, j)`, `(i + 1, j)`, `(i, j + 1)`, `(i + 1, j + 1)` by
/// the fractions `fx` and `fy` (`vec4`s): `FMix` along the `s` axis, then the `t` axis.
pub(super) fn bilinear(
    fb: &mut FunctionBuilder<'_>,
    [t00, t01, t10, t11]: [SValue; 4],
    (fx, fy): (SValue, SValue),
) -> BResult<SValue> {
    let top = fb.glsl(GlslOp::FMix, &[t00, t01, fx])?;
    let bottom = fb.glsl(GlslOp::FMix, &[t10, t11, fx])?;
    fb.glsl(GlslOp::FMix, &[top, bottom, fy])
}

/// The linear footprint at `at` of `tex` under `addressing`: its four taps' decoded values (or the
/// border texel), `(i, j)`, `(i + 1, j)`, `(i, j + 1)`, `(i + 1, j + 1)`, and the fractions `kx`,
/// `ky` in 256ths, a merged axis's 0.
fn quad_taps(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    at: &At<'_>,
    tex: &Texture,
    addressing: Addressing<'_>,
) -> BResult<[SValue; 6]> {
    let taps = Taps {
        addressing,
        offset: at.offset,
        span: &[0, 1],
        base: TapBase::Quantized,
        level: at.level,
    };
    let fp = footprint_of(fb, t, at, tex, Bits(tex.flags), &taps)?;
    let [(kx, xs), (ky, ys)] = &fp.axes[..] else {
        return Err(cx.fail("an extended-range linear sample without two plane axes"));
    };
    let (&[x0, x1], &[y0, y1]) = (xs.as_slice(), ys.as_slice()) else {
        return Err(cx.fail("an extended-range linear axis without two taps"));
    };
    let (kx, ky) = (*kx, *ky);
    let mut out = Vec::with_capacity(6);
    for site in [[x0, y0], [x1, y0], [x0, y1], [x1, y1]] {
        out.push(texel(fb, &fp, tex, &site, false)?);
    }
    out.push(super::linear::merged(fb, t, kx, [x0, x1])?);
    out.push(super::linear::merged(fb, t, ky, [y0, y1])?);
    out.try_into()
        .map_err(|_| cx.fail("an extended-range linear footprint without its taps"))
}

/// Whether a sample at level `level` (an `f32`; `None`: level 0) through a sampler of word `word`
/// filters linearly (a `bool`): by the word's minification filter where the level, clamped into
/// the sampler's clamp, is above 0 on Metal's grid of sixty-fourths, and by its magnification
/// filter elsewhere (`level`'s rule, which the texture's own levels do not clamp). The clamp is
/// the word's, whole levels: a bound of at most half a level reads as 0.
pub(super) fn word_filter(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    word: SValue,
    level: Option<SValue>,
) -> BResult<SValue> {
    let constant = |fb: &mut FunctionBuilder<'_>, v: u32| -> BResult<SValue> {
        let c = scalar(fb, t.u32_, u64::from(v))?;
        value(fb, c)
    };
    let zero = constant(fb, 0)?;
    let min = constant(fb, SamplerWord::LEVEL_MIN)?;
    let min = fb.binary(BinOp::BitwiseAnd, word, min)?;
    let mut minifies = fb.binary(BinOp::INotEqual, min, zero)?;
    if let Some(level) = level {
        let step = scalar(fb, t.f32_, u64::from((1f32 / 64.0).to_bits()))?;
        let step = value(fb, step)?;
        let above = fb.binary(BinOp::FOrdGreaterThanEqual, level, step)?;
        let above = fb.binary(BinOp::LogicalOr, above, minifies)?;
        // The field holds 15 less the level: all ones is a maximum of level 0.
        let max = constant(fb, SamplerWord::LEVEL_MAX)?;
        let have = fb.binary(BinOp::BitwiseAnd, word, max)?;
        let clamped = fb.binary(BinOp::INotEqual, have, max)?;
        minifies = fb.binary(BinOp::LogicalAnd, above, clamped)?;
    }
    let min = constant(fb, SamplerWord::MIN_LINEAR)?;
    let mag = constant(fb, SamplerWord::MAG_LINEAR)?;
    let bit = fb.select(minifies, min, mag)?;
    let have = fb.binary(BinOp::BitwiseAnd, word, bit)?;
    fb.binary(BinOp::INotEqual, have, zero)
}

/// The nearest sample at `at` of `tex` under `addressing`: the texel at Metal's position, decoded.
pub(super) fn nearest(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    at: &At<'_>,
    tex: &Texture,
    addressing: Addressing<'_>,
) -> BResult<SValue> {
    let taps = Taps {
        addressing,
        offset: at.offset,
        span: &[0],
        base: TapBase::Floor,
        level: at.level,
    };
    let fp = footprint_of(fb, t, at, tex, Bits(tex.flags), &taps)?;
    // Each plane axis's one tap.
    let mut site = Vec::with_capacity(fp.axes.len());
    for (_, taps) in &fp.axes {
        let &[x] = taps.as_slice() else {
            return Err(cx.fail("an extended-range nearest axis without its tap"));
        };
        site.push(x);
    }
    texel(fb, &fp, tex, &site, at.half)
}

/// The gather `e` of `component` of `tex` under `addressing`: the four taps of the linear
/// footprint, each decoded (rounded to `half` for a `half` result) or the border texel, that
/// component of each in Vulkan's order `(x0, y1)`, `(x1, y1)`, `(x1, y0)`, `(x0, y0)`.
pub(super) fn gathered(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    at: &At<'_>,
    tex: &Texture,
    addressing: Addressing<'_>,
    component: u32,
) -> BResult<SValue> {
    let taps = Taps {
        addressing,
        offset: at.offset,
        span: &[0, 1],
        base: TapBase::Quantized,
        level: at.level,
    };
    let fp = footprint_of(fb, t, at, tex, Bits(tex.flags), &taps)?;
    let [(_, xs), (_, ys)] = &fp.axes[..] else {
        return Err(cx.fail("an extended-range gather without two plane axes"));
    };
    let (&[x0, x1], &[y0, y1]) = (xs.as_slice(), ys.as_slice()) else {
        return Err(cx.fail("an extended-range gather axis without two taps"));
    };
    let mut lanes = Vec::with_capacity(4);
    for site in [[x0, y1], [x1, y1], [x1, y0], [x0, y0]] {
        let v = texel(fb, &fp, tex, &site, at.half)?;
        lanes.push(fb.composite_extract(v, &[component])?);
    }
    fb.composite_construct(t.vec4, &lanes)
}

/// The value of the tap at `site`: the raw texel fetched from the base level, decoded
/// (`extended_range::decode`, rounded to `half` when `half`), or the border texel where the tap
/// lies outside a border axis.
fn texel(
    fb: &mut FunctionBuilder<'_>,
    fp: &Footprint,
    tex: &Texture,
    site: &[Tap],
    half: bool,
) -> BResult<SValue> {
    let (raw, inside) = tap(fb, fp, tex, site)?;
    let v = crate::lower::arith::extended_range::decode(fb, tex.form, raw, half)?;
    fp.border(fb, v, inside)
}

/// The raw texel of the tap at `site`, fetched from the base level, and whether the tap lies
/// inside every border axis (none where no axis has a border).
fn tap(
    fb: &mut FunctionBuilder<'_>,
    fp: &Footprint,
    tex: &Texture,
    site: &[Tap],
) -> BResult<(SValue, Option<SValue>)> {
    let (at, inside) = fp.site(fb, site)?;
    Ok((fp.read(fb, tex.img, at)?, inside))
}

/// The bits of `RG10Unorm_X12` where `green`, else of `R10Unorm_X6`, which the border texel reads:
/// `EXACT`, `UNORM` and `RGB10A2Unorm`'s packed field, its channels, and Metal's border texels
/// through them (`metal::sampler::border_texel`: a channel the format lacks reads 0, alpha 1).
fn flags(green: bool) -> u32 {
    let (pf, channels) = match green {
        true => (PixelFormat::RG10UnormX12, 0b0011),
        false => (PixelFormat::R10UnormX6, 0b0001),
    };
    let field = BicubicTexels::UNORM | PackedTexels::Rgb10A2.class().0;
    let bits = BicubicTexels::EXACT | field | channels << BicubicTexels::PRESENT;
    BicubicTexels(bits)
        .with_border(pf, TextureSwizzleChannels::DEFAULT)
        .0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane's border texels are the colors in its channels, 0 in those it lacks, and alpha 1.
    #[test]
    fn border_texels_follow_the_channels() {
        let border = |green| flags(green) >> BicubicTexels::BORDER & 0xfff;
        // Channel `c`'s bits per color (transparent black, opaque black, opaque white).
        assert_eq!(border(false), 0b100 | 0b111 << 9);
        assert_eq!(border(true), 0b100 | 0b100 << 3 | 0b111 << 9);
    }
}

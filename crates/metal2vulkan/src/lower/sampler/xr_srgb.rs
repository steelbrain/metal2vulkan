//! Filtered samples of a `BGR10_XR_sRGB` texture, whose image holds `BGR10_XR`'s codes
//! (`lower::texture::extended_unorm`), from its decoded texels.
//!
//! The device's filter of the image sums codes, which the sRGB transfer does not keep: Metal
//! decodes each texel and filters the linear values. So a sample of a texture slot lowered for the
//! format (`LoweringInputs::xr_srgb_slots`) takes its value from a routine that reads the
//! footprint's texels, decodes each as a read does and filters them, in a branch taken only where
//! the texture's word names the format and the sampler's word filters ([`site`]). Everywhere else
//! the site takes the device's sample, in the branch's other arm.
//!
//! - **Which sites.** A `float` or `half` sample without a comparison of a 2D or 2D array colour
//!   texture slot ([`reaches`]). A 1D, 3D or cube texture's sample keeps the device's filter of the
//!   codes, as one through an anisotropic sampler does (`PrecisionNote::SrgbTexelDecode`): their
//!   footprints are not built here. So does a sample through
//!   a handle: a function that may reach the format so is lowered for every texture its handles
//!   reach, and a driver compiles the routine again at each call. A site whose constexpr sampler
//!   filters nothing is the device's sample alone.
//! - **The sampler** is read as its word (`metal::sampler::SamplerWord`), a constexpr sampler's
//!   the word of its state: its filters, coordinates, address modes, border colour and the levels
//!   its clamp leaves a nearest mip filter.
//! - **The footprint** is Metal's: its position, its fraction in 1/256 of a texel, each tap
//!   addressed on its own, a texel offset placed by Metal's rule (`bicubic::footprint_of_image`).
//! - **The arithmetic** is integers. Each tap is a whole number of Metal's `1 / 8192` steps, as a
//!   read of it is, its weight one of 65536ths. Metal takes each tap's product with its weight down
//!   to 1/512 of a step, sums the products and rounds the sum to the nearest step, a half step up:
//!   on an Apple M3 Max each of 9 million lanes of one level is this (the conformance probe
//!   `bgr10_xr_srgb_linear_filter.m`). A second level's taps join the sum, each tap's weight shared
//!   between the two levels in 64ths and rounded: Metal's within one step.
//! - **A `half` result** is the value's nearest, a tie away from zero (`extended_unorm`).
//! - **A tap** outside a border axis reads Metal's border texel, a linear 0 or 1, not its code's
//!   transfer.
//! - **The level** is the operand's, or in a fragment function Vulkan's level of detail from the
//!   derivatives, which the site takes before its branch, or from the gradients
//!   (`PrecisionNote::DeviceSampleLevel`). Its sign picks the minification or the magnification
//!   filter, and the word's mip filter the levels, by Metal's rule (`level`): under one filter for
//!   both and no mip filter no level is taken, and nothing is asked of it. The word holds no
//!   fraction of a level clamp and no level bias of the sampler, so neither is applied.
//!
//! **The cap.** A driver compiles the routine again at each call, so a function of more than
//! [`MOST_SITES`] such samples, the same on every device, keeps the device's filter of the codes at
//! every one: no two samples of one texture in it differ in filter. Four add 76 ms to the cold
//! creation of a pipeline of nothing else on ANV (Mesa 26.2.6, the Iris Xe of RPL-P), 30 ms on
//! NVIDIA's driver (an RTX 2080) and 13 ms on RADV (Mesa 26.3.2, an RX 7900 XTX); eight add
//! 182 ms on the Iris Xe. A function whose module passes the stage bound
//! (`pipeline::COMPILED_STAGE_WEIGHT`) with them keeps the device's filter too ([`without`]), so
//! none is refused for this one.
//!
//! A footprint whose every fraction is 0 (a sample at a texel's centre) reads its one texel, at a
//! site through a sampler of one level in place of the device's sample, with no call
//! ([`one_texel`]), and a footprint inside its level needs no address mode ([`Inner`]). The texels
//! are decoded one after another in a loop, and the levels read in another, which the driver
//! is asked not to unroll: the decode is most of what it compiles here. The
//! routines are one for each image shape and form of a site's operands, called by every site
//! (`ModuleBuilder::kept_routine`).

use crate::lower::emit::EmitCx;
use crate::lower::select::Plan;
use crate::lower::texture::extended_unorm as xr;
use crate::lower::texture::TexelClass;
use crate::metal::bicubic::BicubicTexels;
use crate::metal::sampler::SamplerWord;
use crate::metal::SamplerMipFilter;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::{ImageHandleClass, SamplerRef};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopFn, LoopSpec, Merged};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{FuncId, TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConvOp, DerivOp, GlslOp, ImageOperands, ImageQuery, MemAccess, Type as SType, UnOp,
    Unrolling,
};

use super::bicubic::{
    footprint_of_image, missing_routine, scalar, value, word_border_texel, word_field, Addressing,
    Bits, TapBase, Taps, Tys,
};
use super::chroma::Word;
use super::{BindingKey, CombinedImage, Offset, SampleOp, Sampling, Source};
use std::collections::BTreeSet;

/// A function's samples that filter decoded texels, and what they record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodedFilter {
    /// Their number.
    pub(super) sites: u32,
    /// Whether one of them takes its level from derivatives or gradients.
    pub(super) derived: bool,
    /// The notes the function records for these samples alone.
    own: Vec<PrecisionNote>,
}

/// The most samples of a function that filter decoded texels: past it each of them keeps the
/// device's filter of the codes (module docs, **The cap**).
pub(crate) const MOST_SITES: u32 = 4;

/// Drops `filter` where it holds more samples than [`MOST_SITES`], else adds to `notes` what its
/// samples record, once the function's other samples have recorded theirs.
pub(super) fn note(notes: &mut BTreeSet<PrecisionNote>, filter: &mut Option<DecodedFilter>) {
    if filter.as_ref().is_some_and(|f| f.sites > MOST_SITES) {
        *filter = None;
    }
    let Some(filter) = filter else {
        return;
    };
    let level = (filter.derived).then_some(PrecisionNote::DeviceSampleLevel);
    filter.own.extend(level.filter(|&n| notes.insert(n)));
}

/// `plan` with every sample of the function the device's filter of the codes, whose note
/// (`PrecisionNote::SrgbTexelDecode`) it holds already: the plan of a function whose module passes
/// the stage bound with the filter of decoded texels.
pub(crate) fn without(plan: &mut Plan) {
    if let Some(filter) = &plan.families.sampler.decoded_filter {
        plan.precision.retain(|n| !filter.own.contains(n));
    }
    plan.families.sampler.decoded_filter = None;
}

/// The word bits of a sampler that may filter: a linear filter within a level or between two.
const FILTERS: u32 = SamplerWord::LINEAR | MIP_LINEAR;

/// The mip filter's bit that `SamplerMipFilter::Linear` alone sets.
const MIP_LINEAR: u32 = SamplerMipFilter::Linear.as_raw() << SamplerWord::MIP_FILTER_SHIFT;

const _: () = assert!(
    SamplerMipFilter::Linear.as_raw() == 2
        && SamplerMipFilter::Nearest.as_raw() == 1
        && SamplerMipFilter::NotMipmapped.as_raw() == 0
        && FILTERS < SamplerWord::ANISOTROPIC
);

/// Whether a sampler of word `w` filters and is isotropic: a site through any other keeps the
/// device's sample.
pub(super) fn decodes(w: u32) -> bool {
    w & FILTERS != 0 && w & SamplerWord::ANISOTROPIC == 0
}

/// Whether a sampler of word `w` filters its texture's base level linearly whatever the level of
/// detail: one level, its two filters linear.
fn one_level(w: u32) -> bool {
    w & SamplerWord::LINEAR_FILTER == SamplerWord::LINEAR
}

/// Whether sampling `s` of image `image` is one whose filtered value this module takes from the
/// decoded texels (module docs).
pub(super) fn reaches(s: &Sampling, image: CombinedImage) -> bool {
    matches!(s.op, SampleOp::Sample { dref: None, .. })
        && image.texel == TexelClass::Float
        && image.plane == 2
        && !s.cube
        && !s.depth
}

/// A routine's shape: the image it reads, and which operands its call passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Shape {
    class: ImageHandleClass,
    image: CombinedImage,
    /// The lanes of the texel offset.
    offset: Option<u8>,
    form: Form,
    /// The site's result is a `half`.
    half: bool,
}

/// What a routine answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Form {
    /// A site's sample at a level of detail its call passes (an `f32`).
    At,
    /// A site's sample at the level of its coordinate's gradients: its call passes the two, and
    /// the level's `bias` and least level (`f32`s) where the site has them.
    Gradients { bias: bool, floor: bool },
}

/// The routines defined so far, by shape and by the types of their call's arguments.
pub(crate) type Filters = std::collections::HashMap<(Shape, Vec<TypeId>), FuncId>;

/// Where a site's level comes from, its operands made before the site's branch.
#[derive(Clone, Copy)]
enum Level {
    At(SValue),
    Gradients {
        grad: (SValue, SValue),
        bias: Option<SValue>,
        floor: Option<SValue>,
    },
}

/// A site that may take its value from the decoded texels.
#[derive(Clone, Copy)]
pub(super) struct Site {
    /// Whether it does (a `bool`).
    filters: SValue,
    /// Whether its sampler reads one level through linear filters, whose footprint may be one texel
    /// ([`one_texel`]).
    single: Single,
    level: Level,
    image: CombinedImage,
}

/// Whether a site's sampler is of [`one_level`]: known here, or where the word says so (a `bool`).
#[derive(Clone, Copy)]
enum Single {
    Known(bool),
    Read(SValue),
}

/// The slot pair sampling `s` reads, where its texture's slot is lowered for `BGR10_XR_sRGB`.
fn lowered(cx: &EmitCx<'_>, s: &Sampling) -> Option<BindingKey> {
    let Source::Combined(key) = s.source else {
        return None;
    };
    let t = cx.plan.families.texture.slots.get(&key.texture)?;
    t.xr_srgb.then_some(key)
}

/// The value part of [`EmitCx::pixel_pair`] that holds a slot pair's [`Site::filters`].
const PAIR_DECODES: u8 = u8::MAX;

/// The value part of [`EmitCx::pixel_pair`] that holds a slot pair's [`Site::single`].
const PAIR_SINGLE: u8 = PAIR_DECODES - 1;

/// The site of sampling `s` of image `image`, whose plane coordinate the device reads as `plane`
/// and whose operands are `ops`, if it may take its value from the decoded texels: emitted in the
/// sample's own block, before its branch, as the derivatives need.
pub(super) fn site(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: CombinedImage,
    (plane, ops): (SValue, &ImageOperands),
) -> BResult<Option<Site>> {
    let key = match &cx.plan.families.sampler.decoded_filter {
        Some(_) if reaches(s, image) => lowered(cx, s),
        _ => None,
    };
    let Some(key) = key else {
        return Ok(None);
    };
    // An array's footprint names a layer and an offset moves it: the routine's alone.
    let plain = !image.arrayed
        && match &s.op {
            SampleOp::Sample { offset, .. } => match offset {
                None => true,
                Some(Offset::Const(k)) => k.iter().all(|&k| k == 0),
                Some(_) => false,
            },
            _ => false,
        };
    let (filters, single) = match key.sampler {
        // The slots' words, whose tests every site of the pair shares.
        SamplerRef::Slot(n) => {
            let read = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>| {
                match super::chroma::sampler_word(cx, fb, s)? {
                    Word::Read(word) => Ok(word),
                    Word::Known(_) => Err(cx.fail("a sampler slot of a known word")),
                }
            };
            let filters = cx.pixel_pair(fb, (key.texture, n, 0, PAIR_DECODES), |cx, fb| {
                let srgb = xr::names_srgb(cx, fb, key.texture)?;
                let word = read(cx, fb)?;
                decoding(fb, srgb, word)
            })?;
            let single = match plain {
                true => Single::Read(cx.pixel_pair(
                    fb,
                    (key.texture, n, 0, PAIR_SINGLE),
                    |cx, fb| {
                        let t = Tys::new(fb)?;
                        let word = read(cx, fb)?;
                        let mask = u32s(fb, &t, SamplerWord::LINEAR_FILTER)?;
                        let linear = u32s(fb, &t, SamplerWord::LINEAR)?;
                        let bits = fb.binary(BinOp::BitwiseAnd, word, mask)?;
                        fb.binary(BinOp::IEqual, bits, linear)
                    },
                )?),
                false => Single::Known(false),
            };
            (filters, single)
        }
        SamplerRef::Constexpr(_) => match super::chroma::sampler_word(cx, fb, s)? {
            Word::Known(w) if !decodes(w) => return Ok(None),
            word => (
                xr::names_srgb(cx, fb, key.texture)?,
                Single::Known(plain && matches!(word, Word::Known(w) if one_level(w))),
            ),
        },
    };
    let level = match (ops.lod, ops.grad) {
        (Some(level), _) => Level::At(level),
        (None, Some(grad)) => Level::Gradients {
            grad,
            bias: None,
            floor: ops.min_lod,
        },
        (None, None) => Level::Gradients {
            grad: (
                fb.derivative(DerivOp::DPdx, plane)?,
                fb.derivative(DerivOp::DPdy, plane)?,
            ),
            bias: ops.bias,
            floor: ops.min_lod,
        },
    };
    Ok(Some(Site {
        filters,
        single,
        level,
        image,
    }))
}

/// `srgb` (a `bool`) and [`decodes`] of `word`, which the function reads, by one range test: of the
/// bits both tests read, `ANISOTROPIC` is the highest.
fn decoding(fb: &mut FunctionBuilder<'_>, srgb: SValue, word: SValue) -> BResult<SValue> {
    let t = Tys::new(fb)?;
    let mask = u32s(fb, &t, FILTERS | SamplerWord::ANISOTROPIC)?;
    let one = u32s(fb, &t, 1)?;
    let last = u32s(fb, &t, SamplerWord::ANISOTROPIC - 1)?;
    let bits = fb.binary(BinOp::BitwiseAnd, word, mask)?;
    let past = fb.binary(BinOp::ISub, bits, one)?;
    let filters = fb.binary(BinOp::ULessThan, past, last)?;
    fb.binary(BinOp::LogicalAnd, srgb, filters)
}

/// The value (a `vec4` of `f32`) of sampling `s` at `site`, of image `img`: the filter of the
/// decoded texels where the site takes it, else `device`'s, the device's sample, decoded as a
/// function lowered for the format decodes one. A footprint of one texel is that texel's fetch in
/// the device's sample's place, whose decode is then its value ([`one_texel`]), so the routine runs
/// for a sample that blends texels alone. The device's sample is taken on the slots' words, one
/// value for every invocation of a draw, so its implicit level is as defined there as before.
pub(super) fn chosen<'c: 'd, 'd>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    s: &'d Sampling,
    (site, img): (Site, SValue),
    device: ArmFn<'d, EmitCx<'c>>,
) -> BResult<SValue> {
    let t = Tys::new(fb)?;
    let uvec2 = fb.module().ty(SType::Vector {
        elem: t.u32_,
        len: 2,
    })?;
    let found = match site.single {
        Single::Known(false) => None,
        Single::Known(true) => Some(one_texel(cx, fb, s, img)?),
        Single::Read(single) => {
            let none = u32s(fb, &t, 0)?;
            let nowhere = fb.composite_construct(uvec2, &[none; 2])?;
            let never = fb.binary(BinOp::INotEqual, none, none)?;
            let look: ArmFn<'d, EmitCx<'c>> = Box::new(move |fb, cx| {
                let (found, at) = one_texel(cx, fb, s, img)?;
                Ok(ArmEnd::FallThrough(vec![found, at]))
            });
            let pass: ArmFn<'d, EmitCx<'c>> =
                Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![never, nowhere])));
            let Merged(m) = fb.if_(cx, single, look, Some(pass))?;
            match m[..] {
                [found, at] => Some((found, at)),
                _ => return Err(cx.fail("a footprint's test without its texel")),
            }
        }
    };
    let routine = match found {
        Some((found, _)) => {
            let blends = fb.unary(UnOp::LogicalNot, found)?;
            fb.binary(BinOp::LogicalAnd, site.filters, blends)?
        }
        None => site.filters,
    };
    let filtered: ArmFn<'d, EmitCx<'c>> =
        Box::new(move |fb, cx| Ok(ArmEnd::FallThrough(vec![sampled(cx, fb, s, site)?])));
    let one: ArmFn<'d, EmitCx<'c>> = Box::new(move |fb, cx| {
        let raw = match found {
            Some((_, at)) => {
                let fetch: ArmFn<'d, EmitCx<'c>> = Box::new(move |fb, _| {
                    let t = Tys::new(fb)?;
                    let base = ImageOperands {
                        lod: Some(u32s(fb, &t, 0)?),
                        ..ImageOperands::default()
                    };
                    Ok(ArmEnd::FallThrough(vec![fb.fetch(img, at, &base)?]))
                });
                let Merged(m) = fb.if_(cx, site.filters, fetch, Some(device))?;
                m
            }
            None => match device(fb, cx)? {
                ArmEnd::FallThrough(v) => v,
                ArmEnd::Exits => return Err(cx.fail("a device sample that ends its block")),
            },
        };
        match raw[..] {
            [x] => Ok(ArmEnd::FallThrough(vec![super::emit::extended_value(
                cx, fb, s, site.image, x,
            )?])),
            _ => Err(cx.fail("a sample without its texel")),
        }
    });
    let Merged(m) = fb.if_(cx, routine, filtered, Some(one))?;
    match m[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("a decoded filter without its merged texel")),
    }
}

/// Whether the linear footprint of `s`'s sample of the base level of the 2D image `img` is one
/// texel inside it (a `bool`), and that texel (a `uvec2`).
fn one_texel(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    img: SValue,
) -> BResult<(SValue, SValue)> {
    let t = Tys::new(fb)?;
    let coord = super::emit::plane_coord(cx, fb, s)?;
    let word = match super::chroma::sampler_word(cx, fb, s)? {
        Word::Known(w) => u32s(fb, &t, w)?,
        Word::Read(w) => w,
    };
    let none = u32s(fb, &t, 0)?;
    let size = fb.query(ImageQuery::SizeLod(none), img)?;
    let inner = Inner::of(fb, &t, (coord, word), size)?;
    let none = fb.composite_construct(inner.uvec2, &[none; 2])?;
    let whole = fb.binary(BinOp::IEqual, inner.k, none)?;
    let whole = fb.unary(UnOp::All, whole)?;
    Ok((
        fb.binary(BinOp::LogicalAnd, inner.inside, whole)?,
        inner.first,
    ))
}

/// The linear footprint of a sample of a level, where each texel it weighs lies in the level.
///
/// There Metal's position ([`super::position`]) is the coordinate's product with the level's size,
/// as any device rounds it: every address mode is the identity on it, and a tie of the product
/// moves no footprint of a position that is neither negative nor past `2^14`, Metal's largest size.
/// So `q = floor(256 x - 127.5)` needs none of `bicubic::quantize`'s care: `256 x` is the product
/// with `256 n`, the difference is exact from `x = 1/4` up, and a lesser `x`'s `q` is negative
/// however it rounds, whose footprint lies outside.
struct Inner {
    /// Whether it does (a `bool`). Nothing below is defined where it does not.
    inside: SValue,
    /// The first texel, the last the filter weighs, and the fraction's 1/256 steps (`uvec2`s).
    first: SValue,
    last: SValue,
    k: SValue,
    uvec2: TypeId,
}

impl Inner {
    /// The footprint of coordinate `coord` (a `vec2`) under the sampler of word `word` on a level of
    /// `size` (a `uvec2`).
    fn of(
        fb: &mut FunctionBuilder<'_>,
        t: &Tys,
        (coord, word): (SValue, SValue),
        size: SValue,
    ) -> BResult<Inner> {
        let vec2 = fb.module().ty(SType::Vector {
            elem: t.f32_,
            len: 2,
        })?;
        let uvec2 = fb.module().ty(SType::Vector {
            elem: t.u32_,
            len: 2,
        })?;
        let two = |fb: &mut FunctionBuilder<'_>, v: f32| {
            let v = f32s(fb, t, v)?;
            fb.composite_construct(vec2, &[v; 2])
        };
        let words = |fb: &mut FunctionBuilder<'_>, v: u32| {
            let v = u32s(fb, t, v)?;
            fb.composite_construct(uvec2, &[v; 2])
        };
        let none = u32s(fb, t, 0)?;
        let pixel = u32s(fb, t, SamplerWord::PIXEL_COORDINATES)?;
        let pixel = fb.binary(BinOp::BitwiseAnd, word, pixel)?;
        let pixel = fb.binary(BinOp::INotEqual, pixel, none)?;
        let steps = two(fb, 256.0)?;
        let size = fb.convert(ConvOp::ConvertUToF, size, vec2)?;
        let size = fb.binary(BinOp::FMul, size, steps)?;
        let scale = fb.select(pixel, steps, size)?;
        let y = fb.binary_no_contraction(BinOp::FMul, coord, scale)?;
        let middle = two(fb, 127.5)?;
        let q = fb.binary_no_contraction(BinOp::FSub, y, middle)?;
        let q = fb.glsl(GlslOp::Floor, &[q])?;
        // The last texel's step: past it the filter weighs a texel outside.
        let end = fb.binary(BinOp::FSub, size, steps)?;
        let start = two(fb, 0.0)?;
        let clamped = fb.glsl(GlslOp::NClamp, &[q, start, end])?;
        let inside = fb.binary(BinOp::FOrdEqual, clamped, q)?;
        let inside = fb.unary(UnOp::All, inside)?;
        let q = fb.convert(ConvOp::ConvertFToU, clamped, uvec2)?;
        let (mask, by) = (words(fb, 255)?, words(fb, 8)?);
        let k = fb.binary(BinOp::BitwiseAnd, q, mask)?;
        let first = fb.binary(BinOp::ShiftRightLogical, q, by)?;
        let last = fb.binary(BinOp::IAdd, q, mask)?;
        let last = fb.binary(BinOp::ShiftRightLogical, last, by)?;
        Ok(Inner {
            inside,
            first,
            last,
            k,
            uvec2,
        })
    }
}

/// The call of the routine that answers `site`'s sampling `s`.
fn sampled(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    site: Site,
) -> BResult<SValue> {
    let t = Tys::new(fb)?;
    let Some(key) = lowered(cx, s) else {
        return Err(cx.fail("a decoded filter of no slot"));
    };
    let Some(class) = (cx.plan.families.sampler.identity.get(&key)).map(|i| i.class) else {
        return Err(cx.fail(format!("combined binding {key:?} has no identity sampling")));
    };
    let (element, bits) = crate::lower::texture::identity_id(cx, fb, key.texture)?;
    let coord = super::emit::plane_coord(cx, fb, s)?;
    let word = match super::chroma::sampler_word(cx, fb, s)? {
        Word::Known(w) => u32s(fb, &t, w)?,
        Word::Read(w) => w,
    };
    let offset = match &s.op {
        SampleOp::Sample { offset, .. } => offset.as_ref(),
        _ => None,
    };
    let offset = match offset {
        Some(Offset::Const(k)) if k.iter().all(|&k| k == 0) => None,
        Some(Offset::Const(k)) => Some((super::emit::const_offset(fb, k)?, k.len() as u8)),
        o => super::chroma::offsets(cx, fb, o, s.lanes)?.1,
    };
    let layer = match s.layer {
        Some(l) => Some(cx.operand(fb, l)?),
        None => None,
    };
    let mut args = vec![element, coord, word, bits];
    args.extend(layer);
    args.extend(offset.map(|(v, _)| v));
    let form = match site.level {
        Level::At(level) => {
            args.push(level);
            Form::At
        }
        Level::Gradients { grad, bias, floor } => {
            args.extend([grad.0, grad.1]);
            args.extend(bias);
            args.extend(floor);
            Form::Gradients {
                bias: bias.is_some(),
                floor: floor.is_some(),
            }
        }
    };
    let shape = Shape {
        class,
        image: site.image,
        offset: offset.map(|(_, lanes)| lanes),
        form,
        half: s.half(),
    };
    call(cx, fb, shape, &args)
}

/// The value of `shape`'s routine at `args`, defined at its first call.
fn call(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    shape: Shape,
    args: &[SValue],
) -> BResult<SValue> {
    let mut tys = Vec::with_capacity(args.len());
    for &v in args {
        tys.push(fb.value_ty(v)?);
    }
    let key = (shape, tys);
    let f = match cx.xr_filters.get(&key) {
        Some(&f) => f,
        None => {
            let mut rcx = cx.for_new_function();
            let made = define(&mut rcx, fb.module(), &key);
            cx.adopt(rcx);
            let f = made?;
            cx.xr_filters.insert(key, f);
            f
        }
    };
    fb.call(f, args)?.ok_or_else(missing_routine)
}

/// Define the routine of `shape`, its parameters of `tys` in [`sampled`]'s order.
fn define(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    (shape, tys): &(Shape, Vec<TypeId>),
) -> BResult<FuncId> {
    let f32_ = mb.ty(SType::Float { width: 32 })?;
    let ret = mb.ty(SType::Vector { elem: f32_, len: 4 })?;
    let mut fb = mb.kept_routine(ret)?;
    let mut params = Vec::with_capacity(tys.len());
    for &ty in tys {
        params.push(fb.param(ty)?);
    }
    let missing = "a decoded filter's routine without its parameters";
    let mut params = params.into_iter();
    let mut next = |cx: &mut EmitCx<'_>| params.next().ok_or_else(|| cx.fail(missing));
    let (element, coord) = (next(cx)?, next(cx)?);
    let (word, bits) = (next(cx)?, next(cx)?);
    let mut site = vec![element, coord, word, bits];
    if shape.image.arrayed {
        site.push(next(cx)?);
    }
    if shape.offset.is_some() {
        site.push(next(cx)?);
    }
    let fb_ = &mut fb;
    let t = Tys::new(fb_)?;
    let Some(images) = cx.decl.families.texture.heap.get(&shape.class).copied() else {
        return Err(cx.fail(format!("heap class {:?} is not declared", shape.class)));
    };
    let base = fb_.module().global_value(images)?;
    let at = fb_.access_chain(base, &[element])?;
    let img = fb_.load(at, MemAccess::default())?;
    let level = match shape.form {
        Form::At => Level::At(next(cx)?),
        Form::Gradients { bias, floor } => Level::Gradients {
            grad: (next(cx)?, next(cx)?),
            bias: bias.then(|| next(cx)).transpose()?,
            floor: floor.then(|| next(cx)).transpose()?,
        },
    };
    let sum = levels(cx, fb_, &t, (shape, img), (&site, word), level)?;
    let mut x = stepped(fb_, &t, sum)?;
    if shape.half {
        x = xr::steps_as_half(fb_, x)?;
    }
    fb.ret(Some(x))?;
    fb.finish()
}

/// The value (a `vec4` of `f32`) of `sum` (an `ivec4` of 1/512 of Metal's `1 / 8192` steps): the
/// nearest step, a half step up.
fn stepped(fb: &mut FunctionBuilder<'_>, t: &Tys, sum: SValue) -> BResult<SValue> {
    let half = i32x4(fb, t, 256)?;
    let up = i32x4(fb, t, 9)?;
    let sum = fb.binary(BinOp::IAdd, sum, half)?;
    let k = fb.binary(BinOp::ShiftRightArithmetic, sum, up)?;
    let k = fb.convert(ConvOp::ConvertSToF, k, t.vec4)?;
    let step = f32s(fb, t, 1.0 / 8192.0)?;
    let step = fb.composite_construct(t.vec4, &[step; 4])?;
    fb.binary(BinOp::FMul, k, step)
}

/// `level` as an `f32`: the operand, or the coordinate gradients' level of detail over the base
/// level of `shape`'s image `img`, biased and raised to its least level.
fn level_of_detail(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (shape, img): (&Shape, SValue),
    level: Level,
) -> BResult<SValue> {
    let (grad, bias, floor) = match level {
        Level::At(level) => return Ok(level),
        Level::Gradients { grad, bias, floor } => (grad, bias, floor),
    };
    let axes = shape.image.plane;
    let mut level = super::extended::derived_level(fb, t, (axes, img), grad, None)?;
    if let Some(bias) = bias {
        level = fb.binary(BinOp::FAdd, level, bias)?;
    }
    if let Some(floor) = floor {
        level = fb.glsl(GlslOp::NMax, &[level, floor])?;
    }
    Ok(level)
}

/// The sample of `shape`'s image `img` at level of detail `level` through the sampler of word
/// `word`, at the operands `site`: the level clamped into the whole levels the word's clamp
/// leaves, whose sign picks the filter, and the levels the mip filter reads of it by Metal's rule
/// (`level`), a linear one's two blended: the weighted sum of their texels ([`steps`]). A sampler without a mip filter reads the base level, and
/// under one filter for both signs its level is not computed.
fn levels(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (shape, img): (&Shape, SValue),
    (site, word): (&[SValue], SValue),
    level: Level,
) -> BResult<SValue> {
    let zero = f32s(fb, t, 0.0)?;
    let none = u32s(fb, t, 0)?;
    let one = u32s(fb, t, 1)?;
    let mip = word_field(fb, t, word, SamplerWord::MIP_FILTER_SHIFT, 0b11)?;
    let mipped = fb.binary(BinOp::INotEqual, mip, none)?;
    let (min, mag) = (
        u32s(fb, t, SamplerWord::MIN_LINEAR)?,
        u32s(fb, t, SamplerWord::MAG_LINEAR)?,
    );
    let min = fb.binary(BinOp::BitwiseAnd, word, min)?;
    let min = fb.binary(BinOp::INotEqual, min, none)?;
    let mag = fb.binary(BinOp::BitwiseAnd, word, mag)?;
    let mag = fb.binary(BinOp::INotEqual, mag, none)?;
    let differ = fb.binary(BinOp::LogicalNotEqual, min, mag)?;
    let levelled = fb.binary(BinOp::LogicalOr, mipped, differ)?;
    let (f32_, u32_) = (t.f32_, t.u32_);
    let read: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let level = level_of_detail(fb, t, (shape, img), level)?;
        let low = word_field(fb, t, word, SamplerWord::LEVEL_MIN_SHIFT, 0xf)?;
        let below = word_field(fb, t, word, SamplerWord::LEVEL_MAX_SHIFT, 0xf)?;
        let last = u32s(fb, t, crate::metal::sampler::LAST_WORD_LEVEL)?;
        let high = fb.binary(BinOp::ISub, last, below)?;
        let low = fb.convert(ConvOp::ConvertUToF, low, f32_)?;
        let high = fb.convert(ConvOp::ConvertUToF, high, f32_)?;
        let level = fb.glsl(GlslOp::NClamp, &[level, low, high])?;
        let minifies = fb.binary(BinOp::FOrdGreaterThan, level, zero)?;
        let linear = fb.select(minifies, min, mag)?;
        let read: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
            let count = fb.query(ImageQuery::Levels, img)?;
            let last = fb.binary(BinOp::ISub, count, one)?;
            let last = fb.convert(ConvOp::ConvertUToF, last, f32_)?;
            let grid = super::level::clamped_on_grid(fb, level, (zero, None), last)?;
            let near = super::level::nearest_on_grid(fb, grid)?;
            let linear = scalar(fb, u32_, u64::from(SamplerMipFilter::Linear.as_raw()))?;
            let linear = value(fb, linear)?;
            let blends = fb.binary(BinOp::IEqual, mip, linear)?;
            let first = fb.select(blends, grid.0, near)?;
            let first = fb.convert(ConvOp::ConvertFToU, first, u32_)?;
            Ok(ArmEnd::FallThrough(vec![
                first,
                fb.select(blends, grid.1, zero)?,
            ]))
        });
        let base: ArmFn<'_, EmitCx<'_>> =
            Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![none, zero])));
        let Merged(m) = fb.if_(cx, mipped, read, Some(base))?;
        Ok(ArmEnd::FallThrough([&[linear], &m[..]].concat()))
    });
    let alone: ArmFn<'_, EmitCx<'_>> =
        Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![min, none, zero])));
    let Merged(m) = fb.if_(cx, levelled, read, Some(alone))?;
    let [linear, first, weight] = m[..] else {
        return Err(cx.fail("a decoded filter without its levels"));
    };
    // The one or two levels are read in a loop of at most two trips, so a driver compiles the
    // footprint once: the first trip sums its level at the share of 64 the second, the next level,
    // leaves it.
    let steps = f32s(fb, t, 64.0)?;
    let share = fb.binary(BinOp::FMul, weight, steps)?;
    let share = fb.convert(ConvOp::ConvertFToU, share, t.u32_)?;
    let ivec4 = fb.module().ty(SType::Vector {
        elem: t.i32_,
        len: 4,
    })?;
    let (trip, sum) = (fb.local_var(t.u32_, None)?, fb.local_var(ivec4, None)?);
    let (trip, sum) = (fb.var_ptr(trip)?, fb.var_ptr(sum)?);
    let empty = i32x4(fb, t, 0)?;
    let whole = u32s(fb, t, 64)?;
    fb.store(trip, none, MemAccess::default())?;
    fb.store(sum, empty, MemAccess::default())?;
    let body: LoopFn<'_, EmitCx<'_>> = Box::new(move |fb, cx, lc| {
        let k = fb.load(trip, MemAccess::default())?;
        let is_first = fb.binary(BinOp::IEqual, k, none)?;
        let level = fb.binary(BinOp::IAdd, first, k)?;
        let rest = fb.binary(BinOp::ISub, whole, share)?;
        let m = fb.select(is_first, rest, share)?;
        let y = level_filter(cx, fb, t, (shape, img), site, (level, linear, m))?;
        let x = fb.load(sum, MemAccess::default())?;
        let x = fb.binary(BinOp::IAdd, x, y)?;
        fb.store(sum, x, MemAccess::default())?;
        let blends = fb.binary(BinOp::INotEqual, share, none)?;
        let again = fb.binary(BinOp::LogicalAnd, is_first, blends)?;
        let done = fb.unary(UnOp::LogicalNot, again)?;
        let exit: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
            lc.break_(fb)?;
            Ok(ArmEnd::Exits)
        });
        fb.if_(cx, done, exit, None)?;
        let next = fb.binary(BinOp::IAdd, k, one)?;
        fb.store(trip, next, MemAccess::default())
    });
    fb.loop_(cx, ONCE, body)?;
    fb.load(sum, MemAccess::default())
}

/// The filter of level `level` (a `u32`) of `shape`'s image `img` at the operands `site`, linear
/// where `linear` (a `bool`) holds, else nearest: the footprint's one texel where every fraction
/// is 0, else its four, summed at the level's share `m` (a `u32`) of 64 ([`steps`]).
fn level_filter(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (shape, img): (&Shape, SValue),
    site: &[SValue],
    (level, linear, m): (SValue, SValue, SValue),
) -> BResult<SValue> {
    let (&[_, coord, word, bits], rest) = (site.split_first_chunk::<4>())
        .ok_or_else(|| cx.fail("a level's filter without its operands"))?;
    let (layer, rest) = match (shape.image.arrayed, rest) {
        (true, [layer, rest @ ..]) => (Some(*layer), rest),
        (_, rest) => (None, rest),
    };
    let offset = rest.first().copied().zip(shape.offset);
    let size = fb.query(ImageQuery::SizeLod(level), img)?;
    let none = u32s(fb, t, 0)?;
    let one = u32s(fb, t, 1)?;
    let texels = xr::srgb_texels(fb, bits)?;
    // The texture word's border texels, where a format's treatment holds them.
    let up = u32s(fb, t, BicubicTexels::BORDER)?;
    let border = fb.binary(BinOp::ShiftLeftLogical, bits, up)?;
    // The footprint's fractions and its two texels of each axis, [`OUTSIDE`] where a border axis
    // holds none.
    let image = (img, shape.image);
    let general: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let taps = Taps {
            addressing: Addressing::Word { word, axes: 2 },
            offset: None,
            span: &[0, 1],
            base: TapBase::Either(linear),
            level: Some(level),
        };
        let fp = footprint_of_image(fb, t, (coord, layer, offset), image, Bits(border), &taps)?;
        let [(kx, xs), (ky, ys)] = &fp.axes[..] else {
            return Err(cx.fail("a decoded filter not of two axes"));
        };
        let (&[x0, x1], &[y0, y1]) = (xs.as_slice(), ys.as_slice()) else {
            return Err(cx.fail("a decoded filter's axis without two taps"));
        };
        let kx = super::linear::merged(fb, t, *kx, [x0, x1])?;
        let ky = super::linear::merged(fb, t, *ky, [y0, y1])?;
        let mut v = vec![kx, ky];
        let outside = u32s(fb, t, OUTSIDE)?;
        for tap in [x0, x1, y0, y1] {
            let (at, Some(inside)) = tap else {
                return Err(cx.fail("a word's tap without its border's test"));
            };
            v.push(fb.select(inside, at, outside)?);
        }
        Ok(ArmEnd::FallThrough(v))
    });
    let found = match offset {
        Some(_) => match general(fb, cx)? {
            ArmEnd::FallThrough(v) => v,
            ArmEnd::Exits => return Err(cx.fail("a footprint that ends its block")),
        },
        None => {
            let uvec2 = fb.module().ty(SType::Vector {
                elem: t.u32_,
                len: 2,
            })?;
            let plane = match shape.image.arrayed {
                true => {
                    let w = fb.composite_extract(size, &[0])?;
                    let h = fb.composite_extract(size, &[1])?;
                    fb.composite_construct(uvec2, &[w, h])?
                }
                false => size,
            };
            let inner = Inner::of(fb, t, (coord, word), plane)?;
            let direct = fb.binary(BinOp::LogicalAnd, inner.inside, linear)?;
            let inner: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
                let mut v = Vec::with_capacity(6);
                for axis in 0..2 {
                    v.push(fb.composite_extract(inner.k, &[axis])?);
                }
                for axis in 0..2 {
                    for at in [inner.first, inner.last] {
                        v.push(fb.composite_extract(at, &[axis])?);
                    }
                }
                Ok(ArmEnd::FallThrough(v))
            });
            let Merged(m) = fb.if_(cx, direct, inner, Some(general))?;
            m
        }
    };
    let &[kx, ky, x0, x1, y0, y1] = found.as_slice() else {
        return Err(cx.fail("a level's filter without its footprint"));
    };
    // The layer, clamped into the array as sampling clamps it.
    let layer = match layer {
        Some(l) => {
            let layers = fb.composite_extract(size, &[2])?;
            let last = fb.binary(BinOp::ISub, layers, one)?;
            Some(fb.glsl(GlslOp::UMin, &[l, last])?)
        }
        None => None,
    };
    let any = fb.binary(BinOp::BitwiseOr, kx, ky)?;
    let blends = fb.binary(BinOp::INotEqual, any, none)?;
    let three = u32s(fb, t, 3)?;
    let last = fb.select(blends, three, none)?;
    let texels = Texels {
        decode: &texels,
        img,
        x: [x0, x1],
        y: [y0, y1],
        layer,
        level,
        word,
        border,
    };
    steps(cx, fb, t, texels, (kx, ky, m), last)
}

/// The index of a texel that lies outside a border axis: past every size's.
const OUTSIDE: u32 = u32::MAX;

/// The four texels of a level's footprint.
#[derive(Clone, Copy)]
struct Texels<'a> {
    decode: &'a xr::SrgbTexels,
    img: SValue,
    /// Each axis's near and far texel (`u32`s), [`OUTSIDE`] past a border axis's.
    x: [SValue; 2],
    y: [SValue; 2],
    layer: Option<SValue>,
    level: SValue,
    /// The sampler's word, and the texture word's border texels as [`Bits`] holds them.
    word: SValue,
    border: SValue,
}

impl Texels<'_> {
    /// The fields (a `vec4`) of the texel far along `x` where `x_far` and along `y` where `y_far`
    /// (`bool`s): its fetch, or the border's outside a border axis.
    fn fields(
        self,
        cx: &mut EmitCx<'_>,
        fb: &mut FunctionBuilder<'_>,
        t: &Tys,
        (x_far, y_far): (SValue, SValue),
    ) -> BResult<SValue> {
        let at_ty = fb.module().ty(SType::Vector {
            elem: t.u32_,
            len: 2 + u8::from(self.layer.is_some()),
        })?;
        let x = fb.select(x_far, self.x[1], self.x[0])?;
        let y = fb.select(y_far, self.y[1], self.y[0])?;
        let outside = u32s(fb, t, OUTSIDE)?;
        let past_x = fb.binary(BinOp::IEqual, x, outside)?;
        let past_y = fb.binary(BinOp::IEqual, y, outside)?;
        let past = fb.binary(BinOp::LogicalOr, past_x, past_y)?;
        let border: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
            let texel = word_border_texel(fb, t, Bits(self.border), self.word)?;
            let fields = xr::srgb_fields(fb, self.decode, texel)?;
            Ok(ArmEnd::FallThrough(vec![fields]))
        });
        let fetch: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
            let at = [&[x, y], self.layer.as_slice()].concat();
            let at = fb.composite_construct(at_ty, &at)?;
            let level = ImageOperands {
                lod: Some(self.level),
                ..ImageOperands::default()
            };
            Ok(ArmEnd::FallThrough(vec![fb.fetch(self.img, at, &level)?]))
        });
        match fb.if_(cx, past, border, Some(fetch))?.0[..] {
            [v] => Ok(v),
            _ => Err(cx.fail("a footprint's texel without its fields")),
        }
    }
}

/// The sum (an `ivec4`) over the texels `texels` of a footprint, the near one first, up to number
/// `last` (a `u32`), of each one's linear value in Metal's `1 / 8192` steps times its weight in
/// 1/65536, by the fractions `kx` and `ky` (`u32`s of 1/256) and the level's share `m` (a `u32`) of
/// 64, taken down to 1/512 of a step: a product stays under `2^31`, as a texel's steps stay under
/// `2^15`. One fetch and one decode, in a loop the driver is asked to keep: a transfer is most of
/// what it compiles here, and one texel's fields at a time leave the function's registers to a
/// wide dispatch.
fn steps(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    texels: Texels<'_>,
    (kx, ky, m): (SValue, SValue, SValue),
    last: SValue,
) -> BResult<SValue> {
    let ivec4 = fb.module().ty(SType::Vector {
        elem: t.i32_,
        len: 4,
    })?;
    let (trip, sum) = (fb.local_var(t.u32_, None)?, fb.local_var(ivec4, None)?);
    let (trip, sum) = (fb.var_ptr(trip)?, fb.var_ptr(sum)?);
    let none = u32s(fb, t, 0)?;
    let nothing = i32x4(fb, t, 0)?;
    fb.store(trip, none, MemAccess::default())?;
    fb.store(sum, nothing, MemAccess::default())?;
    let body: LoopFn<'_, EmitCx<'_>> = Box::new(move |fb, cx, lc| {
        let k = fb.load(trip, MemAccess::default())?;
        let one = u32s(fb, t, 1)?;
        let x_far = fb.binary(BinOp::BitwiseAnd, k, one)?;
        let x_far = fb.binary(BinOp::INotEqual, x_far, none)?;
        let y_far = fb.binary(BinOp::UGreaterThan, k, one)?;
        let fields = texels.fields(cx, fb, t, (x_far, y_far))?;
        let v = xr::srgb_texel(cx, fb, texels.decode, fields)?;
        let scale = f32s(fb, t, 8192.0)?;
        let scale = fb.composite_construct(t.vec4, &[scale; 4])?;
        let v = fb.binary(BinOp::FMul, v, scale)?;
        let v = fb.convert(ConvOp::ConvertFToS, v, ivec4)?;
        let whole = u32s(fb, t, 256)?;
        let side = |fb: &mut FunctionBuilder<'_>, far: SValue, f: SValue| {
            let near = fb.binary(BinOp::ISub, whole, f)?;
            fb.select(far, f, near)
        };
        let wx = side(fb, x_far, kx)?;
        let wy = side(fb, y_far, ky)?;
        let w = fb.binary(BinOp::IMul, wx, wy)?;
        let w = fb.binary(BinOp::IMul, w, m)?;
        let (near, sixth) = (u32s(fb, t, 32)?, u32s(fb, t, 6)?);
        let w = fb.binary(BinOp::IAdd, w, near)?;
        let w = fb.binary(BinOp::ShiftRightLogical, w, sixth)?;
        let w = fb.convert(ConvOp::Bitcast, w, t.i32_)?;
        let w = fb.composite_construct(ivec4, &[w; 4])?;
        let v = fb.binary(BinOp::IMul, v, w)?;
        let down = i32x4(fb, t, 7)?;
        let v = fb.binary(BinOp::ShiftRightArithmetic, v, down)?;
        let so_far = fb.load(sum, MemAccess::default())?;
        let so_far = fb.binary(BinOp::IAdd, so_far, v)?;
        fb.store(sum, so_far, MemAccess::default())?;
        let done = fb.binary(BinOp::IEqual, k, last)?;
        let exit: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
            lc.break_(fb)?;
            Ok(ArmEnd::Exits)
        });
        fb.if_(cx, done, exit, None)?;
        let next = fb.binary(BinOp::IAdd, k, one)?;
        fb.store(trip, next, MemAccess::default())
    });
    fb.loop_(cx, ONCE, body)?;
    fb.load(sum, MemAccess::default())
}

/// A loop written so that the driver compiles its body once.
const ONCE: LoopSpec = LoopSpec {
    exit_sel: None,
    unrolling: Unrolling::DontUnroll,
};

/// The `i32` constant `v` in four lanes.
fn i32x4(fb: &mut FunctionBuilder<'_>, t: &Tys, v: u64) -> BResult<SValue> {
    let c = scalar(fb, t.i32_, v)?;
    let c = value(fb, c)?;
    let ty = fb.module().ty(SType::Vector {
        elem: t.i32_,
        len: 4,
    })?;
    fb.composite_construct(ty, &[c; 4])
}

/// The `u32` constant `v`.
fn u32s(fb: &mut FunctionBuilder<'_>, t: &Tys, v: u32) -> BResult<SValue> {
    let c = scalar(fb, t.u32_, u64::from(v))?;
    value(fb, c)
}

/// The `f32` constant `v`.
fn f32s(fb: &mut FunctionBuilder<'_>, t: &Tys, v: f32) -> BResult<SValue> {
    let c = scalar(fb, t.f32_, u64::from(v.to_bits()))?;
    value(fb, c)
}

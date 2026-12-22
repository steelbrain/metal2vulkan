//! Samples and gathers of a 4:2:2 texture held as its bytes (`lower::texture::chroma`, whose docs
//! state Metal's texels and the gate), emulated by fetches of its decoded texels.
//!
//! A `float` 2D sampled image's sample, gather, pixel fetch and bicubic sample, where the function
//! decodes its texture (`lower::texture::chroma::held`: at a slot `LoweringInputs::chroma_pairs`
//! names, or through a handle whose marks name a 4:2:2 format under
//! `LoweringInputs::chroma_handles`), computes Metal's answer from the decoded texels:
//!
//! - **The sampler** is read as a runtime sampler's word (`metal::sampler::SamplerWord`): a runtime
//!   or argument buffer's sampler's own, a constexpr sampler array's its element's, read in the
//!   function; a constexpr sampler's the word of its state (`constexpr::word`), read here. Its
//!   coordinates (normalized or pixel) place the footprint: Metal's position on a clamping axis
//!   (`position::position`), the quantized or floored base texel (`bicubic::quantize`), and a
//!   constant or dynamic texel offset added as Metal adds it on a clamping axis.
//! - **The addressing** is clamp-to-edge on both axes, whatever the sampler states: Metal's
//!   `MTLPixelFormat.h` says of both `GBGR422` and `BGRG422` "When sampling, ClampToEdge is the
//!   only usable wrap mode". Each tap is its index clamped into the level, so the two taps of an
//!   axis are one texel or two neighbours.
//! - **The filter** is the word's magnification filter, at every level and bias (module docs of
//!   `lower::texture::chroma`): nearest reads the decoded texel at `floor` of Metal's position,
//!   linear blends the four decoded taps of Metal's footprint by the device's `FMix` at the
//!   fractions `k / 256`, a merged axis's fraction 0 (`linear::merged`). Metal's own sum (on the
//!   codes' grid, each term truncated) is not reproduced: the sample records
//!   `PrecisionNote::BicubicFilterArithmetic`, the emulated filters' note. A constexpr sampler's
//!   filter is known here, and its sample holds that filter's body alone; a sampler read in the
//!   function holds both, behind the branch on its word. A sampler's mip filter, level clamps,
//!   anisotropy and reduction read nothing of a texture of one level sampled at its base level.
//! - **A gather** of a component reads the four decoded taps of the linear footprint, that
//!   component of each in Vulkan's order `(x0, y1)`, `(x1, y1)`, `(x1, y0)`, `(x0, y0)`: Metal's
//!   values exactly.
//! - **A pixel fetch** (a nearest, clamp-to-edge constexpr pixel sampler) reads the decoded texel
//!   at `floor` of its coordinate plus its offset, clamped into the level.
//! - **A bicubic sample** runs Metal's bicubic filter (`bicubic::filter`) over the decoded taps,
//!   under the slot's format bits, `RGBX8Unorm`'s treatment (`metal::bicubic::texels`), with the
//!   emulated filters' note.
//!
//! A decoded texel is four fetches (`lower::texture::chroma::texel`), and the two taps of a
//! footprint's row share six (`lower::texture::chroma::row`), so a linear sample or a gather reads
//! twelve texels where the device's access reads four, a nearest sample four, a sample through a
//! sampler read in the function sixteen in its two bodies, and a bicubic sample sixty-four.

use crate::lower::emit::EmitCx;
use crate::lower::texture::chroma::{self, Bound, Image};
use crate::lower::texture::TexelClass;
use crate::metal::sampler::SamplerWord;
use crate::pipeline::sym::SamplerRef;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp, GlslOp, ImageOperands, ImageQuery, Type as SType};

use super::bicubic::{
    footprint_on, scalar, value, Bicubic, Footprint, Tap, TapAddress, Texels, Tys,
};
use super::{BindingKey, CombinedImage, HeapKey, Offset, Pixel, SampleOp, Sampling, Source};

/// Whether sampling `s` of image `image` may read a 4:2:2 texture: a `float` 2D sampled image (not
/// an array, a cube or a depth texture) that a sample or a gather without a comparison, a pixel
/// fetch or a bicubic sample reads.
pub(super) fn reaches(s: &Sampling, image: CombinedImage) -> bool {
    let op = matches!(
        s.op,
        SampleOp::Sample { dref: None, .. }
            | SampleOp::Gather { dref: None, .. }
            | SampleOp::PixelFetch { .. }
            | SampleOp::Bicubic(_)
    );
    op && image.texel == TexelClass::Float
        && image.plane == 2
        && !image.arrayed
        && !s.cube
        && !s.depth
}

/// Where the texture sampling `s` reads is bound: a slot, or a heap element's handle.
pub(super) fn bound(s: &Sampling) -> Bound {
    match s.source {
        Source::Combined(key) => Bound::Slot(key.texture),
        Source::SlotSampler { key, .. } => Bound::Slot(key.texture),
        Source::Heap { handle, .. }
        | Source::HeapSampler { handle, .. }
        | Source::HeapArray { handle, .. } => Bound::Handle(handle),
    }
}

/// The device's value `native` of sampling `s` (a `vec4` of `f32`, a bicubic sample's as its
/// result holds it) of image `image`: Metal's answer from the decoded texels where the function
/// decodes its texture (module docs), else `native`. A sampling that cannot read such a texture
/// ([`reaches`]) is `native`.
pub(super) fn sampled(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: CombinedImage,
    native: SValue,
) -> BResult<SValue> {
    if !reaches(s, image) {
        return Ok(native);
    }
    let Some(held) = chroma::held(cx, fb, bound(s))? else {
        return Ok(native);
    };
    let v = chroma::chosen(cx, fb, held, vec![native], move |fb, cx, bgrg| {
        Ok(vec![decoded(cx, fb, s, image, bgrg)?])
    })?;
    match v[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("a 4:2:2 sample without its texel")),
    }
}

/// The word of a 4:2:2 decode's sampler (`metal::sampler::SamplerWord`): a constexpr sampler's,
/// known here, or one read in the function (a `u32`).
#[derive(Clone, Copy)]
pub(super) enum Word {
    Known(u32),
    Read(SValue),
}

/// A flag of a sampler's word: known here, or read in the function (a `bool`).
#[derive(Clone, Copy)]
pub(super) enum Flag {
    Known(bool),
    Read(SValue),
}

impl Word {
    /// Whether the word sets `bit`.
    pub(super) fn flag(self, fb: &mut FunctionBuilder<'_>, t: &Tys, bit: u32) -> BResult<Flag> {
        Ok(match self {
            Word::Known(w) => Flag::Known(w & bit != 0),
            Word::Read(word) => {
                let b = scalar(fb, t.u32_, u64::from(bit))?;
                let b = value(fb, b)?;
                let set = fb.binary(BinOp::BitwiseAnd, word, b)?;
                let zero = scalar(fb, t.u32_, 0)?;
                let zero = value(fb, zero)?;
                Flag::Read(fb.binary(BinOp::INotEqual, set, zero)?)
            }
        })
    }
}

/// The word of the sampler sampling `s` reads (`metal::sampler::SamplerWord`): a runtime or
/// argument buffer's sampler's, a constexpr sampler array's its element's, read in the function; a
/// constexpr sampler's of its state, known here.
pub(super) fn sampler_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
) -> BResult<Word> {
    let known = |cx: &mut EmitCx<'_>, words: [u64; 2]| {
        super::constexpr::word(words)
            .map(|w| w.0)
            .map_err(|e| cx.fail(format!("a 4:2:2 sample's constexpr sampler: {e}")))
    };
    match s.source {
        Source::Combined(BindingKey { sampler, .. })
        | Source::Heap {
            key: HeapKey { sampler, .. },
            ..
        } => match sampler {
            SamplerRef::Slot(n) => Ok(Word::Read(super::emit::sampler_word(
                cx,
                fb,
                Pixel::Spec(n),
            )?)),
            SamplerRef::Constexpr(words) => Ok(Word::Known(known(cx, words)?)),
        },
        Source::HeapSampler { sampler, .. } | Source::SlotSampler { sampler, .. } => Ok(
            Word::Read(super::emit::sampler_word(cx, fb, Pixel::Heap(sampler))?),
        ),
        Source::HeapArray { sampler, key, .. } => {
            let samplers = usize::try_from(key.array)
                .ok()
                .and_then(|a| cx.plan.families.sampler.arrays.get(a))
                .map(|a| a.samplers.clone());
            let Some(samplers) = samplers else {
                return Err(cx.fail(format!("constexpr sampler array {key:?} is not planned")));
            };
            let (element, _) = super::emit::array_element(cx, fb, sampler, key)?;
            let mut word = None;
            for (k, words) in (0u32..).zip(samplers) {
                let w = fb.u32_const(known(cx, words)?)?;
                let w = fb.module().const_value(w)?;
                word = Some(match word {
                    None => w,
                    Some(v) => {
                        let k = fb.u32_const(k)?;
                        let k = fb.module().const_value(k)?;
                        let is = fb.binary(BinOp::IEqual, element, k)?;
                        fb.select(is, w, v)?
                    }
                });
            }
            word.map(Word::Read)
                .ok_or_else(|| cx.fail("a sampler array without samplers"))
        }
    }
}

/// The base level's operands of a decode's fetches.
fn base_level(fb: &mut FunctionBuilder<'_>) -> BResult<ImageOperands> {
    let zero = fb.u32_const(0)?;
    let zero = fb.module().const_value(zero)?;
    Ok(ImageOperands {
        lod: Some(zero),
        ..ImageOperands::default()
    })
}

/// The decoded value at `site` (a tap of each plane axis) of footprint `fp` over 4:2:2 image `im`,
/// or the border texel where the tap lies outside a border axis: a bicubic sample's tap.
pub(super) fn tap(
    fb: &mut FunctionBuilder<'_>,
    fp: &Footprint,
    im: &Image,
    site: &[Tap],
) -> BResult<SValue> {
    let (at, inside) = fp.site(fb, site)?;
    let ops = base_level(fb)?;
    let v = chroma::texel(fb, im, at, &ops)?;
    fp.border(fb, v, inside)
}

/// The texel offset of sampling `s` as the footprint places it: a constant's lanes for its taps,
/// or a dynamic offset's value as Metal reads it (`emit::metal_offset`) with its lanes.
pub(super) fn offsets<'a>(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    offset: Option<&'a Offset>,
    lanes: u8,
) -> BResult<(Option<&'a [i32]>, Option<(SValue, u8)>)> {
    Ok(match offset {
        None => (None, None),
        Some(Offset::Const(k)) => (Some(k.as_slice()), None),
        Some(Offset::Dynamic(v, _) | Offset::Centred(v)) => (
            None,
            Some((super::emit::metal_offset(cx, fb, *v, lanes)?, lanes)),
        ),
    })
}

/// One plane axis of a 4:2:2 footprint: Metal's texel-space position (an `f32`), the base level's
/// size (a `u32`), and the texel offset added to its base texel (an `int`), where one is.
#[derive(Clone, Copy)]
pub(super) struct Axis {
    x: SValue,
    n: SValue,
    offset: Option<SValue>,
}

/// The plane axes (`s`, then `t`) of sampling `s` at coordinate `coord` (a `vec2`) over an image
/// whose base level's size is `size` (a `uvec2`), its coordinates in pixels where `pixel` (module
/// docs), its offset `(constant, dynamic)`.
pub(super) fn axes(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (coord, pixel): (SValue, Flag),
    size: SValue,
    (constant, dynamic): (Option<&[i32]>, Option<(SValue, u8)>),
) -> BResult<[Axis; 2]> {
    let axis = |fb: &mut FunctionBuilder<'_>, a: u32| -> BResult<Axis> {
        let c = fb.composite_extract(coord, &[a])?;
        let n = fb.composite_extract(size, &[a])?;
        let x = match pixel {
            Flag::Known(true) => c,
            Flag::Known(false) => super::position::position(fb, c, n, TapAddress::Edge)?.0,
            Flag::Read(p) => {
                let x = super::position::position(fb, c, n, TapAddress::Edge)?.0;
                fb.select(p, c, x)?
            }
        };
        let offset = match (dynamic, constant.and_then(|k| k.get(a as usize))) {
            (Some((v, 1)), _) if a == 0 => Some(v),
            (Some((v, lanes)), _) if a < u32::from(lanes) => Some(fb.composite_extract(v, &[a])?),
            (Some(_), _) | (None, None | Some(&0)) => None,
            (None, Some(&k)) => Some(super::bicubic::i32_value(fb, t, k)?),
        };
        Ok(Axis { x, n, offset })
    };
    Ok([axis(fb, 0)?, axis(fb, 1)?])
}

/// Index `i` (an `int`) clamped into an axis of `n` texels (a `u32`), as a `u32`.
fn clamped(fb: &mut FunctionBuilder<'_>, t: &Tys, i: SValue, n: SValue) -> BResult<SValue> {
    let zero = super::bicubic::i32_value(fb, t, 0)?;
    let one = super::bicubic::i32_value(fb, t, 1)?;
    let extent = fb.convert(ConvOp::Bitcast, n, t.i32_)?;
    let last = fb.binary(BinOp::ISub, extent, one)?;
    let at = fb.glsl(GlslOp::SClamp, &[i, zero, last])?;
    fb.convert(ConvOp::Bitcast, at, t.u32_)
}

/// A linear footprint's taps on axis `a`, `i` and `i + 1` clamped into the level (`u32`s), and
/// its fraction's 1/256 steps (a `u32`), 0 where both taps are one texel (`linear::merged`).
pub(super) fn linear_axis(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    a: Axis,
) -> BResult<(SValue, SValue, SValue)> {
    let (i, k) = super::bicubic::quantize(fb, t, a.x, a.offset)?;
    let one = super::bicubic::i32_value(fb, t, 1)?;
    let next = fb.binary(BinOp::IAdd, i, one)?;
    let lo = clamped(fb, t, i, a.n)?;
    let hi = clamped(fb, t, next, a.n)?;
    let k = super::linear::merged(fb, t, k, [(lo, None), (hi, None)])?;
    Ok((lo, hi, k))
}

/// The decoded texel of the nearest footprint of `axes` over image `im`: each axis's `floor` of
/// Metal's position, clamped into the level.
fn nearest(fb: &mut FunctionBuilder<'_>, t: &Tys, axes: [Axis; 2], im: &Image) -> BResult<SValue> {
    let mut at = Vec::with_capacity(2);
    for a in axes {
        let i = super::bicubic::floor_index(fb, t, a.x, a.offset)?;
        at.push(clamped(fb, t, i, a.n)?);
    }
    let uv2 = fb.module().ty(SType::Vector {
        elem: t.u32_,
        len: 2,
    })?;
    let at = fb.composite_construct(uv2, &at)?;
    let ops = base_level(fb)?;
    chroma::texel(fb, im, at, &ops)
}

/// The decoded texels of the linear footprint of `axes` over image `im`, `(i, j)`, `(i + 1, j)`,
/// `(i, j + 1)`, `(i + 1, j + 1)`, each row's two from its shared fetches
/// (`lower::texture::chroma::row`), and the fractions' 1/256 steps of the `s` and `t` axes.
fn quad(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    [s, tt]: [Axis; 2],
    im: &Image,
) -> BResult<([SValue; 4], [SValue; 2])> {
    let (x0, x1, kx) = linear_axis(fb, t, s)?;
    let (y0, y1, ky) = linear_axis(fb, t, tt)?;
    let ops = base_level(fb)?;
    let [t00, t01] = chroma::row(fb, im, (x0, x1), y0, &ops)?;
    let [t10, t11] = chroma::row(fb, im, (x0, x1), y1, &ops)?;
    Ok(([t00, t01, t10, t11], [kx, ky]))
}

/// Metal's linear sample of the footprint of `axes` over image `im` (module docs).
fn linear(fb: &mut FunctionBuilder<'_>, t: &Tys, axes: [Axis; 2], im: &Image) -> BResult<SValue> {
    let (taps, [kx, ky]) = quad(fb, t, axes, im)?;
    let fx = super::extended::fraction(fb, t, kx)?;
    let fy = super::extended::fraction(fb, t, ky)?;
    super::extended::bilinear(fb, taps, (fx, fy))
}

/// Metal's answer of sampling `s` of 4:2:2 image `image` (`BGRG422` where `bgrg`), in the open
/// block of the decode's branch (module docs).
fn decoded(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: CombinedImage,
    bgrg: SValue,
) -> BResult<SValue> {
    // A sampled image is consumed in the block that makes it: the arm makes its own.
    let (si, _, _) = super::emit::sampled_image(cx, fb, s.source)?;
    let img = fb.image(si)?;
    let im = Image::new(fb, img, bgrg)?;
    let t = Tys::new(fb)?;
    let coord = super::emit::plane_coord(cx, fb, s)?;
    if let SampleOp::Bicubic(b) = &s.op {
        // The taps clamp to the edge, whatever the sampler states (module docs).
        let b = &Bicubic {
            address: vec![TapAddress::Edge; b.address.len()],
            ..b.clone()
        };
        let bits = super::bicubic::format_bits(cx, fb, b.texture)?;
        let half = super::bicubic::half_result(cx, s)?;
        let span = b.span();
        let taps = b.taps(span);
        let zero = fb.u32_const(0)?;
        let zero = value(fb, zero)?;
        let size = fb.query(ImageQuery::SizeLod(zero), img)?;
        let fp = footprint_on(cx, fb, &t, s, (size, image), bits, &taps)?;
        let x = super::bicubic::filter(cx, fb, (&t, &fp, size), b, bits, Texels::Chroma(&im))?;
        return super::bicubic::narrowed(fb, x, half);
    }
    let (word, offset) = match &s.op {
        SampleOp::Sample { offset, .. } | SampleOp::Gather { offset, .. } => {
            (Some(sampler_word(cx, fb, s)?), offset.as_ref())
        }
        SampleOp::PixelFetch { offset } => (None, offset.as_ref()),
        _ => return Err(cx.fail("a 4:2:2 sampling of another operation")),
    };
    // A pixel fetch's sampler: nearest and pixel coordinates.
    let pixel = match word {
        Some(w) => w.flag(fb, &t, SamplerWord::PIXEL_COORDINATES)?,
        None => Flag::Known(true),
    };
    let offset = offsets(cx, fb, offset, s.lanes)?;
    let axes = axes(fb, &t, (coord, pixel), im.size, offset)?;
    match (&s.op, word) {
        (SampleOp::Gather { component, .. }, _) => {
            let ([t00, t01, t10, t11], _) = quad(fb, &t, axes, &im)?;
            let mut lanes = Vec::with_capacity(4);
            for v in [t10, t11, t01, t00] {
                lanes.push(fb.composite_extract(v, &[*component])?);
            }
            fb.composite_construct(t.vec4, &lanes)
        }
        // The magnification filter decides, at every level.
        (SampleOp::Sample { .. }, Some(word)) => {
            match word.flag(fb, &t, SamplerWord::MAG_LINEAR)? {
                Flag::Known(true) => linear(fb, &t, axes, &im),
                Flag::Known(false) => nearest(fb, &t, axes, &im),
                Flag::Read(magnifies) => {
                    let t = &t;
                    let filtered: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
                        Ok(ArmEnd::FallThrough(vec![linear(fb, t, axes, &im)?]))
                    });
                    let point: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
                        Ok(ArmEnd::FallThrough(vec![nearest(fb, t, axes, &im)?]))
                    });
                    let Merged(m) = fb.if_(cx, magnifies, filtered, Some(point))?;
                    match m[..] {
                        [v] => Ok(v),
                        _ => Err(cx.fail("a 4:2:2 sample without its merged filter")),
                    }
                }
            }
        }
        (SampleOp::PixelFetch { .. }, None) => nearest(fb, &t, axes, &im),
        _ => Err(cx.fail("a 4:2:2 sampling of another operation")),
    }
}

/// The taps at image coordinates `at` (`uvec2`s) of candidate `s` of a shared bicubic emulation
/// (`super::shared`), whose image is `img` and whose device fetches are `native`: each tap decoded
/// where the function decodes the candidate's slot (module docs), else `native`. A candidate that
/// cannot hold such a texture (a 1D or array one) is `native`.
pub(super) fn candidate_taps(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    img: SValue,
    at: &[SValue],
    native: Vec<SValue>,
) -> BResult<Vec<SValue>> {
    let Source::Combined(key) = s.source else {
        return Ok(native);
    };
    if s.lanes != 2 || s.layer.is_some() || s.cube || s.depth {
        return Ok(native);
    }
    let Some(held) = chroma::held(cx, fb, Bound::Slot(key.texture))? else {
        return Ok(native);
    };
    chroma::chosen(cx, fb, held, native, move |fb, _, bgrg| {
        let im = Image::new(fb, img, bgrg)?;
        let ops = base_level(fb)?;
        let mut v = Vec::with_capacity(at.len());
        for &a in at {
            v.push(chroma::texel(fb, &im, a, &ops)?);
        }
        Ok(v)
    })
}

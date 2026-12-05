//! Samples and gathers of a 4:2:2 texture held as its bytes (`lower::texture::chroma`, whose docs
//! state Metal's texels and the gate), emulated by fetches of its decoded texels.
//!
//! A `float` 2D sampled image's sample, gather, pixel fetch and bicubic sample keep the device's
//! own access, and where the stage's `SpecKey::ChromaPairs` holds and the texture's word names a
//! 4:2:2 format, a branch computes Metal's answer from the decoded texels instead, which the merge
//! selects:
//!
//! - **The sampler** is read as a runtime sampler's word (`metal::sampler::SamplerWord`): a runtime
//!   or argument buffer's sampler's own, a constexpr sampler's the word of its state
//!   (`constexpr::word`), a constexpr sampler array's its element's. The footprint, its addressing
//!   under the word's address modes and coordinates, a constant or dynamic texel offset placed as
//!   Metal places it, and a tap outside a border axis reading the border texel through the
//!   format's channels are the emulated filters' (`bicubic::footprint_of_image`, `position`).
//! - **The filter** is the word's magnification filter, at every level and bias (module docs of
//!   `lower::texture::chroma`): nearest reads the decoded texel at `floor` of Metal's position,
//!   linear blends the four decoded taps of Metal's footprint by the device's `FMix` at the
//!   fractions `k / 256`, a merged axis's fraction 0 (`linear::merged`). Metal's own sum (on the
//!   codes' grid, each term truncated) is not reproduced: the sample records
//!   `PrecisionNote::BicubicFilterArithmetic`, the emulated filters' note. A sampler's mip filter,
//!   level clamps, anisotropy and reduction read nothing of a texture of one level sampled at
//!   its base level.
//! - **A gather** of a component reads the four decoded taps of the linear footprint, that
//!   component of each in Vulkan's order `(x0, y1)`, `(x1, y1)`, `(x1, y0)`, `(x0, y0)`: Metal's
//!   values exactly.
//! - **A pixel fetch** (a nearest, clamp-to-edge constexpr pixel sampler) reads the decoded texel
//!   at `floor` of its coordinate plus its offset, clamped into the level.
//! - **A bicubic sample** runs Metal's bicubic filter (`bicubic::filter`) over the decoded taps,
//!   under the slot's format bits, `RGBX8Unorm`'s treatment (`metal::bicubic::texels`), with the
//!   emulated filters' note.
//!
//! The decoded taps of a footprint are each four fetches (`lower::texture::chroma::texel`), so a
//! linear sample or a gather reads sixteen texels where the device's access reads four, and a
//! bicubic sample sixty-four.

use crate::lower::emit::EmitCx;
use crate::lower::texture::chroma::{self, Image};
use crate::lower::texture::extended_unorm::Word;
use crate::lower::texture::TexelClass;
use crate::metal::bicubic::BicubicTexels;
use crate::metal::sampler::SamplerWord;
use crate::metal::{PixelFormat, TextureSwizzleChannels};
use crate::pipeline::sym::SamplerRef;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ImageOperands, ImageQuery};

use super::bicubic::{
    footprint_of_image, footprint_on, scalar, value, Addressing, Bits, Footprint, Tap, TapAddress,
    TapBase, Taps, Texels, Tys,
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

/// The word a site of sampling `s` reads of its texture: a slot's, or a heap element's handle.
fn texture_word(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, s: &Sampling) -> BResult<Word> {
    Ok(match s.source {
        Source::Combined(key) => Word::Slot(key.texture),
        Source::Heap { handle, .. }
        | Source::HeapSampler { handle, .. }
        | Source::HeapArray { handle, .. } => Word::Heap(cx.operand(fb, handle)?),
    })
}

/// The device's value `native` of sampling `s` (a `vec4` of `f32`, a bicubic sample's as its
/// result holds it) of image `image`: Metal's answer from the decoded texels where the stage's
/// `SpecKey::ChromaPairs` holds and the texture's word names a 4:2:2 format (module docs), else
/// `native`. A sampling that cannot read such a texture ([`reaches`]) is `native`.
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
    let word = texture_word(cx, fb, s)?;
    let (held, bgrg) = chroma::held(cx, fb, word)?;
    let decoded: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let v = decoded(cx, fb, s, image, bgrg)?;
        Ok(ArmEnd::FallThrough(vec![v]))
    });
    let device: ArmFn<'_, EmitCx<'_>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![native])));
    let Merged(m) = fb.if_(cx, held, decoded, Some(device))?;
    match m[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("a 4:2:2 sample without its merged texel")),
    }
}

/// The word of the sampler sampling `s` reads (`metal::sampler::SamplerWord`): a runtime or
/// argument buffer's sampler's, a constexpr sampler's of its state, a constexpr sampler array's
/// its element's.
fn sampler_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
) -> BResult<SValue> {
    let constant = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, words: [u64; 2]| {
        let w = super::constexpr::word(words)
            .map_err(|e| cx.fail(format!("a 4:2:2 sample's constexpr sampler: {e}")))?;
        let c = fb.u32_const(w.0)?;
        fb.module().const_value(c)
    };
    match s.source {
        Source::Combined(BindingKey { sampler, .. })
        | Source::Heap {
            key: HeapKey { sampler, .. },
            ..
        } => match sampler {
            SamplerRef::Slot(n) => super::emit::sampler_word(cx, fb, Pixel::Spec(n)),
            SamplerRef::Constexpr(words) => constant(cx, fb, words),
        },
        Source::HeapSampler { sampler, .. } => {
            super::emit::sampler_word(cx, fb, Pixel::Heap(sampler))
        }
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
                let w = constant(cx, fb, words)?;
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
            word.ok_or_else(|| cx.fail("a sampler array without samplers"))
        }
    }
}

/// The format bits a footprint's border texel reads: `RGBX8Unorm`'s treatment, which a 4:2:2
/// format shares (`metal::bicubic::texels`), with its border texels unswizzled.
fn border_bits(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<Bits> {
    let Some(b) = crate::metal::bicubic::texels(PixelFormat::GBGR422) else {
        return Err(cx.fail("a 4:2:2 format without its texel treatment"));
    };
    let b: BicubicTexels = b.with_border(PixelFormat::GBGR422, TextureSwizzleChannels::DEFAULT);
    let t = Tys::new(fb)?;
    let c = scalar(fb, t.u32_, u64::from(b.0))?;
    Ok(Bits(value(fb, c)?))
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
/// or the border texel where the tap lies outside a border axis.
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
fn offsets<'a>(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    offset: Option<&'a Offset>,
    lanes: u8,
) -> BResult<(Option<&'a [i32]>, Option<(SValue, u8)>)> {
    Ok(match offset {
        None => (None, None),
        Some(Offset::Const(k)) => (Some(k.as_slice()), None),
        Some(Offset::Dynamic(v, _)) => (
            None,
            Some((super::emit::metal_offset(cx, fb, *v, lanes)?, lanes)),
        ),
    })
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
    let bits = border_bits(cx, fb)?;
    let edges = [TapAddress::Edge; 2];
    let (word, offset) = match &s.op {
        SampleOp::Sample { offset, .. } | SampleOp::Gather { offset, .. } => {
            (Some(sampler_word(cx, fb, s)?), offset.as_ref())
        }
        SampleOp::PixelFetch { offset } => (None, offset.as_ref()),
        _ => return Err(cx.fail("a 4:2:2 sampling of another operation")),
    };
    let addressing = match word {
        Some(word) => Addressing::Word { word, axes: 2 },
        // A pixel fetch's sampler: nearest, pixel coordinates, clamping to the edge.
        None => Addressing::Modes {
            address: &edges,
            border: crate::air::abi::BorderColor::TransparentBlack,
            pixel: true,
        },
    };
    let (constant, dynamic) = offsets(cx, fb, offset, s.lanes)?;
    let t = &t;
    let footprint = |fb: &mut FunctionBuilder<'_>, span: &[i32], base: TapBase| {
        let taps = Taps {
            addressing,
            offset: constant,
            span,
            base,
            level: None,
        };
        footprint_of_image(fb, t, (coord, None, dynamic), (img, image), bits, &taps)
    };
    match (&s.op, word) {
        (SampleOp::Gather { component, .. }, _) => {
            let fp = footprint(fb, &[0, 1], TapBase::Quantized)?;
            let [x0, x1, y0, y1] = quad(cx, &fp)?;
            let mut lanes = Vec::with_capacity(4);
            for site in [[x0, y1], [x1, y1], [x1, y0], [x0, y0]] {
                let v = tap(fb, &fp, &im, &site)?;
                lanes.push(fb.composite_extract(v, &[*component])?);
            }
            fb.composite_construct(t.vec4, &lanes)
        }
        (SampleOp::Sample { .. }, Some(word)) => {
            // The magnification filter decides, at every level.
            let bit = scalar(fb, t.u32_, u64::from(SamplerWord::MAG_LINEAR))?;
            let bit = value(fb, bit)?;
            let set = fb.binary(BinOp::BitwiseAnd, word, bit)?;
            let zero = scalar(fb, t.u32_, 0)?;
            let zero = value(fb, zero)?;
            let linear = fb.binary(BinOp::INotEqual, set, zero)?;
            let filtered: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
                let fp = footprint(fb, &[0, 1], TapBase::Quantized)?;
                let [x0, x1, y0, y1] = quad(cx, &fp)?;
                let [(kx, _), (ky, _)] = &fp.axes[..] else {
                    return Err(cx.fail("a 4:2:2 linear sample without two plane axes"));
                };
                let (kx, ky) = (*kx, *ky);
                let mut taps = Vec::with_capacity(4);
                for site in [[x0, y0], [x1, y0], [x0, y1], [x1, y1]] {
                    taps.push(tap(fb, &fp, &im, &site)?);
                }
                let kx = super::linear::merged(fb, t, kx, [x0, x1])?;
                let ky = super::linear::merged(fb, t, ky, [y0, y1])?;
                let fx = super::extended::fraction(fb, t, kx)?;
                let fy = super::extended::fraction(fb, t, ky)?;
                let [t00, t01, t10, t11] = taps[..] else {
                    return Err(cx.fail("a 4:2:2 linear sample without its four taps"));
                };
                let v = super::extended::bilinear(fb, [t00, t01, t10, t11], (fx, fy))?;
                Ok(ArmEnd::FallThrough(vec![v]))
            });
            let nearest: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
                let fp = footprint(fb, &[0], TapBase::Floor)?;
                let v = nearest(cx, fb, &fp, &im)?;
                Ok(ArmEnd::FallThrough(vec![v]))
            });
            let Merged(m) = fb.if_(cx, linear, filtered, Some(nearest))?;
            match m[..] {
                [v] => Ok(v),
                _ => Err(cx.fail("a 4:2:2 sample without its merged filter")),
            }
        }
        (SampleOp::PixelFetch { .. }, None) => {
            let fp = footprint(fb, &[0], TapBase::Floor)?;
            nearest(cx, fb, &fp, &im)
        }
        _ => Err(cx.fail("a 4:2:2 sampling of another operation")),
    }
}

/// The decoded texel of a nearest footprint `fp` (one tap per plane axis) of image `im`.
fn nearest(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    fp: &Footprint,
    im: &Image,
) -> BResult<SValue> {
    let [(_, xs), (_, ys)] = &fp.axes[..] else {
        return Err(cx.fail("a 4:2:2 nearest sample without two plane axes"));
    };
    let (&[x], &[y]) = (xs.as_slice(), ys.as_slice()) else {
        return Err(cx.fail("a 4:2:2 nearest axis without its tap"));
    };
    tap(fb, fp, im, &[x, y])
}

/// The two taps of each plane axis of a linear footprint `fp`: `x0`, `x1`, `y0`, `y1`.
fn quad(cx: &mut EmitCx<'_>, fp: &Footprint) -> BResult<[Tap; 4]> {
    let [(_, xs), (_, ys)] = &fp.axes[..] else {
        return Err(cx.fail("a 4:2:2 footprint without two plane axes"));
    };
    let (&[x0, x1], &[y0, y1]) = (xs.as_slice(), ys.as_slice()) else {
        return Err(cx.fail("a 4:2:2 footprint axis without two taps"));
    };
    Ok([x0, x1, y0, y1])
}

/// The taps at image coordinates `at` (`uvec2`s) of candidate `s` of a shared bicubic emulation
/// (`super::shared`), whose image is `img` and whose device fetches are `native`: each tap decoded
/// where the stage's `SpecKey::ChromaPairs` holds and the candidate's word names a 4:2:2 format,
/// else `native`. A candidate that cannot hold such a texture (a 1D or array one) is `native`.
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
    let n = native.len();
    let (held, bgrg) = chroma::held(cx, fb, Word::Slot(key.texture))?;
    let decoded: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
        let im = Image::new(fb, img, bgrg)?;
        let ops = base_level(fb)?;
        let mut v = Vec::with_capacity(at.len());
        for &a in at {
            v.push(chroma::texel(fb, &im, a, &ops)?);
        }
        Ok(ArmEnd::FallThrough(v))
    });
    let device: ArmFn<'_, EmitCx<'_>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(native)));
    let Merged(m) = fb.if_(cx, held, decoded, Some(device))?;
    match m.len() == n {
        true => Ok(m),
        false => Err(cx.fail("a shared 4:2:2 candidate without its merged taps")),
    }
}

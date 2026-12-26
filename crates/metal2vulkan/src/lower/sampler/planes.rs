//! Samples, gathers and pixel fetches of a texture held as its planes (`lower::texture::planes`,
//! whose docs state Metal's texels, its addressing, and where a function converts).
//!
//! A `float` 2D sampled image's sample without a comparison, where the function converts its
//! texture, reads Metal's texel at the texel the coordinate selects through a sampler whose filters
//! are both nearest, exactly; through any other, it samples both planes by the same sampler at each
//! axis's addressed coordinate and converts the two samples (`planes::sampled`):
//! `PrecisionNote::PlaneSampleConversion`. Its gather without a comparison reads Metal's texel at
//! each of the footprint's four texels and hands back the gathered component of each
//! (`planes::gathered`), exactly. The sampler's filters, address modes and border colour are its
//! word's (`metal::sampler::SamplerWord`), known for a constexpr sampler and read for any other. A
//! pixel fetch reads Metal's texel at the texel it fetches (`planes::texel`), exactly. A sample at
//! the fragment's implicit level computes Metal's value beside the device's and selects one
//! (`planes::chosen`), its derivatives in uniform control flow; a gather, a pixel fetch and a
//! sample at an explicit level or by gradients take no implicit derivative and compute Metal's
//! value only in a branch taken where the texture is held as its planes (`planes::branched`). A
//! bicubic sample runs Metal's bicubic filter over Metal's texel at each tap ([`filtered`]). An
//! `RGB10A8_2P_XR10` texture's alpha is its alpha plane's own sample at the site's coordinate with
//! its operands, its gather there, or its texel at a pixel fetch's: read beside the device's
//! sample at the fragment's implicit level (`planes::with_alpha`), else in a branch taken only for
//! that format (`planes::alpha_branched`). Its red, green and blue are its color plane's, decoded
//! as `BGR10_XR`'s (`lower::texture::extended_unorm`).

use crate::lower::emit::EmitCx;
use crate::lower::texture::planes::{self, Axis, Flag, SamplerFlags};
use crate::metal::sampler::SamplerWord;
use crate::metal::{SamplerAddressMode, SamplerBorderColor};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ImageOperands};

use super::bicubic::{Bicubic, Texels};
use super::chroma::{bound, reaches, sampler_word, Word};
use super::emit::Parts;
use super::{CombinedImage, SampleOp, Sampling};

/// The device's sample or gather `native` (a `vec4` of `f32`) of sampling `s` of image `image`
/// through `parts` at `coord` with operands `ops`: the converted sample or Metal's gather where the
/// function converts its texture (module docs), else `native`; an `RGB10A8_2P_XR10` texel's alpha
/// its alpha plane's sample, or its alpha plane's gather for a gather of its alpha
/// (`planes::with_alpha`, `planes::alpha_branched`).
pub(super) fn sampled(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    (image, parts): (CombinedImage, Parts),
    sample: (SValue, ImageOperands),
    native: SValue,
) -> BResult<SValue> {
    let gather = match s.op {
        SampleOp::Sample { dref: None, .. } => None,
        SampleOp::Gather {
            dref: None,
            component,
            ..
        } => Some(component),
        _ => return Ok(native),
    };
    if !reaches(s, image) {
        return Ok(native);
    }
    let Some(held) = planes::held(cx, fb, bound(s))? else {
        return Ok(native);
    };
    let access = (parts, sample, gather, native);
    let (coord, ops) = sample;
    // A sample at the fragment's implicit level takes the derivatives of its coordinate, which
    // need uniform control flow: both values are computed and one chosen, and an
    // `RGB10A8_2P_XR10` texture's alpha plane is sampled beside them at the site's coordinate with
    // its operands.
    if gather.is_none() && ops.lod.is_none() && ops.grad.is_none() {
        let chroma = planes::chroma_image(cx, fb, bound(s))?;
        let si = fb.sampled_image(chroma, parts.sampler)?;
        let plane = fb.sample(si, coord, None, false, &ops)?;
        let v = metal_value(cx, fb, &held, s, access)?;
        let v = planes::chosen(fb, &held, v, native)?;
        return planes::with_alpha(fb, &held, plane, v);
    }
    let alpha = held.clone();
    let v = planes::branched(cx, fb, held, native, move |cx, fb, held| {
        metal_value(cx, fb, held, s, access)
    })?;
    // A gather of an `RGB10A8_2P_XR10` texture's red, green or blue is its color plane's, which
    // `lower::texture::extended_unorm` decodes; a gather of its alpha (component 3, which no
    // swizzle moves: such a texture is unswizzled) is its alpha plane's.
    if gather.is_some_and(|component| component != 3) {
        return Ok(v);
    }
    let plane = move |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>| {
        let chroma = planes::chroma_image(cx, fb, bound(s))?;
        let si = fb.sampled_image(chroma, parts.sampler)?;
        match gather {
            None => fb.sample(si, coord, None, false, &ops),
            Some(_) => fb.gather(si, coord, 0, &ops),
        }
    };
    planes::alpha_branched(cx, fb, &alpha, v, (plane, gather.is_some()))
}

/// Metal's value (a `vec4` of `f32`) of sampling `s` of a texture held as its planes `held`,
/// through `parts` at `sample`'s coordinate with its operands: the gathered component of each
/// footprint texel where `gather` names one, else the sample, whose device sample of the luma plane
/// is `native`.
fn metal_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    held: &planes::Held,
    s: &Sampling,
    (parts, sample, gather, native): (Parts, (SValue, ImageOperands), Option<u32>, SValue),
) -> BResult<SValue> {
    let chroma = planes::chroma_image(cx, fb, bound(s))?;
    let flags = sampler_flags(cx, fb, s)?;
    let images = planes::Planes {
        luma: parts.img,
        chroma,
        sampler: parts.sampler,
    };
    match gather {
        Some(component) => planes::gathered(fb, held, images, sample, component, flags),
        None => planes::sampled(fb, held, images, sample, flags, native),
    }
}

/// What sampling `s` reads of its sampler's word (`metal::sampler::SamplerWord`): known here for
/// a constexpr sampler, else read in the function.
fn sampler_flags(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
) -> BResult<SamplerFlags> {
    use SamplerAddressMode as M;
    const BORDER: [M; 2] = [M::ClampToZero, M::ClampToBorderColor];
    let [s_shift, t_shift, _] = SamplerWord::ADDRESS_SHIFT;
    let white = SamplerBorderColor::OpaqueWhite.as_raw();
    let k = |fb: &mut FunctionBuilder<'_>, v: u32| -> BResult<SValue> { fb.u32_value(v) };
    match sampler_word(cx, fb, s)? {
        Word::Known(w) => {
            let axis = |fb: &mut FunctionBuilder<'_>, shift: u32| -> BResult<Axis> {
                let mode = (w >> shift) & 0b111;
                let border = BORDER.iter().any(|m| m.as_raw() == mode);
                Ok(Axis {
                    mode: k(fb, mode)?,
                    border: Flag::Known(border),
                })
            };
            let border = (w & SamplerWord::BORDER) >> SamplerWord::BORDER_SHIFT;
            Ok(SamplerFlags {
                nearest: Flag::Known(w & SamplerWord::LINEAR == 0),
                axes: [axis(fb, s_shift)?, axis(fb, t_shift)?],
                white: Flag::Known(border == white),
            })
        }
        Word::Read(w) => {
            // The word's field at `shift` of `mask`'s bits.
            let field = |fb: &mut FunctionBuilder<'_>, shift: u32, mask: u32| -> BResult<SValue> {
                let by = k(fb, shift)?;
                let v = fb.binary(BinOp::ShiftRightLogical, w, by)?;
                let mask = k(fb, mask)?;
                fb.binary(BinOp::BitwiseAnd, v, mask)
            };
            // Whether `v` is one of `values`.
            let among =
                |fb: &mut FunctionBuilder<'_>, v: SValue, values: &[u32]| -> BResult<Flag> {
                    let mut any = None;
                    for &value in values {
                        let value = k(fb, value)?;
                        let is = fb.binary(BinOp::IEqual, v, value)?;
                        any = Some(match any {
                            None => is,
                            Some(a) => fb.binary(BinOp::LogicalOr, a, is)?,
                        });
                    }
                    Ok(any.map_or(Flag::Known(false), Flag::Read))
                };
            let axis = |fb: &mut FunctionBuilder<'_>, shift: u32| -> BResult<Axis> {
                let mode = field(fb, shift, 0b111)?;
                Ok(Axis {
                    mode,
                    border: among(fb, mode, &BORDER.map(M::as_raw))?,
                })
            };
            let filter = k(fb, SamplerWord::LINEAR)?;
            let filter = fb.binary(BinOp::BitwiseAnd, w, filter)?;
            let nearest = among(fb, filter, &[0])?;
            let axes = [axis(fb, s_shift)?, axis(fb, t_shift)?];
            let border = field(fb, SamplerWord::BORDER_SHIFT, 0b11)?;
            Ok(SamplerFlags {
                nearest,
                axes,
                white: among(fb, border, &[white])?,
            })
        }
    }
}

/// The bicubic sample `native` (a `vec4` as its result holds it) of sampling `s`, `b`, of image
/// `image`: the filter's sum of Metal's texels where the function converts its texture (module
/// docs), its taps clamped or wrapped as the sampler states; an `RGB10A8_2P_XR10` texture's alpha
/// the filter's sum of its alpha plane; each in a branch taken only there, else `native`.
pub(super) fn filtered(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: CombinedImage,
    b: &Bicubic,
    native: SValue,
) -> BResult<SValue> {
    if !reaches(s, image) {
        return Ok(native);
    }
    let Some(held) = planes::held(cx, fb, bound(s))? else {
        return Ok(native);
    };
    let alpha = held.clone();
    let v = planes::branched(cx, fb, held, native, move |cx, fb, held| {
        let (si, _) = super::emit::sampled_image(cx, fb, s.source)?;
        let luma = fb.image(si)?;
        let chroma = planes::chroma_image(cx, fb, bound(s))?;
        let taps = Texels::Planes(held, [luma, chroma]);
        super::bicubic::summed(cx, fb, s, (luma, image), b, (taps, false))
    })?;
    // The alpha plane's byte is in every lane of a tap; a tap past a border reads the border's
    // alpha in the last.
    let plane = move |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>| {
        let plane = planes::chroma_image(cx, fb, bound(s))?;
        let x = super::bicubic::summed(cx, fb, s, (plane, image), b, (Texels::Own(plane), true))?;
        fb.vector_shuffle(x, x, &[3; 4])
    };
    planes::alpha_branched(cx, fb, &alpha, v, (plane, false))
}

/// The device's fetch `native` (a `vec4` of `f32`) of pixel fetch `s` of image `image` at `at`
/// (the texel it fetched): Metal's texel there where the function converts its texture (module
/// docs), computed in a branch taken only there, else `native`.
pub(super) fn fetched(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: CombinedImage,
    at: SValue,
    native: SValue,
) -> BResult<SValue> {
    if !reaches(s, image) {
        return Ok(native);
    }
    let bound = bound(s);
    let Some(held) = planes::held(cx, fb, bound)? else {
        return Ok(native);
    };
    let alpha = held.clone();
    let v = planes::branched(cx, fb, held, native, move |cx, fb, held| {
        let chroma = planes::chroma_image(cx, fb, bound)?;
        planes::texel(fb, held, (native, chroma), at)
    })?;
    // `RGB10A8_2P_XR10`'s alpha: its plane's texel at the fetched one, of the base level.
    let plane = move |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>| {
        let chroma = planes::chroma_image(cx, fb, bound)?;
        let zero = fb.u32_value(0)?;
        let base = ImageOperands {
            lod: Some(zero),
            ..ImageOperands::default()
        };
        fb.fetch(chroma, at, &base)
    };
    planes::alpha_branched(cx, fb, &alpha, v, (plane, false))
}

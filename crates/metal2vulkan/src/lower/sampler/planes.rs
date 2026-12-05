//! Samples and pixel fetches of a texture held as its planes (`lower::texture::planes`, whose docs
//! state Metal's texels and where a function converts).
//!
//! A `float` 2D sampled image's sample without a comparison, where the function converts its
//! texture, samples the chroma plane by the same sampler with the same operands at the same
//! coordinate, a texel offset moving that coordinate by as many luma texels instead (the chroma
//! plane may be half the texture's size), and converts the two samples' codes or takes their values
//! as they are (`planes::sampled_texel`): `PrecisionNote::PlaneSampleConversion`. A pixel fetch reads Metal's
//! texel at the texel it fetches (`planes::texel`), exactly. A gather or a bicubic sample of such a
//! texture is refused at selection (`Feature::TwoPlaneGather`, `Feature::TwoPlaneBicubic`).

use crate::lower::emit::EmitCx;
use crate::lower::texture::planes;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp, ImageOperands, ImageQuery, Type as SType};

use super::chroma::{bound, reaches};
use super::emit::Parts;
use super::{CombinedImage, SampleOp, Sampling};

/// The device's sample `native` (a `vec4` of `f32`) of sampling `s` of image `image` through
/// `parts` at `coord` with operands `ops`: the converted sample where the function converts its
/// texture (module docs), else `native`.
pub(super) fn sampled(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    (image, parts): (CombinedImage, Parts),
    (coord, ops): (SValue, ImageOperands),
    native: SValue,
) -> BResult<SValue> {
    if !reaches(s, image) || !matches!(s.op, SampleOp::Sample { dref: None, .. }) {
        return Ok(native);
    }
    let bound = bound(s);
    let Some(held) = planes::held(cx, fb, bound)? else {
        return Ok(native);
    };
    let chroma = planes::chroma_image(cx, fb, bound)?;
    // The chroma plane's coordinate: a texel offset is the luma plane's texels, `offset / size`
    // of the normalized coordinate.
    let offset = ops.const_offset.or(ops.offset);
    let coord = match offset {
        None => coord,
        Some(offset) => {
            let f = fb.module().ty(SType::Float { width: 32 })?;
            let fv2 = fb.module().ty(SType::Vector { elem: f, len: 2 })?;
            let zero = fb.u32_const(0)?;
            let zero = fb.module().const_value(zero)?;
            let size = fb.query(ImageQuery::SizeLod(zero), parts.img)?;
            let size = fb.convert(ConvOp::ConvertUToF, size, fv2)?;
            let offset = fb.convert(ConvOp::ConvertSToF, offset, fv2)?;
            let moved = fb.binary(BinOp::FDiv, offset, size)?;
            fb.binary(BinOp::FAdd, coord, moved)?
        }
    };
    let ops = ImageOperands {
        const_offset: None,
        offset: None,
        ..ops
    };
    let si = fb.sampled_image(chroma, parts.sampler)?;
    let c = fb.sample(si, coord, None, false, &ops)?;
    let y = fb.composite_extract(native, &[0])?;
    let cb = fb.composite_extract(c, &[0])?;
    let cr = fb.composite_extract(c, &[1])?;
    let v = planes::sampled_texel(fb, &held, [y, cb, cr])?;
    planes::chosen(fb, &held, v, native)
}

/// The device's fetch `native` (a `vec4` of `f32`) of pixel fetch `s` of image `image` at `at`
/// (the texel it fetched): Metal's texel there where the function converts its texture (module
/// docs), else `native`.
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
    let chroma = planes::chroma_image(cx, fb, bound)?;
    let v = planes::texel(fb, &held, (native, chroma), at)?;
    planes::chosen(fb, &held, v, native)
}

//! Samples, gathers and pixel fetches of a texture held as its planes (`lower::texture::planes`,
//! whose docs state Metal's texels, its addressing, and where a function converts).
//!
//! A `float` 2D sampled image's sample without a comparison, where the function converts its
//! texture, reads Metal's texel at the texel the coordinate selects through a sampler whose filters
//! are both nearest, exactly; through any other, it samples both planes by the same sampler at each
//! axis's addressed coordinate and converts the two samples (`planes::sampled`):
//! `PrecisionNote::PlaneSampleConversion`. Its gather without a comparison reads Metal's texel at
//! each of the footprint's four texels and hands back the gathered component of each
//! (`planes::gathered`), exactly, in a branch that runs where the texture is held as its planes:
//! a gather takes no derivative. The sampler's filters, address modes and border colour are its
//! word's (`metal::sampler::SamplerWord`), known for a constexpr sampler and read for any other. A
//! pixel fetch reads Metal's texel at the texel it fetches (`planes::texel`), exactly. A bicubic
//! sample of such a texture is refused at selection (`Feature::TwoPlaneBicubic`).

use crate::lower::emit::EmitCx;
use crate::lower::texture::planes::{self, Axis, Flag, SamplerFlags};
use crate::metal::sampler::SamplerWord;
use crate::metal::{SamplerAddressMode, SamplerBorderColor};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ImageOperands};

use super::chroma::{bound, reaches, sampler_word, Word};
use super::emit::Parts;
use super::{CombinedImage, SampleOp, Sampling};

/// The device's sample or gather `native` (a `vec4` of `f32`) of sampling `s` of image `image`
/// through `parts` at `coord` with operands `ops`: the converted sample or Metal's gather where the
/// function converts its texture (module docs), else `native`.
pub(super) fn sampled<'c>(
    cx: &mut EmitCx<'c>,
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
    let bound = bound(s);
    let Some(held) = planes::held(cx, fb, bound)? else {
        return Ok(native);
    };
    let chroma = planes::chroma_image(cx, fb, bound)?;
    let flags = sampler_flags(cx, fb, s)?;
    let images = planes::Planes {
        luma: parts.img,
        chroma,
        sampler: parts.sampler,
    };
    let Some(component) = gather else {
        let v = planes::sampled(fb, &held, images, sample, flags, native)?;
        return planes::chosen(fb, &held, v, native);
    };
    let test = held.test();
    let gathered: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, _| {
        let v = planes::gathered(fb, &held, images, sample, component, flags)?;
        Ok(ArmEnd::FallThrough(vec![v]))
    });
    let device: ArmFn<'_, EmitCx<'c>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![native])));
    let Merged(merged) = fb.if_(cx, test, gathered, Some(device))?;
    match merged[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("a plane gather without its merged texels")),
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
    const MIRROR: [M; 2] = [M::MirrorClampToEdge, M::MirrorRepeat];
    let [s_shift, t_shift, _] = SamplerWord::ADDRESS_SHIFT;
    let white = SamplerBorderColor::OpaqueWhite.as_raw();
    let k = |fb: &mut FunctionBuilder<'_>, v: u32| -> BResult<SValue> {
        let c = fb.u32_const(v)?;
        fb.module().const_value(c)
    };
    match sampler_word(cx, fb, s)? {
        Word::Known(w) => {
            let axis = |fb: &mut FunctionBuilder<'_>, shift: u32| -> BResult<Axis> {
                let mode = (w >> shift) & 0b111;
                let among = |modes: [M; 2]| modes.iter().any(|m| m.as_raw() == mode);
                Ok(Axis {
                    mode: k(fb, mode)?,
                    border: Flag::Known(among(BORDER)),
                    mirror: Flag::Known(among(MIRROR)),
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
                    mirror: among(fb, mode, &MIRROR.map(M::as_raw))?,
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

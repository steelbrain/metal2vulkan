//! A fragment function's color outputs to `BGR10_XR`, `BGRA10_XR` and `RGB10A8_2P_XR10`
//! attachments (`LoweringInputs::extended_unorm_colors`), whose images hold the UNORM codes of the
//! formats' bits (`metal::format::FormatEmulation::ExtendedRangeUnorm`): `A2R10G10B10_UNORM_PACK32`,
//! whose red, green and blue are Metal's (`BGR10_XR`'s, and `RGB10A8_2P_XR10`'s color plane), and
//! `R16G16B16A16_UNORM`, whose red and blue are Metal's blue and red and whose fields hold each
//! code in their top ten bits.
//!
//! `RGB10A8_2P_XR10`'s color plane is written as `BGR10_XR`'s, but for its two alpha bits, zeros
//! as Metal writes them, and its alpha lane, which holds the clamped source alpha where Vulkan
//! blends there, read by the blend's `SRC_ALPHA` factors (`pipeline::extended_blend`) with the
//! bits blended to zeros. Under the multiply ([`plane_multiply`]) the function writes the clamped
//! mask's complement in red, green and blue and XR black's code over the field's maximum in that
//! lane, which the blend's `SRC_ALPHA` reads.
//! Its alpha plane, a color attachment of its own
//! (`ExtendedUnormColor::plane`), takes an output of its own beside it ([`plane_value`]): the
//! alpha's byte (the output rounded to `half`, clamped to `[0, 1]`, a NaN 0, `RoundHalfEven(a *
//! 255)`) over 255, or under a blend of the alpha other than one and zero, added, the clamped
//! alpha, which Vulkan blends natively, in every lane.
//!
//! The function writes each such output through a `float` variable of four components ([`plan`],
//! [`encode`]). Unblended, each channel is the code Metal stores for the output (a `float` output
//! rounded to `half` first, nearest even, then encoded as a kernel write encodes it,
//! `arith::extended_range::write_codes`) as its field's value, over the field's maximum
//! (`metal::format::extended_unorm_field`: a little above the code, which a device's conversion
//! to the UNORM field stores as that code), `BGRA10_XR`'s low six bits zero; `BGR10_XR`'s alpha is
//! 1, its two alpha bits ones, as Metal writes them.
//!
//! Where the pipeline blends there, the output is first clamped as Metal's blend clamps its source
//! (measured, an Apple M3 Max under macOS 27.0.1): each color channel to the values of codes 0 and
//! 1022, a NaN to code 0's, and alpha to `[0, 1]`, a NaN to 0. Under a blend that stores the
//! source as it is (one and zero, added) the function writes the clamped output's codes as an
//! unblended one does, which Metal's store is. Under another, it writes the value `X` that makes
//! Vulkan's blend of the codes, with a source factor of one, Metal's blend of the values
//! (`pipeline::extended_blend`): with `r = 510 / m` and `c = 384 / m`, `X = Fs v r + (1 - Fd) c`
//! under an addition, `Fs v r + (1 + Fd) c` under a subtraction, and `v r + c` under a minimum or a
//! maximum, `Fs` and `Fd` Metal's factors' values from the clamped output; `BGR10_XR`'s alpha is 1,
//! but where the blend's factors read the source's alpha from this output
//! (`pipeline::extended_blend::lane_alpha`), which holds the clamped output's alpha there, and the
//! blend's alpha factors of zero store its two alpha bits as zeros.

use crate::error::{Error, Feature, FormatCause, Unsupported};
use crate::lower::arith::extended_range::{per_lane_f, write_codes};
use crate::lower::arith::{FloatFmt, Form};
use crate::lower::select::SelectCx;
use crate::metal::format::{extended_unorm_field, ExtendedRange};
use crate::metal::{BlendFactor, BlendOperation, PixelFormat};
use crate::pipeline::extended_blend::{covered, lane_alpha, notes, plane_multiply};
use crate::pipeline::lower_inputs::ExtendedUnormColor;
use crate::pipeline::stage_io::{IoNumeric, IoType};
use crate::pipeline::sym::Stage;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{BinOp, ConvOp, GlslOp, Type};

/// The form whose codes a `BGR10_XR` or `BGRA10_XR` output takes: the four linear codes, red
/// first (`BGR10_XR`'s alpha code unused).
const CODES: ExtendedRange = ExtendedRange::Bgra10 { srgb: false };

/// Plan output `f` (dual-source `index`) of a fragment function to color attachment `color`: where
/// `LoweringInputs::extended_unorm_colors` lists the attachment and the output is a first output
/// of `float` or `half`, record the attachment on the interface
/// (`StageIo::extended_unorm_colors`) and the encode each return stores, and give the type the
/// output variable is declared with, four `float`s. `None` where the output is stored as it is:
/// another attachment's, a second output, or an integer output (link refuses its pipeline).
pub(super) fn plan(
    cx: &mut SelectCx<'_>,
    color: u32,
    index: u32,
    f: Form,
) -> Result<Option<IoType>, Error> {
    if cx.stage != Stage::Fragment || index != 0 {
        return Ok(None);
    }
    let Some(e) = cx.inputs.extended_unorm_colors.get(&color).copied() else {
        return Ok(None);
    };
    let Some(fmt) = f.float_fmt() else {
        return Ok(None);
    };
    if !matches!(fmt, FloatFmt::F32 | FloatFmt::Half) {
        return Err(Unsupported::not_implemented(Feature::Format).into());
    }
    if let Some(b) = e.blend {
        if !covered(e.pixel_format, &b) {
            return Err(match e.plane {
                Some(_) => Unsupported::format_use(FormatCause::TwoPlaneBlend),
                None => Unsupported::not_implemented(Feature::Format),
            }
            .into());
        }
        cx.precision.extend(notes(e.pixel_format, &b));
    }
    let sp = &mut cx.families.stage_io;
    sp.interface.extended_unorm_colors.insert(color, e);
    sp.extended_unorm.insert(color, e);
    Ok(Some(IoType {
        numeric: IoNumeric::Float,
        components: 4,
        source_bits: 32,
        bfloat: false,
    }))
}

/// The four `float`s the function stores for output `x` (form `f`, `float` or `half` lanes) to
/// the attachment `e`, in its image's channels (the module docs).
pub(super) fn encode(
    fb: &mut FunctionBuilder<'_>,
    e: ExtendedUnormColor,
    f: Form,
    x: Value,
) -> BResult<Value> {
    let four = e.pixel_format == PixelFormat::BGRA10XR;
    let (scale, max, offset) = extended_unorm_field(four);
    // The code's maximum: 1023, or a 16-bit field's 65535 over the 64 its six low bits count.
    let m = f64::from(max) / f64::from(scale);
    let v = super::extended_color::held(fb, CODES, f, x)?;
    let v = match e.blend {
        Some(_) => clamped(fb, v)?,
        None => v,
    };
    if e.blend.is_some_and(|b| plane_multiply(e.pixel_format, &b)) {
        let one = per_lane_f(fb, [1.0; 4])?;
        let inv = fb.binary(BinOp::FSub, one, v)?;
        let black = per_lane_f(fb, [(384.0 / m) as f32; 4])?;
        return fb.vector_shuffle(inv, black, &[0, 1, 2, 7]);
    }
    let blended = e.blend.is_some_and(|b| !b.stores_source(e.pixel_format));
    let fractions = match e.blend {
        Some(b) if blended => {
            let color = corrected(
                fb,
                b.source_rgb,
                b.destination_rgb,
                b.rgb_operation,
                false,
                v,
                m,
            )?;
            let alpha = corrected(
                fb,
                b.source_alpha,
                b.destination_alpha,
                b.alpha_operation,
                true,
                v,
                m,
            )?;
            fb.vector_shuffle(color, alpha, &[0, 1, 2, 7])?
        }
        _ => {
            let codes = write_codes(fb, CODES, v)?;
            let ft = vec4(fb)?;
            let codes = fb.convert(ConvOp::ConvertUToF, codes, ft)?;
            let scale = per_lane_f(fb, [scale; 4])?;
            let offset = per_lane_f(fb, [offset; 4])?;
            let fields = fb.binary(BinOp::FMul, codes, scale)?;
            let fields = fb.binary(BinOp::FAdd, fields, offset)?;
            let k = per_lane_f(fb, [1.0 / max; 4])?;
            fb.binary(BinOp::FMul, fields, k)?
        }
    };
    if four {
        return fb.vector_shuffle(fractions, fractions, &[2, 1, 0, 3]);
    }
    // `RGB10A8_2P_XR10`'s color plane: its alpha bits zeros, or under Vulkan's blend the clamped
    // source alpha, which the blend's factors read and its alpha factors of zero store as zeros.
    if e.plane.is_some() {
        return match blended {
            true => fb.vector_shuffle(fractions, v, &[0, 1, 2, 7]),
            false => {
                let zero = per_lane_f(fb, [0.0; 4])?;
                fb.vector_shuffle(fractions, zero, &[0, 1, 2, 7])
            }
        };
    }
    // `BGR10_XR`: the clamped source alpha where the blend's factors read it here, which its alpha
    // factors of zero store as zeros; elsewhere 1, its two alpha bits ones.
    if blended && e.blend.is_some_and(|b| lane_alpha(e.pixel_format, &b)) {
        return fb.vector_shuffle(fractions, v, &[0, 1, 2, 7]);
    }
    let one = per_lane_f(fb, [1.0; 4])?;
    fb.vector_shuffle(fractions, one, &[0, 1, 2, 7])
}

/// The four `float`s the function stores for output `x` (form `f`, `float` or `half` lanes) to the
/// alpha plane of the `RGB10A8_2P_XR10` attachment `e` (the module docs): the alpha's byte over
/// 255 in every lane, or under a blend of the alpha other than one and zero, added, the alpha
/// clamped as Metal's blend clamps its source.
pub(super) fn plane_value(
    fb: &mut FunctionBuilder<'_>,
    e: ExtendedUnormColor,
    f: Form,
    x: Value,
) -> BResult<Value> {
    let v = super::extended_color::held(fb, CODES, f, x)?;
    let a = fb.vector_shuffle(v, v, &[3, 3, 3, 3])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    let one = per_lane_f(fb, [1.0; 4])?;
    let a = fb.glsl(GlslOp::NClamp, &[a, zero, one])?;
    if e.blend.is_some_and(|b| !b.stores_alpha()) {
        return Ok(a);
    }
    let bytes = per_lane_f(fb, [255.0; 4])?;
    let a = fb.binary(BinOp::FMul, a, bytes)?;
    let a = fb.glsl(GlslOp::RoundEven, &[a])?;
    let k = per_lane_f(fb, [1.0 / 255.0; 4])?;
    fb.binary(BinOp::FMul, a, k)
}

/// `v` (a `vec4` of `f32`, red first) clamped as Metal's blend clamps its source (the module
/// docs): red, green and blue to the values of codes 0 and 1022, alpha to `[0, 1]`, a NaN to the
/// lower bound.
fn clamped(fb: &mut FunctionBuilder<'_>, v: Value) -> BResult<Value> {
    let low = (-384.0f64 / 510.0) as f32;
    let high = (638.0f64 / 510.0) as f32;
    let lo = per_lane_f(fb, [low, low, low, 0.0])?;
    let hi = per_lane_f(fb, [high, high, high, 1.0])?;
    fb.glsl(GlslOp::NClamp, &[v, lo, hi])
}

/// The `vec4` of `f32` type.
fn vec4(fb: &mut FunctionBuilder<'_>) -> BResult<crate::spirv::ids::TypeId> {
    let f32_ = fb.module().ty(Type::Float { width: 32 })?;
    fb.module().ty(Type::Vector { elem: f32_, len: 4 })
}

/// `X` of the term of Metal's source factor `src`, destination factor `dst` and operation `op`
/// for the `half` output `v` (a `vec4` of `f32`), each lane's, a term of the alpha where `alpha`
/// (whose source color factors read the source's alpha), at codes of maximum `m` (the module
/// docs).
fn corrected(
    fb: &mut FunctionBuilder<'_>,
    src: BlendFactor,
    dst: BlendFactor,
    op: BlendOperation,
    alpha: bool,
    v: Value,
    m: f64,
) -> BResult<Value> {
    let r = per_lane_f(fb, [(510.0 / m) as f32; 4])?;
    let c = per_lane_f(fb, [(384.0 / m) as f32; 4])?;
    let one = per_lane_f(fb, [1.0; 4])?;
    let s = match op {
        BlendOperation::Min | BlendOperation::Max => v,
        _ => {
            let fs = factor(fb, src, alpha, v)?;
            fb.binary(BinOp::FMul, fs, v)?
        }
    };
    let scaled = fb.binary(BinOp::FMul, s, r)?;
    let weight = match op {
        BlendOperation::Min | BlendOperation::Max => one,
        BlendOperation::Subtract => {
            let fd = factor(fb, dst, alpha, v)?;
            fb.binary(BinOp::FAdd, one, fd)?
        }
        _ => {
            let fd = factor(fb, dst, alpha, v)?;
            fb.binary(BinOp::FSub, one, fd)?
        }
    };
    let offset = fb.binary(BinOp::FMul, weight, c)?;
    fb.binary(BinOp::FAdd, scaled, offset)
}

/// The value of Metal's factor `f` in each lane for the `half` output `v`, of a term of the
/// alpha where `alpha`: the factors `pipeline::extended_blend` covers, at a `BGR10_XR` attachment
/// whose destination alpha Metal reads as 1. A factor it does not cover is refused before
/// (`plan`), and reads 0 here.
fn factor(fb: &mut FunctionBuilder<'_>, f: BlendFactor, alpha: bool, v: Value) -> BResult<Value> {
    use BlendFactor as F;
    let a = fb.vector_shuffle(v, v, &[3, 3, 3, 3])?;
    let source = match alpha {
        true => a,
        false => v,
    };
    let one = per_lane_f(fb, [1.0; 4])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    Ok(match f {
        F::One | F::DestinationAlpha => one,
        F::SourceColor => source,
        F::OneMinusSourceColor => fb.binary(BinOp::FSub, one, source)?,
        F::SourceAlpha => a,
        F::OneMinusSourceAlpha => fb.binary(BinOp::FSub, one, a)?,
        // Metal's saturated source alpha is `min(a, 1 - 1)` in a color term, 1 in an alpha one.
        F::SourceAlphaSaturated if alpha => one,
        F::SourceAlphaSaturated => fb.glsl(GlslOp::FMin, &[a, zero])?,
        _ => zero,
    })
}

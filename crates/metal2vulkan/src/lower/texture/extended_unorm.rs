//! Metal's values of an extended-range texture held as the UNORM codes of its bits
//! (`metal::format::FormatEmulation::ExtendedRangeUnorm`): `BGR10_XR` in
//! `A2R10G10B10_UNORM_PACK32` and `BGRA10_XR` in `R16G16B16A16_UNORM`, each channel's field read
//! by the device as its normalized value `u`, the field over its maximum.
//!
//! Under the identity domains a function learns its texture's format only at run time, from the
//! texture's word (`TextureWord`): a slot's from its resource ID, a heap element's from the bits
//! its handle carries ([`HANDLE_EXTENDED`] and `HANDLE_WORD`). So each `float` or `half` sample,
//! gather and read of a sampled image keeps the device's value, then tests the word, and where
//! it names one of these formats maps each lane that holds a channel's code to Metal's value
//! (the arm, [`decoded`]):
//!
//! - **The code space.** `w = u · m`, where `m` is the field's maximum over the code's step:
//!   `1023` for `BGR10_XR`'s 10-bit field, `65535 / 64` for `BGRA10_XR`'s 16-bit field, whose
//!   code is its top 10 bits. At a texel's own value `w` is the code exactly (every code, both
//!   formats, with the device's conversion `c / (2^b - 1)` correctly rounded); a filter's value is
//!   the same weighted sum of codes, the map being affine.
//! - **One texel's code.** A read and a gather, which hand back texels unfiltered, take the code
//!   whole: a `BGRA10_XR` field's as `floor(w + 1/128)`, whatever its low 6 bits hold (Metal does
//!   not read them), and a `BGR10_XR` field's as the nearest code, `floor(w + 1/2)`, which a device
//!   that widens a 10-bit code by replicating its bits to 16, `(c << 6 | c >> 4) / 65535` (NVIDIA's
//!   gather on the RTX 3090), leaves up to 0.015 of a code low.
//! - **Alpha.** `BGRA10_XR`'s alpha code is clamped to `[384, 894]`, values `[0, 1]`, as Metal
//!   reads it.
//! - **The value.** `(w - 384) / 510` as `n · kh + n · kl` for `n = w - 384`, where `kh` is the
//!   `f32` nearest `1 / 510` cut to its top 12 significant bits and `kl` the `f32` nearest the
//!   rest: `n · kh` is exact for every code, so the sum rounds once, and it is Metal's correctly
//!   rounded quotient for each of the 1024 codes, fused or not (`decode_is_metals_quotient`). The
//!   difference, both products and the sum are decorated `NoContraction`: a device free to
//!   rewrite them would take `n · (kh + kl)`, the product with the `f32` nearest `1 / 510`, which
//!   misrounds 572 of the codes (lavapipe did, one `f32` step from Metal's).
//!
//! The lanes the arm maps are the word's own: its border texels (`TextureWord::BORDER_TEXELS`)
//! state, for each lane after the texture's swizzle, whether it reads 0 under transparent black
//! and 1 under opaque white (a channel the format has), and 1 under opaque black (its alpha); a
//! lane the swizzle makes 0 or 1, and `BGR10_XR`'s alpha, which the view reads as 1, are neither
//! and stay. A gather maps its four texels by the gathered component's lane.

use crate::lower::emit::EmitCx;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, ConstBits, Constant, GlslOp, Type as SType, UnOp};

use crate::metal::resource_word::TextureWord;

/// The bit of an identity heap handle set where its texture's word names a format of this
/// module's: above the word's low bits (`HANDLE_WORD` from `HANDLE_WORD_SHIFT`) and below
/// `memory::handles::HANDLE_ALPHA_ONE`; every heap access masks its handle to the element.
pub(crate) const HANDLE_EXTENDED: u32 = 1 << 30;

const _: () = assert!(
    HANDLE_EXTENDED & (super::HANDLE_WORD << super::HANDLE_WORD_SHIFT) == 0
        && HANDLE_EXTENDED & crate::memory::handles::HANDLE_ALPHA_ONE == 0
        && HANDLE_EXTENDED & (crate::pipeline::link::IDENTITY_TEXTURES - 1) == 0
);

/// `MTLPixelFormatBGRA10_XR`, the lowest raw value of the formats held so; `BGR10_XR` is 554.
/// The value between, `BGRA10_XR_sRGB` (553), is never held so: the runtime makes no texture of
/// it, so no word names it.
pub(crate) const FIRST: u32 = 552;

/// The raw values from [`FIRST`] a word's format may be past it and be held so.
pub(crate) const SPAN: u32 = 2;

/// The estimated words the arm adds at a site: the word's test and branch, the scale's choice,
/// the lanes' flags, the code space, a texel's nudge's choice and floor, alpha's clamp, the
/// value's two products and sum, the lanes' selection, and the merge.
pub(crate) const ARM_WORDS: u32 = 240;

/// The `f32` nearest `1 / 510` with its 12 low mantissa bits cleared (module docs).
const KH: u32 = 0x3b00_8000;

/// The `f32` nearest `1 / 510 - KH` (module docs).
const KL: u32 = 0x3300_8081;

/// What a texel's code space `w` gains before its floor, so the floor is the texel's code
/// (module docs): a 10-bit field's (`ten`) half a code, its nearest; a 16-bit field's `1/128`,
/// its top 10 bits whatever its low 6 hold.
const fn texel_nudge(ten: bool) -> f32 {
    match ten {
        true => 0.5,
        false => 1.0 / 128.0,
    }
}

/// The lanes a site's value holds.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Lanes {
    /// A texel's lanes, lane `c` channel `c` after the swizzle.
    Texel,
    /// A gather's four texels of component `c` after the swizzle.
    Gather(u32),
}

/// Whether the value is one texel's (a read or a gather), whose code the arm takes, or a filter's
/// (a sample).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Texel,
    Filtered,
}

/// Whether a read's operands are inside its image, computed in the arm alone: a read the device's
/// robustness answers out of bounds hands back its zero texel, whose code lanes Metal reads as 0
/// rather than as code 0's value.
pub(crate) type InRange<'a> = Box<dyn FnOnce(&mut FunctionBuilder<'_>) -> BResult<SValue> + 'a>;

/// What a site knows of its texture's word.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Word {
    /// A slot's: its resource ID's word.
    Slot(SValue),
    /// A heap element's handle, which carries [`HANDLE_EXTENDED`] and the word's low bits.
    Heap(SValue),
}

fn u32_ty(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })
}

fn f32_ty(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.module().ty(SType::Float { width: 32 })
}

fn vec(fb: &mut FunctionBuilder<'_>, elem: TypeId, n: u8) -> BResult<TypeId> {
    match n {
        1 => Ok(elem),
        _ => fb.module().ty(SType::Vector { elem, len: n }),
    }
}

/// The scalar constant `bits` of `elem`.
fn scalar(fb: &mut FunctionBuilder<'_>, elem: TypeId, bits: u64) -> BResult<SValue> {
    let c = fb.module().constant(Constant::Scalar {
        ty: elem,
        bits: ConstBits(bits),
    })?;
    fb.module().const_value(c)
}

/// `lanes` scalar constants of `elem`, as a vector of `lanes.len()` (a scalar for one).
fn lanes_of(fb: &mut FunctionBuilder<'_>, elem: TypeId, lanes: &[u64]) -> BResult<SValue> {
    let mut parts = Vec::with_capacity(lanes.len());
    for &bits in lanes {
        parts.push(fb.module().constant(Constant::Scalar {
            ty: elem,
            bits: ConstBits(bits),
        })?);
    }
    let n = u8::try_from(lanes.len()).unwrap_or(4);
    if let [only] = parts[..] {
        return fb.module().const_value(only);
    }
    let ty = vec(fb, elem, n)?;
    let c = fb.module().constant(Constant::Composite {
        ty,
        parts: parts.into(),
    })?;
    fb.module().const_value(c)
}

fn splat_u32(fb: &mut FunctionBuilder<'_>, n: u8, v: u32) -> BResult<SValue> {
    let u = u32_ty(fb)?;
    lanes_of(fb, u, &vec![u64::from(v); usize::from(n)])
}

fn splat_f32(fb: &mut FunctionBuilder<'_>, n: u8, v: f32) -> BResult<SValue> {
    let f = f32_ty(fb)?;
    lanes_of(fb, f, &vec![u64::from(v.to_bits()); usize::from(n)])
}

/// `x` (a `u32`) as `n` lanes.
fn spread(fb: &mut FunctionBuilder<'_>, x: SValue, n: u8) -> BResult<SValue> {
    if n == 1 {
        return Ok(x);
    }
    let u = u32_ty(fb)?;
    let ty = vec(fb, u, n)?;
    fb.composite_construct(ty, &vec![x; usize::from(n)])
}

/// `x` (an `f32`) as `n` lanes.
fn spread_f32(fb: &mut FunctionBuilder<'_>, x: SValue, n: u8) -> BResult<SValue> {
    if n == 1 {
        return Ok(x);
    }
    let f = f32_ty(fb)?;
    let ty = vec(fb, f, n)?;
    fb.composite_construct(ty, &vec![x; usize::from(n)])
}

/// The lane count of `x`, an `f32` scalar or vector.
fn width(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<u8> {
    let ty = fb.value_ty(x)?;
    Ok(match fb.module().types().get(ty)? {
        SType::Vector { len, .. } => *len,
        _ => 1,
    })
}

/// The test the arm takes and the word bits it reads (bits 0-12 of the word): a slot's word
/// names a format from [`FIRST`]; a heap handle carries [`HANDLE_EXTENDED`].
fn test(fb: &mut FunctionBuilder<'_>, word: Word) -> BResult<(SValue, SValue)> {
    let u = u32_ty(fb)?;
    match word {
        Word::Slot(w) => {
            let shift = scalar(fb, u, u64::from(TextureWord::PIXEL_FORMAT_SHIFT))?;
            let format = fb.binary(BinOp::ShiftRightLogical, w, shift)?;
            let first = scalar(fb, u, u64::from(FIRST))?;
            let past = fb.binary(BinOp::ISub, format, first)?;
            let span = scalar(fb, u, u64::from(SPAN))?;
            Ok((fb.binary(BinOp::ULessThanEqual, past, span)?, w))
        }
        Word::Heap(h) => {
            let bit = scalar(fb, u, u64::from(HANDLE_EXTENDED))?;
            let set = fb.binary(BinOp::BitwiseAnd, h, bit)?;
            let zero = scalar(fb, u, 0)?;
            let test = fb.binary(BinOp::INotEqual, set, zero)?;
            let shift = scalar(fb, u, u64::from(super::HANDLE_WORD_SHIFT))?;
            Ok((test, fb.binary(BinOp::ShiftRightLogical, h, shift)?))
        }
    }
}

/// The value of `x`, the device's `f32` value (a scalar or vector) of a `float` sampled image's
/// texel or filter at a site whose texture's word is `word`: Metal's value where the word names
/// a format held as UNORM codes (module docs), else `x`. Where `in_range` is given (a read the
/// device's robustness bounds), each code lane is 0 where it says the read is outside, Metal's
/// out-of-bounds texel.
pub(crate) fn decoded(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    word: Word,
    x: SValue,
    (lanes, source): (Lanes, Source),
    in_range: Option<InRange<'_>>,
) -> BResult<SValue> {
    let (test, bits) = test(fb, word)?;
    let mapped: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
        let v = mapped(fb, bits, x, lanes, source)?;
        let v = match in_range {
            Some(f) => {
                let ok = f(fb)?;
                outside_zero(fb, bits, (x, v), lanes, ok)?
            }
            None => v,
        };
        Ok(ArmEnd::FallThrough(vec![v]))
    });
    let kept: ArmFn<'_, EmitCx<'_>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![x])));
    let Merged(merged) = fb.if_(cx, test, mapped, Some(kept))?;
    match merged[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("an extended-range arm without its merged value")),
    }
}

/// Each lane of a code (word bits `bits`, [`flags`]) of `v`, the arm's value of `x`, as 0 where
/// `ok` (a `bool`) is false; the others as they are.
fn outside_zero(
    fb: &mut FunctionBuilder<'_>,
    bits: SValue,
    (x, v): (SValue, SValue),
    lanes: Lanes,
    ok: SValue,
) -> BResult<SValue> {
    let n = width(fb, x)?;
    let (code, _) = flags(fb, bits, lanes, n)?;
    let ok = match n {
        1 => ok,
        _ => {
            let b = fb.module().ty(SType::Bool)?;
            let ty = vec(fb, b, n)?;
            fb.composite_construct(ty, &vec![ok; usize::from(n)])?
        }
    };
    let out = fb.unary(UnOp::LogicalNot, ok)?;
    let gone = fb.binary(BinOp::LogicalAnd, code, out)?;
    let zero = splat_f32(fb, n, 0.0)?;
    fb.select(gone, zero, v)
}

/// The lanes of `n` that hold a channel's code, and those that hold alpha's, by word bits `bits`
/// (module docs), as `bool`s of `n` lanes.
fn flags(
    fb: &mut FunctionBuilder<'_>,
    bits: SValue,
    lanes: Lanes,
    n: u8,
) -> BResult<(SValue, SValue)> {
    let u = u32_ty(fb)?;
    // Each lane's three border bits: transparent black, opaque black, opaque white.
    let t = match lanes {
        Lanes::Texel => {
            let shifts: Vec<u64> = (0..u64::from(n)).map(|c| 3 * c).collect();
            let shifts = lanes_of(fb, u, &shifts)?;
            let spread = spread(fb, bits, n)?;
            fb.binary(BinOp::ShiftRightLogical, spread, shifts)?
        }
        Lanes::Gather(c) => {
            let shift = scalar(fb, u, u64::from(3 * c))?;
            let t = fb.binary(BinOp::ShiftRightLogical, bits, shift)?;
            spread(fb, t, n)?
        }
    };
    // A channel's code: 0 under transparent black, 1 under opaque white; alpha's also 1 under
    // opaque black.
    let five = splat_u32(fb, n, 0b101)?;
    let four = splat_u32(fb, n, 0b100)?;
    let seven = splat_u32(fb, n, 0b111)?;
    let six = splat_u32(fb, n, 0b110)?;
    let low = fb.binary(BinOp::BitwiseAnd, t, five)?;
    let code = fb.binary(BinOp::IEqual, low, four)?;
    let all = fb.binary(BinOp::BitwiseAnd, t, seven)?;
    let alpha = fb.binary(BinOp::IEqual, all, six)?;
    Ok((code, alpha))
}

/// The arm's value of `x` (module docs) for word bits `bits` (bits 0-12 of the word valid).
fn mapped(
    fb: &mut FunctionBuilder<'_>,
    bits: SValue,
    x: SValue,
    lanes: Lanes,
    source: Source,
) -> BResult<SValue> {
    let n = width(fb, x)?;
    let u = u32_ty(fb)?;
    let f = f32_ty(fb)?;
    // The field's maximum over the code's step: `BGR10_XR` has no alpha.
    let alpha_one = scalar(fb, u, u64::from(TextureWord::OUT_OF_BOUNDS_ALPHA_ONE))?;
    let alpha_one = fb.binary(BinOp::BitwiseAnd, bits, alpha_one)?;
    let zero = scalar(fb, u, 0)?;
    let ten = fb.binary(BinOp::INotEqual, alpha_one, zero)?;
    let m10 = scalar(fb, f, u64::from(1023.0f32.to_bits()))?;
    let m16 = scalar(fb, f, u64::from((65535.0f32 / 64.0).to_bits()))?;
    let m = fb.select(ten, m10, m16)?;
    let m = spread_f32(fb, m, n)?;
    let (code, alpha) = flags(fb, bits, lanes, n)?;
    let w = fb.binary(BinOp::FMul, x, m)?;
    let w = match source {
        Source::Filtered => w,
        Source::Texel => {
            // The nearest code of a 10-bit field; a 16-bit field's top 10 bits.
            let half = scalar(fb, f, u64::from(texel_nudge(true).to_bits()))?;
            let past = scalar(fb, f, u64::from(texel_nudge(false).to_bits()))?;
            let nudge = fb.select(ten, half, past)?;
            let nudge = spread_f32(fb, nudge, n)?;
            let w = fb.binary(BinOp::FAdd, w, nudge)?;
            fb.glsl(GlslOp::Floor, &[w])?
        }
    };
    let lo = splat_f32(fb, n, 384.0)?;
    let hi = splat_f32(fb, n, 894.0)?;
    let clamped = fb.glsl(GlslOp::FClamp, &[w, lo, hi])?;
    let w = fb.select(alpha, clamped, w)?;
    let centre = splat_f32(fb, n, 384.0)?;
    // Rounded as written (module docs): no device factors `d` out of the sum.
    let d = fb.binary_no_contraction(BinOp::FSub, w, centre)?;
    let kh = splat_f32(fb, n, f32::from_bits(KH))?;
    let kl = splat_f32(fb, n, f32::from_bits(KL))?;
    let high = fb.binary_no_contraction(BinOp::FMul, d, kh)?;
    let low = fb.binary_no_contraction(BinOp::FMul, d, kl)?;
    let v = fb.binary_no_contraction(BinOp::FAdd, high, low)?;
    fb.select(code, v, x)
}

#[cfg(test)]
mod tests {
    use super::{texel_nudge, KH, KL};

    /// `f32` rounding of an `f64` (round to nearest even, as the cast does).
    fn f32_of(x: f64) -> f32 {
        x as f32
    }

    /// Metal's value of code `c`: `(c - 384) / 510` correctly rounded to `f32`. The quotient of two
    /// small integers is never a tie at `f32`'s precision, and its `f64` is within half an `f64`
    /// step of it, far below half an `f32` step, so the `f64`'s rounding is the quotient's.
    fn metal(c: u32) -> f32 {
        f32_of((f64::from(c) - 384.0) / 510.0)
    }

    /// `KH` is `1 / 510` cut to its top 12 significant bits, `KL` the rest's nearest `f32`.
    #[test]
    fn the_constants_split_the_reciprocal() {
        let k = 1.0f32 / 510.0;
        assert_eq!(KH, k.to_bits() & !0xfff);
        let rest = 1.0f64 / 510.0 - f64::from(f32::from_bits(KH));
        assert_eq!(KL, f32_of(rest).to_bits());
    }

    /// For every code of both formats, the arm's code space from the device's normalized value is
    /// the code (a filter's value and a texel's whole code alike: a 10-bit field's nearest, a
    /// 16-bit field's floor past `1/128`), and its value is Metal's quotient, with the second
    /// product rounded before the sum or fused into it.
    #[test]
    fn decode_is_metals_quotient() {
        let (kh, kl) = (f32::from_bits(KH), f32::from_bits(KL));
        for c in 0u32..1024 {
            for (m, u, nudge) in [
                (1023.0f32, f32_of(f64::from(c) / 1023.0), texel_nudge(true)),
                (
                    65535.0 / 64.0,
                    f32_of(f64::from(c << 6) / 65535.0),
                    texel_nudge(false),
                ),
            ] {
                let w = u * m;
                assert_eq!(w, c as f32, "code {c}, scale {m}");
                assert_eq!((w + nudge).floor(), c as f32, "code {c}, scale {m}");
                let n = w - 384.0;
                let unfused = n * kh + n * kl;
                // `kh + kl` spans 40 bits and `n` 10, so the `f64` product is the exact sum of
                // the two exact products, rounded once to `f32` as a fused multiply-add does.
                let fused = f32_of(f64::from(n) * (f64::from(kh) + f64::from(kl)));
                assert_eq!(unfused, metal(c), "code {c}");
                assert_eq!(fused, metal(c), "code {c}");
            }
        }
    }

    /// The product a device would take were it free to factor the sum (`n · (kh + kl)`, the `f32`
    /// sum rounded first) misrounds 572 of the 1024 codes, so the arm's arithmetic is
    /// `NoContraction`.
    #[test]
    fn the_rounded_reciprocal_misrounds_codes() {
        let k = f32::from_bits(KH) + f32::from_bits(KL);
        assert_eq!(k, 1.0f32 / 510.0);
        let misrounded = (0u32..1024)
            .filter(|&c| (c as f32 - 384.0) * k != metal(c))
            .count();
        assert_eq!(misrounded, 572);
    }

    /// A `BGR10_XR` code a device widens by replicating its bits to 16 before converting,
    /// `(c << 6 | c >> 4) / 65535` (NVIDIA's gather), is up to 0.015 of a code from `c`, and the
    /// nearest code is `c` for every code.
    #[test]
    fn a_replicated_ten_bit_code_is_its_nearest() {
        let mut worst = 0.0f32;
        for c in 0u32..1024 {
            let u = f32_of(f64::from(c << 6 | c >> 4) / 65535.0);
            let w = u * 1023.0;
            worst = worst.max((w - c as f32).abs());
            assert_eq!((w + texel_nudge(true)).floor(), c as f32, "code {c}");
        }
        assert!(worst > 1.0 / 128.0 && worst < 0.016, "{worst}");
    }

    /// A `BGRA10_XR` field's low 6 bits, which Metal does not read, leave a texel's code as it is.
    #[test]
    fn a_fields_low_bits_leave_its_code() {
        for c in 0u32..1024 {
            for low in [1u32, 31, 63] {
                let u = f32_of(f64::from(c << 6 | low) / 65535.0);
                let w = u * (65535.0 / 64.0);
                assert_eq!(
                    (w + texel_nudge(false)).floor(),
                    c as f32,
                    "code {c}, low {low}"
                );
            }
        }
    }
}

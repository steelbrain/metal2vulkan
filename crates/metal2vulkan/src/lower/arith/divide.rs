//! Metal's precise division, by the device's `OpFDiv`.
//!
//! Metal's `float` division without `arcp` (a flagless `fdiv`, `precise::divide`, and the plain
//! operator under `-fno-fast-math`) answers the quotient rounded once to nearest even, and its
//! `half` division under every flag set the quotient rounded once from the exact one (4c363561,
//! 54f0fe8e). Vulkan bounds `OpFDiv` at 2.5 ulp for a divisor in `[2^-126, 2^126]` and not at all
//! beyond, and devices use that latitude: RADV answers `3 / 3` with `0x3f7fffff` and a divisor past
//! `2^126` with a zero. Every such division takes the device's `OpFDiv` ([`native`]), its divisor
//! kept in Vulkan's range, within Vulkan's bound (`PrecisionNote::NativeDivision`): a `half` one on
//! the widened operands, its quotient rounded to `half` by [`narrow::round`].

use crate::air::ir::{BinOp as AirBin, FastMath};
use crate::lower::arith::legal::{FloatFmt, Form};
use crate::lower::arith::narrow;
use crate::lower::arith::ops::fsplat;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::{BResult, BuildError, TypeRule};
use crate::spirv::ids::Value;
use crate::spirv::ir::{BinOp, GlslOp};

/// Whether the float binary operator `op` with fast-math flags `fmf` on format `fmt` is Metal's
/// precise division: an `fdiv` on `float` without `arcp`, or on `half` under every flag set (the
/// module's comment).
pub fn precise(op: AirBin, fmt: FloatFmt, fmf: FastMath) -> bool {
    op == AirBin::FDiv
        && match fmt {
            FloatFmt::F32 => !fmf.contains(FastMath::ARCP),
            FloatFmt::Half => true,
            FloatFmt::BFloat | FloatFmt::F64 => false,
        }
}

/// The census name of a precise division ([`native`]).
pub const NATIVE: &str = "arith.fdiv.native";

/// An upper estimate of the SPIR-V words of one [`native`] division on form `f`: the divisor's
/// magnitude, its test, the scale's select, two products and the division, or a `half` one's
/// division and rounding.
pub fn native_words(f: Form) -> u32 {
    96 + 16 * u32::from(f.lanes)
}

/// Metal's precise division `x / y` on `float` or `half` lanes (form `f`): the device's `OpFDiv`
/// (`PrecisionNote::NativeDivision`).
///
/// On `float`, within Vulkan's 2.5 ulp for a divisor in `[2^-126, 2^126]`, the operands of a
/// divisor past `2^126` first scaled by `2^-2` into that range (exactly, but where the dividend
/// becomes a denormal, whose quotient by such a divisor Metal flushes to zero anyway).
///
/// On `half`, the `float` quotient of the widened operands rounded to `half`. A `half` divisor
/// widened is at most 65504 and, but for a zero, at least `2^-24`, so none leaves that range and
/// nothing is scaled: Vulkan's bound on a 16-bit `OpFDiv` holds only for a divisor in
/// `[2^-14, 2^14]`, which would take a scale chosen by two comparisons. The correctly rounded
/// `float` quotient, rounded again, is the exact quotient rounded once for every pair of `half`s;
/// a device's own, within 2.5 `float` ulp, may differ where the exact one lies halfway between two
/// `half`s. The rounding is a conversion to 16 bits and back, which a driver may fold: a comparison
/// or an integer conversion that is the quotient's only reader may then read it unrounded
/// (`PrecisionNote::NativeHalfConversion`).
pub fn native(fb: &mut FunctionBuilder<'_>, f: Form, x: Value, y: Value) -> BResult<Value> {
    match f.float_fmt() {
        Some(FloatFmt::F32) => scaled(fb, f, x, y),
        Some(FloatFmt::Half) => {
            let q = fb.binary(BinOp::FDiv, x, y)?;
            narrow::round(fb, f, q)
        }
        _ => Err(BuildError::Type(TypeRule::FunctionSignature)),
    }
}

/// `float` `x / y` on form `f`'s container, the operands of a divisor past `2^126` scaled by
/// `2^-2` ([`native`]).
fn scaled(fb: &mut FunctionBuilder<'_>, f: Form, x: Value, y: Value) -> BResult<Value> {
    let ay = fb.glsl(GlslOp::FAbs, &[y])?;
    let limit = fsplat(fb, f, 2f64.powi(126))?;
    let past = fb.binary(BinOp::FOrdGreaterThan, ay, limit)?;
    let (quarter, one) = (fsplat(fb, f, 0.25)?, fsplat(fb, f, 1.0)?);
    let scale = fb.select(past, quarter, one)?;
    let x = fb.binary(BinOp::FMul, x, scale)?;
    let y = fb.binary(BinOp::FMul, y, scale)?;
    fb.binary(BinOp::FDiv, x, y)
}

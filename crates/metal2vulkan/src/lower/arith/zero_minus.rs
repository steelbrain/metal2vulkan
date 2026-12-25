//! `0 - x` where the program may read the sign of its zero.
//!
//! LLVM's `fsub` of the constant `+0` and a zero of either sign is `+0`. NVIDIA's driver takes the
//! subtraction for `-x`, whose zero is `-0` for an `x` of `+0`, wherever a float operation reads it:
//! a product, a quotient, a sum, a `dot` and a fused multiply-add then answer the zero of the other
//! sign, though the operations are `NoContraction` in an entry that declares
//! `SignedZeroInfNanPreserve`, and so does it for `-x + 0` (the conformance case
//! `kernel-words-zero-signs` on an RTX 5080, driver 615.71.09). It computes `fma(x, -1, +0)` as
//! written, so that is the subtraction's form on every device.
//!
//! A subtraction whose `nsz` leaves the zero's sign open stays the device's `OpFSub`.

use super::legal::{FloatFmt, Form, Held};
use super::ops;
use crate::air::ir::{BinOp as AirBin, Const, FastMath, Value};
use crate::lower::select::SelectCx;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as Spirv;
use crate::spirv::ir::{Contraction, GlslOp};

/// Whether `op` with flags `fmf` on form `f` and a first operand `a` is computed by [`emit`]: a
/// subtraction of `float`s, or of `half`s, held as the `float` of their value, from the constant `+0`
/// without `nsz`.
pub fn takes(cx: &SelectCx<'_>, op: AirBin, fmf: FastMath, f: Form, a: Value) -> bool {
    op == AirBin::FSub
        && !fmf.contains(FastMath::NSZ)
        && matches!(f.held, Held::Float(FloatFmt::F32 | FloatFmt::Half))
        && is_positive_zero(cx, a)
}

/// Whether `v` is the constant `+0`, on every lane that has a value.
fn is_positive_zero(cx: &SelectCx<'_>, v: Value) -> bool {
    let Value::Const(c) = v else {
        return false;
    };
    let consts = cx.entry.module.consts();
    let value = |c| consts.get(c).map(|k| &k.value);
    let zero = |c| matches!(value(c), Some(Const::Float(0) | Const::Null));
    let open = |c| matches!(value(c), Some(Const::Undef | Const::Poison));
    match value(c) {
        Some(Const::Aggregate(lanes)) => {
            lanes.iter().any(|&l| zero(l)) && lanes.iter().all(|&l| zero(l) || open(l))
        }
        _ => zero(c),
    }
}

/// An upper estimate of [`emit`]'s SPIR-V words: the operation, its decoration and its two constants.
pub const WORDS: u32 = 32;

/// `0 - x` as `fma(x, -1, +0)`: exact, a `half` denormal, a normal number in its container,
/// included, and `+0` for a zero of either sign, `-0 + +0` and `+0 + +0`. A `float` denormal is the
/// device's, as the `OpFSub`'s is.
pub fn emit(fb: &mut FunctionBuilder<'_>, f: Form, x: Spirv) -> BResult<Spirv> {
    let (minus, zero) = (ops::fsplat(fb, f, -1.0)?, ops::fsplat(fb, f, 0.0)?);
    fb.glsl_with(GlslOp::Fma, &[x, minus, zero], Contraction::Forbidden)
}

//! The `float` functions whose `GLSL.std.450` instruction a device may answer otherwise than
//! Metal, as the notes a call records read them, and the one of them the translation computes
//! itself: Metal's precise `fmod` ([`fmod`]).
//!
//! Vulkan's precision table bounds `Atan`, `Asin`, and `Acos` at 4096 ulp and `Sin` and `Cos` at
//! `2^-11` absolute, about what Metal's fast-math table allows, while Metal's precise functions are
//! bounded at 4 to 6 ulp (MSL Table 8.1). Every call, on `float` and on a `half` held as `float`,
//! takes the device's instruction where one is the function (`exp`, `log`, `pow`, `sinh`, `cosh`
//! and `tanh` among them, and the fast `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh` and `atanh`,
//! whatever formula MSL Table 8.2 gives them), and a composition of the device's instructions only
//! where none is (`exp10`, `log10`, `sinpi`, `cospi`, `tanpi`, and the fast `exp`, `log`, `powr`
//! and `atan2`, which MSL Table 8.2 defines as compositions of `exp2`, `log2`, `atan` and a
//! division), and records the device's precision where its functions are not Metal's own
//! (`PrecisionNote::NativeTranscendentals`). No routine computes Metal's answer where the device
//! has an instruction, and no select reads a special operand as Metal does where the device's
//! instruction answers it: the selects around `pow`, `powr` and `atan2` give only the C99 and MSL
//! values `GLSL.std.450` leaves undefined, by the device's comparisons.
//!
//! Precise `fmod` keeps its routine: the device's form, `OpFRem` (`x - y · trunc(x / y)` at the
//! device's precision), Vulkan leaves unbounded once the quotient passes `2^24`, where Metal's is
//! exact.

pub(crate) mod fmod;

use crate::lower::arith::legal::{FloatFmt, Form, Held};
use crate::lower::arith::math::FloatFn;
use crate::lower::arith::narrow::u32_form;
use crate::lower::arith::ops::{splat, ty};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::{BResult, BuildError, TypeRule};
use crate::spirv::ids::{FuncId, Value};
use crate::spirv::ir::{BinOp, Contraction, ConvOp, Type};

/// The quiet NaN Metal answers at precise `fmod`'s domain errors ([`E::metal_nan`]).
pub(crate) const METAL_NAN: u32 = 0x7FC0_0000;

/// The operand count of each function of Metal's math library a call of float function `op` on form
/// `f` takes, its own and those of the functions it composes, where the device's instruction may
/// answer it otherwise than Metal, beyond Vulkan's precision table; precise `fmod` among them,
/// whose routine computes Metal's exact remainder ([`takes_fmod`]). Every other's precision is
/// Vulkan's (`PrecisionNote::NativeTranscendentals`). `float` lanes take them, and so do `half`
/// lanes, which are held as `float` and computed by a `float` function before their rounding:
/// Metal's `half` functions are the same in both math modes (the half probe, cases dc0fee8f and
/// 3ef7c1c5; every `half` of our probe), so `refine_float` refines only `float` calls, and Metal's
/// own `half` forms of `atan`, `atan2`, `tan`, `sin`, `cos`, `asinh`, `exp`, `log`, `pow`, `powr`,
/// `sinh`, `cosh` and `tanh` are answered by the device's `float` instruction at its precision.
/// Another format takes none.
pub fn operands(op: FloatFn, f: Form) -> &'static [usize] {
    use FloatFn as F;
    if !matches!(f.float_fmt(), Some(FloatFmt::F32 | FloatFmt::Half)) {
        return &[];
    }
    match op {
        F::Atan2 | F::Fmod | F::Pow | F::Powr => &[2],
        // `atan(y · rcp(x))`, Metal's fast `atan` of its fast quotient, and MSL Table 8.2's
        // `exp2(y · log2(x))`.
        F::FastAtan2 { .. } | F::FastPow | F::FastPowr => &[1, 1],
        F::Atan
        | F::FastAtan
        | F::Asin
        | F::FastAsin
        | F::Acos
        | F::FastAcos
        | F::Sin
        | F::Cos
        | F::Tan
        | F::FastSin
        | F::FastCos
        | F::FastTan
        | F::SinPi
        | F::CosPi
        | F::TanPi
        | F::FastSinPi
        | F::FastCosPi
        | F::FastTanPi
        | F::Sqrt
        | F::Rsqrt
        | F::Exp2
        | F::Exp
        | F::Exp10
        | F::Log2
        | F::FastLog2
        | F::Log
        | F::Log10
        | F::Sinh
        | F::Cosh
        | F::Tanh
        | F::Asinh
        | F::Acosh
        | F::Atanh
        | F::FastSinh
        | F::FastCosh
        | F::FastTanh
        | F::FastAtanh
        | F::FastExp
        | F::FastExp10
        | F::FastLog
        | F::FastLog10
        | F::FastAsinh
        | F::FastAcosh => &[1],
        _ => &[],
    }
}

/// Whether a call of float function `op` on form `f` takes precise `fmod`'s routine: Metal
/// documents the function exact (MSL Table 8.1 for `float`, Table 8.3 for `half`), so the routine's
/// answer is Metal's on every device in either math mode.
pub fn takes_fmod(op: FloatFn, f: Form) -> bool {
    op == FloatFn::Fmod && !operands(op, f).is_empty()
}

/// The census name of precise `fmod`'s routine: the float functions at the device's precision
/// class, whose answer it replaces.
pub const FMOD_NAME: &str = "arith.float_fn.device_transcendental";

/// An upper estimate of precise `fmod`'s routine's SPIR-V words, with its constants and types.
pub const FMOD_WORDS: u32 = 600;

/// An upper estimate of the SPIR-V words per use of a function of `arity` operands on `lanes`
/// lanes: each lane's operand extractions and call of a routine, and the result's construction,
/// which bounds the device's instruction for it too.
pub fn use_words(lanes: u8, arity: usize) -> u32 {
    let arity = u32::try_from(arity).unwrap_or(u32::MAX);
    let lanes = u32::from(lanes);
    lanes
        .saturating_mul(6u32.saturating_add(arity.saturating_mul(6)))
        .saturating_add(8)
}

/// What an entry's calls take, as emission reads them: the routine of precise `fmod` where the
/// module defines one. Every other function is the device's instruction, whichever mode Metal
/// compiles the entry in.
#[derive(Clone, Copy, Debug)]
pub struct Lib {
    fmod: Option<FuncId>,
}

impl Lib {
    /// The library of an entry whose module defines precise `fmod`'s routine as `fmod` where it
    /// takes one.
    pub fn new(fmod: Option<FuncId>) -> Lib {
        Lib { fmod }
    }

    /// A library that leaves every function to its instruction (a unit test's view of the
    /// sequences around one).
    #[cfg(test)]
    pub fn instructions() -> Lib {
        Lib::new(None)
    }

    /// Metal's precise `fmod` of `x` and `y` (`float` lanes of form `f`) by its routine, one call
    /// per lane; `None` where the module defines no routine (a unit test's `Lib::instructions`).
    pub fn fmod(
        &self,
        fb: &mut FunctionBuilder<'_>,
        f: Form,
        x: Value,
        y: Value,
    ) -> BResult<Option<Value>> {
        match self.fmod {
            Some(func) => per_lane(fb, func, f, &[x, y]).map(Some),
            None => Ok(None),
        }
    }
}

/// `func` (a function of `float` values returning one) of `args`, lanes of form `f`: one call
/// per lane.
fn per_lane(fb: &mut FunctionBuilder<'_>, func: FuncId, f: Form, args: &[Value]) -> BResult<Value> {
    let call = |fb: &mut FunctionBuilder<'_>, xs: &[Value]| -> BResult<Value> {
        fb.call(func, xs)?
            .ok_or(BuildError::Type(TypeRule::FunctionSignature))
    };
    if f.lanes == 1 {
        return call(fb, args);
    }
    let mut lanes = Vec::with_capacity(usize::from(f.lanes));
    for l in 0..u32::from(f.lanes) {
        let xs = args
            .iter()
            .map(|a| fb.composite_extract(*a, &[l]))
            .collect::<BResult<Vec<_>>>()?;
        lanes.push(call(fb, &xs)?);
    }
    let t = ty(fb, f)?;
    fb.composite_construct(t, &lanes)
}

/// Define precise `fmod`'s routine: a function of two `float` values returning Metal's exact
/// remainder ([`fmod::fmod`]).
pub fn define_fmod(mb: &mut ModuleBuilder) -> BResult<FuncId> {
    let t = mb.ty(Type::Float { width: 32 })?;
    let mut fb = mb.function(t)?;
    let (x, y) = (fb.param(t)?, fb.param(t)?);
    let mut e = E { fb: &mut fb };
    let v = fmod::fmod(&mut e, x, y)?;
    fb.ret(Some(v))?;
    fb.finish()
}

/// `v` as `hi + lo`, `hi` the `float` nearest `v`, `lo` the `float` nearest the rest.
pub(crate) fn split(v: f64) -> (f32, f32) {
    let hi = v as f32;
    (hi, (v - f64::from(hi)) as f32)
}

/// Metal's precise `log10` next to 1: for `x` strictly between the bits `low` and `end`,
/// `RN(f fma(p(f), f, lead))` of `f = x - 1` (exact there), `p` by Horner's rule with fused steps,
/// `f32` coefficients by their bits, lowest first: Metal's word at every `float` of its range
/// (`math::log10`).
pub(crate) struct Near {
    pub low: u32,
    pub end: u32,
    pub lead: u32,
    pub p: &'static [u32],
}

/// `log10`'s: `(495/512, 543/512)`, `lead` `log10(e)` rounded down.
pub(crate) const LOG10_NEAR: Near = Near {
    low: 0x3F77_8000,
    end: 0x3F87_C000,
    lead: 0x3EDE_5BD8,
    p: &[0xBE5E_5CE8, 0x3E14_5662, 0xBDD5_5B94],
};

/// `RN(log10(2))`, by its bits: Metal's `log10` away from 1 is its `log2` times it.
pub(crate) const LOG10_2_BITS: u32 = 0x3E9A_209B;

/// The `float` scalar.
const F32: Form = Form {
    held: Held::Float(FloatFmt::F32),
    lanes: 1,
};

/// A routine body's emission on `float` scalars: constants by their bits, and the correctly
/// rounded arithmetic, each operation `NoContraction`.
pub(crate) struct E<'f, 'm> {
    pub fb: &'f mut FunctionBuilder<'m>,
}

impl E<'_, '_> {
    /// The `float` constant `v`.
    pub fn c(&mut self, v: f32) -> BResult<Value> {
        splat(self.fb, F32, u64::from(v.to_bits()))
    }

    /// Metal's NaN at a domain error of precise `fmod` (an infinite dividend or a zero or denormal
    /// divisor, Metal's rows of case 087758cb, every such lane): the quiet NaN `0x7fc00000` by
    /// its bits, selected as a constant, so no device's NaN encoding reaches it; a NaN operand's
    /// answer stays the device's arithmetic's (`PrecisionNote::DeviceNanEncoding`).
    pub fn metal_nan(&mut self) -> BResult<Value> {
        self.c(f32::from_bits(METAL_NAN))
    }

    /// The `u32` constant `v`.
    pub fn u(&mut self, v: u32) -> BResult<Value> {
        splat(self.fb, u32_form(F32), u64::from(v))
    }

    fn op(&mut self, op: BinOp, a: Value, b: Value) -> BResult<Value> {
        self.fb.binary_with(op, a, b, Contraction::Forbidden)
    }

    pub fn add(&mut self, a: Value, b: Value) -> BResult<Value> {
        self.op(BinOp::FAdd, a, b)
    }

    pub fn sub(&mut self, a: Value, b: Value) -> BResult<Value> {
        self.op(BinOp::FSub, a, b)
    }

    pub fn mul(&mut self, a: Value, b: Value) -> BResult<Value> {
        self.op(BinOp::FMul, a, b)
    }

    pub fn sel(&mut self, c: Value, t: Value, f: Value) -> BResult<Value> {
        self.fb.select(c, t, f)
    }

    /// The bits of `float` `a`.
    pub fn bits(&mut self, a: Value) -> BResult<Value> {
        let ut = ty(self.fb, u32_form(F32))?;
        self.fb.convert(ConvOp::Bitcast, a, ut)
    }

    /// The `float` of bits `b`.
    pub fn float(&mut self, b: Value) -> BResult<Value> {
        let ft = ty(self.fb, F32)?;
        self.fb.convert(ConvOp::Bitcast, b, ft)
    }

    pub fn iop(&mut self, op: BinOp, a: Value, b: Value) -> BResult<Value> {
        self.fb.binary(op, a, b)
    }

    /// The `float` of the `u32` `a`, exact where `a` has at most 24 significant bits.
    pub fn ufloat(&mut self, a: Value) -> BResult<Value> {
        let ft = ty(self.fb, F32)?;
        self.fb.convert(ConvOp::ConvertUToF, a, ft)
    }
}

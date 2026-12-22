//! The math family: `air.[fast_]<function>[.<s|u>].<type>`, and OpenCL C's
//! `air.{native,half}_<function>.<type>` and `air.mad.<type>`.
//!
//! One declarative table ([`TABLE`]) lists every function stem with its domain and operand
//! shape. A float function takes an optional `fast_` prefix and no sign token; a sign-sensitive
//! integer function requires `.s.` or `.u.`; a sign-agnostic integer function takes neither. The
//! same stem may name a float and an integer function (`min`, `max`, `clamp`): the sign token
//! decides, and the type token must agree with the domain.
//!
//! Apple's OpenCL compiler spells OpenCL C's `native_<function>` and `half_<function>` of a
//! `float` scalar or vector `air.native_<stem>.<type>` and `air.half_<stem>.<type>`, for the stems
//! [`OPENCL_STEMS`] lists (it spells `native_divide`, `native_recip`, `half_divide` and
//! `half_recip` as plain arithmetic). OpenCL C leaves their precision to the implementation, and
//! Metal's differ by device: `native_powr(100, 0.5)` answers `0x1.400002p+3` on an M3 Max (macOS
//! 27.0.1) and `0x1.4p+3` on a Radeon Pro 5300M (macOS 26.7.1). Each reads as the function at
//! [`Precision::Fast`], the device's fast form.
//!
//! It spells OpenCL C's `mad(a, b, c)` `air.mad.<type>`, `T (T, T, T)`, for `float`,
//! `float4` and `half`, measured over our own kernels in Metal's
//! OpenCL mode (`newLibraryWithSource` with `sourceLanguage` 1, macOS 27.0.1, AIR 2.9; `fma` is
//! `air.fma`). OpenCL C leaves how `mad` rounds its product to the implementation; the M3 Max's GPU
//! rounds the product and then the sum, run through the OpenCL framework (macOS 27.0.1): at
//! `a = b = 1 + 2^-12`, `c = -(1 + 2^-11)` `mad` answers 0 where `fma` answers `2^-24`, on `float`
//! and on each lane of `float4`, and of `half` at `a = b = 1 + 2^-6`, `c = -(1 + 2^-5)` 0 where
//! `fma` answers `2^-12`. It reads as [`MathFn::Mad`], that multiply and addition.
//! OpenGL ES shaders on iOS use the same intrinsic with `float3`, `half3` and `half4`.
//!
//! MSL's and OpenCL C's `mul24` and `mad24` of a 32-bit `int` or `uint` (MSL section 6.4,
//! Table 6.2) are `air.mul24.<s|u>.<T>(T, T)` and `air.mad24.<s|u>.<T>(T, T, T)`, `T` `i32` or a
//! vector of it; Apple's compiler spells MSL's at 1 to 4 lanes (MSL on macOS reserves the 8- and
//! 16-lane types). The specification multiplies "only the low 24 bits" of the two 32-bit operands
//! and returns "the 32-bit integer result", and calls the product implementation-defined for
//! operands outside `[0, 2^24 - 1]` unsigned and `[-2^23, 2^23 - 1]` signed. The M3 Max (macOS
//! 27.0.1) answers outside that range too as the product of the operands' low 24 bits, zero-extended
//! for `u` and sign-extended for `s`, the 32-bit sum with `z` for `mad24` (validation cases
//! `int24-products-in-range` and `int24-products-outside-24-bits`). They read as [`MathFn::Mul24`]
//! and [`MathFn::Mad24`], which canonicalization replaces by that product in plain AIR. A width
//! other than 32 bits stays undecoded.
//!
//! `nextafter` (Metal 3.1 and later) is `air.nextafter.<T>(T, T)` of `half` and `float` shapes, the
//! same name for `fast::nextafter` and `precise::nextafter`: [`MathFn::NextAfter`], which
//! canonicalization writes as integer AIR on the operands' bits (`air::canon::routine`).
//!
//! Two functions reach AIR as calls to Metal runtime routines instead, declarations Apple's
//! compiler emits and its backend defines at pipeline creation: `frexp` as
//! `___metal_frexp_<T>_pthread<I>(T, thread I*)` and `ilogb` as `___metal_ilogb_<T>(T, i32 mode)`,
//! `T` a `float` or `half` scalar or vector (`v<n>float`, `v<n>half`) and `I` its `int32` shape
//! ([`Math::parse_routine`]). Metal 4.1 (AIR 2.9) compiles them as `air.frexp.<T>(T, thread I*)`
//! and `air.ilogb.<T>(T)` instead, which answer a `float` denormal as the number it is, where the
//! routines answer it as zero. They decode into this family as [`MathFn::Frexp`] and
//! [`MathFn::Ilogb`]; canonicalization replaces each call by its measured answer in plain AIR
//! (`air::canon::routine`).
//!
//! Metal 1.2 and 2.0 name three integer functions as such routines too, which every later version
//! names `air.`: `___metal_extract_bits_<T>`, `___metal_insert_bits_<T>_<T>` and
//! `___metal_reverse_bits_<T>`, `T` as in `int32`, `v2uint16`. Both spellings of one read to one
//! `Math`.

use super::sig::{ImmKind, Immediates, Operand, Signature};
use super::ty::{Elem, NumTy, Sign};
use crate::error::IntrinsicError;
use crate::ir::AddrSpace;

/// Whether a float function was spelled with the `fast_` prefix (or OpenCL C's `native_` or
/// `half_`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Precision {
    /// Spelled without a prefix; always so for integer functions and the runtime routines.
    Precise,
    /// Spelled `air.fast_<stem>`: Metal's fast-math form; or `air.native_<stem>` or
    /// `air.half_<stem>`: OpenCL C's functions of the implementation's precision, read as that form
    /// (module doc).
    Fast,
}

/// The stems Apple's OpenCL compiler spells with the `native_` and `half_` prefixes, on `float`
/// types only: OpenCL C's `native_<stem>` and `half_<stem>` but `divide` and `recip`.
pub(super) const OPENCL_STEMS: &[&str] = &[
    "cos", "exp", "exp10", "exp2", "log", "log10", "log2", "powr", "rsqrt", "sin", "sqrt", "tan",
];

/// The observed `air.mad.<type>` overloads from OpenCL C and iOS OpenGL ES (module doc).
pub(super) const MAD_TYPES: &[NumTy] = &[
    NumTy::scalar(Elem::F32),
    NumTy {
        elem: Elem::F32,
        lanes: 3,
    },
    NumTy {
        elem: Elem::F32,
        lanes: 4,
    },
    NumTy::scalar(Elem::F16),
    NumTy {
        elem: Elem::F16,
        lanes: 3,
    },
    NumTy {
        elem: Elem::F16,
        lanes: 4,
    },
];

/// A math function. Integer functions whose result depends on signedness carry the [`Sign`] the
/// name spells; `Clz`/`Ctz` carry their `is_zero_undef` immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MathFn {
    // Float, one operand.
    /// `air.fabs`: the absolute value.
    Fabs,
    /// `air.sqrt`: the square root.
    Sqrt,
    /// `air.rsqrt`: the reciprocal square root, `1 / sqrt(x)`.
    Rsqrt,
    /// `air.exp`: `e` raised to `x`.
    Exp,
    /// `air.exp2`: 2 raised to `x`.
    Exp2,
    /// `air.exp10`: 10 raised to `x`.
    Exp10,
    /// `air.log`: the natural logarithm.
    Log,
    /// `air.log2`: the base-2 logarithm.
    Log2,
    /// `air.log10`: the base-10 logarithm.
    Log10,
    /// `air.sin`: the sine of `x` radians.
    Sin,
    /// `air.cos`: the cosine of `x` radians.
    Cos,
    /// `air.tan`: the tangent of `x` radians.
    Tan,
    /// `air.asin`: the arc sine, in radians.
    Asin,
    /// `air.acos`: the arc cosine, in radians.
    Acos,
    /// `air.atan`: the arc tangent, in radians.
    Atan,
    /// `air.sinh`: the hyperbolic sine.
    Sinh,
    /// `air.cosh`: the hyperbolic cosine.
    Cosh,
    /// `air.tanh`: the hyperbolic tangent.
    Tanh,
    /// `air.asinh`: the inverse hyperbolic sine.
    Asinh,
    /// `air.acosh`: the inverse hyperbolic cosine.
    Acosh,
    /// `air.atanh`: the inverse hyperbolic tangent.
    Atanh,
    /// `air.sinpi`: `sin(π x)`.
    SinPi,
    /// `air.cospi`: `cos(π x)`.
    CosPi,
    /// `air.tanpi`: `tan(π x)`.
    TanPi,
    /// `air.floor`: `x` rounded toward negative infinity.
    Floor,
    /// `air.ceil`: `x` rounded toward positive infinity.
    Ceil,
    /// `air.round`: `x` rounded to the nearest integer, halfway cases away from zero.
    Round,
    /// `air.rint`: `x` rounded to the nearest integer, halfway cases to even.
    Rint,
    /// `air.trunc`: `x` rounded toward zero.
    Trunc,
    /// `air.fract`: `x - floor(x)`, bounded below one.
    Fract,
    /// `air.sign`: Metal's float `sign`: 1 above zero, -1 below it, and +0 otherwise.
    FSign,
    /// `air.saturate`: `x` clamped to `[0, 1]`.
    Saturate,
    // Float, two operands.
    /// `air.fmin`: the lesser operand, or the other one where one is a NaN.
    FMin,
    /// `air.fmax`: the greater operand, or the other one where one is a NaN.
    FMax,
    /// `air.min` with a float type: Metal's float `min`, computed as `fmin`.
    Min,
    /// `air.max` with a float type: Metal's float `max`, computed as `fmax`.
    Max,
    /// `air.pow`: `x` raised to `y`.
    Pow,
    /// `air.powr`: `x` raised to `y`, for `x >= 0`.
    Powr,
    /// `air.fmod`: `x - y * trunc(x / y)`.
    Fmod,
    /// `air.nextafter` of `half` and `float`: the value next to `x` toward `y`.
    NextAfter,
    /// `air.atan2`: the arc tangent of `y / x` (operands `y`, `x`) by quadrant, in radians.
    Atan2,
    // Float, three operands.
    /// `air.fma`: `a * b + c`, rounded once.
    Fma,
    /// `air.mad`: `a * b + c` rounded twice, the product and then the sum, as the M3 Max
    /// answers OpenCL C's `mad`. Canonicalization replaces each call by that multiply and
    /// addition in plain AIR, including the vector forms used by iOS OpenGL ES shaders.
    Mad,
    /// `air.mix`: `x + (y - x) * a`.
    Mix,
    /// `air.clamp` with a float type: `x` clamped to `[min, max]`.
    Clamp,
    /// `air.fmin3`: the least of three operands.
    FMin3,
    /// `air.fmax3`: the greatest of three operands.
    FMax3,
    /// `air.fmedian3`: the median of three operands.
    FMedian3,
    // Float, special shapes.
    /// `air.ldexp`: `x * 2^k`, `k` an `int` per lane.
    Ldexp,
    /// `air.dot`: the scalar dot product of two vectors.
    Dot,
    /// `air.sincos`: the sine, with the cosine stored through a thread pointer.
    SinCos,
    /// `___metal_frexp_*` and `air.frexp`: the mantissa, with the exponent stored through a thread
    /// pointer.
    Frexp {
        /// The call is `air.frexp`, which answers a `float` denormal's own mantissa and exponent;
        /// the runtime routine answers zeros.
        denormals: bool,
    },
    /// `___metal_ilogb_*` and `air.ilogb`: the unbiased exponent as an `int`.
    Ilogb {
        /// The call is `air.ilogb`, which answers a `float` denormal's own exponent; the runtime
        /// routine answers `INT_MIN`, and its call has a mode, of the measured 0 and 3.
        denormals: bool,
    },
    // Integer, sign-sensitive.
    /// `air.abs.<s|u>`: the integer absolute value (the operand itself when unsigned).
    Abs(Sign),
    /// `air.abs_diff.<s|u>`: `|x - y|`, without overflow.
    AbsDiff(Sign),
    /// `air.min.<s|u>`: the lesser integer.
    IMin(Sign),
    /// `air.max.<s|u>`: the greater integer.
    IMax(Sign),
    /// `air.clamp.<s|u>`: an integer clamped to `[min, max]`.
    IClamp(Sign),
    /// `air.min3.<s|u>`: the least of three integers.
    IMin3(Sign),
    /// `air.max3.<s|u>`: the greatest of three integers.
    IMax3(Sign),
    /// `air.median3.<s|u>`: the middle one of three integers.
    IMedian3(Sign),
    /// `air.mul_hi.<s|u>`: the high half of the full product.
    MulHi(Sign),
    /// `air.mad_hi.<s|u>`: `mul_hi(a, b) + c`.
    MadHi(Sign),
    /// `air.mad_sat.<s|u>`: `a * b + c`, saturated.
    MadSat(Sign),
    /// `air.mul24.<s|u>` of `i32` lanes: the 32-bit product of the operands' low 24 bits,
    /// zero-extended (`u`) or sign-extended (`s`) (module doc).
    Mul24(Sign),
    /// `air.mad24.<s|u>` of `i32` lanes: `mul24(a, b) + c` in 32 bits (module doc).
    Mad24(Sign),
    /// `air.add_sat.<s|u>`: `x + y`, saturated.
    AddSat(Sign),
    /// `air.sub_sat.<s|u>`: `x - y`, saturated.
    SubSat(Sign),
    /// `air.hadd.<s|u>`: `(x + y) >> 1`, without overflow in the sum.
    HAdd(Sign),
    /// `air.rhadd.<s|u>`: `(x + y + 1) >> 1`, without overflow in the sum.
    RHAdd(Sign),
    /// `air.extract_bits.<s|u>`: the `bits` bits of `x` from bit `offset`, sign- or zero-extended
    /// as the sign says.
    ExtractBits(Sign),
    /// `air.insert_bits.<s|u>`: `base` with its `bits` bits from bit `offset` replaced by the low
    /// bits of `insert`.
    InsertBits(Sign),
    // Integer, sign-agnostic.
    /// `air.popcount`: the number of set bits.
    Popcount,
    /// `air.reverse_bits`: the bits in reverse order.
    ReverseBits,
    /// `air.bswap`: the bytes in reverse order.
    Bswap,
    /// `air.rotate`: `v` rotated left by `i` bits.
    Rotate,
    /// `air.clz`: the number of leading zero bits.
    Clz {
        /// The `is_zero_undef` immediate: whether the result for a zero operand is undefined.
        zero_undef: bool,
    },
    /// `air.ctz`: the number of trailing zero bits.
    Ctz {
        /// The `is_zero_undef` immediate: whether the result for a zero operand is undefined.
        zero_undef: bool,
    },
}

/// A decoded math intrinsic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Math {
    /// The function, with the sign and immediate it carries.
    pub f: MathFn,
    /// Whether the name spelled the `fast_` prefix.
    pub precision: Precision,
    /// The type the name spells: the operand type (for `dot`, the vector operand).
    pub ty: NumTy,
}

/// The value domain of a table entry.
#[derive(Clone, Copy, Debug)]
pub(super) enum Domain {
    /// Float elements; `fast_` allowed; no sign token.
    Float(MathFn),
    /// Integer elements; a sign token is required.
    Signed(fn(Sign) -> MathFn),
    /// Integer elements; no sign token.
    Int(MathFn),
}

/// The operand shape of a table entry, with `T` the spelled type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shape {
    /// `T (T × n)`.
    Same(u8),
    /// `T (T, <lanes × i32>)`.
    Ldexp,
    /// `elem (T, T)`, `T` a vector.
    Dot,
    /// `T (T, ptr)`: the cosine is stored through a thread pointer.
    SinCos,
    /// `T (T, ptr)`: the exponent is stored through a thread pointer.
    Frexp,
    /// `<lanes x i32> (T, i32 immediate)`, or without the immediate where there is no `mode`.
    Ilogb { mode: bool },
    /// `T (T, i1 immediate)`.
    CountZeros,
    /// `T (T, i32 offset, i32 bits)`.
    ExtractBits,
    /// `T (T base, T insert, i32 offset, i32 bits)`.
    InsertBits,
}

/// Every math stem. Order is irrelevant; a stem appears once per domain.
pub(super) const TABLE: &[(&str, Domain, Shape)] = {
    use Domain::{Float as F, Int as I, Signed as S};
    use MathFn as M;
    use Shape::*;
    &[
        ("fabs", F(M::Fabs), Same(1)),
        ("sqrt", F(M::Sqrt), Same(1)),
        ("rsqrt", F(M::Rsqrt), Same(1)),
        ("exp", F(M::Exp), Same(1)),
        ("exp2", F(M::Exp2), Same(1)),
        ("exp10", F(M::Exp10), Same(1)),
        ("log", F(M::Log), Same(1)),
        ("log2", F(M::Log2), Same(1)),
        ("log10", F(M::Log10), Same(1)),
        ("sin", F(M::Sin), Same(1)),
        ("cos", F(M::Cos), Same(1)),
        ("tan", F(M::Tan), Same(1)),
        ("asin", F(M::Asin), Same(1)),
        ("acos", F(M::Acos), Same(1)),
        ("atan", F(M::Atan), Same(1)),
        ("sinh", F(M::Sinh), Same(1)),
        ("cosh", F(M::Cosh), Same(1)),
        ("tanh", F(M::Tanh), Same(1)),
        ("asinh", F(M::Asinh), Same(1)),
        ("acosh", F(M::Acosh), Same(1)),
        ("atanh", F(M::Atanh), Same(1)),
        ("sinpi", F(M::SinPi), Same(1)),
        ("cospi", F(M::CosPi), Same(1)),
        ("tanpi", F(M::TanPi), Same(1)),
        ("floor", F(M::Floor), Same(1)),
        ("ceil", F(M::Ceil), Same(1)),
        ("round", F(M::Round), Same(1)),
        ("rint", F(M::Rint), Same(1)),
        ("trunc", F(M::Trunc), Same(1)),
        ("fract", F(M::Fract), Same(1)),
        ("sign", F(M::FSign), Same(1)),
        ("saturate", F(M::Saturate), Same(1)),
        ("fmin", F(M::FMin), Same(2)),
        ("fmax", F(M::FMax), Same(2)),
        ("min", F(M::Min), Same(2)),
        ("max", F(M::Max), Same(2)),
        ("pow", F(M::Pow), Same(2)),
        ("powr", F(M::Powr), Same(2)),
        ("fmod", F(M::Fmod), Same(2)),
        ("atan2", F(M::Atan2), Same(2)),
        ("fma", F(M::Fma), Same(3)),
        ("mix", F(M::Mix), Same(3)),
        ("clamp", F(M::Clamp), Same(3)),
        ("fmin3", F(M::FMin3), Same(3)),
        ("fmax3", F(M::FMax3), Same(3)),
        ("fmedian3", F(M::FMedian3), Same(3)),
        ("ldexp", F(M::Ldexp), Ldexp),
        ("dot", F(M::Dot), Dot),
        ("sincos", F(M::SinCos), SinCos),
        // AIR 2.9 (deployment target macOS 27) spells `frexp` as this intrinsic. Every earlier
        // emitter outlines it as the runtime routine `___metal_frexp_<T>_pthread<I>`, which
        // `parse_routine` reads to the same `Math`, so both spellings reach one expansion
        // (`canon::routine`).
        ("frexp", F(M::Frexp { denormals: true }), Frexp),
        ("abs", S(M::Abs), Same(1)),
        ("abs_diff", S(M::AbsDiff), Same(2)),
        ("min", S(M::IMin), Same(2)),
        ("max", S(M::IMax), Same(2)),
        ("clamp", S(M::IClamp), Same(3)),
        ("min3", S(M::IMin3), Same(3)),
        ("max3", S(M::IMax3), Same(3)),
        ("median3", S(M::IMedian3), Same(3)),
        ("mul_hi", S(M::MulHi), Same(2)),
        ("mad_hi", S(M::MadHi), Same(3)),
        ("mad_sat", S(M::MadSat), Same(3)),
        ("mul24", S(M::Mul24), Same(2)),
        ("mad24", S(M::Mad24), Same(3)),
        ("add_sat", S(M::AddSat), Same(2)),
        ("sub_sat", S(M::SubSat), Same(2)),
        ("hadd", S(M::HAdd), Same(2)),
        ("rhadd", S(M::RHAdd), Same(2)),
        ("extract_bits", S(M::ExtractBits), ExtractBits),
        ("insert_bits", S(M::InsertBits), InsertBits),
        ("popcount", I(M::Popcount), Same(1)),
        ("reverse_bits", I(M::ReverseBits), Same(1)),
        ("bswap", I(M::Bswap), Same(1)),
        ("rotate", I(M::Rotate), Same(2)),
        ("clz", I(M::Clz { zero_undef: false }), CountZeros),
        ("ctz", I(M::Ctz { zero_undef: false }), CountZeros),
    ]
};

impl Math {
    /// Parse the part of a name after `air.`: `[fast_]stem.[s|u.]type`,
    /// `{native,half}_stem.type` of a stem [`OPENCL_STEMS`] lists and a `float` type, `mad.type` of
    /// a type [`MAD_TYPES`] lists, or `nextafter.type` or `ilogb.type` of a `half` or `float` one.
    /// `None` is not a math name (another family's, or an unknown one).
    pub(super) fn parse(rest: &str) -> Option<Math> {
        if let Some(ty) = rest.strip_prefix("mad.") {
            let ty = NumTy::parse(ty)?;
            return MAD_TYPES.contains(&ty).then_some(Math {
                f: MathFn::Mad,
                precision: Precision::Precise,
                ty,
            });
        }
        for (stem, f) in [
            ("nextafter.", MathFn::NextAfter),
            ("ilogb.", MathFn::Ilogb { denormals: true }),
        ] {
            if let Some(ty) = rest.strip_prefix(stem) {
                let ty = NumTy::parse(ty)?;
                return matches!(ty.elem, Elem::F16 | Elem::F32).then_some(Math {
                    f,
                    precision: Precision::Precise,
                    ty,
                });
            }
        }
        let opencl = ["native_", "half_"]
            .iter()
            .find_map(|p| rest.strip_prefix(p));
        if let Some(r) = opencl {
            let (stem, ty) = r.split_once('.')?;
            let float = NumTy::parse(ty).is_some_and(|t| t.elem == Elem::F32);
            if !(OPENCL_STEMS.contains(&stem) && float) {
                return None;
            }
            return Math::parse(&format!("fast_{r}"));
        }
        let (fast, rest) = match rest.strip_prefix("fast_") {
            Some(r) => (true, r),
            None => (false, rest),
        };
        let mut tokens = rest.split('.');
        let stem = tokens.next()?;
        let (sign, ty) = match (tokens.next()?, tokens.next(), tokens.next()) {
            (ty, None, _) => (None, ty),
            (sign, Some(ty), None) => (Some(Sign::parse(sign)?), ty),
            _ => return None,
        };
        let ty = NumTy::parse(ty)?;
        let (f, precision) =
            TABLE
                .iter()
                .filter(|(s, _, _)| *s == stem)
                .find_map(|(_, domain, _)| match (*domain, sign) {
                    (Domain::Float(f), None) if ty.elem.is_float() => Some((
                        f,
                        if fast {
                            Precision::Fast
                        } else {
                            Precision::Precise
                        },
                    )),
                    (Domain::Signed(f), Some(s)) if !fast && ty.elem.is_int() => {
                        Some((f(s), Precision::Precise))
                    }
                    (Domain::Int(f), None) if !fast && ty.elem.is_int() => {
                        Some((f, Precision::Precise))
                    }
                    _ => None,
                })?;
        if f == MathFn::Dot && !ty.is_vector() {
            return None;
        }
        if matches!(f, MathFn::Mul24(_) | MathFn::Mad24(_)) && ty.elem != Elem::I32 {
            return None;
        }
        Some(Math { f, precision, ty })
    }

    /// The stem of every float function, as `air.[fast_]<stem>.<type>` spells it.
    pub fn float_stems() -> impl Iterator<Item = &'static str> {
        TABLE
            .iter()
            .filter_map(|(stem, domain, _)| matches!(domain, Domain::Float(_)).then_some(*stem))
    }

    /// Parse the part of a Metal runtime routine's name after `___metal_`:
    /// `frexp_<T>_pthread<I>` or `ilogb_<T>`, `T` one of `float`, `half`, `v<n>float`,
    /// `v<n>half` and `I` the `int32` of its lanes (`int32`, `v<n>int32`); or `extract_bits_<T>`,
    /// `insert_bits_<T>_<T>` or `reverse_bits_<T>`, `T` an 8-, 16- or 32-bit `int<w>` or `uint<w>`
    /// or a vector of it. `None` is no routine this family models.
    pub(super) fn parse_routine(rest: &str) -> Option<Math> {
        /// The lane count of a routine type token (`v<n>` of an element, else one) and the element.
        fn lanes(token: &str) -> Option<(u32, &str)> {
            let Some(rest) = token.strip_prefix('v') else {
                return Some((1, token));
            };
            let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
            let (count, elem) = rest.split_at_checked(digits)?;
            if count.starts_with('0') {
                return None;
            }
            let lanes: u32 = count.parse().ok()?;
            (lanes >= 2).then_some((lanes, elem))
        }
        /// A routine's integer type token: its sign and shape.
        fn int(token: &str) -> Option<(Sign, NumTy)> {
            let (lanes, elem) = lanes(token)?;
            let (sign, bits) = match elem.strip_prefix('u') {
                Some(elem) => (Sign::Unsigned, elem),
                None => (Sign::Signed, elem),
            };
            let elem = match bits {
                "int8" => Elem::I8,
                "int16" => Elem::I16,
                "int32" => Elem::I32,
                _ => return None,
            };
            Some((sign, NumTy { elem, lanes }))
        }
        /// A routine's float type token.
        fn float(token: &str) -> Option<NumTy> {
            let (lanes, elem) = lanes(token)?;
            let elem = match elem {
                "float" => Elem::F32,
                "half" => Elem::F16,
                _ => return None,
            };
            Some(NumTy { elem, lanes })
        }
        let (f, ty) = if let Some(rest) = rest.strip_prefix("frexp_") {
            let (t, i) = rest.split_once("_pthread")?;
            let t = float(t)?;
            (int(i)? == (Sign::Signed, t.with_elem(Elem::I32)))
                .then_some((MathFn::Frexp { denormals: false }, t))?
        } else if let Some(t) = rest.strip_prefix("ilogb_") {
            (MathFn::Ilogb { denormals: false }, float(t)?)
        } else if let Some(t) = rest.strip_prefix("extract_bits_") {
            let (sign, t) = int(t)?;
            (MathFn::ExtractBits(sign), t)
        } else if let Some(rest) = rest.strip_prefix("insert_bits_") {
            let (base, insert) = rest.split_once('_')?;
            let (sign, t) = int(base)?;
            (base == insert).then_some((MathFn::InsertBits(sign), t))?
        } else {
            let (_, t) = int(rest.strip_prefix("reverse_bits_")?)?;
            (MathFn::ReverseBits, t)
        };
        Some(Math {
            f,
            precision: Precision::Precise,
            ty,
        })
    }

    /// The operand shape of this function.
    pub(super) fn shape(&self) -> Shape {
        match self.f {
            MathFn::Frexp { .. } => return Shape::Frexp,
            MathFn::Ilogb { denormals } => return Shape::Ilogb { mode: !denormals },
            MathFn::Mad => return Shape::Same(3),
            MathFn::NextAfter => return Shape::Same(2),
            _ => {}
        }
        TABLE
            .iter()
            .find(|(_, domain, _)| match *domain {
                Domain::Float(f) | Domain::Int(f) => {
                    std::mem::discriminant(&f) == std::mem::discriminant(&self.f)
                }
                Domain::Signed(f) => Sign::ALL.iter().any(|&s| f(s) == self.f),
            })
            .map_or(Shape::Same(1), |(_, _, shape)| *shape)
    }

    /// The typed signature.
    pub fn signature(&self) -> Signature {
        let t = Operand::Num(self.ty);
        let i32s = Operand::Num(NumTy::scalar(Elem::I32));
        match self.shape() {
            Shape::Same(1) => Signature::new(t, &[t]),
            Shape::Same(2) => Signature::new(t, &[t, t]),
            Shape::Same(_) => Signature::new(t, &[t, t, t]),
            Shape::Ldexp => Signature::new(t, &[t, Operand::Num(self.ty.with_elem(Elem::I32))]),
            Shape::Dot => Signature::new(Operand::Num(NumTy::scalar(self.ty.elem)), &[t, t]),
            Shape::SinCos | Shape::Frexp => {
                Signature::new(t, &[t, Operand::Ptr(AddrSpace::Thread)])
            }
            Shape::Ilogb { mode } => {
                let exponent = Operand::Num(self.ty.with_elem(Elem::I32));
                match mode {
                    true => Signature::new(exponent, &[t, Operand::Imm(ImmKind::I32)]),
                    false => Signature::new(exponent, &[t]),
                }
            }
            Shape::CountZeros => Signature::new(t, &[t, Operand::Imm(ImmKind::Bool)]),
            Shape::ExtractBits => Signature::new(t, &[t, i32s, i32s]),
            Shape::InsertBits => Signature::new(t, &[t, t, i32s, i32s]),
        }
    }

    /// Read the call's immediates into the variant. `Ok(None)`: an `ilogb` mode other than the
    /// measured 0 (`ilogb`, `fast::ilogb`) and 3 (`precise::ilogb`), which answer alike.
    pub(super) fn bind(self, imm: &Immediates<'_>) -> Result<Option<Math>, IntrinsicError> {
        let f = match self.f {
            MathFn::Clz { .. } => MathFn::Clz {
                zero_undef: imm.flag(1)?,
            },
            MathFn::Ctz { .. } => MathFn::Ctz {
                zero_undef: imm.flag(1)?,
            },
            MathFn::Ilogb { denormals: false } if !matches!(imm.get(1)?, 0 | 3) => return Ok(None),
            f => f,
        };
        Ok(Some(Math { f, ..self }))
    }
}

//! OpenCL C's maths functions that MSL has not, as Apple's OpenCL compiler spells them:
//! `air.<stem>.<T>`, `T` `f32` or a vector of it. Canonicalization makes each call plain arithmetic
//! (`canon::opencl_math`).

use super::sig::{Operand, Signature};
use super::ty::{Elem, NumTy};
use crate::ir::AddrSpace;

/// The function an [`OpenClMath`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpenClMathFn {
    /// `acospi`: the arc cosine over pi.
    Acospi,
    /// `asinpi`: the arc sine over pi.
    Asinpi,
    /// `atanpi`: the arc tangent over pi.
    Atanpi,
    /// `atan2pi`: the arc tangent of `y / x` over pi.
    Atan2pi,
    /// `cbrt`: the cube root.
    Cbrt,
    /// `erf`: the error function.
    Erf,
    /// `erfc`: 1 less the error function.
    Erfc,
    /// `expm1`: `e^x - 1`.
    Expm1,
    /// `hypot`: the square root of the sum of two squares.
    Hypot,
    /// `lgamma`: the natural logarithm of the gamma function's magnitude.
    Lgamma,
    /// `lgamma_r`: `lgamma`, and the gamma function's sign stored through a private pointer.
    LgammaR,
    /// `log1p`: `ln(1 + x)`.
    Log1p,
    /// `logb`: the exponent, a `float`.
    Logb,
    /// `pown`: a power of an `int`.
    Pown,
    /// `remainder`: `x` less the nearest multiple of `y`.
    Remainder,
    /// `remquo`: `remainder`, and the multiple's low seven bits with its sign stored through a
    /// private pointer.
    Remquo,
    /// `rootn`: a root of an `int`.
    Rootn,
    /// `tgamma`: the gamma function.
    Tgamma,
}

impl OpenClMathFn {
    /// Whether the function has one answer, not a bound of them.
    pub const fn is_exact(self) -> bool {
        use OpenClMathFn as F;
        matches!(self, F::Logb | F::Remainder | F::Remquo)
    }
}

/// A decoded call of an [`OpenClMathFn`] at a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpenClMath {
    /// The function.
    pub f: OpenClMathFn,
    /// The operands' and the result's type.
    pub ty: NumTy,
}

impl OpenClMath {
    /// Parse the part of a name after `air.`. `None` is no such function, or another type.
    pub(super) fn parse(rest: &str) -> Option<OpenClMath> {
        use OpenClMathFn as F;
        let (stem, ty) = rest.split_once('.')?;
        let f = match stem {
            "acospi" => F::Acospi,
            "asinpi" => F::Asinpi,
            "atanpi" => F::Atanpi,
            "atan2pi" => F::Atan2pi,
            "cbrt" => F::Cbrt,
            "erf" => F::Erf,
            "erfc" => F::Erfc,
            "expm1" => F::Expm1,
            "hypot" => F::Hypot,
            "lgamma" => F::Lgamma,
            "lgamma_r" => F::LgammaR,
            "log1p" => F::Log1p,
            "logb" => F::Logb,
            "pown" => F::Pown,
            "remainder" => F::Remainder,
            "remquo" => F::Remquo,
            "rootn" => F::Rootn,
            "tgamma" => F::Tgamma,
            _ => return None,
        };
        let ty = NumTy::parse(ty)?;
        (ty.elem == Elem::F32).then_some(OpenClMath { f, ty })
    }

    /// `T (T)`, `T (T, T)`, `T (T, <lanes x i32>)`, `T (T, ptr)` or `T (T, T, ptr)`.
    pub fn signature(&self) -> Signature {
        use OpenClMathFn as F;
        let of = Operand::Num(self.ty);
        let whole = Operand::Num(self.ty.with_elem(Elem::I32));
        let stored = Operand::Ptr(AddrSpace::Thread);
        match self.f {
            F::Atan2pi | F::Hypot | F::Remainder => Signature::new(of, &[of, of]),
            F::Pown | F::Rootn => Signature::new(of, &[of, whole]),
            F::LgammaR => Signature::new(of, &[of, stored]),
            F::Remquo => Signature::new(of, &[of, of, stored]),
            _ => Signature::new(of, &[of]),
        }
    }
}

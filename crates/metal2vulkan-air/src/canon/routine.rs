//! Metal runtime routines, `nextafter`, OpenCL C's `mad`, `mul24` and `mad24`, and a vote mask's
//! `all` and `any`, and arithmetic that says whether it overflowed, as plain AIR.
//!
//! Apple's compiler emits MSL's `frexp` and `ilogb` as calls to routines its backend defines at
//! pipeline creation, `___metal_frexp_<T>_pthread<I>(T x, thread I *e)` and
//! `___metal_ilogb_<T>(T x, i32 mode)`, which the math family decodes ([`MathFn::Frexp`],
//! [`MathFn::Ilogb`]); Metal 4.1 compiles them as `air.frexp.<T>(T x, thread I *e)` and
//! `air.ilogb.<T>(T x)`, which answer as the routines but for a `float` denormal, below. After SCCP, [`expand`] replaces each call by the routine's answer
//! in plain AIR: integer operations on the bits of `x` (a `half` widened exactly to `float` first),
//! lane by lane in `T`'s shape, with no fast-math flags (the answer is the routine's, measured alike
//! with and without fast math).
//!
//! **What Metal answers** (an M4, macOS 27.0.1; libraries compiled offline by `xcrun metal`, with
//! and without `-fno-fast-math`, and with `air.compile.denorms_disable` stripped from the module,
//! which changes nothing). For `x`'s `float` bits `u`, `a = u & 0x7fffffff`, and the biased
//! exponent `E = a >> 23`:
//!
//! | `x` | `frexp` (mantissa, exponent) | `ilogb` |
//! | --- | --- | --- |
//! | `E == 0`: `±0` or a `float` denormal | `(+0, 0)` | `INT_MIN` |
//! | `E == 255`, `a & 0x7fffff == 0`: `±inf` | `(x, 0)` | `INT_MAX` |
//! | `E == 255`, a NaN | `(x, 0)`, its payload kept | `INT_MIN` |
//! | otherwise | `(sign \| 0x3f000000 \| (u & 0x7fffff), E - 126)` | `E - 127` |
//!
//! A `half` is exact as a `float` and never a `float` denormal, so the same table answers it:
//! its denormals normalize (`0x0001` is `(0.5, -23)`, `ilogb` `-24`), its zeros are `(+0, 0)`, and
//! the mantissa narrows back to `half` exactly (it has at most 11 significant bits). Its infinities
//! and NaNs return `x` itself, so their bits are kept. `ilogb`'s mode (0 for `ilogb` and
//! `fast::ilogb`, 3 for `precise::ilogb`) changes no answer; the decoder takes only those two.
//! The vector forms answer lane by lane as the scalar one (every lane of the 2-, 3- and 4-lane
//! forms checked).
//!
//! `air.frexp` and `air.ilogb` answer a `float` denormal as the number it is: the M3 Max (macOS
//! 27.0.1) answers `(0.5, -148)` and -149 for `0x00000001`, `(0x3f7ffffe, -126)` and -127 for
//! `0x007fffff`, and the table's answers for every other value (validation cases
//! `{frexp,ilogb}-of-*-as-metal-4-1-compiles-it`).
//!
//! Runtime-compiled source keeps `float` denormals (`frexp(0x1p-149) = (0.5, -148)`): what it
//! compiles to is not this routine, which AIR the translator receives calls by name.
//!
//! **`nextafter`.** [`expand`] replaces each `air.nextafter` call ([`MathFn::NextAfter`]) by
//! integer operations on the operands' bits (a `half`'s 16 widened to 32), with no float operation
//! a device could flush or fold. The M3 Max (macOS 27.0.1) answers for `half` and `float`, scalars
//! and vectors alike (validation cases
//! `nextafter-{half,float}-between-every-pair-of-sixteen-edges`):
//!
//! | `x`, `y` | `nextafter(x, y)` |
//! | --- | --- |
//! | either a NaN | the quiet NaN `0x7fc00000` (`0x7e00`) |
//! | equal, `+0` and `-0` too | `y` |
//! | `x` a zero | the least denormal of `y`'s sign |
//! | `y` farther from zero on `x`'s side | `x`'s bits plus one, past the largest finite value `±inf` |
//! | otherwise | `x`'s bits minus one, past the least denormal the zero of `x`'s sign |
//!
//! **Votes of a mask.** [`expand`] replaces `air.{simd,quad}_vote_{all,any}` ([`MaskVote`]) by the
//! comparison of the mask's low 32 bits (a quad's low 4) with all of them set, or with none.
//!
//! **OpenCL C's `mad`.** [`expand`] also replaces each `air.mad` call ([`MathFn::Mad`]) by its
//! product, an `fmul` of `a` and `b`, and the `fadd` of that product and `c`, in `T`'s shape and
//! with no fast-math flags, whatever the call's own: each is rounded on its own and neither is
//! fused, as the M3 Max answers `mad` (`intrinsics::math`'s module doc). Lowering takes them as it
//! takes any such pair.
//!
//! **`mul24` and `mad24`.** [`expand`] replaces each `air.mul24` and `air.mad24` call
//! ([`MathFn::Mul24`], [`MathFn::Mad24`]) by the 32-bit `mul` of its operands' low 24 bits, each
//! zero-extended (`and` with `0xffffff`) for `u` or sign-extended (`shl` and then `ashr` by 8) for
//! `s`, and for `mad24` the 32-bit `add` of that product and `c`, in `T`'s shape, each wrapping (no
//! `nsw` or `nuw`). That is the specification's wording, "only the low 24 bits perform the
//! multiplication" (MSL section 6.4, Table 6.2), and the M3 Max's answer for every operand
//! measured, inside the range where the specification defines the product and outside it
//! (`intrinsics::math`'s module doc).
//!
//! **Arithmetic with its overflow.** [`expand`] replaces each `llvm.{s,u}{add,sub,mul}.with.overflow`
//! ([`LlvmIntrinsic::Overflowing`]) by the pair it answers: the wrapped answer `r`, and whether it is
//! not the exact one, as LLVM's language reference defines it for every operand:
//!
//! | operation | overflows where |
//! | --- | --- |
//! | `uadd` | `r < a` |
//! | `usub` | `a < b` |
//! | `sadd` | `((r ^ a) & (r ^ b)) < 0`: `r` has neither operand's sign |
//! | `ssub` | `((a ^ b) & (a ^ r)) < 0`: `r` left `a`'s sign, which `b` does not have |
//! | `umul` | the product's high half is not 0 |
//! | `smul` | the product's high half is not `r`'s sign repeated |
//!
//! The high half is the exact product's in twice the width, and for 64 bits the sum of the four
//! products of the operands' 32-bit halves.

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{
    AirIntrinsic, Elem, GroupScope, LlvmIntrinsic, MaskVote, Math, MathFn, NumTy, OverflowOp, Sign,
};
use crate::ir::{
    BinOp, Body, Call, Callee, CastOp, Const, Constant, Inst, InstKind, IntPredicate, ModuleParts,
    Type, TypeId, Value,
};

use super::rewrite::{self, invariant, Becomes};

/// What a call [`expand`] replaces computes: a function over values of a type, a mask's vote, of
/// one lane whatever the mask's width, or arithmetic with its overflow, answered as a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Routine {
    Math(MathFn, NumTy),
    Vote(MaskVote),
    Overflowing {
        op: OverflowOp,
        sign: Sign,
        ty: NumTy,
        pair: TypeId,
    },
}

/// The call's routine, when it is one [`expand`] replaces.
fn routine(inst: &Inst) -> Option<(Routine, &Call)> {
    if let InstKind::Call(call) = &inst.kind {
        if let Callee::Llvm {
            op: LlvmIntrinsic::Overflowing { op, sign, ty },
            ..
        } = call.callee
        {
            let pair = inst.ty;
            return Some((Routine::Overflowing { op, sign, ty, pair }, call));
        }
    }
    let (_, op, call) = inst.kind.air_call()?;
    let routine = match op {
        AirIntrinsic::Math(Math { f, ty, .. }) => {
            let replaced = match f {
                MathFn::Frexp { .. } | MathFn::Ilogb { .. } | MathFn::NextAfter | MathFn::Mad => {
                    matches!(ty.elem, Elem::F16 | Elem::F32)
                }
                MathFn::Mul24(_) | MathFn::Mad24(_) => true,
                _ => false,
            };
            replaced.then_some(Routine::Math(f, ty))?
        }
        AirIntrinsic::MaskVote(vote) => Routine::Vote(vote),
        _ => return None,
    };
    Some((routine, call))
}

/// An instruction sink over the output body, interning the types and constants it uses.
struct Sink<'a> {
    out: &'a mut Body,
    parts: &'a mut ModuleParts,
    /// The lanes of the routine's value, and whether each is a `half`.
    lanes: u32,
    half: bool,
}

/// A value's `float` bits: `u`, `a` and `E` of the module docs, and whether it is answered as a
/// zero (`E == 0`, or where denormals are kept, a zero alone).
struct Split {
    u: Value,
    a: Value,
    e: Value,
    low: Value,
}

impl Sink<'_> {
    /// Scalar `scalar` in the routine's shape: itself, or a vector of `lanes` of it.
    fn shaped(&mut self, scalar: Type, m: &mut Meter) -> Result<TypeId, Error> {
        let elem = self.parts.types.intern(scalar, m)?;
        if self.lanes == 1 {
            return Ok(elem);
        }
        self.parts.types.intern(
            Type::Vector {
                elem,
                len: self.lanes,
            },
            m,
        )
    }

    /// The constant `value` of scalar type `scalar`, in the routine's shape (splat).
    fn splat(&mut self, scalar: Type, value: Const, m: &mut Meter) -> Result<Value, Error> {
        let elem_ty = self.parts.types.intern(scalar.clone(), m)?;
        let elem = self
            .parts
            .consts
            .intern(crate::ir::Constant { ty: elem_ty, value }, m)?;
        if self.lanes == 1 {
            return Ok(Value::Const(elem));
        }
        let ty = self.shaped(scalar, m)?;
        let lanes = vec![elem; self.lanes as usize].into_boxed_slice();
        let c = self.parts.consts.intern(
            crate::ir::Constant {
                ty,
                value: Const::Aggregate(lanes),
            },
            m,
        )?;
        Ok(Value::Const(c))
    }

    fn int(&mut self, v: u32, m: &mut Meter) -> Result<Value, Error> {
        self.splat(Type::Int(32), Const::Int(u64::from(v)), m)
    }

    fn push(&mut self, ty: TypeId, kind: InstKind, m: &mut Meter) -> Result<Value, Error> {
        let id = self.out.push_inst(Inst { ty, kind }, m)?;
        Ok(Value::Inst(id))
    }

    fn bin(&mut self, op: BinOp, a: Value, b: Value, m: &mut Meter) -> Result<Value, Error> {
        let ty = self.shaped(Type::Int(32), m)?;
        let kind = InstKind::bin(op, a, b);
        self.push(ty, kind, m)
    }

    fn bin_k(&mut self, op: BinOp, a: Value, k: u32, m: &mut Meter) -> Result<Value, Error> {
        let k = self.int(k, m)?;
        self.bin(op, a, k, m)
    }

    fn compare(
        &mut self,
        pred: IntPredicate,
        a: Value,
        b: Value,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let ty = self.shaped(Type::Int(1), m)?;
        self.push(ty, InstKind::icmp(pred, a, b), m)
    }

    fn eq_k(&mut self, a: Value, k: u32, m: &mut Meter) -> Result<Value, Error> {
        let b = self.int(k, m)?;
        self.compare(IntPredicate::Eq, a, b, m)
    }

    fn select(
        &mut self,
        ty: TypeId,
        c: Value,
        t: Value,
        f: Value,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let kind = InstKind::select(c, t, f);
        self.push(ty, kind, m)
    }

    fn cast(&mut self, op: CastOp, v: Value, to: TypeId, m: &mut Meter) -> Result<Value, Error> {
        self.push(to, InstKind::cast(op, v), m)
    }

    /// `x`'s `float` bits in the module docs' terms; with `denormals`, a `float` denormal's as if
    /// the exponent had no least one.
    fn split(&mut self, x: Value, denormals: bool, m: &mut Meter) -> Result<Split, Error> {
        let f32t = self.shaped(Type::Float, m)?;
        let i32t = self.shaped(Type::Int(32), m)?;
        let f = if self.half {
            self.cast(CastOp::FPExt, x, f32t, m)?
        } else {
            x
        };
        let u = self.cast(CastOp::Bitcast, f, i32t, m)?;
        let a = self.bin_k(BinOp::And, u, 0x7fff_ffff, m)?;
        let e = self.bin_k(BinOp::LShr, a, 23, m)?;
        let low = self.eq_k(e, 0, m)?;
        // No `half` is a denormal once widened.
        if self.half || !denormals {
            return Ok(Split { u, a, e, low });
        }
        // A denormal is its bits, an integer, times 2^-149, and that integer is exact and normal
        // as a `float`. Where `x` is no denormal the conversion is of a value nothing reads.
        let whole = self.cast(CastOp::UIToFP, a, f32t, m)?;
        let whole = self.cast(CastOp::Bitcast, whole, i32t, m)?;
        let exponent = self.bin_k(BinOp::LShr, whole, 23, m)?;
        let exponent = self.bin_k(BinOp::Add, exponent, 149u32.wrapping_neg(), m)?;
        let zero = self.eq_k(a, 0, m)?;
        let sign = self.bin_k(BinOp::And, u, 0x8000_0000, m)?;
        let whole = self.bin(BinOp::Or, whole, sign, m)?;
        Ok(Split {
            u: self.select(i32t, low, whole, u, m)?,
            a,
            e: self.select(i32t, low, exponent, e, m)?,
            low: zero,
        })
    }

    /// `frexp(x)`, storing the exponent through `p`: the mantissa.
    fn frexp(
        &mut self,
        [x, p]: [Value; 2],
        denormals: bool,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let (i32t, f32t, i1t) = (
            self.shaped(Type::Int(32), m)?,
            self.shaped(Type::Float, m)?,
            self.shaped(Type::Int(1), m)?,
        );
        let Split { u, e, low, .. } = self.split(x, denormals, m)?;
        let high = self.eq_k(e, 255, m)?;
        let keep = self.push(i1t, InstKind::bin(BinOp::Or, low, high), m)?;
        // `E - 126`, as the addition of its two's complement.
        let unbiased = self.bin_k(BinOp::Add, e, 126u32.wrapping_neg(), m)?;
        let zero = self.int(0, m)?;
        let exponent = self.select(i32t, keep, zero, unbiased, m)?;
        let void = self.parts.types.intern(Type::Void, m)?;
        self.push(void, InstKind::store(exponent, p, None), m)?;
        let kept = self.bin_k(BinOp::And, u, 0x807f_ffff, m)?;
        let mbits = self.bin_k(BinOp::Or, kept, 0x3f00_0000, m)?;
        let mantissa = self.cast(CastOp::Bitcast, mbits, f32t, m)?;
        let (ty, mantissa, plus_zero) = if self.half {
            let f16t = self.shaped(Type::Half, m)?;
            let narrow = self.cast(CastOp::FPTrunc, mantissa, f16t, m)?;
            (f16t, narrow, self.splat(Type::Half, Const::Float(0), m)?)
        } else {
            (f32t, mantissa, self.splat(Type::Float, Const::Float(0), m)?)
        };
        let finite = self.select(ty, low, plus_zero, mantissa, m)?;
        self.select(ty, high, x, finite, m)
    }

    /// `ilogb(x)`, a `float` denormal's its own where `denormals`.
    fn ilogb(&mut self, x: Value, denormals: bool, m: &mut Meter) -> Result<Value, Error> {
        let i32t = self.shaped(Type::Int(32), m)?;
        let Split { a, e, low, .. } = self.split(x, denormals, m)?;
        let high = self.eq_k(e, 255, m)?;
        let fraction = self.bin_k(BinOp::And, a, 0x007f_ffff, m)?;
        let infinite = self.eq_k(fraction, 0, m)?;
        let (int_max, int_min) = (self.int(0x7fff_ffff, m)?, self.int(0x8000_0000, m)?);
        let special = self.select(i32t, infinite, int_max, int_min, m)?;
        let unbiased = self.bin_k(BinOp::Add, e, 127u32.wrapping_neg(), m)?;
        let finite = self.select(i32t, low, int_min, unbiased, m)?;
        self.select(i32t, high, special, finite, m)
    }

    /// `nextafter(x, y)`.
    fn next_after(&mut self, x: Value, y: Value, m: &mut Meter) -> Result<Value, Error> {
        use IntPredicate::{Eq, Ugt};
        let i32t = self.shaped(Type::Int(32), m)?;
        // A `half`'s bits are the low 16 of the 32 computed with.
        let (narrow, sign, inf, quiet) = match self.half {
            true => (Some(Type::Int(16)), 0x8000, 0x7c00, 0x7e00),
            false => (None, 0x8000_0000, 0x7f80_0000, 0x7fc0_0000),
        };
        let narrow = narrow.map(|t| self.shaped(t, m)).transpose()?;
        let mut bits = |s: &mut Self, v| match narrow {
            Some(i16t) => {
                let v = s.cast(CastOp::Bitcast, v, i16t, m)?;
                s.cast(CastOp::ZExt, v, i32t, m)
            }
            None => s.cast(CastOp::Bitcast, v, i32t, m),
        };
        let (x, y) = (bits(self, x)?, bits(self, y)?);
        let ax = self.bin_k(BinOp::And, x, sign - 1, m)?;
        let ay = self.bin_k(BinOp::And, y, sign - 1, m)?;
        // `far`: `y` is farther from zero than `x`, on `x`'s side. Where the signs differ, `bound`
        // has the sign bit, above every magnitude.
        let differ = self.bin(BinOp::Xor, x, y, m)?;
        let across = self.bin_k(BinOp::And, differ, sign, m)?;
        let bound = self.bin(BinOp::Or, ax, across, m)?;
        let far = self.compare(Ugt, ay, bound, m)?;
        let up = self.bin_k(BinOp::Add, x, 1, m)?;
        let down = self.bin_k(BinOp::Add, x, u32::MAX, m)?;
        let step = self.select(i32t, far, up, down, m)?;
        let toward = self.bin_k(BinOp::And, y, sign, m)?;
        let least = self.bin_k(BinOp::Or, toward, 1, m)?;
        let zero = self.eq_k(ax, 0, m)?;
        let step = self.select(i32t, zero, least, step, m)?;
        let same = self.compare(Eq, x, y, m)?;
        let step = self.select(i32t, same, y, step, m)?;
        let either = self.bin(BinOp::Or, ax, ay, m)?;
        let zeros = self.eq_k(either, 0, m)?;
        let step = self.select(i32t, zeros, y, step, m)?;
        let (inf, quiet) = (self.int(inf, m)?, self.int(quiet, m)?);
        let nan = self.compare(Ugt, ax, inf, m)?;
        let step = self.select(i32t, nan, quiet, step, m)?;
        let nan = self.compare(Ugt, ay, inf, m)?;
        let step = self.select(i32t, nan, quiet, step, m)?;
        let step = match narrow {
            Some(i16t) => self.cast(CastOp::Trunc, step, i16t, m)?,
            None => step,
        };
        let ty = self.shaped(if self.half { Type::Half } else { Type::Float }, m)?;
        self.cast(CastOp::Bitcast, step, ty, m)
    }

    /// `vote` of `mask`.
    fn vote(&mut self, vote: MaskVote, mask: Value, m: &mut Meter) -> Result<Value, Error> {
        let i32t = self.shaped(Type::Int(32), m)?;
        let (bits, every) = match vote.scope {
            GroupScope::Simdgroup => (self.cast(CastOp::Trunc, mask, i32t, m)?, u32::MAX),
            GroupScope::Quad => {
                let mask = self.cast(CastOp::ZExt, mask, i32t, m)?;
                (self.bin_k(BinOp::And, mask, 0xf, m)?, 0xf)
            }
        };
        let (pred, k) = match vote.all {
            true => (IntPredicate::Eq, every),
            false => (IntPredicate::Ne, 0),
        };
        let k = self.int(k, m)?;
        self.compare(pred, bits, k, m)
    }

    /// The integer constant `v` of `bits` bits in the routine's shape.
    fn wide(&mut self, bits: u8, v: u64, m: &mut Meter) -> Result<Value, Error> {
        self.splat(Type::Int(bits), Const::Int(v), m)
    }

    /// `op` on `a` and `b` of `bits` bits, wrapping.
    fn on(
        &mut self,
        op: BinOp,
        bits: u8,
        [a, b]: [Value; 2],
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let ty = self.shaped(Type::Int(bits), m)?;
        self.push(ty, InstKind::bin(op, a, b), m)
    }

    /// The high half of the exact product of `a` and `b` of `bits` bits.
    fn high_half(
        &mut self,
        signed: bool,
        bits: u8,
        [a, b]: [Value; 2],
        m: &mut Meter,
    ) -> Result<Value, Error> {
        if bits < 64 {
            let (narrow, wide) = (Type::Int(bits), bits * 2);
            let to = self.shaped(Type::Int(wide), m)?;
            let widen = match signed {
                true => CastOp::SExt,
                false => CastOp::ZExt,
            };
            let a = self.cast(widen, a, to, m)?;
            let b = self.cast(widen, b, to, m)?;
            let exact = self.on(BinOp::Mul, wide, [a, b], m)?;
            let by = self.wide(wide, u64::from(bits), m)?;
            let high = self.on(BinOp::LShr, wide, [exact, by], m)?;
            let narrow = self.shaped(narrow, m)?;
            return self.cast(CastOp::Trunc, high, narrow, m);
        }
        let by = self.wide(64, 32, m)?;
        let mask = self.wide(64, u64::from(u32::MAX), m)?;
        let mut halves = [a; 4];
        for ([low, high], v) in halves.as_chunks_mut::<2>().0.iter_mut().zip([a, b]) {
            *low = self.on(BinOp::And, 64, [v, mask], m)?;
            *high = self.on(BinOp::LShr, 64, [v, by], m)?;
        }
        let [al, ah, bl, bh] = halves;
        let least = self.on(BinOp::Mul, 64, [al, bl], m)?;
        let left = self.on(BinOp::Mul, 64, [ah, bl], m)?;
        let right = self.on(BinOp::Mul, 64, [al, bh], m)?;
        let most = self.on(BinOp::Mul, 64, [ah, bh], m)?;
        // What the bits below the high half carry into it.
        let mut middle = self.on(BinOp::LShr, 64, [least, by], m)?;
        let mut high = most;
        for product in [left, right] {
            let low = self.on(BinOp::And, 64, [product, mask], m)?;
            middle = self.on(BinOp::Add, 64, [middle, low], m)?;
            let above = self.on(BinOp::LShr, 64, [product, by], m)?;
            high = self.on(BinOp::Add, 64, [high, above], m)?;
        }
        let carried = self.on(BinOp::LShr, 64, [middle, by], m)?;
        high = self.on(BinOp::Add, 64, [high, carried], m)?;
        if signed {
            // A negative operand is 2^64 less than its bits say.
            let top = self.wide(64, 63, m)?;
            for (v, other) in [(a, b), (b, a)] {
                let negative = self.on(BinOp::AShr, 64, [v, top], m)?;
                let less = self.on(BinOp::And, 64, [negative, other], m)?;
                high = self.on(BinOp::Sub, 64, [high, less], m)?;
            }
        }
        Ok(high)
    }

    /// `op` on `a` and `b` of `bits` bits: the wrapped answer and whether it is not the exact one,
    /// as a value of type `pair`.
    fn overflowing(
        &mut self,
        (op, sign): (OverflowOp, Sign),
        bits: u8,
        [a, b]: [Value; 2],
        pair: TypeId,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let signed = sign == Sign::Signed;
        let plain = match op {
            OverflowOp::Add => BinOp::Add,
            OverflowOp::Sub => BinOp::Sub,
            OverflowOp::Mul => BinOp::Mul,
        };
        let r = self.on(plain, bits, [a, b], m)?;
        let over = match (op, signed) {
            (OverflowOp::Add, false) => self.compare(IntPredicate::Ult, r, a, m)?,
            (OverflowOp::Sub, false) => self.compare(IntPredicate::Ult, a, b, m)?,
            (OverflowOp::Add | OverflowOp::Sub, true) => {
                let (x, y) = match op {
                    OverflowOp::Add => ([r, a], [r, b]),
                    _ => ([a, b], [a, r]),
                };
                let x = self.on(BinOp::Xor, bits, x, m)?;
                let y = self.on(BinOp::Xor, bits, y, m)?;
                let both = self.on(BinOp::And, bits, [x, y], m)?;
                let zero = self.wide(bits, 0, m)?;
                self.compare(IntPredicate::Slt, both, zero, m)?
            }
            (OverflowOp::Mul, _) => {
                let high = self.high_half(signed, bits, [a, b], m)?;
                let fits = match signed {
                    true => {
                        let by = self.wide(bits, u64::from(bits - 1), m)?;
                        self.on(BinOp::AShr, bits, [r, by], m)?
                    }
                    false => self.wide(bits, 0, m)?,
                };
                self.compare(IntPredicate::Ne, high, fits, m)?
            }
        };
        let undefined = Constant {
            ty: pair,
            value: Const::Undef,
        };
        let mut agg = Value::Const(self.parts.consts.intern(undefined, m)?);
        for (at, val) in [r, over].into_iter().enumerate() {
            let kind = InstKind::InsertValue {
                agg,
                val,
                indices: Box::new([at as u32]),
            };
            agg = self.push(pair, kind, m)?;
        }
        Ok(agg)
    }

    /// `mad(a, b, c)`: the product, then the sum, each with no fast-math flags.
    fn mad(&mut self, [a, b, c]: [Value; 3], m: &mut Meter) -> Result<Value, Error> {
        let ty = self.shaped(if self.half { Type::Half } else { Type::Float }, m)?;
        let product = self.push(ty, InstKind::bin(BinOp::FMul, a, b), m)?;
        self.push(ty, InstKind::bin(BinOp::FAdd, product, c), m)
    }

    /// `x`'s low 24 bits as an `i32`: zero-extended, or sign-extended where `signed`.
    fn low24(&mut self, x: Value, signed: bool, m: &mut Meter) -> Result<Value, Error> {
        if !signed {
            return self.bin_k(BinOp::And, x, 0x00ff_ffff, m);
        }
        let high = self.bin_k(BinOp::Shl, x, 8, m)?;
        self.bin_k(BinOp::AShr, high, 8, m)
    }

    /// `mul24(a, b)`, and `mad24(a, b, c)` where `c` is given: the 32-bit product of the
    /// operands' low 24 bits, then its 32-bit sum with `c`, each wrapping (the module docs).
    fn int24(
        &mut self,
        signed: bool,
        [a, b]: [Value; 2],
        c: Option<Value>,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let a = self.low24(a, signed, m)?;
        let b = self.low24(b, signed, m)?;
        let product = self.bin(BinOp::Mul, a, b, m)?;
        match c {
            Some(c) => self.bin(BinOp::Add, product, c, m),
            None => Ok(product),
        }
    }
}

impl Routine {
    /// The instructions of a call of the routine with operands `args`, and its result.
    fn emit(
        self,
        out: &mut Body,
        parts: &mut ModuleParts,
        args: &[Value],
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let (lanes, half) = match self {
            Routine::Math(_, ty) => (ty.lanes, ty.elem == Elem::F16),
            Routine::Vote(_) => (1, false),
            Routine::Overflowing { ty, .. } => (ty.lanes, false),
        };
        let mut s = Sink {
            out,
            parts,
            lanes,
            half,
        };
        let f = match (self, args) {
            (Routine::Vote(vote), [mask]) => return s.vote(vote, *mask, m),
            (Routine::Vote(_), _) => return Err(invariant("a mask's vote without its mask")),
            (Routine::Overflowing { op, sign, ty, pair }, [a, b]) => {
                let bits = u8::try_from(ty.elem.bits()).map_err(|_| invariant("an integer"))?;
                return s.overflowing((op, sign), bits, [*a, *b], pair, m);
            }
            (Routine::Overflowing { .. }, _) => {
                return Err(invariant("overflowing arithmetic without its operands"))
            }
            (Routine::Math(f, _), _) => f,
        };
        match (f, args) {
            (MathFn::Frexp { denormals }, [x, p]) => s.frexp([*x, *p], denormals, m),
            // The runtime routine's call has a mode after the value.
            (MathFn::Ilogb { denormals }, [x, ..]) => s.ilogb(*x, denormals, m),
            (MathFn::NextAfter, [x, y]) => s.next_after(*x, *y, m),
            (MathFn::Mad, [a, b, c]) => s.mad([*a, *b, *c], m),
            (MathFn::Mul24(sign) | MathFn::Mad24(sign), [a, b, c @ ..]) => {
                s.int24(sign == Sign::Signed, [*a, *b], c.first().copied(), m)
            }
            _ => Err(invariant("a replaced call without its operands")),
        }
    }
}

/// Replace every `frexp` and `ilogb` routine call, every `nextafter`, `mad`, `mul24` and `mad24`
/// call, every vote of a mask and every arithmetic with its overflow of `body` by its answer (the
/// module docs).
pub(super) fn expand(body: Body, parts: &mut ModuleParts, m: &mut Meter) -> Result<Body, Error> {
    if !body.insts.iter().any(|(_, i)| routine(i).is_some()) {
        return Ok(body);
    }
    let out = rewrite::expand(
        &body,
        parts,
        |parts, out, (_, inst), renamed, m| {
            let Some((r, call)) = routine(inst) else {
                return Ok(Becomes::Itself);
            };
            let mut args = Vec::new();
            m.reserve_exact(&mut args, call.args.len())?;
            for a in call.args.iter() {
                args.push(renamed.value(*a));
            }
            let v = r.emit(out, parts, &args, m)?;
            m.release(args.len() * std::mem::size_of::<Value>());
            Ok(Becomes::Value(v))
        },
        m,
    )?;
    // The body the expansions replaced is freed.
    body.release(m);
    Ok(out)
}

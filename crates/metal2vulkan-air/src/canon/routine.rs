//! Metal runtime routines, `nextafter`, OpenCL C's `mad`, `mul24` and `mad24`, and a vote mask's
//! `all` and `any`, as plain AIR.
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

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, Elem, GroupScope, MaskVote, Math, MathFn, Sign};
use crate::ir::{
    BinOp, Block, Body, Call, Callee, CastOp, Const, FastMath, Idx, Inst, InstId, InstKind,
    IntFlags, IntPredicate, ModuleParts, Type, TypeId, Value,
};

use super::rewrite::invariant;

/// What a call [`expand`] replaces computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `frexp`: `air.frexp` where it keeps `denormals`, else the runtime routine.
    Frexp {
        denormals: bool,
    },
    /// `ilogb`: `air.ilogb` where it keeps `denormals`, else the runtime routine, whose call has a
    /// mode after the value.
    Ilogb {
        denormals: bool,
    },
    NextAfter,
    /// A mask's vote, of one lane whatever the mask's width.
    Vote(MaskVote),
    Mad,
    /// `mul24`, `signed` for `s`.
    Mul24 {
        signed: bool,
    },
    /// `mad24`, `signed` for `s`.
    Mad24 {
        signed: bool,
    },
}

impl Kind {
    /// The call's operand count.
    fn arity(self) -> usize {
        match self {
            Kind::Vote(_) | Kind::Ilogb { denormals: true } => 1,
            Kind::Frexp { .. }
            | Kind::Ilogb { denormals: false }
            | Kind::NextAfter
            | Kind::Mul24 { .. } => 2,
            Kind::Mad | Kind::Mad24 { .. } => 3,
        }
    }
}

/// The routine a call is, and its value type's lanes and element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Routine {
    kind: Kind,
    half: bool,
    lanes: u32,
}

/// The call's routine, when it is one [`expand`] replaces.
fn routine(kind: &InstKind) -> Option<(Routine, &Call)> {
    let InstKind::Call(call) = kind else {
        return None;
    };
    let Callee::Air { op, .. } = call.callee else {
        return None;
    };
    let (f, ty) = match op {
        AirIntrinsic::Math(Math { f, ty, .. }) => (f, ty),
        AirIntrinsic::MaskVote(vote) => {
            let vote = Routine {
                kind: Kind::Vote(vote),
                half: false,
                lanes: 1,
            };
            return Some((vote, call));
        }
        _ => return None,
    };
    let kind = match f {
        MathFn::Frexp { denormals } => Kind::Frexp { denormals },
        MathFn::Ilogb { denormals } => Kind::Ilogb { denormals },
        MathFn::NextAfter => Kind::NextAfter,
        MathFn::Mad => Kind::Mad,
        MathFn::Mul24(s) => Kind::Mul24 {
            signed: s == Sign::Signed,
        },
        MathFn::Mad24(s) => Kind::Mad24 {
            signed: s == Sign::Signed,
        },
        _ => return None,
    };
    let half = match (kind, ty.elem) {
        (Kind::Mul24 { .. } | Kind::Mad24 { .. }, Elem::I32) => false,
        (Kind::Mul24 { .. } | Kind::Mad24 { .. }, _) => return None,
        (_, Elem::F16) => true,
        (_, Elem::F32) => false,
        _ => return None,
    };
    Some((
        Routine {
            kind,
            half,
            lanes: ty.lanes,
        },
        call,
    ))
}

/// An instruction sink over the output body, interning the types and constants it uses.
struct Sink<'a> {
    out: &'a mut Body,
    parts: &'a mut ModuleParts,
    lanes: u32,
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
        let kind = InstKind::BinOp {
            op,
            flags: IntFlags::NONE,
            fmf: FastMath::NONE,
            a,
            b,
        };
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
        self.push(ty, InstKind::ICmp { pred, a, b }, m)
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
        let kind = InstKind::Select {
            c,
            t,
            f,
            fmf: FastMath::NONE,
        };
        self.push(ty, kind, m)
    }

    fn cast(&mut self, op: CastOp, v: Value, to: TypeId, m: &mut Meter) -> Result<Value, Error> {
        self.push(to, InstKind::Cast { op, v }, m)
    }

    /// `x`'s `float` bits in the module docs' terms; with `denormals`, a `float` denormal's as if
    /// the exponent had no least one.
    fn split(
        &mut self,
        r: Routine,
        x: Value,
        denormals: bool,
        m: &mut Meter,
    ) -> Result<Split, Error> {
        let f32t = self.shaped(Type::Float, m)?;
        let i32t = self.shaped(Type::Int(32), m)?;
        let f = if r.half {
            self.cast(CastOp::FPExt, x, f32t, m)?
        } else {
            x
        };
        let u = self.cast(CastOp::Bitcast, f, i32t, m)?;
        let a = self.bin_k(BinOp::And, u, 0x7fff_ffff, m)?;
        let e = self.bin_k(BinOp::LShr, a, 23, m)?;
        let low = self.eq_k(e, 0, m)?;
        // No `half` is a denormal once widened.
        if r.half || !denormals {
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

    /// `frexp(x)`, storing the exponent through `p`; the last instruction is the mantissa.
    fn frexp(
        &mut self,
        r: Routine,
        [x, p]: [Value; 2],
        denormals: bool,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let (i32t, f32t, i1t) = (
            self.shaped(Type::Int(32), m)?,
            self.shaped(Type::Float, m)?,
            self.shaped(Type::Int(1), m)?,
        );
        let Split { u, e, low, .. } = self.split(r, x, denormals, m)?;
        let high = self.eq_k(e, 255, m)?;
        let keep = self.push(
            i1t,
            InstKind::BinOp {
                op: BinOp::Or,
                flags: IntFlags::NONE,
                fmf: FastMath::NONE,
                a: low,
                b: high,
            },
            m,
        )?;
        // `E - 126`, as the addition of its two's complement.
        let unbiased = self.bin_k(BinOp::Add, e, 126u32.wrapping_neg(), m)?;
        let zero = self.int(0, m)?;
        let exponent = self.select(i32t, keep, zero, unbiased, m)?;
        let void = self.parts.types.intern(Type::Void, m)?;
        self.push(
            void,
            InstKind::Store {
                val: exponent,
                ptr: p,
                align: None,
                volatile: false,
                atomic: None,
            },
            m,
        )?;
        let kept = self.bin_k(BinOp::And, u, 0x807f_ffff, m)?;
        let mbits = self.bin_k(BinOp::Or, kept, 0x3f00_0000, m)?;
        let mantissa = self.cast(CastOp::Bitcast, mbits, f32t, m)?;
        let (ty, mantissa, plus_zero) = if r.half {
            let f16t = self.shaped(Type::Half, m)?;
            let narrow = self.cast(CastOp::FPTrunc, mantissa, f16t, m)?;
            (f16t, narrow, self.splat(Type::Half, Const::Float(0), m)?)
        } else {
            (f32t, mantissa, self.splat(Type::Float, Const::Float(0), m)?)
        };
        let finite = self.select(ty, low, plus_zero, mantissa, m)?;
        self.select(ty, high, x, finite, m)?;
        Ok(())
    }

    /// `ilogb(x)`, a `float` denormal's its own where `denormals`; the last instruction is the
    /// result.
    fn ilogb(&mut self, r: Routine, x: Value, denormals: bool, m: &mut Meter) -> Result<(), Error> {
        let i32t = self.shaped(Type::Int(32), m)?;
        let Split { a, e, low, .. } = self.split(r, x, denormals, m)?;
        let high = self.eq_k(e, 255, m)?;
        let fraction = self.bin_k(BinOp::And, a, 0x007f_ffff, m)?;
        let infinite = self.eq_k(fraction, 0, m)?;
        let (int_max, int_min) = (self.int(0x7fff_ffff, m)?, self.int(0x8000_0000, m)?);
        let special = self.select(i32t, infinite, int_max, int_min, m)?;
        let unbiased = self.bin_k(BinOp::Add, e, 127u32.wrapping_neg(), m)?;
        let finite = self.select(i32t, low, int_min, unbiased, m)?;
        self.select(i32t, high, special, finite, m)?;
        Ok(())
    }

    /// `nextafter(x, y)`; the last instruction is the result.
    fn next_after(&mut self, r: Routine, x: Value, y: Value, m: &mut Meter) -> Result<(), Error> {
        use IntPredicate::{Eq, Ugt};
        let i32t = self.shaped(Type::Int(32), m)?;
        // A `half`'s bits are the low 16 of the 32 computed with.
        let (narrow, sign, inf, quiet) = match r.half {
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
        let ty = self.shaped(if r.half { Type::Half } else { Type::Float }, m)?;
        self.cast(CastOp::Bitcast, step, ty, m)?;
        Ok(())
    }

    /// `vote` of `mask`; the last instruction is the result.
    fn vote(&mut self, vote: MaskVote, mask: Value, m: &mut Meter) -> Result<(), Error> {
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
        self.compare(pred, bits, k, m)?;
        Ok(())
    }

    /// `mad(a, b, c)`: the product, then the sum, each with no fast-math flags; the last
    /// instruction is the sum.
    fn mad(&mut self, r: Routine, [a, b, c]: [Value; 3], m: &mut Meter) -> Result<(), Error> {
        let ty = self.shaped(if r.half { Type::Half } else { Type::Float }, m)?;
        let product = self.push(
            ty,
            InstKind::BinOp {
                op: BinOp::FMul,
                flags: IntFlags::NONE,
                fmf: FastMath::NONE,
                a,
                b,
            },
            m,
        )?;
        self.push(
            ty,
            InstKind::BinOp {
                op: BinOp::FAdd,
                flags: IntFlags::NONE,
                fmf: FastMath::NONE,
                a: product,
                b: c,
            },
            m,
        )?;
        Ok(())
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
    /// operands' low 24 bits, then its 32-bit sum with `c`, each wrapping; the last instruction is
    /// the result (the module docs).
    fn int24(
        &mut self,
        signed: bool,
        [a, b]: [Value; 2],
        c: Option<Value>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let a = self.low24(a, signed, m)?;
        let b = self.low24(b, signed, m)?;
        let product = self.bin(BinOp::Mul, a, b, m)?;
        if let Some(c) = c {
            self.bin(BinOp::Add, product, c, m)?;
        }
        Ok(())
    }

    /// The instructions of call `r` with operands `args`; the last is the call's result.
    fn emit(&mut self, r: Routine, args: &[Value], m: &mut Meter) -> Result<(), Error> {
        match (r.kind, args) {
            (Kind::Frexp { denormals }, [x, p]) => self.frexp(r, [*x, *p], denormals, m),
            (Kind::Ilogb { denormals: false }, [x, _]) => self.ilogb(r, *x, false, m),
            (Kind::Ilogb { denormals: true }, [x]) => self.ilogb(r, *x, true, m),
            (Kind::NextAfter, [x, y]) => self.next_after(r, *x, *y, m),
            (Kind::Vote(vote), [mask]) => self.vote(vote, *mask, m),
            (Kind::Mad, [a, b, c]) => self.mad(r, [*a, *b, *c], m),
            (Kind::Mul24 { signed }, [a, b]) => self.int24(signed, [*a, *b], None, m),
            (Kind::Mad24 { signed }, [a, b, c]) => self.int24(signed, [*a, *b], Some(*c), m),
            _ => Err(invariant("a replaced call without its operands")),
        }
    }
}

/// The number of instructions call `r` becomes.
fn routine_len(r: Routine, parts: &mut ModuleParts, m: &mut Meter) -> Result<u32, Error> {
    let mut scratch = Body::default();
    let mut s = Sink {
        out: &mut scratch,
        parts,
        lanes: r.lanes,
    };
    let any = [Value::Inst(InstId::new(0)); 3];
    let args = any
        .get(..r.kind.arity())
        .ok_or_else(|| invariant("a routine of more operands than three"))?;
    s.emit(r, args, m)?;
    let len = scratch.insts.len();
    scratch.release(m);
    u32::try_from(len).map_err(|_| invariant("routine length"))
}

/// Replace every `frexp` and `ilogb` routine call, every `nextafter`, `mad`, `mul24` and `mad24`
/// call and every vote of a mask of `body` by its answer (the module docs).
pub(super) fn expand(body: Body, parts: &mut ModuleParts, m: &mut Meter) -> Result<Body, Error> {
    if !body.insts.iter().any(|(_, i)| routine(&i.kind).is_some()) {
        return Ok(body);
    }
    // Each old instruction's id in the output: a replaced call's is its expansion's last.
    let mut lens: Vec<(Routine, u32)> = Vec::new();
    let mut result = Vec::new();
    m.reserve(&mut result, body.insts.len())?;
    let mut next = 0u32;
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        let n = match routine(&inst.kind) {
            Some((r, _)) => match lens.iter().find(|(k, _)| *k == r) {
                Some(&(_, n)) => n,
                None => {
                    let n = routine_len(r, parts, m)?;
                    m.reserve(&mut lens, 1)?;
                    lens.push((r, n));
                    n
                }
            },
            None => 1,
        };
        next = next
            .checked_add(n)
            .ok_or_else(|| invariant("instruction ids"))?;
        result.push(InstId::new(next - 1));
    }
    let map = |val: Value| -> Result<Value, Error> {
        match val {
            Value::Inst(i) => result
                .get(i.index())
                .map(|&n| Value::Inst(n))
                .ok_or_else(|| invariant("an operand out of range")),
            other => Ok(other),
        }
    };
    let mut out = Body::default();
    for (_, block) in body.blocks.iter() {
        m.tick(1)?;
        let start = InstId::new(u32::try_from(out.insts.len()).map_err(|_| invariant("ids"))?);
        for i in block.inst_ids() {
            let inst = body
                .insts
                .get(i)
                .ok_or_else(|| invariant("instruction out of range"))?;
            match routine(&inst.kind) {
                Some((r, call)) => {
                    let mut args = Vec::new();
                    m.reserve(&mut args, call.args.len())?;
                    for a in call.args.iter() {
                        args.push(map(*a)?);
                    }
                    let mut s = Sink {
                        out: &mut out,
                        parts,
                        lanes: r.lanes,
                    };
                    s.emit(r, &args, m)?;
                    m.release(args.len() * std::mem::size_of::<Value>());
                }
                None => {
                    let mut kind = inst.kind.clone();
                    let mut failed = None;
                    kind.for_each_value_mut(|val| match map(*val) {
                        Ok(n) => *val = n,
                        Err(e) => {
                            failed.get_or_insert(e);
                        }
                    });
                    if let Some(e) = failed {
                        return Err(e);
                    }
                    out.push_inst(Inst { ty: inst.ty, kind }, m)?;
                }
            }
            let want = result.get(i.index()).map(|r| r.index() + 1);
            if want != Some(out.insts.len()) {
                return Err(invariant("a routine's length differs from its measure"));
            }
        }
        let end = InstId::new(u32::try_from(out.insts.len()).map_err(|_| invariant("ids"))?);
        out.blocks.push(
            Block {
                start,
                end,
                name: block.name,
            },
            m,
        )?;
    }
    m.release(result.len().saturating_mul(std::mem::size_of::<InstId>()));
    m.release(
        lens.len()
            .saturating_mul(std::mem::size_of::<(Routine, u32)>()),
    );
    // The body the expansions replaced is freed.
    body.release(m);
    Ok(out)
}

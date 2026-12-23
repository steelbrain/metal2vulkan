//! Constant folding for SCCP.
//!
//! Folds exactly what the spec lists: integer arithmetic and comparisons, `fcmp` on constants
//! (exact IEEE comparison of the stored values, a NaN by the predicate's order; never of a
//! subnormal operand, which a device that flushes subnormals compares as zero), casts among
//! integers, same-width bit casts, int to
//! pointer of zero and pointer to int of null, `freeze` of a constant, and element and member
//! access on constant vectors and aggregates. SCCP does **no float arithmetic folding**: the
//! device's denormal and fast-math behavior is the lowering's contract. It reads what a float
//! constant is ([`Folder::float_class`]) for the answers an operation's constant operand decides
//! whatever the others hold: a NaN operand, as it is beside a value only the run knows and quieted
//! ([`Folder::quiet_nan`]) where every operand is a constant, and a product's `+0` under `nnan`
//! and `nsz` ([`Folder::float_zero`]). Anything else, and any
//! operation whose result would be poison (division by zero, an oversized shift, an out-of-range
//! element), is left unfolded. A fold never guesses: `None` means "not a constant here".
//!
//! The static-initializer interpreter alone also evaluates the integer operations, comparisons
//! and casts over each lane of a constant vector ([`Folder::lanewise`]), and the basic float
//! operations where every IEEE 754 evaluation agrees ([`Folder::static_float_binop`]): a static
//! initializer is the
//! deferred form of an MSL constant expression, which the pipeline build evaluates once, before any
//! entry runs, not the device's per-invocation arithmetic.

use crate::bitcode::mask;
use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::LlvmIntOp;
use crate::ir::{
    Arena, BinOp, CastOp, Const, ConstExpr, ConstId, ConstTable, Constant, DataLayout,
};
use crate::ir::{
    FloatPredicate, Global, GlobalId, InstKind, IntPredicate, Type, TypeId, TypeTable, Value,
};

use super::const_loads;

/// The most elements a fold expands a `zeroinitializer`/`undef` aggregate into. Larger aggregates
/// are left unfolded (a precision limit, never a semantic one).
const EXPAND_LIMIT: u64 = 4096;

/// What an operation that only places parts (`insertelement`, `insertvalue`, `shufflevector`) makes
/// of constants and undefined values ([`Folder::parts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Parts {
    /// No part of the result has a value.
    Undefined,
    /// The result, each part of an undefined operand in it zero.
    Known(ConstId),
    /// Not folded.
    Unfolded,
}

/// Folds over one module's types and constants.
pub(super) struct Folder<'a> {
    pub types: &'a TypeTable,
    /// The module's data layout: how wide its pointers are.
    pub layout: &'a DataLayout,
    pub consts: &'a mut ConstTable,
    /// Ledger bytes of the member lists the current fold holds, returned when it ends.
    pub held: usize,
}

impl<'a> Folder<'a> {
    pub fn new(
        (types, layout): (&'a TypeTable, &'a DataLayout),
        consts: &'a mut ConstTable,
    ) -> Folder<'a> {
        Folder {
            types,
            layout,
            consts,
            held: 0,
        }
    }
}

fn sext(v: u64, bits: u8) -> i64 {
    let shift = 64 - u32::from(bits.clamp(1, 64));
    ((v << shift) as i64) >> shift
}

/// The exact value of a stored floating-point bit pattern.
fn float_value(ty: &Type, bits: u64) -> Option<f64> {
    Some(match ty {
        Type::Half => half_to_f64(bits as u16),
        Type::BFloat => f64::from(f32::from_bits((bits as u32) << 16)),
        Type::Float => f64::from(f32::from_bits(bits as u32)),
        Type::Double => f64::from_bits(bits),
        _ => return None,
    })
}

/// IEEE binary16 to f64 (exact: every half is a double).
fn half_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let frac = f64::from(h & 0x3ff);
    sign * match exp {
        0 => frac * 2f64.powi(-24),
        0x1f if frac == 0.0 => f64::INFINITY,
        0x1f => f64::NAN,
        e => (1.0 + frac / 1024.0) * 2f64.powi(e - 15),
    }
}

/// What a float constant is to SCCP's float folds ([`Folder::float_class`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FloatClass {
    /// Every lane a zero of either sign.
    Zero,
    /// Every lane a NaN, quiet or signalling.
    Nan,
    /// Anything else.
    Other,
}

/// A float type's stored bits: the sign on top, then the exponent, then the mantissa.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FloatFormat {
    width: u32,
    mantissa: u32,
}

impl FloatFormat {
    fn of(ty: &Type) -> Option<FloatFormat> {
        let mantissa = match ty {
            Type::Half => 10,
            Type::BFloat => 7,
            Type::Float => 23,
            _ => 52,
        };
        let width = ty.float_bits()?;
        Some(FloatFormat { width, mantissa })
    }

    /// The exponent's width.
    fn exponent(self) -> u32 {
        self.width - self.mantissa - 1
    }

    /// The least positive normal value.
    fn min_normal(self) -> f64 {
        2f64.powi(2 - (1 << (self.exponent() - 1)))
    }

    /// The sign bit of the stored bits.
    fn sign(self) -> u64 {
        1 << (self.width - 1)
    }

    /// Whether `x` (a value of this format) is a zero, or finite and normal.
    fn plain(self, x: f64) -> bool {
        x == 0.0 || (x.is_finite() && x.abs() >= self.min_normal())
    }
}

/// The bits of the half nearest to `x` (ties to even), for `|x|` at least the least normal half;
/// `None` when it rounds past the largest finite half. Exact integer arithmetic on `x`'s bits.
fn round_to_half(x: f64) -> Option<u16> {
    let bits = x.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let mut exp = ((bits >> 52) & 0x7ff) as i64 - 1023;
    if !(-14..=15).contains(&exp) {
        return None;
    }
    let frac = bits & ((1u64 << 52) - 1);
    let (shift, half) = (42u32, 1u64 << 41);
    let mut m = frac >> shift;
    let rem = frac & ((1u64 << shift) - 1);
    if rem > half || (rem == half && m & 1 == 1) {
        m += 1;
    }
    if m == 1 << 10 {
        m = 0;
        exp += 1;
    }
    if exp > 15 {
        return None;
    }
    Some(sign | (((exp + 15) as u16) << 10) | m as u16)
}

/// The bits of the float (`mant` stored mantissa bits, `exp` exponent bits) nearest to the
/// integer `(-1)^neg * mag`, ties to even; out of range is infinity.
fn round_int_to_float(neg: bool, mag: u64, mant: u32, exp: u32) -> u64 {
    let sign = if neg { 1u64 << (mant + exp) } else { 0 };
    if mag == 0 {
        return sign;
    }
    let (mant, exp) = (u64::from(mant), u64::from(exp));
    let bias = (1u64 << (exp - 1)) - 1;
    let mut e = u64::from(63 - mag.leading_zeros());
    let mut m = if e <= mant {
        mag << (mant - e)
    } else {
        let shift = e - mant;
        let mut m = mag >> shift;
        let rem = mag & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        if rem > half || (rem == half && m & 1 == 1) {
            m += 1;
        }
        m
    };
    if m == 1u64 << (mant + 1) {
        m >>= 1;
        e += 1;
    }
    if e > bias {
        return sign | (((1u64 << exp) - 1) << mant);
    }
    sign | ((e + bias) << mant) | (m & ((1u64 << mant) - 1))
}

impl Folder<'_> {
    fn ty(&self, c: ConstId) -> Option<TypeId> {
        self.consts.ty(c)
    }

    fn value(&self, c: ConstId) -> Option<&Const> {
        self.consts.get(c).map(|k| &k.value)
    }

    /// The width of a scalar integer type.
    fn int_bits(&self, ty: TypeId) -> Option<u8> {
        match self.types.get(ty)? {
            Type::Int(w) => Some(*w),
            _ => None,
        }
    }

    /// The value of a scalar integer constant (`zeroinitializer` is 0).
    pub fn int(&self, c: ConstId) -> Option<u64> {
        self.consts.int(self.types, Value::Const(c))
    }

    /// Whether the scalar integer `c` decides `c op x` and `x op c` whatever `x` holds: zero for
    /// `and` and `mul`, all ones for `or`.
    pub fn absorbs(&self, op: BinOp, c: ConstId) -> bool {
        let (Some(w), Some(v)) = (self.ty(c).and_then(|t| self.int_bits(t)), self.int(c)) else {
            return false;
        };
        match op {
            BinOp::And | BinOp::Mul => v == 0,
            BinOp::Or => v == mask(u32::from(w)),
            _ => false,
        }
    }

    fn mk(&mut self, ty: TypeId, value: Const, m: &mut Meter) -> Result<ConstId, Error> {
        self.consts.intern(Constant { ty, value }, m)
    }

    fn mk_int(&mut self, ty: TypeId, v: u64, m: &mut Meter) -> Result<Option<ConstId>, Error> {
        let Some(w) = self.int_bits(ty) else {
            return Ok(None);
        };
        self.mk(ty, Const::Int(v & mask(u32::from(w))), m).map(Some)
    }

    /// The value of instruction `kind`, typed `ty`, over the constants `ops`, its operands in order
    /// (`InstKind::for_each_value`): an integer operation, a comparison, a cast, a `freeze`, the
    /// parts of vectors and aggregates, and the address and the load of a field of one of
    /// `globals` ([`const_loads`]). `None` for one that does not fold, and for every other kind.
    pub fn inst(
        &mut self,
        kind: &InstKind,
        ty: TypeId,
        ops: &[ConstId],
        globals: &Arena<GlobalId, Global>,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        match (kind, ops) {
            (InstKind::BinOp { op, .. }, &[a, b]) => self.binop(*op, ty, a, b, m),
            (InstKind::ICmp { pred, .. }, &[a, b]) => self.icmp(*pred, ty, a, b, m),
            (InstKind::FCmp { pred, .. }, &[a, b]) => self.fcmp(*pred, ty, a, b, m),
            (InstKind::Cast { op, .. }, &[v]) => self.cast(*op, v, ty, m),
            (InstKind::Freeze(_), &[v]) => self.freeze(v, m),
            (InstKind::ExtractElement { .. }, &[v, i]) => self.extract_element(v, i, m),
            (InstKind::InsertElement { .. }, &[v, e, i]) => self.insert_element(ty, v, e, i, m),
            (InstKind::ExtractValue { indices, .. }, &[a]) => self.extract_value(a, indices, m),
            (InstKind::InsertValue { indices, .. }, &[a, v]) => self.insert_value(a, v, indices, m),
            (InstKind::ShuffleVector { mask, .. }, &[a, b]) => self.shuffle(ty, a, b, mask, m),
            (
                InstKind::Gep {
                    src_ty, inbounds, ..
                },
                ops,
            ) => {
                const_loads::constant_field_address(self, globals, (*src_ty, *inbounds, ty), ops, m)
            }
            (
                InstKind::Load {
                    volatile: false,
                    atomic: None,
                    ..
                },
                &[p],
            ) => const_loads::constant_field_load(self, globals, p, ty, m),
            _ => Ok(None),
        }
    }

    /// `a op b` over scalar integers.
    pub fn binop(
        &mut self,
        op: BinOp,
        ty: TypeId,
        a: ConstId,
        b: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let (Some(w), Some(x), Some(y)) = (self.int_bits(ty), self.int(a), self.int(b)) else {
            return Ok(None);
        };
        let (sx, sy) = (sext(x, w), sext(y, w));
        let min = sext(1u64 << (w - 1), w);
        let r = match op {
            BinOp::Add => x.wrapping_add(y),
            BinOp::Sub => x.wrapping_sub(y),
            BinOp::Mul => x.wrapping_mul(y),
            BinOp::UDiv if y != 0 => x / y,
            BinOp::URem if y != 0 => x % y,
            BinOp::SDiv if sy != 0 && !(sx == min && sy == -1) => sx.wrapping_div(sy) as u64,
            BinOp::SRem if sy != 0 && !(sx == min && sy == -1) => sx.wrapping_rem(sy) as u64,
            BinOp::Shl if y < u64::from(w) => x << y,
            BinOp::LShr if y < u64::from(w) => x >> y,
            BinOp::AShr if y < u64::from(w) => (sx >> y) as u64,
            BinOp::And => x & y,
            BinOp::Or => x | y,
            BinOp::Xor => x ^ y,
            _ => return Ok(None),
        };
        self.mk_int(ty, r, m)
    }

    /// `llvm.{s,u}{max,min}` over scalar integers.
    pub fn int_minmax(
        &mut self,
        op: LlvmIntOp,
        ty: TypeId,
        a: ConstId,
        b: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let (Some(w), Some(x), Some(y)) = (self.int_bits(ty), self.int(a), self.int(b)) else {
            return Ok(None);
        };
        let (sx, sy) = (sext(x, w), sext(y, w));
        let r = match op {
            LlvmIntOp::UMax => x.max(y),
            LlvmIntOp::UMin => x.min(y),
            LlvmIntOp::SMax => sx.max(sy) as u64,
            LlvmIntOp::SMin => sx.min(sy) as u64,
            _ => return Ok(None),
        };
        self.mk_int(ty, r, m)
    }

    /// `air.normalize_function_constant_predicate(x)`: 1 when `x` is a known non-zero integer, 0
    /// when it is zero or undefined (`undef`, `poison`, or `None`: a value computed from an
    /// unsupplied function constant).
    pub fn normalize_predicate(
        &mut self,
        ty: TypeId,
        x: Option<ConstId>,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let v = match x {
            None => 0,
            Some(c) => match self.value(c) {
                Some(Const::Undef | Const::Poison) => 0,
                _ => match self.int(c) {
                    Some(v) => u64::from(v != 0),
                    None => return Ok(None),
                },
            },
        };
        self.mk_int(ty, v, m)
    }

    /// `air.normalize_function_constant_predicate.<f16|f32>(x)`: 1.0 when `x`'s bits are not all
    /// zero, 0.0 when they are (`+0.0`) or `x` is undefined (`None`: a value computed from an
    /// unsupplied function constant). By the bits, as Metal keeps what the predicate gates: `-0.0`
    /// and a NaN are on, as 1.5 is. `None` where `x` is no float constant or `ty` is neither `half`
    /// nor `float`.
    pub fn normalize_predicate_float(
        &mut self,
        ty: TypeId,
        x: Option<ConstId>,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let one = match self.types.get(ty) {
            Some(Type::Float) => 0x3f80_0000u64,
            Some(Type::Half) => 0x3c00,
            _ => return Ok(None),
        };
        let nonzero = match x {
            None => false,
            Some(c) => match self.value(c) {
                Some(Const::Undef | Const::Poison | Const::Null) => false,
                Some(Const::Float(bits)) => *bits != 0,
                _ => return Ok(None),
            },
        };
        self.mk(ty, Const::Float(if nonzero { one } else { 0 }), m)
            .map(Some)
    }

    /// `icmp pred a, b` over scalar integers (and null pointers), typed `ty` (`i1`).
    pub fn icmp(
        &mut self,
        pred: IntPredicate,
        ty: TypeId,
        a: ConstId,
        b: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let both_null = matches!(self.value(a), Some(Const::Null))
            && matches!(self.value(b), Some(Const::Null));
        if both_null {
            let r = matches!(
                pred,
                IntPredicate::Eq
                    | IntPredicate::Uge
                    | IntPredicate::Ule
                    | IntPredicate::Sge
                    | IntPredicate::Sle
            );
            return self.mk_int(ty, u64::from(r), m);
        }
        let Some(w) = self.ty(a).and_then(|t| self.int_bits(t)) else {
            return Ok(None);
        };
        let (Some(x), Some(y)) = (self.int(a), self.int(b)) else {
            return Ok(None);
        };
        let (sx, sy) = (sext(x, w), sext(y, w));
        let r = match pred {
            IntPredicate::Eq => x == y,
            IntPredicate::Ne => x != y,
            IntPredicate::Ugt => x > y,
            IntPredicate::Uge => x >= y,
            IntPredicate::Ult => x < y,
            IntPredicate::Ule => x <= y,
            IntPredicate::Sgt => sx > sy,
            IntPredicate::Sge => sx >= sy,
            IntPredicate::Slt => sx < sy,
            IntPredicate::Sle => sx <= sy,
        };
        self.mk_int(ty, u64::from(r), m)
    }

    fn float(&self, c: ConstId) -> Option<f64> {
        let ty = self.types.get(self.ty(c)?)?;
        match self.value(c)? {
            Const::Float(bits) => float_value(ty, *bits),
            Const::Null => float_value(ty, 0),
            _ => None,
        }
    }

    /// A static initializer's `fadd`, `fsub`, `fmul`, or `fdiv` of two scalar `half`, `float`,
    /// or `double` constants, typed `ty`. Only the static-initializer interpreter calls it; SCCP
    /// never folds float arithmetic.
    ///
    /// Evaluated only where every IEEE 754 evaluation agrees, up to the sign of a zero, whatever
    /// the operation's fast-math flags and the evaluator's denormal mode: each operand is a zero,
    /// or finite and normal, and no divisor is a zero. The exact result is then a zero (of a zero
    /// operand, or an exact cancellation, `+0` under round to nearest even), an operand or its
    /// negation (a sum with a zero), or has to be finite and above the least normal value before
    /// rounding. A zero has the sign IEEE 754 gives it, which `nsz` allows beside the other. The
    /// result is the exact value rounded to nearest even: `float` and `double` in host IEEE arithmetic, `half` by rounding
    /// the `double` result once more, which is innocuous for these operations (53 ≥ 2·11 + 2
    /// significand bits). Anything else is `None`.
    pub fn static_float_binop(
        &mut self,
        op: BinOp,
        ty: TypeId,
        a: ConstId,
        b: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let Some(format) = self.evaluated(ty) else {
            return Ok(None);
        };
        let (Some(x), Some(y)) = (self.float(a), self.float(b)) else {
            return Ok(None);
        };
        if self.ty(a) != Some(ty) || self.ty(b) != Some(ty) {
            return Ok(None);
        }
        if !format.plain(x) || !format.plain(y) {
            return Ok(None);
        }
        let exact = match op {
            BinOp::FAdd => x + y,
            BinOp::FSub => x - y,
            BinOp::FMul => x * y,
            BinOp::FDiv => x / y,
            _ => return Ok(None),
        };
        // Beside a zero, the result is a zero or the other operand's magnitude, exact, unless it
        // divides. Of two nonzero operands only a sum or difference is exactly zero; a zero
        // product or quotient is an underflow.
        let beside_zero = x == 0.0 || y == 0.0;
        let cancels = matches!(op, BinOp::FAdd | BinOp::FSub);
        let bits = if op == BinOp::FDiv && y == 0.0 {
            return Ok(None);
        } else if exact == 0.0 && (beside_zero || cancels) {
            match exact.is_sign_negative() {
                true => format.sign(),
                false => 0,
            }
        } else if !beside_zero && (!exact.is_finite() || exact.abs() <= format.min_normal()) {
            return Ok(None);
        } else {
            match format.width {
                64 => exact.to_bits(),
                32 => {
                    let (x, y) = (x as f32, y as f32);
                    let r = match op {
                        BinOp::FAdd => x + y,
                        BinOp::FSub => x - y,
                        BinOp::FMul => x * y,
                        _ => x / y,
                    };
                    if !r.is_finite() {
                        return Ok(None);
                    }
                    u64::from(r.to_bits())
                }
                _ => match round_to_half(exact) {
                    Some(h) => u64::from(h),
                    None => return Ok(None),
                },
            }
        };
        self.mk(ty, Const::Float(bits), m).map(Some)
    }

    /// A static initializer's `fneg` of a scalar `half`, `float`, or `double` constant that is a
    /// zero, or finite and normal: its sign flipped. Anything else is `None`.
    pub fn static_float_neg(
        &mut self,
        ty: TypeId,
        a: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let Some(format) = self.evaluated(ty) else {
            return Ok(None);
        };
        let Some(x) = self.float(a) else {
            return Ok(None);
        };
        if self.ty(a) != Some(ty) || !format.plain(x) {
            return Ok(None);
        }
        let bits = match self.value(a) {
            Some(Const::Float(bits)) => *bits,
            _ => 0,
        } ^ format.sign();
        self.mk(ty, Const::Float(bits), m).map(Some)
    }

    /// What the float constant `c` is to SCCP's float folds: a zero of either sign (a scalar, a
    /// vector each lane of which is one, `zeroinitializer` included), or a NaN (a scalar, or a
    /// vector each lane of which is a NaN or `poison`, at least one a NaN, as LLVM's `m_NaN`
    /// matches it). Anything else is [`FloatClass::Other`]: a vector of mixed lanes, one with an
    /// `undef` lane, or a zero with a `poison` lane, and anything not a float constant.
    pub fn float_class(&self, c: ConstId, m: &mut Meter) -> Result<FloatClass, Error> {
        let Some(ty) = self.ty(c) else {
            return Ok(FloatClass::Other);
        };
        match (self.types.get(ty), self.value(c)) {
            (Some(Type::Vector { elem, .. }), Some(Const::Null)) => {
                Ok(match self.types.get(*elem).is_some_and(Type::is_float) {
                    true => FloatClass::Zero,
                    false => FloatClass::Other,
                })
            }
            (Some(Type::Vector { .. }), Some(Const::Aggregate(lanes))) => {
                m.tick(u32::try_from(lanes.len()).unwrap_or(u32::MAX))?;
                let (mut zeros, mut nans) = (0, 0);
                for &lane in lanes.iter() {
                    match self.scalar_class(lane) {
                        FloatClass::Zero => zeros += 1,
                        FloatClass::Nan => nans += 1,
                        FloatClass::Other if self.poison(lane) => {}
                        FloatClass::Other => return Ok(FloatClass::Other),
                    }
                }
                Ok(if zeros == lanes.len() {
                    FloatClass::Zero
                } else if nans > 0 && zeros == 0 {
                    FloatClass::Nan
                } else {
                    FloatClass::Other
                })
            }
            _ => Ok(self.scalar_class(c)),
        }
    }

    /// Whether `c` is `poison`.
    fn poison(&self, c: ConstId) -> bool {
        matches!(self.value(c), Some(Const::Poison))
    }

    /// [`Folder::float_class`] of a scalar.
    fn scalar_class(&self, c: ConstId) -> FloatClass {
        let Some(format) = self.format(c) else {
            return FloatClass::Other;
        };
        let bits = match self.value(c) {
            Some(Const::Null) => 0,
            Some(Const::Float(bits)) => *bits,
            _ => return FloatClass::Other,
        };
        let magnitude = bits & mask(format.width - 1);
        let infinity = mask(format.width - 1) & !mask(format.mantissa);
        if magnitude == 0 {
            FloatClass::Zero
        } else if magnitude > infinity {
            FloatClass::Nan
        } else {
            FloatClass::Other
        }
    }

    /// The NaN constant `c` ([`FloatClass::Nan`]) with each NaN quieted, its sign and payload kept
    /// and its quiet bit, the top mantissa bit, set; a `poison` lane stays `poison`. What constant
    /// folding of an operation whose every operand is a constant makes of its first NaN operand.
    pub fn quiet_nan(&mut self, c: ConstId, m: &mut Meter) -> Result<Option<ConstId>, Error> {
        self.transient(m, |f, m| f.quiet_nan_in(c, m))
    }

    fn quiet_nan_in(&mut self, c: ConstId, m: &mut Meter) -> Result<Option<ConstId>, Error> {
        let Some(ty) = self.ty(c) else {
            return Ok(None);
        };
        if !matches!(self.types.get(ty), Some(Type::Vector { .. })) {
            return self.quiet_scalar(c, m);
        }
        let Some(lanes) = self.members(c, m)? else {
            return Ok(None);
        };
        let mut quiet = Vec::with_capacity(lanes.len());
        for lane in lanes {
            if self.poison(lane) {
                quiet.push(lane);
                continue;
            }
            match self.quiet_scalar(lane, m)? {
                Some(q) => quiet.push(q),
                None => return Ok(None),
            }
        }
        self.mk(ty, Const::Aggregate(quiet.into_boxed_slice()), m)
            .map(Some)
    }

    fn quiet_scalar(&mut self, c: ConstId, m: &mut Meter) -> Result<Option<ConstId>, Error> {
        let (Some(ty), FloatClass::Nan) = (self.ty(c), self.scalar_class(c)) else {
            return Ok(None);
        };
        let (Some(format), Some(Const::Float(bits))) = (self.format(c), self.value(c)) else {
            return Ok(None);
        };
        let bits = *bits | (1 << (format.mantissa - 1));
        self.mk(ty, Const::Float(bits), m).map(Some)
    }

    /// The `+0` of the float scalar or vector type `ty` (`zeroinitializer`).
    pub fn float_zero(&mut self, ty: TypeId, m: &mut Meter) -> Result<ConstId, Error> {
        self.mk(ty, Const::Null, m)
    }

    /// `fcmp pred a, b` over scalar floats: an exact IEEE comparison, typed `ty` (`i1`). A NaN
    /// operand answers by the predicate's order. A subnormal operand is `None`: a device that
    /// flushes subnormals compares it as a zero of its sign, so the answer is the device's.
    pub fn fcmp(
        &mut self,
        pred: FloatPredicate,
        ty: TypeId,
        a: ConstId,
        b: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let (Some(x), Some(y)) = (self.float(a), self.float(b)) else {
            return Ok(None);
        };
        if self.subnormal(a, x) || self.subnormal(b, y) {
            return Ok(None);
        }
        let uno = x.is_nan() || y.is_nan();
        use FloatPredicate as P;
        let r = match pred {
            P::False => false,
            P::True => true,
            P::Ord => !uno,
            P::Uno => uno,
            P::Oeq => !uno && x == y,
            P::Ogt => !uno && x > y,
            P::Oge => !uno && x >= y,
            P::Olt => !uno && x < y,
            P::Ole => !uno && x <= y,
            P::One => !uno && x != y,
            P::Ueq => uno || x == y,
            P::Ugt => uno || x > y,
            P::Uge => uno || x >= y,
            P::Ult => uno || x < y,
            P::Ule => uno || x <= y,
            P::Une => uno || x != y,
        };
        self.mk_int(ty, u64::from(r), m)
    }

    /// Whether `x`, the value of the float constant `c`, is subnormal in `c`'s format.
    fn subnormal(&self, c: ConstId, x: f64) -> bool {
        let below = |f: FloatFormat| x != 0.0 && x.abs() < f.min_normal();
        self.format(c).is_some_and(below)
    }

    /// The format of the float constant `c`.
    fn format(&self, c: ConstId) -> Option<FloatFormat> {
        self.types.get(self.ty(c)?).and_then(FloatFormat::of)
    }

    /// The format of float type `ty`, where a static initializer's arithmetic is evaluated in it: a
    /// `bfloat`'s is not.
    fn evaluated(&self, ty: TypeId) -> Option<FloatFormat> {
        match self.types.get(ty)? {
            Type::BFloat => None,
            ty => FloatFormat::of(ty),
        }
    }

    /// `op v to ty`.
    pub fn cast(
        &mut self,
        op: CastOp,
        v: ConstId,
        to: TypeId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let Some(from) = self.ty(v) else {
            return Ok(None);
        };
        if from == to && op == CastOp::Bitcast {
            return Ok(Some(v));
        }
        let (Some(src), Some(dst)) = (self.types.get(from), self.types.get(to)) else {
            return Ok(None);
        };
        match (op, src, dst) {
            (CastOp::Trunc | CastOp::ZExt, Type::Int(_), Type::Int(_)) => match self.int(v) {
                Some(x) => self.mk_int(to, x, m),
                None => Ok(None),
            },
            (CastOp::SExt, Type::Int(w), Type::Int(_)) => match self.int(v) {
                Some(x) => self.mk_int(to, sext(x, *w) as u64, m),
                None => Ok(None),
            },
            (CastOp::IntToPtr, Type::Int(_), Type::Ptr { .. }) if self.int(v) == Some(0) => {
                self.mk(to, Const::Null, m).map(Some)
            }
            // A pointer turned into an integer at least as wide and back is itself.
            (CastOp::IntToPtr, Type::Int(w), Type::Ptr { space }) => {
                let wide = u32::from(*w) >= self.layout.pointer(space.raw()).size_bits;
                Ok(match self.value(v) {
                    Some(Const::Expr(ConstExpr::Cast {
                        op: CastOp::PtrToInt,
                        ops: [p],
                    })) if wide && self.ty(*p) == Some(to) => Some(*p),
                    _ => None,
                })
            }
            (CastOp::PtrToInt, Type::Ptr { .. }, Type::Int(_))
                if matches!(self.value(v), Some(Const::Null)) =>
            {
                self.mk_int(to, 0, m)
            }
            (CastOp::Bitcast, Type::Int(w), t) if t.float_bits() == Some(u32::from(*w)) => {
                match self.int(v) {
                    Some(x) => self.mk(to, Const::Float(x), m).map(Some),
                    None => Ok(None),
                }
            }
            (CastOp::Bitcast, s, Type::Int(w)) if s.float_bits() == Some(u32::from(*w)) => {
                match self.value(v) {
                    Some(Const::Float(bits)) => {
                        let bits = *bits;
                        self.mk_int(to, bits, m)
                    }
                    Some(Const::Null) => self.mk_int(to, 0, m),
                    _ => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }

    /// `freeze c`: a constant without undefined parts is itself; `undef`/`poison` freezes to zero.
    /// An aggregate with undefined parts is left for the emitter.
    pub fn freeze(&mut self, c: ConstId, m: &mut Meter) -> Result<Option<ConstId>, Error> {
        let Some(ty) = self.ty(c) else {
            return Ok(None);
        };
        match self.value(c) {
            Some(Const::Undef | Const::Poison) => self.mk(ty, Const::Null, m).map(Some),
            Some(_) if self.fully_defined(c, m)? => Ok(Some(c)),
            _ => Ok(None),
        }
    }

    /// Whether no part of `c` is `undef` or `poison`.
    pub fn fully_defined(&self, c: ConstId, m: &mut Meter) -> Result<bool, Error> {
        let undefined = |v: &Const| matches!(v, Const::Undef | Const::Poison);
        self.has(c, undefined, m).map(|found| !found)
    }

    /// Whether `c` or a constant it is made of is one `wanted` names. The worklist and visited set
    /// are charged as they grow and released on return.
    fn has(
        &self,
        c: ConstId,
        wanted: impl Fn(&Const) -> bool,
        m: &mut Meter,
    ) -> Result<bool, Error> {
        let mut held = 0usize;
        let r = self.walk(c, wanted, m, &mut held);
        m.release(held);
        r
    }

    fn walk(
        &self,
        c: ConstId,
        wanted: impl Fn(&Const) -> bool,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<bool, Error> {
        let mut stack = vec![c];
        let mut seen = std::collections::HashSet::new();
        // Each constant is pushed per parent edge and remembered once.
        let entry = 3 * std::mem::size_of::<ConstId>();
        while let Some(k) = stack.pop() {
            m.tick(1)?;
            if !seen.insert(k) {
                continue;
            }
            let Some(v) = self.value(k).filter(|v| !wanted(v)) else {
                return Ok(true);
            };
            let children = v.children();
            let bytes = entry.saturating_mul(children.len().max(1));
            m.hold::<u8>(held, bytes)?;
            stack.extend_from_slice(children);
        }
        Ok(false)
    }

    /// `fold` of the operands `ops` of an operation that only places parts, each its constant, or
    /// its type where it is undefined. An undefined operand leaves only the parts it fills
    /// undefined, and those are zero where another part has a value; where none has, the result is
    /// undefined whole. So is one an undefined operand of a type that holds a pointer goes into:
    /// an undefined value is no address, and a null one would be read through.
    pub fn parts(
        &mut self,
        ops: &[Result<ConstId, TypeId>],
        m: &mut Meter,
        fold: impl Fn(&mut Self, &[ConstId], &mut Meter) -> Result<Option<ConstId>, Error>,
    ) -> Result<Parts, Error> {
        for &op in ops {
            if op.is_err_and(|ty| !const_loads::numbers_only(self.types, ty)) {
                return Ok(Parts::Undefined);
            }
        }
        let filled = |f: &mut Self, value: Const, m: &mut Meter| {
            let mut consts = Vec::with_capacity(ops.len());
            for &op in ops {
                consts.push(match op {
                    Ok(c) => c,
                    Err(ty) => f.mk(ty, value.clone(), m)?,
                });
            }
            fold(f, &consts, m)
        };
        let Some(marked) = filled(self, Const::Undef, m)? else {
            return Ok(Parts::Unfolded);
        };
        let defined = |v: &Const| !matches!(v, Const::Undef | Const::Poison | Const::Aggregate(_));
        if !self.has(marked, defined, m)? {
            return Ok(Parts::Undefined);
        }
        Ok(filled(self, Const::Null, m)?.map_or(Parts::Unfolded, Parts::Known))
    }

    /// Run one fold, then return the ledger bytes its temporary lists held.
    fn transient<R>(
        &mut self,
        m: &mut Meter,
        fold: impl FnOnce(&mut Self, &mut Meter) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let r = fold(self, m);
        m.release(self.held);
        self.held = 0;
        r
    }

    /// The member types of an aggregate or vector type.
    fn member_types(&self, ty: TypeId) -> Option<Vec<TypeId>> {
        match self.types.get(ty)? {
            Type::Vector { elem, len } => {
                let n = u64::from(*len);
                (n <= EXPAND_LIMIT).then(|| vec![*elem; n as usize])
            }
            Type::Array { elem, len } => (*len <= EXPAND_LIMIT).then(|| vec![*elem; *len as usize]),
            Type::Struct { fields, .. } => Some(fields.to_vec()),
            _ => None,
        }
    }

    /// The members of a constant aggregate or vector, expanding `zeroinitializer`, `undef`, and
    /// `poison` into per-member constants.
    fn members(&mut self, c: ConstId, m: &mut Meter) -> Result<Option<Vec<ConstId>>, Error> {
        let Some(ty) = self.ty(c) else {
            return Ok(None);
        };
        let fill = match self.value(c) {
            Some(Const::Aggregate(elems)) => {
                let bytes = std::mem::size_of_val(&**elems);
                m.charge(bytes)?;
                self.held = self.held.saturating_add(bytes);
                return Ok(self.value(c).map(|v| v.children().to_vec()));
            }
            Some(Const::Null) => Const::Null,
            Some(Const::Undef) => Const::Undef,
            Some(Const::Poison) => Const::Poison,
            _ => return Ok(None),
        };
        let Some(tys) = self.member_types(ty) else {
            return Ok(None);
        };
        let bytes = tys.len().saturating_mul(2 * std::mem::size_of::<ConstId>());
        m.charge(bytes)?;
        self.held = self.held.saturating_add(bytes);
        let mut out = Vec::with_capacity(tys.len());
        for t in tys {
            out.push(self.mk(t, fill.clone(), m)?);
        }
        Ok(Some(out))
    }

    /// `shufflevector a, b, mask`, typed `ty`: lane `i` is lane `mask[i]` of `a` then `b`, and a
    /// `None` lane is `poison`.
    pub fn shuffle(
        &mut self,
        ty: TypeId,
        a: ConstId,
        b: ConstId,
        mask: &[Option<u32>],
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        self.transient(m, |f, m| f.shuffle_in(ty, a, b, mask, m))
    }

    /// `shufflevector a, b, mask`, typed `ty`: lane `i` is lane `mask[i]` of `a` then `b`, and a
    /// `None` lane is `poison`.
    fn shuffle_in(
        &mut self,
        ty: TypeId,
        a: ConstId,
        b: ConstId,
        mask: &[Option<u32>],
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let Some(Type::Vector { elem, .. }) = self.types.get(ty) else {
            return Ok(None);
        };
        let elem = *elem;
        let (Some(xs), Some(ys)) = (self.members(a, m)?, self.members(b, m)?) else {
            return Ok(None);
        };
        let mut lanes = Vec::with_capacity(mask.len());
        for lane in mask {
            let c = match lane {
                None => self.mk(elem, Const::Poison, m)?,
                Some(i) => {
                    let i = *i as usize;
                    match xs
                        .get(i)
                        .or_else(|| i.checked_sub(xs.len()).and_then(|j| ys.get(j)))
                    {
                        Some(&c) => c,
                        None => return Ok(None),
                    }
                }
            };
            lanes.push(c);
        }
        self.mk(ty, Const::Aggregate(lanes.into_boxed_slice()), m)
            .map(Some)
    }

    /// `llvm.{ctpop,bitreverse,bswap}` over a scalar integer (`bswap` of a width that is a
    /// multiple of 16 bits, as LLVM defines it).
    pub fn int_unary(
        &mut self,
        op: LlvmIntOp,
        ty: TypeId,
        x: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let (Some(w), Some(v)) = (self.int_bits(ty), self.int(x)) else {
            return Ok(None);
        };
        let shift = 64 - u32::from(w.min(64));
        let r = match op {
            LlvmIntOp::Ctpop => u64::from(v.count_ones()),
            LlvmIntOp::BitReverse if w <= 64 => v.reverse_bits() >> shift,
            LlvmIntOp::Bswap if w <= 64 && w % 16 == 0 => v.swap_bytes() >> shift,
            _ => return Ok(None),
        };
        self.mk_int(ty, r, m)
    }

    /// An integer-to-float conversion (`sitofp`/`uitofp`, `air.convert.f.*.{s,u}.*`) of a scalar
    /// integer constant to the float type `to`, rounded to nearest even as both Metal and Vulkan
    /// specify for these conversions. Exact integer arithmetic, no host float rounding mode.
    pub fn int_to_float(
        &mut self,
        x: ConstId,
        signed: bool,
        to: TypeId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let (Some(w), Some(v)) = (self.ty(x).and_then(|t| self.int_bits(t)), self.int(x)) else {
            return Ok(None);
        };
        let (neg, mag) = if signed && w > 1 && sext(v, w) < 0 {
            (true, sext(v, w).unsigned_abs())
        } else {
            (false, v & mask(u32::from(w)))
        };
        let Some(format) = self.evaluated(to) else {
            return Ok(None);
        };
        let bits = round_int_to_float(neg, mag, format.mantissa, format.exponent());
        self.mk(to, Const::Float(bits), m).map(Some)
    }

    /// `air.convert` of the integer or `bool` constant `x` (a scalar, or a vector converted lane by
    /// lane) to type `to`: to `bool`, C++'s `x != 0`; to another integer, zero- or sign-extended by
    /// the source's signedness (`signed`; a `bool` is zero-extended) or truncated, as C++ converts
    /// it; a scalar to a float, [`Folder::int_to_float`]. A vector to floats is `None`.
    pub fn convert_int(
        &mut self,
        x: ConstId,
        signed: bool,
        to: TypeId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        self.transient(m, |f, m| f.convert_int_in(x, signed, to, m))
    }

    fn convert_int_in(
        &mut self,
        x: ConstId,
        signed: bool,
        to: TypeId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let Some(Type::Vector { elem, .. }) = self.types.get(to) else {
            return self.convert_scalar(x, signed, to, m);
        };
        let elem = *elem;
        if self.types.get(elem).is_some_and(Type::is_float) {
            return Ok(None);
        }
        let Some(lanes) = self.members(x, m)? else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(lanes.len());
        for lane in lanes {
            match self.convert_scalar(lane, signed, elem, m)? {
                Some(c) => out.push(c),
                None => return Ok(None),
            }
        }
        self.mk(to, Const::Aggregate(out.into_boxed_slice()), m)
            .map(Some)
    }

    /// [`Folder::convert_int`] of a scalar.
    fn convert_scalar(
        &mut self,
        x: ConstId,
        signed: bool,
        to: TypeId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        if self.types.get(to).is_some_and(Type::is_float) {
            return self.int_to_float(x, signed, to, m);
        }
        let (Some(from), Some(dst), Some(v)) = (
            self.ty(x).and_then(|t| self.int_bits(t)),
            self.int_bits(to),
            self.int(x),
        ) else {
            return Ok(None);
        };
        let r = match (dst, from) {
            (1, _) => u64::from(v & mask(u32::from(from)) != 0),
            (_, 1) => v & 1,
            _ if signed => sext(v, from) as u64,
            _ => v & mask(u32::from(from)),
        };
        self.mk_int(to, r, m)
    }

    /// A scalar fold over each lane of a vector: `fold` of lane `i` of `a` and of `b` (each of
    /// its own vector type, `zeroinitializer` expanded) typed as `ty`'s element, collected into a
    /// constant of the vector type `ty`; for a scalar `ty`, `fold` of `a` and `b` themselves.
    /// `None` when an operand's lanes are not known constants of `ty`'s lane count, or a lane
    /// does not fold. A unary fold reads `a` and ignores `b`.
    pub fn lanewise(
        &mut self,
        ty: TypeId,
        a: ConstId,
        b: ConstId,
        m: &mut Meter,
        fold: impl Fn(&mut Self, TypeId, ConstId, ConstId, &mut Meter) -> Result<Option<ConstId>, Error>,
    ) -> Result<Option<ConstId>, Error> {
        let Some(&Type::Vector { elem, len }) = self.types.get(ty) else {
            return fold(self, ty, a, b, m);
        };
        self.transient(m, |f, m| {
            let (Some(xs), Some(ys)) = (f.members(a, m)?, f.members(b, m)?) else {
                return Ok(None);
            };
            let n = usize::try_from(len).unwrap_or(usize::MAX);
            if xs.len() != n || ys.len() != n {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(n);
            for (x, y) in xs.into_iter().zip(ys) {
                match fold(f, elem, x, y, m)? {
                    Some(c) => out.push(c),
                    None => return Ok(None),
                }
            }
            f.mk(ty, Const::Aggregate(out.into_boxed_slice()), m)
                .map(Some)
        })
    }

    /// `extractelement vec, idx`.
    pub fn extract_element(
        &mut self,
        vec: ConstId,
        idx: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        self.transient(m, |f, m| f.extract_element_in(vec, idx, m))
    }

    /// `extractelement vec, idx`.
    fn extract_element_in(
        &mut self,
        vec: ConstId,
        idx: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let Some(i) = self.int(idx) else {
            return Ok(None);
        };
        Ok(self
            .members(vec, m)?
            .and_then(|e| usize::try_from(i).ok().and_then(|i| e.get(i).copied())))
    }

    /// `insertelement vec, elt, idx`, typed `ty`.
    pub fn insert_element(
        &mut self,
        ty: TypeId,
        vec: ConstId,
        elt: ConstId,
        idx: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        self.transient(m, |f, m| f.insert_element_in(ty, vec, elt, idx, m))
    }

    /// `insertelement vec, elt, idx`, typed `ty`.
    fn insert_element_in(
        &mut self,
        ty: TypeId,
        vec: ConstId,
        elt: ConstId,
        idx: ConstId,
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let Some(i) = self.int(idx).and_then(|i| usize::try_from(i).ok()) else {
            return Ok(None);
        };
        let Some(mut elems) = self.members(vec, m)? else {
            return Ok(None);
        };
        let Some(slot) = elems.get_mut(i) else {
            return Ok(None);
        };
        *slot = elt;
        self.mk(ty, Const::Aggregate(elems.into_boxed_slice()), m)
            .map(Some)
    }

    /// `extractvalue agg, indices`.
    pub fn extract_value(
        &mut self,
        agg: ConstId,
        indices: &[u32],
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        self.transient(m, |f, m| f.extract_value_in(agg, indices, m))
    }

    /// `extractvalue agg, indices`.
    fn extract_value_in(
        &mut self,
        agg: ConstId,
        indices: &[u32],
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let mut c = agg;
        for &i in indices {
            let Some(elems) = self.members(c, m)? else {
                return Ok(None);
            };
            let Some(&next) = elems.get(i as usize) else {
                return Ok(None);
            };
            c = next;
        }
        Ok(Some(c))
    }

    /// `insertvalue agg, val, indices`.
    pub fn insert_value(
        &mut self,
        agg: ConstId,
        val: ConstId,
        indices: &[u32],
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        self.transient(m, |f, m| f.insert_value_in(agg, val, indices, m))
    }

    /// `insertvalue agg, val, indices`.
    fn insert_value_in(
        &mut self,
        agg: ConstId,
        val: ConstId,
        indices: &[u32],
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        // Descend, keeping each level's members, then rebuild from the innermost level out.
        let mut path: Vec<(TypeId, Vec<ConstId>, usize)> = Vec::new();
        let mut c = agg;
        for &i in indices {
            let (Some(ty), Some(elems)) = (self.ty(c), self.members(c, m)?) else {
                return Ok(None);
            };
            let Some(&next) = elems.get(i as usize) else {
                return Ok(None);
            };
            path.push((ty, elems, i as usize));
            c = next;
        }
        let mut new = val;
        while let Some((ty, mut elems, i)) = path.pop() {
            if let Some(slot) = elems.get_mut(i) {
                *slot = new;
            }
            new = self.mk(ty, Const::Aggregate(elems.into_boxed_slice()), m)?;
        }
        Ok(Some(new))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_values_are_exact() {
        assert_eq!(half_to_f64(0x3c00), 1.0);
        assert_eq!(half_to_f64(0xc000), -2.0);
        assert_eq!(half_to_f64(0x0001), 2f64.powi(-24));
        assert_eq!(half_to_f64(0x7c00), f64::INFINITY);
        assert!(half_to_f64(0x7e00).is_nan());
        assert_eq!(half_to_f64(0x8000), 0.0);
    }

    #[test]
    fn doubles_round_to_the_nearest_even_normal_half() {
        assert_eq!(round_to_half(1.0), Some(0x3c00));
        assert_eq!(round_to_half(-2.0), Some(0xc000));
        assert_eq!(round_to_half(2f64.powi(-14)), Some(0x0400));
        assert_eq!(round_to_half(65504.0), Some(0x7bff));
        // Ties: 1 + 2^-11 is halfway to the odd neighbour and rounds down; 1 + 3·2^-11 rounds up
        // to the even one; just above a tie rounds up.
        assert_eq!(round_to_half(1.0 + 2f64.powi(-11)), Some(0x3c00));
        assert_eq!(round_to_half(1.0 + 3.0 * 2f64.powi(-11)), Some(0x3c02));
        assert_eq!(
            round_to_half(1.0 + 2f64.powi(-11) + 2f64.powi(-40)),
            Some(0x3c01)
        );
        // A carry into the exponent, and past the largest finite half.
        assert_eq!(round_to_half(2.0 - 2f64.powi(-12)), Some(0x4000));
        assert_eq!(round_to_half(65519.0), Some(0x7bff));
        assert_eq!(round_to_half(65520.0), None);
        assert_eq!(round_to_half(2f64.powi(-15)), None);
    }

    #[test]
    fn integers_round_to_the_nearest_even_float() {
        let f32_of = |neg, mag| f32::from_bits(round_int_to_float(neg, mag, 23, 8) as u32);
        assert_eq!(f32_of(false, 0), 0.0);
        assert_eq!(f32_of(false, 1), 1.0);
        assert_eq!(f32_of(true, 7), -7.0);
        assert_eq!(f32_of(false, 16_777_217), 16_777_216.0);
        assert_eq!(f32_of(false, 16_777_219), 16_777_220.0);
        assert_eq!(f32_of(false, u64::from(u32::MAX)), 4_294_967_296.0);
        for v in [3u64, 1 << 40, (1 << 53) + 1, u64::MAX] {
            assert_eq!(f32_of(false, v), v as f32, "{v}");
            let d = f64::from_bits(round_int_to_float(false, v, 52, 11));
            assert_eq!(d, v as f64, "{v}");
        }
        let half = |mag| round_int_to_float(false, mag, 10, 5);
        assert_eq!(half(1), 0x3c00);
        assert_eq!(half(2049), 0x6800);
        assert_eq!(half(2051), 0x6802);
        assert_eq!(half(65504), 0x7bff);
        assert_eq!(half(65519), 0x7bff);
        assert_eq!(half(65520), 0x7c00);
        assert_eq!(round_int_to_float(true, 2, 10, 5), 0xc000);
    }

    #[test]
    fn aggregate_folds_return_their_temporary_ledger_bytes() {
        let mut m = Meter::new(&crate::budget::Budget::default());
        let mut types = TypeTable::new();
        let layout = DataLayout::default();
        let mut consts = ConstTable::new();
        let i32t = types.intern(Type::Int(32), &mut m).unwrap();
        let v4 = types
            .intern(Type::Vector { elem: i32t, len: 4 }, &mut m)
            .unwrap();
        let int = |consts: &mut ConstTable, m: &mut Meter, v| {
            consts
                .intern(
                    Constant {
                        ty: i32t,
                        value: Const::Int(v),
                    },
                    m,
                )
                .unwrap()
        };
        let lanes: Vec<ConstId> = (0..4).map(|v| int(&mut consts, &mut m, v)).collect();
        let vec = consts
            .intern(
                Constant {
                    ty: v4,
                    value: Const::Aggregate(lanes.into()),
                },
                &mut m,
            )
            .unwrap();
        let zero = consts
            .intern(
                Constant {
                    ty: v4,
                    value: Const::Null,
                },
                &mut m,
            )
            .unwrap();
        let idx = int(&mut consts, &mut m, 2);
        let nine = int(&mut consts, &mut m, 9);
        let mut f = Folder::new((&types, &layout), &mut consts);
        // A fold interns what it builds; run it twice so the second run interns nothing new and
        // must leave the ledger exactly where it found it.
        let fold = |f: &mut Folder<'_>, m: &mut Meter, op: &dyn Fn(&mut Folder<'_>, &mut Meter)| {
            op(f, m);
            let (before, len) = (m.ledger(), f.consts.len());
            op(f, m);
            assert_eq!(f.consts.len(), len);
            assert_eq!(m.ledger(), before);
            assert_eq!(f.held, 0);
        };
        fold(&mut f, &mut m, &|f, m| {
            f.extract_element(vec, idx, m).unwrap().unwrap();
        });
        fold(&mut f, &mut m, &|f, m| {
            f.insert_element(v4, zero, nine, idx, m).unwrap().unwrap();
        });
        fold(&mut f, &mut m, &|f, m| {
            f.shuffle(v4, vec, zero, &[Some(0), Some(5), None, Some(3)], m)
                .unwrap();
        });
        fold(&mut f, &mut m, &|f, m| {
            f.freeze(vec, m).unwrap().unwrap();
        });
    }

    #[test]
    fn sign_extension_and_masks() {
        assert_eq!(sext(0xff, 8), -1);
        assert_eq!(sext(0x7f, 8), 127);
        assert_eq!(sext(1, 1), -1);
        assert_eq!(mask(64), u64::MAX);
        assert_eq!(mask(3), 7);
    }
}

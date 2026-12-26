//! MSL 4.1's packed numbers as integer arithmetic on their lanes.
//!
//! `pack`, `unpack` and `packed_numeric_type::extract` reach AIR as calls of [`PackedNumbers`]
//! intrinsics. [`expand`] makes each such call a call of a function built here, and inlines it:
//!
//! - **unpack**: a number of 4 bits is moved to a byte of its own (the first in a byte's low bits),
//!   and each byte converted by the device's own `air.convert` of its format; an `e2m1` number is
//!   the `e4m3` one of the same value.
//! - **pack**: each number, widened to `float` (exact), is rounded on its bits: its magnitude is a
//!   whole number of the format's units at its exponent, and the bits below them, which its
//!   rounding adds or drops. A result past the format's largest is that largest where the call
//!   saturates (a symmetric saturation's least integer is the largest's negative, an unsigned
//!   format's least 0); an `e5m2` that does not is infinity, but where its rounding is toward
//!   zero from it.
//! - **extract**: the numbers from the one its operand names on.
//!
//! Integer arithmetic answers alike on every device. A pack whose rounding or saturation is no
//! constant is not expanded, and lowering refuses it; so is an extract whose first number is none
//! or no whole number of extracts in, whose pipeline Metal refuses.

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, Elem, NumberFormat, PackedNumbers, PackedNumbersOp, Sign};
use crate::ir::{
    ArgIdx, BinOp, Body, Call, CastOp, Const, FuncId, InstKind, IntPredicate, ModuleParts, Type,
    TypeId, Value,
};

use super::inline;
use super::out::Out;
use super::pieces::literal;
use super::rewrite::invariant;

/// A pack's `rounding_mode`, by MSL's numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Round {
    /// `to_nearest_even`.
    Even,
    /// `toward_zero`.
    Zero,
    /// `toward_pos_inf`.
    Up,
    /// `toward_neg_inf`.
    Down,
    /// `to_nearest_away`.
    Away,
}

/// A pack's `saturation_mode`, by MSL's numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Saturate {
    /// `none`.
    No,
    /// `saturate`.
    Yes,
    /// `symmetric_saturate`.
    Symmetric,
}

/// The rounding and saturation `call` gives a pack as constants.
fn modes(parts: &ModuleParts, call: &Call) -> Option<(Round, Saturate)> {
    let word = |i: usize| literal(parts, *call.args.get(i)?);
    let round = match word(1)? {
        0 => Round::Even,
        1 => Round::Zero,
        2 => Round::Up,
        3 => Round::Down,
        4 => Round::Away,
        _ => return None,
    };
    let saturate = match word(2)? {
        0 => Saturate::No,
        1 => Saturate::Yes,
        2 => Saturate::Symmetric,
        _ => return None,
    };
    Some((round, saturate))
}

/// Make each call of a packed numbers' function of the entry `func`'s inlined `body` a call of a
/// function built for it, and inline the result.
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    func: FuncId,
    m: &mut Meter,
) -> Result<Body, Error> {
    // One function for each declaration, and each rounding and saturation of a pack.
    let key = |parts: &ModuleParts, _: &Body, kind: &InstKind| match kind.air_call()? {
        (decl, AirIntrinsic::PackedNumbers(p), call) => match p.op {
            PackedNumbersOp::Pack(_) => {
                Some((p, modes(parts, call), decl)).filter(|(_, modes, _)| modes.is_some())
            }
            PackedNumbersOp::Extract(_) => {
                let first = literal(parts, *call.args.get(1)?)?;
                (first % u64::from(p.count) == 0).then_some((p, None, decl))
            }
            _ => Some((p, None, decl)),
        },
        _ => None,
    };
    let build = |parts: &mut ModuleParts, key, _: &Call, m: &mut Meter| function(parts, key, m);
    inline::inline_built(body, parts, func, key, build, m)
}

/// Lane-wise integer arithmetic on vectors of `lanes` lanes.
struct Lanes<'o, 'p> {
    out: &'o mut Out<'p>,
    lanes: u32,
}

impl Lanes<'_, '_> {
    /// The vector type of `elem`.
    fn ty(&mut self, elem: Type, m: &mut Meter) -> Result<TypeId, Error> {
        let elem = self.out.ty(elem, m)?;
        let len = self.lanes;
        self.out.ty(Type::Vector { elem, len }, m)
    }

    /// `k` of `bits` bits in every lane.
    fn k(&mut self, bits: u8, k: u32, m: &mut Meter) -> Result<Value, Error> {
        let ty = self.ty(Type::Int(bits), m)?;
        let Value::Const(lane) = self.out.int(bits, u64::from(k), m)? else {
            return Err(invariant("a constant is not one"));
        };
        let lanes = vec![lane; self.lanes as usize].into_boxed_slice();
        self.out.constant(ty, Const::Aggregate(lanes), m)
    }

    /// `a op b` on lanes of `bits` bits.
    fn op(
        &mut self,
        bits: u8,
        op: BinOp,
        (a, b): (Value, Value),
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let ty = self.ty(Type::Int(bits), m)?;
        self.out.bin(ty, op, a, b, m)
    }

    /// `a op k` on lanes of `bits` bits.
    fn by(&mut self, bits: u8, op: BinOp, a: Value, k: u32, m: &mut Meter) -> Result<Value, Error> {
        let k = self.k(bits, k, m)?;
        self.op(bits, op, (a, k), m)
    }

    /// `a pred k ? t : f` on lanes of `bits` bits, `t` and `f` of 32 or 8 with them.
    fn pick(
        &mut self,
        bits: u8,
        (a, pred, k): (Value, IntPredicate, u32),
        (t, f): (Value, Value),
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let k = self.k(bits, k, m)?;
        let flag = self.ty(Type::Int(1), m)?;
        let c = self.out.push(flag, InstKind::icmp(pred, a, k), m)?;
        let ty = self.ty(Type::Int(bits), m)?;
        self.out.select(ty, c, t, f, m)
    }

    /// `a` where it is at most `k`, else `k`, on lanes of 32 bits.
    fn at_most(&mut self, a: Value, k: u32, m: &mut Meter) -> Result<Value, Error> {
        let top = self.k(32, k, m)?;
        self.pick(32, (a, IntPredicate::Ult, k), (a, top), m)
    }

    /// The lanes of `a` and then `b` that `mask` names, as many as these lanes.
    fn shuffle(
        &mut self,
        (a, b): (Value, Value),
        mask: impl Iterator<Item = u32>,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let ty = self.ty(Type::Int(8), m)?;
        let mask = mask.map(Some).collect();
        self.out.push(ty, InstKind::ShuffleVector { a, b, mask }, m)
    }
}

/// The function of `p` declared by `decl`, whose parameters are the call's operands.
fn function(
    parts: &mut ModuleParts,
    (p, modes, decl): (PackedNumbers, Option<(Round, Saturate)>, FuncId),
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let (_, ty, _, params) = inline::declared(parts, decl)?;
    let (first, second) = (Value::Arg(ArgIdx::new(0)), Value::Arg(ArgIdx::new(1)));
    let mut out = Out::new(parts);
    out.blocks.open(None)?;
    let result = match (p.op, modes) {
        (PackedNumbersOp::Unpack(to), _) => unpack(&mut out, p, to, first, m)?,
        (PackedNumbersOp::Extract(_), _) => extract(&mut out, p, (first, second), m)?,
        (PackedNumbersOp::Pack(from), Some(modes)) => pack(&mut out, p, (from, first), modes, m)?,
        (PackedNumbersOp::Pack(_), None) => return Err(invariant("a pack without its modes")),
    };
    out.ret(Some(result), m)?;
    out.define("packed_numbers", (ty, params.len()), m)
}

/// The IR type of the numbers' element `e`, and its name in an intrinsic's.
fn element(e: Elem) -> Result<(Type, &'static str), Error> {
    Ok(match e {
        Elem::F32 => (Type::Float, "f32"),
        Elem::F16 => (Type::Half, "f16"),
        Elem::BF16 => (Type::BFloat, "bf16"),
        _ => return Err(invariant("a packed number's element")),
    })
}

/// The numbers of `bytes`, of element `to`.
fn unpack(
    out: &mut Out<'_>,
    p: PackedNumbers,
    to: Elem,
    bytes: Value,
    m: &mut Meter,
) -> Result<Value, Error> {
    let n = p.count;
    let x = match p.format.bits() {
        8 => bytes,
        _ => {
            let mut half = Lanes { out, lanes: n / 2 };
            let low = half.by(8, BinOp::And, bytes, 15, m)?;
            let high = half.by(8, BinOp::LShr, bytes, 4, m)?;
            let mut all = Lanes { out, lanes: n };
            let in_turn = (0..n).map(|i| i / 2 + i % 2 * (n / 2));
            all.shuffle((low, high), in_turn, m)?
        }
    };
    let mut v = Lanes { out, lanes: n };
    let (x, from) = match p.format {
        NumberFormat::E4M3 => (x, "f.v{}f8e4m3fn"),
        NumberFormat::E5M2 => (x, "f.v{}f8e5m2"),
        NumberFormat::Int8(Sign::Signed) => (x, "s.v{}i8"),
        NumberFormat::Int8(Sign::Unsigned) | NumberFormat::Int4(Sign::Unsigned) => (x, "u.v{}i8"),
        NumberFormat::Int4(Sign::Signed) => {
            let x = v.by(8, BinOp::Shl, x, 4, m)?;
            (v.by(8, BinOp::AShr, x, 4, m)?, "s.v{}i8")
        }
        // 0, 0.5, then 1, 1.5, 2, 3, 4 and 6: the `e4m3` numbers 0x00, 0x30, then each 4 more
        // from 0x38 on; and the sign.
        NumberFormat::E2M1 => {
            let code = v.by(8, BinOp::And, x, 7, m)?;
            let small = v.by(8, BinOp::Mul, code, 0x30, m)?;
            let large = v.by(8, BinOp::Shl, code, 2, m)?;
            let large = v.by(8, BinOp::Add, large, 0x30, m)?;
            let code = v.pick(8, (code, IntPredicate::Ult, 2), (small, large), m)?;
            let sign = v.by(8, BinOp::Shl, x, 4, m)?;
            let sign = v.by(8, BinOp::And, sign, 0x80, m)?;
            (v.op(8, BinOp::Or, (code, sign), m)?, "f.v{}f8e4m3fn")
        }
    };
    let bytes_ty = v.ty(Type::Int(8), m)?;
    let (to, token) = element(to)?;
    let to = v.ty(to, m)?;
    let from = from.replace("{}", &n.to_string());
    let name = format!("air.convert.f.v{n}{token}.{from}");
    out.intrinsic(&name, to, &[bytes_ty], &[x], m)
}

/// `bytes`, one number of the format's bits in each, as the packed bytes.
fn packed(
    out: &mut Out<'_>,
    p: PackedNumbers,
    bytes: Value,
    m: &mut Meter,
) -> Result<Value, Error> {
    if p.format.bits() == 8 {
        return Ok(bytes);
    }
    let n = p.count / 2;
    let mut v = Lanes { out, lanes: n };
    let low = v.shuffle((bytes, bytes), (0..n).map(|i| 2 * i), m)?;
    let low = v.by(8, BinOp::And, low, 15, m)?;
    let high = v.shuffle((bytes, bytes), (0..n).map(|i| 2 * i + 1), m)?;
    let high = v.by(8, BinOp::Shl, high, 4, m)?;
    v.op(8, BinOp::Or, (low, high), m)
}

/// The numbers `x` of element `from`, packed.
fn pack(
    out: &mut Out<'_>,
    p: PackedNumbers,
    (from, x): (Elem, Value),
    (round, saturate): (Round, Saturate),
    m: &mut Meter,
) -> Result<Value, Error> {
    use BinOp as B;
    use IntPredicate as P;
    let mut v = Lanes {
        out,
        lanes: p.count,
    };
    let (float, word) = (v.ty(Type::Float, m)?, v.ty(Type::Int(32), m)?);
    let x = match from {
        Elem::F32 => x,
        _ => v.out.cast(CastOp::FPExt, x, float, m)?,
    };
    let bits = v.out.cast(CastOp::Bitcast, x, word, m)?;
    let size = v.by(32, B::And, bits, 0x7fff_ffff, m)?;
    let negative = v.by(32, B::LShr, bits, 31, m)?;
    // The magnitude is `units` of `2^-by` of the format's: `units` holds a `float`'s 24
    // significant bits, or with a format's exponent above them.
    let mantissa = v.by(32, B::And, size, 0x007f_ffff, m)?;
    let one = v.by(32, B::Or, mantissa, 0x0080_0000, m)?;
    let whole = v.pick(32, (size, P::Ult, 0x0080_0000), (mantissa, one), m)?;
    let (units, by) = match layout(p.format) {
        // A small float: at an exponent it has, its own fields; below them, its smallest units.
        Some((bias, fraction)) => {
            let rebias = (127 - bias) << 23;
            let fields = v.by(32, B::Sub, size, rebias, m)?;
            let least = rebias + (1 << 23);
            let units = v.pick(32, (size, P::Ult, least), (whole, fields), m)?;
            let exponent = v.by(32, B::LShr, size, 23, m)?;
            let unit = v.k(32, 23 - fraction + 128 - bias, m)?;
            let below = v.op(32, B::Sub, (unit, exponent), m)?;
            let below = v.at_most(below, 25, m)?;
            let at = v.k(32, 23 - fraction, m)?;
            (units, v.pick(32, (size, P::Ult, least), (below, at), m)?)
        }
        // An integer: units of one. Past 1024 every number is past the format's largest.
        None => {
            let large = v.k(32, 0x0080_0000, m)?;
            let units = v.pick(32, (size, P::Ult, 0x4480_0000), (whole, large), m)?;
            let size = v.at_most(size, 0x4480_0000, m)?;
            let exponent = v.by(32, B::LShr, size, 23, m)?;
            let unit = v.k(32, 150, m)?;
            let by = v.op(32, B::Sub, (unit, exponent), m)?;
            (units, v.at_most(by, 25, m)?)
        }
    };
    // What the rounding adds to the bits it drops: half a unit, less one where the unit is even,
    // or all of a unit but one.
    let k1 = v.k(32, 1, m)?;
    let k0 = v.k(32, 0, m)?;
    let unit = v.op(32, B::Shl, (k1, by), m)?;
    let half = v.by(32, B::LShr, unit, 1, m)?;
    let most = v.by(32, B::Sub, unit, 1, m)?;
    let add = match round {
        Round::Zero => k0,
        Round::Away => half,
        Round::Even => {
            let odd = v.op(32, B::LShr, (units, by), m)?;
            let odd = v.by(32, B::And, odd, 1, m)?;
            let less = v.by(32, B::Sub, half, 1, m)?;
            v.op(32, B::Add, (less, odd), m)?
        }
        Round::Up => v.pick(32, (negative, P::Eq, 0), (most, k0), m)?,
        Round::Down => v.pick(32, (negative, P::Eq, 0), (k0, most), m)?,
    };
    let code = v.op(32, B::Add, (units, add), m)?;
    let code = v.op(32, B::LShr, (code, by), m)?;
    let code = match p.format {
        NumberFormat::Int8(sign) | NumberFormat::Int4(sign) => {
            let bits = p.format.bits();
            match sign {
                Sign::Unsigned => {
                    let code = v.at_most(code, (1 << bits) - 1, m)?;
                    v.pick(32, (negative, P::Eq, 0), (code, k0), m)?
                }
                Sign::Signed => {
                    let largest = (1 << (bits - 1)) - 1;
                    let above = v.at_most(code, largest, m)?;
                    let least = largest + u32::from(saturate != Saturate::Symmetric);
                    let below = v.at_most(code, least, m)?;
                    let below = v.op(32, B::Sub, (k0, below), m)?;
                    v.pick(32, (negative, P::Eq, 0), (above, below), m)?
                }
            }
        }
        NumberFormat::E4M3 | NumberFormat::E5M2 | NumberFormat::E2M1 => {
            let (largest, nan) = match p.format {
                NumberFormat::E4M3 => (0x7e, 0x7f),
                NumberFormat::E5M2 => (0x7b, 0x7e),
                _ => (0x07, 0x07),
            };
            let capped = v.at_most(code, largest, m)?;
            let code = if saturate == Saturate::No {
                let infinity = v.k(32, 0x7c, m)?;
                let past = match round {
                    Round::Even | Round::Away => infinity,
                    Round::Zero => capped,
                    Round::Up => v.pick(32, (negative, P::Eq, 0), (infinity, capped), m)?,
                    Round::Down => v.pick(32, (negative, P::Eq, 0), (capped, infinity), m)?,
                };
                let code = v.pick(32, (code, P::Ugt, largest), (past, code), m)?;
                v.pick(32, (size, P::Eq, 0x7f80_0000), (infinity, code), m)?
            } else {
                capped
            };
            let sign = v.by(32, B::Shl, negative, p.format.bits() - 1, m)?;
            let code = v.op(32, B::Or, (code, sign), m)?;
            // Metal's NaN has no sign, whatever the number's.
            let nan = v.k(32, nan, m)?;
            v.pick(32, (size, P::Ugt, 0x7f80_0000), (nan, code), m)?
        }
    };
    let bytes = v.ty(Type::Int(8), m)?;
    let code = v.out.cast(CastOp::Trunc, code, bytes, m)?;
    packed(out, p, code, m)
}

/// The exponent bias and the mantissa bits of a small float, `None` for an integer format.
fn layout(format: NumberFormat) -> Option<(u32, u32)> {
    match format {
        NumberFormat::E4M3 => Some((7, 3)),
        NumberFormat::E5M2 => Some((15, 2)),
        NumberFormat::E2M1 => Some((1, 1)),
        NumberFormat::Int4(_) | NumberFormat::Int8(_) => None,
    }
}

/// The packed bytes of the `p.count` numbers of the longer packed `bytes` from number `first` (an
/// `i16`) on.
fn extract(
    out: &mut Out<'_>,
    p: PackedNumbers,
    (bytes, first): (Value, Value),
    m: &mut Meter,
) -> Result<Value, Error> {
    let (i8t, i32t) = (out.int_ty(8, m)?, out.int_ty(32, m)?);
    let first = out.cast(CastOp::ZExt, first, i32t, m)?;
    let ty = Lanes {
        out,
        lanes: p.count,
    }
    .ty(Type::Int(8), m)?;
    let mut lanes = out.constant(ty, Const::Undef, m)?;
    for i in 0..p.count {
        let from = out.i32k(BinOp::Add, first, i, m)?;
        let byte = match p.format.bits() {
            8 => from,
            _ => out.i32k(BinOp::LShr, from, 1, m)?,
        };
        let read = InstKind::ExtractElement {
            vec: bytes,
            idx: byte,
        };
        let mut elt = out.push(i8t, read, m)?;
        if p.format.bits() == 4 {
            let by = out.i32k(BinOp::And, from, 1, m)?;
            let by = out.i32k(BinOp::Shl, by, 2, m)?;
            let by = out.cast(CastOp::Trunc, by, i8t, m)?;
            elt = out.bin(i8t, BinOp::LShr, elt, by, m)?;
        }
        let idx = out.k32(i, m)?;
        let put = InstKind::InsertElement {
            vec: lanes,
            elt,
            idx,
        };
        lanes = out.push(ty, put, m)?;
    }
    packed(out, p, lanes, m)
}

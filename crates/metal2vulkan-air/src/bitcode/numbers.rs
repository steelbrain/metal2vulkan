//! Constant expressions of numbers, worked out as they are decoded.
//!
//! Metal's compiler leaves a function built without optimization the constant expressions LLVM does
//! not fold without knowing the machine: `as_type<uint>(uchar4(1, 2, 3, 4)) + 7` is
//! `add (bitcast (<4 x i8> <i8 1, i8 2, i8 3, i8 4> to i32), 7)`. A number read as another type keeps
//! its bits, lane 0 of a vector in the lowest, as in memory. What is worked out is a cast between
//! integers or one that keeps the bits, an integer operation, a comparison of integers, and a lane or
//! a choice of lanes of a vector; a part that is undefined counts as zero, one of the values it may
//! have. Every other expression, and one with an operand that is no number (an object's address), is
//! left to its reader.

use super::constants::mask;
use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{
    BinOp, CastOp, Const, ConstId, ConstTable, Constant, IntPredicate, Type, TypeId, TypeTable,
};

/// The most lanes of a vector worked on.
const LANES: usize = 64;

/// A number, or a vector of them.
struct Numbers {
    ty: Lanes,
    /// Each lane's bits.
    of: Vec<u64>,
}

/// A type of numbers: that of each lane, its bits, whether it is a float, and the lanes, `None` for
/// a scalar.
#[derive(Clone, Copy)]
struct Lanes {
    elem: TypeId,
    bits: u32,
    float: bool,
    count: Option<u32>,
}

impl Lanes {
    fn of(types: &TypeTable, ty: TypeId) -> Option<Self> {
        let (elem, count) = (types.scalar(ty), types.lanes(ty));
        let (bits, float) = match types.get(elem)? {
            Type::Int(w) => (u32::from(*w), false),
            t => (t.float_bits()?, true),
        };
        let held = usize::try_from(count.unwrap_or(1)).is_ok_and(|n| (1..=LANES).contains(&n));
        let lanes = Self {
            elem,
            bits,
            float,
            count,
        };
        (held && (1..=64).contains(&bits)).then_some(lanes)
    }

    fn len(self) -> u32 {
        self.count.unwrap_or(1)
    }
}

/// The two's complement value of the low `bits` of `v`.
fn signed(v: u64, bits: u32) -> i64 {
    let up = 64 - bits;
    ((v << up) as i64) >> up
}

/// What expressions are worked out from.
pub(super) struct Worked<'t> {
    pub types: &'t TypeTable,
    pub consts: &'t mut ConstTable,
}

impl Worked<'_> {
    /// The numbers constant `c` is; `None` where one of its parts is no number.
    fn read(&self, c: ConstId) -> Option<Numbers> {
        let k = self.consts.get(c)?;
        let ty = Lanes::of(self.types, k.ty)?;
        let lane = |value: &Const| match value {
            Const::Int(v) | Const::Float(v) => Some(*v & mask(ty.bits)),
            Const::Null | Const::Undef | Const::Poison => Some(0),
            _ => None,
        };
        let of = match &k.value {
            Const::Aggregate(all) if ty.count.is_some() => (all.iter())
                .map(|&c| lane(&self.consts.get(c)?.value))
                .collect::<Option<Vec<_>>>()?,
            value => vec![lane(value)?; usize::try_from(ty.len()).ok()?],
        };
        Some(Numbers { ty, of })
    }

    /// The constant of type `ty` with `lanes`.
    fn made(
        &mut self,
        ty: TypeId,
        lanes: &[u64],
        m: &mut Meter,
    ) -> Result<Option<Constant>, Error> {
        let Some(of) = Lanes::of(self.types, ty) else {
            return Ok(None);
        };
        if u32::try_from(lanes.len()) != Ok(of.len()) {
            return Ok(None);
        }
        let number = |v: u64| match of.float {
            true => Const::Float(v & mask(of.bits)),
            false => Const::Int(v & mask(of.bits)),
        };
        let value = match (of.count, lanes.first()) {
            (None, Some(&v)) => number(v),
            // LLVM's own spelling of a vector of zeros.
            (Some(_), _) if lanes.iter().all(|&v| v == 0) => Const::Null,
            _ => {
                let mut all = Vec::new();
                m.reserve_exact(&mut all, lanes.len())?;
                for &v in lanes {
                    let lane = Constant {
                        ty: of.elem,
                        value: number(v),
                    };
                    all.push(self.consts.intern(lane, m)?);
                }
                Const::Aggregate(all.into())
            }
        };
        Ok(Some(Constant { ty, value }))
    }

    /// `op v to ty`.
    pub fn cast(
        &mut self,
        op: CastOp,
        v: ConstId,
        ty: TypeId,
        m: &mut Meter,
    ) -> Result<Option<Constant>, Error> {
        let (Some(v), Some(to)) = (self.read(v), Lanes::of(self.types, ty)) else {
            return Ok(None);
        };
        let integers = !v.ty.float && !to.float;
        let lanes = match op {
            CastOp::Trunc | CastOp::ZExt if integers => v.of,
            CastOp::SExt if integers => {
                (v.of.iter().map(|&x| signed(x, v.ty.bits) as u64)).collect()
            }
            CastOp::Bitcast if v.ty.bits * v.ty.len() == to.bits * to.len() => {
                m.tick(to.bits * to.len())?;
                let mut lanes = vec![0; usize::try_from(to.len()).unwrap_or(0)];
                let bits = (v.of.iter()).flat_map(|x| (0..v.ty.bits).map(move |b| (x >> b) & 1));
                for (at, bit) in bits.enumerate() {
                    let wide = usize::try_from(to.bits).unwrap_or(1);
                    if let Some(lane) = lanes.get_mut(at / wide) {
                        *lane |= bit << (at % wide);
                    }
                }
                lanes
            }
            _ => return Ok(None),
        };
        self.made(ty, &lanes, m)
    }

    /// `a op b`, of type `ty`.
    pub fn binop(
        &mut self,
        op: BinOp,
        ty: TypeId,
        (a, b): (ConstId, ConstId),
        m: &mut Meter,
    ) -> Result<Option<Constant>, Error> {
        let (Some(a), Some(b)) = (self.read(a), self.read(b)) else {
            return Ok(None);
        };
        let bits = a.ty.bits;
        if a.ty.float || b.ty.float || b.ty.bits != bits {
            return Ok(None);
        }
        let lane = |(&x, &y): (&u64, &u64)| {
            let within = y < u64::from(bits);
            let (sx, sy) = (signed(x, bits), signed(y, bits));
            // The one signed quotient past its type, which LLVM gives no value.
            let past = sx == signed(1 << (bits - 1), bits) && sy == -1;
            Some(match op {
                BinOp::Add => x.wrapping_add(y),
                BinOp::Sub => x.wrapping_sub(y),
                BinOp::Mul => x.wrapping_mul(y),
                BinOp::And => x & y,
                BinOp::Or => x | y,
                BinOp::Xor => x ^ y,
                BinOp::Shl if within => x << y,
                BinOp::LShr if within => x >> y,
                BinOp::AShr if within => (sx >> y) as u64,
                BinOp::UDiv => x.checked_div(y)?,
                BinOp::URem => x.checked_rem(y)?,
                BinOp::SDiv if !past => sx.checked_div(sy)? as u64,
                BinOp::SRem if !past => sx.checked_rem(sy)? as u64,
                _ => return None,
            })
        };
        match (a.of.iter().zip(&b.of))
            .map(lane)
            .collect::<Option<Vec<_>>>()
        {
            Some(lanes) => self.made(ty, &lanes, m),
            None => Ok(None),
        }
    }

    /// `icmp pred a, b`, of type `ty`.
    pub fn compare(
        &mut self,
        pred: IntPredicate,
        ty: TypeId,
        (a, b): (ConstId, ConstId),
        m: &mut Meter,
    ) -> Result<Option<Constant>, Error> {
        let (Some(a), Some(b)) = (self.read(a), self.read(b)) else {
            return Ok(None);
        };
        if a.ty.float || b.ty.float || a.ty.bits != b.ty.bits {
            return Ok(None);
        }
        let lane = |(&x, &y): (&u64, &u64)| {
            let (sx, sy) = (signed(x, a.ty.bits), signed(y, a.ty.bits));
            u64::from(match pred {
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
            })
        };
        let lanes: Vec<_> = a.of.iter().zip(&b.of).map(lane).collect();
        self.made(ty, &lanes, m)
    }

    /// Lane `at` of `v`, of type `ty`.
    pub fn extract(
        &mut self,
        ty: TypeId,
        (v, at): (ConstId, ConstId),
        m: &mut Meter,
    ) -> Result<Option<Constant>, Error> {
        let (Some(v), Some(at)) = (self.read(v), self.index(at)) else {
            return Ok(None);
        };
        match v.of.get(at) {
            Some(&lane) => self.made(ty, &[lane], m),
            None => Ok(None),
        }
    }

    /// `v`, of type `ty`, with `lane` at `at`.
    pub fn insert(
        &mut self,
        ty: TypeId,
        (v, lane, at): (ConstId, ConstId, ConstId),
        m: &mut Meter,
    ) -> Result<Option<Constant>, Error> {
        let (Some(mut v), Some(lane), Some(at)) = (self.read(v), self.read(lane), self.index(at))
        else {
            return Ok(None);
        };
        match (v.of.get_mut(at), lane.of.as_slice()) {
            (Some(held), &[lane]) => *held = lane,
            _ => return Ok(None),
        }
        self.made(ty, &v.of, m)
    }

    /// The lanes of `a` and then `b` that `which` picks, of type `ty`.
    pub fn shuffle(
        &mut self,
        ty: TypeId,
        (a, b, which): (ConstId, ConstId, ConstId),
        m: &mut Meter,
    ) -> Result<Option<Constant>, Error> {
        let (Some(mut lanes), Some(b), Some(which)) =
            (self.read(a), self.read(b), self.read(which))
        else {
            return Ok(None);
        };
        lanes.of.extend(b.of);
        let picked = (which.of.iter())
            .map(|&k| lanes.of.get(usize::try_from(k).ok()?).copied())
            .collect::<Option<Vec<_>>>();
        match picked {
            Some(picked) => self.made(ty, &picked, m),
            None => Ok(None),
        }
    }

    /// The integer `c`, a vector's index; an undefined one is none.
    fn index(&self, c: ConstId) -> Option<usize> {
        match self.consts.get(c)?.value {
            Const::Int(at) => usize::try_from(at).ok(),
            _ => None,
        }
    }
}

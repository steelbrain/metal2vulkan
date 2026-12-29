//! An upper bound of an integer, read from the IR.
//!
//! **What bounds a value** ([`value`]). A constant is its own bound, and a parameter's is what the
//! reader knows of it ([`Read::parameter`]). A mask, a remainder, a quotient, a shift, a sum, a
//! product, a minimum, a maximum, a clamp, a choice and a cast are bounded by their operands' bounds.
//! A loop's counter that starts at a bounded value and steps up by a constant is bounded by the test
//! its back edge passes. Where a value is read, the tests the program passed to get there bound it
//! too, and bound a difference it knows not to go below 0 ([`operand`]). Any other integer of at most
//! 32 bits is below two to its width.
//!
//! **What it never uses.** No bound comes from what the program promises and a run can break: not
//! `inbounds`, `nuw`, `nsw` or `!range`, nor a division by a value that may be zero. A sum or a
//! product whose bound passes its type wraps, and is bounded by its type alone. So a bound holds
//! in every run of every program, one Metal leaves undefined included.
//!
//! **Numbers.** A bound is what the reader counts in ([`Numbers`]): a plain number ([`Plain`]), or a
//! word that is fixed when a pipeline is made.
//!
//! Each value is read once per function; a walk is at most [`DEPTH`] definitions deep, past which
//! a value is bounded by its type.

use std::collections::BTreeMap;
use std::convert::Infallible;

use super::{
    BinOp, BlockId, Body, Callee, CastOp, Const, ConstTable, Inst, InstId, InstKind, IntPredicate,
    Type, TypeId, TypeTable, Value,
};
use crate::intrinsics::{AirIntrinsic, LlvmIntOp, LlvmIntrinsic, Math, MathFn, Sign};

mod guard;
#[cfg(test)]
mod tests;

pub use guard::Guards;

/// The most definitions one walk holds open.
pub const DEPTH: u32 = 64;

/// What bounds are counted in.
pub trait Numbers: Sized {
    /// A bound: the most a value is, in every run.
    type Most: Copy;
    /// Why a bound could not be made.
    type Error;

    /// The bound `v`; `None` past a `u32`.
    fn plain(v: u64) -> Option<Self::Most>;
    /// The most `e` is, whatever fixes it: a `u32`'s value.
    fn cap(e: Self::Most) -> u64;
    /// The number `e` is, where nothing fixes it later.
    fn fixed(e: Self::Most) -> Option<u64>;
    /// The bound of a value below one `e` bounds.
    fn below(e: Self::Most) -> Option<Self::Most>;
    /// The bound of a sum; `None` past a `u32`.
    fn add(&mut self, a: Self::Most, b: Self::Most) -> Bound<Self>;
    /// The bound of a product; `None` past a `u32`.
    fn mul(&mut self, a: Self::Most, b: Self::Most) -> Bound<Self>;
    /// The bound of a quotient by the constant `d`; `None` for 0.
    fn div(&mut self, a: Self::Most, d: u64) -> Bound<Self>;
    /// The greater of two bounds.
    fn max(&mut self, a: Self::Most, b: Self::Most) -> Result<Self::Most, Self::Error>;
    /// The lesser of two bounds.
    fn min(&mut self, a: Self::Most, b: Self::Most) -> Result<Self::Most, Self::Error>;
}

/// The bound of a value, where the IR says one.
pub type Bound<N> = Result<Option<<N as Numbers>::Most>, <N as Numbers>::Error>;

/// Plain numbers.
#[derive(Clone, Copy, Debug)]
pub struct Plain;

impl Numbers for Plain {
    type Most = u64;
    type Error = Infallible;

    fn plain(v: u64) -> Option<u64> {
        (v <= u64::from(u32::MAX)).then_some(v)
    }

    fn cap(e: u64) -> u64 {
        e
    }

    fn fixed(e: u64) -> Option<u64> {
        Some(e)
    }

    fn below(e: u64) -> Option<u64> {
        Some(e.saturating_sub(1))
    }

    fn add(&mut self, a: u64, b: u64) -> Bound<Self> {
        Ok(a.checked_add(b).and_then(Self::plain))
    }

    fn mul(&mut self, a: u64, b: u64) -> Bound<Self> {
        Ok(a.checked_mul(b).and_then(Self::plain))
    }

    fn div(&mut self, a: u64, d: u64) -> Bound<Self> {
        Ok(a.checked_div(d))
    }

    fn max(&mut self, a: u64, b: u64) -> Result<u64, Infallible> {
        Ok(a.max(b))
    }

    fn min(&mut self, a: u64, b: u64) -> Result<u64, Infallible> {
        Ok(a.min(b))
    }
}

/// The function a walk reads.
pub trait Code<'a> {
    /// Its module's types.
    fn types(&self) -> &'a TypeTable;
    /// Its module's constants.
    fn consts(&self) -> &'a ConstTable;
    /// Its body.
    fn body(&self) -> &'a Body;
    /// The tests on the way to its blocks, once read.
    fn guards(&self) -> &Option<Guards>;
    /// [`Code::guards`], to be read into.
    fn guards_mut(&mut self) -> &mut Option<Guards>;
}

/// Where a walk of bounds reads, and what it has read.
pub trait Read<'a, N: Numbers>: Code<'a> {
    /// The bounds read so far.
    fn seen(&self) -> &Seen<N::Most>;
    /// [`Read::seen`], to be read into.
    fn seen_mut(&mut self) -> &mut Seen<N::Most>;
    /// The bound of lane `lane` of integer parameter `param`.
    fn parameter(&self, n: &mut N, param: u32, lane: u32) -> Bound<N>;
}

/// The bounds the walks of one function have read, by instruction and lane.
#[derive(Debug)]
pub struct Seen<M> {
    bounds: BTreeMap<(InstId, u32), Option<M>>,
}

impl<M> Default for Seen<M> {
    fn default() -> Self {
        Seen {
            bounds: BTreeMap::new(),
        }
    }
}

impl<M: Copy> Seen<M> {
    /// What was read of lane `lane` of `i`, with whether it bounds it.
    pub fn get(&self, i: InstId, lane: u32) -> Option<Option<M>> {
        self.bounds.get(&(i, lane)).copied()
    }

    /// Keep `e` as the bound of lane `lane` of `i`.
    pub fn keep(&mut self, i: InstId, lane: u32, e: Option<M>) {
        self.bounds.insert((i, lane), e);
    }
}

/// The bounds of a function's integers as plain numbers, with nothing known of its parameters.
#[derive(Debug)]
pub struct Bounds<'a> {
    types: &'a TypeTable,
    consts: &'a ConstTable,
    body: &'a Body,
    seen: Seen<u64>,
    guards: Option<Guards>,
}

impl<'a> Bounds<'a> {
    /// The bounds of the function of body `body`, in the module of these types and constants.
    pub fn new(types: &'a TypeTable, consts: &'a ConstTable, body: &'a Body) -> Self {
        Bounds {
            types,
            consts,
            body,
            seen: Seen::default(),
            guards: None,
        }
    }

    /// The most integer `v` is where instruction `at` reads it, in every run: `None` where nothing
    /// says, or it may be negative read with the sign of its type.
    pub fn most(&mut self, v: Value, at: InstId) -> Option<u64> {
        let bits = operand_ty(self, v).and_then(|ty| int_bits(self, ty))?;
        let Ok(most) = operand(self, &mut Plain, v, 0, at, 0);
        most.filter(|e| positive::<Plain>(*e, bits))
    }

    /// Whether index `v`, which instruction `at` reads with the sign of its type, is one of an
    /// array's `len` elements in every run.
    pub fn below(&mut self, v: Value, at: InstId, len: u64) -> bool {
        self.most(v, at).is_some_and(|e| e < len)
    }
}

impl<'a> Code<'a> for Bounds<'a> {
    fn types(&self) -> &'a TypeTable {
        self.types
    }

    fn consts(&self) -> &'a ConstTable {
        self.consts
    }

    fn body(&self) -> &'a Body {
        self.body
    }

    fn guards(&self) -> &Option<Guards> {
        &self.guards
    }

    fn guards_mut(&mut self) -> &mut Option<Guards> {
        &mut self.guards
    }
}

impl<'a> Read<'a, Plain> for Bounds<'a> {
    fn seen(&self) -> &Seen<u64> {
        &self.seen
    }

    fn seen_mut(&mut self) -> &mut Seen<u64> {
        &mut self.seen
    }

    fn parameter(&self, _: &mut Plain, _: u32, _: u32) -> Bound<Plain> {
        Ok(None)
    }
}

/// The lesser of two bounds, each of which holds alone.
fn both<N: Numbers>(n: &mut N, a: Option<N::Most>, b: Option<N::Most>) -> Bound<N> {
    match (a, b) {
        (Some(a), Some(b)) => n.min(a, b).map(Some),
        (a, b) => Ok(a.or(b)),
    }
}

/// The most an integer of `bits` bits is, where a `u32` holds it.
pub fn width_max<N: Numbers>(bits: u32) -> Option<N::Most> {
    match bits {
        1..=32 => N::plain((1u64 << bits) - 1),
        _ => None,
    }
}

/// The width of integer type `ty`, or of its lanes.
fn int_bits<'a, R: Code<'a>>(cx: &R, ty: TypeId) -> Option<u32> {
    let types = cx.types();
    let scalar = match types.get(ty)? {
        Type::Vector { elem, .. } => types.get(*elem)?,
        t => t,
    };
    match scalar {
        Type::Int(bits) => Some(u32::from(*bits)).filter(|b| (1..=64).contains(b)),
        _ => None,
    }
}

/// The greater of two bounds: one of them holds.
pub fn either<N: Numbers>(n: &mut N, a: Option<N::Most>, b: Option<N::Most>) -> Bound<N> {
    match (a, b) {
        (Some(a), Some(b)) => n.max(a, b).map(Some),
        _ => Ok(None),
    }
}

/// The bound of lane `lane` of integer `v` (a scalar's lane is 0), read as unsigned.
pub fn value<'a, N: Numbers, R: Read<'a, N>>(
    cx: &mut R,
    n: &mut N,
    v: Value,
    lane: u32,
    depth: u32,
) -> Bound<N> {
    let i = match v {
        Value::Const(_) => return Ok(literal(cx, v, lane).and_then(N::plain)),
        Value::Arg(a) => return cx.parameter(n, a.raw(), lane),
        Value::Inst(i) => i,
    };
    if let Some(e) = cx.seen().bounds.get(&(i, lane)) {
        return Ok(*e);
    }
    let body = cx.body();
    let Some(inst) = body.insts.get(i) else {
        return Ok(None);
    };
    let Some(bits) = int_bits(cx, inst.ty) else {
        return Ok(None);
    };
    let whole = width_max::<N>(bits);
    if depth >= DEPTH {
        return Ok(whole);
    }
    // What a loop carries back to this definition is bounded by its type.
    cx.seen_mut().bounds.insert((i, lane), whole);
    let e = match operation(cx, n, (i, inst), (lane, bits), depth + 1)? {
        // Past its type the value wrapped.
        Some(e) if whole.is_none_or(|w| N::cap(e) <= N::cap(w)) => Some(e),
        _ => whole,
    };
    cx.seen_mut().bounds.insert((i, lane), e);
    Ok(e)
}

/// The bound of the result of `inst`, an operation on integers `bits` wide, in lane `lane`;
/// `None` where its operands do not say, or it may wrap.
fn operation<'a, N: Numbers, R: Read<'a, N>>(
    cx: &mut R,
    n: &mut N,
    (at, inst): (InstId, &Inst),
    (lane, bits): (u32, u32),
    depth: u32,
) -> Bound<N> {
    match &inst.kind {
        InstKind::BinOp { op, a, b, .. } => {
            let fixed = literal(cx, *b, lane);
            if let Some(e) = difference(cx, n, at, (*op, *a, *b), (lane, bits), depth)? {
                return Ok(Some(e));
            }
            let a = operand(cx, n, *a, lane, at, depth)?;
            let b = operand(cx, n, *b, lane, at, depth)?;
            binary(n, *op, (a, b), fixed, bits)
        }
        InstKind::Cast { op, v } => {
            let from = operand_ty(cx, *v).and_then(|ty| int_bits(cx, ty));
            let x = operand(cx, n, *v, lane, at, depth)?;
            Ok(match (op, from) {
                (CastOp::ZExt | CastOp::Trunc, _) => x,
                (CastOp::SExt, Some(from)) => x.filter(|x| positive::<N>(*x, from)),
                _ => None,
            })
        }
        InstKind::Select { t, f, .. } => {
            let t = operand(cx, n, *t, lane, at, depth)?;
            let f = operand(cx, n, *f, lane, at, depth)?;
            either(n, t, f)
        }
        InstKind::Freeze(v) => operand(cx, n, *v, lane, at, depth),
        InstKind::ExtractElement { vec, idx } => match place(cx, *idx) {
            Some(lane) => operand(cx, n, *vec, lane, at, depth),
            None => Ok(None),
        },
        InstKind::InsertElement { vec, elt, idx } => match place(cx, *idx) {
            Some(put) if put == lane => operand(cx, n, *elt, 0, at, depth),
            Some(_) => operand(cx, n, *vec, lane, at, depth),
            None => Ok(None),
        },
        InstKind::ShuffleVector { a, b, mask } => {
            let Some(from) = mask.get(lane as usize).copied().flatten() else {
                return Ok(None);
            };
            let Some(first) = lanes_of(cx, *a) else {
                return Ok(None);
            };
            match from.checked_sub(first) {
                None => operand(cx, n, *a, from, at, depth),
                Some(from) => operand(cx, n, *b, from, at, depth),
            }
        }
        InstKind::Phi { incoming, .. } => merged(cx, n, at, incoming, (lane, bits), depth),
        InstKind::Call(call) => {
            let f = match &call.callee {
                Callee::Air {
                    op: AirIntrinsic::Math(Math { f, .. }),
                    ..
                } => *f,
                Callee::Llvm {
                    op: LlvmIntrinsic::Int { op, .. },
                    ..
                } => match op {
                    LlvmIntOp::UMin => MathFn::IMin(Sign::Unsigned),
                    LlvmIntOp::UMax => MathFn::IMax(Sign::Unsigned),
                    LlvmIntOp::SMin => MathFn::IMin(Sign::Signed),
                    LlvmIntOp::SMax => MathFn::IMax(Sign::Signed),
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            };
            let mut args = Vec::with_capacity(call.args.len());
            for v in call.args.iter() {
                args.push(operand(cx, n, *v, lane, at, depth)?);
            }
            match (f, args.as_slice()) {
                (MathFn::IMin(s), [a, b]) => least(n, s, (*a, *b), bits),
                (MathFn::IMax(s), [a, b]) => greatest(n, s, (*a, *b), bits),
                (MathFn::IClamp(s), [x, lo, hi]) => {
                    let above = greatest(n, s, (*x, *lo), bits)?;
                    least(n, s, (above, *hi), bits)
                }
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// The bound of lane `lane` of `v` where instruction `at` reads it: [`value`]'s, or less by a test
/// the program passed to reach `at` (`guard::read`).
pub fn operand<'a, N: Numbers, R: Read<'a, N>>(
    cx: &mut R,
    n: &mut N,
    v: Value,
    lane: u32,
    at: InstId,
    depth: u32,
) -> Bound<N> {
    let e = value(cx, n, v, lane, depth)?;
    guard::read(cx, n, v, e, at, depth)
}

/// The bound of `a - b`, or of `a` plus the negative constant `b`, on integers `bits` wide, where a
/// test on the way to instruction `at` says `a` is no less than what is taken from it: `a`'s own.
fn difference<'a, N: Numbers, R: Read<'a, N>>(
    cx: &mut R,
    n: &mut N,
    at: InstId,
    (op, a, b): (BinOp, Value, Value),
    (lane, bits): (u32, u32),
    depth: u32,
) -> Bound<N> {
    let fixed = literal(cx, b, lane);
    let taken = match (op, fixed) {
        (BinOp::Sub, k) => (Some(b), k),
        // `a - k` is `a + (2^bits - k)`.
        (BinOp::Add, Some(k)) => match k.wrapping_neg() & (u64::MAX >> (64 - bits)) {
            less if less > 0 && less < k => (None, Some(less)),
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    match guard::at_least(cx, a, taken, at) {
        true => operand(cx, n, a, lane, at, depth),
        false => Ok(None),
    }
}

/// The bound of `a op b` on integers `bits` wide, `fixed` the constant `b` is, where it is one.
fn binary<N: Numbers>(
    n: &mut N,
    op: BinOp,
    (a, b): (Option<N::Most>, Option<N::Most>),
    fixed: Option<u64>,
    bits: u32,
) -> Bound<N> {
    // A signed division, remainder or shift is the unsigned one where neither operand is negative.
    let half = 1u64 << (bits - 1);
    let (a, fixed) = match op {
        BinOp::SDiv | BinOp::SRem => (
            a.filter(|a| positive::<N>(*a, bits)),
            fixed.filter(|k| *k < half),
        ),
        BinOp::AShr => (a.filter(|a| positive::<N>(*a, bits)), fixed),
        _ => (a, fixed),
    };
    let shift = fixed.filter(|k| *k < u64::from(bits));
    match (op, a) {
        (BinOp::Add, Some(a)) => match b {
            Some(b) => n.add(a, b),
            None => Ok(None),
        },
        // `a | b` and `a ^ b` are at most `a + b`, and set no bit above the highest of either. Of a
        // bound that is fixed later the sum alone is taken: its highest bit would take
        // instructions.
        (BinOp::Or | BinOp::Xor, Some(a)) => match b.map(|b| (b, N::fixed(a), N::fixed(b))) {
            Some((_, Some(a), Some(b))) => {
                let ones = u64::MAX.checked_shr((a | b).leading_zeros());
                Ok(N::plain(a.saturating_add(b).min(ones.unwrap_or(0))))
            }
            Some((b, ..)) => n.add(a, b),
            None => Ok(None),
        },
        (BinOp::Mul, Some(a)) => match b {
            Some(b) => n.mul(a, b),
            None => Ok(None),
        },
        (BinOp::And, a) => both(n, a, b),
        // A divisor that may be zero bounds nothing.
        (BinOp::UDiv | BinOp::SDiv, Some(a)) => match fixed {
            Some(k) => n.div(a, k),
            None => Ok(None),
        },
        (BinOp::URem, a) | (BinOp::SRem, a @ Some(_)) => match fixed {
            Some(k) if k > 0 => both(n, a, N::plain(k - 1)),
            _ => Ok(None),
        },
        (BinOp::Shl, Some(a)) => match shift.and_then(|k| N::plain(1 << k)) {
            Some(by) => n.mul(a, by),
            None => Ok(None),
        },
        (BinOp::LShr | BinOp::AShr, Some(a)) => match shift {
            Some(k) => n.div(a, 1 << k),
            None => Ok(None),
        },
        (BinOp::LShr, None) => Ok(shift.and_then(|k| N::plain((u64::MAX >> (64 - bits)) >> k))),
        _ => Ok(None),
    }
}

/// Whether an integer `bits` wide of at most `e` is not negative read as signed.
fn positive<N: Numbers>(e: N::Most, bits: u32) -> bool {
    N::cap(e) < 1u64 << (bits - 1)
}

/// The bound of the lesser of two integers `bits` wide, compared as `s` says.
fn least<N: Numbers>(
    n: &mut N,
    s: Sign,
    (a, b): (Option<N::Most>, Option<N::Most>),
    bits: u32,
) -> Bound<N> {
    match (s, a, b) {
        (Sign::Unsigned, a, b) => both(n, a, b),
        // A negative operand is the lesser, and bounds nothing.
        (Sign::Signed, Some(a), Some(b)) if positive::<N>(a, bits) && positive::<N>(b, bits) => {
            n.min(a, b).map(Some)
        }
        _ => Ok(None),
    }
}

/// The bound of the greater of two integers `bits` wide, compared as `s` says.
fn greatest<N: Numbers>(
    n: &mut N,
    s: Sign,
    (a, b): (Option<N::Most>, Option<N::Most>),
    bits: u32,
) -> Bound<N> {
    let known = |e: Option<N::Most>| e.filter(|e| positive::<N>(*e, bits));
    match (s, known(a), known(b)) {
        (Sign::Unsigned, ..) => either(n, a, b),
        (Sign::Signed, Some(a), Some(b)) => n.max(a, b).map(Some),
        // One of them is not negative, so the greater is not.
        (Sign::Signed, a, b) if a.or(b).is_some() => Ok(width_max::<N>(bits - 1)),
        _ => Ok(None),
    }
}

/// The bound of phi `at`: the greatest of what its edges bring, where an edge that brings the phi
/// itself plus a constant, a counter's step, is bounded by the test it passes ([`stepped`]).
fn merged<'a, N: Numbers, R: Read<'a, N>>(
    cx: &mut R,
    n: &mut N,
    at: InstId,
    incoming: &[(Value, BlockId)],
    (lane, bits): (u32, u32),
    depth: u32,
) -> Bound<N> {
    let mut steps = Vec::new();
    let mut start = N::plain(0);
    let mut from = Vec::new();
    for (v, block) in incoming {
        match step(cx, at, *v) {
            Some(by) => steps.push((*v, by, *block)),
            None => {
                let last = cx.body().blocks.get(*block).and_then(|b| b.last());
                let e = match last {
                    Some(last) => operand(cx, n, *v, lane, last, depth)?,
                    None => value(cx, n, *v, lane, depth)?,
                };
                start = either(n, start, e)?;
                from.push(literal(cx, *v, lane));
            }
        }
    }
    let Some(start) = start else {
        return Ok(None);
    };
    // The counter's first value, where every way into the loop brings the same constant.
    let first = match from.as_slice() {
        [Some(v), rest @ ..] if rest.iter().all(|r| *r == Some(*v)) => Some(*v),
        _ => None,
    };
    let alone = steps.len() == 1;
    let mut all = Some(start);
    for (next, by, block) in steps {
        let e = stepped(
            cx,
            n,
            (at, next, by, block),
            (start, first, alone),
            bits,
            depth,
        )?;
        all = either(n, all, e)?;
    }
    Ok(all)
}

/// The constant `v` adds to phi `at`, not 0, where it is that sum.
fn step<'a, R: Code<'a>>(cx: &R, at: InstId, v: Value) -> Option<u64> {
    let Value::Inst(i) = v else { return None };
    match &cx.body().insts.get(i)?.kind {
        InstKind::BinOp {
            op: BinOp::Add,
            a,
            b,
            ..
        } => match (*a, *b) {
            (Value::Inst(p), k) | (k, Value::Inst(p)) if p == at => literal(cx, k, 0),
            _ => None,
        },
        _ => None,
    }
    .filter(|k| *k > 0)
}

/// The bound of `next`, phi `at` plus the constant `by`, along the edge from `block` back to the
/// phi's block, from the edge's own test of `next` or of the phi, extended to a wider integer or
/// not, against a bounded value. `start` bounds what enters the loop, `first` is it where it is one
/// constant, and `alone` says this is the loop's one step, which a signed or an equality test
/// needs: only then does every turn before this one bound the phi.
fn stepped<'a, N: Numbers, R: Read<'a, N>>(
    cx: &mut R,
    n: &mut N,
    (at, next, by, block): (InstId, Value, u64, BlockId),
    (start, first, alone): (N::Most, Option<u64>, bool),
    bits: u32,
    depth: u32,
) -> Bound<N> {
    let body = cx.body();
    let holds = |b: BlockId| {
        (body.blocks.get(b)).is_some_and(|b| b.start.raw() <= at.raw() && at.raw() < b.end.raw())
    };
    let last = body.blocks.get(block).and_then(|b| b.last());
    let Some(InstKind::CondBr { c, t, f, .. }) =
        last.and_then(|i| body.insts.get(i)).map(|i| &i.kind)
    else {
        return Ok(None);
    };
    let passes = match (holds(*t), holds(*f)) {
        (true, false) => true,
        (false, true) => false,
        _ => return Ok(None),
    };
    let Value::Inst(c) = *c else { return Ok(None) };
    let Some(InstKind::ICmp { pred, a, b }) = body.insts.get(c).map(|i| &i.kind) else {
        return Ok(None);
    };
    // A counter of 8 or 16 bits is compared as an `int`: either value may be extended first.
    let tested = |v: Value| {
        let (v, wider) = match v {
            Value::Inst(i) if i != at => match body.insts.get(i).map(|i| &i.kind) {
                Some(InstKind::Cast {
                    op: op @ (CastOp::SExt | CastOp::ZExt),
                    v,
                }) => (*v, Some(*op)),
                _ => (v, None),
            },
            _ => (v, None),
        };
        (v == next || v == Value::Inst(at)).then_some((v, wider))
    };
    let (pred, (a, wider), b) = match (tested(*a), tested(*b)) {
        (Some(a), None) => (*pred, a, *b),
        (None, Some(b)) => (swapped(*pred), b, *a),
        _ => return Ok(None),
    };
    let pred = if passes { pred } else { negated(pred) };
    let Some(limit) = value(cx, n, b, 0, depth)? else {
        return Ok(None);
    };
    // Up to the greatest value the extension keeps, the wider compare says of the counter what one
    // at its own width would.
    let kept = match wider {
        None => u64::MAX,
        Some(CastOp::SExt) => (1u64 << (bits - 1)) - 1,
        Some(_) => u64::MAX >> (64 - bits),
    };
    if N::cap(limit) > kept {
        return Ok(None);
    }
    // What the test bounds: `next`, or the phi, one step below it.
    let ahead = if a == next { 0 } else { by };
    let half = 1u64 << (bits - 1);
    let bounded = match pred {
        IntPredicate::Ult => N::below(limit),
        IntPredicate::Ule | IntPredicate::Eq => Some(limit),
        // By induction no turn's value reaches a negative one: each is at most the start or the
        // limit, and one step past either is still positive.
        IntPredicate::Slt | IntPredicate::Sle
            if alone && N::cap(start).max(N::cap(limit)).saturating_add(by) < half =>
        {
            match pred {
                IntPredicate::Slt => N::below(limit),
                _ => Some(limit),
            }
        }
        // The counter goes up in steps from its start and stops where it equals the limit.
        IntPredicate::Ne if alone => match (first, literal(cx, b, 0)) {
            (Some(s), Some(e)) => {
                // A step down is a step up by its two's complement, which wraps.
                let s = if a == next { s.wrapping_add(by) } else { s };
                match e.checked_sub(s) {
                    // The first test already leaves the loop.
                    Some(0) => N::plain(0),
                    Some(d) if d % by == 0 => N::plain(e - by),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    };
    match (bounded, N::plain(ahead)) {
        (Some(e), Some(ahead)) => n.add(e, ahead),
        _ => Ok(None),
    }
}

/// `pred` with its operands exchanged.
pub fn swapped(pred: IntPredicate) -> IntPredicate {
    use IntPredicate as P;
    match pred {
        P::Eq | P::Ne => pred,
        P::Ugt => P::Ult,
        P::Uge => P::Ule,
        P::Ult => P::Ugt,
        P::Ule => P::Uge,
        P::Sgt => P::Slt,
        P::Sge => P::Sle,
        P::Slt => P::Sgt,
        P::Sle => P::Sge,
    }
}

/// The predicate that holds where `pred` does not.
fn negated(pred: IntPredicate) -> IntPredicate {
    use IntPredicate as P;
    match pred {
        P::Eq => P::Ne,
        P::Ne => P::Eq,
        P::Ugt => P::Ule,
        P::Uge => P::Ult,
        P::Ult => P::Uge,
        P::Ule => P::Ugt,
        P::Sgt => P::Sle,
        P::Sge => P::Slt,
        P::Slt => P::Sge,
        P::Sle => P::Sgt,
    }
}

/// The integer constant lane `lane` of `v` is.
fn literal<'a, R: Code<'a>>(cx: &R, v: Value, lane: u32) -> Option<u64> {
    let Value::Const(c) = v else { return None };
    let consts = cx.consts();
    match &consts.get(c)?.value {
        Const::Aggregate(lanes) => match &consts.get(*lanes.get(lane as usize)?)?.value {
            Const::Int(v) => Some(*v),
            Const::Null => Some(0),
            _ => None,
        },
        Const::Int(v) => Some(*v),
        Const::Null => Some(0),
        _ => None,
    }
}

/// The lane a constant vector index names.
fn place<'a, R: Code<'a>>(cx: &R, v: Value) -> Option<u32> {
    literal(cx, v, 0).and_then(|v| u32::try_from(v).ok())
}

/// The type of operand `v`; `None` for a parameter, whose lanes its builtin gives.
fn operand_ty<'a, R: Code<'a>>(cx: &R, v: Value) -> Option<TypeId> {
    match v {
        Value::Inst(i) => cx.body().insts.get(i).map(|i| i.ty),
        Value::Const(c) => cx.consts().get(c).map(|c| c.ty),
        Value::Arg(_) => None,
    }
}

/// The lanes of vector operand `v`.
fn lanes_of<'a, R: Code<'a>>(cx: &R, v: Value) -> Option<u32> {
    match cx.types().get(operand_ty(cx, v)?)? {
        Type::Vector { len, .. } => Some(*len),
        _ => None,
    }
}

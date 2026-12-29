//! The sums, differences and steps that a program holds at the end of their type itself.
//!
//! **Of 64-bit numbers.**
//! NVIDIA's driver 620.85.02 on an RTX 2080 makes a saturating instruction of a 64-bit unsigned sum
//! or difference that a comparison and a choice, or a minimum or a maximum, hold inside the type,
//! and answers it for the low halves alone; and of a signed number and a constant held at the largest or
//! the least number, `x > LONG_MAX - 100 ? LONG_MAX : x + 100`, it drops the choice (the conformance cases
//! `fixture-forms-integer-functions` and `fixture-forms-saturating-steps`). Metal's compiler writes
//! most such arithmetic as `llvm.uadd.sat` and `llvm.usub.sat`, whose lowering
//! (`math::saturated_u64`) is a form that driver answers right. It leaves the shapes [`takes`] finds
//! as they are, and each is lowered here, on every device, to the same answer in such a form:
//!
//! - `max(x, y) - y`, `max(x, C) + -C` and `x - min(x, y)`, unsigned: the saturating difference;
//! - `min(x, ~y) + y`, and `x + y` with the largest number in its place where it is below `x`, `y` or
//!   either, unsigned: the saturating sum;
//! - `x + C`, unsigned, the largest number or 0 chosen in its place from the first `x` that passes
//!   it, however the comparison is written: the saturating sum of `x` and `C`, or the difference of
//!   `x` and `-C`. Where `C` is 1 or -1, `x` plus or minus 1 where it is not the end;
//! - `x + C`, signed, the largest number chosen the same way for a positive `C`, or the least for a
//!   negative one: `min(x, LONG_MAX - C) + C`, or `max(x, LONG_MIN - C) + C`.
//!
//! Each is found by the instructions that compute it alone, on lanes of 64 bits, each lane of a
//! constant with its own number. A signed minimum, another number chosen, or a comparison with another
//! value is no such shape, and that driver answers these right. It also takes a branch around the sum, difference or step alone, whose phi is the end, for the same
//! instruction; Metal's compiler makes a choice of such a branch, so none is looked for: one whose
//! block does anything else that driver answers right.
//!
//! **Of a running sum**, each step [`super::running`] marks, for that vendor's compiler too: `x + y` or
//! `x - y`, computed in two parts.
//!
//! **Of narrower numbers**, the differences [`super::difference`] marks alone, for Mesa's compiler for
//! Intel's GPUs. A sum or a step takes no such form there.

use super::legal::{Form, Held};
use super::math::{self, IntFn, Sign};
use super::ops;
use crate::air::ir::{BinOp as AirBin, Const, InstId, InstKind, IntPredicate, Value};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as Spirv;
use crate::spirv::ir::{BinOp, GlslOp, UnOp};

/// What a shape computes, on lanes of its strategy's form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Saturation {
    /// `x + y`, or the largest unsigned number where that is larger.
    Sum(Value, Value),
    /// `x - y`, or 0 where `y` is larger.
    Difference(Value, Value),
    /// `x - y` of any two numbers, as `-(y - x)` ([`super::difference`]).
    Turned(Value, Value),
    /// `x + y` of any two numbers, `x` the running sum, in two parts ([`super::running`]).
    Running(Value, Value),
    /// `x - y` of any two numbers, as `x + -y` in two parts.
    RunningLess(Value, Value),
    /// `x - -c` of a constant `c`, or 0 where `-c` is larger.
    Less(Value, Value),
    /// `x + c` of a positive constant `c`, or the largest signed number where that is larger.
    SignedSum(Value, Value),
    /// `x + c` of a negative constant `c`, or the least signed number where that is less.
    SignedLess(Value, Value),
    /// `x + 1`, or `x` where it is the largest unsigned number.
    Up(Value),
    /// `x - 1`, or 0 where `x` is.
    Down(Value),
}

impl Saturation {
    /// Call `f` with each value [`emit`] reads, in place of the instruction's operands.
    pub fn for_each_value(self, mut f: impl FnMut(Value)) {
        match self {
            Saturation::Sum(x, y)
            | Saturation::Difference(x, y)
            | Saturation::Turned(x, y)
            | Saturation::Running(x, y)
            | Saturation::RunningLess(x, y)
            | Saturation::Less(x, y)
            | Saturation::SignedSum(x, y)
            | Saturation::SignedLess(x, y) => {
                f(x);
                f(y);
            }
            Saturation::Up(x) | Saturation::Down(x) => f(x),
        }
    }
}

/// An upper estimate of [`emit`]'s SPIR-V words on form `f`.
pub fn words(f: Form) -> u32 {
    96 + 8 * u32::from(f.lanes)
}

/// `s` on lanes of form `f`.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: Saturation,
    f: Form,
) -> BResult<Spirv> {
    const SUM: IntFn = IntFn::AddSat(Sign::Unsigned);
    const DIFFERENCE: IntFn = IntFn::SubSat(Sign::Unsigned);
    let (x, y) = match s {
        Saturation::Sum(x, y)
        | Saturation::Difference(x, y)
        | Saturation::Turned(x, y)
        | Saturation::Running(x, y)
        | Saturation::RunningLess(x, y)
        | Saturation::Less(x, y)
        | Saturation::SignedSum(x, y)
        | Saturation::SignedLess(x, y) => (x, Some(y)),
        Saturation::Up(x) | Saturation::Down(x) => (x, None),
    };
    let x = super::operand(cx, fb, x)?;
    let y = match y {
        Some(y) => super::operand(cx, fb, y)?,
        None => ops::splat(fb, f, 1)?,
    };
    let step = |fb: &mut FunctionBuilder<'_>, op, end| {
        let end = ops::splat(fb, f, end)?;
        let inside = fb.binary(BinOp::INotEqual, x, end)?;
        let none = ops::splat(fb, f, 0)?;
        let by = fb.select(inside, y, none)?;
        fb.binary(op, x, by)
    };
    let signed = |fb: &mut FunctionBuilder<'_>, op, end| {
        let end = ops::splat(fb, f, end)?;
        let last = fb.binary(BinOp::ISub, end, y)?;
        let x = fb.glsl(op, &[x, last])?;
        fb.binary(BinOp::IAdd, x, y)
    };
    match s {
        Saturation::Sum(..) => math::int_fn(fb, SUM, f, &[x, y]),
        Saturation::Difference(..) => math::int_fn(fb, DIFFERENCE, f, &[x, y]),
        Saturation::Turned(..) => {
            let turned = fb.binary(BinOp::ISub, y, x)?;
            fb.unary(UnOp::SNegate, turned)
        }
        Saturation::Running(..) => math::sum_in_parts(fb, f, x, y),
        Saturation::RunningLess(..) => {
            let less = fb.unary(UnOp::SNegate, y)?;
            math::sum_in_parts(fb, f, x, less)
        }
        Saturation::Less(..) => {
            let none = ops::splat(fb, f, 0)?;
            let y = fb.binary(BinOp::ISub, none, y)?;
            math::int_fn(fb, DIFFERENCE, f, &[x, y])
        }
        Saturation::SignedSum(..) => signed(fb, GlslOp::SMin, SIGNED_MAX),
        Saturation::SignedLess(..) => signed(fb, GlslOp::SMax, SIGNED_MIN),
        Saturation::Up(_) => step(fb, BinOp::IAdd, u64::MAX),
        Saturation::Down(_) => step(fb, BinOp::ISub, 0),
    }
}

/// What instruction `at`, `kind`, whose operands have form `f`, computes where it is one of the
/// shapes.
pub fn takes(cx: &SelectCx<'_>, at: InstId, kind: &InstKind, f: Form) -> Option<Saturation> {
    const MAX: IntFn = IntFn::Max(Sign::Unsigned);
    const MIN: IntFn = IntFn::Min(Sign::Unsigned);
    match f.held {
        Held::Int { bits: 64, .. } if cx.families.arith.running.contains_key(&at) => {
            // What is added stands second.
            let first = |a| cx.families.arith.running.get(&at) == Some(&a);
            return match *kind {
                InstKind::BinOp { op, a, b, .. } => match op {
                    AirBin::Add if first(a) => Some(Saturation::Running(b, a)),
                    AirBin::Add => Some(Saturation::Running(a, b)),
                    AirBin::Sub => Some(Saturation::RunningLess(a, b)),
                    _ => None,
                },
                _ => None,
            };
        }
        Held::Int { bits: 64, .. } => {}
        // A mask stands between a legalized difference and its reader, and keeps them apart.
        Held::Int { .. } if !f.legalized() && cx.families.arith.turned.contains(&at) => {
            let &InstKind::BinOp { a, b, .. } = kind else {
                return None;
            };
            return Some(Saturation::Turned(a, b));
        }
        _ => return None,
    }
    let is_most = |v| each(cx, [v], |[k]| k == u64::MAX);
    match *kind {
        InstKind::BinOp {
            op: AirBin::Sub,
            a,
            b,
            ..
        } => {
            if let Some((x, _)) = beside(cx, MAX, a, |v| same(cx, v, b)) {
                return Some(Saturation::Difference(x, b));
            }
            let (y, _) = beside(cx, MIN, b, |v| same(cx, v, a))?;
            Some(Saturation::Difference(a, y))
        }
        InstKind::BinOp {
            op: AirBin::Add,
            a,
            b,
            ..
        } => [(a, b), (b, a)].into_iter().find_map(|(held, y)| {
            let negative = |v| each(cx, [v, y], |[v, y]| v == y.wrapping_neg());
            if let Some((x, y)) = beside(cx, MAX, held, negative) {
                return Some(Saturation::Difference(x, y));
            }
            let (x, _) = beside(cx, MIN, held, |v| is_not(cx, v, y))?;
            Some(Saturation::Sum(x, y))
        }),
        InstKind::Select { c, t, f: e, .. } => match *kind_of(cx, c)? {
            InstKind::ICmp { pred, a: x, b: k } => chosen(cx, (pred, x, k), t, e, true)
                .or_else(|| chosen(cx, (pred, x, k), e, t, false))
                .or_else(|| {
                    let (x, y) = sum(cx, e)?;
                    let least = below(cx, c, e)?;
                    let taken = least == x || least == y;
                    (taken && is_most(t)).then_some(Saturation::Sum(x, y))
                }),
            InstKind::BinOp {
                op: AirBin::Or,
                a,
                b,
                ..
            } if is_most(t) => {
                let (x, y) = sum(cx, e)?;
                let (p, q) = (below(cx, a, e)?, below(cx, b, e)?);
                ((p, q) == (x, y) || (q, p) == (x, y)).then_some(Saturation::Sum(x, y))
            }
            _ => None,
        },
        _ => None,
    }
}

/// The largest signed 64-bit number.
const SIGNED_MAX: u64 = i64::MAX as u64;
/// The least one.
const SIGNED_MIN: u64 = i64::MIN as u64;

/// What the choice of `end` over the sum `other` is, `end` taken where the comparison of `x` with the
/// constant `k` holds (`holds`) or where it does not: one of the shapes where `other` is `x` and a
/// constant and `end` is the type's, taken from the first `x` whose sum passes it, or from the one
/// before, whose sum it is.
fn chosen(
    cx: &SelectCx<'_>,
    (pred, x, k): (IntPredicate, Value, Value),
    end: Value,
    other: Value,
    holds: bool,
) -> Option<Saturation> {
    use IntPredicate as P;
    let (a, c) = sum(cx, other)?;
    if a != x {
        return None;
    }
    // `x` itself, where it is `k`, is the constant.
    let end = match pred {
        P::Eq | P::Ne if end == x => k,
        _ => end,
    };
    // The least `x` of those from which an end above, `most`, is taken, and the largest of those to
    // which one below is.
    let from = |k: u64, most: u64| match (pred, holds) {
        (P::Ugt | P::Sgt, true) | (P::Ule | P::Sle, false) => {
            (k != most).then(|| k.wrapping_add(1))
        }
        (P::Uge | P::Sge, true) | (P::Ult | P::Slt, false) => Some(k),
        (P::Eq, true) | (P::Ne, false) => Some(k),
        _ => None,
    };
    let to = |k: u64, least: u64| match (pred, holds) {
        (P::Ult | P::Slt, true) | (P::Uge | P::Sge, false) => {
            (k != least).then(|| k.wrapping_sub(1))
        }
        (P::Ule | P::Sle, true) | (P::Ugt | P::Sgt, false) => Some(k),
        (P::Eq, true) | (P::Ne, false) => Some(k),
        _ => None,
    };
    let signed = matches!(pred, P::Sgt | P::Sge | P::Slt | P::Sle);
    let equal = matches!(pred, P::Eq | P::Ne);
    // Whether the end above, `most`, is taken from `k` on for the sum with `c`.
    let above = |most: u64, [k, end, c]: [u64; 3]| {
        let first = most.wrapping_sub(c);
        end == most
            && c != 0
            && c <= most
            && (!equal || k == most)
            && from(k, most).is_some_and(|x| x == first || x == first.wrapping_add(1))
    };
    // Whether the end below, `least`, is taken up to `k` for the sum with `c`, which is negative.
    let under = |least: u64, [k, end, c]: [u64; 3]| {
        let last = least.wrapping_sub(c);
        end == least
            && c >= least.max(1)
            && (!equal || k == least)
            && to(k, least).is_some_and(|x| x == last || x == last.wrapping_sub(1))
    };
    let one = |by: u64| each(cx, [c], |[c]| c == by);
    if !signed && each(cx, [k, end, c], |lane| above(u64::MAX, lane)) {
        return Some(match one(1) {
            true => Saturation::Up(x),
            false => Saturation::Sum(x, c),
        });
    }
    if !signed && each(cx, [k, end, c], |lane| under(0, lane)) {
        return Some(match one(u64::MAX) {
            true => Saturation::Down(x),
            false => Saturation::Less(x, c),
        });
    }
    if (signed || equal) && each(cx, [k, end, c], |lane| above(SIGNED_MAX, lane)) {
        return Some(Saturation::SignedSum(x, c));
    }
    let least = |lane| under(SIGNED_MIN, lane);
    ((signed || equal) && each(cx, [k, end, c], least)).then_some(Saturation::SignedLess(x, c))
}

/// The operands of the sum `v`.
fn sum(cx: &SelectCx<'_>, v: Value) -> Option<(Value, Value)> {
    match *kind_of(cx, v)? {
        InstKind::BinOp {
            op: AirBin::Add,
            a,
            b,
            ..
        } => Some((a, b)),
        _ => None,
    }
}

/// What the comparison `v` finds the sum `t` below, unsigned.
fn below(cx: &SelectCx<'_>, v: Value, t: Value) -> Option<Value> {
    match *kind_of(cx, v)? {
        InstKind::ICmp { pred, a, b } => match pred {
            IntPredicate::Ult if a == t => Some(b),
            IntPredicate::Ugt if b == t => Some(a),
            _ => None,
        },
        _ => None,
    }
}

/// The instruction that computes `v`.
fn kind_of<'a>(cx: &SelectCx<'a>, v: Value) -> Option<&'a InstKind> {
    match v {
        Value::Inst(i) => cx.body.insts.get(i).map(|inst| &inst.kind),
        _ => None,
    }
}

/// The operands of `v`, a call of `f`: the other one, and the one that `known` finds.
fn beside(
    cx: &SelectCx<'_>,
    f: IntFn,
    v: Value,
    known: impl Fn(Value) -> bool,
) -> Option<(Value, Value)> {
    let InstKind::Call(call) = kind_of(cx, v)? else {
        return None;
    };
    let &[p, q] = &*call.args else { return None };
    if super::int_callee(&call.callee)? != f {
        return None;
    }
    if known(q) {
        Some((p, q))
    } else {
        known(p).then_some((q, p))
    }
}

/// Whether `a` and `b` are one value, or constants of one number on every lane.
fn same(cx: &SelectCx<'_>, a: Value, b: Value) -> bool {
    a == b || each(cx, [a, b], |[a, b]| a == b)
}

/// Whether `v` is `~y`: the exclusive or of `y` and all ones, or its constant.
fn is_not(cx: &SelectCx<'_>, v: Value, y: Value) -> bool {
    if let Some(&InstKind::BinOp {
        op: AirBin::Xor,
        a,
        b,
        ..
    }) = kind_of(cx, v)
    {
        let ones = |v| each(cx, [v], |[k]| k == u64::MAX);
        return a == y && ones(b) || b == y && ones(a);
    }
    each(cx, [v, y], |[v, y]| v == !y)
}

/// Whether `vs` are integer constants and `are` holds for their numbers on every lane.
fn each<const N: usize>(cx: &SelectCx<'_>, vs: [Value; N], are: impl Fn([u64; N]) -> bool) -> bool {
    let vs = vs.map(|v| lanes(cx, v));
    let count = vs.iter().flatten().map(Vec::len).max().unwrap_or(0);
    // A vector of zeros has one number for all its lanes.
    let lane = |i: usize| {
        let mut lane = [0; N];
        for (n, v) in lane.iter_mut().zip(&vs) {
            let v = v.as_ref()?;
            *n = *v.get(i).or_else(|| v.first().filter(|_| v.len() == 1))?;
        }
        Some(lane)
    };
    count > 0 && (0..count).all(|i| lane(i).is_some_and(&are))
}

/// The numbers of the integer constant `v`, one for a scalar and for a vector of zeros.
fn lanes(cx: &SelectCx<'_>, v: Value) -> Option<Vec<u64>> {
    let Value::Const(c) = v else { return None };
    let int = |v| cx.entry.module.int(v);
    match &cx.entry.module.consts().get(c)?.value {
        Const::Null => Some(vec![0]),
        Const::Aggregate(lanes) => lanes.iter().map(|&l| int(Value::Const(l))).collect(),
        _ => int(v).map(|k| vec![k]),
    }
}

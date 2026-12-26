//! The sums, differences and steps of 64-bit numbers that a program holds at the end of their type
//! itself.
//!
//! NVIDIA's driver 620.85.02 on an RTX 2080 makes a saturating instruction of a 64-bit unsigned sum
//! or difference that a comparison and a choice, or a minimum or a maximum, hold inside the type,
//! and answers it for the low halves alone; and of `x == LONG_MAX ? LONG_MAX : x + 1` it drops the
//! choice (the conformance cases `fixture-forms-integer-functions` and
//! `fixture-forms-saturating-steps`). Metal's compiler writes most such arithmetic as
//! `llvm.uadd.sat` and `llvm.usub.sat`, whose lowering (`math::saturated_u64`) is a form that driver
//! answers right. It leaves the shapes [`takes`] finds as they are, and each is lowered here, on
//! every device, to the same answer in such a form:
//!
//! - `max(x, y) - y`, the sum of `max(x, C)` and the constant `-C`, and `x - min(x, y)`, unsigned: the
//!   saturating difference of `x` and `y`;
//! - `min(x, ~y) + y`, unsigned: their saturating sum;
//! - `x == END ? END : x + 1` at the largest number, unsigned or signed, and
//!   `x == 0 ? 0 : x - 1`: one more, or one less, where `x` is not the end.
//!
//! Each is found by the instructions that compute it alone, on lanes of 64 bits. A signed minimum,
//! another number chosen, or a minimum with another value is no such shape. The driver also takes a
//! branch around the sum, difference or step alone, whose phi is the end, for the same instruction;
//! Metal's compiler makes a choice of such a branch, so none is looked for: one whose block does
//! anything else that driver answers right.

use super::legal::{Form, Held};
use super::math::{self, IntFn, Sign};
use super::ops;
use crate::air::ir::{BinOp as AirBin, Const, InstKind, IntPredicate, Value};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as Spirv;
use crate::spirv::ir::BinOp;

/// What a shape computes, on 64-bit lanes of its strategy's form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Saturation {
    /// `x + y`, or the largest unsigned number where that is larger.
    Sum(Value, Value),
    /// `x - y`, or 0 where `y` is larger.
    Difference(Value, Value),
    /// `x + 1`, or `x` where it is this largest number.
    Up(Value, u64),
    /// `x - 1`, or 0 where `x` is.
    Down(Value),
}

impl Saturation {
    /// Call `f` with each value [`emit`] reads, in place of the instruction's operands.
    pub fn for_each_value(self, mut f: impl FnMut(Value)) {
        match self {
            Saturation::Sum(x, y) | Saturation::Difference(x, y) => {
                f(x);
                f(y);
            }
            Saturation::Up(x, _) | Saturation::Down(x) => f(x),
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
    let two = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, x, y, op| {
        let args = [super::operand(cx, fb, x)?, super::operand(cx, fb, y)?];
        math::int_fn(fb, op, f, &args)
    };
    let (x, end, step) = match s {
        Saturation::Sum(x, y) => return two(cx, fb, x, y, IntFn::AddSat(Sign::Unsigned)),
        Saturation::Difference(x, y) => return two(cx, fb, x, y, IntFn::SubSat(Sign::Unsigned)),
        Saturation::Up(x, end) => (x, end, BinOp::IAdd),
        Saturation::Down(x) => (x, 0, BinOp::ISub),
    };
    let x = super::operand(cx, fb, x)?;
    let end = ops::splat(fb, f, end)?;
    let inside = fb.binary(BinOp::INotEqual, x, end)?;
    let (one, none) = (ops::splat(fb, f, 1)?, ops::splat(fb, f, 0)?);
    let by = fb.select(inside, one, none)?;
    fb.binary(step, x, by)
}

/// What instruction `kind`, whose operands have form `f`, computes where it is one of the shapes.
pub fn takes(cx: &SelectCx<'_>, kind: &InstKind, f: Form) -> Option<Saturation> {
    const MAX: IntFn = IntFn::Max(Sign::Unsigned);
    const MIN: IntFn = IntFn::Min(Sign::Unsigned);
    if !matches!(f.held, Held::Int { bits: 64, .. }) {
        return None;
    }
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
            if let Some((x, y)) = beside(cx, MAX, held, |v| negated(cx, v, y)) {
                return Some(Saturation::Difference(x, y));
            }
            let (x, _) = beside(cx, MIN, held, |v| is_not(cx, v, y))?;
            Some(Saturation::Sum(x, y))
        }),
        InstKind::Select { c, t, f: e, .. } => {
            let InstKind::ICmp { pred, a: x, b: end } = *kind_of(cx, c)? else {
                return None;
            };
            let (at_end, stepped) = match pred {
                IntPredicate::Eq => (t, e),
                IntPredicate::Ne => (e, t),
                _ => return None,
            };
            let InstKind::BinOp {
                op: AirBin::Add,
                a,
                b: step,
                ..
            } = *kind_of(cx, stepped)?
            else {
                return None;
            };
            if a != x || !(at_end == x || same(cx, at_end, end)) {
                return None;
            }
            match (number(cx, end)?, number(cx, step)?) {
                (end @ (u64::MAX | SIGNED_MAX), 1) => Some(Saturation::Up(x, end)),
                (0, u64::MAX) => Some(Saturation::Down(x)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The largest signed 64-bit number.
const SIGNED_MAX: u64 = i64::MAX as u64;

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
    a == b || constants(cx, a, b, |a, b| a == b)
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
        let ones = |v| number(cx, v) == Some(u64::MAX);
        return a == y && ones(b) || b == y && ones(a);
    }
    constants(cx, v, y, |v, y| v == !y)
}

/// Whether `v` and `y` are constants, `v` the negative of `y`.
fn negated(cx: &SelectCx<'_>, v: Value, y: Value) -> bool {
    constants(cx, v, y, |v, y| v == y.wrapping_neg())
}

/// Whether `a` and `b` are integer constants, their numbers on each lane as `are` has them.
fn constants(cx: &SelectCx<'_>, a: Value, b: Value, are: impl Fn(u64, u64) -> bool) -> bool {
    match (lanes(cx, a), lanes(cx, b)) {
        (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(&b).all(|(&a, &b)| are(a, b)),
        _ => false,
    }
}

/// The number the integer constant `v` is on every lane.
fn number(cx: &SelectCx<'_>, v: Value) -> Option<u64> {
    let k = lanes(cx, v)?;
    let first = *k.first()?;
    k.iter().all(|&n| n == first).then_some(first)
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

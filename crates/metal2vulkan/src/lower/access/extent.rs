//! An upper bound of an integer or of a pointer's offset into threadgroup memory, read from the
//! IR: the proof that a threadgroup access needs no clamp (`access::local::sunk`).
//!
//! **What bounds a value** ([`value`]). A constant is its own bound. A thread's position
//! in its threadgroup is below the threadgroup's size on its axis, its index below the product of
//! the three, both specialization constants, and its lane below 32. A mask, a remainder, a
//! quotient, a shift, a sum, a product, a minimum, a maximum, a clamp, a choice and a cast are
//! bounded by their operands' bounds. A loop's counter that starts at a bounded value and steps
//! up by a constant is bounded by the test its back edge passes ([`merged`]). Where a value is
//! read, the tests the program passed to get there bound it too, and bound a difference it knows
//! not to go below 0 ([`guard`]). Any other integer of at most 32 bits is below two to its width.
//!
//! **What it never uses.** No bound comes from what the program promises and a run can break: not
//! `inbounds`, `nuw`, `nsw` or `!range`, nor a division by a value that may be zero. A sum or a
//! product whose bound passes its type wraps, and is bounded by its type alone. So a bound holds
//! in every run of every program, one Metal leaves undefined included.
//!
//! **Specialization.** A bound is a `u32` word ([`Word`]): a plain constant, or an
//! `OpSpecConstantOp` over the threadgroup's size and the regions' lengths. [`Extent::cap`] holds
//! the most it is at any size the device takes, so its own arithmetic never wraps. Whether an
//! access ends inside the arena is decided here where the arena's end is a plain constant past
//! that, and else by a `bool` constant decided when the pipeline is made ([`inside`]): the
//! driver keeps the bare access where it holds.
//!
//! Each value is read once per function; a walk is at most [`DEPTH`] definitions deep, past which
//! a value is bounded by its type.

use std::collections::BTreeMap;

use crate::air::intrinsics::{AirIntrinsic, LlvmIntOp, LlvmIntrinsic, Math, MathFn, Sign};
use crate::air::ir::{
    BinOp, BlockId, Callee, CastOp, Const, Inst, InstId, InstKind, IntPredicate, Type, TypeId,
    Value, ValueId,
};
use crate::lower::dispatch::KernelBuiltin;
use crate::lower::emit::EmitCx;
use crate::lower::strategy::Strategy;
use crate::memory::arena::Word;
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::ConstId;

mod guard;

use guard::Guards;

use super::local::{FlatIndex, LocalPtr, LocalStrategy};
use super::{AccessStrategy, IndexForm};

/// The most definitions one walk holds open.
const DEPTH: u32 = 64;

/// The lanes of a simdgroup, always 32 (`lower::dispatch`).
const LANES: u64 = 32;

/// The most a value is, in every run: a word fixed when the pipeline is made, and the most that
/// word is for any threadgroup the device takes, which is itself where the word is plain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Extent {
    most: Word,
    cap: u64,
}

impl Extent {
    /// `v` itself; `None` past a `u32`.
    fn plain(v: u64) -> Option<Extent> {
        (v <= u64::from(u32::MAX)).then_some(Extent {
            most: Word::Plain(v),
            cap: v,
        })
    }

    /// `op` of the words where the bound `cap` of its result fits a `u32`, so no word wraps.
    fn of(cap: Option<u64>, op: impl FnOnce() -> BResult<Word>) -> BResult<Option<Extent>> {
        match cap.filter(|c| *c <= u64::from(u32::MAX)) {
            Some(cap) => Ok(Some(Extent { most: op()?, cap })),
            None => Ok(None),
        }
    }

    fn add(self, mb: &mut ModuleBuilder, o: Extent) -> BResult<Option<Extent>> {
        Extent::of(self.cap.checked_add(o.cap), || self.most.add(mb, o.most))
    }

    fn mul(self, mb: &mut ModuleBuilder, o: Extent) -> BResult<Option<Extent>> {
        Extent::of(self.cap.checked_mul(o.cap), || self.most.mul(mb, o.most))
    }

    /// The bound of a value below one this bounds.
    fn below(self) -> Option<Extent> {
        match self.most {
            Word::Plain(v) => Extent::plain(v.saturating_sub(1)),
            Word::Spec(_) => Some(self),
        }
    }

    /// The bound of a quotient by the constant `d`, not 0.
    pub(crate) fn div(self, mb: &mut ModuleBuilder, d: u64) -> BResult<Option<Extent>> {
        match d {
            0 => Ok(None),
            d if d.is_power_of_two() && d.trailing_zeros() < 32 => {
                let bits = d.trailing_zeros();
                Extent::of(Some(self.cap >> bits), || self.most.shr(mb, bits))
            }
            d => Ok(Extent::plain(self.cap / d)),
        }
    }

    fn max(self, mb: &mut ModuleBuilder, o: Extent) -> BResult<Extent> {
        Ok(Extent {
            most: self.most.max(mb, o.most)?,
            cap: self.cap.max(o.cap),
        })
    }

    fn min(self, mb: &mut ModuleBuilder, o: Extent) -> BResult<Extent> {
        // One that is the lesser at every size needs no compare.
        match (self.most, o.most) {
            (Word::Plain(0), _) => Ok(self),
            (_, Word::Plain(b)) if self.cap <= b => Ok(self),
            (Word::Plain(a), _) if o.cap <= a => Ok(o),
            _ => Ok(Extent {
                most: self.most.min(mb, o.most)?,
                cap: self.cap.min(o.cap),
            }),
        }
    }
}

/// The lesser of two bounds, each of which holds alone.
fn both(mb: &mut ModuleBuilder, a: Option<Extent>, b: Option<Extent>) -> BResult<Option<Extent>> {
    match (a, b) {
        (Some(a), Some(b)) => a.min(mb, b).map(Some),
        (a, b) => Ok(a.or(b)),
    }
}

/// Whether an access lies inside its object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Inside {
    /// In every run of every pipeline.
    Always,
    /// In every run of a pipeline where this `bool` constant holds.
    Where(ConstId),
    /// The IR does not say.
    Unknown,
}

/// Whether `bytes` bytes at an offset of at most `extent` end within `end` bytes, an object that
/// holds at most `room` bytes in any pipeline.
pub(crate) fn inside(
    mb: &mut ModuleBuilder,
    extent: Option<Extent>,
    bytes: u64,
    end: ConstId,
    room: u64,
) -> BResult<Inside> {
    let Some(e) = extent else {
        return Ok(Inside::Unknown);
    };
    let end = Word::of(mb, end);
    let past = e.cap.saturating_add(bytes);
    if past > u64::from(u32::MAX) {
        return Ok(Inside::Unknown);
    }
    match (e.most, end) {
        (_, Word::Plain(end)) if past <= end => Ok(Inside::Always),
        (Word::Plain(_), Word::Plain(_)) => Ok(Inside::Unknown),
        // No length makes room for it.
        (Word::Plain(_), Word::Spec(_)) if past > room => Ok(Inside::Unknown),
        _ => {
            let last = e.most.add(mb, Word::Plain(bytes.saturating_sub(1)))?;
            last.below(mb, end).map(Inside::Where)
        }
    }
}

/// What the walks of the function being emitted have read.
#[derive(Debug, Default)]
pub(crate) struct Extents {
    /// The bounds, by instruction and lane.
    bounds: BTreeMap<(InstId, u32), Option<Extent>>,
    /// The tests on the way to each block, read at the first bound asked for.
    guards: Option<Guards>,
}

/// The most an integer of `bits` bits is, where a `u32` holds it.
fn width_max(bits: u32) -> Option<Extent> {
    match bits {
        1..=32 => Extent::plain((1u64 << bits) - 1),
        _ => None,
    }
}

/// The width of integer type `ty`, or of its lanes.
fn int_bits(cx: &EmitCx<'_>, ty: TypeId) -> Option<u32> {
    let types = cx.entry.module.types();
    let scalar = match types.get(ty)? {
        Type::Vector { elem, .. } => types.get(*elem)?,
        t => t,
    };
    match scalar {
        Type::Int(bits) => Some(u32::from(*bits)).filter(|b| (1..=64).contains(b)),
        _ => None,
    }
}

/// The bound of the byte offset pointer `p` has in the threadgroup arena, which its value lies above
/// where some pointer into the arena may be null (`local::arena_offset`): one that may be null
/// itself has none.
pub(crate) fn pointer(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    p: LocalPtr,
) -> BResult<Option<Extent>> {
    pointer_at(cx, mb, p, 0)
}

fn pointer_at(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    p: LocalPtr,
    depth: u32,
) -> BResult<Option<Extent>> {
    let id = match p {
        LocalPtr::Offset(o) => {
            let bias = (cx.plan.families.access.local.tg.as_ref()).map_or(0, |t| t.bias);
            return Ok(o
                .checked_sub(bias)
                .and_then(|o| Extent::plain(u64::from(o))));
        }
        LocalPtr::Value(id) => id,
    };
    let i = match cx.plan.values.value(id) {
        Some(Value::Arg(a)) => return Ok(region(cx, mb, a.raw())),
        Some(Value::Inst(i)) => i,
        _ => return Ok(None),
    };
    if let Some(e) = cx.extents.bounds.get(&(i, 0)) {
        return Ok(*e);
    }
    if depth >= DEPTH {
        return Ok(None);
    }
    // A pointer a loop carries is not bounded.
    cx.extents.bounds.insert((i, 0), None);
    let plan = cx.plan;
    let e = match plan.strategy(id).and_then(Strategy::access) {
        Some(AccessStrategy::Local(s)) => match s {
            LocalStrategy::Gep {
                base,
                konst,
                terms,
                limits: None,
                ..
            } => match pointer_at(cx, mb, *base, depth + 1)? {
                Some(base) => sum(cx, mb, (base, *konst), (terms, Some(i)), depth + 1)?,
                None => None,
            },
            LocalStrategy::Copy { of, .. } => pointer_at(cx, mb, *of, depth + 1)?,
            LocalStrategy::Select { t, f, .. } => {
                let t = pointer_at(cx, mb, *t, depth + 1)?;
                let f = pointer_at(cx, mb, *f, depth + 1)?;
                either(mb, t, f)?
            }
            _ => None,
        },
        _ => match cx.body.insts.get(i).map(|inst| &inst.kind) {
            Some(InstKind::Phi { incoming, .. }) => {
                let mut all: Option<Extent> = Extent::plain(0);
                for (v, _) in incoming.iter() {
                    let e = match cx.plan.values.id(*v) {
                        Some(id) => pointer_at(cx, mb, LocalPtr::Value(id), depth + 1)?,
                        None => None,
                    };
                    all = either(mb, all, e)?;
                }
                all
            }
            _ => None,
        },
    };
    cx.extents.bounds.insert((i, 0), e);
    Ok(e)
}

/// The offset of the `[[threadgroup(n)]]` region of parameter `param` in a kernel's arena, which
/// starts within the bytes the arena may take.
fn region(cx: &EmitCx<'_>, mb: &ModuleBuilder, param: u32) -> Option<Extent> {
    let shape = cx.plan.families.access.local.tg.as_ref()?;
    let regions = &cx.decl.families.access.local.tg.as_ref()?.regions;
    let (_, at) = regions.iter().find(|(p, _)| *p == param)?;
    match Word::of(mb, *at) {
        Word::Plain(v) => Extent::plain(v),
        most => Some(Extent {
            most,
            cap: shape.room.min(u64::from(u32::MAX)),
        }),
    }
}

/// The bound of the leaf `fi`, the index of the GEP that defines `ptr`, reaches: its constant leaf
/// plus each operand times the leaves its stride spans.
pub(crate) fn leaf(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    ptr: LocalPtr,
    fi: &FlatIndex,
) -> BResult<Option<Extent>> {
    let terms: Vec<_> = fi
        .terms
        .iter()
        .map(|&(v, form, per)| (v, per, form))
        .collect();
    let gep = match ptr {
        LocalPtr::Value(id) => cx.plan.values.value(id),
        LocalPtr::Offset(_) => None,
    };
    let gep = match gep {
        Some(Value::Inst(i)) => Some(i),
        _ => None,
    };
    match Extent::plain(0) {
        Some(none) => sum(cx, mb, (none, fi.leaf), (&terms, gep), 0),
        None => Ok(None),
    }
}

/// The bound of `base + konst + Σ index · stride`, each index in its form (`lower::access`'s
/// `gep_offset`, or a flat object's leaf index), read where instruction `at` runs.
fn sum(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    (base, konst): (Extent, u32),
    (terms, at): (&[(ValueId, u32, IndexForm)], Option<InstId>),
    depth: u32,
) -> BResult<Option<Extent>> {
    let mut all = match Extent::plain(u64::from(konst)) {
        Some(k) => base.add(mb, k)?,
        None => None,
    };
    for (v, stride, form) in terms {
        let Some(so_far) = all else {
            return Ok(None);
        };
        let x = index(cx, mb, (*v, *form), at, depth)?;
        let term = match (x, Extent::plain(u64::from(*stride))) {
            (Some(x), Some(stride)) => x.mul(mb, stride)?,
            _ => None,
        };
        all = match term {
            Some(t) => so_far.add(mb, t)?,
            None => None,
        };
    }
    Ok(all)
}

/// The bound of index operand `v` as its form reads it into a `u32` (`emit::index_u32`).
fn index(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    (v, form): (ValueId, IndexForm),
    at: Option<InstId>,
    depth: u32,
) -> BResult<Option<Extent>> {
    let Some(v) = cx.plan.values.value(v) else {
        return Ok(None);
    };
    let e = match at {
        Some(at) => operand(cx, mb, v, 0, at, depth)?,
        None => value(cx, mb, v, 0, depth)?,
    };
    Ok(match form {
        IndexForm::Word | IndexForm::WordZero | IndexForm::Wide => e,
        IndexForm::Narrow { bits } => e.filter(|e| e.cap < 1u64 << (bits.max(1) - 1)),
        IndexForm::Bool => None,
        IndexForm::BoolZero => Extent::plain(1),
    })
}

/// The greater of two bounds: one of them holds.
fn either(mb: &mut ModuleBuilder, a: Option<Extent>, b: Option<Extent>) -> BResult<Option<Extent>> {
    match (a, b) {
        (Some(a), Some(b)) => a.max(mb, b).map(Some),
        _ => Ok(None),
    }
}

/// The bound of lane `lane` of integer `v` (a scalar's lane is 0), read as unsigned.
fn value(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    v: Value,
    lane: u32,
    depth: u32,
) -> BResult<Option<Extent>> {
    let i = match v {
        Value::Const(_) => return Ok(literal(cx, v, lane).and_then(Extent::plain)),
        Value::Arg(a) => return builtin(cx, mb, a.raw(), lane),
        Value::Inst(i) => i,
    };
    if let Some(e) = cx.extents.bounds.get(&(i, lane)) {
        return Ok(*e);
    }
    let body = cx.body;
    let Some(inst) = body.insts.get(i) else {
        return Ok(None);
    };
    let Some(bits) = int_bits(cx, inst.ty) else {
        return Ok(None);
    };
    let whole = width_max(bits);
    if depth >= DEPTH {
        return Ok(whole);
    }
    // What a loop carries back to this definition is bounded by its type.
    cx.extents.bounds.insert((i, lane), whole);
    let e = match operation(cx, mb, (i, inst), (lane, bits), depth + 1)? {
        // Past its type the value wrapped.
        Some(e) if whole.is_none_or(|w| e.cap <= w.cap) => Some(e),
        _ => whole,
    };
    cx.extents.bounds.insert((i, lane), e);
    Ok(e)
}

/// The bound of kernel builtin parameter `param`'s lane: a thread's place in its threadgroup.
fn builtin(
    cx: &EmitCx<'_>,
    mb: &mut ModuleBuilder,
    param: u32,
    lane: u32,
) -> BResult<Option<Extent>> {
    use KernelBuiltin as K;
    let (plan, decl) = (cx.plan, cx.decl);
    let (Some(dispatch), Some(kernel)) = (&plan.dispatch, &decl.families.dispatch.kernel) else {
        return Ok(None);
    };
    let Some(p) = dispatch.params.iter().find(|p| p.param == param) else {
        return Ok(None);
    };
    let e = match p.builtin {
        K::ThreadIndexInSimdgroup => Extent::plain(LANES - 1),
        K::ThreadIndexInQuadgroup => Extent::plain(3),
        K::ThreadPositionInThreadgroup
        | K::ThreadIndexInThreadgroup
        | K::SimdgroupIndexInThreadgroup
        | K::QuadgroupIndexInThreadgroup => {
            let Some(most) = dispatch.threads else {
                return Ok(None);
            };
            let size = kernel.threadgroup();
            let threads = match (p.builtin, size.get(lane as usize)) {
                (K::ThreadPositionInThreadgroup, Some(axis)) => Word::of(mb, *axis),
                (K::ThreadPositionInThreadgroup, None) => return Ok(None),
                _ => {
                    let [x, y, z] = size.map(|c| Word::of(mb, c));
                    x.mul(mb, y)?.mul(mb, z)?
                }
            };
            let last = Extent {
                most: threads.sub(mb, Word::Plain(1))?,
                cap: u64::from(most.saturating_sub(1)),
            };
            match p.builtin {
                K::SimdgroupIndexInThreadgroup => last.div(mb, LANES)?,
                K::QuadgroupIndexInThreadgroup => last.div(mb, 4)?,
                _ => Some(last),
            }
        }
        _ => None,
    };
    // A narrower parameter holds the low bits of a grid's position or size; every other builtin's
    // value fits it.
    Ok(e.or_else(|| width_max(u32::from(p.form.bits()))))
}

/// The bound of the result of `inst`, an operation on integers `bits` wide, in lane `lane`;
/// `None` where its operands do not say, or it may wrap.
fn operation(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    (at, inst): (InstId, &Inst),
    (lane, bits): (u32, u32),
    depth: u32,
) -> BResult<Option<Extent>> {
    match &inst.kind {
        InstKind::BinOp { op, a, b, .. } => {
            let fixed = literal(cx, *b, lane);
            if let Some(e) = difference(cx, mb, at, (*op, *a, *b), (lane, bits), depth)? {
                return Ok(Some(e));
            }
            let a = operand(cx, mb, *a, lane, at, depth)?;
            let b = operand(cx, mb, *b, lane, at, depth)?;
            binary(mb, *op, (a, b), fixed, bits)
        }
        InstKind::Cast { op, v } => {
            let from = operand_ty(cx, *v).and_then(|ty| int_bits(cx, ty));
            let x = operand(cx, mb, *v, lane, at, depth)?;
            Ok(match (op, from) {
                (CastOp::ZExt | CastOp::Trunc, _) => x,
                (CastOp::SExt, Some(from)) => x.filter(|x| positive(*x, from)),
                _ => None,
            })
        }
        InstKind::Select { t, f, .. } => {
            let t = operand(cx, mb, *t, lane, at, depth)?;
            let f = operand(cx, mb, *f, lane, at, depth)?;
            either(mb, t, f)
        }
        InstKind::Freeze(v) => operand(cx, mb, *v, lane, at, depth),
        InstKind::ExtractElement { vec, idx } => match place(cx, *idx) {
            Some(lane) => operand(cx, mb, *vec, lane, at, depth),
            None => Ok(None),
        },
        InstKind::InsertElement { vec, elt, idx } => match place(cx, *idx) {
            Some(put) if put == lane => operand(cx, mb, *elt, 0, at, depth),
            Some(_) => operand(cx, mb, *vec, lane, at, depth),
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
                None => operand(cx, mb, *a, from, at, depth),
                Some(from) => operand(cx, mb, *b, from, at, depth),
            }
        }
        InstKind::Phi { incoming, .. } => merged(cx, mb, at, incoming, (lane, bits), depth),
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
                args.push(operand(cx, mb, *v, lane, at, depth)?);
            }
            match (f, args.as_slice()) {
                (MathFn::IMin(s), [a, b]) => least(mb, s, (*a, *b), bits),
                (MathFn::IMax(s), [a, b]) => greatest(mb, s, (*a, *b), bits),
                (MathFn::IClamp(s), [x, lo, hi]) => {
                    let above = greatest(mb, s, (*x, *lo), bits)?;
                    least(mb, s, (above, *hi), bits)
                }
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// The bound of lane `lane` of `v` where instruction `at` reads it: [`value`]'s, or less by a test
/// the program passed to reach `at` ([`guard::read`]).
fn operand(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    v: Value,
    lane: u32,
    at: InstId,
    depth: u32,
) -> BResult<Option<Extent>> {
    let e = value(cx, mb, v, lane, depth)?;
    guard::read(cx, mb, v, e, at, depth)
}

/// The bound of `a - b`, or of `a` plus the negative constant `b`, on integers `bits` wide, where a
/// test on the way to instruction `at` says `a` is no less than what is taken from it: `a`'s own.
fn difference(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    at: InstId,
    (op, a, b): (BinOp, Value, Value),
    (lane, bits): (u32, u32),
    depth: u32,
) -> BResult<Option<Extent>> {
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
        true => operand(cx, mb, a, lane, at, depth),
        false => Ok(None),
    }
}

/// The bound of `a op b` on integers `bits` wide, `fixed` the constant `b` is, where it is one.
fn binary(
    mb: &mut ModuleBuilder,
    op: BinOp,
    (a, b): (Option<Extent>, Option<Extent>),
    fixed: Option<u64>,
    bits: u32,
) -> BResult<Option<Extent>> {
    // A signed division, remainder or shift is the unsigned one where neither operand is negative.
    let half = 1u64 << (bits - 1);
    let (a, fixed) = match op {
        BinOp::SDiv | BinOp::SRem => (
            a.filter(|a| positive(*a, bits)),
            fixed.filter(|k| *k < half),
        ),
        BinOp::AShr => (a.filter(|a| positive(*a, bits)), fixed),
        _ => (a, fixed),
    };
    let shift = fixed.filter(|k| *k < u64::from(bits));
    match (op, a) {
        // `a | b` and `a ^ b` are at most `a + b`.
        (BinOp::Add | BinOp::Or | BinOp::Xor, Some(a)) => match b {
            Some(b) => a.add(mb, b),
            None => Ok(None),
        },
        (BinOp::Mul, Some(a)) => match b {
            Some(b) => a.mul(mb, b),
            None => Ok(None),
        },
        (BinOp::And, a) => both(mb, a, b),
        // A divisor that may be zero bounds nothing.
        (BinOp::UDiv | BinOp::SDiv, Some(a)) => match fixed {
            Some(k) => a.div(mb, k),
            None => Ok(None),
        },
        (BinOp::URem, a) | (BinOp::SRem, a @ Some(_)) => match fixed {
            Some(k) if k > 0 => both(mb, a, Extent::plain(k - 1)),
            _ => Ok(None),
        },
        (BinOp::Shl, Some(a)) => match shift.and_then(|k| Extent::plain(1 << k)) {
            Some(by) => a.mul(mb, by),
            None => Ok(None),
        },
        (BinOp::LShr | BinOp::AShr, Some(a)) => match shift {
            Some(k) => a.div(mb, 1 << k),
            None => Ok(None),
        },
        (BinOp::LShr, None) => {
            Ok(shift.and_then(|k| Extent::plain((u64::MAX >> (64 - bits)) >> k)))
        }
        _ => Ok(None),
    }
}

/// Whether an integer `bits` wide of at most `e` is not negative read as signed.
fn positive(e: Extent, bits: u32) -> bool {
    e.cap < 1u64 << (bits - 1)
}

/// The bound of the lesser of two integers `bits` wide, compared as `s` says.
fn least(
    mb: &mut ModuleBuilder,
    s: Sign,
    (a, b): (Option<Extent>, Option<Extent>),
    bits: u32,
) -> BResult<Option<Extent>> {
    match (s, a, b) {
        (Sign::Unsigned, a, b) => both(mb, a, b),
        // A negative operand is the lesser, and bounds nothing.
        (Sign::Signed, Some(a), Some(b)) if positive(a, bits) && positive(b, bits) => {
            a.min(mb, b).map(Some)
        }
        _ => Ok(None),
    }
}

/// The bound of the greater of two integers `bits` wide, compared as `s` says.
fn greatest(
    mb: &mut ModuleBuilder,
    s: Sign,
    (a, b): (Option<Extent>, Option<Extent>),
    bits: u32,
) -> BResult<Option<Extent>> {
    let known = |e: Option<Extent>| e.filter(|e| positive(*e, bits));
    match (s, known(a), known(b)) {
        (Sign::Unsigned, ..) => either(mb, a, b),
        (Sign::Signed, Some(a), Some(b)) => a.max(mb, b).map(Some),
        // One of them is not negative, so the greater is not.
        (Sign::Signed, a, b) if a.or(b).is_some() => Ok(width_max(bits - 1)),
        _ => Ok(None),
    }
}

/// The bound of phi `at`: the greatest of what its edges bring, where an edge that brings the phi
/// itself plus a constant, a counter's step, is bounded by the test it passes ([`stepped`]).
fn merged(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    at: InstId,
    incoming: &[(Value, BlockId)],
    (lane, bits): (u32, u32),
    depth: u32,
) -> BResult<Option<Extent>> {
    let mut steps = Vec::new();
    let mut start = Extent::plain(0);
    let mut from = Vec::new();
    for (v, block) in incoming {
        match step(cx, at, *v) {
            Some(by) => steps.push((*v, by, *block)),
            None => {
                let last = cx.body.blocks.get(*block).and_then(|b| b.last());
                let e = match last {
                    Some(last) => operand(cx, mb, *v, lane, last, depth)?,
                    None => value(cx, mb, *v, lane, depth)?,
                };
                start = either(mb, start, e)?;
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
            mb,
            (at, next, by, block),
            (start, first, alone),
            bits,
            depth,
        )?;
        all = either(mb, all, e)?;
    }
    Ok(all)
}

/// The constant `v` adds to phi `at`, not 0, where it is that sum.
fn step(cx: &EmitCx<'_>, at: InstId, v: Value) -> Option<u64> {
    let Value::Inst(i) = v else { return None };
    match &cx.body.insts.get(i)?.kind {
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
/// phi's block, from the edge's own test of `next` or of the phi against a bounded value. `start`
/// bounds what enters the loop, `first` is it where it is one constant, and `alone` says this is
/// the loop's one step, which a signed or an equality test needs: only then does every turn before
/// this one bound the phi.
fn stepped(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    (at, next, by, block): (InstId, Value, u64, BlockId),
    (start, first, alone): (Extent, Option<u64>, bool),
    bits: u32,
    depth: u32,
) -> BResult<Option<Extent>> {
    let body = cx.body;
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
    let tested = |v: Value| v == next || v == Value::Inst(at);
    let (pred, a, b) = match (tested(*a), tested(*b)) {
        (true, false) => (*pred, *a, *b),
        (false, true) => (swapped(*pred), *b, *a),
        _ => return Ok(None),
    };
    let pred = if passes { pred } else { negated(pred) };
    let Some(limit) = value(cx, mb, b, 0, depth)? else {
        return Ok(None);
    };
    // What the test bounds: `next`, or the phi, one step below it.
    let ahead = if a == next { 0 } else { by };
    let half = 1u64 << (bits - 1);
    let bounded = match pred {
        IntPredicate::Ult => limit.below(),
        IntPredicate::Ule | IntPredicate::Eq => Some(limit),
        // By induction no turn's value reaches a negative one: each is at most the start or the
        // limit, and one step past either is still positive.
        IntPredicate::Slt | IntPredicate::Sle
            if alone && start.cap.max(limit.cap).saturating_add(by) < half =>
        {
            match pred {
                IntPredicate::Slt => limit.below(),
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
                    Some(0) => Extent::plain(0),
                    Some(d) if d % by == 0 => Extent::plain(e - by),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    };
    match (bounded, Extent::plain(ahead)) {
        (Some(e), Some(ahead)) => e.add(mb, ahead),
        _ => Ok(None),
    }
}

/// `pred` with its operands exchanged.
pub(super) fn swapped(pred: IntPredicate) -> IntPredicate {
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
fn literal(cx: &EmitCx<'_>, v: Value, lane: u32) -> Option<u64> {
    let Value::Const(c) = v else { return None };
    let consts = cx.entry.module.consts();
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
fn place(cx: &EmitCx<'_>, v: Value) -> Option<u32> {
    literal(cx, v, 0).and_then(|v| u32::try_from(v).ok())
}

/// The type of operand `v`; `None` for a parameter, whose lanes its builtin gives.
fn operand_ty(cx: &EmitCx<'_>, v: Value) -> Option<TypeId> {
    match v {
        Value::Inst(i) => cx.body.insts.get(i).map(|i| i.ty),
        Value::Const(c) => cx.entry.module.consts().get(c).map(|c| c.ty),
        Value::Arg(_) => None,
    }
}

/// The lanes of vector operand `v`.
fn lanes_of(cx: &EmitCx<'_>, v: Value) -> Option<u32> {
    match cx.entry.module.types().get(operand_ty(cx, v)?)? {
        Type::Vector { len, .. } => Some(*len),
        _ => None,
    }
}

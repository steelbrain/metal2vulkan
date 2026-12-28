//! Unsigned differences that a program puts 0 in the place of.
//!
//! Mesa's compilers make a saturating difference of `a < b ? 0 : a - b` (`nir_opt_algebraic`),
//! after they have joined branches, variables and vectors of their own, so of any such shape a
//! program writes. The compiler for Intel's GPUs answers it, up to Mesa 26.3.3 at least, at a cost
//! to other values: `brw_lower_sub_sat` writes a comparison of its own for it at 16 and 32 lanes,
//! whose flag no other pass knows of, and a condition worked out before it and read behind it, by a
//! choice, a branch or a discard, then goes by `a > b`.
//!
//! Metal's compiler writes most of them as `llvm.usub.sat`, lowered as `max(a, b) - b`
//! (`math::int_fn`), which no rule of Mesa's takes for one. It leaves a difference beside other
//! work in a branch, those of 8 and 16 bits and all of a library built without optimization.
//! [`plan`] marks each difference that may become part of the shape, and it is computed as
//! `-(b - a)`, the same number for every `a` and `b`, which no rule of Mesa's writes as `a - b`. So
//! a mark needs no proof: it is set where
//!
//! - the function compares the same two values, unsigned, in either order ([`Sources`]), and
//! - the difference may be chosen where the other value is 0, joined with it, a factor or one side
//!   of an `and`, or is stored: by itself, or as one of a choice, of a join or of a vector.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::mem::discriminant;

use crate::air::ir::{
    BinOp as AirBin, Body, CastOp, Const, InstId, InstKind, IntPredicate, Module, Value,
};
use crate::budget::Meter;
use crate::error::Error;
use crate::lower::select::SelectCx;

/// The instructions a value is followed through at most to tell where it comes from.
const REACH: u32 = 24;

/// The differences of `cx`'s body to compute as `-(b - a)`.
pub fn plan(cx: &SelectCx<'_>, m: &mut Meter) -> Result<BTreeSet<InstId>, Error> {
    let body = cx.body;
    let module = &cx.entry.module;
    let mut compared = Vec::new();
    let mut differences = Vec::new();
    for (at, inst) in body.insts.iter() {
        m.tick(1)?;
        match inst.kind {
            InstKind::ICmp { pred, a, b } if unsigned(pred) => compared.push((a, b)),
            InstKind::BinOp {
                op: AirBin::Sub,
                a,
                b,
                ..
            } => differences.push((at, a, b)),
            _ => {}
        }
    }
    if compared.is_empty() || differences.is_empty() {
        return Ok(BTreeSet::new());
    }
    let sources = Sources::of(body, m)?;
    let pairs = |m: &mut Meter, a, b| -> Result<Vec<[u64; 2]>, Error> {
        let lanes = [a, b].map(|v| lanes(body, v));
        let [a, b] = lanes.map(|lanes| lanes.into_iter().map(|v| sources.of_value(v)));
        let b: Vec<u64> = b.collect();
        let pairs = a.flat_map(|a| b.iter().map(move |&b| [a.min(b), a.max(b)]));
        let pairs: Vec<[u64; 2]> = pairs.collect();
        m.tick(u32::try_from(pairs.len()).map_or(u32::MAX, |n| n.saturating_mul(2 * REACH)))?;
        Ok(pairs)
    };
    let mut known = BTreeSet::new();
    for (a, b) in compared {
        known.extend(pairs(m, a, b)?);
    }
    let mut shared = BTreeSet::new();
    for (at, a, b) in differences {
        if pairs(m, a, b)?.iter().any(|pair| known.contains(pair)) {
            shared.insert(at);
        }
    }
    if !shared.is_empty() {
        let beside = beside_zero(body, module, m)?;
        shared.retain(|at| beside.contains(at));
    }
    Ok(shared)
}

/// Whether `pred` compares unsigned numbers by order.
fn unsigned(pred: IntPredicate) -> bool {
    use IntPredicate as P;
    matches!(pred, P::Ugt | P::Uge | P::Ult | P::Ule)
}

/// `v` and, where the function puts a vector `v` together of numbers, those numbers.
fn lanes(body: &Body, v: Value) -> Vec<Value> {
    let mut lanes = vec![v];
    let mut left = vec![v];
    for _ in 0..REACH {
        let Some(v) = left.pop() else { break };
        let Value::Inst(at) = v else { continue };
        match body.insts.get(at).map(|i| &i.kind) {
            Some(&InstKind::InsertElement { vec, elt, .. }) => {
                lanes.push(elt);
                left.push(vec);
            }
            Some(&InstKind::ShuffleVector { a, b, .. }) => left.extend([a, b]),
            Some(&InstKind::Cast { v, .. } | &InstKind::Freeze(v)) => left.push(v),
            _ => {}
        }
    }
    lanes
}

/// Where the values of a body come from.
struct Sources<'a> {
    body: &'a Body,
    /// The one value each variable of the function is ever given, or none where it is given
    /// several.
    given: BTreeMap<InstId, Option<Value>>,
}

impl<'a> Sources<'a> {
    fn of(body: &'a Body, m: &mut Meter) -> Result<Sources<'a>, Error> {
        let mut given = BTreeMap::new();
        for inst in body.insts.values() {
            m.tick(1)?;
            if let InstKind::Store { val, ptr, .. } = inst.kind {
                if let Some(at) = variable(body, ptr) {
                    let whole = (ptr == Value::Inst(at)).then_some(val);
                    given.entry(at).and_modify(|v| *v = None).or_insert(whole);
                }
            }
        }
        Ok(Sources { body, given })
    }

    /// A number that two values share where they are read or worked out the same way: from the same
    /// places by the same steps, a conversion, a copy through a variable and which lane of a vector
    /// it is left out. Two values that differ may share one: a mark needs no proof.
    fn of_value(&self, v: Value) -> u64 {
        let mut of = DefaultHasher::new();
        let mut left = vec![v];
        for _ in 0..REACH {
            let Some(v) = left.pop() else { break };
            let kind = match v {
                Value::Inst(at) => self.body.insts.get(at).map(|i| &i.kind),
                _ => None,
            };
            match kind {
                Some(
                    &InstKind::Cast { v, .. }
                    | &InstKind::Freeze(v)
                    | &InstKind::ExtractElement { vec: v, .. },
                ) => left.push(v),
                Some(kind @ &InstKind::Load { ptr, .. }) => {
                    let held = match ptr {
                        Value::Inst(at) => self.given.get(&at).copied().flatten(),
                        _ => None,
                    };
                    match held {
                        Some(held) => left.push(held),
                        None => {
                            discriminant(kind).hash(&mut of);
                            left.push(ptr);
                        }
                    }
                }
                Some(
                    kind @ (InstKind::BinOp { .. }
                    | InstKind::Gep { .. }
                    | InstKind::ExtractValue { .. }),
                ) => {
                    discriminant(kind).hash(&mut of);
                    if let InstKind::BinOp { op, .. } = kind {
                        op.hash(&mut of);
                    }
                    if let InstKind::ExtractValue { indices, .. } = kind {
                        indices.hash(&mut of);
                    }
                    kind.for_each_value(|v| left.push(v));
                }
                _ => v.hash(&mut of),
            }
        }
        left.hash(&mut of);
        of.finish()
    }
}

/// The variable of the function that `ptr` points into.
fn variable(body: &Body, mut ptr: Value) -> Option<InstId> {
    for _ in 0..REACH {
        let Value::Inst(at) = ptr else { return None };
        ptr = match body.insts.get(at)?.kind {
            InstKind::Alloca { .. } => return Some(at),
            InstKind::Gep { base, .. } => base,
            InstKind::Cast {
                op: CastOp::Bitcast,
                v,
            } => v,
            _ => return None,
        };
    }
    None
}

/// The instructions whose value may stand where the other one is 0: chosen against it, joined with
/// it, multiplied or masked by it, or stored; and each that such a one converts, chooses, joins or
/// holds in a vector.
fn beside_zero(body: &Body, module: &Module, m: &mut Meter) -> Result<BTreeSet<InstId>, Error> {
    let none = |v: Value| match v {
        Value::Const(c) => {
            let zero = |c| matches!(module.consts().get(c).map(|c| &c.value), Some(Const::Null));
            zero(c) || module.int(v) == Some(0)
        }
        _ => false,
    };
    let mut left = Vec::new();
    for inst in body.insts.values() {
        m.tick(1)?;
        match &inst.kind {
            &InstKind::Select { t, f, .. } if none(t) || none(f) => left.extend([t, f]),
            InstKind::Phi { incoming, .. } if incoming.iter().any(|&(v, _)| none(v)) => {
                left.extend(incoming.iter().map(|&(v, _)| v));
            }
            &InstKind::BinOp {
                op: AirBin::Mul | AirBin::And,
                a,
                b,
                ..
            } => left.extend([a, b]),
            &InstKind::Store { val, .. } => left.push(val),
            _ => {}
        }
    }
    let mut beside = BTreeSet::new();
    while let Some(v) = left.pop() {
        let Value::Inst(at) = v else { continue };
        m.tick(1)?;
        if !beside.insert(at) {
            continue;
        }
        let Some(inst) = body.insts.get(at) else {
            continue;
        };
        match inst.kind {
            InstKind::Cast { .. }
            | InstKind::Freeze(_)
            | InstKind::Select { .. }
            | InstKind::Phi { .. }
            | InstKind::InsertElement { .. }
            | InstKind::ShuffleVector { .. }
            | InstKind::ExtractElement { .. } => inst.kind.for_each_value(|v| left.push(v)),
            _ => {}
        }
    }
    Ok(beside)
}

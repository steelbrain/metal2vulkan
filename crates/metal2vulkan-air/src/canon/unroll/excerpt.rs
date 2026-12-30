//! The loops a round would unroll, alone in a body of their own.
//!
//! Unrolling an entry's loops for the branches their counters decide is worth it only where the
//! entry comes out no larger, and most entries whose copies cost more than they save show it in
//! those loops alone. [`larger`] copies the planned loops into an excerpt, one after another, runs
//! every round on it as on the entry, each with its SCCP, and compares the excerpt's size before
//! and after. An entry of a few hundred thousand instructions then pays for its loops, not for a
//! new SCCP of all of it after each round.
//!
//! In the excerpt, a value from outside a loop is a parameter, which only the run knows, and each
//! loop is followed by a block that stores every value of it that live code outside reads. The
//! rest of the entry is the same with the copies and without them, so the excerpt's two sizes
//! differ by what the entry's would, unless what the loops give or read changes the rest.
//! Then the excerpt answers nothing, and the entry's own trial does:
//!
//! - a loop has a second way out, whose block the copies may leave unreached;
//! - a value the loop reads is a choice among constants, which SCCP keeps as such a choice;
//! - a loop around it may be unrolled once this one is: its exits read a value of this one, or
//!   its runs are decided already;
//! - after the rounds, a value stored after a loop is a constant, which the entry's code would fold
//!   with, or a value the loops read is read no more, whose computation would go.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::{Budget, Meter};
use crate::error::Error;
use crate::graph::LoopId;
use crate::ir::{ArgIdx, BlockId, Body, Idx, Inst, InstId, InstKind, ModuleParts, Type, Value};

use super::super::fold::Folder;
use super::super::rewrite::{filled, invariant, scoped, unread_values};
use super::super::Known;
use super::{at, at_mut, counts, live_size, rounds, runs, shape, Cx, Plan, NONE, SLICE, TRIPS};

/// Whether the rounds of unrolling that begin with `plans` leave the entry larger than it is, told
/// from the planned loops alone (the module docs). `false` where they do not tell. `grown` counts
/// the instructions the entry's rounds added before.
pub(super) fn larger(
    cx: &Cx<'_>,
    plans: &[Plan],
    parts: &mut ModuleParts,
    (known, grown): (Known<'_>, u64),
    m: &mut Meter,
) -> Result<bool, Error> {
    let Some(alone) = scoped(m, |m, held| excerpt(cx, plans, parts, m, held))? else {
        return Ok(false);
    };
    let before = size(&alone, m)?;
    let trial = rounds(&alone, parts, (known, None), grown, m)?;
    alone.release(m);
    // What the copies read of undefined constants is the entry's only where they stay.
    let Some((unrolled, _)) = trial else {
        return Ok(false);
    };
    let after = size(&unrolled, m)?;
    let decided = unrolled.insts.values().any(|inst| {
        matches!(inst.kind, InstKind::Store { val: Value::Const(_), ptr, .. } if ptr == SINK)
    });
    unrolled.release(m);
    Ok(!decided && before.1.is_subset(&after.1) && after.0 > before.0)
}

/// Whether the rounds of unrolling over all of `body` leave it larger, as [`larger`] says of it: what
/// a debug build holds each such answer to, on a copy of `parts` and a meter of its own.
pub(super) fn whole_is_larger(
    body: &Body,
    parts: &ModuleParts,
    (known, grown): (Known<'_>, u64),
) -> bool {
    let m = &mut Meter::with_caps(&Budget::default(), u64::MAX, u64::MAX);
    let before = live_size(body, m).ok();
    let whole = rounds(body, &mut parts.clone(), (known, None), grown, m);
    matches!(whole, Ok(Some((whole, _))) if live_size(&whole, m).ok() > before)
}

/// The address the excerpt stores to, of a parameter no loop reads.
const SINK: Value = Value::Arg(ArgIdx::new(0));

/// The size of `body` ([`super::live_size`]) and the parameters its live code reads.
fn size(body: &Body, m: &mut Meter) -> Result<(usize, BTreeSet<ArgIdx>), Error> {
    scoped(m, |m, held| {
        let unread = unread_values(body, m, held)?;
        let mut args = BTreeSet::new();
        let mut live = 0;
        for (inst, _) in (body.insts.values().zip(&unread)).filter(|(_, &unread)| !unread) {
            live += usize::from(counts(&inst.kind));
            inst.kind.for_each_value(|v| {
                if let Value::Arg(a) = v {
                    args.insert(a);
                }
            });
        }
        Ok((live, args))
    })
}

/// The excerpt of the loops `plans` (the module docs), or `None` where they alone do not tell what
/// the entry becomes.
fn excerpt(
    cx: &Cx<'_>,
    plans: &[Plan],
    parts: &mut ModuleParts,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Body>, Error> {
    let body = cx.body;
    // The plan of each block of a loop.
    let mut owner = filled(m, held, body.blocks.len(), NONE)?;
    for (plan, p) in plans.iter().zip(0u32..) {
        for &b in &plan.order {
            m.tick(1)?;
            *at_mut(&mut owner, b.index())? = p;
        }
    }
    let of = |i: InstId| cx.block_of(i).and_then(|b| at(&owner, b.index()));
    for (plan, p) in plans.iter().zip(0u32..) {
        let outside = |&s: &BlockId| at(&owner, s.index()).is_ok_and(|q| q != p);
        let mut ways = [plan.header, plan.latch]
            .into_iter()
            .flat_map(|b| body.successors(b).map(move |s| (b, s)))
            .filter(|(_, s)| outside(s));
        if ways.any(|way| way != plan.exit) || around(cx, plan, parts, &of, m)? {
            return Ok(None);
        }
    }
    // The values of the loops that live code outside them reads: each loop's, in order.
    let unread = unread_values(body, m, held)?;
    let mut given: Vec<BTreeSet<InstId>> = vec![BTreeSet::new(); plans.len()];
    for (b, block) in body.blocks.iter() {
        let here = at(&owner, b.index())?;
        m.tick(u32::try_from(block.len()).unwrap_or(u32::MAX))?;
        for i in block
            .inst_ids()
            .filter(|i| unread.get(i.index()) == Some(&false))
        {
            let Some(inst) = body.insts.get(i) else {
                continue;
            };
            inst.kind.for_each_value(|v| {
                if let Value::Inst(i) = v {
                    let from = of(i).ok().filter(|&q| q != here);
                    if let Some(set) = from.and_then(|q| given.get_mut(q as usize)) {
                        set.insert(i);
                    }
                }
            });
        }
    }
    // The new ids: the first block's branch, then each loop's blocks and the block after it.
    let mut insts = filled(m, held, body.insts.len(), NONE)?;
    let mut blocks = filled(m, held, body.blocks.len(), NONE)?;
    let (mut ni, mut nb) = (1u32, 1u32);
    let mut after = Vec::with_capacity(plans.len());
    for (plan, given) in plans.iter().zip(&given) {
        for &b in &plan.order {
            *at_mut(&mut blocks, b.index())? = nb;
            nb += 1;
            for i in body.blocks.get(b).into_iter().flat_map(|b| b.inst_ids()) {
                *at_mut(&mut insts, i.index())? = ni;
                ni += 1;
            }
        }
        after.push(BlockId::new(nb));
        nb += 1;
        ni += 1 + u32::try_from(given.len()).map_err(|_| invariant("values of a loop"))?;
    }
    let br = |plan: Option<&Plan>| -> Result<InstKind, Error> {
        Ok(match plan {
            Some(next) => InstKind::Br {
                dest: BlockId::new(at(&blocks, next.header.index())?),
                hints: None,
            },
            None => InstKind::Ret(None),
        })
    };
    let void = parts.types.intern(Type::Void, m)?;
    let mut args = Args::default();
    let mut out = Body::with_capacity(ni as usize, nb as usize, m)?;
    let mut fits = true;
    let start = out.next_inst()?;
    let kind = br(plans.first())?;
    out.push_inst(Inst { ty: void, kind }, m)?;
    out.push_block(start, None, m)?;
    let mut entered = BlockId::new(0);
    for (p, (plan, given)) in plans.iter().zip(&given).enumerate() {
        let after = *after.get(p).ok_or_else(|| invariant("plans"))?;
        let mut value = |v: Value| -> Result<Value, Error> {
            if let Value::Inst(i) = v {
                if of(i)? as usize == p {
                    return Ok(Value::Inst(InstId::new(at(&insts, i.index())?)));
                }
                fits &= !chosen(body, i);
            }
            args.of(v)
        };
        let block = |b: BlockId, else_: BlockId| -> Result<BlockId, Error> {
            Ok(match at(&owner, b.index())? as usize == p {
                true => BlockId::new(at(&blocks, b.index())?),
                false => else_,
            })
        };
        for &b in &plan.order {
            let start = out.next_inst()?;
            for (_, inst) in body.block_insts(b) {
                m.tick(1)?;
                let mut inst = inst.clone();
                if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                    for (_, from) in incoming.iter_mut() {
                        *from = block(*from, entered)?;
                    }
                }
                inst.kind.try_map_values(&mut value)?;
                inst.kind.try_map_successors(|b| block(b, after))?;
                out.push_inst(inst, m)?;
            }
            out.push_block(start, None, m)?;
        }
        let start = out.next_inst()?;
        for &i in given {
            let kind = InstKind::Store {
                val: value(Value::Inst(i))?,
                ptr: SINK,
                align: None,
                volatile: false,
                atomic: None,
            };
            out.push_inst(Inst { ty: void, kind }, m)?;
        }
        let kind = br(plans.get(p + 1))?;
        out.push_inst(Inst { ty: void, kind }, m)?;
        entered = out.push_block(start, None, m)?;
    }
    if !fits {
        out.release(m);
        return Ok(None);
    }
    Ok(Some(out))
}

/// The parameters of an excerpt: one for each value from outside a loop, after [`SINK`]'s.
#[derive(Default)]
struct Args(BTreeMap<(bool, u32), u32>);

impl Args {
    /// What `v`, a constant or a value from outside a loop, is in the excerpt.
    fn of(&mut self, v: Value) -> Result<Value, Error> {
        let key = match v {
            Value::Const(_) => return Ok(v),
            Value::Arg(a) => (false, a.raw()),
            Value::Inst(i) => (true, i.raw()),
        };
        let next = u32::try_from(self.0.len() + 1).map_err(|_| invariant("parameters"))?;
        Ok(Value::Arg(ArgIdx::new(*self.0.entry(key).or_insert(next))))
    }
}

/// Whether SCCP may hold instruction `i` of `body` to one of a few constants, or to a constant's
/// address: a PHI or `select` among constants, or an operation on constants alone.
fn chosen(body: &Body, i: InstId) -> bool {
    let constant = |v: &Value| matches!(v, Value::Const(_));
    match body.insts.get(i).map(|inst| &inst.kind) {
        Some(InstKind::Phi { incoming, .. }) => incoming.iter().all(|(v, _)| constant(v)),
        Some(InstKind::Select { t, f, .. }) => constant(t) && constant(f),
        Some(InstKind::Load { .. } | InstKind::Alloca { .. } | InstKind::Call(_)) | None => false,
        Some(kind) => {
            let mut all = true;
            kind.for_each_value(|v| all &= constant(&v));
            all
        }
    }
}

/// Whether a loop around the one of `plan` may be unrolled once that one is: its runs are decided
/// already, or its exits or its counters read a value of a loop of the excerpt, which `of` names.
fn around(
    cx: &Cx<'_>,
    plan: &Plan,
    parts: &mut ModuleParts,
    of: &impl Fn(InstId) -> Result<u32, Error>,
    m: &mut Meter,
) -> Result<bool, Error> {
    let mut l = cx.forest.loop_of_header(plan.header);
    while let Some(outer) = l.and_then(|l| cx.forest.parent(l)) {
        l = Some(outer);
        let Some(s) = shape(cx, outer, m)? else {
            continue;
        };
        let exits = [s.header_exit, s.latch_exit].into_iter().flatten();
        let work = exits.map(|(c, ..)| c).chain(s.phis.iter().map(|p| p.2));
        let reads = reads_a_loop(cx, outer, work.collect(), of, m)?;
        let mut folder = Folder::new((&parts.types, &parts.data_layout), &mut parts.consts);
        let globals = &parts.globals;
        let may =
            reads || runs(cx, outer, &s, (&mut folder, globals), TRIPS, m, |_, _| {})?.is_some();
        s.release(m);
        if may {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether one of the values `work`, or one that loop `l` computes it from, is of a loop of the
/// excerpt; `true` past [`SLICE`] values too.
fn reads_a_loop(
    cx: &Cx<'_>,
    l: LoopId,
    mut work: Vec<Value>,
    of: &impl Fn(InstId) -> Result<u32, Error>,
    m: &mut Meter,
) -> Result<bool, Error> {
    let mut seen = BTreeSet::new();
    while let Some(v) = work.pop() {
        m.tick(1)?;
        let Value::Inst(i) = v else {
            continue;
        };
        if of(i)? != NONE || seen.len() > SLICE as usize {
            return Ok(true);
        }
        if cx.forest.contains(l, cx.block_of(i)?) && seen.insert(i) {
            if let Some(inst) = cx.body.insts.get(i) {
                inst.kind.for_each_value(|v| work.push(v));
            }
        }
    }
    Ok(false)
}

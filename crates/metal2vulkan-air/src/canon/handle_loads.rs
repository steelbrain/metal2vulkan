//! One load whose bits are a texture's or a sampler's in one place and an address in another.
//!
//! A program that finds at run time what lies at a place of a buffer reads it as each kind it may be
//! (`heap[k]` as a texture and as a pointer), and Metal's compiler makes the two loads one, whose
//! value a texture operation takes, as it is or converted, and an access goes through. Lowering
//! follows a handle and an address each its own way, by what the load that reads it is.
//!
//! [`expand`] gives such a load's operations a load of their own of the same bytes beside it: one for
//! the textures, one for the samplers, and the first for everything else. A PHI or a `select` between
//! them is of the kind its own uses are; one of two kinds keeps the first load.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{HandleKind, Operand};
use crate::ir::{Body, Callee, CastOp, FuncId, Inst, InstId, InstKind, ModuleParts, TypeId, Value};

use super::pieces::STEPS;
use super::rewrite::{entry_params, expand as rebuild, invariant, scoped, Becomes};

/// What reads a load's bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Texture,
    Sampler,
    /// Something goes through it, or computes with its bits.
    Address,
}

/// What reads the bits of each load, and of each PHI, `select` and `freeze` that moves them.
type Uses = BTreeMap<InstId, BTreeSet<Kind>>;

/// A load of its own: the load it stands beside, the kind of what takes it, and its type.
type Own = (InstId, Kind, TypeId);

/// The instruction whose bits `v` is, as they are or converted.
fn whole(body: &Body, mut v: Value) -> Option<(InstId, &InstKind)> {
    for _ in 0..STEPS {
        let Value::Inst(i) = v else { return None };
        v = match &body.insts.get(i)?.kind {
            InstKind::Cast {
                op: CastOp::Bitcast | CastOp::IntToPtr | CastOp::PtrToInt,
                v,
            } => *v,
            kind => return Some((i, kind)),
        };
    }
    None
}

/// The load whose bits `v` is, as it is or converted.
fn loaded(body: &Body, v: Value) -> Option<InstId> {
    whole(body, v)
        .filter(|(_, kind)| matches!(kind, InstKind::Load { atomic: None, .. }))
        .map(|(i, _)| i)
}

/// Whether an instruction only moves the values of [`moved`].
fn moves(kind: &InstKind) -> bool {
    matches!(
        kind,
        InstKind::Phi { .. } | InstKind::Select { .. } | InstKind::Freeze(_)
    )
}

/// The values a PHI, a `select` or a `freeze` moves.
fn moved(kind: &InstKind) -> Vec<Value> {
    match kind {
        InstKind::Phi { incoming, .. } => incoming.iter().map(|(v, _)| *v).collect(),
        InstKind::Select { t, f, .. } => vec![*t, *f],
        InstKind::Freeze(v) => vec![*v],
        _ => Vec::new(),
    }
}

/// The place of the `at`-th of [`moved`].
fn moved_at(kind: &mut InstKind, at: usize) -> Option<&mut Value> {
    match (kind, at) {
        (InstKind::Phi { incoming, .. }, at) => incoming.get_mut(at).map(|(v, _)| v),
        (InstKind::Select { t: v, .. }, 0)
        | (InstKind::Select { f: v, .. }, 1)
        | (InstKind::Freeze(v), 0) => Some(v),
        _ => None,
    }
}

/// The operands of `inst` that are a texture or a sampler, each by its place among a call's.
fn handles(inst: &Inst) -> Vec<(usize, Kind, Value)> {
    let InstKind::Call(call) = &inst.kind else {
        return Vec::new();
    };
    let Callee::Air { op, .. } = &call.callee else {
        return Vec::new();
    };
    let signature = op.signature();
    (signature.params().iter().zip(&call.args).enumerate())
        .filter_map(|(at, (operand, &v))| {
            let kind = match operand {
                Operand::Handle(HandleKind::Texture(_)) => Kind::Texture,
                Operand::Handle(HandleKind::Sampler) => Kind::Sampler,
                _ => return None,
            };
            Some((at, kind, v))
        })
        .collect()
}

/// Note that `v` is used as `kind`, and what it moves with it.
fn used(
    (body, uses): (&Body, &mut Uses),
    (v, kind): (Value, Kind),
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    let mut pending = vec![v];
    while let Some(v) = pending.pop() {
        m.tick(1)?;
        let Some((id, from)) = whole(body, v) else {
            continue;
        };
        let through = moves(from);
        if !(through || matches!(from, InstKind::Load { atomic: None, .. })) {
            continue;
        }
        if !uses.contains_key(&id) {
            m.hold::<(InstId, BTreeSet<Kind>)>(held, 2)?;
        }
        if uses.entry(id).or_default().insert(kind) && through {
            pending.extend(moved(from));
        }
    }
    Ok(())
}

/// Give each such load's operations their own in the body of entry `func` (module docs).
pub(super) fn expand(parts: &mut ModuleParts, func: FuncId, m: &mut Meter) -> Result<(), Error> {
    scoped(m, |m, held| {
        let types = entry_params(parts, func)?;
        let body = (parts.funcs.get(func))
            .and_then(|f| f.body.as_deref())
            .ok_or_else(|| invariant("the entry has no body"))?;
        let mut uses = Uses::new();
        for (_, inst) in body.insts.iter() {
            m.tick(1)?;
            for (_, kind, v) in handles(inst) {
                used((body, &mut uses), (v, kind), m, held)?;
            }
        }
        if uses.is_empty() {
            return Ok(());
        }
        for (_, inst) in body.insts.iter() {
            m.tick(1)?;
            let mut through = Vec::new();
            match &inst.kind {
                // Moved, whole.
                InstKind::Cast { .. } | InstKind::InsertValue { .. } | InstKind::Ret(_) => {}
                InstKind::Select { c, .. } => through.push(*c),
                kind if moves(kind) => {}
                InstKind::Store { ptr, .. } => through.push(*ptr),
                InstKind::Call(call) => {
                    let handles = handles(inst);
                    through.extend(
                        (call.args.iter().enumerate())
                            .filter(|(at, _)| handles.iter().all(|(handle, _, _)| handle != at))
                            .map(|(_, v)| *v),
                    );
                }
                kind => kind.for_each_value(|v| through.push(v)),
            }
            for v in through {
                used((body, &mut uses), (v, Kind::Address), m, held)?;
            }
        }
        // The load of its own that takes the place of `v` where it is used as `kind`.
        let own_of = |v: Value, kind: Kind| -> Option<Own> {
            let load =
                loaded(body, v).filter(|load| uses.get(load).is_some_and(|k| k.len() > 1))?;
            Some((load, kind, body.value_ty(&parts.consts, types, v)?))
        };
        // The kind of handle a PHI, a `select` or a `freeze` moves alone.
        let moves_alone = |id: InstId, inst: &Inst| {
            let kinds = uses.get(&id).filter(|_| moves(&inst.kind))?;
            let first = kinds.first().filter(|k| **k != Kind::Address)?;
            (kinds.len() == 1).then_some(*first)
        };
        let mut wanted: BTreeMap<InstId, BTreeSet<(Kind, TypeId)>> = BTreeMap::new();
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let mut taken: Vec<(Kind, Value)> =
                handles(inst).into_iter().map(|(_, k, v)| (k, v)).collect();
            if let Some(kind) = moves_alone(id, inst) {
                taken.extend(moved(&inst.kind).into_iter().map(|v| (kind, v)));
            }
            for (load, kind, ty) in taken.into_iter().filter_map(|(kind, v)| own_of(v, kind)) {
                if wanted.entry(load).or_default().insert((kind, ty)) {
                    m.hold::<(InstId, BTreeSet<(Kind, TypeId)>)>(held, 2)?;
                }
            }
        }
        if wanted.is_empty() {
            return Ok(());
        }
        // The loads made, and the operands of each new PHI, `select` and `freeze` to be one of them,
        // which a loop may make after it.
        let mut made: (BTreeMap<Own, Value>, Vec<(InstId, usize, Own)>) = Default::default();
        let mut body = rebuild(
            body,
            &mut made,
            |(own, later), out, (id, inst), renamed, m| {
                if let Some(of) = wanted.get(&id) {
                    let kind = renamed.kind(&inst.kind);
                    for &(of, ty) in of {
                        let mut kind = kind.clone();
                        // Said of the integers it was loaded as.
                        if let InstKind::Load { range, .. } = &mut kind {
                            *range = None;
                        }
                        let load = out.push_inst(Inst { ty, kind }, m)?;
                        own.insert((id, of, ty), Value::Inst(load));
                    }
                    let first = out.push_inst(Inst { ty: inst.ty, kind }, m)?;
                    return Ok(Becomes::Value(Value::Inst(first)));
                }
                let mut kind = renamed.kind(&inst.kind);
                let ty = inst.ty;
                if let Some(of) = moves_alone(id, inst) {
                    let new = out.push_inst(Inst { ty, kind }, m)?;
                    let taken = moved(&inst.kind).into_iter().enumerate();
                    later.extend(taken.filter_map(|(at, v)| Some((new, at, own_of(v, of)?))));
                    return Ok(Becomes::Value(Value::Inst(new)));
                }
                let taken: Vec<_> = (handles(inst).into_iter())
                    .filter_map(|(at, kind, v)| Some((at, *own.get(&own_of(v, kind)?)?)))
                    .collect();
                if taken.is_empty() {
                    return Ok(Becomes::Itself);
                }
                if let InstKind::Call(call) = &mut kind {
                    for (at, v) in taken {
                        if let Some(arg) = call.args.get_mut(at) {
                            *arg = v;
                        }
                    }
                }
                Ok(Becomes::Value(Value::Inst(
                    out.push_inst(Inst { ty, kind }, m)?,
                )))
            },
            m,
        )?;
        let (own, later) = made;
        for (id, place, of) in later {
            m.tick(1)?;
            let place = (body.insts.get_mut(id)).and_then(|i| moved_at(&mut i.kind, place));
            let (Some(place), Some(&load)) = (place, own.get(&of)) else {
                return Err(invariant("a load of its own that was not made"));
            };
            *place = load;
        }
        let f = (parts.funcs.get_mut(func)).ok_or_else(|| invariant("entry out of range"))?;
        f.set_body(body, m);
        Ok(())
    })
}

//! A thread's own variables that calls take the address of, once the calls have merged.
//!
//! Two calls that pass different variables of one type can still be one call: it takes the address of
//! a variable of its own, which each caller fills from its own variable before the call, and empties
//! into it after. That holds where nothing but the call can reach the caller's variable meanwhile:
//! its address goes to loads, to stores, to comparisons and to calls alone, and to each call once.
//! A comparison gives a truth value, from which no address comes back, and the function called sees
//! the copy's address in place of the variable's, different from every other it is given either way.
//! An address made a number falls under every other use, which leaves the variable as it is.
//!
//! The copy goes by the elements of the variable's type. That is the whole variable only where they
//! leave no byte of it out ([`whole`]): a union has the type of one member, and another may keep
//! data in the bytes between that one's elements or behind them.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::canon::draft::{int, Draft};
use crate::canon::rewrite::hold;
use crate::error::Error;
use crate::graph::Cfg;
use crate::ir::{AddrSpace, BlockId, Body, Callee, Const, InstId, InstKind};
use crate::ir::{ModuleParts, Type, TypeId, TypeLayouts, Value};

/// The most loads a caller's variable is copied by.
const LEAVES: usize = 16;

/// The element of a type its indices lead to, and the element's own type.
type Leaf = (Vec<u64>, TypeId);

/// Whether a thread's own memory holds values of `ty` as they are: whole numbers and floats of whole
/// bytes, and vectors of them.
pub(super) fn holds(ty: TypeId, parts: &ModuleParts) -> bool {
    let number = |ty: TypeId| match parts.types.get(ty) {
        Some(Type::Int(bits)) => matches!(bits, 8 | 16 | 32 | 64),
        other => matches!(other, Some(Type::Half | Type::Float | Type::Double)),
    };
    match parts.types.get(ty) {
        Some(Type::Vector { elem, .. }) => number(*elem),
        _ => number(ty),
    }
}

/// The elements a variable of type `ty` is copied by; `None` past [`LEAVES`] of them, or where one is
/// not a value memory holds as it is.
fn leaves(ty: TypeId, parts: &ModuleParts) -> Option<Vec<Leaf>> {
    let mut out = Vec::new();
    let mut open: Vec<Leaf> = vec![(Vec::new(), ty)];
    while let Some((at, ty)) = open.pop() {
        let mut inner = |n: u64, ty: TypeId| {
            let mut at = at.clone();
            at.push(n);
            open.push((at, ty));
        };
        match parts.types.get(ty)? {
            Type::Struct { fields, .. } if fields.len() <= LEAVES => {
                (0u64..).zip(fields).for_each(|(n, &ty)| inner(n, ty));
            }
            Type::Array { elem, len } if *len <= LEAVES as u64 => {
                (0..*len).for_each(|n| inner(n, *elem));
            }
            _ if holds(ty, parts) => out.push((at, ty)),
            _ => return None,
        }
        if out.len() + open.len() > LEAVES {
            return None;
        }
    }
    Some(out)
}

/// Whether the elements a variable of type `ty` is copied by are all of its bytes.
fn whole(ty: TypeId, layouts: &TypeLayouts, parts: &ModuleParts) -> bool {
    let bytes = |leaves: Vec<Leaf>| {
        let mut sizes = leaves.iter().map(|&(_, ty)| layouts.store_size(ty));
        sizes.try_fold(0u64, |sum, size| sum.checked_add(size?))
    };
    // The elements lie apart, so those of as many bytes as the type leave none out.
    leaves(ty, parts)
        .and_then(bytes)
        .is_some_and(|bytes| layouts.alloc_size(ty) == Some(bytes))
}

/// The variables of `body` a merged call can fill and empty, each with its type.
pub(super) fn movable(
    body: &Body,
    cfg: &Cfg<BlockId>,
    (parts, layouts): (&ModuleParts, &TypeLayouts),
    m: &mut Meter,
    held: &mut usize,
) -> Result<BTreeMap<InstId, TypeId>, Error> {
    let mut out: BTreeMap<InstId, TypeId> = BTreeMap::new();
    // Per address, the variable it is in.
    let mut within: BTreeMap<InstId, InstId> = BTreeMap::new();
    let mut chosen: Vec<Value> = Vec::new();
    let thread = Type::Ptr {
        space: AddrSpace::Thread,
    };
    let one = |count: &Value| match count {
        Value::Const(c) => matches!(parts.consts.get(*c).map(|c| &c.value), Some(Const::Int(1))),
        _ => false,
    };
    // In an order that has each value before its readers but PHIs.
    for b in cfg.rpo() {
        for (i, inst) in body.block_insts(b) {
            m.tick(1)?;
            let of = |v: Value| match v {
                Value::Inst(i) => within.get(&i).copied(),
                _ => None,
            };
            let mut lost: Vec<InstId> = Vec::new();
            let mut address = None;
            match &inst.kind {
                InstKind::Alloca { ty, count, .. } if one(count) => {
                    if whole(*ty, layouts, parts) {
                        hold(m, held, std::mem::size_of::<[u32; 16]>())?;
                        out.insert(i, *ty);
                        address = Some(i);
                    }
                }
                InstKind::Load { .. } | InstKind::ICmp { .. } => {}
                // Its values may come later in the order.
                InstKind::Phi { incoming, .. } => {
                    chosen.extend(incoming.iter().map(|&(v, _)| v));
                }
                InstKind::Store { val, .. } => lost.extend(of(*val)),
                InstKind::Gep { base, .. } => address = of(*base),
                InstKind::Call(call) if !matches!(call.callee, Callee::Indirect { .. }) => {
                    let mut seen: Vec<InstId> = Vec::new();
                    for own in call.args.iter().filter_map(|&arg| of(arg)) {
                        if seen.contains(&own) {
                            lost.push(own);
                        }
                        seen.push(own);
                    }
                    // What a call gives back may be the address it took.
                    if parts.types.get(inst.ty) == Some(&thread) {
                        lost.extend(seen);
                    }
                }
                kind => kind.for_each_value(|v| lost.extend(of(v))),
            }
            if let Some(own) = address {
                hold(m, held, std::mem::size_of::<[InstId; 8]>())?;
                within.insert(i, own);
            }
            for own in lost {
                out.remove(&own);
            }
        }
    }
    for v in chosen {
        if let Value::Inst(i) = v {
            if let Some(own) = within.get(&i) {
                out.remove(own);
            }
        }
    }
    Ok(out)
}

/// Instructions, placed in no block yet, that copy a variable of type `ty` from one to another.
pub(super) fn copied(
    d: &mut Draft,
    ty: TypeId,
    (from, to): (Value, Value),
    parts: &mut ModuleParts,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<u32>, Error> {
    let space = AddrSpace::Thread;
    let ptr = parts.types.intern(Type::Ptr { space }, m)?;
    let void = parts.types.intern(Type::Void, m)?;
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let mut out = Vec::new();
    for (path, leaf) in leaves(ty, parts).into_iter().flatten() {
        let mut ends = [from, to];
        if !path.is_empty() {
            let steps = std::iter::once(0).chain(path);
            let indices = steps.map(|n| int(parts, i32t, n, m));
            let indices = indices.collect::<Result<Box<[Value]>, Error>>()?;
            for base in &mut ends {
                let at = InstKind::Gep {
                    src_ty: ty,
                    base: *base,
                    indices: indices.clone(),
                    inbounds: true,
                };
                let at = d.make(ptr, at, m, held)?;
                out.push(at);
                *base = Value::Inst(InstId::new(at));
            }
        }
        let [from, to] = ends;
        let value = d.make(leaf, InstKind::load(from, None), m, held)?;
        out.push(value);
        let value = Value::Inst(InstId::new(value));
        out.push(d.make(void, InstKind::store(value, to, None), m, held)?);
    }
    hold(m, held, out.len() * std::mem::size_of::<u32>())?;
    Ok(out)
}

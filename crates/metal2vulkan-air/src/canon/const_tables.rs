//! Pointers loaded from a constant table at an index only the run knows.
//!
//! A program-scope `constant constexpr array<sampler, N>` is a constant global whose initializer
//! holds each element's sampler state address, and a sampling through `table[i]` loads the
//! element's pointer field through a `getelementptr` whose indices are constants but `i`.
//! SCCP reads such a load at constant indices only ([`super::const_loads`]); at an index only the run
//! knows, the load stayed, and the memory plan models no pointer read back from memory, so the
//! module was refused (`Lowering(Access)`).
//!
//! This pass reads such a load as the choice among the table's constants it is: a non-volatile,
//! non-atomic load of a pointer whose address is a field of a constant global, every index on the
//! way to it (through any number of `getelementptr`s, each starting at the one before) a constant
//! but one, which indexes an array of at most [`ELEMENTS`] elements. Each element's field must be
//! a constant of the load's type, or the load stays. The load becomes the `select` chain over that
//! index: element `k` where the index is `k`, for each `k` below the last, and the last element for
//! every other index. Metal leaves an index outside the array undefined; the last element keeps
//! the load on one of the table's, as a handle array's index is clamped to its elements
//! (`memory::handles`). The sampler family reads a `select` of sampler addresses as a sampler of
//! several candidates, sampled by a switch at its use. SCCP runs again over a body this pass
//! changed, so a chain whose index it then finds constant folds to that element.
//!
//! A table's elements may hold numbers beside a pointer (a filter's weights and their count). A
//! load of such a number is read the same way: it would keep the table, whose pointers have no
//! bytes to put in memory. A number of a table that holds no pointer is left to memory.

use std::collections::BTreeSet;

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{Body, Const, ConstId, Constant, FastMath, FuncId, GlobalId, Inst, InstId};
use crate::ir::{InstKind, IntPredicate, ModuleParts, Type, TypeId, Value};

use super::const_loads::{const_field, field_value, index, member_type, numbers_only};
use super::rewrite::{expand, invariant, Becomes};

/// The most elements of a table this pass reads a load of: a longer table's load stays, refused
/// by the memory plan as before. Each element costs the load a compare and a `select`.
pub(super) const ELEMENTS: u64 = 64;

/// The most `getelementptr`s one address is followed through.
const STEPS: usize = 8;

/// A table load's replacement: its address, the index it chooses by, and each element's constant
/// in order.
struct Chain {
    gep: InstId,
    index: Value,
    elems: Vec<ConstId>,
}

impl Chain {
    /// The instructions the chain emits: a compare and a `select` per element below the last.
    fn emitted(&self) -> u64 {
        2 * self.elems.len().saturating_sub(1) as u64
    }
}

/// Read every load of a pointer from a constant table at an index only the run knows (module
/// docs) as its `select` chain, and say whether there was one. Returns `body` itself when there
/// is none.
pub(super) fn fold(
    body: Body,
    parts: &mut ModuleParts,
    func: FuncId,
    m: &mut Meter,
) -> Result<(Body, bool), Error> {
    let mut found: Vec<(InstId, Chain)> = Vec::new();
    let r = find(&body, parts, func, &mut found, m).and_then(|()| {
        if found.is_empty() {
            return Ok(None);
        }
        rebuild(&body, parts, func, &found, m).map(Some)
    });
    let held = found
        .iter()
        .map(|(_, c)| c.elems.capacity() * std::mem::size_of::<ConstId>())
        .sum::<usize>()
        + found.capacity() * std::mem::size_of::<(InstId, Chain)>();
    m.release(held);
    match r? {
        Some(rebuilt) => {
            body.release(m);
            Ok((rebuilt, true))
        }
        None => Ok((body, false)),
    }
}

/// A field of a constant global, at one index only the run knows.
struct Field {
    global: GlobalId,
    /// The member indices from the global to the field; at `at`, any.
    path: Vec<u64>,
    /// The field's type.
    ty: TypeId,
    /// The dynamic index: its position in `path`, its value, and the array's element type and
    /// length. `None` while every index is a constant.
    dynamic: Option<(usize, Value, TypeId, u64)>,
}

/// Each load of `body` that reads a constant table holding pointers at a dynamic index (module
/// docs), with its chain, in instruction order.
fn find(
    body: &Body,
    parts: &mut ModuleParts,
    func: FuncId,
    found: &mut Vec<(InstId, Chain)>,
    m: &mut Meter,
) -> Result<(), Error> {
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Load {
            ptr: Value::Inst(gep),
            volatile: false,
            atomic: None,
            ..
        } = inst.kind
        else {
            continue;
        };
        let Some(Field {
            global,
            mut path,
            dynamic: Some((at, dynamic, elem, len)),
            ..
        }) = field(body, parts, Value::Inst(gep), m)?
        else {
            continue;
        };
        let pointer = matches!(parts.types.get(inst.ty), Some(Type::Ptr { .. }));
        if len > ELEMENTS
            || !pointer && numbers_only(&parts.types, elem)
            || body
                .value_ty(
                    &parts.consts,
                    parts.params(func).unwrap_or_default(),
                    dynamic,
                )
                .and_then(|t| parts.types.int_bits(t))
                .is_none()
        {
            continue;
        }
        let mut elems = Vec::new();
        m.reserve(&mut elems, len as usize)?;
        for k in 0..len {
            m.tick(1)?;
            *path.get_mut(at).ok_or_else(|| invariant("index"))? = k;
            let (types, consts, globals) = (&parts.types, &mut parts.consts, &parts.globals);
            match field_value((types, consts, globals), global, &path, inst.ty, m)? {
                Some(c) => elems.push(c),
                None => break,
            }
        }
        if elems.len() as u64 != len {
            m.release(elems.capacity() * std::mem::size_of::<ConstId>());
            continue;
        }
        m.reserve(found, 1)?;
        found.push((
            id,
            Chain {
                gep,
                index: dynamic,
                elems,
            },
        ));
    }
    Ok(())
}

/// The field of a constant global `v` addresses: a constant address of one, or `getelementptr`s
/// over it, each over the type of the field before it, its first index 0 and every later index a
/// constant inside its aggregate, but one at most. `None` for any other address.
fn field(
    body: &Body,
    parts: &ModuleParts,
    mut v: Value,
    m: &mut Meter,
) -> Result<Option<Field>, Error> {
    // The `getelementptr`s from `v` down to the constant they start at.
    let mut steps: Vec<(TypeId, &[Value])> = Vec::new();
    let constant = loop {
        m.tick(1)?;
        match v {
            Value::Const(c) => break c,
            Value::Inst(i) => match body.insts.get(i).map(|i| &i.kind) {
                Some(InstKind::Gep {
                    src_ty,
                    base,
                    indices,
                    ..
                }) if steps.len() < STEPS => {
                    steps.push((*src_ty, indices));
                    v = *base;
                }
                _ => return Ok(None),
            },
            Value::Arg(_) => return Ok(None),
        }
    };
    let (types, consts, globals) = (&parts.types, &parts.consts, &parts.globals);
    let Some((global, path)) = const_field(types, consts, globals, constant) else {
        return Ok(None);
    };
    Ok(stepped(parts, global, path, &steps))
}

/// The field the `getelementptr`s `steps` (each its source type and its indices, the last one the
/// first) reach from `global`'s field at `path` ([`field`]).
fn stepped(
    parts: &ModuleParts,
    global: GlobalId,
    path: Vec<u64>,
    steps: &[(TypeId, &[Value])],
) -> Option<Field> {
    let constant = |c| index(&parts.types, &parts.consts, c);
    let mut f = Field {
        global,
        ty: member_type(&parts.types, parts.globals.get(global)?.value_ty, &path)?,
        path,
        dynamic: None,
    };
    for &(src_ty, indices) in steps.iter().rev() {
        let (&first, rest) = indices.split_first()?;
        if src_ty != f.ty || !matches!(first, Value::Const(c) if constant(c) == Some(0)) {
            return None;
        }
        for &x in rest {
            if let Value::Const(c) = x {
                let i = constant(c)?;
                f.ty = member_type(&parts.types, f.ty, &[i])?;
                f.path.push(i);
                continue;
            }
            let Some(&Type::Array { elem, len }) = parts.types.get(f.ty) else {
                return None;
            };
            if f.dynamic.is_some() || len == 0 {
                return None;
            }
            f.dynamic = Some((f.path.len(), x, elem, len));
            f.ty = elem;
            f.path.push(0);
        }
    }
    Some(f)
}

/// `body` with each load of `found` (in instruction order) replaced, in its place, by its chain:
/// the compares of its index with each element's position below the last, then the `select`s
/// from the last element back, the first of them the load's value. A table of one element is
/// that element's constant. The `getelementptr`s of a load's address that nothing else uses are
/// dropped: the address of a table element at a dynamic index is what the memory plan refuses.
fn rebuild(
    body: &Body,
    parts: &mut ModuleParts,
    func: FuncId,
    found: &[(InstId, Chain)],
    m: &mut Meter,
) -> Result<Body, Error> {
    let chain = |i: InstId| {
        found
            .binary_search_by_key(&i, |(c, _)| *c)
            .ok()
            .and_then(|k| found.get(k))
            .map(|(_, c)| c)
    };
    let i1 = parts.types.intern(Type::Int(1), m)?;
    // The addresses only the chains' loads use, each with the ones it starts at.
    let mut dropped = BTreeSet::new();
    for (_, c) in found {
        let mut at = Value::Inst(c.gep);
        while let Value::Inst(i) = at {
            m.tick(1)?;
            let Some(InstKind::Gep { base, .. }) = body.insts.get(i).map(|i| &i.kind) else {
                break;
            };
            dropped.insert(i);
            at = *base;
        }
    }
    let held = dropped.len().saturating_mul(SET_ENTRY);
    m.charge(held)?;
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        if chain(i).is_some() || dropped.contains(&i) {
            continue;
        }
        inst.kind.for_each_value(|v| keep(body, &mut dropped, v));
    }
    let out = expand(
        body,
        parts,
        |_, i, _, _| {
            Ok(match chain(i) {
                Some(c) => match c.elems.as_slice() {
                    [only] => Becomes::Constant(Value::Const(*only)),
                    _ => Becomes::Insts(c.emitted()),
                },
                None if dropped.contains(&i) => Becomes::Nothing,
                None => Becomes::Itself,
            })
        },
        |parts, out, (i, inst), renamed, m| {
            let Some(c) = chain(i) else {
                return Ok(dropped.contains(&i));
            };
            if c.elems.len() == 1 {
                return Ok(true);
            }
            let index = renamed.value(c.index)?;
            let params = parts.params(func).unwrap_or_default();
            let ty = body
                .value_ty(&parts.consts, params, c.index)
                .ok_or_else(|| invariant("a table index without a type"))?;
            let Some((&last, rest)) = c.elems.split_last() else {
                return Err(invariant("a table without elements"));
            };
            let mut compares = Vec::new();
            m.reserve(&mut compares, rest.len())?;
            for k in 0..rest.len() {
                let at = parts.consts.intern(
                    Constant {
                        ty,
                        value: Const::Int(k as u64),
                    },
                    m,
                )?;
                let cmp = out.push_inst(
                    Inst {
                        ty: i1,
                        kind: InstKind::ICmp {
                            pred: IntPredicate::Eq,
                            a: index,
                            b: Value::Const(at),
                        },
                    },
                    m,
                )?;
                compares.push(cmp);
            }
            let mut chosen = Value::Const(last);
            for (&cmp, &elem) in compares.iter().zip(rest).rev() {
                let s = out.push_inst(
                    Inst {
                        ty: inst.ty,
                        kind: InstKind::Select {
                            c: Value::Inst(cmp),
                            t: Value::Const(elem),
                            f: chosen,
                            fmf: FastMath::default(),
                        },
                    },
                    m,
                )?;
                chosen = Value::Inst(s);
            }
            m.release(compares.capacity() * std::mem::size_of::<InstId>());
            Ok(true)
        },
        m,
    )?;
    m.release(held);
    Ok(out)
}

/// Take `v` out of the addresses `dropped`, with the ones it starts at: something reads it.
fn keep(body: &Body, dropped: &mut BTreeSet<InstId>, mut v: Value) {
    while let Value::Inst(i) = v {
        if !dropped.remove(&i) {
            return;
        }
        let Some(InstKind::Gep { base, .. }) = body.insts.get(i).map(|i| &i.kind) else {
            return;
        };
        v = *base;
    }
}

/// The bytes the ledger holds for each entry of a set of instruction ids.
const SET_ENTRY: usize = 4 * std::mem::size_of::<InstId>();

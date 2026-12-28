//! Values loaded from a constant table that holds pointers.
//!
//! A program-scope `constant constexpr array<sampler, N>` is a constant global whose initializer
//! holds each element's sampler state address, and a sampling through `table[i]` loads the
//! element's pointer field through a `getelementptr` whose indices are constants but `i`.
//! SCCP reads such a load at constant indices only ([`super::const_loads`]); at an index only the run
//! knows, the load stayed, and the memory plan models no pointer read back from memory, so the
//! module was refused (`Lowering(Access)`).
//!
//! [`fold`] reads such a load as the choice among the table's constants it is: a non-volatile,
//! non-atomic load whose address lies in a constant global, at bytes the `getelementptr`s on the way to
//! it name, every index of them a constant but those into an array. The bytes decide, not the types
//! the addresses step over: Apple's compiler gives the initializer of a struct with padding at its end
//! another struct type than the one it reads the global through. For each value of the dynamic
//! indices, [`ELEMENTS`] in all, the initializer must hold a constant of the load's type there, or
//! the load stays. The load becomes the `select` chain over each index, the last array's first:
//! element `k` where the index is `k`, for each `k` below the last, and the last element for every
//! other index. Metal leaves an index outside the table undefined; the last element keeps the load on
//! one of the table's, as a handle array's index is clamped to its elements (`memory::handles`). An
//! index into numbers that nothing bounds may run on past its array into the members after it
//! ([`run_of`]): the compiler writes a walk of a struct's bytes so. The chain then has those too. The
//! sampler family reads a `select` of sampler addresses as a sampler of several candidates, sampled by a
//! switch at its use. SCCP runs again over a body this pass changed, so a chain whose index it then
//! finds constant folds to that element.
//!
//! A pointer loaded as an integer as wide, as the compiler copies one, is its bits: the `ptrtoint` of
//! the constant.
//!
//! A table's elements may hold numbers beside a pointer (a filter's weights and their count). A
//! load of such a number is read the same way: it would keep the table, whose pointers have no
//! bytes to put in memory. A number of a table that holds no pointer is left to memory.
//!
//! **Tables of samplers.** A sampler's address never has bytes, so where a table's initializer holds one
//! every load of the table is read here, at constant and at several dynamic indices too. A library
//! built without optimization copies an element into thread memory with `llvm.memcpy` before it reads
//! it: [`copied`] makes each such copy the loads and stores of the element's members
//! ([`super::pieces`]), whose loads are then loads of the table.

use std::collections::BTreeSet;

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::LlvmIntrinsic;
use crate::ir::bounds::Bounds;
use crate::ir::gep::{self, Step};
use crate::ir::{AddrSpace, Body, Callee, CastOp, Const, ConstExpr, ConstId, ConstTable, Constant};
use crate::ir::{FastMath, FuncId, GlobalId, Inst, InstId, InstKind, IntPredicate, ModuleParts};
use crate::ir::{Type, TypeId, TypeLayouts, TypeTable, Value};

use super::const_loads::numbers_only;
use super::forward::layout_bytes;
use super::pieces::{int, split, Copied, Piece, Replacement};
use super::rewrite::{expand, invariant, scoped, Becomes};

/// The most elements of a table this pass reads a load of: a longer table's load stays, refused
/// by the memory plan as before. Each element costs the load a compare and a `select`.
pub(super) const ELEMENTS: u64 = 64;

/// The most elements a load is read as where its last index runs on past its array ([`run_of`]).
const WALKED: u64 = 4 * ELEMENTS;

/// The most places such a load is looked up at.
const PLACES: u64 = 16 * WALKED;

/// The most `getelementptr`s, and the most constant expressions, one address is followed through.
const STEPS: usize = 8;

/// The most members of an element [`copied`] copies.
const MEMBERS: usize = 64;

/// The constant globals whose initializers hold the address of one of `samplers`.
pub(super) fn of_samplers(
    parts: &ModuleParts,
    samplers: &BTreeSet<GlobalId>,
    m: &mut Meter,
) -> Result<BTreeSet<GlobalId>, Error> {
    let mut found = BTreeSet::new();
    if samplers.is_empty() {
        return Ok(found);
    }
    for (id, global) in parts.globals.iter() {
        m.tick(1)?;
        let Some(init) =
            readable(parts, id).filter(|_| !numbers_only(&parts.types, global.value_ty))
        else {
            continue;
        };
        let (mut left, mut seen) = (vec![init], BTreeSet::new());
        while let Some(c) = left.pop() {
            m.tick(1)?;
            if !seen.insert(c) {
                continue;
            }
            match parts.consts.get(c).map(|k| &k.value) {
                Some(Const::Aggregate(elems)) => left.extend(elems.iter().copied()),
                Some(Const::Expr(ConstExpr::Cast { ops: [k], .. })) => left.push(*k),
                Some(Const::GlobalAddr(g)) if samplers.contains(g) => {
                    found.insert(id);
                    break;
                }
                _ => {}
            }
        }
    }
    Ok(found)
}

/// The initializer of constant global `g`: `None` for a global that may be written or is initialized
/// from outside (a function constant left unsupplied).
fn readable(parts: &ModuleParts, g: GlobalId) -> Option<ConstId> {
    let global = parts.globals.get(g)?;
    (global.constant && !global.externally_initialized)
        .then_some(global.init)
        .flatten()
}

/// An index only the run knows, into an array.
#[derive(Clone, Copy)]
struct Index {
    value: Value,
    /// The array's element type, its size, and how many it holds: 0 for one that steps over a pointer
    /// to an element, of which no type says.
    elem: TypeId,
    stride: u64,
    len: u64,
    /// The `getelementptr` it is of.
    of: InstId,
    /// The bytes from the global's start, or from the element the index before it picks, to the
    /// array.
    from: i64,
}

/// Where in a constant global an address lies.
struct Place {
    /// The bytes from the global's start, where every index of `by` is 0.
    at: i64,
    by: Vec<Index>,
    /// Those of `at` that the steps after the last index of `by` add.
    past: i64,
}

/// The constant global address `v` is of, through `getelementptr`s and casts, by whatever indices.
fn global_of(body: &Body, parts: &ModuleParts, mut v: Value) -> Option<GlobalId> {
    for _ in 0..=STEPS {
        match v {
            Value::Const(c) => return constant_place(parts, None, c).map(|(g, _)| g),
            Value::Inst(i) => match &body.insts.get(i)?.kind {
                InstKind::Gep { base, .. } => v = *base,
                _ => return None,
            },
            Value::Arg(_) => return None,
        }
    }
    None
}

/// The global constant address `c` points into and its byte offset, 0 without `layouts`: `@g`, a no-op
/// pointer cast of such an address, or a `getelementptr` constant expression over one.
fn constant_place(
    parts: &ModuleParts,
    layouts: Option<&TypeLayouts>,
    mut c: ConstId,
) -> Option<(GlobalId, i64)> {
    let mut at = 0i64;
    for _ in 0..=STEPS {
        match &parts.consts.get(c)?.value {
            Const::GlobalAddr(g) => return Some((*g, at)),
            Const::Expr(ConstExpr::Cast {
                op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                ops: [k],
            }) => c = *k,
            Const::Expr(ConstExpr::Gep { src_ty, ops, .. }) => {
                let (base, indices) = ops.split_first()?;
                if let Some(layouts) = layouts {
                    let indices: Vec<Value> = indices.iter().map(|&k| Value::Const(k)).collect();
                    let tables = (&parts.types, &parts.consts);
                    at = at.checked_add(gep::displacement(tables, layouts, *src_ty, &indices)?)?;
                }
                c = *base;
            }
            _ => return None,
        }
    }
    None
}

/// Where `v` lies in a constant global: a constant address of one, or `getelementptr`s over it whose
/// every index is a constant but those into arrays. `None` for any other address.
fn place(body: &Body, parts: &ModuleParts, layouts: &TypeLayouts, mut v: Value) -> Option<Place> {
    // The `getelementptr`s from `v` down to the constant they start at.
    let mut steps: Vec<(InstId, TypeId, &[Value])> = Vec::new();
    let constant = loop {
        match v {
            Value::Const(c) => break c,
            Value::Inst(i) => match &body.insts.get(i)?.kind {
                InstKind::Gep {
                    src_ty,
                    base,
                    indices,
                    ..
                } if steps.len() < STEPS => {
                    steps.push((i, *src_ty, indices));
                    v = *base;
                }
                _ => return None,
            },
            Value::Arg(_) => return None,
        }
    };
    let (_, at) = constant_place(parts, Some(layouts), constant)?;
    let mut p = Place {
        at,
        by: Vec::new(),
        past: at,
    };
    for &(of, src_ty, indices) in steps.iter().rev() {
        for step in gep::steps((&parts.types, &parts.consts), layouts, src_ty, indices) {
            let by = match step? {
                Step::Field(offset) => i64::try_from(offset).ok()?,
                Step::Elements {
                    index,
                    konst,
                    elem,
                    over,
                } => {
                    let stride = layouts.alloc_size(elem)?;
                    if let Some(k) = konst {
                        k.checked_mul(i64::try_from(stride).ok()?)?
                    } else {
                        p.by.push(Index {
                            value: index,
                            elem,
                            stride,
                            len: over.count().unwrap_or(0),
                            of,
                            from: p.past,
                        });
                        p.past = 0;
                        0
                    }
                }
            };
            p.at = p.at.checked_add(by)?;
            p.past = p.past.checked_add(by)?;
        }
    }
    Some(p)
}

/// The constant of type `want` that constant `c` of type `t` holds `at` bytes in: itself, or a member's.
/// Of an integer as wide as a pointer there, it is the pointer's bits. `None` where it holds none, or
/// leaves the part `undef` or `poison`.
fn held(
    (types, consts, layouts): (&TypeTable, &mut ConstTable, &TypeLayouts),
    (mut c, mut t): (ConstId, TypeId),
    mut at: u64,
    want: TypeId,
    m: &mut Meter,
) -> Result<Option<ConstId>, Error> {
    let word = matches!(types.get(want), Some(Type::Int(64)));
    let bits = |t: TypeId| word && matches!(types.get(t), Some(Type::Ptr { .. }));
    while at != 0 || (t != want && !bits(t)) {
        m.tick(1)?;
        let Some((k, next, from)) = member(types, layouts, t, at).or_else(|| {
            let Type::Vector { elem, .. } = *types.get(t)? else {
                return None;
            };
            let lane = at / layouts.store_size(elem).filter(|&size| size != 0)?;
            let from = lane * layouts.store_size(elem)?;
            Some((usize::try_from(lane).ok()?, elem, from))
        }) else {
            return byte((types, consts, layouts), (c, t), at, want, m);
        };
        c = match consts.get(c).map(|k| &k.value) {
            Some(Const::Aggregate(elems)) => match elems.get(k) {
                Some(&e) => e,
                None => return Ok(None),
            },
            Some(Const::Null) => {
                let null = Constant {
                    ty: next,
                    value: Const::Null,
                };
                consts.intern(null, m)?
            }
            _ => return Ok(None),
        };
        (t, at) = (next, at - from);
    }
    let value = match consts.get(c).map(|k| &k.value) {
        Some(Const::Undef | Const::Poison) | None => return Ok(None),
        Some(_) if t == want => return Ok(Some(c)),
        Some(Const::Null) => Const::Null,
        Some(_) => Const::Expr(ConstExpr::Cast {
            op: CastOp::PtrToInt,
            ops: [c],
        }),
    };
    consts.intern(Constant { ty: want, value }, m).map(Some)
}

/// The byte `at` of number `c` of type `t`, as a constant of `want`, where that is a byte.
fn byte(
    (types, consts, layouts): (&TypeTable, &mut ConstTable, &TypeLayouts),
    (c, t): (ConstId, TypeId),
    at: u64,
    want: TypeId,
    m: &mut Meter,
) -> Result<Option<ConstId>, Error> {
    let wide = layouts.store_size(t).filter(|&size| at < size && size <= 8);
    let of = match consts.get(c).map(|k| &k.value) {
        Some(Const::Int(v) | Const::Float(v)) => *v,
        Some(Const::Null) if !matches!(types.get(t), Some(Type::Ptr { .. })) => 0,
        _ => return Ok(None),
    };
    if wide.is_none() || !matches!(types.get(want), Some(Type::Int(8))) {
        return Ok(None);
    }
    let value = Const::Int((of >> (8 * at)) & 0xFF);
    consts.intern(Constant { ty: want, value }, m).map(Some)
}

/// The member of a struct or an array of type `t` that holds its byte `at`: which it is, its type, and
/// the byte it starts at.
pub(super) fn member(
    types: &TypeTable,
    layouts: &TypeLayouts,
    t: TypeId,
    at: u64,
) -> Option<(usize, TypeId, u64)> {
    let (k, ty, from) = match types.get(t)? {
        Type::Struct { fields, .. } => {
            let offsets = layouts.field_offsets(t)?;
            let k = offsets.partition_point(|&from| from <= at).checked_sub(1)?;
            (k, *fields.get(k)?, *offsets.get(k)?)
        }
        Type::Array { elem, len } => {
            let stride = layouts.alloc_size(*elem).filter(|&size| size != 0)?;
            let k = at / stride;
            if k >= *len {
                return None;
            }
            (usize::try_from(k).ok()?, *elem, k * stride)
        }
        _ => return None,
    };
    (at - from < layouts.alloc_size(ty)?).then_some((k, ty, from))
}

/// A table load's replacement: the indices it chooses by, each with its first element and their count, and the
/// constants in the order the indices count, the last fastest.
struct Chain {
    by: Vec<(Value, i64, u64)>,
    elems: Vec<ConstId>,
}

/// Read every load from a constant table that holds pointers (module docs) as the constant it is or
/// its `select` chain, and say whether there was one. `tables` are those of samplers
/// ([`of_samplers`]). Returns `body` itself when there is none.
pub(super) fn fold(
    body: Body,
    parts: &mut ModuleParts,
    func: FuncId,
    tables: &BTreeSet<GlobalId>,
    m: &mut Meter,
) -> Result<(Body, bool), Error> {
    let mut found: Vec<(InstId, Chain)> = Vec::new();
    let r = find(&body, parts, func, tables, &mut found, m).and_then(|()| {
        if found.is_empty() {
            return Ok(None);
        }
        rebuild(&body, parts, func, &found, m).map(Some)
    });
    let held = (found.iter())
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

/// Each load of `body` that reads a constant table holding pointers (module docs), with its chain, in
/// instruction order.
fn find(
    body: &Body,
    parts: &mut ModuleParts,
    func: FuncId,
    tables: &BTreeSet<GlobalId>,
    found: &mut Vec<(InstId, Chain)>,
    m: &mut Meter,
) -> Result<(), Error> {
    let mut layouts: Option<TypeLayouts> = None;
    let r = (|| {
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let InstKind::Load {
                ptr,
                volatile: false,
                atomic: None,
                ..
            } = inst.kind
            else {
                continue;
            };
            let Some(global) = global_of(body, parts, ptr) else {
                continue;
            };
            let (table, value_ty) = match parts.globals.get(global) {
                Some(g) => (tables.contains(&global), g.value_ty),
                None => continue,
            };
            let (Some(init), true) = (
                readable(parts, global),
                table || matches!(ptr, Value::Inst(_)),
            ) else {
                continue;
            };
            if !table && numbers_only(&parts.types, value_ty) {
                continue;
            }
            let layouts = match &mut layouts {
                Some(layouts) => layouts,
                None => layouts.insert(TypeLayouts::new(&parts.data_layout, &parts.types, m)?),
            };
            let Some(place) = place(body, parts, layouts, ptr) else {
                continue;
            };
            let pointer = matches!(parts.types.get(inst.ty), Some(Type::Ptr { .. }));
            let reads = match place.by.as_slice() {
                _ if table => true,
                [one] => pointer || !numbers_only(&parts.types, one.elem),
                _ => false,
            };
            if let (true, Some(chain)) = (
                reads,
                chain(
                    body,
                    parts,
                    func,
                    (&*layouts, (init, value_ty)),
                    &place,
                    inst.ty,
                    m,
                )?,
            ) {
                m.reserve(found, 1)?;
                found.push((id, chain));
            }
        }
        Ok(())
    })();
    if layouts.is_some() {
        m.release(layout_bytes(parts));
    }
    r
}

/// The chain of a load of type `ty` at `place` of the table of type and initializer `table`, or `None`
/// where an element is no constant of that type or there are too many.
fn chain(
    body: &Body,
    parts: &mut ModuleParts,
    func: FuncId,
    (layouts, (init, value_ty)): (&TypeLayouts, (ConstId, TypeId)),
    place: &Place,
    ty: TypeId,
    m: &mut Meter,
) -> Result<Option<Chain>, Error> {
    let params = parts.params(func).unwrap_or_default();
    let integer = |v: Value| {
        let ty = body.value_ty(&parts.consts, params, v)?;
        parts.types.int_bits(ty)
    };
    if !place.by.iter().all(|index| integer(index.value).is_some()) {
        return Ok(None);
    }
    let last = place.by.split_last().map(|(last, _)| last);
    let own = last.map_or(1, |last| last.len);
    let rows = (place.by.iter().rev().skip(1))
        .try_fold(1u64, |n, index| n.checked_mul(index.len).filter(|n| *n > 0));
    let Some(rows) = rows.filter(|n| n.saturating_mul(own) <= ELEMENTS) else {
        return Ok(None);
    };
    let Some((before, after)) = run_of(body, parts, layouts, value_ty, place) else {
        return Ok(None);
    };
    let run = before.saturating_add(after);
    if run == 0 || rows.saturating_mul(run) > PLACES {
        return Ok(None);
    }
    // The places of the last index that some row holds a value at, its array's own first.
    let mut kept = (before, before + own);
    let mut found: Vec<Option<ConstId>> = Vec::new();
    let mut elems = Vec::new();
    let r = (|| -> Result<bool, Error> {
        m.reserve_exact(&mut found, (rows * run) as usize)?;
        for n in 0..rows * run {
            let (mut left, k) = (n / run, n % run);
            let step = |k: u64, stride: u64| i64::try_from(k.saturating_mul(stride)).ok();
            let stride = last.map_or(0, |last| last.stride);
            let mut at = (step(k, stride).zip(step(before, stride)))
                .and_then(|(to, back)| place.at.checked_sub(back)?.checked_add(to));
            for index in place.by.iter().rev().skip(1) {
                let by = step(left % index.len, index.stride);
                at = at.zip(by).and_then(|(at, by)| at.checked_add(by));
                left /= index.len;
            }
            let tables = (&parts.types, &mut parts.consts, layouts);
            let elem = match at.and_then(|at| u64::try_from(at).ok()) {
                Some(at) => held(tables, (init, value_ty), at, ty, m)?,
                None => None,
            };
            match elem {
                Some(_) => kept = (kept.0.min(k), kept.1.max(k + 1)),
                None if (before..before + own).contains(&k) => return Ok(false),
                // The bytes of a sampler, of padding or of another kind of number.
                None => {}
            }
            found.push(elem);
        }
        let count = kept.1 - kept.0;
        if count == 0 || rows * count > WALKED {
            return Ok(false);
        }
        m.reserve_exact(&mut elems, (rows * count) as usize)?;
        for row in found.chunks_exact(run as usize) {
            // What no member is at reads as one that is.
            let some = row.iter().rev().copied().flatten().next();
            let kept = row.iter().skip(kept.0 as usize).take(count as usize);
            elems.extend(kept.filter_map(|e| e.or(some)));
        }
        Ok(elems.len() as u64 == rows * count)
    })();
    m.release(found.capacity() * std::mem::size_of::<Option<ConstId>>());
    if !matches!(r, Ok(true)) {
        m.release(elems.capacity() * std::mem::size_of::<ConstId>());
        return r.map(|_| None);
    }
    let mut by: Vec<_> = (place.by.iter())
        .map(|index| (index.value, 0, index.len))
        .collect();
    if let Some((_, first, len)) = by.last_mut() {
        *first = kept.0 as i64 - before as i64;
        *len = kept.1 - kept.0;
    }
    Ok(Some(Chain { by, elems }))
}

/// The elements the last index of `place`, of a table of type `value_ty`, may pick: how many before the
/// one at 0, and how many from it on. They are its array's; or, where nothing bounds an index into
/// numbers, all there is room for in the table, or in the element the index before it picks. The
/// compiler walks a struct's bytes, or its numbers of one type, as an index into its first array that
/// runs on past that array's end.
fn run_of(
    body: &Body,
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    value_ty: TypeId,
    place: &Place,
) -> Option<(u64, u64)> {
    let Some((last, others)) = place.by.split_last() else {
        return Some((0, 1));
    };
    let mut bounds = Bounds::new(&parts.types, &parts.consts, body);
    let stays = !numbers_only(&parts.types, last.elem)
        || last.len > 0 && bounds.below(last.value, last.of, last.len);
    if stays {
        return Some((0, last.len));
    }
    let whole = match others.last() {
        Some(other) => other.stride,
        None => layouts.alloc_size(value_ty)?,
    };
    let from = u64::try_from(last.from).ok()?;
    let after = whole.checked_sub(from)?.checked_div(last.stride)?;
    Some((from / last.stride, after.max(last.len)))
}

/// `body` with each load of `found` (in instruction order) replaced, in its place, by its chain:
/// the compares of each index with each element's position below the last, then for each array, the
/// last first, the `select`s from the last element back, the first of them the load's value. A table
/// of one element is that element's constant. A `getelementptr` of a load's address that nothing reads
/// any more goes with the unobserved code (`interface::unobserved_code`), before the memory plan, which
/// refuses the address of a table element at a dynamic index.
fn rebuild(
    body: &Body,
    parts: &mut ModuleParts,
    func: FuncId,
    found: &[(InstId, Chain)],
    m: &mut Meter,
) -> Result<Body, Error> {
    let chain = |i: InstId| {
        let k = found.binary_search_by_key(&i, |(c, _)| *c).ok()?;
        found.get(k).map(|(_, c)| c)
    };
    let i1 = parts.types.intern(Type::Int(1), m)?;
    expand(
        body,
        parts,
        |parts, out, (i, inst), renamed, m| {
            let Some(c) = chain(i) else {
                return Ok(Becomes::Itself);
            };
            scoped(m, |m, held| {
                let mut compares: Vec<Vec<InstId>> = Vec::new();
                for &(index, first, len) in &c.by {
                    let params = parts.params(func).unwrap_or_default();
                    let ty = body
                        .value_ty(&parts.consts, params, index)
                        .ok_or_else(|| invariant("a table index without a type"))?;
                    let index = renamed.value(index);
                    let mut of = Vec::new();
                    m.hold::<InstId>(held, len as usize)?;
                    let bits = parts
                        .types
                        .int_bits(ty)
                        .map_or(64, |bits| bits.clamp(1, 64));
                    for k in 0..len.saturating_sub(1) {
                        let k = first.saturating_add_unsigned(k) as u64;
                        let value = Const::Int(k & (u64::MAX >> (64 - bits)));
                        let at = parts.consts.intern(Constant { ty, value }, m)?;
                        let kind = InstKind::icmp(IntPredicate::Eq, index, Value::Const(at));
                        of.push(out.push_inst(Inst { ty: i1, kind }, m)?);
                    }
                    compares.push(of);
                }
                m.hold::<Value>(held, c.elems.len())?;
                let mut values: Vec<Value> = c.elems.iter().map(|&e| Value::Const(e)).collect();
                for of in compares.iter().rev() {
                    let mut chosen = Vec::new();
                    m.hold::<Value>(held, values.len() / (of.len() + 1))?;
                    for elems in values.chunks_exact(of.len() + 1) {
                        let Some((&last, rest)) = elems.split_last() else {
                            return Err(invariant("a table without elements"));
                        };
                        let mut value = last;
                        for (&cmp, &elem) in of.iter().zip(rest).rev() {
                            let kind = InstKind::Select {
                                c: Value::Inst(cmp),
                                t: elem,
                                f: value,
                                fmf: FastMath::default(),
                            };
                            value = Value::Inst(out.push_inst(Inst { ty: inst.ty, kind }, m)?);
                        }
                        chosen.push(value);
                    }
                    values = chosen;
                }
                match values.as_slice() {
                    [value] => Ok(Becomes::Value(*value)),
                    _ => Err(invariant("a table load of several values")),
                }
            })
        },
        m,
    )
}

/// Make each `llvm.memcpy` of `body` from one of `tables` ([`of_samplers`]) into thread memory the
/// loads and stores of the members it copies, in its place: one of whole members, all of them in one
/// element of the array the last dynamic index goes into; and say whether there was one. Any other
/// copy stays.
pub(super) fn copied(
    body: Body,
    parts: &mut ModuleParts,
    tables: &BTreeSet<GlobalId>,
    m: &mut Meter,
) -> Result<(Body, bool), Error> {
    if tables.is_empty() {
        return Ok((body, false));
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let mut copies = Vec::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        if let Some(copy) = table_copy(&body, parts, &layouts, tables, &inst.kind) {
            m.reserve(&mut copies, 1)?;
            copies.push((id, copy));
        }
    }
    m.release(layout_bytes(parts));
    let r = match copies.is_empty() {
        true => Ok(None),
        false => Copied::new(&mut parts.types, AddrSpace::Constant, m)
            .and_then(|types| split(&body, &mut parts.consts, types, &copies, m))
            .map(Some),
    };
    m.release(copies.capacity() * std::mem::size_of::<(InstId, Replacement)>());
    Ok(match r? {
        Some(rebuilt) => {
            body.release(m);
            (rebuilt, true)
        }
        None => (body, false),
    })
}

/// The members `kind` copies from one of `tables` into thread memory, if it does ([`copied`]).
fn table_copy(
    body: &Body,
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    tables: &BTreeSet<GlobalId>,
    kind: &InstKind,
) -> Option<Replacement> {
    let InstKind::Call(call) = kind else {
        return None;
    };
    let Callee::Llvm {
        op:
            LlvmIntrinsic::Memcpy {
                dst: AddrSpace::Thread,
                src: AddrSpace::Constant,
                ..
            },
        ..
    } = call.callee
    else {
        return None;
    };
    let [dst, src, len, volatile] = *call.args else {
        return None;
    };
    let global = global_of(body, parts, src).filter(|g| tables.contains(g))?;
    if int(parts, volatile)? != 0 {
        return None;
    }
    let place = place(body, parts, layouts, src)?;
    let (from, len) = (u64::try_from(place.at).ok()?, int(parts, len)?);
    if let Some(index) = place.by.last() {
        let end = u64::try_from(place.past).ok()?.checked_add(len)?;
        if end > index.stride {
            return None;
        }
    }
    let pieces = members(
        parts,
        layouts,
        parts.globals.get(global)?.value_ty,
        from,
        len,
    )?;
    Some(Replacement::copy(src, dst, pieces))
}

/// The members of a global of type `ty` in its `len` bytes from `from` on, each at its distance from
/// `from`: `None` where they hold a part of one, or more than [`MEMBERS`].
fn members(
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    ty: TypeId,
    from: u64,
    len: u64,
) -> Option<Vec<Piece>> {
    let end = from.checked_add(len)?;
    let mut pieces = Vec::new();
    let mut at = from;
    while at < end {
        // The member that starts at `at`, or padding up to the next one.
        let (mut t, mut start) = (ty, 0u64);
        while let Some((_, next, by)) = member(&parts.types, layouts, t, at - start) {
            (t, start) = (next, start + by);
        }
        let size = layouts.store_size(t)?;
        if parts.types.get(t)?.is_aggregate() || start != at || size == 0 {
            at += 1;
            continue;
        }
        if at + size > end || pieces.len() == MEMBERS {
            return None;
        }
        pieces.push(Piece {
            at: at - from,
            ty: t,
        });
        at += size;
    }
    Some(pieces)
}

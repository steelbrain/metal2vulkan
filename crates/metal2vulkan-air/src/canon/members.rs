//! Members of struct values that hold pointers, read as the values inserted into them, and the
//! visible-function tables a default constructor makes, read as null.
//!
//! A function that returns a struct returns it as one value: the members chained in by
//! `insertvalue`, and read back by the caller's `extractvalue`s. A visible function returning a
//! struct that holds a function pointer or a visible-function table does so, and once it is inlined
//! the pointer the caller calls through is an `extractvalue` of that chain. Devirtualization
//! ([`super::devirt`]) carries such a pointer as a word or a table's resource id, which no struct
//! holds. So before each of its rounds, [`read`] reads every scalar, vector and pointer member of a
//! struct or array that holds a pointer, and every struct or array in it that holds none, as the value
//! it is:
//!
//! - of an `insertvalue`, the value inserted at the member, or the member of the value it was
//!   inserted into; where it is inserted into the member, an `insertvalue` into that member;
//! - of a constant, the constant's member;
//! - of a `phi`, `select` or `freeze` of structs, a `phi`, `select` or `freeze` of their members,
//!   made beside it, one per member read. A `phi` whose members are all one value is that value,
//!   as an inlined call's result is of a callee that returns once: a table parameter such a callee
//!   returns stays the parameter;
//! - of any other struct value (one loaded from memory, or a call's result), the `extractvalue`
//!   made where the struct is.
//!
//! A default-constructed `visible_function_table` is the null table: each call that makes one
//! (`air.get_null_visible_function_table`) is read as the null pointer, whose words
//! devirtualization knows.
//!
//! The struct values nothing reads after that are removed, so the pointers they held have no use
//! but their own. A body whose structs hold no pointer devirtualization may carry ([`concerned`]) is
//! left as it is, as is one with a member read of a struct that has no such form.
//!
//! A struct that lowering cannot hold as one value ([`oversized`]) is read as one that holds a pointer
//! is: a function that returns three hundred numbers in a struct returns them as one value.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, FunctionTable};
use crate::ir::{BlockId, Body, Call, Callee, CastOp, Const, ConstExpr, Constant, FastMath, Idx};
use crate::ir::{Inst, InstId, InstKind, ModuleParts, Type, TypeId, TypeTable, Value};

use super::devirt::{self, TableParam};
use super::fold::Folder;
use super::rewrite::{filled, invariant, keep_read, scoped};

#[cfg(test)]
std::thread_local! {
    /// Tests only: the bodies [`rebuild`] has made on this thread.
    pub(super) static REBUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What a member is read as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// A value of the old body, or a constant.
    Old(Value),
    /// The instruction [`Made`] at this index.
    New(usize),
}

/// An instruction made for a member of a struct value, placed after that value.
#[derive(Debug)]
struct Made {
    ty: TypeId,
    kind: MadeKind,
}

#[derive(Debug)]
enum MadeKind {
    Phi(Vec<(Source, BlockId)>, FastMath),
    Select {
        c: Value,
        t: Source,
        f: Source,
        fmf: FastMath,
    },
    Freeze(Source),
    /// The member with a value inserted into it at these indices.
    Insert(Source, Value, Box<[u32]>),
    /// The member at these indices of the struct value it follows.
    Extract(Box<[u32]>),
    /// Not computed yet.
    Pending,
}

/// The member reads of one body.
#[derive(Debug, Default)]
struct Plan {
    /// Each member read's and null table's instruction, with what it is read as.
    subst: BTreeMap<InstId, Source>,
    made: Vec<Made>,
    /// The instructions made for each struct value, by the member's indices.
    of: BTreeMap<(InstId, Box<[u32]>), usize>,
    /// Per instruction made, the one value its members are where it is a `phi` of one, which is
    /// read in its place.
    one: Vec<Option<Source>>,
}

/// The members of struct values of `body`, the inlined body of an entry with parameters of types
/// `params` and table parameters `tables`, read as the module docs say.
pub(super) fn read(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    tables: &[TableParam],
    m: &mut Meter,
) -> Result<Body, Error> {
    if !scoped(m, |m, held| {
        concerned(&body, parts, (params, tables), m, held)
    })? {
        return Ok(body);
    }
    read_all(body, parts, params, m)
}

/// [`read`], whatever the pointers those structs hold are for: once [`super::forward`] has split the
/// accesses of whole structs in thread memory, what one access moves to the next is a chain of
/// insertions of members and a read of each.
pub(super) fn read_all(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Body, Error> {
    let out = scoped(m, |m, held| {
        let Some(plan) = plan(&body, parts, params, m, held)? else {
            return Ok(None);
        };
        rebuild(&body, &parts.types, &plan, m, held).map(Some)
    })?;
    Ok(match out {
        Some(out) => {
            body.release(m);
            out
        }
        None => body,
    })
}

/// [`read_all`], where `body` chooses between struct values that hold a pointer: a function that
/// returns one of two structs of textures leaves a `select` or `phi` of them, and lowering follows a
/// pointer through a choice of pointers. Where a pointer read out of a struct value is one side of a
/// choice, or the body also stores a pointer or takes one as an integer: a function that takes such a
/// struct by value and writes a texture of it through a reference stores an `extractvalue`, where
/// lowering writes the texture itself, and writes it as a number wherever that texture is read. And
/// where it reads a member of a struct too large for lowering to hold ([`oversized`]).
pub(super) fn chosen(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Body, Error> {
    let pointer = |v: &Value| {
        let Value::Inst(id) = v else { return None };
        let inst = body.insts.get(*id)?;
        matches!(parts.types.get(inst.ty), Some(Type::Ptr { .. })).then_some(inst)
    };
    let member =
        |v: &Value| pointer(v).is_some_and(|i| matches!(i.kind, InstKind::ExtractValue { .. }));
    let choice = |i: &Inst| holds_pointer(&parts.types, i.ty);
    // The struct read last, which is no large one: the members of one are read one after another.
    let mut held = None;
    let (mut read, mut moved, mut any) = (false, false, false);
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        match &inst.kind {
            InstKind::Select { t, f, .. } => any |= choice(inst) || member(t) || member(f),
            InstKind::Phi { incoming, .. } => {
                any |= choice(inst) || incoming.iter().any(|(v, _)| member(v));
            }
            InstKind::ExtractValue { agg, .. } => {
                read |= member(&Value::Inst(id));
                let ty = body.value_ty(&parts.consts, params, *agg);
                any |= ty != std::mem::replace(&mut held, ty)
                    && ty.is_some_and(|ty| oversized(&parts.types, ty));
            }
            InstKind::Store { val: v, .. }
            | InstKind::Cast {
                op: CastOp::PtrToInt,
                v,
            } => moved |= pointer(v).is_some(),
            _ => {}
        }
        any |= read && moved;
        if any {
            break;
        }
    }
    match any {
        true => read_all(body, parts, params, m),
        false => Ok(body),
    }
}

/// The pointers of a body's own uses and structs, as [`concerned`] reads them.
#[derive(Default)]
struct Pointers {
    /// The callees of calls through a pointer, the tables used, and what a function's address is
    /// compared with.
    used: Vec<Value>,
    /// The pointers inserted into struct values.
    given: Vec<Value>,
    /// Whether the body stores a function's address.
    stored: bool,
}

/// Whether devirtualization may carry a pointer that a struct value of `body` holds. It may where
/// the body calls through a pointer or uses a table, and
///
/// - a pointer called, a table used, or a value compared with a function's address is read out of
///   a struct;
/// - a struct is given a function's address, a table's entry, a table parameter or a pointer one
///   of those uses reads too, or, in a body that stores a function's address, a pointer loaded
///   from memory; or
/// - a default constructor makes a table.
///
/// Any other struct's pointers are data, which devirtualization leaves alone, so the body is not
/// made again to read them.
fn concerned(
    body: &Body,
    parts: &ModuleParts,
    (params, tables): (&[TypeId], &[TableParam]),
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let Some(p) = pointers(body, parts, params, m, held)? else {
        return Ok(true);
    };
    if p.used.is_empty() {
        return Ok(false);
    }
    let mut used = BTreeSet::new();
    let member = |_: InstId, kind: &InstKind| matches!(kind, InstKind::ExtractValue { .. });
    if traced(body, p.used, &mut used, member, m, held)? {
        return Ok(true);
    }
    let table = |v: &Value| matches!(v, Value::Arg(a) if tables.iter().any(|t| t.arg == a.raw()));
    if p.given.iter().any(table) {
        return Ok(true);
    }
    let mut seen = BTreeSet::new();
    let carried = |i: InstId, kind: &InstKind| match kind {
        InstKind::Phi { incoming, .. } if incoming.iter().any(|(v, _)| table(v)) => true,
        InstKind::Select { t, f, .. } if table(t) || table(f) => true,
        InstKind::Freeze(v) | InstKind::Cast { v, .. } if table(v) => true,
        InstKind::Call(c) => is_table_op(c),
        InstKind::Load { .. } if p.stored => true,
        _ => used.contains(&i),
    };
    traced(body, p.given, &mut seen, carried, m, held)
}

/// The [`Pointers`] of `body`; `None` where a struct is given a function's address or a default
/// constructor makes a table, and an empty set where nothing is called through a pointer and no
/// table is used. It looks at each instruction once, and further only at the few kinds that name
/// a function's address, call or carry a struct that holds a pointer.
fn pointers(
    body: &Body,
    parts: &ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Pointers>, Error> {
    m.tick(u32::try_from(body.insts.len()).unwrap_or(u32::MAX))?;
    let mut p = Pointers::default();
    let mut calls = false;
    let mut address = false;
    for inst in body.insts.values() {
        match &inst.kind {
            InstKind::Call(c) => {
                let used = match c.callee {
                    Callee::Indirect { callee, .. } => Some(callee),
                    _ if is_table_op(c) => {
                        let null = AirIntrinsic::FunctionTable(FunctionTable::NullVisible);
                        address |= matches!(c.callee, Callee::Air { op, .. } if op == null);
                        c.args.first().copied()
                    }
                    _ => continue,
                };
                calls = true;
                charge::<Value>(1, m, held)?;
                p.used.extend(used);
            }
            InstKind::ICmp { a, b, .. } => {
                if holds_address(parts, *a, m)? {
                    charge::<Value>(1, m, held)?;
                    p.used.push(*b);
                }
                if holds_address(parts, *b, m)? {
                    charge::<Value>(1, m, held)?;
                    p.used.push(*a);
                }
            }
            InstKind::Store { val, .. } => p.stored |= holds_address(parts, *val, m)?,
            InstKind::InsertValue { agg, val, .. } if holds_pointer(&parts.types, inst.ty) => {
                address |= holds_address(parts, *agg, m)? || holds_address(parts, *val, m)?;
                let ty = match *val {
                    Value::Inst(i) => body.insts.get(i).map(|i| i.ty),
                    Value::Arg(a) => params.get(a.index()).copied(),
                    Value::Const(_) => None,
                };
                if let Some(Type::Ptr { .. }) = ty.and_then(|t| parts.types.get(t)) {
                    charge::<Value>(1, m, held)?;
                    p.given.push(*val);
                }
            }
            InstKind::ExtractValue { agg, .. } => address |= holds_address(parts, *agg, m)?,
            InstKind::Phi { incoming, .. } if is_struct(&parts.types, inst.ty) => {
                for &(v, _) in incoming.iter() {
                    address |= holds_address(parts, v, m)?;
                }
            }
            InstKind::Select { t, f, .. } if is_struct(&parts.types, inst.ty) => {
                address |= holds_address(parts, *t, m)? || holds_address(parts, *f, m)?;
            }
            _ => {}
        }
    }
    Ok(match (calls, address) {
        (false, _) => Some(Pointers::default()),
        (true, false) => Some(p),
        (true, true) => None,
    })
}

/// Whether `c` is an operation on a function table.
fn is_table_op(c: &Call) -> bool {
    matches!(
        c.callee,
        Callee::Air {
            op: AirIntrinsic::FunctionTable(_),
            ..
        }
    )
}

/// Whether the constant `v` is a function's address, converted or not, or holds one.
fn holds_address(parts: &ModuleParts, v: Value, m: &mut Meter) -> Result<bool, Error> {
    let Value::Const(c) = v else {
        return Ok(false);
    };
    match parts.consts.get(c).map(|k| &k.value) {
        Some(Const::FuncAddr(_)) => return Ok(true),
        Some(Const::Aggregate(_) | Const::Expr(ConstExpr::Cast { .. })) => {}
        _ => return Ok(false),
    }
    let mut stack = vec![c];
    while let Some(c) = stack.pop() {
        m.tick(1)?;
        match parts.consts.get(c).map(|k| &k.value) {
            Some(Const::FuncAddr(_)) => return Ok(true),
            Some(Const::Aggregate(of)) => stack.extend(of.iter().copied()),
            Some(Const::Expr(ConstExpr::Cast { ops, .. })) => stack.extend(ops),
            _ => {}
        }
    }
    Ok(false)
}

/// Whether `found` holds of an instruction the values `from` are carried from, back through each
/// `phi`, `select`, `freeze` and cast. Each instruction looked at is marked in `seen`.
fn traced(
    body: &Body,
    from: Vec<Value>,
    seen: &mut BTreeSet<InstId>,
    found: impl Fn(InstId, &InstKind) -> bool,
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let mut work = from;
    let mut carried = Vec::new();
    while let Some(v) = work.pop() {
        m.tick(1)?;
        let Value::Inst(i) = v else { continue };
        if seen.contains(&i) {
            continue;
        }
        charge::<InstId>(1, m, held)?;
        seen.insert(i);
        let inst = body
            .insts
            .get(i)
            .ok_or_else(|| invariant("a pointer out of range"))?;
        if found(i, &inst.kind) {
            return Ok(true);
        }
        if let InstKind::Cast { v, .. } = inst.kind {
            carried.push(v);
        } else {
            devirt::carried(&inst.kind, &mut carried);
        }
        charge::<Value>(carried.len(), m, held)?;
        work.append(&mut carried);
    }
    Ok(false)
}

/// Whether a value of type `ty` is a struct or array that holds a pointer.
fn holds_pointer(types: &TypeTable, ty: TypeId) -> bool {
    types.holds_pointer(ty) && is_struct(types, ty)
}

/// The most scalars, a vector's lanes counted singly, and the deepest nesting of a struct or array
/// that lowering holds as one value (`lower::arith::legal`'s bounds).
const HELD_SCALARS: u64 = 256;
const HELD_DEPTH: u32 = 8;

/// Whether `ty` is a struct or array that lowering holds as no one value, for its size.
fn oversized(types: &TypeTable, ty: TypeId) -> bool {
    is_struct(types, ty) && scalars(types, ty, 0, HELD_SCALARS).is_none()
}

/// The scalars of `ty`, or `None` where they are more than `budget` or nested past [`HELD_DEPTH`].
/// An array's element is walked once, with its share of the budget.
fn scalars(types: &TypeTable, ty: TypeId, depth: u32, budget: u64) -> Option<u64> {
    if depth > HELD_DEPTH {
        return None;
    }
    let n = match types.get(ty) {
        Some(Type::Array { len: 0, .. }) => 0,
        Some(Type::Array { elem, len }) => {
            len.checked_mul(scalars(types, *elem, depth + 1, budget / len)?)?
        }
        Some(Type::Struct { fields, .. }) => {
            let mut used = 0;
            for f in fields {
                used += scalars(types, *f, depth + 1, budget - used)?;
            }
            used
        }
        _ => u64::from(types.lanes(ty).unwrap_or(1)),
    };
    (n <= budget).then_some(n)
}

/// Whether a struct value of type `ty` is read by its members.
fn is_split(types: &TypeTable, ty: TypeId) -> bool {
    holds_pointer(types, ty) || oversized(types, ty)
}

fn is_struct(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Some(Type::Struct { .. } | Type::Array { .. })
    )
}

/// What each member read and each null table of `body` is, or `None` when there is none, or one has
/// no form.
fn plan(
    body: &Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Plan>, Error> {
    let mut reads = Vec::new();
    let mut p = Plan::default();
    for (i, inst) in body.insts.iter() {
        let (agg, indices) = match &inst.kind {
            InstKind::ExtractValue { agg, indices } => (agg, indices),
            InstKind::Call(c)
                if matches!(
                    c.callee,
                    Callee::Air {
                        op: AirIntrinsic::FunctionTable(FunctionTable::NullVisible),
                        ..
                    }
                ) =>
            {
                let null = Constant {
                    ty: inst.ty,
                    value: Const::Null,
                };
                let null = Value::Const(parts.consts.intern(null, m)?);
                charge::<(InstId, Source)>(1, m, held)?;
                p.subst.insert(i, Source::Old(null));
                continue;
            }
            _ => continue,
        };
        // A struct that is split is read by its members' reads.
        if is_split(&parts.types, inst.ty) {
            continue;
        }
        let ty = (body.value_ty(&parts.consts, params, *agg))
            .ok_or_else(|| invariant("a struct value out of range"))?;
        if is_split(&parts.types, ty) {
            charge::<(InstId, Value, Box<[u32]>, TypeId)>(1, m, held)?;
            reads.push((i, *agg, indices.clone(), inst.ty));
        }
    }
    if reads.is_empty() && p.subst.is_empty() {
        return Ok(None);
    }
    // The struct values an instruction is made for, whose own members are still to be read.
    let mut work: Vec<(usize, InstId, Box<[u32]>)> = Vec::new();
    for (i, agg, indices, ty) in reads {
        // A member of an argument's struct (a kernel's imageblock) is the read of it: that stays.
        let Some(source) = p.member(body, parts, (agg, indices, ty), &mut work, m, held)? else {
            continue;
        };
        p.subst.insert(i, source);
        while let Some((k, at, path)) = work.pop() {
            let inst = body
                .insts
                .get(at)
                .ok_or_else(|| invariant("a struct value out of range"))?;
            let mut of = |v: Value, m: &mut Meter, held: &mut usize| {
                p.member(body, parts, (v, path.clone(), ty), &mut work, m, held)
            };
            let kind = match &inst.kind {
                InstKind::Phi { incoming, fmf } => {
                    charge::<(Source, BlockId)>(incoming.len(), m, held)?;
                    let mut members = Vec::with_capacity(incoming.len());
                    for &(v, b) in incoming.iter() {
                        let Some(s) = of(v, m, held)? else {
                            return Ok(None);
                        };
                        members.push((s, b));
                    }
                    MadeKind::Phi(members, *fmf)
                }
                InstKind::Select { c, t, f, fmf } => {
                    let (Some(t), Some(f)) = (of(*t, m, held)?, of(*f, m, held)?) else {
                        return Ok(None);
                    };
                    MadeKind::Select {
                        c: *c,
                        t,
                        f,
                        fmf: *fmf,
                    }
                }
                InstKind::Freeze(v) => match of(*v, m, held)? {
                    Some(s) => MadeKind::Freeze(s),
                    None => return Ok(None),
                },
                InstKind::InsertValue { agg, val, indices } => {
                    let Some(rest) = indices.strip_prefix(&*path) else {
                        return Err(invariant("an insertion beside the member read"));
                    };
                    charge::<u32>(rest.len(), m, held)?;
                    let (val, rest) = (*val, rest.into());
                    match of(*agg, m, held)? {
                        Some(s) => MadeKind::Insert(s, val, rest),
                        None => return Ok(None),
                    }
                }
                _ => MadeKind::Extract(path),
            };
            if let Some(made) = p.made.get_mut(k) {
                made.kind = kind;
            }
        }
    }
    if p.subst.is_empty() {
        return Ok(None);
    }
    // A member read as another member read is read as what that one is. In code no path reaches, a
    // value may be read through itself: such a body is left to the passes that remove the code.
    for &i in p.subst.keys() {
        let mut v = Value::Inst(i);
        for _ in 0..=p.subst.len() {
            m.tick(1)?;
            match p.source(v) {
                Source::Old(next) if next != v => v = next,
                Source::Old(_) | Source::New(_) => break,
            }
        }
        // It ends at an instruction made here, or at a value that is no member read.
        let read = matches!(v, Value::Inst(i) if p.subst.contains_key(&i));
        if read && matches!(p.source(v), Source::Old(_)) {
            return Ok(None);
        }
    }
    p.join(m, held)?;
    Ok(Some(p))
}

fn charge<T>(n: usize, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
    let bytes = n.saturating_mul(std::mem::size_of::<T>() * 2);
    m.hold::<u8>(held, bytes)?;
    Ok(())
}

impl Plan {
    /// What a use of `v` reads.
    fn source(&self, v: Value) -> Source {
        match v {
            Value::Inst(i) => self.subst.get(&i).copied().unwrap_or(Source::Old(v)),
            _ => Source::Old(v),
        }
    }

    /// What a use of `s` reads in the new body: no member read, and no `phi` of one value.
    fn root(&self, mut s: Source, m: &mut Meter) -> Result<Source, Error> {
        loop {
            m.tick(1)?;
            let next = match s {
                Source::New(k) => self.one.get(k).copied().flatten(),
                Source::Old(Value::Inst(i)) => self.subst.get(&i).copied(),
                Source::Old(_) => None,
            };
            match next {
                Some(next) => s = next,
                None => return Ok(s),
            }
        }
    }

    /// Find each `phi` made whose members are all one value but for the `phi` itself. A member of
    /// a struct is made after the struct's, so the last made is looked at first.
    fn join(&mut self, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        self.one = filled(m, held, self.made.len(), None)?;
        loop {
            let mut again = false;
            for (k, made) in self.made.iter().enumerate().rev() {
                let (MadeKind::Phi(members, _), Some(None)) = (&made.kind, self.one.get(k)) else {
                    continue;
                };
                let mut one = None;
                let mut same = true;
                for &(s, _) in members {
                    let s = self.root(s, m)?;
                    if s != Source::New(k) {
                        same &= *one.get_or_insert(s) == s;
                    }
                }
                if let (true, Some(s), Some(slot)) = (same, one, self.one.get_mut(k)) {
                    *slot = Some(s);
                    again = true;
                }
            }
            if !again {
                break;
            }
        }
        let one = &self.one;
        self.of
            .retain(|_, k| one.get(*k).is_some_and(Option::is_none));
        Ok(())
    }

    /// The member of `v` at `path`, of type `ty`, a scalar, vector or pointer, or a struct that holds
    /// no pointer. A struct value an instruction is made for goes to `work`.
    fn member(
        &mut self,
        body: &Body,
        parts: &mut ModuleParts,
        (mut v, path, ty): (Value, Box<[u32]>, TypeId),
        work: &mut Vec<(usize, InstId, Box<[u32]>)>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<Source>, Error> {
        let mut path = path.into_vec();
        // No value reaches itself through these instructions but in code no path reaches.
        for _ in 0..=body.insts.len() {
            m.tick(1)?;
            let i = match v {
                Value::Const(c) => {
                    let mut folder =
                        Folder::new((&parts.types, &parts.data_layout), &mut parts.consts);
                    let k = folder.extract_value(c, &path, m)?;
                    return Ok(k.map(|k| Source::Old(Value::Const(k))));
                }
                Value::Arg(_) => return Ok(None),
                Value::Inst(i) => i,
            };
            let inst = body
                .insts
                .get(i)
                .ok_or_else(|| invariant("a struct value out of range"))?;
            match &inst.kind {
                InstKind::InsertValue { agg, val, indices }
                    if path.starts_with(indices) || !indices.starts_with(&path) =>
                {
                    match path.strip_prefix(&**indices) {
                        Some([]) => return Ok(Some(Source::Old(*val))),
                        Some(rest) => {
                            path = rest.to_vec();
                            v = *val;
                        }
                        None => v = *agg,
                    }
                }
                InstKind::ExtractValue { agg, indices } => {
                    path.splice(0..0, indices.iter().copied());
                    v = *agg;
                }
                _ => {
                    let key = (i, path.into_boxed_slice());
                    if let Some(&k) = self.of.get(&key) {
                        return Ok(Some(Source::New(k)));
                    }
                    let k = self.made.len();
                    charge::<(Made, InstId, Box<[u32]>, usize)>(1, m, held)?;
                    charge::<u32>(key.1.len(), m, held)?;
                    self.made.push(Made {
                        ty,
                        kind: MadeKind::Pending,
                    });
                    work.push((k, i, key.1.clone()));
                    self.of.insert(key, k);
                    return Ok(Some(Source::New(k)));
                }
            }
        }
        Ok(None)
    }
}

/// Whether `kind`, of a struct type that is split, only carries struct values: nothing is
/// lost when no value reads it.
fn carries(kind: &InstKind) -> bool {
    matches!(
        kind,
        InstKind::InsertValue { .. }
            | InstKind::ExtractValue { .. }
            | InstKind::Phi { .. }
            | InstKind::Select { .. }
            | InstKind::Freeze(_)
    )
}

/// The struct values of `body` nothing reads once each member read of `p` is what `p` reads it as:
/// one entry an instruction.
fn unread(
    body: &Body,
    types: &TypeTable,
    p: &Plan,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<bool>, Error> {
    let mut dead = filled(m, held, body.insts.len(), false)?;
    for (slot, inst) in dead.iter_mut().zip(body.insts.values()) {
        m.tick(1)?;
        *slot = carries(&inst.kind) && is_split(types, inst.ty);
    }
    // What an instruction made for a struct value reads is a value the old body holds, but for the
    // struct itself, which an `extractvalue` made beside it reads; that struct is no carrier.
    let reads = |i: InstId, kind: &InstKind, read: &mut dyn FnMut(Value)| {
        if !p.subst.contains_key(&i) {
            kind.for_each_value(read);
        }
    };
    keep_read(body, &mut dead, reads, m)?;
    Ok(dead)
}

/// `body` with `p` applied.
fn rebuild(
    body: &Body,
    types: &TypeTable,
    p: &Plan,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Body, Error> {
    #[cfg(test)]
    REBUILDS.with(|n| n.set(n.get() + 1));
    let dead = unread(body, types, p, m, held)?;
    let mut beside: BTreeMap<InstId, Vec<usize>> = BTreeMap::new();
    charge::<(InstId, Vec<usize>, usize)>(p.made.len(), m, held)?;
    for ((i, _), &k) in &p.of {
        beside.entry(*i).or_default().push(k);
    }
    let gone =
        |i: InstId| dead.get(i.index()).copied().unwrap_or(false) || p.subst.contains_key(&i);
    let mut new_inst: Vec<Option<InstId>> = filled(m, held, body.insts.len(), None)?;
    let mut new_made: Vec<Option<InstId>> = filled(m, held, p.made.len(), None)?;
    let mut n = 0u32;
    for i in body.insts.ids() {
        m.tick(1)?;
        if let (false, Some(slot)) = (gone(i), new_inst.get_mut(i.index())) {
            *slot = Some(InstId::new(n));
            n += 1;
        }
        for &k in beside.get(&i).into_iter().flatten() {
            if let Some(slot) = new_made.get_mut(k) {
                *slot = Some(InstId::new(n));
                n += 1;
            }
        }
    }
    let lost = || invariant("a use of a struct value that was removed");
    let read = |s: Source, m: &mut Meter| -> Result<Value, Error> {
        match p.root(s, m)? {
            Source::New(k) => {
                let id = new_made.get(k).copied().flatten().ok_or_else(lost)?;
                Ok(Value::Inst(id))
            }
            Source::Old(Value::Inst(i)) => {
                let id = new_inst.get(i.index()).copied().flatten();
                Ok(Value::Inst(id.ok_or_else(lost)?))
            }
            Source::Old(v) => Ok(v),
        }
    };
    let mut out = Body::with_capacity(n as usize, body.blocks.len(), m)?;
    for block in body.blocks.values() {
        let start = out.next_inst()?;
        for i in block.inst_ids() {
            m.tick(1)?;
            let inst = body
                .insts
                .get(i)
                .ok_or_else(|| invariant("instruction out of range"))?;
            if !gone(i) {
                let mut kind = inst.kind.clone();
                kind.try_map_values(|v| read(Source::Old(v), m))?;
                out.push_inst(Inst { ty: inst.ty, kind }, m)?;
            }
            for &k in beside.get(&i).into_iter().flatten() {
                let made = p.made.get(k).ok_or_else(lost)?;
                let kind = match &made.kind {
                    MadeKind::Phi(incoming, fmf) => InstKind::Phi {
                        incoming: incoming
                            .iter()
                            .map(|&(s, b)| Ok((read(s, m)?, b)))
                            .collect::<Result<_, Error>>()?,
                        fmf: *fmf,
                    },
                    MadeKind::Select { c, t, f, fmf } => InstKind::Select {
                        c: read(Source::Old(*c), m)?,
                        t: read(*t, m)?,
                        f: read(*f, m)?,
                        fmf: *fmf,
                    },
                    MadeKind::Freeze(s) => InstKind::Freeze(read(*s, m)?),
                    MadeKind::Insert(agg, val, indices) => InstKind::InsertValue {
                        agg: read(*agg, m)?,
                        val: read(Source::Old(*val), m)?,
                        indices: indices.clone(),
                    },
                    MadeKind::Extract(indices) => InstKind::ExtractValue {
                        agg: read(Source::Old(Value::Inst(i)), m)?,
                        indices: indices.clone(),
                    },
                    MadeKind::Pending => return Err(invariant("a member left unread")),
                };
                out.push_inst(Inst { ty: made.ty, kind }, m)?;
            }
        }
        out.push_block(start, block.name, m)?;
    }
    Ok(out)
}

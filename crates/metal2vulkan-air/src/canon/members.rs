//! Members of struct values that hold pointers, read as the values inserted into them, and the
//! visible-function tables a default constructor makes, read as null.
//!
//! A function that returns a struct returns it as one value: the members chained in by
//! `insertvalue`, and read back by the caller's `extractvalue`s. A visible function returning a
//! struct that holds a function pointer or a visible-function table does so, and once it is inlined
//! the pointer the caller calls through is an `extractvalue` of that chain. Devirtualization
//! ([`super::devirt`]) carries such a pointer as a word or a table's resource id, which no struct
//! holds. So before each of its rounds, [`read`] reads every scalar, vector and pointer member of a
//! struct or array that holds a pointer as the value it is:
//!
//! - of an `insertvalue`, the value inserted at the member, or the member of the value it was
//!   inserted into;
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
//! but their own. A body with no table operation and no call through a pointer is left as it is, as
//! is one with a member read of a struct that has no such form.

use std::collections::{BTreeMap, HashMap};

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, FunctionTable};
use crate::ir::{Block, BlockId, Body, Callee, Const, Constant, FastMath, Idx, Inst, InstId};
use crate::ir::{InstKind, ModuleParts, Type, TypeId, TypeTable, Value};

use super::fold::Folder;
use super::rewrite::{filled, invariant, scoped};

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
/// `params`, read as the module docs say.
pub(super) fn read(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Body, Error> {
    let mut calls = false;
    for inst in body.insts.values() {
        m.tick(1)?;
        if let InstKind::Call(c) = &inst.kind {
            calls |= matches!(
                c.callee,
                Callee::Indirect { .. }
                    | Callee::Air {
                        op: AirIntrinsic::FunctionTable(_),
                        ..
                    }
            );
        }
    }
    if !calls {
        return Ok(body);
    }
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

/// Whether a value of type `ty` is a struct or array that holds a pointer.
fn holds_pointer(types: &TypeTable, ty: TypeId, m: &mut Meter) -> Result<bool, Error> {
    let mut stack = match types.get(ty) {
        Some(Type::Struct { .. } | Type::Array { .. }) => vec![ty],
        _ => return Ok(false),
    };
    while let Some(t) = stack.pop() {
        m.tick(1)?;
        match types.get(t) {
            Some(Type::Ptr { .. }) => return Ok(true),
            Some(Type::Struct { fields, .. }) => stack.extend(fields.iter().copied()),
            Some(Type::Array { elem, .. }) => stack.push(*elem),
            _ => {}
        }
    }
    Ok(false)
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
    let mut holds: HashMap<TypeId, bool> = HashMap::new();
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
        if is_struct(&parts.types, inst.ty) {
            continue;
        }
        let ty = match *agg {
            Value::Inst(a) => body.insts.get(a).map(|a| a.ty),
            Value::Arg(a) => params.get(a.index()).copied(),
            Value::Const(c) => parts.consts.ty(c),
        }
        .ok_or_else(|| invariant("a struct value out of range"))?;
        let pointers = match holds.get(&ty) {
            Some(&h) => h,
            None => {
                let h = holds_pointer(&parts.types, ty, m)?;
                holds.insert(ty, h);
                h
            }
        };
        if pointers {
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
        let Some(source) = p.member(body, parts, (agg, indices, ty), &mut work, m, held)? else {
            return Ok(None);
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
                _ => MadeKind::Extract(path),
            };
            if let Some(made) = p.made.get_mut(k) {
                made.kind = kind;
            }
        }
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
    m.charge(bytes)?;
    *held = held.saturating_add(bytes);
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

    /// The member of `v` at `path`, of type `ty`, a scalar, vector or pointer. A struct value an
    /// instruction is made for goes to `work`.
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
                    let mut folder = Folder {
                        types: &parts.types,
                        consts: &mut parts.consts,
                        held: 0,
                    };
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
                InstKind::InsertValue { agg, val, indices } => {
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

/// Whether `kind`, of a struct type that holds a pointer, only carries struct values: nothing is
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
    let mut live: Vec<InstId> = Vec::new();
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        let carrier = carries(&inst.kind) && is_struct(types, inst.ty);
        if let (true, Some(d)) = (carrier, dead.get_mut(i.index())) {
            *d = true;
        }
        if !carrier && !p.subst.contains_key(&i) {
            charge::<InstId>(1, m, held)?;
            live.push(i);
        }
    }
    let mut keep = |v: Value, live: &mut Vec<InstId>| {
        if let Value::Inst(i) = v {
            if let Some(d) = dead.get_mut(i.index()).filter(|d| **d) {
                *d = false;
                live.push(i);
            }
        }
    };
    // What an instruction made for a struct value reads is a value the old body holds, but for the
    // struct itself, which an `extractvalue` made beside it reads; that struct is no carrier.
    while let Some(i) = live.pop() {
        m.tick(1)?;
        if let Some(inst) = body.insts.get(i) {
            inst.kind.for_each_value(|v| keep(v, &mut live));
        }
    }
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
    let at = |out: &Body| u32::try_from(out.insts.len()).map(InstId::new);
    for block in body.blocks.values() {
        let start = at(&out).map_err(|_| invariant("ids"))?;
        for i in block.inst_ids() {
            m.tick(1)?;
            let inst = body
                .insts
                .get(i)
                .ok_or_else(|| invariant("instruction out of range"))?;
            if !gone(i) {
                let mut kind = inst.kind.clone();
                let mut failed = None;
                kind.for_each_value_mut(|v| match read(Source::Old(*v), m) {
                    Ok(n) => *v = n,
                    Err(e) => {
                        failed.get_or_insert(e);
                    }
                });
                if let Some(e) = failed {
                    return Err(e);
                }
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
                    MadeKind::Extract(indices) => InstKind::ExtractValue {
                        agg: read(Source::Old(Value::Inst(i)), m)?,
                        indices: indices.clone(),
                    },
                    MadeKind::Pending => return Err(invariant("a member left unread")),
                };
                out.push_inst(Inst { ty: made.ty, kind }, m)?;
            }
        }
        let end = at(&out).map_err(|_| invariant("ids"))?;
        out.blocks.push(
            Block {
                start,
                end,
                name: block.name,
            },
            m,
        )?;
    }
    Ok(out)
}

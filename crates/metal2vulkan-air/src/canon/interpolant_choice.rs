//! An interpolant chosen at run time.
//!
//! A fragment function may choose an `interpolant` input by a value only the run knows
//! (`(which ? in.a : in.b).interpolate_at_center()`, or an array of them indexed by it): the handle
//! its `air.interpolate_*` call reads is then a `select` or a PHI of the entry's parameters, or a
//! load of thread memory they were stored in. A lowered call names its input variable, so
//! [`expand`] makes each call one of each parameter its handle may be, at the call's own place and
//! with its own operand, and takes the answer of the one the handle is.
//!
//! A chosen handle becomes the number of the parameter it is, its index: a `select` or PHI of
//! `i32`s in the handle's place, or a load of the 64-bit number the memory now holds in the
//! handle's 8 bytes, which a copy moves as it moved the handle. The answer is the `select` chain over that number, the last parameter's where
//! it is no other's, as an undefined handle's may be.
//!
//! Every handle such a call may read must be an interpolant of the entry or undefined, and a chosen
//! one may be read by nothing but other choices, stores into such memory and interpolation
//! functions. The memory is a stack allocation whose type holds a handle, with those its addresses
//! are chosen with or copied from; of one that holds other pointers too, the members the handles
//! lie in ([`memory`]). A handle loaded from a member may be any one stored in it. The memory's
//! addresses may be read by plain loads and stores, by copies into it and by other addresses. A body
//! with any other keeps them all, and lowering refuses it.

mod memory;

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::AirIntrinsic;
use crate::ir::{ArgIdx, Body, Callee, CastOp, Const, Constant, FastMath, Idx, Inst, InstId};
use crate::ir::{InstKind, IntPredicate, ModuleParts, Type, TypeId, Value};

use super::rewrite::{self, filled, hold, invariant, scoped, Becomes, Renamed};
use memory::{holds, is_handle, moves, Memories, Slot};

/// The handle `inst` reads its interpolant from, where it is an interpolation function of one the
/// body chose.
fn chosen(inst: &Inst) -> Option<InstId> {
    let InstKind::Call(call) = &inst.kind else {
        return None;
    };
    match (&call.callee, call.args.first()) {
        (
            Callee::Air {
                op: AirIntrinsic::Interpolate(_),
                ..
            },
            Some(&Value::Inst(handle)),
        ) => Some(handle),
        _ => None,
    }
}

/// `body` with each interpolation function of an interpolant chosen at run time made one of each
/// interpolant it may be (the module docs). `entry` is the types of the function's parameters and
/// which of them are interpolants.
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    entry: (&[TypeId], &[u32]),
    m: &mut Meter,
) -> Result<Body, Error> {
    if !body.insts.values().any(|i| chosen(i).is_some()) {
        return Ok(body);
    }
    let new = scoped(m, |m, held| {
        let mut found = Found {
            choice: filled(m, held, body.insts.len(), false)?,
            memories: Memories::new(&body, parts, m, held)?,
            stored: BTreeMap::new(),
            calls: BTreeMap::new(),
        };
        let all = found.search(&body, parts, entry, m, held)? && found.whole(&body, parts, m)?;
        match all {
            true => rebuild(&body, parts, &found, m).map(Some),
            false => Ok(None),
        }
    })?;
    match new {
        Some(new) => {
            body.release(m);
            Ok(new)
        }
        None => Ok(body),
    }
}

/// What a body chooses interpolants with.
struct Found {
    /// Per instruction: whether it is a chosen handle.
    choice: Vec<bool>,
    /// The thread memory that may hold handles.
    memories: Memories,
    /// The handles stored in each member of it a chosen one is loaded from.
    stored: BTreeMap<Slot, Vec<Value>>,
    /// The interpolation functions of a chosen handle, each with the parameters it may read, in
    /// order.
    calls: BTreeMap<InstId, Vec<u32>>,
}

/// Whether `v` is an instruction `flags` marks.
fn marked(flags: &[bool], v: Value) -> bool {
    matches!(v, Value::Inst(i) if flags.get(i.index()).copied().unwrap_or(false))
}

/// Mark instruction `i` in `flags`; whether it was not.
fn mark(flags: &mut [bool], i: InstId) -> bool {
    match flags.get_mut(i.index()) {
        Some(flag) if !*flag => {
            *flag = true;
            true
        }
        _ => false,
    }
}

/// Whether constant `c` is a handle no program may read: an undefined or a null one.
fn nothing(parts: &ModuleParts, v: Value) -> bool {
    matches!(v, Value::Const(c) if matches!(
        parts.consts.get(c).map(|c| &c.value),
        Some(Const::Undef | Const::Poison | Const::Null)
    ))
}

impl Found {
    /// Find every interpolation function of a chosen handle with the parameters it may read, the
    /// handles between, and the memory they lie in; `false` where one is not made of
    /// `interpolants`.
    fn search(
        &mut self,
        body: &Body,
        parts: &ModuleParts,
        (params, interpolants): (&[TypeId], &[u32]),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<bool, Error> {
        for (i, handle) in (body.insts.iter()).filter_map(|(i, inst)| Some((i, chosen(inst)?))) {
            let mut seen = filled(m, held, body.insts.len(), false)?;
            let mut open = vec![Value::Inst(handle)];
            let mut read = Vec::new();
            while let Some(v) = open.pop() {
                m.tick(1)?;
                let h = match v {
                    Value::Arg(a) if interpolants.contains(&a.raw()) => {
                        read.push(a.raw());
                        continue;
                    }
                    Value::Inst(h) => h,
                    v if nothing(parts, v) => continue,
                    _ => return Ok(false),
                };
                if !mark(&mut seen, h) {
                    continue;
                }
                mark(&mut self.choice, h);
                let kind = |i: InstId| body.insts.get(i).map(|i| &i.kind);
                // The handle's 8 bytes loaded as an integer, as a copy of one loads them.
                let kind = match kind(h) {
                    Some(&InstKind::Cast {
                        op: CastOp::IntToPtr,
                        v: Value::Inst(bytes),
                    }) => kind(bytes).filter(|kind| matches!(kind, InstKind::Load { .. })),
                    kind => kind,
                };
                match kind {
                    Some(&InstKind::Select { t, f, .. }) => open.extend([t, f]),
                    Some(InstKind::Phi { incoming, .. }) => {
                        open.extend(incoming.iter().map(|&(v, _)| v));
                    }
                    Some(&InstKind::Load { ptr, .. }) => {
                        let Some(slot) = self.memories.slot(&parts.types, ptr) else {
                            return Ok(false);
                        };
                        if !self.stored.contains_key(&slot)
                            && !self.take(body, parts, params, &slot, m, held)?
                        {
                            return Ok(false);
                        }
                        open.extend(self.stored.get(&slot).into_iter().flatten());
                    }
                    _ => return Ok(false),
                }
            }
            read.sort_unstable();
            read.dedup();
            if read.is_empty() {
                return Ok(false);
            }
            hold(m, held, read.capacity() * std::mem::size_of::<u32>())?;
            self.calls.insert(i, read);
        }
        Ok(true)
    }

    /// Take member `slot`, with the handles stored in it and those loaded from it; `false` where an
    /// address of its memory has another use than the module docs' or an access holds a handle
    /// within another type.
    fn take(
        &mut self,
        body: &Body,
        parts: &ModuleParts,
        params: &[TypeId],
        slot: &Slot,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<bool, Error> {
        let of_memory = |v: Value| self.memories.within(v, slot.0);
        let of_slot = |ptr: Value| self.memories.slot(&parts.types, ptr).as_ref() == Some(slot);
        let mut stored = Vec::new();
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let mut uses = 0usize;
            (inst.kind).for_each_value(|v| uses += usize::from(of_memory(v)));
            if uses == 0 {
                continue;
            }
            match &inst.kind {
                InstKind::Gep { .. } => {}
                InstKind::Select { t, f, .. } if of_memory(*t) && of_memory(*f) => {}
                InstKind::Phi { incoming, .. }
                    if (incoming.iter()).all(|&(v, _)| of_memory(v) || nothing(parts, v)) => {}
                &InstKind::Load {
                    ptr,
                    volatile: false,
                    atomic: None,
                    ..
                } => match is_handle(&parts.types, inst.ty) {
                    true if of_slot(ptr) => {
                        mark(&mut self.choice, i);
                    }
                    false if holds(&parts.types, inst.ty, 0) => return Ok(false),
                    _ => {}
                },
                &InstKind::Store {
                    val,
                    ptr,
                    volatile: false,
                    atomic: None,
                    ..
                } if uses == 1 && !of_memory(val) => {
                    let ty = body.value_ty(&parts.consts, params, val);
                    let ty = ty.ok_or_else(|| invariant("a stored value without a type"))?;
                    match is_handle(&parts.types, ty) {
                        true if of_slot(ptr) => stored.push(val),
                        false if holds(&parts.types, ty, 0) => return Ok(false),
                        _ => {}
                    }
                }
                InstKind::Call(call) if moves(call, of_memory) => {}
                _ => return Ok(false),
            }
        }
        hold(m, held, stored.capacity() * std::mem::size_of::<Value>())?;
        self.stored.insert(slot.clone(), stored);
        Ok(true)
    }

    /// Whether every use of a chosen handle is a choice, a store into the memory of handles or an
    /// interpolation function's interpolant.
    fn whole(&self, body: &Body, parts: &ModuleParts, m: &mut Meter) -> Result<bool, Error> {
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let mut uses = 0usize;
            (inst.kind).for_each_value(|v| uses += usize::from(marked(&self.choice, v)));
            let may = match inst.kind {
                _ if marked(&self.choice, Value::Inst(i)) => uses,
                InstKind::Store { ptr, .. } => {
                    let slot = self.memories.slot(&parts.types, ptr);
                    usize::from(slot.is_some_and(|slot| self.stored.contains_key(&slot)))
                }
                _ => usize::from(self.calls.contains_key(&i)),
            };
            if uses > may {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// The types of the numbers: an `i1` a comparison answers, a number's `i32`, and the `i64` memory
/// holds one as.
#[derive(Clone, Copy)]
struct Types {
    i1: TypeId,
    number: TypeId,
    word: TypeId,
}

/// `body` with each chosen handle the number of the parameter it is, and each interpolation
/// function of one a call of each parameter it may read with the `select` chain over that number.
fn rebuild(
    body: &Body,
    parts: &mut ModuleParts,
    found: &Found,
    m: &mut Meter,
) -> Result<Body, Error> {
    let types = Types {
        i1: parts.types.intern(Type::Int(1), m)?,
        number: parts.types.intern(Type::Int(32), m)?,
        word: parts.types.intern(Type::Int(64), m)?,
    };
    let slots: BTreeSet<Slot> = found.stored.keys().cloned().collect();
    rewrite::expand(
        body,
        parts,
        |parts, out, (i, inst), renamed, m| {
            if marked(&found.choice, Value::Inst(i)) {
                return numbered(inst, (parts, types), out, renamed, m).map(Becomes::Value);
            }
            if let (Some(read), Some(handle)) = (found.calls.get(&i), chosen(inst)) {
                let which = renamed.value(Value::Inst(handle));
                return each(inst, (read, which), (parts, types), out, renamed, m)
                    .map(Becomes::Value);
            }
            let mut kind = renamed.kind(&inst.kind);
            let made = match inst.kind {
                InstKind::Alloca { ty, .. } => (Value::Inst(i), ty),
                InstKind::Gep { base, src_ty, .. } => (base, src_ty),
                InstKind::Store {
                    val: handle, ptr, ..
                } => {
                    let slot = found.memories.slot(&parts.types, ptr);
                    let stored = slot.and_then(|slot| found.stored.get(&slot));
                    if !stored.is_some_and(|stored| stored.contains(&handle)) {
                        return Ok(Becomes::Itself);
                    }
                    let mut n = of(handle, (parts, types.word), renamed, m)?;
                    if matches!(handle, Value::Inst(_)) {
                        let (ty, kind) = (types.word, InstKind::cast(CastOp::ZExt, n));
                        n = Value::Inst(out.push_inst(Inst { ty, kind }, m)?);
                    }
                    if let InstKind::Store { val, .. } = &mut kind {
                        *val = n;
                    }
                    out.push_inst(Inst { ty: inst.ty, kind }, m)?;
                    return Ok(Becomes::Nothing);
                }
                _ => return Ok(Becomes::Itself),
            };
            let made = (made.0, made.1, types.word);
            let Some(new) = found.memories.numbered(parts, made, &slots, m)? else {
                return Ok(Becomes::Itself);
            };
            if let InstKind::Alloca { ty, .. } | InstKind::Gep { src_ty: ty, .. } = &mut kind {
                *ty = new;
            }
            let new = out.push_inst(Inst { ty: inst.ty, kind }, m)?;
            Ok(Becomes::Value(Value::Inst(new)))
        },
        m,
    )
}

/// Interpolation function `inst` as one of each parameter of `read`, and the answer of the one
/// whose number `which` is.
fn each(
    inst: &Inst,
    (read, which): (&[u32], Value),
    (parts, types): (&mut ModuleParts, Types),
    out: &mut Body,
    renamed: &Renamed,
    m: &mut Meter,
) -> Result<Value, Error> {
    let mut answers = Vec::with_capacity(read.len());
    for &p in read {
        let mut kind = renamed.kind(&inst.kind);
        if let InstKind::Call(call) = &mut kind {
            if let Some(read) = call.args.first_mut() {
                *read = Value::Arg(ArgIdx::new(p));
            }
        }
        answers.push((p, out.push_inst(Inst { ty: inst.ty, kind }, m)?));
    }
    let Some((&(_, last), rest)) = answers.split_last() else {
        return Err(invariant("an interpolation function of no interpolant"));
    };
    let mut answer = Value::Inst(last);
    for &(p, read) in rest {
        let n = constant(parts, types.number, Const::Int(u64::from(p)), m)?;
        let kind = InstKind::icmp(IntPredicate::Eq, which, n);
        let c = Value::Inst(out.push_inst(Inst { ty: types.i1, kind }, m)?);
        let kind = InstKind::select(c, Value::Inst(read), answer);
        answer = Value::Inst(out.push_inst(Inst { ty: inst.ty, kind }, m)?);
    }
    Ok(answer)
}

/// The constant `value` of type `ty`.
fn constant(
    parts: &mut ModuleParts,
    ty: TypeId,
    value: Const,
    m: &mut Meter,
) -> Result<Value, Error> {
    let c = parts.consts.intern(Constant { ty, value }, m)?;
    Ok(Value::Const(c))
}

/// The number of handle `v`: a parameter's index or an undefined one, of type `ty`, or what a
/// chosen handle became.
fn of(
    v: Value,
    (parts, ty): (&mut ModuleParts, TypeId),
    renamed: &Renamed,
    m: &mut Meter,
) -> Result<Value, Error> {
    match v {
        Value::Arg(a) => constant(parts, ty, Const::Int(u64::from(a.raw())), m),
        Value::Const(_) => constant(parts, ty, Const::Undef, m),
        Value::Inst(_) => Ok(renamed.value(v)),
    }
}

/// Chosen handle `inst` as the number of the parameter it is.
fn numbered(
    inst: &Inst,
    (parts, types): (&mut ModuleParts, Types),
    out: &mut Body,
    renamed: &Renamed,
    m: &mut Meter,
) -> Result<Value, Error> {
    let ty = types.number;
    let kind = match &inst.kind {
        &InstKind::Select { c, t, f, .. } => {
            let t = of(t, (parts, ty), renamed, m)?;
            let f = of(f, (parts, ty), renamed, m)?;
            InstKind::select(renamed.value(c), t, f)
        }
        InstKind::Phi { incoming, .. } => InstKind::Phi {
            incoming: (incoming.iter())
                .map(|&(v, from)| Ok((of(v, (parts, ty), renamed, m)?, from)))
                .collect::<Result<_, Error>>()?,
            fmf: FastMath::NONE,
        },
        kind @ InstKind::Load { .. } => {
            let (ty, kind) = (types.word, renamed.kind(kind));
            let word = Value::Inst(out.push_inst(Inst { ty, kind }, m)?);
            InstKind::cast(CastOp::Trunc, word)
        }
        &InstKind::Cast { v, .. } => InstKind::cast(CastOp::Trunc, renamed.value(v)),
        _ => return Err(invariant("a choice that chooses nothing")),
    };
    Ok(Value::Inst(out.push_inst(Inst { ty, kind }, m)?))
}

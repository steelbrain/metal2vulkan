//! Which thread memory holds functions' pointers, where only the run knows which element a kernel
//! reads.
//!
//! A pointer to a function and one to thread memory have one type, so a pointer loaded from an
//! object and compared with null does not say which it is. The object does: a program that stores a
//! function's address into it, or copies there a constant that holds one, keeps functions in it, and
//! where nothing else is stored there as a thread pointer, every such pointer it holds is a
//! function's. `devirt` reads those as the functions' words.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, FunctionTable, LlvmIntrinsic};
use crate::ir::{
    AddrSpace, Body, Callee, CastOp, Const, ConstExpr, ConstId, GlobalId, InstId, InstKind,
    IntPredicate, ModuleParts, TypeId, Value,
};

use super::devirt::is_fn_ptr;
use super::promote::is_function;
use super::rewrite::hold;

/// Where an address leads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Base {
    Object(InstId),
    Constant(GlobalId),
    Other,
}

/// The address `v` is a place in, through at most as many steps as `body` has instructions.
fn base(body: &Body, parts: &ModuleParts, mut v: Value, m: &mut Meter) -> Result<Base, Error> {
    for _ in 0..=body.insts.len() {
        m.tick(1)?;
        v = match v {
            Value::Inst(i) => match body.insts.get(i).map(|i| &i.kind) {
                Some(InstKind::Alloca { .. }) => return Ok(Base::Object(i)),
                Some(InstKind::Gep { base, .. }) => *base,
                Some(InstKind::Cast {
                    op: CastOp::Bitcast,
                    v,
                }) => *v,
                _ => return Ok(Base::Other),
            },
            Value::Const(c) => match parts.consts.get(c).map(|k| &k.value) {
                Some(Const::GlobalAddr(g))
                    if parts.globals.get(*g).map(|g| g.space) == Some(AddrSpace::Constant) =>
                {
                    return Ok(Base::Constant(*g))
                }
                Some(Const::Expr(e @ (ConstExpr::Gep { .. } | ConstExpr::Cast { .. }))) => {
                    match e.operands().first() {
                        Some(c) => Value::Const(*c),
                        None => return Ok(Base::Other),
                    }
                }
                _ => return Ok(Base::Other),
            },
            Value::Arg(_) => return Ok(Base::Other),
        };
    }
    Ok(Base::Other)
}

/// Whether constant `c` holds a function's address.
fn holds_function(
    parts: &ModuleParts,
    c: ConstId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![c];
    while let Some(k) = stack.pop() {
        m.tick(1)?;
        if !seen.insert(k) {
            continue;
        }
        hold(m, held, std::mem::size_of::<ConstId>() * 2)?;
        let Some(k) = parts.consts.get(k) else {
            continue;
        };
        if matches!(k.value, Const::FuncAddr(_)) {
            return Ok(true);
        }
        hold(m, held, std::mem::size_of_val(k.value.children()))?;
        stack.extend(k.value.children());
    }
    Ok(false)
}

/// What is stored into the thread memory of a body.
#[derive(Default)]
struct Stored {
    /// The objects a function's pointer is stored in.
    functions: BTreeSet<InstId>,
    /// Those some other thread pointer is, or may be.
    others: BTreeSet<InstId>,
    /// The objects copied, whole or in part, from one to another.
    copies: Vec<(InstId, InstId)>,
}

/// Whether `body` compares two thread pointers for equality, which a function's is too, where one can
/// be a function's: a table can hold some (`any`), or `body` reads an entry of one, which is null
/// where no function can be there.
pub(super) fn compares(
    body: &Body,
    parts: &ModuleParts,
    params: &[TypeId],
    any: bool,
    m: &mut Meter,
) -> Result<bool, Error> {
    let (mut compared, mut read) = (false, any);
    for inst in body.insts.values() {
        m.tick(1)?;
        match &inst.kind {
            InstKind::ICmp {
                pred: IntPredicate::Eq | IntPredicate::Ne,
                a,
                ..
            } => {
                let ty = body.value_ty(&parts.consts, params, *a);
                compared |= ty.is_some_and(|ty| is_fn_ptr(parts, ty));
            }
            kind => read |= reads_entry(kind),
        }
        if compared && read {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `kind` reads an entry of a function table.
fn reads_entry(kind: &InstKind) -> bool {
    matches!(kind, InstKind::Call(call) if matches!(
        call.callee,
        Callee::Air {
            op: AirIntrinsic::FunctionTable(FunctionTable::GetFunctionPointer),
            ..
        }
    ))
}

/// The loads of `body` that are compared for equality and read thread memory that holds functions'
/// pointers alone (the module docs); `params` type its arguments.
pub(super) fn compared(
    body: &Body,
    parts: &ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<InstId>, Error> {
    let Some(stored) = stored(body, parts, params, m, held)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for inst in body.insts.values() {
        m.tick(1)?;
        let InstKind::ICmp {
            pred: IntPredicate::Eq | IntPredicate::Ne,
            a,
            b,
        } = inst.kind
        else {
            continue;
        };
        for v in [a, b] {
            let Value::Inst(i) = v else {
                continue;
            };
            let Some(load) = body.insts.get(i).filter(|x| is_fn_ptr(parts, x.ty)) else {
                continue;
            };
            let InstKind::Load { ptr, .. } = load.kind else {
                continue;
            };
            if let Base::Object(o) = base(body, parts, ptr, m)? {
                if stored.functions.contains(&o) && !stored.others.contains(&o) {
                    hold(m, held, std::mem::size_of::<InstId>())?;
                    out.push(i);
                }
            }
        }
    }
    Ok(out)
}

/// What `body` stores into its thread memory, or `None` where it stores no function's pointer
/// there, or another thread pointer through an address that names no one object.
fn stored(
    body: &Body,
    parts: &ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Stored>, Error> {
    let mut found = Stored::default();
    // Whether each constant copied from holds a function's address.
    let mut seen: BTreeMap<ConstId, bool> = BTreeMap::new();
    let entry = std::mem::size_of::<InstId>() * 2;
    for inst in body.insts.values() {
        m.tick(1)?;
        match &inst.kind {
            InstKind::Store { val, ptr, .. } => {
                let ty = body.value_ty(&parts.consts, params, *val);
                let Some(ty) = ty.filter(|&t| parts.types.holds_pointer(t)) else {
                    continue;
                };
                let to = base(body, parts, *ptr, m)?;
                let one = is_fn_ptr(parts, ty);
                if one && null(parts, *val) || !one && of_other_space(parts, ty) {
                    continue;
                }
                let read = match *val {
                    Value::Inst(i) if one => match body.insts.get(i).map(|x| &x.kind) {
                        Some(InstKind::Load { ptr, .. }) => base(body, parts, *ptr, m)?,
                        _ => Base::Other,
                    },
                    _ => Base::Other,
                };
                hold(m, held, entry)?;
                match (to, read) {
                    (Base::Object(o), _) if one && names_function(body, parts, params, *val) => {
                        found.functions.insert(o);
                    }
                    (Base::Object(o), Base::Object(from)) => found.copies.push((from, o)),
                    (Base::Object(o), _) => {
                        found.others.insert(o);
                    }
                    _ => return Ok(None),
                }
            }
            InstKind::Call(call) => {
                let Callee::Llvm {
                    op: LlvmIntrinsic::Memcpy { .. },
                    ..
                } = call.callee
                else {
                    continue;
                };
                let [dst, src, ..] = *call.args else {
                    continue;
                };
                let Base::Object(o) = base(body, parts, dst, m)? else {
                    // Such a copy can bring another thread pointer into an object that counts as
                    // one of functions alone. A comparison read as words is right for it too: its
                    // cell holds its word as a function's does, 0 for null, and two pointers are
                    // equal where their words are.
                    continue;
                };
                hold(m, held, entry)?;
                match base(body, parts, src, m)? {
                    Base::Object(from) => found.copies.push((from, o)),
                    Base::Constant(g) => {
                        let init = parts.globals.get(g).and_then(|g| g.init);
                        let function = match init {
                            Some(c) => match seen.get(&c) {
                                Some(&known) => known,
                                None => {
                                    let holds = holds_function(parts, c, m, held)?;
                                    seen.insert(c, holds);
                                    holds
                                }
                            },
                            None => false,
                        };
                        if function {
                            found.functions.insert(o);
                        }
                    }
                    Base::Other => {
                        found.others.insert(o);
                    }
                }
            }
            _ => {}
        }
    }
    if found.functions.is_empty() {
        return Ok(None);
    }
    // A copy holds what its source does. Each round adds an object to one of the sets, or is the
    // last.
    loop {
        let mut more = false;
        for (from, to) in &found.copies {
            m.tick(1)?;
            for set in [&mut found.functions, &mut found.others] {
                if set.contains(from) && !set.contains(to) {
                    hold(m, held, entry)?;
                    set.insert(*to);
                    more = true;
                }
            }
        }
        if !more {
            return Ok(Some(found));
        }
    }
}

/// Whether `v` is the null pointer, or undefined.
fn null(parts: &ModuleParts, v: Value) -> bool {
    matches!(v, Value::Const(c)
        if matches!(parts.consts.get(c).map(|k| &k.value),
            Some(Const::Null | Const::Undef | Const::Poison)))
}

/// Whether `ty`, a pointer or an aggregate that holds one, is a pointer to memory that is no thread's.
fn of_other_space(parts: &ModuleParts, ty: TypeId) -> bool {
    parts
        .types
        .ptr_space(ty)
        .is_some_and(|s| s != AddrSpace::Thread)
}

/// Whether thread pointer `v` is a function's by what makes it: its address or a choice of one, a
/// constant's, a table's entry, or a word an earlier pass made a pointer again.
fn names_function(body: &Body, parts: &ModuleParts, params: &[TypeId], v: Value) -> bool {
    if is_function((body, parts, params), v) {
        return true;
    }
    let Value::Inst(i) = v else {
        return false;
    };
    match body.insts.get(i).map(|x| &x.kind) {
        Some(kind) if reads_entry(kind) => true,
        Some(InstKind::Cast {
            op: CastOp::IntToPtr,
            v,
        }) => {
            let ty = body.value_ty(&parts.consts, params, *v);
            ty.and_then(|t| parts.types.int_bits(t)) == Some(32)
        }
        _ => false,
    }
}

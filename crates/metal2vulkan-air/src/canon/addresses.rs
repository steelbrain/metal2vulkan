//! Addresses that constant expressions make integers or compare, and integers they make addresses.
//!
//! **A program-scope object's address made an integer.**
//! A difference from a table's start is `sub i64 %p, ptrtoint (@table to i64)` where Metal's front
//! end leaves the start as it is written: in code built without optimization, and in optimized code
//! where `%p` is loaded from a constant or made of an integer. The address is
//! no constant of the module: the object lies where the pipeline or the threadgroup has it. So
//! [`expand`] makes such an operand the instructions it stands for, in front of the instruction
//! that reads it, and the translator sees the address taken as it sees any other's.
//!
//! **A number made a buffer pointer.** Programs mark the end of a list, or a place that holds
//! nothing, with a pointer no buffer has: `(device Node *)~0ul`. The front end leaves it a
//! constant, `inttoptr (i64 -1 to ptr addrspace(1))`, which names no object. [`marks`] makes each
//! such constant one instruction of the entry block, which every use reads, a PHI's too, so it is
//! the pointer a number of the run would make: an address, compared, chosen, passed on and stored
//! as the 64 bits it holds. Null, which is the number 0, stays the constant it is.
//!
//! **Addresses compared.** A program orders two program-scope objects, or picks one by their
//! order: `(a < b ? a : b)[1]` over two threadgroup arrays, or `p < b + 4` once the optimizer knows
//! `p`. The comparison is a constant expression, as is the choice made on it, for the objects lie
//! where the pipeline puts them. [`orders`] makes each an instruction of the entry block, before
//! any pass reads a body, so a comparison answers alike whether the compiler knew its operands or
//! the run does.
//!
//! An entry without any is as it was.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::ir::{
    AddrSpace, Body, CastOp, Const, ConstExpr, ConstId, Constant, FuncId, Idx, Inst, InstKind,
    ModuleParts, Type, Value,
};

use super::rewrite::{self, Becomes, Growth};

/// The most operations one operand's expression is followed through; one deeper stays a constant.
const DEEPEST: usize = 8;

/// Whether the integer constant `c` is worked out from an object's address, within `left`
/// operations.
fn of_an_address(parts: &ModuleParts, c: ConstId, left: usize) -> bool {
    let Some(Const::Expr(e)) = parts.consts.get(c).map(|c| &c.value) else {
        return false;
    };
    match e {
        ConstExpr::Cast {
            op: CastOp::PtrToInt,
            ops: [p],
        } => {
            let ty = parts.consts.get(*p).and_then(|p| parts.types.get(p.ty));
            matches!(
                ty,
                Some(Type::Ptr {
                    space: AddrSpace::Constant | AddrSpace::Threadgroup
                })
            )
        }
        ConstExpr::Cast { .. } | ConstExpr::BinOp { .. } => {
            left > 0 && (e.operands().iter()).any(|&c| of_an_address(parts, c, left - 1))
        }
        ConstExpr::Gep { .. } | ConstExpr::Compare { .. } | ConstExpr::Select { .. } => false,
    }
}

/// The value of the constant `c` at the end of `out`: `c` itself, or where it is worked out from
/// an object's address, the instructions it stands for.
fn worked_out(
    parts: &ModuleParts,
    out: &mut Body,
    c: ConstId,
    left: usize,
    m: &mut Meter,
) -> Result<Value, Error> {
    m.tick(1)?;
    if !of_an_address(parts, c, left) {
        return Ok(Value::Const(c));
    }
    let Some(constant) = parts.consts.get(c) else {
        return Ok(Value::Const(c));
    };
    let kind = match &constant.value {
        Const::Expr(ConstExpr::Cast { op, ops: [v] }) => {
            let v = worked_out(parts, out, *v, left.saturating_sub(1), m)?;
            InstKind::Cast { op: *op, v }
        }
        Const::Expr(ConstExpr::BinOp {
            op, ops: [a, b], ..
        }) => {
            let a = worked_out(parts, out, *a, left.saturating_sub(1), m)?;
            let b = worked_out(parts, out, *b, left.saturating_sub(1), m)?;
            InstKind::bin(*op, a, b)
        }
        _ => return Ok(Value::Const(c)),
    };
    let ty = constant.ty;
    Ok(Value::Inst(out.push_inst(Inst { ty, kind }, m)?))
}

/// `body` with each such operand's instructions in front of the instruction that reads it (the
/// module docs), a PHI's left as they are.
pub(super) fn expand(body: Body, parts: &mut ModuleParts, m: &mut Meter) -> Result<Body, Error> {
    let reads = |parts: &ModuleParts, kind: &InstKind| {
        let mut any = false;
        if !matches!(kind, InstKind::Phi { .. }) {
            kind.for_each_value(|v| {
                any |= matches!(v, Value::Const(c) if of_an_address(parts, c, DEEPEST));
            });
        }
        any
    };
    let mut any = false;
    for inst in body.insts.values() {
        m.tick(1)?;
        any |= reads(parts, &inst.kind);
    }
    if !any {
        return Ok(body);
    }
    let new = rewrite::expand(
        &body,
        parts,
        |parts, out, (_, inst), renamed, m| {
            if !reads(parts, &inst.kind) {
                return Ok(Becomes::Itself);
            }
            let mut kind = renamed.kind(&inst.kind);
            let mut taken = Vec::new();
            kind.for_each_value(|v| {
                if let Value::Const(c) = v {
                    if of_an_address(parts, c, DEEPEST) && !taken.contains(&c) {
                        taken.push(c);
                    }
                }
            });
            let mut made = Vec::with_capacity(taken.len());
            for c in taken {
                made.push((Value::Const(c), worked_out(parts, out, c, DEEPEST, m)?));
            }
            kind.for_each_value_mut(|v| {
                if let Some((_, new)) = made.iter().find(|(old, _)| old == v) {
                    *v = *new;
                }
            });
            let new = out.push_inst(Inst { ty: inst.ty, kind }, m)?;
            Ok(Becomes::Value(Value::Inst(new)))
        },
        m,
    )?;
    body.release(m);
    Ok(new)
}

/// Make each comparison and each choice that is a constant an instruction, in every body `reached`
/// takes (the module docs), and what is worked out from one.
pub(super) fn orders(
    parts: &mut ModuleParts,
    reached: Option<&[bool]>,
    m: &mut Meter,
) -> Result<(), Error> {
    let ordered = |c: &Constant, taken: &dyn Fn(ConstId) -> bool| match &c.value {
        Const::Expr(ConstExpr::Compare { .. } | ConstExpr::Select { .. }) => true,
        Const::Expr(e) => e.operands().iter().any(|&c| taken(c)),
        _ => false,
    };
    rewrite::scoped(m, |m, held| {
        let taken = which(parts, ordered, m, held)?;
        if !taken.contains(&true) {
            return Ok(());
        }
        for index in 0..parts.funcs.len() {
            let f = FuncId::from_index(index).ok_or_else(|| invariant("function id space"))?;
            if !reached.is_none_or(|r| r.get(index).copied().unwrap_or(false)) {
                continue;
            }
            let Some(body) = parts.funcs.get(f).and_then(|f| f.body.clone()) else {
                continue;
            };
            let new = made(&body, parts, &taken, m, held)?;
            drop(body);
            if let (Some(new), Some(function)) = (new, parts.funcs.get_mut(f)) {
                function.set_body(new, m);
            }
        }
        Ok(())
    })
}

/// `body` with each buffer pointer a constant makes of a number an instruction of the entry block
/// (the module docs).
pub(super) fn marks(body: Body, parts: &ModuleParts, m: &mut Meter) -> Result<Body, Error> {
    let marked = |c: &Constant, taken: &dyn Fn(ConstId) -> bool| {
        let space = parts.types.ptr_space(c.ty);
        matches!(space, Some(AddrSpace::Device | AddrSpace::Constant))
            && match &c.value {
                Const::Expr(ConstExpr::Cast {
                    op: CastOp::IntToPtr,
                    ops: [n],
                }) => {
                    let n = parts.consts.get(*n).map(|n| &n.value);
                    matches!(n, Some(Const::Int(n)) if *n != 0)
                }
                Const::Expr(ConstExpr::Cast { ops: [p], .. }) => taken(*p),
                Const::Expr(ConstExpr::Gep { ops, .. }) => ops.first().is_some_and(|&p| taken(p)),
                _ => false,
            }
    };
    rewrite::scoped(m, |m, held| {
        let taken = which(parts, marked, m, held)?;
        let new = made(&body, parts, &taken, m, held)?;
        Ok(match new {
            Some(new) => {
                body.release(m);
                new
            }
            None => body,
        })
    })
}

/// Per constant of the module, whether `takes` takes it, told whether it took one of the constants
/// this one is made of, which all come before it.
fn which(
    parts: &ModuleParts,
    takes: impl Fn(&Constant, &dyn Fn(ConstId) -> bool) -> bool,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<bool>, Error> {
    let mut taken = rewrite::filled(m, held, parts.consts.len(), false)?;
    for n in 0..taken.len() {
        m.tick(1)?;
        let c = ConstId::from_index(n).and_then(|c| parts.consts.get(c));
        let of = |c: ConstId| taken.get(c.index()).copied().unwrap_or(false);
        let this = c.is_some_and(|c| takes(c, &of));
        if let Some(slot) = taken.get_mut(n) {
            *slot = this;
        }
    }
    Ok(taken)
}

/// `body` with each constant of `taken` it reads one instruction of the entry block, behind those
/// for the constants of `taken` it is made of; `None` where it reads none.
fn made(
    body: &Body,
    parts: &ModuleParts,
    taken: &[bool],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Body>, Error> {
    let takes = |c: ConstId| taken.get(c.index()).copied().unwrap_or(false);
    let mut left: BTreeSet<ConstId> = BTreeSet::new();
    if taken.contains(&true) {
        for inst in body.insts.values() {
            m.tick(1)?;
            inst.kind.for_each_value(|v| {
                left.extend(constant(v).filter(|&c| takes(c)));
            });
        }
    }
    let Some((entry, _)) = body.blocks.iter().next().filter(|_| !left.is_empty()) else {
        return Ok(None);
    };
    // The last first: what one is made of comes before it.
    let mut order: Vec<ConstId> = Vec::new();
    while let Some(c) = left.pop_last() {
        rewrite::push(&mut order, c, m, held)?;
        let of = parts.consts.get(c).map_or(&[][..], |c| c.value.children());
        left.extend(of.iter().copied().filter(|&c| takes(c)));
    }
    let mut out = Growth::of(body, m, held)?;
    let mut values: BTreeMap<ConstId, Value> = BTreeMap::new();
    for &c in order.iter().rev() {
        m.tick(1)?;
        let of = |c: &ConstId| values.get(c).copied().unwrap_or(Value::Const(*c));
        let inst = parts.consts.get(c).and_then(|c| {
            let Const::Expr(e) = &c.value else {
                return None;
            };
            let kind = instruction(e, of)?;
            Some(Inst { ty: c.ty, kind })
        });
        let inst = inst.ok_or_else(|| invariant("a constant taken that is no expression"))?;
        let new = out.make(entry, inst, m, held)?;
        values.insert(c, Value::Inst(new));
    }
    let mut read = rewrite::copied(body, m)?;
    for inst in read.insts.values_mut() {
        m.tick(1)?;
        inst.kind.for_each_value_mut(|v| {
            if let Some(&new) = constant(*v).and_then(|c| values.get(&c)) {
                *v = new;
            }
        });
    }
    let new = rewrite::grown(&read, &out, m)?;
    read.release(m);
    Ok(Some(new))
}

/// The constant `v` is, if it is one.
fn constant(v: Value) -> Option<ConstId> {
    match v {
        Value::Const(c) => Some(c),
        Value::Arg(_) | Value::Inst(_) => None,
    }
}

/// The instruction that works out what `e` stands for, its operands named by `of`.
fn instruction(e: &ConstExpr, of: impl Fn(&ConstId) -> Value) -> Option<InstKind> {
    Some(match e {
        ConstExpr::Cast { op, ops: [v] } => InstKind::Cast { op: *op, v: of(v) },
        ConstExpr::BinOp {
            op, ops: [a, b], ..
        } => InstKind::bin(*op, of(a), of(b)),
        ConstExpr::Gep {
            src_ty,
            inbounds,
            ops,
        } => {
            let (base, indices) = ops.split_first()?;
            InstKind::Gep {
                src_ty: *src_ty,
                base: of(base),
                indices: indices.iter().map(of).collect(),
                inbounds: *inbounds,
            }
        }
        ConstExpr::Compare { pred, ops: [a, b] } => InstKind::icmp(*pred, of(a), of(b)),
        ConstExpr::Select { ops: [c, t, f] } => InstKind::select(of(c), of(t), of(f)),
    })
}

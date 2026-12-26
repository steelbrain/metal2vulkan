//! A program-scope object's address made an integer in a constant expression.
//!
//! A difference from a table's start is `sub i64 %p, ptrtoint (@table to i64)` where Metal's front
//! end leaves the start as it is written: in code built without optimization, and in optimized code
//! where `%p` is loaded from a constant or made of an integer. The address is
//! no constant of the module: the object lies where the pipeline or the threadgroup has it. So
//! [`expand`] makes such an operand the instructions it stands for, in front of the instruction
//! that reads it, and the translator sees the address taken as it sees any other's. An entry
//! without one is as it was.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{
    AddrSpace, Body, CastOp, Const, ConstExpr, ConstId, Inst, InstKind, ModuleParts, Type, Value,
};

use super::rewrite::{self, Becomes};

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
        ConstExpr::Gep { .. } => false,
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

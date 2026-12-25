//! Threadgroup pointers kept in memory threads share.
//!
//! A threadgroup pointer that a kernel stores in threadgroup, device or constant memory is there
//! the 8 bytes of its address, which any thread of the threadgroup reads back. In an entry that
//! stores one so, [`expand`] writes each such store as the store of the pointer's integer, and each
//! load of a threadgroup pointer from such memory as the integer's load made a pointer again. The
//! translator then holds one pointer in its integer form, and knows the pointers a load may give:
//! those the entry made integers of. An entry that stores none is as it was.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::Value;
use crate::ir::{AddrSpace, Body, CastOp, Const, Constant, Inst, InstKind, ModuleParts, Type};
use crate::ir::{TypeId, TypeTable};

use super::rewrite::{self, Becomes};

/// Whether `ty` is a pointer to threadgroup memory.
fn threadgroup(types: &TypeTable, ty: Option<TypeId>) -> bool {
    let ty = ty.and_then(|t| types.get(t));
    matches!(ty, Some(Type::Ptr { space }) if *space == AddrSpace::Threadgroup)
}

/// Whether `ty` is a pointer to memory threads share.
fn shared(types: &TypeTable, ty: Option<TypeId>) -> bool {
    let ty = ty.and_then(|t| types.get(t));
    matches!(ty, Some(Type::Ptr { space }) if matches!(
        space,
        AddrSpace::Threadgroup | AddrSpace::Device | AddrSpace::Constant
    ))
}

/// `body` with its threadgroup pointers in shared memory held as integers (the module docs).
/// `params` are the types of the function's parameters.
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Body, Error> {
    let stored = |parts: &ModuleParts, kind: &InstKind| {
        let ty = |v: Value| body.value_ty(&parts.consts, params, v);
        matches!(kind, InstKind::Store { val, ptr, atomic: None, .. }
            if threadgroup(&parts.types, ty(*val)) && shared(&parts.types, ty(*ptr)))
    };
    if !body.insts.values().any(|i| stored(parts, &i.kind)) {
        return Ok(body);
    }
    let word = parts.types.intern(Type::Int(64), m)?;
    let zero = Constant {
        ty: word,
        value: Const::Int(0),
    };
    let zero = Value::Const(parts.consts.intern(zero, m)?);
    let new = rewrite::expand(
        &body,
        parts,
        |parts, out, (_, inst), renamed, m| {
            if stored(parts, &inst.kind) {
                let mut kind = renamed.kind(&inst.kind);
                if let InstKind::Store { val, .. } = &mut kind {
                    let null = matches!(*val, Value::Const(c)
                        if parts.consts.get(c).is_some_and(|c| c.value == Const::Null));
                    *val = if null {
                        zero
                    } else {
                        let kind = InstKind::Cast {
                            op: CastOp::PtrToInt,
                            v: *val,
                        };
                        Value::Inst(out.push_inst(Inst { ty: word, kind }, m)?)
                    };
                }
                out.push_inst(Inst { ty: inst.ty, kind }, m)?;
                return Ok(Becomes::Nothing);
            }
            let InstKind::Load {
                ptr, atomic: None, ..
            } = inst.kind
            else {
                return Ok(Becomes::Itself);
            };
            let from = body.value_ty(&parts.consts, params, ptr);
            if !(threadgroup(&parts.types, Some(inst.ty)) && shared(&parts.types, from)) {
                return Ok(Becomes::Itself);
            }
            let kind = renamed.kind(&inst.kind);
            let read = out.push_inst(Inst { ty: word, kind }, m)?;
            let kind = InstKind::Cast {
                op: CastOp::IntToPtr,
                v: Value::Inst(read),
            };
            let made = out.push_inst(Inst { ty: inst.ty, kind }, m)?;
            Ok(Becomes::Value(Value::Inst(made)))
        },
        m,
    )?;
    body.release(m);
    Ok(new)
}

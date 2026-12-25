//! Switches over integers wider than 32 bits whose cases take more than 32 bits to name.
//!
//! The lowered `OpSwitch` selects on a 32-bit word. A switch whose every literal fits 32 bits needs
//! no change: lowering selects on the value's low word. [`expand`] gives any other a selector of
//! 32 bits that says which case the value is, a `select` for each case, each on whether the value
//! is the case's literal; the default's is the number of cases, which no case has.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::Value;
use crate::ir::{Body, Const, Constant, Inst, InstKind, IntPredicate, ModuleParts, Type, TypeId};

use super::rewrite::{self, invariant, Becomes};

/// Whether `kind` is a switch with a literal of more than 32 bits.
fn wide(kind: &InstKind) -> bool {
    matches!(kind, InstKind::Switch { cases, .. }
        if cases.iter().any(|&(literal, _)| literal > u64::from(u32::MAX)))
}

/// `body` with each switch that has a literal of more than 32 bits selecting on which case its
/// value is (the module docs). `params` are the types of the function's parameters.
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Body, Error> {
    if !body.insts.values().any(|i| wide(&i.kind)) {
        return Ok(body);
    }
    let i1 = parts.types.intern(Type::Int(1), m)?;
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let new = rewrite::expand(
        &body,
        parts,
        |parts, out, (_, inst), renamed, m| {
            let InstKind::Switch {
                v: on,
                default,
                ref cases,
                ref hints,
            } = inst.kind
            else {
                return Ok(Becomes::Itself);
            };
            if !wide(&inst.kind) {
                return Ok(Becomes::Itself);
            }
            let ty = body.value_ty(&parts.consts, params, on);
            let ty = ty.ok_or_else(|| invariant("a switch on a value without a type"))?;
            let v = renamed.value(on);
            let mut int = |ty: TypeId, value: u64, m: &mut Meter| {
                let value = Const::Int(value);
                parts
                    .consts
                    .intern(Constant { ty, value }, m)
                    .map(Value::Const)
            };
            let mut which = int(i32t, cases.len() as u64, m)?;
            let mut numbered = Vec::with_capacity(cases.len());
            for (n, &(literal, to)) in (0u64..).zip(cases.iter()) {
                let same = InstKind::icmp(IntPredicate::Eq, v, int(ty, literal, m)?);
                let c = Value::Inst(out.push_inst(Inst { ty: i1, kind: same }, m)?);
                let pick = InstKind::select(c, int(i32t, n, m)?, which);
                which = Value::Inst(out.push_inst(
                    Inst {
                        ty: i32t,
                        kind: pick,
                    },
                    m,
                )?);
                numbered.push((n, to));
            }
            let kind = InstKind::Switch {
                v: which,
                default,
                cases: numbered.into(),
                hints: *hints,
            };
            out.push_inst(Inst { ty: inst.ty, kind }, m)?;
            Ok(Becomes::Nothing)
        },
        m,
    )?;
    body.release(m);
    Ok(new)
}

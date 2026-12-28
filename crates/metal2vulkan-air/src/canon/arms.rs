//! The arms of each function apart, where Metal's backend decides them apart.
//!
//! Metal's backend speculates a branch's short arms ([`speculate`](super::speculate)) a function at
//! a time, before it inlines a call its compiler left: an arm that calls such a function, or that
//! sets a variable one was given, keeps its lanes, though inlining would leave neither. A function
//! compiled without optimization is decided as it lies, its variables still in memory. So where the
//! functions an entry reaches call one another, or one of them is not optimized, each is decided
//! here, before the inliner joins them, and what inlining makes of them is not decided again.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{Callee, FuncId, Function, Idx, InstKind, ModuleParts};

use super::rewrite::{invariant, scoped};
use super::speculate::{answers_by_branch, expanded, Of};

/// The functions of `parts` with a body that `reached` names (all, when `None`).
fn defined<'a>(
    parts: &'a ModuleParts,
    reached: Option<&'a [bool]>,
) -> impl Iterator<Item = (FuncId, &'a Function)> {
    (parts.funcs.iter())
        .filter(|(_, f)| f.body.is_some())
        .filter(move |(id, _)| reached.is_none_or(|r| r.get(id.index()).copied().unwrap_or(false)))
}

/// Whether `function` holds a group operation whose lanes a speculated arm changes.
fn answers(function: &Function) -> bool {
    function.body.as_deref().is_some_and(answers_by_branch)
}

/// Whether `function` calls a function of a library.
fn calls(function: &Function) -> bool {
    let call = |k: &InstKind| {
        matches!(k, InstKind::Call(c)
            if matches!(c.callee, Callee::Direct(_) | Callee::Indirect { .. }))
    };
    (function.body.as_deref()).is_some_and(|b| b.insts.values().any(|i| call(&i.kind)))
}

/// Whether the arms of the functions `reached` names are decided function by function: one holds a
/// group operation whose lanes they change, and one calls another or is not optimized.
pub(super) fn apart(
    parts: &ModuleParts,
    reached: Option<&[bool]>,
    m: &mut Meter,
) -> Result<bool, Error> {
    for (_, f) in defined(parts, reached) {
        let insts = f.body.as_ref().map_or(0, |b| b.insts.len());
        m.tick(u32::try_from(insts).unwrap_or(u32::MAX))?;
    }
    Ok(defined(parts, reached).any(|(_, f)| answers(f))
        && defined(parts, reached).any(|(_, f)| calls(f) || (f.attrs.optnone && answers(f))))
}

/// Speculate the arms of each function `reached` names that is unoptimized as `unoptimized` says,
/// and whether a branch of one is of a shape no measurement decides.
pub(super) fn speculate(
    parts: &mut ModuleParts,
    reached: Option<&[bool]>,
    unoptimized: bool,
    m: &mut Meter,
) -> Result<bool, Error> {
    let mut unmeasured = false;
    let wanted: Vec<FuncId> = defined(parts, reached)
        .filter(|(_, f)| f.attrs.optnone == unoptimized && answers(f))
        .map(|(id, _)| id)
        .collect();
    let bytes = wanted.capacity() * std::mem::size_of::<FuncId>();
    scoped(m, |m, held| {
        m.charge(bytes)?;
        *held += bytes;
        for id in wanted {
            let (next, unknown) = {
                let f = (parts.funcs.get(id)).ok_or_else(|| invariant("function out of range"))?;
                let Some(body) = f.body.as_deref() else {
                    continue;
                };
                let of = Of {
                    param_tys: parts.params(id).unwrap_or_default(),
                    params: &f.params,
                    attrs: Some(&f.attrs),
                    funcs: &parts.funcs,
                };
                expanded(body, (&parts.types, &parts.consts), of, m)?
            };
            unmeasured |= unknown;
            if let (Some(next), Some(f)) = (next, parts.funcs.get_mut(id)) {
                f.set_body(next, m);
            }
        }
        Ok(())
    })?;
    Ok(unmeasured)
}

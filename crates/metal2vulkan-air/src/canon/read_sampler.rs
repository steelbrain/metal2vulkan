//! A choice among read samplers.
//!
//! Metal's front end passes `air.get_read_sampler()` as the sampler of each `read` of a sampled
//! texture. Where two arms read alike, its optimizer makes their reads one, after the arms, whose
//! sampler is a PHI (or a `select`) of the arms' own calls. Every such call answers the one read
//! sampler, which is no value a program holds: a choice among them alone is any of them, and
//! [`expand`] makes it the first, called in the entry block. A choice with any other sampler in it
//! stays, and lowering refuses it.

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, SamplerOp};
use crate::ir::{Body, Const, Idx, Inst, InstId, InstKind, ModuleParts, Value};

use super::rewrite::{apply, filled, invariant, scoped, BodyEdit};

/// Whether `inst` is a call of `air.get_read_sampler`.
fn is_call(inst: &Inst) -> bool {
    matches!(
        inst.kind.air_call(),
        Some((_, AirIntrinsic::Sampler(SamplerOp::GetReadSampler), _))
    )
}

/// Whether `inst` is a choice whose every side `is` allows.
fn chooses(inst: &Inst, is: impl Fn(Value) -> bool) -> bool {
    match &inst.kind {
        InstKind::Phi { incoming, .. } => incoming.iter().all(|&(v, _)| is(v)),
        InstKind::Select { t, f, .. } => is(*t) && is(*f),
        _ => false,
    }
}

/// Make each choice among read samplers of `body` the read sampler (the module docs).
pub(super) fn expand(mut body: Body, parts: &ModuleParts, m: &mut Meter) -> Result<Body, Error> {
    let Some((first, ty)) = (body.insts.iter()).find_map(|(i, x)| is_call(x).then_some((i, x.ty)))
    else {
        return Ok(body);
    };
    scoped(m, |m, held| {
        // Every choice of the call's type, less each with a side that is neither a read sampler nor
        // such a choice nor undefined, until none goes.
        let mut choice = filled(m, held, body.insts.len(), false)?;
        for ((_, inst), flag) in body.insts.iter().zip(&mut choice) {
            *flag = inst.ty == ty && chooses(inst, |_| true);
        }
        let is = |choice: &[bool], v: Value| match v {
            Value::Inst(i) => {
                choice.get(i.index()).copied().unwrap_or(false)
                    || body.insts.get(i).is_some_and(is_call)
            }
            Value::Const(c) => matches!(
                parts.consts.get(c).map(|c| &c.value),
                Some(Const::Undef | Const::Poison)
            ),
            _ => false,
        };
        loop {
            m.tick(u32::try_from(body.insts.len()).unwrap_or(u32::MAX))?;
            let gone: Vec<InstId> = (body.insts.iter())
                .filter(|(i, inst)| {
                    choice.get(i.index()) == Some(&true) && !chooses(inst, |v| is(&choice, v))
                })
                .map(|(i, _)| i)
                .collect();
            if gone.is_empty() {
                break;
            }
            for i in gone {
                if let Some(flag) = choice.get_mut(i.index()) {
                    *flag = false;
                }
            }
        }
        if !choice.contains(&true) {
            return Ok(());
        }
        let mut edit = BodyEdit::keep_all(&body, m, held)?;
        for (i, _) in body.insts.iter() {
            if choice.get(i.index()) == Some(&true) {
                edit.replace(i, Value::Inst(first));
            }
        }
        let (entry, _) = (body.blocks.iter().next()).ok_or_else(|| invariant("no entry block"))?;
        if body.block_of(first) != Some(entry) {
            edit.moved.insert(first, entry);
        }
        apply(&mut body, &edit, &|c| c, m)
    })?;
    Ok(body)
}

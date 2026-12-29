//! Which level queries take the tie that keeps them in their quad ([`tied`]).
//!
//! `OpImageQueryLod` takes the level from the derivatives of its quad, so it is right only where
//! the four pixels run it together, which is where the function has it. With two of NVIDIA's
//! drivers (620.85.02 on an RTX 2080, 615.71.09 on an RTX 5080) a query answers as if it stood in
//! the branch that alone uses its answer, where its coordinate is used again after it: the pixels
//! that take the branch read the levels 0 and -32 of a coordinate that does not move. No sample and
//! no derivative does so there.
//!
//! So a query whose answer leads to nothing in its own block has its level made
//! `NMin(level, level + |DPdx(level)|)` ([`super::emit()`]): its derivative needs the level of the
//! whole quad there. That is `level` for every level: a finite one is no greater than the sum, and
//! beside an infinite or a NaN one, whose sum is a NaN or that infinity, `NMin` takes the operand
//! that is no NaN, where `FMin` may take either. A driver that finds it to be `level` may drop it.

use std::collections::BTreeSet;

use crate::air::intrinsics::{AirIntrinsic, LlvmIntrinsic, LodMode, TexOp};
use crate::air::ir::{Body, Callee, InstId, InstKind, Value};
use crate::budget::Meter;
use crate::error::Error;

/// The level queries of `body` whose answer leads to no effect, no branch and no derivative of
/// their own block, each block read once from its end. The set is the caller's to charge.
pub(super) fn tied(body: &Body, m: &mut Meter) -> Result<BTreeSet<InstId>, Error> {
    let mut found = BTreeSet::new();
    let mut read = BTreeSet::new();
    for (_, block) in body.blocks.iter() {
        read.clear();
        for at in block.inst_ids().rev() {
            m.tick(1)?;
            let Some(inst) = body.insts.get(at) else {
                continue;
            };
            let reaches = read.remove(&at);
            if is_query(&inst.kind) && !reaches {
                found.insert(at);
            }
            if reaches || !is_value(&inst.kind) {
                inst.kind.for_each_value(|v| {
                    if let Value::Inst(d) = v {
                        read.insert(d);
                    }
                });
            }
        }
    }
    Ok(found)
}

/// Whether `kind` is a `calculate_clamped_lod` or `calculate_unclamped_lod`.
fn is_query(kind: &InstKind) -> bool {
    texture_op(kind).is_some_and(|op| matches!(op, TexOp::CalculateLod { .. }))
}

fn texture_op(kind: &InstKind) -> Option<TexOp> {
    let InstKind::Call(call) = kind else {
        return None;
    };
    match call.callee {
        Callee::Air {
            op: AirIntrinsic::Texture(t),
            ..
        } => Some(t.op),
        _ => None,
    }
}

/// Whether `kind` only makes a value of its operands, wherever it stands: a driver may move it with
/// them. Every other instruction holds its operands in its block.
fn is_value(kind: &InstKind) -> bool {
    match kind {
        InstKind::BinOp { .. }
        | InstKind::FNeg { .. }
        | InstKind::Cast { .. }
        | InstKind::ICmp { .. }
        | InstKind::FCmp { .. }
        | InstKind::Select { .. }
        | InstKind::Freeze(_)
        | InstKind::ExtractElement { .. }
        | InstKind::InsertElement { .. }
        | InstKind::ShuffleVector { .. }
        | InstKind::ExtractValue { .. }
        | InstKind::InsertValue { .. }
        | InstKind::Gep { .. }
        | InstKind::Phi { .. } => true,
        InstKind::Load {
            volatile, atomic, ..
        } => !volatile && atomic.is_none(),
        InstKind::Call(call) => match &call.callee {
            Callee::Air { op, .. } => match op {
                AirIntrinsic::Math(_)
                | AirIntrinsic::Convert(_)
                | AirIntrinsic::Pack(_)
                | AirIntrinsic::BoolReduce(_) => true,
                AirIntrinsic::Texture(t) => matches!(
                    t.op,
                    TexOp::Sample {
                        lod: LodMode::Level,
                        ..
                    } | TexOp::SampleGrad { .. }
                        | TexOp::Gather { .. }
                        | TexOp::Read
                ),
                _ => false,
            },
            Callee::Llvm { op, .. } => matches!(
                op,
                LlvmIntrinsic::Float { .. } | LlvmIntrinsic::Int { .. } | LlvmIntrinsic::Abs { .. }
            ),
            _ => false,
        },
        _ => false,
    }
}

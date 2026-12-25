//! The words of an argument buffer's indirect-command objects.
//!
//! The field of a command-buffer or compute or render pipeline-state member holds its word: a
//! command buffer's is the resource ID the program or the host wrote there, the device address of
//! its records (`lower::access::icb`), and a pipeline state's is its own. Metal lays a Tier 2
//! argument buffer out as the equivalent C structure, whose contents the GPU and the CPU may both
//! modify, so an access to those bytes is a plain access of the buffer's memory, as an access to
//! any other member's is. A pointer load of one such field that an encoder operation takes is the
//! object's handle (`Walk::seed_loaded`, `lower::access::object`); any other load of one, a copy's
//! among them, loads its eight bytes as a device pointer's.

use std::collections::BTreeSet;

use crate::air::abi::{AbiHandle, StructInfo};
use crate::air::intrinsics::AirIntrinsic;
use crate::air::ir::{Body, Callee, InstId, InstKind, Value};
use crate::budget::{tree_bytes, Meter};
use crate::error::Error;

/// Whether a handle is an indirect-command object: a command buffer or a compute or render
/// pipeline state.
pub(super) fn is_object(h: AbiHandle) -> bool {
    matches!(
        h,
        AbiHandle::CommandBuffer | AbiHandle::ComputePipelineState | AbiHandle::RenderPipelineState
    )
}

/// The instructions whose value an encoder operation of `body` takes: none where no layout of
/// `structs` holds an indirect-command object.
pub(super) fn encoded(
    structs: &[StructInfo],
    body: &Body,
    m: &mut Meter,
) -> Result<BTreeSet<InstId>, Error> {
    let mut taken = BTreeSet::new();
    let objects =
        |s: &StructInfo| (s.members.iter()).any(|mem| mem.handle().is_some_and(is_object));
    if !structs.iter().any(objects) {
        return Ok(taken);
    }
    let entry = tree_bytes(1, std::mem::size_of::<InstId>());
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Call(call) = &inst.kind else {
            continue;
        };
        if !matches!(
            call.callee,
            Callee::Air {
                op: AirIntrinsic::IndirectCommand(_),
                ..
            }
        ) {
            continue;
        }
        for a in &call.args {
            if let Value::Inst(i) = a {
                m.charge(entry)?;
                taken.insert(*i);
            }
        }
    }
    Ok(taken)
}

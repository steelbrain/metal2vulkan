//! Reads of an argument the pipeline's function constants removed.
//!
//! Specialization makes each observed read of a texture argument the constants removed (a read,
//! sample, gather, query, or atomic), or each sample through a removed sampler argument,
//! [`FunctionConstant::AbsentRead`] (`air::canon::interface`). Metal gives such a read no value:
//! its compiler dropped a store of one, made a fragment color computed from one all-zero, and,
//! beside a removed texture table, dropped a kernel's whole body, so no one translation is Metal's.
//! The read writes no status: it takes the zero of its result's type (a read's zeros and a
//! query's size of 0, which the nil texture, set 1's element 0, answers too) and fetches nothing,
//! and a write of a removed texture is dropped.
//!
//! A load or atomic of threadgroup memory the constants removed is the same read
//! ([`FunctionConstant::AbsentMemory`]), and so is a texture operation on a removed texture or
//! sampler that lowering reaches through memory, an aggregate, a table, or a merge
//! (`texture::AbsentArgument`).

use crate::air::intrinsics::{AirIntrinsic, FunctionConstant};
use crate::air::ir::{Callee, Inst, InstId, InstKind, Type, Value, ValueId};
use crate::error::Error;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::DemoteTy;
use crate::spirv::ir::Constant;

/// An absent read ([`FunctionConstant::AbsentRead`]): zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbsentRead {
    /// The lowered representation of the read's result; `None` for a read of no result.
    pub result: Option<DemoteTy>,
}

impl AbsentRead {
    /// The census name.
    pub fn name(&self) -> &'static str {
        "access.absent_read"
    }

    /// An upper estimate of the SPIR-V words one read emits: none, the zero is a constant.
    pub fn words(&self) -> u32 {
        0
    }
}

/// Select the read of `inst` when it is a [`FunctionConstant::AbsentRead`] or
/// [`FunctionConstant::AbsentMemory`] call, `None` otherwise.
pub fn select(cx: &mut SelectCx<'_>, at: InstId, inst: &Inst) -> Result<Option<AbsentRead>, Error> {
    let InstKind::Call(call) = &inst.kind else {
        return Ok(None);
    };
    let Callee::Air {
        op:
            AirIntrinsic::FunctionConstant(
                FunctionConstant::AbsentRead(_) | FunctionConstant::AbsentMemory(_),
            ),
        ..
    } = call.callee
    else {
        return Ok(None);
    };
    let result = match cx.entry.module.types().get(inst.ty) {
        Some(Type::Void) => None,
        _ => Some(cx.lowered_repr(Value::Inst(at), inst.ty)?),
    };
    Ok(Some(AbsentRead { result }))
}

/// Emit absent read `s`, whose result is `vid`: define the result as zero.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    s: &AbsentRead,
) -> BResult<()> {
    let Some(d) = &s.result else {
        return Ok(());
    };
    let Some(ty) = crate::lower::arith::spirv_type(fb.module(), d)? else {
        return Err(cx.fail("an absent read without a lowered result type"));
    };
    let zero = fb.module().constant(Constant::Null { ty })?;
    let zero = fb.module().const_value(zero)?;
    cx.define(vid, zero);
    Ok(())
}

//! OpenCL C's work-group copies as plain accesses ([`GroupCopy`]).
//!
//! OpenCL C (1.2, section 6.12.10) has every work-item of a work-group call `async_work_group_copy`
//! alike, and lets the copied elements be read once `wait_group_events` has returned. After inlining
//! and before SCCP, [`expand`] makes each such call of a kernel a call of a function built here, and
//! inlines it:
//!
//! - **A copy** of `n` elements is shared by the threadgroup's threads: thread `t` of `s`
//!   (`thread_index_in_threadgroup`, the product of `threads_per_threadgroup`) copies elements
//!   `t, t + s, ...`. A strided copy reads (from device memory) or writes (to it) every
//!   `stride`-th element there, and packs them in threadgroup memory.
//! - **An event** is the null threadgroup pointer, a copy's too: nothing reads one.
//! - **A wait** is a threadgroup barrier over both memories, so each thread's part is visible to all
//!   of them.
//!
//! A copy is done when its call returns, so an event nobody waits for changes nothing else.

use crate::abi::{EntryPoint, Stage};
use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, GroupCopy, NumTy};
use crate::ir::{
    AddrSpace, ArgIdx, BinOp, Body, Call, CastOp, Const, FuncId, InstKind, ModuleParts, Type,
    TypeId, Value,
};

use super::inline;
use super::out::Out;

/// Make each work-group copy, null event and wait of kernel `ep`'s inlined `body` a call of a
/// function built for its declaration, and inline the result.
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    ep: &EntryPoint,
    m: &mut Meter,
) -> Result<Body, Error> {
    if !matches!(ep.stage, Stage::Kernel { .. }) {
        return Ok(body);
    }
    let key = |_: &ModuleParts, _: &Body, kind: &InstKind| match kind.air_call()? {
        (decl, AirIntrinsic::GroupCopy(copy), _) => Some((copy, decl)),
        _ => None,
    };
    let build = |parts: &mut ModuleParts, key, _: &Call, m: &mut Meter| function(parts, key, m);
    inline::inline_built(body, parts, ep.func, key, build, m)
}

/// The function of `copy` declared by `decl`, whose parameters are the call's operands.
fn function(
    parts: &mut ModuleParts,
    (copy, decl): (GroupCopy, FuncId),
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let (_, ty, ret, params) = inline::declared(parts, decl)?;
    let mut out = Out::new(parts);
    out.blocks.open(None)?;
    match copy {
        GroupCopy::Copy {
            ty,
            inward,
            strided,
        } => elements(&mut out, ty, inward, strided, m)?,
        GroupCopy::NullEvent => {}
        GroupCopy::Wait => barrier(&mut out, m)?,
    }
    let event = match copy {
        GroupCopy::Wait => None,
        _ => Some(out.constant(ret, Const::Null, m)?),
    };
    out.ret(event, m)?;
    out.define("group_copy", (ty, params.len()), m)
}

/// The calling thread's part of a copy of elements of type `ty`: the function's operands are the
/// two pointers, the count and, where `strided`, the stride.
fn elements(
    out: &mut Out<'_>,
    ty: NumTy,
    inward: bool,
    strided: bool,
    m: &mut Meter,
) -> Result<(), Error> {
    let arg = |i: u32| Value::Arg(ArgIdx::new(i));
    let (i32t, i64t) = (out.int_ty(32, m)?, out.int_ty(64, m)?);
    let elem = value(out, ty, m)?;
    let bytes = u64::from(ty.elem.bits() / 8) * u64::from(ty.lanes.next_power_of_two());
    let index = out.intrinsic("air.get_local_linear_id.i32", i32t, &[], &[], m)?;
    let mut threads = out.k32(1, m)?;
    for dim in 0..3 {
        let dim = out.k32(dim, m)?;
        let size = out.intrinsic("air.get_local_size.i32", i32t, &[i32t], &[dim], m)?;
        threads = out.bin(i32t, BinOp::Mul, threads, size, m)?;
    }
    let first = out.cast(CastOp::ZExt, index, i64t, m)?;
    let threads = out.cast(CastOp::ZExt, threads, i64t, m)?;
    let (to, from) = match inward {
        true => (AddrSpace::Threadgroup, AddrSpace::Device),
        false => (AddrSpace::Device, AddrSpace::Threadgroup),
    };
    out.range_loop(
        (i64t, first, arg(2), threads),
        &[],
        m,
        &mut |out, i, _, m| {
            let far = match strided {
                true => out.bin(i64t, BinOp::Mul, i, arg(3), m)?,
                false => i,
            };
            let (written, read) = match inward {
                true => (i, far),
                false => (far, i),
            };
            let from = at(out, (elem, from), arg(1), read, m)?;
            let v = out.load(elem, from, bytes, m)?;
            let to = at(out, (elem, to), arg(0), written, m)?;
            out.store(v, to, bytes, m)?;
            Ok(Vec::new())
        },
    )?;
    Ok(())
}

/// Element `index` of the elements of type `elem` at `base`, a pointer in `space`.
fn at(
    out: &mut Out<'_>,
    (elem, space): (TypeId, AddrSpace),
    base: Value,
    index: Value,
    m: &mut Meter,
) -> Result<Value, Error> {
    let ptr = out.ptr_ty(space, m)?;
    let kind = InstKind::Gep {
        src_ty: elem,
        base,
        indices: Box::new([index]),
        inbounds: false,
    };
    out.push(ptr, kind, m)
}

/// The IR type of `ty`.
fn value(out: &mut Out<'_>, ty: NumTy, m: &mut Meter) -> Result<TypeId, Error> {
    let elem = out.ty(super::vector_data::element(ty.elem)?, m)?;
    match ty.lanes {
        1 => Ok(elem),
        len => out.ty(Type::Vector { elem, len }, m),
    }
}

/// A threadgroup barrier over device and threadgroup memory: both flags, which OpenCL C and Metal
/// number the other way round.
fn barrier(out: &mut Out<'_>, m: &mut Meter) -> Result<(), Error> {
    const NAME: &str = "air.wg.barrier";
    let void = out.ty(Type::Void, m)?;
    let i32t = out.int_ty(32, m)?;
    let ordered = inline::declares(out.parts, NAME, 3);
    // Threadgroup scope (1), and `memory_order_seq_cst` (5) in the form that states an order.
    let (flags, order, scope) = (out.k32(3, m)?, out.k32(5, m)?, out.k32(1, m)?);
    match ordered {
        true => out.intrinsic(NAME, void, &[i32t; 3], &[flags, order, scope], m)?,
        false => out.intrinsic(NAME, void, &[i32t; 2], &[flags, scope], m)?,
    };
    Ok(())
}

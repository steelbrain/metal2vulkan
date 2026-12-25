//! OpenCL C's `shuffle` and `shuffle2` as reads of their operands' elements.
//!
//! Lane `i` of `shuffle(x, mask)` is element `mask[i]` of `x`, and of `shuffle2(x, y, mask)` element
//! `mask[i]` of `x`'s elements followed by `y`'s. OpenCL C (1.2, section 6.12.12) reads only the low
//! bits of a mask's element that number the elements there are: `mask[i] mod m`, and `mod 2 m` for
//! `shuffle2`, `m` the lanes of `x`. [`expand`] makes each call a call of a function built here, and
//! inlines it, before SCCP, so a constant mask reads constant lanes.

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, Shuffle};
use crate::ir::{
    ArgIdx, BinOp, Body, Call, CastOp, Const, FuncId, InstKind, IntPredicate, ModuleParts, Type,
    TypeId, Value,
};

use super::inline;
use super::out::Out;
use super::rewrite::invariant;

/// Make each `shuffle` and `shuffle2` of the entry `func`'s inlined `body` a call of a function
/// built for its declaration, and inline the result.
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    func: FuncId,
    m: &mut Meter,
) -> Result<Body, Error> {
    let key = |_: &ModuleParts, _: &Body, kind: &InstKind| match kind.air_call()? {
        (decl, AirIntrinsic::Shuffle(s), _) => Some((s, decl)),
        _ => None,
    };
    let build = |parts: &mut ModuleParts, key, _: &Call, m: &mut Meter| function(parts, key, m);
    inline::inline_built(body, parts, func, key, build, m)
}

/// The element type of vector type `ty`.
fn element(parts: &ModuleParts, ty: TypeId) -> Result<TypeId, Error> {
    match parts.types.get(ty) {
        Some(Type::Vector { elem, .. }) => Ok(*elem),
        _ => Err(invariant("a shuffle of no vector")),
    }
}

/// The function of shuffle `s` declared by `decl`, whose parameters are the call's operands.
fn function(
    parts: &mut ModuleParts,
    (s, decl): (Shuffle, FuncId),
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let (_, ty, ret, params) = inline::declared(parts, decl)?;
    let mask_ty = *(params.last()).ok_or_else(|| invariant("a shuffle without its mask"))?;
    let (lane_ty, index_ty) = (element(parts, ret)?, element(parts, mask_ty)?);
    let index_bits = s.to.elem.bits();
    let arg = |i: usize| Value::Arg(ArgIdx::new(i as u32));
    let mask = arg(params.len() - 1);
    let mut out = Out::new(parts);
    out.blocks.open(None)?;
    let (i32t, i1t) = (out.int_ty(32, m)?, out.int_ty(1, m)?);
    let mut vec = out.constant(ret, Const::Undef, m)?;
    for i in 0..s.to.lanes {
        let idx = out.k32(i, m)?;
        let read = InstKind::ExtractElement { vec: mask, idx };
        let index = out.push(index_ty, read, m)?;
        let index = match index_bits {
            32 => index,
            0..32 => out.cast(CastOp::ZExt, index, i32t, m)?,
            _ => out.cast(CastOp::Trunc, index, i32t, m)?,
        };
        let within = out.i32k(BinOp::And, index, s.from - 1, m)?;
        let of = |vec: Value, out: &mut Out<'_>, m: &mut Meter| {
            out.push(lane_ty, InstKind::ExtractElement { vec, idx: within }, m)
        };
        let mut elt = of(arg(0), &mut out, m)?;
        if s.two {
            let second = of(arg(1), &mut out, m)?;
            let high = out.i32k(BinOp::And, index, s.from, m)?;
            let none = out.k32(0, m)?;
            let first = out.push(i1t, InstKind::icmp(IntPredicate::Eq, high, none), m)?;
            elt = out.push(lane_ty, InstKind::select(first, elt, second), m)?;
        }
        vec = out.push(ret, InstKind::InsertElement { vec, elt, idx }, m)?;
    }
    out.ret(Some(vec), m)?;
    out.define("shuffle", (ty, params.len()), m)
}

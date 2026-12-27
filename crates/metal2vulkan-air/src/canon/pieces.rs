//! A body rebuilt with some memory copies replaced by the typed moves they are.
//!
//! A `memcpy` of a texture table's handles ([`super::table_copy`]), or of a constant table's
//! samplers ([`super::const_tables`]), moves bytes that lowering reads as pointers. Each such call is
//! replaced, in its place, by [`Piece`]s: a typed load from the source and a store of it into the
//! destination, each at a constant byte distance from the call's own pointer operands.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::gep::{self, Step};
use crate::ir::{AddrSpace, Align, Body, CastOp, Const, ConstTable, Constant, FuncId};
use crate::ir::{Inst, InstId, InstKind, ModuleParts, Type, TypeId, TypeLayouts, TypeTable, Value};

use super::rewrite::{expand, invariant, Becomes};

/// One typed move replacing part of a copy: a load of `ty` from the source at byte distance
/// `at`, stored into the destination at `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub at: u64,
    pub ty: TypeId,
}

/// A copy's replacement: its source and destination operands, and its pieces in order, with the
/// alignments their accesses state.
#[derive(Clone, Debug)]
pub(super) struct Replacement {
    pub src: Value,
    pub dst: Value,
    pub pieces: Vec<Piece>,
    /// What its loads assume.
    pub read: Option<Align>,
    /// What its stores do.
    pub written: Option<Align>,
    /// The destination's address space.
    pub to: AddrSpace,
}

impl Replacement {
    /// The replacement of a copy into thread memory, whose operands promise no alignment.
    pub(super) fn copy(src: Value, dst: Value, pieces: Vec<Piece>) -> Replacement {
        Replacement {
            src,
            dst,
            pieces,
            read: Align::from_bytes(1),
            written: Align::from_bytes(1),
            to: AddrSpace::Thread,
        }
    }

    /// The bytes the ledger holds for the replacement's pieces.
    pub(super) fn bytes(&self) -> usize {
        self.pieces.capacity() * std::mem::size_of::<Piece>()
    }
}

/// The types an address a number of bytes past another is built from: the byte's, and its index's.
#[derive(Clone, Copy)]
pub(super) struct Bytes {
    byte: TypeId,
    index: TypeId,
}

impl Bytes {
    pub fn new(types: &mut TypeTable, m: &mut Meter) -> Result<Bytes, Error> {
        Ok(Bytes {
            byte: types.intern(Type::Int(8), m)?,
            index: types.intern(Type::Int(64), m)?,
        })
    }

    /// `base`, of pointer type `ty`, `at` bytes on in its object: `base` itself at 0.
    pub fn past(
        self,
        out: &mut Body,
        consts: &mut ConstTable,
        (ty, base): (TypeId, Value),
        at: u64,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        if at == 0 {
            return Ok(base);
        }
        let at = Constant {
            ty: self.index,
            value: Const::Int(at),
        };
        let kind = InstKind::Gep {
            src_ty: self.byte,
            base,
            indices: Box::new([Value::Const(consts.intern(at, m)?)]),
            inbounds: true,
        };
        out.push_inst(Inst { ty, kind }, m).map(Value::Inst)
    }
}

/// Replace each of `replaced` (sorted by instruction), a call that returns nothing, in the body of
/// entry `func` by its pieces, in its place ([`split`]), its source a thread pointer.
pub(super) fn replace(
    parts: &mut ModuleParts,
    func: FuncId,
    replaced: &[(InstId, Replacement)],
    m: &mut Meter,
) -> Result<(), Error> {
    if replaced.is_empty() {
        return Ok(());
    }
    let types = Copied::new(&mut parts.types, AddrSpace::Thread, m)?;
    let body = parts
        .funcs
        .get(func)
        .and_then(|f| f.body.as_ref())
        .ok_or_else(|| invariant("the entry has no body"))?;
    let rebuilt = split(body, &mut parts.consts, types, replaced, m)?;
    let f = parts
        .funcs
        .get_mut(func)
        .ok_or_else(|| invariant("entry out of range"))?;
    f.set_body(rebuilt, m);
    Ok(())
}

/// The types a copy's pieces are addressed by: a byte's, and those of its source's pointer and of a
/// pointer into thread or device memory.
#[derive(Clone, Copy)]
pub(super) struct Copied {
    bytes: Bytes,
    from: TypeId,
    thread: TypeId,
    device: TypeId,
}

impl Copied {
    /// Those of copies from memory of `space`.
    pub fn new(types: &mut TypeTable, space: AddrSpace, m: &mut Meter) -> Result<Copied, Error> {
        let mut pointer = |space| types.intern(Type::Ptr { space }, m);
        let (from, thread) = (pointer(space)?, pointer(AddrSpace::Thread)?);
        let device = pointer(AddrSpace::Device)?;
        Ok(Copied {
            bytes: Bytes::new(types, m)?,
            from,
            thread,
            device,
        })
    }
}

/// `body` with each of `replaced` (sorted by instruction), a call that returns nothing, replaced by its
/// pieces, in its place.
pub(super) fn split(
    body: &Body,
    consts: &mut ConstTable,
    types: Copied,
    replaced: &[(InstId, Replacement)],
    m: &mut Meter,
) -> Result<Body, Error> {
    let replacement = |i: InstId| {
        let k = replaced.binary_search_by_key(&i, |(c, _)| *c).ok()?;
        replaced.get(k).map(|(_, r)| r)
    };
    expand(
        body,
        consts,
        |consts, out, (i, inst), renamed, m| {
            let Some(r) = replacement(i) else {
                return Ok(Becomes::Itself);
            };
            if !matches!(inst.kind, InstKind::Call(_)) {
                return Err(invariant("a replaced instruction that is no call"));
            }
            let (src, dst) = (renamed.value(r.src), renamed.value(r.dst));
            let to_ty = match r.to {
                AddrSpace::Device => types.device,
                _ => types.thread,
            };
            for p in &r.pieces {
                m.tick(1)?;
                let from = types.bytes.past(out, consts, (types.from, src), p.at, m)?;
                let kind = InstKind::load(from, r.read);
                let value = Value::Inst(out.push_inst(Inst { ty: p.ty, kind }, m)?);
                let to = types.bytes.past(out, consts, (to_ty, dst), p.at, m)?;
                let kind = InstKind::store(value, to, r.written);
                out.push_inst(Inst { ty: inst.ty, kind }, m)?;
            }
            Ok(Becomes::Nothing)
        },
        m,
    )
}

/// The base `v` addresses and its byte offset from it: through `getelementptr`s at constant,
/// non-negative indices and bitcasts, at most [`STEPS`] of them, to the first value that is
/// neither. `None` when one of those steps is not constant.
pub(super) fn offset_from(
    body: &Body,
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    v: Value,
) -> Option<(Value, u64)> {
    let mut at = 0u64;
    let mut v = v;
    for _ in 0..STEPS {
        let Value::Inst(i) = v else {
            return Some((v, at));
        };
        match &body.insts.get(i)?.kind {
            InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            } => {
                at = at.checked_add(gep_offset(parts, layouts, *src_ty, indices)?)?;
                v = *base;
            }
            InstKind::Cast {
                op: CastOp::Bitcast,
                v: inner,
            } => v = *inner,
            _ => return Some((v, at)),
        }
    }
    None
}

/// The address steps [`offset_from`] follows.
pub(super) const STEPS: usize = 64;

/// The byte offset a `getelementptr` over `src_ty` at constant, non-negative `indices` adds.
pub(super) fn gep_offset(
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    src_ty: TypeId,
    indices: &[Value],
) -> Option<u64> {
    let mut at = 0u64;
    for step in gep::steps((&parts.types, &parts.consts), layouts, src_ty, indices) {
        let by = match step? {
            Step::Field(offset) => offset,
            Step::Elements { konst, elem, .. } => {
                let k = u64::try_from(konst?).ok()?;
                k.checked_mul(layouts.alloc_size(elem)?)?
            }
        };
        at = at.checked_add(by)?;
    }
    Some(at)
}

/// The integer `v` is written as: a null of an integer type, which a pass may have folded a value of
/// no meaning to, is no literal.
pub(super) fn literal(parts: &ModuleParts, v: Value) -> Option<u64> {
    let Value::Const(c) = v else {
        return None;
    };
    match parts.consts.get(c)?.value {
        Const::Int(x) => Some(x),
        _ => None,
    }
}

/// The value of integer constant `v` when it is one and not negative.
pub(super) fn int(parts: &ModuleParts, v: Value) -> Option<u64> {
    let x = parts.consts.int(&parts.types, v)?;
    let Value::Const(c) = v else {
        return None;
    };
    let bits = parts.types.int_bits(parts.consts.ty(c)?)?;
    // A negative value (its sign bit set) is no offset, length, or flag here; an `i1` is a flag.
    ((x >> (u32::from(bits) - 1)) & 1 == 0 || bits == 1).then_some(x)
}

//! Aggregates that hold pointers: `insertvalue` and `extractvalue` on a struct or array with a
//! pointer member, such as the `struct { texture2d<T> t; sampler s; }` that MSL passes by value
//! (`insertvalue %struct.TextureFetcher poison, ptr addrspace(1) %tex, 0, 0`).
//!
//! Such an aggregate is **never a SPIR-V value**. A pointer's lowered representation belongs to
//! the pointer's family and depends on its provenance, not on its type (a texture handle index, a
//! buffer root and offset, ...), so no one SPIR-V type holds the aggregate. Instead the memory
//! analysis resolves every pointer an `extractvalue` reads through the `insertvalue` chain that
//! built its aggregate (`memory::provenance`), and the families use the resolved roots:
//!
//! - an `insertvalue` whose result holds a pointer, and an `extractvalue` whose result is such an
//!   aggregate, emit nothing and define no value ([`ArithStrategy::PointerAggregate`]);
//! - an `extractvalue` of a texture or sampler handle with one static candidate is that
//!   candidate's constant handle index ([`ArithStrategy::Handle`]); a texture or sampler
//!   operation on it binds the candidate directly, as it would the parameter;
//! - an `extractvalue` of a pointer member that a null (device or constant) or undefined pointer
//!   constant supplies, or that an insertion chain's undefined (or null) base supplies because no
//!   insertion does, is the null pointer in the result's own representation
//!   ([`ArithStrategy::Null`]), as such a member of a member-wise phi is (below): the null fat
//!   pointer, the null handle index, or an arena offset of 0 for an undefined one;
//! - an `extractvalue` of a pointer member that a constant's or threadgroup global's address
//!   supplies, or a place in one (a program-scope `constant` passed by reference in a struct), is
//!   that place's offset ([`ArithStrategy::Place`]), as such an operand of an access is;
//! - any other `extractvalue` whose member one `insertvalue` of the chain supplies wholly (a heap
//!   handle loaded from an argument buffer, a handle with several candidates, a buffer, arena,
//!   or buffer-table pointer, a non-pointer member) is that inserted value itself
//!   ([`ArithStrategy::Forward`]), in the representation its own family gave it; one whose
//!   member a constant aggregate holds where no insertion supplies it (the chain's base, or a
//!   constant aggregate an insertion inserts) is that constant member, a null or undefined
//!   pointer one the null pointer as above. The chains are read by [`member`]. The value is
//!   read where the `extractvalue` stands, so it is carried there like any operand
//!   ([`forwarded`], which `select` and `emit` consult for the block-crossing values). A pointer's
//!   value is its provenance's encoding (a root and offset, an arena or table offset, a handle
//!   index), which provenance gives the extraction from its one source (`memory::provenance`
//!   joins the sources of a pointer-typed `extractvalue`), so a forwarded pointer and its source
//!   have one [`Repr`] by construction; the forward checks it.
//!
//! **Member-wise phis**. A `phi` of such an aggregate (MPS's `_MPSKernelInOut` rebuilt in two
//! branches and merged) is the one exception: it is a SPIR-V composite of its members'
//! representations ([`phi_type`]), a pointer member's the one every value that can reach it has
//! (through insertion chains and other member-wise phis; a null or undefined pointer takes any, and
//! a global's address is its offset, or the fat pointer to it where the member is one),
//! every other member the arith family's. On each edge the copy into the phi assembles its
//! incoming aggregate member by member from the values its insertion chain inserted
//! ([`incoming`], [`Build`]), and an `extractvalue` whose member comes from the phi is a
//! composite extract of the phi's value ([`ArithStrategy::Member`]). A pointer member is to the
//! phi what an incoming pointer is to a pointer phi: provenance joins every value that can reach
//! it into each extraction of it (`memory::provenance` resolves extractions through phis), so the
//! extraction's representation is the member's and each value's encoding reads back under it.
//!
//! Any other instruction that makes such an aggregate is refused, not implemented
//! (`Unsupported{Lowering(Arith), NotImplemented}`), naming it ([`ArithCause`]): a `select` of two
//! ([`refuse_supplier`], `PointerAggregateSelect`), a load of one (an access's leaf,
//! [`refuse_load`], `PointerAggregateLoad`), and a `freeze` or any other instruction
//! (`PointerAggregateOther`); and so is an `extractvalue`, a member-wise phi or a phi's incoming
//! aggregate whose member such an instruction, or a parameter (`PointerAggregateParameter`),
//! supplies, wherever the selection meets it first. A member-wise phi that has no composite type is
//! refused as its planning was, at its own selection, its extractions and the phis it feeds
//! ([`phi_refusal`]). A store or return of such an aggregate is refused by the memory analysis.
//! Every other refusal names the structure it met:
//!
//! - `PointerAggregateOther` too: a member of an aggregate holding no pointer, reached past that
//!   aggregate's own value; an extraction of a member that insertions supply member by member, or
//!   of a member that is no pointer of an undefined or null aggregate, where no member-wise phi
//!   holds it; a pointer constant that is neither null or undefined nor a global's address or a
//!   place in one, and an incoming one the member's representation cannot hold; a null pointer of no
//!   representation (a threadgroup or private one); an incoming member that
//!   has no lowered value, or that a member-wise phi holds in another representation; and a
//!   pointer provenance did not reach;
//! - `Lowering(Access)`, `HandleClass`: an extraction of a handle of a class other than a
//!   texture's or a sampler's;
//! - `Lowering(Access)`, `PointerJoin`: a member-wise phi's pointer member that values of two
//!   representations reach, or only null and undefined pointers of a space whose null no value
//!   holds, and an extraction or incoming member whose value is in a representation other than the
//!   one it is read in;
//! - `Lowering(Access)`, `PointerInAggregate`: a member-wise phi with a vector of pointers as a
//!   member;
//! - `AggregateSize`: a member-wise phi nested deeper than [`legal::MAX_DEPTH`] levels or of more
//!   than [`legal::MAX_SCALARS`] leaves, the arith family's bounds on any aggregate value;
//! - `LimitExceeded(WorkUnits)`: a walk of more than `MAX_STEPS` steps along the insertion,
//!   extraction and phi chains.

use std::collections::{BTreeMap, HashSet};

use crate::air::ir::{
    AddrSpace, BlockId, Const, ConstId, Inst, InstId, InstKind, Type, TypeId, TypeTable, Value,
    ValueId,
};
use crate::budget::Meter;
use crate::error::{AccessCause, ArithCause, Error, Limit, Unsupported};
use crate::lower::access::{blob, local, pointer};
use crate::lower::arith::legal::{self, oversized, LoweredConst};
use crate::lower::arith::{ArithPlan, ArithStrategy};
use crate::lower::emit::EmitCx;
use crate::lower::raytracing;
use crate::lower::select::SelectCx;
use crate::memory::arena::Arena;
use crate::memory::handles;
use crate::memory::provenance::{HandleClass, Repr};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, Value as SValue};

/// Whether `inst` is an `insertvalue` or `extractvalue` on an aggregate that holds a pointer.
pub fn involved(cx: &SelectCx<'_>, inst: &Inst) -> bool {
    let agg = match &inst.kind {
        InstKind::InsertValue { agg, .. } | InstKind::ExtractValue { agg, .. } => *agg,
        _ => return false,
    };
    cx.value_ty(agg)
        .is_some_and(|t| cx.entry.module.types().holds_pointer(t))
}

/// The most steps [`member`] follows for one `extractvalue`, and [`pointer_member`] for one
/// member of a member-wise phi; a longer walk is the work-units cap's refusal
/// (`LimitExceeded(WorkUnits)`), a bound on selection work, never a semantic limit.
const MAX_STEPS: usize = 4096;

/// Select the strategy of `insertvalue` or `extractvalue` `inst` (at `at`) on an aggregate that
/// holds a pointer ([`involved`]). A forwarding `extractvalue` is recorded in the plan
/// ([`forwarded`]).
pub fn select(cx: &mut SelectCx<'_>, at: InstId, inst: &Inst) -> Result<ArithStrategy, Error> {
    let InstKind::ExtractValue { agg, indices } = &inst.kind else {
        return Ok(ArithStrategy::PointerAggregate);
    };
    let is_ptr = matches!(cx.entry.module.types().get(inst.ty), Some(Type::Ptr { .. }));
    if !is_ptr && cx.entry.module.types().holds_pointer(inst.ty) {
        return Ok(ArithStrategy::PointerAggregate);
    }
    if is_ptr {
        if let Some(k) = static_handle(cx, at)? {
            return Ok(ArithStrategy::Handle(k));
        }
    }
    // The value or constant that holds the member wholly, along the insertion and extraction
    // chains (a constant aggregate's element where no insertion supplies it); any other member
    // (a member-wise phi's, an undefined or null aggregate's) is a member extraction.
    let src = match member(cx, *agg, indices)? {
        Member::Value(v) => v,
        Member::Const(c) => Value::Const(c),
        found => return member_extract(cx, at, inst, found),
    };
    // A null or undefined pointer constant is the null pointer in the result's representation,
    // as it is a member-wise phi's member.
    if is_ptr && null_constant(cx, src, inst.ty) {
        return null_member(cx, at, inst.ty);
    }
    let here = cx.lowered_repr(Value::Inst(at), inst.ty)?;
    // A global's address is its offset, in the representation its one source gives the result.
    if let (true, Value::Const(c)) = (is_ptr, src) {
        if let Some(place) = local::constant_place(cx, c)? {
            let one = cx.memory.repr(Value::Inst(at)) == cx.memory.repr(src);
            return match one && here == DemoteTy::ArenaOffset {
                true => Ok(ArithStrategy::Place(place)),
                false => Err(joined()),
            };
        }
    }
    // The inserted value must be one emission produces (a constant of no lowered form has none),
    // in the representation the result has.
    let there = match src {
        Value::Const(_) if cx.constant(src).is_none() => return Err(other()),
        _ => cx.lowered_repr(src, inst.ty)?,
    };
    if here != there {
        return Err(joined());
    }
    // A pointer's value is its provenance's encoding (a root and offset, an arena or table
    // offset, a handle index): the inserted pointer's value is the result's only when both have
    // one representation, which provenance gives an extraction whose one source is that pointer.
    if is_ptr && cx.memory.repr(Value::Inst(at)) != cx.memory.repr(src) {
        return Err(joined());
    }
    let id = cx
        .values
        .id(src)
        .ok_or_else(|| cx.invariant("a forwarded value out of range"))?;
    cx.families.arith.forwards.insert(at, src);
    Ok(ArithStrategy::Forward(id))
}

/// The value a forwarding `extractvalue` `at` reads in place of its aggregate operand, if it is
/// one ([`ArithStrategy::Forward`]): `select` and `emit` carry that value to the
/// `extractvalue`'s block as they carry an operand.
pub fn forwarded(plan: &ArithPlan, at: InstId) -> Option<Value> {
    plan.forwards.get(&at).copied()
}

/// The constant handle index of `extractvalue` `at` when it reads a texture or sampler handle
/// whose provenance is one static candidate; `None` for a heap handle or several candidates. A
/// handle of another class is refused (`HandleClass`), as is a pointer provenance did not reach
/// (`PointerAggregateOther`).
fn static_handle(cx: &SelectCx<'_>, at: InstId) -> Result<Option<u32>, Error> {
    let v = Value::Inst(at);
    let class = match cx.memory.repr(v) {
        Some(Repr::Handle { class, .. })
            if matches!(class, HandleClass::Texture | HandleClass::Sampler) =>
        {
            class
        }
        // A handle of another class (an acceleration structure, a function table, a command
        // buffer, a pipeline state, ...) is not followed out of an aggregate.
        Some(Repr::Handle { .. }) => {
            return Err(Unsupported::access(AccessCause::HandleClass).into())
        }
        // A pointer has a representation whenever provenance reached it.
        None => return Err(other()),
        // Every other pointer (a buffer, arena, or table pointer) is forwarded.
        Some(_) => return Ok(None),
    };
    Ok(
        match crate::lower::access::handle::domain_kind(cx, v, class)? {
            handles::DomainKind::Static(one) => one.map(|c| c.handle()),
            handles::DomainKind::Heap => None,
        },
    )
}

// ---- Member-wise phis ----

/// Where the member at a path of an aggregate comes from ([`member`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Member {
    /// A value with a lowered value of its own holds the member wholly.
    Value(Value),
    /// A constant holds the member wholly.
    Const(ConstId),
    /// Member `path` of the member-wise phi `phi`.
    Phi { phi: InstId, path: Vec<u32> },
    /// A member of an undefined (`undef`, `poison`) aggregate or insertion chain base.
    Undef,
    /// A member of a null (all-zero) aggregate constant.
    Zero,
    /// An aggregate member that holds a pointer and that insertions (or an aggregate constant)
    /// supply member by member.
    Parts,
    /// A member of an aggregate that holds a pointer and that the instruction or parameter the
    /// cause names supplies, whose members are not followed; or a member of an aggregate that
    /// holds none, reached past that aggregate's own value (`PointerAggregateOther`).
    Opaque(ArithCause),
}

/// Whether AIR type `t` is an aggregate that holds a pointer (and so has no arith value).
fn pointer_aggregate(cx: &SelectCx<'_>, t: TypeId) -> bool {
    holds_pointer_aggregate(cx.entry.module.types(), t)
}

/// Whether AIR type `t` of `types` is an aggregate (or vector) that holds a pointer.
fn holds_pointer_aggregate(types: &TypeTable, t: TypeId) -> bool {
    !matches!(types.get(t), Some(Type::Ptr { .. })) && types.holds_pointer(t)
}

/// Whether instruction `id` is a member-wise phi: a `phi` of an aggregate that holds a pointer.
fn is_member_phi(cx: &SelectCx<'_>, id: InstId) -> bool {
    cx.body
        .insts
        .get(id)
        .is_some_and(|i| matches!(i.kind, InstKind::Phi { .. }) && pointer_aggregate(cx, i.ty))
}

/// Where the member at `path` of aggregate `agg` comes from: through `insertvalue` and
/// `extractvalue` chains to the value, constant, or member-wise phi that holds it wholly, `Parts`
/// when insertions below it supply it member by member, or `Opaque` when an aggregate that holds a
/// pointer and has no model supplies it (a load, `select` or other instruction, or a parameter),
/// or an aggregate that holds none supplies it past its own value. A walk of more than
/// `MAX_STEPS` steps is the work-units cap's refusal.
fn member(cx: &SelectCx<'_>, agg: Value, path: &[u32]) -> Result<Member, Error> {
    let mut agg = agg;
    let mut path: Vec<u32> = path.to_vec();
    for _ in 0..MAX_STEPS {
        let whole = path.is_empty() && !pointer_aggregate(cx, typed(cx, agg)?);
        match agg {
            Value::Const(c) if whole => return Ok(Member::Const(c)),
            Value::Const(c) => match cx.entry.module.consts().get(c).map(|k| &k.value) {
                Some(Const::Undef | Const::Poison) => return Ok(Member::Undef),
                Some(Const::Null) => return Ok(Member::Zero),
                Some(Const::Aggregate(elems)) => {
                    let Some((&first, rest)) = path.split_first() else {
                        return Ok(Member::Parts);
                    };
                    let Some(&elem) = elems.get(first as usize) else {
                        return Err(cx.invariant("a member past an aggregate constant"));
                    };
                    agg = Value::Const(elem);
                    path = rest.to_vec();
                }
                // LLVM has no other aggregate constant (no aggregate constant expression).
                _ => return Err(cx.invariant("a member of a constant that is no aggregate")),
            },
            _ if whole => return Ok(Member::Value(agg)),
            Value::Arg(_) => return opaque(cx, agg, ArithCause::PointerAggregateParameter),
            Value::Inst(id) => match &cx
                .body
                .insts
                .get(id)
                .ok_or_else(|| cx.invariant("an aggregate out of range"))?
                .kind
            {
                InstKind::InsertValue {
                    agg: base,
                    val,
                    indices,
                } => {
                    if !path.is_empty() && path.starts_with(indices) {
                        path.drain(..indices.len());
                        agg = *val;
                    } else if indices.starts_with(&path) {
                        return Ok(Member::Parts);
                    } else {
                        agg = *base;
                    }
                }
                InstKind::ExtractValue {
                    agg: inner,
                    indices,
                } => {
                    let mut full = indices.to_vec();
                    full.extend_from_slice(&path);
                    path = full;
                    agg = *inner;
                }
                InstKind::Phi { .. } if is_member_phi(cx, id) => {
                    return Ok(Member::Phi { phi: id, path })
                }
                InstKind::Select { .. } => {
                    return opaque(cx, agg, ArithCause::PointerAggregateSelect)
                }
                InstKind::Load { .. } => return opaque(cx, agg, ArithCause::PointerAggregateLoad),
                _ => return opaque(cx, agg, ArithCause::PointerAggregateOther),
            },
        }
    }
    Err(Error::LimitExceeded(Limit::WorkUnits))
}

/// The AIR type of value `v`.
fn typed(cx: &SelectCx<'_>, v: Value) -> Result<TypeId, Error> {
    cx.value_ty(v)
        .ok_or_else(|| cx.invariant("an aggregate of no type"))
}

/// [`Member::Opaque`] of `cause` when `agg` is an aggregate that holds a pointer; of
/// `PointerAggregateOther` when it holds none, whose member is reached past its own value.
fn opaque(cx: &SelectCx<'_>, agg: Value, cause: ArithCause) -> Result<Member, Error> {
    Ok(Member::Opaque(
        match pointer_aggregate(cx, typed(cx, agg)?) {
            true => cause,
            false => ArithCause::PointerAggregateOther,
        },
    ))
}

/// The arith family's refusal of the structure `cause` names.
fn refused(cause: ArithCause) -> Error {
    Unsupported::arith(cause).into()
}

/// The refusal of a member the arith family has no model for (`PointerAggregateOther`).
fn other() -> Error {
    refused(ArithCause::PointerAggregateOther)
}

/// The refusal of a pointer member whose values no one representation holds (`PointerJoin`).
fn joined() -> Error {
    Unsupported::access(AccessCause::PointerJoin).into()
}

/// Refuse `inst` when it is a `select` (`PointerAggregateSelect`) or a `freeze`
/// (`PointerAggregateOther`) of an aggregate that holds a pointer, which no SPIR-V value holds and
/// whose members [`member`] does not follow through it.
pub fn refuse_supplier(cx: &SelectCx<'_>, inst: &Inst) -> Result<(), Error> {
    let cause = match inst.kind {
        InstKind::Select { .. } => ArithCause::PointerAggregateSelect,
        InstKind::Freeze(_) => ArithCause::PointerAggregateOther,
        _ => return Ok(()),
    };
    match pointer_aggregate(cx, inst.ty) {
        true => Err(refused(cause)),
        false => Ok(()),
    }
}

/// Refuse a load of AIR type `ty` of `types` when `ty` is an aggregate that holds a pointer
/// (`PointerAggregateLoad`): an access's leaf (`memory::leaf::leaf_of`) is a value the arith
/// family holds, and no SPIR-V value holds such an aggregate. The leaf refuses it where its form
/// would, so a refusal an access meets before its leaf (its pointer's roots) keeps its kind. A
/// store of one never reaches a leaf: provenance refuses it first.
pub fn refuse_load(types: &TypeTable, ty: TypeId) -> Result<(), Error> {
    match holds_pointer_aggregate(types, ty) {
        true => Err(refused(ArithCause::PointerAggregateLoad)),
        false => Ok(()),
    }
}

/// The member type of AIR aggregate type `t` at index `i`.
fn member_ty(cx: &SelectCx<'_>, t: TypeId, i: u32) -> Option<TypeId> {
    match cx.entry.module.types().get(t)? {
        Type::Struct { fields, .. } => fields.get(i as usize).copied(),
        Type::Array { elem, len } if u64::from(i) < *len => Some(*elem),
        _ => None,
    }
}

/// The number of members of AIR aggregate type `t` (a struct's fields, an array's elements).
fn member_count(cx: &SelectCx<'_>, t: TypeId) -> Option<u32> {
    match cx.entry.module.types().get(t)? {
        Type::Struct { fields, .. } => u32::try_from(fields.len()).ok(),
        Type::Array { len, .. } => u32::try_from(*len).ok(),
        _ => None,
    }
}

/// The member of composite representation `d` at `path`.
fn at_path<'d>(d: &'d DemoteTy, path: &[u32]) -> Option<&'d DemoteTy> {
    let mut d = d;
    for &i in path {
        let DemoteTy::Composite(parts) = d else {
            return None;
        };
        d = parts.get(i as usize)?;
    }
    Some(d)
}

/// The composite representation of member-wise phi `phi`: per member of its AIR type, a pointer's
/// representation (the one every value reaching it has), a member that holds no pointer the arith
/// family's, and an aggregate that holds one a composite of its members. At most
/// [`legal::MAX_SCALARS`] leaves and [`legal::MAX_DEPTH`] levels, as an arith aggregate
/// (`AggregateSize` past them); a vector of pointers is refused (`PointerInAggregate`).
pub fn phi_type(cx: &SelectCx<'_>, phi: InstId, m: &mut Meter) -> Result<DemoteTy, Error> {
    let ty = cx
        .body
        .insts
        .get(phi)
        .map(|i| i.ty)
        .ok_or_else(|| cx.invariant("a member-wise phi out of range"))?;
    let mut leaves = 0u64;
    member_type(cx, phi, &mut Vec::new(), ty, &mut leaves, m)
}

fn member_type(
    cx: &SelectCx<'_>,
    phi: InstId,
    path: &mut Vec<u32>,
    ty: TypeId,
    leaves: &mut u64,
    m: &mut Meter,
) -> Result<DemoteTy, Error> {
    m.tick(1)?;
    if path.len() > legal::MAX_DEPTH as usize {
        return Err(oversized());
    }
    if matches!(cx.entry.module.types().get(ty), Some(Type::Ptr { .. })) {
        *leaves = leaves.saturating_add(1);
        return pointer_member(cx, phi, path, ty, m);
    }
    if !cx.entry.module.types().holds_pointer(ty) {
        let d = super::lowered_type(cx.entry, cx.profile, ty)?;
        // A member `bool` vector is held as `u32` lanes (`legal::as_member`).
        let d = if path.is_empty() {
            d
        } else {
            legal::as_member(d)
        };
        *leaves = leaves.saturating_add(u64::from(super::leaves(&d)));
        return Ok(d);
    }
    let Some(n) = member_count(cx, ty) else {
        // A vector of pointers; or an array of more members than a `u32` counts, past the
        // bound on leaves.
        return Err(match cx.entry.module.types().get(ty) {
            Some(Type::Vector { .. }) => {
                Unsupported::access(AccessCause::PointerInAggregate).into()
            }
            _ => oversized(),
        });
    };
    // Every member has a leaf.
    if u64::from(n).saturating_add(*leaves) > legal::MAX_SCALARS {
        return Err(oversized());
    }
    let mut parts = Vec::with_capacity(n as usize);
    for i in 0..n {
        let t = member_ty(cx, ty, i).ok_or_else(|| cx.invariant("a member past its count"))?;
        path.push(i);
        let d = member_type(cx, phi, path, t, leaves, m);
        path.pop();
        parts.push(d?);
    }
    if *leaves > legal::MAX_SCALARS {
        return Err(oversized());
    }
    Ok(DemoteTy::Composite(parts.into()))
}

/// The representation of pointer member `path` (of AIR type `ty`) of member-wise phi `phi`: the
/// one every value that can reach it has, through the incoming aggregates' insertion chains and
/// the member-wise phis they come from. A null or undefined pointer takes any representation
/// ([`Build::Zero`]), and a global's address that of the values beside it, or its offset where
/// there are none ([`Build::Place`]). A member only null device or constant pointers reach is the
/// null fat pointer; one only null pointers of another space reach, and one two representations
/// reach, are refused as a join of pointers no one form holds (`PointerJoin`).
/// An intersection's primitive-data pointer has no value: the member carries zeros for it, which
/// nothing reads (its extraction is the ray tracing family's, which reads none), and a member only
/// primitive-data and null pointers reach is a narrow fat pointer that is always zero.
fn pointer_member(
    cx: &SelectCx<'_>,
    phi: InstId,
    path: &[u32],
    ty: TypeId,
    m: &mut Meter,
) -> Result<DemoteTy, Error> {
    let mut seen: HashSet<(InstId, Vec<u32>)> = HashSet::new();
    let mut work: Vec<(InstId, Vec<u32>)> = vec![(phi, path.to_vec())];
    let mut found: Option<DemoteTy> = None;
    let (mut valueless, mut placed) = (false, false);
    let mut steps = 0usize;
    while let Some((p, path)) = work.pop() {
        m.tick(1)?;
        steps += 1;
        if steps > MAX_STEPS {
            return Err(Error::LimitExceeded(Limit::WorkUnits));
        }
        if !seen.insert((p, path.clone())) {
            continue;
        }
        let Some(InstKind::Phi { incoming, .. }) = cx.body.insts.get(p).map(|i| &i.kind) else {
            return Err(cx.invariant("a member-wise phi that is no phi"));
        };
        for (v, _) in incoming.iter() {
            match member(cx, *v, &path)? {
                Member::Value(x) if raytracing::is_primitive_data(cx, x) => valueless = true,
                Member::Value(x) => {
                    let d = cx.lowered_repr(x, ty)?;
                    if found.as_ref().is_some_and(|f| *f != d) {
                        return Err(joined());
                    }
                    found = Some(d);
                }
                Member::Phi { phi: q, path: r } => work.push((q, r)),
                Member::Const(c) => placed |= local::constant_place(cx, c)?.is_some(),
                Member::Undef | Member::Zero => {}
                Member::Opaque(cause) => return Err(refused(cause)),
                // A pointer has no members.
                Member::Parts => return Err(cx.invariant("a pointer supplied in parts")),
            }
        }
    }
    found
        .or(valueless.then_some(DemoteTy::FatPtr))
        .or(placed.then_some(DemoteTy::ArenaOffset))
        .or(null_pointer(cx, ty).then_some(DemoteTy::FatPtr))
        .ok_or_else(joined)
}

/// Plan every member-wise phi of the body before its instructions are selected (so a use in any
/// block reads the phi's representation): its composite type, or, when that is not implemented,
/// the refusal its planning met ([`phi_type`]), which the phi's selection, its extractions and the
/// phis it feeds return ([`phi_refusal`]).
pub fn plan_phis(cx: &mut SelectCx<'_>, m: &mut Meter) -> Result<(), Error> {
    let body = cx.body;
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        if !matches!(inst.kind, InstKind::Phi { .. }) || !pointer_aggregate(cx, inst.ty) {
            continue;
        }
        match phi_type(cx, id, m) {
            Ok(d) => {
                cx.families.arith.phis.insert(id, d);
            }
            Err(Error::Unsupported(u)) => {
                cx.families.arith.unplanned.insert(id, u);
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// The composite representation of `v` when it is a planned member-wise phi.
pub fn phi_repr(plan: &ArithPlan, v: Value) -> Option<&DemoteTy> {
    let Value::Inst(id) = v else { return None };
    plan.phis.get(&id)
}

/// The refusal `v` met while it was planned, when it is a member-wise phi with no composite type
/// ([`plan_phis`]).
pub fn phi_refusal(plan: &ArithPlan, v: Value) -> Option<Error> {
    let Value::Inst(id) = v else { return None };
    plan.unplanned.get(&id).map(|u| u.clone().into())
}

/// The composite representation of member-wise phi `phi`, or the refusal its planning met
/// ([`phi_refusal`]).
fn planned<'c>(cx: &'c SelectCx<'_>, phi: InstId) -> Result<&'c DemoteTy, Error> {
    let plan = &cx.families.arith;
    plan.phis.get(&phi).ok_or_else(|| {
        phi_refusal(plan, Value::Inst(phi))
            .unwrap_or_else(|| cx.invariant("a member-wise phi neither planned nor refused"))
    })
}

/// How a member-wise phi's value on one edge is assembled: the incoming aggregate's members, each
/// in the phi member's representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Build {
    /// A value that holds the member wholly, in the member's representation.
    Value(ValueId),
    /// A `bool` vector of `lanes` lanes that holds the member wholly, as the `u32` lanes the
    /// member holds it in (`legal::as_member`).
    Bools { value: ValueId, lanes: u8 },
    /// Member `path` of the member-wise phi `phi`'s value.
    Extract { phi: ValueId, path: Box<[u32]> },
    /// A constant member.
    Const(LoweredConst),
    /// A null or undefined member: the representation's zero (the null fat pointer, the null
    /// handle, arena offset 0 for an undefined arena pointer, the arith zero).
    Zero(DemoteTy),
    /// A global's address, or a place in one, at offset `at` of what holds it, in representation
    /// `ty`: that offset, or the fat pointer to it in the constant blob.
    Place { ty: DemoteTy, at: u32 },
    /// An aggregate member assembled from its members.
    Parts { ty: DemoteTy, parts: Box<[Build]> },
}

impl Build {
    /// Every value the assembly reads (on the edge's block end, as a copy reads its operand).
    pub fn reads(&self, out: &mut Vec<ValueId>) {
        match self {
            Build::Value(v) | Build::Bools { value: v, .. } | Build::Extract { phi: v, .. } => {
                out.push(*v)
            }
            Build::Const(_) | Build::Zero(_) | Build::Place { .. } => {}
            Build::Parts { parts, .. } => parts.iter().for_each(|p| p.reads(out)),
        }
    }
}

/// The assembly of every planned member-wise phi's incoming aggregate on each edge, once every
/// instruction is selected (`produced` says whether a value has a lowered value): a refusal
/// names the phi.
pub fn plan_incoming(
    cx: &SelectCx<'_>,
    produced: &dyn Fn(Value) -> bool,
    m: &mut Meter,
) -> Result<BTreeMap<(InstId, BlockId), Build>, (Error, InstId)> {
    let mut out = BTreeMap::new();
    for (&phi, d) in &cx.families.arith.phis {
        let at = |e: Error| (e, phi);
        let Some(inst) = cx.body.insts.get(phi) else {
            return Err(at(cx.invariant("a member-wise phi out of range")));
        };
        let InstKind::Phi { incoming, .. } = &inst.kind else {
            return Err(at(cx.invariant("a member-wise phi that is no phi")));
        };
        for (v, from) in incoming.iter() {
            m.tick(1).map_err(|e| at(e.into()))?;
            if out.contains_key(&(phi, *from)) {
                continue;
            }
            let b = build(cx, produced, *v, &mut Vec::new(), inst.ty, d, m).map_err(at)?;
            out.insert((phi, *from), b);
        }
    }
    Ok(out)
}

/// The assembly of member `path` (of AIR type `ty`, representation `want`) of aggregate `v`.
fn build(
    cx: &SelectCx<'_>,
    produced: &dyn Fn(Value) -> bool,
    v: Value,
    path: &mut Vec<u32>,
    ty: TypeId,
    want: &DemoteTy,
    m: &mut Meter,
) -> Result<Build, Error> {
    m.tick(1)?;
    let is_ptr = matches!(cx.entry.module.types().get(ty), Some(Type::Ptr { .. }));
    Ok(match member(cx, v, path)? {
        // An intersection's primitive-data pointer has no value; nothing reads the member.
        Member::Value(x) if is_ptr && raytracing::is_primitive_data(cx, x) => {
            Build::Zero(want.clone())
        }
        Member::Value(x) => {
            if !produced(x) {
                return Err(other());
            }
            let have = cx.lowered_repr(x, ty)?;
            let id = cx
                .values
                .id(x)
                .ok_or_else(|| cx.invariant("an incoming member out of the value range"))?;
            match legal::bool_lanes(cx.entry.module.types(), ty) {
                _ if have == *want => Build::Value(id),
                Some(lanes) if legal::as_member(have) == *want => Build::Bools { value: id, lanes },
                _ => return Err(joined()),
            }
        }
        Member::Phi { phi, path: p } => {
            let whole = planned(cx, phi)?;
            if at_path(whole, &p) != Some(want) {
                return Err(other());
            }
            let phi = cx
                .values
                .id(Value::Inst(phi))
                .ok_or_else(|| cx.invariant("a member-wise phi out of the value range"))?;
            Build::Extract {
                phi,
                path: p.into(),
            }
        }
        Member::Const(c) if is_ptr => match cx.entry.module.consts().get(c).map(|k| &k.value) {
            Some(Const::Undef | Const::Poison) => Build::Zero(want.clone()),
            Some(Const::Null) if null_pointer(cx, ty) => Build::Zero(want.clone()),
            _ => {
                let at = match want {
                    DemoteTy::ArenaOffset => local::constant_place(cx, c)?,
                    DemoteTy::FatPtr => blob::constant_offset(cx, c),
                    _ => None,
                };
                Build::Place {
                    ty: want.clone(),
                    at: at.ok_or_else(other)?,
                }
            }
        },
        Member::Const(c) => Build::Const(member_constant(cx, c, want).ok_or_else(other)?),
        Member::Undef => Build::Zero(want.clone()),
        Member::Zero if !is_ptr || null_pointer(cx, ty) => Build::Zero(want.clone()),
        Member::Zero => return Err(other()),
        Member::Opaque(cause) => return Err(refused(cause)),
        // The phi's representation is built from the same AIR type, member by member.
        Member::Parts => {
            let DemoteTy::Composite(wants) = want else {
                return Err(cx.invariant("members in parts of a member of no composite"));
            };
            if member_count(cx, ty) != u32::try_from(wants.len()).ok() {
                return Err(cx.invariant("members in parts of another count"));
            }
            let mut parts = Vec::with_capacity(wants.len());
            for (i, w) in wants.iter().enumerate() {
                let i = u32::try_from(i).map_err(|_| cx.invariant("a member past a u32"))?;
                let t =
                    member_ty(cx, ty, i).ok_or_else(|| cx.invariant("a member past its count"))?;
                path.push(i);
                let b = build(cx, produced, v, path, t, w, m);
                path.pop();
                parts.push(b?);
            }
            Build::Parts {
                ty: want.clone(),
                parts: parts.into(),
            }
        }
    })
}

/// Constant `c` as a member of representation `want`: as it is, widened, or a `bool` vector as
/// the member's `u32` lanes (`legal::as_member`).
fn member_constant(cx: &SelectCx<'_>, c: ConstId, want: &DemoteTy) -> Option<LoweredConst> {
    super::constant_as(cx.entry, Value::Const(c), want).or_else(|| {
        let k = legal::const_as_member(super::constant(cx.entry, Value::Const(c))?);
        (k.demote() == *want).then_some(k)
    })
}

/// The null pointer as the extraction `at` of AIR pointer type `ty`: in the extraction's own
/// representation, which must be a pointer's.
fn null_member(cx: &SelectCx<'_>, at: InstId, ty: TypeId) -> Result<ArithStrategy, Error> {
    match cx.lowered_repr(Value::Inst(at), ty)? {
        d if d.is_pointer() => Ok(ArithStrategy::Null(d)),
        _ => Err(other()),
    }
}

/// Whether `v` is a pointer constant of AIR pointer type `ty` that is the null pointer in every
/// representation: `undef` or `poison` (any value refines it), or `null` where it has a
/// representation ([`null_pointer`]).
fn null_constant(cx: &SelectCx<'_>, v: Value, ty: TypeId) -> bool {
    let Value::Const(c) = v else {
        return false;
    };
    match cx.entry.module.consts().get(c).map(|k| &k.value) {
        Some(Const::Undef | Const::Poison) => true,
        Some(Const::Null) => null_pointer(cx, ty),
        _ => false,
    }
}

/// Whether the null pointer of AIR pointer type `ty` has a representation, of zeros: a device or
/// constant pointer's null root, and a thread or threadgroup pointer's 0 where some pointer into
/// its arena may be null (`local::arena_null`).
fn null_pointer(cx: &SelectCx<'_>, ty: TypeId) -> bool {
    match cx.entry.module.types().ptr_space(ty) {
        Some(AddrSpace::Device | AddrSpace::Constant) => true,
        Some(AddrSpace::Thread) => local::arena_null(cx, Arena::Private),
        Some(AddrSpace::Threadgroup) => local::arena_null(cx, Arena::Threadgroup),
        _ => false,
    }
}

/// The values the assembly of member-wise phi `phi`'s value on the edge from `from` reads, when
/// `phi` is one ([`plan_incoming`]).
pub fn incoming(plan: &ArithPlan, phi: InstId, from: BlockId) -> Option<&Build> {
    plan.incoming.get(&(phi, from))
}

/// Select the extraction `at`, whose member no value or constant holds wholly, from where the
/// member comes from (`found`, [`member`]). A member that comes from a member-wise phi is a
/// composite extract of the phi's value, in the member's representation, which must be the
/// extraction's own (for a pointer, provenance's representation of it). A pointer member of an
/// undefined aggregate (an insertion chain's `undef` or `poison` base), or a device or constant
/// pointer member of a null one, is the null pointer, as such a member of a member-wise phi is.
fn member_extract(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
    found: Member,
) -> Result<ArithStrategy, Error> {
    let is_ptr = matches!(cx.entry.module.types().get(inst.ty), Some(Type::Ptr { .. }));
    let (phi, path) = match found {
        Member::Phi { phi, path } => (phi, path),
        Member::Undef if is_ptr => return null_member(cx, at, inst.ty),
        Member::Zero if is_ptr && null_pointer(cx, inst.ty) => return null_member(cx, at, inst.ty),
        Member::Opaque(cause) => return Err(refused(cause)),
        // A member insertions supply member by member, one that is no pointer of an undefined or
        // null aggregate, or a null pointer of no representation, where no member-wise phi holds
        // it.
        _ => return Err(other()),
    };
    let whole = planned(cx, phi)?;
    let there = at_path(whole, &path)
        .cloned()
        .ok_or_else(|| cx.invariant("an extraction past its member-wise phi"))?;
    let have = cx.lowered_repr(Value::Inst(at), inst.ty)?;
    // A member `bool` vector is held as `u32` lanes (`legal::as_member`).
    let bools = match legal::bool_lanes(cx.entry.module.types(), inst.ty) {
        _ if have == there => None,
        Some(lanes) if legal::as_member(have) == there => Some(lanes),
        _ => return Err(joined()),
    };
    let of = cx
        .values
        .id(Value::Inst(phi))
        .ok_or_else(|| cx.invariant("a member-wise phi out of the value range"))?;
    cx.families.arith.forwards.insert(at, Value::Inst(phi));
    Ok(ArithStrategy::Member {
        of,
        path: path.into(),
        bools,
    })
}

/// Emit the value of member-wise phi `phi` on the edge from `from` in the open block (the edge's
/// block end), or `None` when `phi` is no member-wise phi.
pub fn emit_incoming(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    phi: InstId,
    from: BlockId,
) -> BResult<Option<SValue>> {
    let Some(b) = incoming(&cx.plan.families.arith, phi, from) else {
        return Ok(None);
    };
    let b = b.clone();
    emit_build(cx, fb, &b).map(Some)
}

fn emit_build(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, b: &Build) -> BResult<SValue> {
    match b {
        Build::Value(v) => cx.operand(fb, *v),
        Build::Bools { value, lanes } => {
            let x = cx.operand(fb, *value)?;
            super::ops::bools_to_member(fb, x, *lanes)
        }
        Build::Extract { phi, path } => {
            let x = cx.operand(fb, *phi)?;
            if path.is_empty() {
                return Ok(x);
            }
            fb.composite_extract(x, path)
        }
        Build::Const(k) => match super::materialize(fb, k)? {
            Some(x) => Ok(x),
            None => Err(cx.fail("a member constant arith does not materialize")),
        },
        Build::Zero(d) => zero_value(cx, fb, d),
        Build::Place { ty, at } => pointer::place(cx, fb, ty, *at),
        Build::Parts { ty, parts } => {
            let mut xs = Vec::with_capacity(parts.len());
            for p in parts.iter() {
                xs.push(emit_build(cx, fb, p)?);
            }
            let Some(t) = legal::spirv_type(fb.module(), ty)? else {
                return Err(cx.fail("a member-wise composite without a SPIR-V type"));
            };
            fb.composite_construct(t, &xs)
        }
    }
}

/// The null pointer in pointer representation `d` ([`ArithStrategy::Null`]): the null fat
/// pointer, the null handle index, or arena offset 0.
pub fn null_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    d: &DemoteTy,
) -> BResult<SValue> {
    match d.is_pointer() {
        true => zero_value(cx, fb, d),
        false => Err(cx.fail("a null pointer in a representation of no pointer")),
    }
}

/// The zero of representation `d`: the null fat pointer, handle index or arena offset 0, the
/// arith zero, or a composite of its members' zeros.
fn zero_value(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, d: &DemoteTy) -> BResult<SValue> {
    match d {
        DemoteTy::FatPtr | DemoteTy::Address => {
            match crate::lower::access::pointer::null_value(fb, d)? {
                Some(x) => Ok(x),
                None => Err(cx.fail("a null fat pointer without a value")),
            }
        }
        DemoteTy::HandleIndex => fb.u32_value(handles::NULL_HANDLE),
        DemoteTy::ArenaOffset => fb.u32_value(0),
        DemoteTy::Composite(parts)
            if parts
                .iter()
                .any(|p| p.is_pointer() || matches!(p, DemoteTy::Composite(_))) =>
        {
            let mut xs = Vec::with_capacity(parts.len());
            for p in parts.iter() {
                xs.push(zero_value(cx, fb, p)?);
            }
            let Some(t) = legal::spirv_type(fb.module(), d)? else {
                return Err(cx.fail("a member-wise composite without a SPIR-V type"));
            };
            fb.composite_construct(t, &xs)
        }
        _ => {
            let k = legal::zero(d).ok_or_else(|| cx.fail("a zero arith does not hold"))?;
            match super::materialize(fb, &k)? {
                Some(x) => Ok(x),
                None => Err(cx.fail("a zero arith does not materialize")),
            }
        }
    }
}

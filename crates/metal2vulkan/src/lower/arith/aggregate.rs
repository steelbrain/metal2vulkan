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
//!   ([`ArithStrategy::Null`]): the null fat pointer, the null handle index, or an arena offset of
//!   0 for an undefined one;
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
//! A `phi` or `select` of such aggregates is made one of each member that is read before lowering
//! (`canon::members`). Any other instruction that makes one, and a `phi` or `select` left whole because
//! a member of it cannot be read alone, is refused, not implemented
//! (`Unsupported{Lowering(Arith), NotImplemented}`), naming it ([`ArithCause`]): a `phi` or `select`
//! ([`refuse_supplier`], `PointerAggregateSelect`), a load of one (an access's leaf,
//! [`refuse_load`], `PointerAggregateLoad`), and a `freeze` or any other instruction
//! (`PointerAggregateOther`); and so is an `extractvalue` whose member such an instruction, or a
//! parameter (`PointerAggregateParameter`), supplies, wherever the selection meets it first. A store or
//! return of such an aggregate is refused by the memory analysis.
//! Every other refusal names the structure it met:
//!
//! - `PointerAggregateOther` too: a member of an aggregate holding no pointer, reached past that
//!   aggregate's own value; an extraction of a member that insertions supply member by member, or
//!   of a member that is no pointer of an undefined or null aggregate; a pointer constant that is
//!   neither null or undefined nor a global's address or a place in one; a null pointer of no
//!   representation (a threadgroup or private one); and a pointer provenance did not reach;
//! - `Lowering(Access)`, `HandleClass`: an extraction of a handle of a class other than a
//!   texture's or a sampler's;
//! - `Lowering(Access)`, `PointerJoin`: an extraction whose value is in a representation other than
//!   the one it is read in;
//! - `LimitExceeded(WorkUnits)`: a walk of more than `MAX_STEPS` steps along the insertion and
//!   extraction chains.

use crate::air::ir::{
    AddrSpace, Const, ConstId, Inst, InstId, InstKind, Type, TypeId, TypeTable, Value,
};
use crate::error::{AccessCause, ArithCause, Error, Limit, Unsupported};
use crate::lower::access::{local, pointer};
use crate::lower::arith::{ArithPlan, ArithStrategy};
use crate::lower::emit::EmitCx;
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

/// The most steps [`member`] follows for one `extractvalue`; a longer walk is the work-units cap's refusal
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
    // chains (a constant aggregate's element where no insertion supplies it), or the null pointer
    // where the chain's base is undefined, or null and of a space whose null has a representation.
    let src = match member(cx, *agg, indices)? {
        Member::Value(v) => v,
        Member::Const(c) => Value::Const(c),
        Member::Undef if is_ptr => return null_member(cx, at, inst.ty),
        Member::Zero if is_ptr && null_pointer(cx, inst.ty) => return null_member(cx, at, inst.ty),
        Member::Opaque(cause) => return Err(refused(cause)),
        // A member insertions supply member by member, one that is no pointer of an undefined or
        // null aggregate, or a null pointer of no representation.
        Member::Undef | Member::Zero | Member::Parts => return Err(other()),
    };
    // A null or undefined pointer constant is the null pointer in the result's representation.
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

/// Where the member at a path of an aggregate comes from ([`member`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Member {
    /// A value with a lowered value of its own holds the member wholly.
    Value(Value),
    /// A constant holds the member wholly.
    Const(ConstId),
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

/// Where the member at `path` of aggregate `agg` comes from: through `insertvalue` and
/// `extractvalue` chains to the value or constant that holds it wholly, `Parts` when insertions
/// below it supply it member by member, or `Opaque` when an aggregate that holds a pointer and has
/// no model supplies it (a load, `phi`, `select` or other instruction, or a parameter),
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
                InstKind::Phi { .. } | InstKind::Select { .. } => {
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

/// Refuse `inst` when it is a `phi` or `select` (`PointerAggregateSelect`) or a `freeze`
/// (`PointerAggregateOther`) of an aggregate that holds a pointer, which no SPIR-V value holds and
/// whose members [`member`] does not follow through it.
pub fn refuse_supplier(cx: &SelectCx<'_>, inst: &Inst) -> Result<(), Error> {
    let cause = match inst.kind {
        InstKind::Phi { .. } | InstKind::Select { .. } => ArithCause::PointerAggregateSelect,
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
/// constant pointer's null root, and a thread, threadgroup or imageblock pointer's 0 where some
/// pointer into its arena may be null (`local::arena_null`).
fn null_pointer(cx: &SelectCx<'_>, ty: TypeId) -> bool {
    match cx.entry.module.types().ptr_space(ty) {
        Some(AddrSpace::Device | AddrSpace::Constant) => true,
        Some(AddrSpace::Thread) => local::arena_null(cx, Arena::Private),
        Some(AddrSpace::Threadgroup | AddrSpace::ThreadgroupImageblock) => {
            local::arena_null(cx, Arena::Threadgroup)
        }
        _ => false,
    }
}

/// The null pointer in pointer representation `d` ([`ArithStrategy::Null`]): the null fat
/// pointer, the null handle index, or arena offset 0.
pub fn null_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    d: &DemoteTy,
) -> BResult<SValue> {
    match d {
        DemoteTy::FatPtr | DemoteTy::Address => match pointer::null_value(fb, d)? {
            Some(x) => Ok(x),
            None => Err(cx.fail("a null fat pointer without a value")),
        },
        DemoteTy::HandleIndex => fb.u32_value(handles::NULL_HANDLE),
        DemoteTy::ArenaOffset => fb.u32_value(0),
        _ => Err(cx.fail("a null pointer in a representation of no pointer")),
    }
}

//! The handle domain.
//!
//! **Handle values.** Every texture or sampler value is a `u32` *handle index*
//! (`DemoteTy::HandleIndex`), lowered to an image or sampler object only where an operation uses
//! it, so a `select`, `phi`, `freeze`, or cast of handles is an integer operation. A handle whose
//! provenance (`memory::provenance`) is a finite set of static candidates is encoded by the
//! candidate itself ([`Candidate::handle`]):
//!
//! - [`NULL_HANDLE`] (0) is the null handle (`get_null_texture`, a null or undefined pointer
//!   constant, or a handle loaded through a buffer pointer that can only be null, such as a
//!   member of an argument buffer a function constant removes);
//! - `1 + n` is `[[texture(n)]]` for a texture, or `[[sampler(n)]]` for a runtime sampler
//!   (Metal's sampler slots are below 16, so these are `1..=16`);
//! - [`CONSTEXPR_SAMPLER_BASE`]` + k` is the entry's `k`-th constexpr sampler.
//!
//! An element of a handle-array parameter (`array<texture2d<T>, N> [[texture(n)]]`, AIR's
//! thread-space pointer to its handles) is the slot `n + element`, so a loaded element is an
//! ordinary static candidate and needs no descriptor array.
//!
//! **Uses**. An operation whose texture or sampler has one candidate reads that slot's binding
//! directly. A sample or gather of a texture of [`CHOSEN_SLOTS`] slots or more that the invocations
//! beside it choose alike ([`Alike`]), and a level query of a texture of several, reads
//! one set-1 element, its handle made of the pushed resource ID of the slot the handle index names
//! ([`HeapGroups`], `access::handle::plan_chosen`): the null handle and a texture a function
//! constant removed are element 0. Any other operation with several candidates dispatches on the
//! handle index at the use, one arm per non-null candidate, the null handle and every other value
//! taking the null arm (a read or sample is 0, a write is dropped, `is_null` is true). That dispatch
//! is a builder-closed `switch_at_use`, which must not contain a tangled instruction; the rules for
//! tangled uses are the sampler family's.
//!
//! **Heap handles**. A texture handle loaded from an argument buffer is the guest's 8-byte
//! `gpuResourceID`, whose index names the texture's **element** in the set-1 identity arrays
//! (`docs/RESOURCE-ID.md`): its load masks the index below the arrays' length
//! (`pipeline::link::IDENTITY_TEXTURES`) and yields it (`access::handle::identity_handle`),
//! and each use indexes its class's array by it, `NonUniform`. Element [`NEUTRAL_ELEMENT`] (0)
//! holds each class's neutral, the null descriptor, and is the value of a null handle, so the heap
//! domain has the static domain's null handle and needs no switch. A value with a `Dynamic` root is
//! a heap handle ([`Domain::Heap`]). A slot's texture is an element of the same arrays, and its
//! resource ID is pushed for it, so a `phi` or `select` that takes one beside an argument buffer's
//! texture is a heap handle too, the slot's side made one where the merge takes it
//! (`access::handle::plan_sides`); any other mix of static candidates with heap handles is
//! `Unsupported{ArgumentBufferTextures, NotImplemented}`, its cause `StaticAndHeap`, as is a written
//! slot that holds its texture through its storage alias (`texture::slot::merged_uses`).
//! [`HeapGroups`] joins the
//! heap handles that `phi`, `select`, `freeze`, and casts merge, so the texture family declares one
//! heap class per group from all of its uses, as it declares one image per slot.
//!
//! **The out-of-bounds alpha**. A module whose shader-checked heap read observes the alpha takes
//! flagged handles ([`Lookup::Flagged`]): the handle is the element with the resource ID word's
//! missing-alpha flag in bit 31 ([`HANDLE_ALPHA_ONE`]), which every heap access masks off
//! ([`Lookup::element_mask`]) and the read selects its out-of-bounds alpha by: alpha 1 where the
//! texture's pixel format has none, as Metal's read of such a texture bound to a slot returns (no
//! heap texture was measured). An element is below the arrays' length, so the bit is never an
//! element's.
//!
//! **Heap samplers** (the sampler half). A sampler handle loaded from an argument buffer is the
//! guest's resource id of an `MTLSamplerState` (`access::handle::identity_sampler_id`). Each use
//! reads its element ([`SamplerField::Element`]), the id's guarded index into the set-1 sampler
//! array of the sampling's use (`HandleClass::Sampler`, whose element 0 is the neutral sampler),
//! and its word ([`SamplerField::Word`]), the sampler's
//! [`SamplerWord`](crate::metal::sampler::SamplerWord): the state the shader reads of a sampler it
//! learns at run time (pixel coordinates, and with them the exact fetch and the centre of a
//! nearest pixel sampler's texel).

use std::collections::{BTreeMap, BTreeSet};

use crate::air::abi::{AbiHandle, AbiInt, Access as AbiAccess, ParamBinding, ParamRole};
use crate::air::intrinsics::{ImageShape, NumTy, Sign};
use crate::air::ir::{
    AddrSpace, Body, GlobalId, InstId, InstKind, Type, TypeId, TypeLayouts, Value,
};
use crate::air::Entry;
use crate::error::{
    invariant, AccessCause, ArgumentBufferCause as Abc, Error, Feature, LowerFamily, Unsupported,
};
use crate::pipeline::sym::ImageAccess;

use super::abi_index::AbiIndex;
use super::alloca::Strides;
use super::plan::MemoryPlan;
use super::provenance::{
    map_entry_bytes, member_element_size, push_working, HandleClass, OffsetRange, Repr, Root,
};
use super::union_find::UnionFind;
use crate::budget::Meter;

mod held;
mod kept;
mod moves;

use moves::{places_of, Closeness, Moves, Place};

/// The bytes of a handle in an argument buffer.
pub(super) const HANDLE_BYTES: u32 = 8;

/// The null handle.
pub const NULL_HANDLE: u32 = 0;

/// The handle index of the entry's first constexpr sampler: runtime sampler slots (below 16)
/// take `1..=16`.
pub const CONSTEXPR_SAMPLER_BASE: u32 = 17;

/// Metal's number of sampler slots per stage.
const SAMPLER_SLOTS: u32 = 16;

/// The handle index of the absent handle ([`Candidate::Absent`]): above every slot's and every
/// constexpr sampler's, so no other candidate takes it.
pub const ABSENT_HANDLE: u32 = u32::MAX;

/// One static candidate of a texture or sampler handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Candidate {
    /// The null handle.
    Null,
    /// `[[texture(n)]]`.
    Texture(u32),
    /// The runtime sampler `[[sampler(n)]]`.
    Sampler(u32),
    /// The entry's `ordinal`-th constexpr sampler (`Entry::static_samplers`), the global `global`.
    Constexpr { ordinal: u32, global: GlobalId },
    /// A texture or sampler a function constant removed (`Entry::absent_handles`): Metal gives a
    /// read through it no value, so each operation on it reads zero, and a write or fence of it is
    /// dropped, as Metal drops one.
    Absent,
}

impl Candidate {
    /// The handle index that names this candidate.
    pub fn handle(self) -> u32 {
        match self {
            Candidate::Null => NULL_HANDLE,
            Candidate::Texture(n) | Candidate::Sampler(n) => n.saturating_add(1),
            Candidate::Constexpr { ordinal, .. } => CONSTEXPR_SAMPLER_BASE.saturating_add(ordinal),
            Candidate::Absent => ABSENT_HANDLE,
        }
    }
}

fn not_implemented(f: Feature) -> Error {
    Unsupported::not_implemented(f).into()
}

/// The argument-buffer handle refusal of the structure `cause` names.
fn refused(cause: Abc) -> Error {
    Unsupported::argument_buffer(cause).into()
}

/// The constant slot range of a texture or sampler parameter `p`: `(class, first, count)`, its
/// binding found through the memory plan's index.
pub fn param_slots(e: &Entry, abi: &AbiIndex, p: u32) -> Option<(HandleClass, u32, u32)> {
    binding_slots(abi.binding(e, p)?)
}

/// The constant slot range of the texture or sampler parameter binding `b` binds:
/// `(class, first, count)`.
pub fn binding_slots(b: &ParamBinding) -> Option<(HandleClass, u32, u32)> {
    let (class, loc) = match &b.role {
        ParamRole::Texture(t) => (HandleClass::Texture, t.location),
        ParamRole::Sampler { location } => (HandleClass::Sampler, *location),
        _ => return None,
    };
    match (loc.index, loc.count) {
        (AbiInt::Const(first), AbiInt::Const(count)) => Some((class, first, count)),
        _ => None,
    }
}

/// The byte offset a pointer to the first element of a handle array holds, when the array starts at
/// slot `first`: its elements are as far apart as the pointers AIR states handles as, and the
/// offsets count from slot 0, whichever array of its class the pointer is into.
pub fn array_offset(first: u32) -> u32 {
    first.saturating_mul(8)
}

/// The candidate of slot `n` of class `class`.
fn slot_candidate(class: HandleClass, n: u32) -> Result<Candidate, Error> {
    match class {
        HandleClass::Texture => Ok(Candidate::Texture(n)),
        HandleClass::Sampler if n < SAMPLER_SLOTS => Ok(Candidate::Sampler(n)),
        HandleClass::Sampler => Err(invariant("a sampler slot beyond Metal's sampler table")),
        _ => Err(not_implemented(Feature::HandleAsPointer)),
    }
}

/// The candidate of the constexpr sampler at global `g`, if it is one.
pub fn constexpr_candidate(e: &Entry, g: GlobalId) -> Option<Candidate> {
    let ordinal = e.static_samplers.iter().position(|(s, _)| *s == g)?;
    Some(Candidate::Constexpr {
        ordinal: u32::try_from(ordinal).ok()?,
        global: g,
    })
}

/// The elements `lo..=hi` of a handle array of `count` elements of `size` bytes that a pointer
/// at byte offsets `range` may name, or `None` when it names none (a read wholly outside the
/// array, which Metal leaves undefined).
pub fn array_elements(range: OffsetRange, size: u64, count: u32) -> Option<(u32, u32)> {
    if count == 0 || size == 0 {
        return None;
    }
    let last = i64::from(count - 1);
    let size = i64::try_from(size).ok()?;
    let (lo, hi) = match range {
        OffsetRange::Span { lo, hi } => (lo.div_euclid(size), hi.div_euclid(size)),
        OffsetRange::Top | OffsetRange::Empty => (0, last),
    };
    let (lo, hi) = (lo.max(0), hi.min(last));
    if lo > hi {
        return None;
    }
    Some((u32::try_from(lo).ok()?, u32::try_from(hi).ok()?))
}

/// The byte size of one handle (an AIR pointer) of value `v`'s type.
pub fn handle_size(e: &Entry, mp: &MemoryPlan, v: Value) -> Option<u64> {
    let ty = e.module.value_ty(e.func, v)?;
    match e.module.types().get(ty)? {
        Type::Ptr { .. } => mp.layouts.store_size(ty),
        _ => None,
    }
}

/// The static candidates of texture or sampler handle `v` of class `class`, sorted, or the
/// refusal of a handle with no static candidate set: a dynamic handle (loaded from an argument
/// buffer: a heap handle, which [`domain`] tells apart), the read sampler (`get_read_sampler`,
/// which has no value and samples nothing, only a texture `read` uses it, and that never asks for
/// its candidates), or a handle of another class.
///
/// The walk of an instruction's root set is metered: a work unit per root and per element of a
/// handle array it names, each element's candidate charged to the ledger before it is placed and
/// the working set returned when the walk ends. A parameter or a constant has one candidate and no
/// walk ([`value_candidates`]).
pub fn candidates(
    e: &Entry,
    mp: &MemoryPlan,
    v: Value,
    class: HandleClass,
    m: &mut Meter,
) -> Result<Vec<Candidate>, Error> {
    if let Some(r) = value_candidates(e, &mp.abi, v, class) {
        return r;
    }
    let Some(Repr::Handle { class: c, cands }) = mp.repr(v) else {
        return Err(Unsupported::access(AccessCause::PointerForm).into());
    };
    if c != class {
        return Err(not_implemented(Feature::HandleAsPointer));
    }
    let mut placed = Placed::default();
    let r = walk_roots(e, mp, (v, mp.roots(cands)), class, &mut placed, m);
    m.release(placed.charged);
    r.map(|()| placed.set.into_iter().collect())
}

/// The candidates [`candidates`]' walk has placed, and the ledger bytes they hold.
#[derive(Default)]
struct Placed {
    set: BTreeSet<Candidate>,
    charged: usize,
}

impl Placed {
    /// Place `c`, charging its entry first.
    fn place(&mut self, c: Candidate, m: &mut Meter) -> Result<(), Error> {
        let bytes = crate::budget::tree_bytes(1, std::mem::size_of::<Candidate>());
        m.charge(bytes)?;
        self.charged = self.charged.saturating_add(bytes);
        self.set.insert(c);
        Ok(())
    }
}

/// The candidates of a handle parameter or constant `v` (`None` for an instruction's value),
/// which [`candidates`] reads without a walk.
pub fn value_candidates(
    e: &Entry,
    abi: &AbiIndex,
    v: Value,
    class: HandleClass,
) -> Option<Result<Vec<Candidate>, Error>> {
    // A handle parameter itself (its provenance is the parameter).
    if let Value::Arg(a) = v {
        // A removed one is the absent handle.
        if let Some(c) = abi.absent(a.raw()) {
            return Some(if c != class {
                Err(not_implemented(Feature::HandleAsPointer))
            } else if abi.handle_array(a.raw()).is_some() {
                Err(not_implemented(Feature::Lowering(LowerFamily::Texture)))
            } else {
                Ok(vec![Candidate::Absent])
            });
        }
        return Some(match param_slots(e, abi, a.raw()) {
            Some((c, first, 1)) if c == class && abi.handle_array(a.raw()).is_none() => {
                slot_candidate(class, first).map(|c| vec![c])
            }
            _ => Err(not_implemented(Feature::Lowering(LowerFamily::Texture))),
        });
    }
    if let Value::Const(c) = v {
        use crate::air::ir::Const;
        return Some(match e.module.consts().get(c).map(|k| &k.value) {
            Some(Const::Null | Const::Undef | Const::Poison) => Ok(vec![Candidate::Null]),
            Some(Const::GlobalAddr(g)) if class == HandleClass::Sampler => {
                constexpr_candidate(e, *g)
                    .map(|c| vec![c])
                    .ok_or_else(|| not_implemented(Feature::Lowering(LowerFamily::Sampler)))
            }
            _ => Err(not_implemented(Feature::Lowering(LowerFamily::Texture))),
        });
    }
    None
}

/// [`candidates`]' walk of instruction `v`'s roots `roots` into `out`.
fn walk_roots(
    e: &Entry,
    mp: &MemoryPlan,
    (v, roots): (Value, &[Root]),
    class: HandleClass,
    out: &mut Placed,
    m: &mut Meter,
) -> Result<(), Error> {
    for r in roots {
        m.tick(1)?;
        match r {
            Root::Null => out.place(Candidate::Null, m)?,
            // A removed texture or sampler, or any element of a removed table: the absent handle.
            Root::Param(p) if mp.abi.absent(*p).is_some() => {
                if mp.abi.absent(*p) != Some(class) {
                    return Err(not_implemented(Feature::HandleAsPointer));
                }
                out.place(Candidate::Absent, m)?;
            }
            Root::Param(p) => {
                let Some((pc, first, count)) = param_slots(e, &mp.abi, *p) else {
                    return Err(not_implemented(Feature::Lowering(LowerFamily::Texture)));
                };
                if pc != class {
                    return Err(not_implemented(Feature::HandleAsPointer));
                }
                if mp.abi.handle_array(*p).is_none() {
                    out.place(slot_candidate(class, first)?, m)?;
                    continue;
                }
                // An element of a handle array: when the handle's only root is the array, its
                // offset names the elements it may be; otherwise any element.
                let range = match roots {
                    [_] => mp.offset(v).unwrap_or(OffsetRange::Top),
                    _ => OffsetRange::Top,
                };
                let size = handle_size(e, mp, v).ok_or_else(|| invariant("a handle's size"))?;
                match array_elements(range, size, count) {
                    Some((lo, hi)) => {
                        for k in lo..=hi {
                            m.tick(1)?;
                            let n = first
                                .checked_add(k)
                                .ok_or_else(|| invariant("a handle-array slot beyond u32"))?;
                            out.place(slot_candidate(class, n)?, m)?;
                        }
                    }
                    None => out.place(Candidate::Null, m)?,
                }
            }
            Root::Global(g) => match constexpr_candidate(e, *g) {
                Some(c) if class == HandleClass::Sampler => out.place(c, m)?,
                _ => return Err(not_implemented(Feature::HandleAsPointer)),
            },
            // A handle loaded from an argument buffer or from memory beside static candidates: a
            // use reaches a pure heap handle through its heap target first, so a dynamic root
            // walked here is merged with a static one.
            Root::Dynamic => return Err(refused(Abc::StaticAndHeap)),
            // The read sampler has no value and samples nothing: a sample through it, and a merge
            // or copy of it, are refused here.
            Root::Call(_) => return Err(not_implemented(Feature::Lowering(LowerFamily::Sampler))),
            Root::BufferElement { .. } | Root::Alloca(_) => {
                return Err(not_implemented(Feature::HandleAsPointer))
            }
        }
    }
    Ok(())
}

/// The heap element of the null handle: each heap array's element 0 is its class's neutral.
pub const NEUTRAL_ELEMENT: u32 = 0;
/// The bit of a flagged heap handle ([`Lookup::Flagged`]) that carries its texture's
/// out-of-bounds-alpha flag, the resource ID word's (`access::handle::identity_handle`): its
/// pixel format has no alpha, and Metal's out-of-bounds read of such a texture bound to a slot
/// returns alpha 1 (MSL 4.1 section 2.9.1), which a read through an argument buffer takes too; no
/// heap texture was measured.
pub const HANDLE_ALPHA_ONE: u32 = 1 << 31;
// Every element is below the identity arrays' length, so the carried bit is no element's.
const _: () =
    assert!(crate::pipeline::link::IDENTITY_TEXTURES <= 1 << HANDLE_ALPHA_ONE.trailing_zeros());

/// How a texture or sampler value's handle index is encoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Domain {
    /// A finite set of static candidates, sorted ([`Candidate::handle`]).
    Static(Vec<Candidate>),
    /// Loaded from an argument buffer: a set-1 heap element, [`NEUTRAL_ELEMENT`] for null.
    Heap,
}

/// What selection reads of a handle's [`Domain`] wherever the candidates themselves are not
/// needed: its encoding, and its one candidate when it has exactly one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainKind {
    /// [`Domain::Static`], with its candidate when it is the only one.
    Static(Option<Candidate>),
    /// [`Domain::Heap`].
    Heap,
}

impl Domain {
    /// The domain's [`DomainKind`].
    pub fn kind(&self) -> DomainKind {
        match self {
            Domain::Static(c) => DomainKind::Static(match c.as_slice() {
                [one] => Some(*one),
                _ => None,
            }),
            Domain::Heap => DomainKind::Heap,
        }
    }
}

/// Whether `roots` holds a `Dynamic` root, and beside it nothing but null, slots' roots and
/// constexpr samplers'.
fn heap_roots(roots: &[Root]) -> bool {
    // Sets are interned sorted.
    roots.binary_search(&Root::Dynamic).is_ok()
        && roots.iter().all(|r| {
            matches!(
                r,
                Root::Dynamic | Root::Null | Root::Param(_) | Root::Global(_)
            )
        })
}

/// Whether some root of `roots` is a static candidate's: a slot's, or a constexpr sampler's.
fn static_roots(roots: &[Root]) -> bool {
    roots
        .iter()
        .any(|r| matches!(r, Root::Param(_) | Root::Global(_)))
}

/// The domain of texture or sampler handle `v` of class `class`: a heap handle, or the static
/// candidates of [`candidates`] (whose refusals it keeps). A handle that mixes static candidates
/// with a heap handle is a heap handle; one that mixes roots of another kind with one is not
/// implemented.
///
/// Metered as [`candidates`]: a work unit for the search for a dynamic root (the set is sorted),
/// then [`candidates`]' walk.
pub fn domain(
    e: &Entry,
    mp: &MemoryPlan,
    v: Value,
    class: HandleClass,
    m: &mut Meter,
) -> Result<Domain, Error> {
    if let (Value::Inst(_), Some(Repr::Handle { class: c, cands })) = (v, mp.repr(v)) {
        let roots = mp.roots(cands);
        m.tick(1)?;
        if roots.binary_search(&Root::Dynamic).is_ok() {
            if c != class {
                return Err(not_implemented(Feature::HandleAsPointer));
            }
            if !matches!(class, HandleClass::Texture | HandleClass::Sampler) || !heap_roots(roots) {
                return Err(refused(Abc::StaticAndHeap));
            }
            return Ok(Domain::Heap);
        }
    }
    candidates(e, mp, v, class, m).map(Domain::Static)
}

/// The class of `v` when it is a heap handle ([`heap_handle`]) that may hold a static candidate:
/// a slot's texture or sampler, or a constexpr sampler.
pub fn mixed_handle(mp: &MemoryPlan, v: Value) -> Option<HandleClass> {
    let Some(Repr::Handle { cands, .. }) = mp.repr(v) else {
        return None;
    };
    heap_handle(mp, v).filter(|_| static_roots(mp.roots(cands)))
}

/// Whether `v` is a handle of static candidates alone: a parameter's, or an instruction's of no
/// `Dynamic` root.
fn is_static(mp: &MemoryPlan, v: Value) -> bool {
    match (v, mp.repr(v)) {
        (Value::Arg(_), _) => true,
        (Value::Inst(_), Some(Repr::Handle { cands, .. })) => {
            let roots = mp.roots(cands);
            static_roots(roots) && roots.binary_search(&Root::Dynamic).is_err()
        }
        _ => false,
    }
}

/// The access parameter entry `e` declares of texture slot `n`: its heap array access, and whether
/// it is `write` alone.
fn slot_access(e: &Entry, n: u32) -> Option<(ImageAccess, bool)> {
    e.ep.params.iter().find_map(|b| {
        let ParamRole::Texture(t) = &b.role else {
            return None;
        };
        let (_, first, count) = binding_slots(b)?;
        let k = n.checked_sub(first)?;
        (k < count).then_some((image_access(t.access), t.access == AbiAccess::Write))
    })
}

/// The class of `v` when it is a heap texture or sampler handle (the value of an instruction
/// with a `Dynamic` root, beside it nothing but null, slots and constexpr samplers).
pub fn heap_handle(mp: &MemoryPlan, v: Value) -> Option<HandleClass> {
    match (v, mp.repr(v)?) {
        (Value::Inst(_), Repr::Handle { class, cands })
            if matches!(class, HandleClass::Texture | HandleClass::Sampler)
                && heap_roots(mp.roots(cands)) =>
        {
            Some(class)
        }
        _ => None,
    }
}

/// The texture or sampler handle a store of `val` stores: `val` itself, or the handle whose
/// `ptrtoint` to a pointer's 64 bits it is (the frontend's form of a store of a choice between two
/// handles); `None` for any other value.
pub(crate) fn stored_handle(e: &Entry, mp: &MemoryPlan, body: &Body, val: Value) -> Option<Value> {
    use crate::air::ir::CastOp;
    let handle = |v: Value| matches!(mp.repr(v), Some(Repr::Handle { .. }));
    if handle(val) {
        return Some(val);
    }
    let Value::Inst(id) = val else { return None };
    match body.insts.get(id) {
        Some(crate::air::ir::Inst {
            kind:
                InstKind::Cast {
                    op: CastOp::PtrToInt,
                    v,
                },
            ty,
            ..
        }) if matches!(e.module.types().get(*ty), Some(Type::Int(64))) && handle(*v) => Some(*v),
        _ => None,
    }
}

/// Whether `v` is a constant that is null or undefined (`null`, `undef` or `poison`).
pub(crate) fn null_or_undef(e: &Entry, v: Value) -> bool {
    use crate::air::ir::Const;
    let Value::Const(c) = v else { return false };
    matches!(
        e.module.consts().get(c).map(|k| &k.value),
        Some(Const::Null | Const::Undef | Const::Poison)
    )
}

/// Whether `v` is an undefined constant (`undef` or `poison`).
pub(crate) fn undefined(e: &Entry, v: Value) -> bool {
    use crate::air::ir::Const;
    let Value::Const(c) = v else { return false };
    matches!(
        e.module.consts().get(c).map(|k| &k.value),
        Some(Const::Undef | Const::Poison)
    )
}

/// Whether `v` is a null handle: a null, `undef`, or `poison` pointer constant, or a handle whose
/// only root is null (`get_null_texture`).
pub(crate) fn is_null_handle(e: &Entry, mp: &MemoryPlan, v: Value) -> bool {
    match v {
        Value::Const(_) => null_or_undef(e, v),
        _ => matches!(
            mp.repr(v),
            Some(Repr::Handle { cands, .. }) if mp.roots(cands).iter().all(|r| *r == Root::Null)
        ),
    }
}

/// What a heap handle load reads: each place it may read ([`LoadKey`]: an argument buffer's member
/// in each argument buffer the load may read, one, or one per parameter of a merge of present
/// argument buffers' members, each member of a run; or the bytes at each offset of a plain buffer
/// it may read), and the members' kind and heap array access, which every candidate shares.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct LoadedMember {
    keys: Vec<LoadKey>,
    /// A texture's heap array access; `None` for a sampler, and for bytes no metadata describes,
    /// so that the operations on the handles the load reads state the access (`Working::group`).
    access: Option<ImageAccess>,
    /// Some member the load may read is declared `write` (`AbiAccess::Write`): Metal needs
    /// `ShaderWrite` usage of its texture, and the texture need not have `ShaderRead`, where
    /// `read_write` needs both (Apple's `MTLTextureUsage.shaderWrite` documentation).
    write_only: bool,
}

/// A place a handle load reads, which every load of the same place shares, so that loads of one
/// place join one heap group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum LoadKey {
    /// An argument buffer's member: the argument buffer's parameter and the member's position
    /// (`(layout, index)` in `Entry::structs`, so loads of one member, or of elements of one member
    /// array, compare equal).
    Member(u32, (usize, usize)),
    /// The 8 bytes at a byte offset of a plain buffer ([`plain_keys`]): its parameter and the
    /// offset.
    Bytes(u32, u64),
}

/// What an argument-buffer handle member holds: a texture, by its heap array access, or a
/// sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemberHandle {
    Texture(ImageAccess),
    Sampler,
}

/// That a handle of class `class` may be loaded through pointer `ptr` with alignment `align`
/// (bytes). Where the metadata names the member the load reads, a texture's heap array access is
/// its member's (`sample` and `read` members are sampled images, `write` and `read_write` members
/// storage images, as for `[[texture(n)]]` parameters). The member is known when every offset the
/// load may read lies in it, when the offset is a dynamic index over each of some arrays the member
/// lies in (`strided_member`: member arrays, or the array of argument buffers the parameter points
/// to), or when the offsets span a run of adjacent single-handle members of one access that the
/// load's alignment keeps it at the start of (`member_run`, a `select` of two members' addresses),
/// in the argument buffer an entry parameter binds, in each of those a `select` or `phi` of their
/// members' addresses merges (every member of one handle kind), or in one nested in an argument
/// buffer (`within`). Where it names none (a buffer the function casts to an array of handles or to
/// a structure of them, a pointer read from memory or made from an integer, a member of another
/// kind), and for a handle in thread memory, the 8 bytes are the handle, whose access the operations
/// on it state (`HeapGroups`): a resource ID is the same 8 bytes wherever it lies. A handle loaded
/// from threadgroup memory is `Lowering(Access)`; one that may be of a `sample` member or of a
/// `write` one, `MixedAccess`.
pub fn member_access(
    e: &Entry,
    mp: &MemoryPlan,
    body: &Body,
    ptr: Value,
    align: u64,
    class: HandleClass,
    m: &mut Meter,
) -> Result<(), Error> {
    loaded_member(e, mp, body, ptr, align, class, m).map(|_| ())
}

/// The pointer and the alignment (bytes) of the argument-buffer member load that defines handle
/// instruction `inst` of `body`: a load of the handle, or an `inttoptr` of a plain integer load
/// as wide as the handle (`provenance::round_trip`), whose integer is the member's resource id,
/// so that the `inttoptr` is the handle a load of the member reads (the frontend's form of a
/// `select` between two members), or the address of another argument buffer (its form of a copy of
/// one address). `None` for any other instruction.
pub fn member_load(
    e: &Entry,
    mp: &MemoryPlan,
    body: &Body,
    inst: &crate::air::ir::Inst,
) -> Option<(Value, u64)> {
    let bytes = |a: Option<crate::air::ir::Align>| a.map_or(1, |a| a.bytes());
    match &inst.kind {
        InstKind::Load { ptr, align, .. } => Some((*ptr, bytes(*align))),
        InstKind::Cast {
            op: crate::air::ir::CastOp::IntToPtr,
            v,
        } => {
            let ptr = super::provenance::round_trip(e, &mp.layouts, body, *v, inst.ty)?;
            let Value::Inst(l) = v else { return None };
            match &body.insts.get(*l)?.kind {
                InstKind::Load { align, .. } => Some((ptr, bytes(*align))),
                _ => None,
            }
        }
        _ => None,
    }
}

/// [`member_access`], with the member's identity.
fn loaded_member(
    e: &Entry,
    mp: &MemoryPlan,
    body: &Body,
    ptr: Value,
    align: u64,
    class: HandleClass,
    m: &mut Meter,
) -> Result<LoadedMember, Error> {
    let space = e
        .module
        .value_ty(e.func, ptr)
        .and_then(|t| e.module.types().ptr_space(t));
    match space {
        Some(AddrSpace::Device | AddrSpace::Constant) => {}
        // A handle kept in thread memory: no metadata describes its bytes.
        Some(AddrSpace::Thread) => return Ok(LoadedMember::default()),
        _ => return Err(Unsupported::access(AccessCause::HandleUse).into()),
    }
    if let Some(keys) = plain_keys(e, mp, body, ptr, m)? {
        return Ok(LoadedMember {
            keys,
            ..LoadedMember::default()
        });
    }
    // Each candidate's member, where the metadata names one that holds a handle of `class` for
    // every one of them.
    let Some(candidates) = located(e, mp, body, ptr, align, m)? else {
        return Ok(LoadedMember::default());
    };
    let handles: Option<Vec<_>> = (candidates.iter())
        .map(|at| match (handle_of(at.mem)?, class) {
            (MemberHandle::Texture(access), HandleClass::Texture) => Some((at, Some(access))),
            (MemberHandle::Sampler, HandleClass::Sampler) => Some((at, None)),
            _ => None,
        })
        .collect();
    let mut member = LoadedMember::default();
    for (at, access) in handles.into_iter().flatten() {
        // Every candidate texture's member has the same access.
        if member.access.is_some_and(|a| Some(a) != access) {
            return Err(refused(Abc::MixedAccess));
        }
        member.access = access;
        // Any member of the run a load may read: a `select` of a `read_write` member's address and
        // a `write` member's reads either.
        member.write_only |= (at.member.1..=at.last).any(|index| {
            let member = (e.structs.get(at.member.0)).and_then(|s| s.members.get(index));
            matches!(
                member.and_then(|m| m.handle()),
                Some(AbiHandle::Texture(AbiAccess::Write))
            )
        });
        member.keys.extend(
            (at.member.1..=at.last).map(|index| LoadKey::Member(at.param, (at.member.0, index))),
        );
    }
    Ok(member)
}

/// The most byte offsets one handle load may read in a plain buffer ([`plain_offsets`]).
const PLAIN_OFFSETS: usize = 16;

/// The places a handle load through buffer pointer `ptr` reads in a plain buffer: a buffer
/// argument that binds no argument buffer (`ParamRole::Buffer`: a `void *` or plain-data buffer the
/// function reads as a struct of handles), whose layout is the IR's alone. `None` when no root of
/// `ptr` is such a parameter. Each place is the 8 bytes at one byte offset of the buffer
/// ([`LoadKey::Bytes`]), so the loads of one offset join one heap group, whose access its
/// operations state (`Working::group`). The offsets are those `ptr`'s definitions give
/// ([`plain_offsets`]). No place is named, so that each load is a group of its own, for a root of
/// another kind beside a plain buffer, and for an offset that is not a constant (an array of
/// handles at an index the run picks), negative, or no multiple of 8, or more than
/// [`PLAIN_OFFSETS`] offsets.
fn plain_keys(
    e: &Entry,
    mp: &MemoryPlan,
    body: &Body,
    ptr: Value,
    m: &mut Meter,
) -> Result<Option<Vec<LoadKey>>, Error> {
    let Some(Repr::BufPtr { roots, .. }) = mp.repr(ptr) else {
        return Ok(None);
    };
    let plain = |param: u32| {
        matches!(
            mp.abi.binding(e, param).map(|b| &b.role),
            Some(ParamRole::Buffer(_))
        )
    };
    let roots = mp.roots(roots);
    if !roots
        .iter()
        .any(|root| matches!(root, Root::Param(param) if plain(*param)))
    {
        return Ok(None);
    }
    let mut params = Vec::with_capacity(roots.len());
    for root in roots {
        match root {
            Root::Null => {}
            Root::Param(param) if plain(*param) => params.push(*param),
            _ => return Ok(Some(Vec::new())),
        }
    }
    let offsets = plain_offsets(e, &mp.layouts, body, ptr, m)?.unwrap_or_default();
    Ok(Some(
        (params.iter())
            .flat_map(|param| offsets.iter().map(|offset| LoadKey::Bytes(*param, *offset)))
            .collect(),
    ))
}

/// The byte offsets from its buffer argument that address `ptr` may hold: `ptr` is the argument
/// displaced by `getelementptr`s of constant indices, through pointer casts, `freeze`, `select`s,
/// `phi`s and `extractvalue`s (each pointer inserted along the member's path, as provenance
/// resolves the extraction, `provenance::resolve_member`). `None` for any other definition (a
/// dynamic index among them, a constant address, a member a null or undefined aggregate, a load
/// of an aggregate or an intersection may supply), an offset that is negative or no multiple of a
/// handle's 8 bytes, more than [`PLAIN_OFFSETS`] offsets, or past [`NESTED_ADDRESS_STEPS`]
/// definitions. Metered: one work unit per definition, and an extraction's walk's own; the
/// visited definitions end a cycle of `phi`s.
fn plain_offsets(
    e: &Entry,
    layouts: &crate::air::ir::TypeLayouts,
    body: &Body,
    ptr: Value,
    m: &mut Meter,
) -> Result<Option<BTreeSet<u64>>, Error> {
    use crate::air::ir::CastOp;
    let mut offsets = BTreeSet::new();
    let mut seen: Vec<(Value, i64)> = Vec::new();
    let mut pending = vec![(ptr, 0i64)];
    while let Some((at, konst)) = pending.pop() {
        m.tick(1)?;
        if seen.contains(&(at, konst)) {
            continue;
        }
        if seen.len() >= NESTED_ADDRESS_STEPS {
            return Ok(None);
        }
        seen.push((at, konst));
        let inst = match at {
            Value::Arg(_) => {
                let Some(offset) = u64::try_from(konst).ok().filter(|o| o.is_multiple_of(8)) else {
                    return Ok(None);
                };
                offsets.insert(offset);
                if offsets.len() > PLAIN_OFFSETS {
                    return Ok(None);
                }
                continue;
            }
            Value::Inst(id) => body.insts.get(id),
            Value::Const(_) => None,
        };
        let Some(inst) = inst else {
            return Ok(None);
        };
        match &inst.kind {
            InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            } => {
                let Ok((Some(delta), more)) =
                    super::provenance::gep_displacement(e, layouts, *src_ty, indices)
                else {
                    return Ok(None);
                };
                let Some(at) = konst.checked_add(delta).filter(|_| more.is_empty()) else {
                    return Ok(None);
                };
                pending.push((*base, at));
            }
            InstKind::Cast {
                op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                v,
            }
            | InstKind::Freeze(v) => pending.push((*v, konst)),
            InstKind::Select { t, f, .. } => {
                pending.push((*t, konst));
                pending.push((*f, konst));
            }
            InstKind::Phi { incoming, .. } => {
                pending.extend(incoming.iter().map(|(v, _)| (*v, konst)));
            }
            InstKind::ExtractValue { agg, indices } => {
                let x = super::provenance::resolve_member(e, body, *agg, indices, m)?;
                if x.null || x.dynamic || !x.intersections.is_empty() {
                    return Ok(None);
                }
                pending.extend(x.sources.iter().map(|v| (*v, konst)));
            }
            _ => return Ok(None),
        }
    }
    Ok((!offsets.is_empty()).then_some(offsets))
}

/// The argument-buffer member a load through buffer pointer `ptr` with alignment `align` reads:
/// the outermost argument buffer's parameter, the member's place (`(layout, index)` in
/// `Entry::structs`), the last member of a run (`member_run`), and the member itself.
struct Located<'s> {
    param: u32,
    member: (usize, usize),
    last: usize,
    mem: &'s crate::air::abi::Member,
}

/// Where in an argument buffer a pointer points: the outermost argument buffer's parameter, the
/// layout of the argument buffer it points into, the size of one such argument buffer (for an
/// index over an array of them), and the pointer's offsets from that argument buffer's start.
#[derive(Clone, Copy)]
struct Within {
    param: u32,
    layout: crate::air::abi::StructRef,
    element: Option<u32>,
    offsets: Offsets,
}

impl Within {
    /// The place `bytes` past this one.
    fn ahead(self, bytes: i64) -> Option<Within> {
        let offsets = match self.offsets {
            Offsets::Span { lo, hi } => Offsets::Span {
                lo: lo.checked_add(bytes)?,
                hi: hi.checked_add(bytes)?,
            },
            Offsets::Strided { base, strides } => Offsets::Strided {
                base: base.checked_add(bytes)?,
                strides,
            },
        };
        Some(Within { offsets, ..self })
    }

    /// The argument buffer an address here points to, one at a known place in it. An element of an
    /// array of them, whichever it is, is as the first (`located_in`).
    fn pointee(self) -> Option<Pointee> {
        let size = self.element.map(i64::from).filter(|size| *size > 0);
        let base = match self.offsets {
            Offsets::Span { lo, hi } if lo == hi => lo,
            Offsets::Strided { base, strides } => {
                let size = u64::from(self.element?);
                (size > 0 && strides.iter().all(|s| s % size == 0)).then_some(base)?
            }
            Offsets::Span { .. } => return None,
        };
        let base = size.map_or(base, |size| base.rem_euclid(size));
        Some((self.param, self.layout, self.element, base))
    }
}

/// The offsets a pointer may have from the start of its argument buffer.
#[derive(Clone, Copy)]
enum Offsets {
    /// Every offset in `lo..=hi`.
    Span { lo: i64, hi: i64 },
    /// `base` plus a dynamic multiple of each stride: one dynamic index a nested array level.
    Strided { base: i64, strides: Strides },
}

/// The member a load through `ptr` reads ([`Located`]) in each argument buffer it may read
/// ([`within`]). The member is known when every offset the load may read lies in it, in the one
/// element they reach of an array of argument buffers, when the offset is a dynamic index over each
/// of some arrays the member lies in (`strided_member`), or when the offsets span a run of adjacent
/// single-handle members of one access that the load's alignment keeps it at the start of
/// (`member_run`). `None` where some argument buffer's is not known.
fn located<'e>(
    e: &'e Entry,
    mp: &MemoryPlan,
    body: &Body,
    ptr: Value,
    align: u64,
    m: &mut Meter,
) -> Result<Option<Vec<Located<'e>>>, Error> {
    Ok(within(e, mp, body, ptr, m)?.and_then(|all| {
        (all.into_iter())
            .map(|w| located_in(e, mp, w, align))
            .collect()
    }))
}

/// The member a load at `within`'s offsets reads in its one argument buffer, as for [`located`].
fn located_in<'e>(
    e: &'e Entry,
    mp: &MemoryPlan,
    within: Within,
    align: u64,
) -> Option<Located<'e>> {
    let Within {
        param,
        layout,
        element,
        offsets,
    } = within;
    let member = match offsets {
        Offsets::Span { lo, hi } => {
            // Offsets in one element of an array of argument buffers name the member at the same
            // place of the first, as a run-time element index does (`strided_member`).
            let (lo, hi) = match element.map(i64::from) {
                Some(size) if size > 0 && lo.div_euclid(size) == hi.div_euclid(size) => {
                    (lo.rem_euclid(size), hi.rem_euclid(size))
                }
                _ => (lo, hi),
            };
            let (lo, hi) = (u64::try_from(lo).ok()?, u64::try_from(hi).ok()?);
            let first = mp.abi.member_place_at(&e.structs, layout, lo)?;
            let last = mp.abi.member_place_at(&e.structs, layout, hi)?;
            if first.0 != last.0 {
                return Some(Located {
                    param,
                    member: first.0,
                    last: member_run(&e.structs, (first, last), (lo, hi), align)?,
                    mem: first.1,
                });
            }
            first
        }
        Offsets::Strided { base, strides } => {
            strided_member((&mp.abi, &e.structs), layout, element, base, strides)?
        }
    };
    Some(Located {
        param,
        member: member.0,
        last: member.0 .1,
        mem: member.1,
    })
}

/// Where buffer pointer `ptr` points ([`Within`]), one per argument buffer it may point into:
/// - into the argument buffers entry parameters bind ([`bound`]);
/// - or into a **nested argument buffer**: `ptr` is the address loaded from an argument-buffer
///   member whose role is itself an argument buffer with a layout (`constant Sub *sub [[id(n)]]`,
///   its struct's `air.struct_type_info`), displaced by `getelementptr`s and pointer casts;
/// - or into any of several of both, where a `select` or `phi` merges their addresses (a reference
///   to an element of one table or of another, a walk along a list): a load reads the one the
///   pointer holds, whose member [`Located`] is found in each.
///
/// The member a nested address is loaded from is found in its own argument buffer by the same
/// steps ([`ends`]), through at most `LAYOUT_NESTING` such loads. A list's next element is loaded
/// from the element before it, so the argument buffers each load's address may point into are the
/// least set that holds what every member it may read points to: it grows by argument buffers the
/// metadata declares alone. An address loaded from thread memory is any that may have been put where
/// the load reads: one stored there, or one an argument buffer holds that a copy brought
/// ([`kept::sources`]). A pointer that comes any other way (from memory that no such member
/// describes) has no known member: `None`.
///
/// Where the run-time indices of an address in a nested argument buffer, read one way ([`Read`]),
/// name no member of it, they are read the next way: the addresses of two members of one,
/// `c ? sub->a[1] : sub->b`, are its own address and one of two distances. Where no way does, the
/// pointer points where the first says.
fn within(
    e: &Entry,
    mp: &MemoryPlan,
    body: &Body,
    ptr: Value,
    m: &mut Meter,
) -> Result<Option<Vec<Within>>, Error> {
    let mut reads = BTreeMap::new();
    let mut given = None;
    loop {
        let (all, unnamed) = match within_read(e, mp, body, ptr, &reads, m)? {
            Pointed::Within(all) => {
                let named = |at: &Within| located_in(e, mp, *at, HANDLE_BYTES.into()).is_some();
                if all.iter().all(named) {
                    return Ok(Some(all));
                }
                (Some(all), Some(None))
            }
            Pointed::Unnamed(of) => (None, Some(Some(of))),
            Pointed::Unknown => (None, None),
        };
        let first = given.unwrap_or(all);
        let next = unnamed.and_then(|of| {
            let read = reads.get(&of).copied().unwrap_or(Read::Index).next()?;
            reads.insert(of, read);
            Some(())
        });
        if next.is_none() {
            return Ok(first);
        }
        given = Some(first);
    }
}

/// What [`within_read`] finds.
enum Pointed {
    /// Where the pointer points.
    Within(Vec<Within>),
    /// The address this load reads is of a nested argument buffer whose offsets name no member.
    Unnamed(InstId),
    /// Nothing names where it points.
    Unknown,
}

/// [`within`], with the run-time indices of each address read the way `reads` says, or a later one:
/// of the pointer that each load of an address goes through, and, under `None`, of `ptr`.
fn within_read(
    e: &Entry,
    mp: &MemoryPlan,
    body: &Body,
    ptr: Value,
    reads: &BTreeMap<Option<InstId>, Read>,
    m: &mut Meter,
) -> Result<Pointed, Error> {
    use crate::air::abi::{IndirectArg, MemberKind};
    let read = |of| reads.get(&of).copied().unwrap_or(Read::Index);
    let Some(first) = ends(e, mp, body, ptr, read(None), m)? else {
        return Ok(Pointed::Unknown);
    };
    // Each load of an address the pointer may come from, and what may have put it where it reads.
    let mut loads: BTreeMap<InstId, Vec<Given>> = BTreeMap::new();
    let mut pending: Vec<InstId> = first.iter().filter_map(End::load).collect();
    while let Some(id) = pending.pop() {
        if loads.contains_key(&id) {
            continue;
        }
        let load = body.insts.get(id);
        let Some((ptr, align)) = load.and_then(|load| member_load(e, mp, body, load)) else {
            return Ok(Pointed::Unknown);
        };
        if loads.len() as u64 >= crate::budget::LAYOUT_NESTING {
            return Ok(Pointed::Unknown);
        }
        let read = read(Some(id));
        let mut from = Vec::new();
        if matches!(mp.repr(ptr), Some(Repr::PrivPtr(_))) {
            let Some(sources) = kept::sources(e, body, mp, ptr, m)? else {
                return Ok(Pointed::Unknown);
            };
            for source in sources {
                let (v, member) = match source {
                    kept::Source::Address(v) => (v, None),
                    kept::Source::Copied(v, past) => (v, Some((past, HANDLE_BYTES.into()))),
                };
                let Some(at) = ends(e, mp, body, v, read, m)? else {
                    return Ok(Pointed::Unknown);
                };
                from.push(Given { at, member });
            }
        } else {
            let Some(at) = ends(e, mp, body, ptr, read, m)? else {
                return Ok(Pointed::Unknown);
            };
            from.push(Given {
                at,
                member: Some((0, align)),
            });
        }
        pending.extend(
            from.iter()
                .flat_map(|from| from.at.iter().filter_map(End::load)),
        );
        loads.insert(id, from);
    }
    let mut held: BTreeMap<InstId, BTreeSet<Pointee>> = BTreeMap::new();
    loop {
        let mut grew = false;
        for (load, from) in &loads {
            let mut all = held.get(load).cloned().unwrap_or_default();
            let had = all.len();
            let from = from.iter().flat_map(|from| {
                (places(&from.at, &held).into_iter()).map(|place| (place, from.member))
            });
            for (place, member) in from {
                m.tick(1)?;
                let pointee = match member {
                    None => place.pointee(),
                    Some((past, align)) => {
                        let Some(place) = place.ahead(past) else {
                            return Ok(Pointed::Unknown);
                        };
                        let Some(outer) = located_in(e, mp, place, align) else {
                            return Ok(Pointed::Unnamed(*load));
                        };
                        match &outer.mem.kind {
                            MemberKind::Indirect(IndirectArg {
                                role: ParamRole::ArgumentBuffer(arg),
                                ty,
                                ..
                            }) if outer.last == outer.member.1 => {
                                (arg.layout).map(|layout| (outer.param, layout, ty.size, 0))
                            }
                            _ => None,
                        }
                    }
                };
                let Some(pointee) = pointee else {
                    return Ok(Pointed::Unknown);
                };
                all.insert(pointee);
                if all.len() > NESTED_ADDRESS_STEPS {
                    return Ok(Pointed::Unknown);
                }
            }
            grew |= all.len() > had;
            held.insert(*load, all);
        }
        if !grew {
            break;
        }
    }
    let all = places(&first, &held);
    // Null roots alone: provenance makes such a load the null load first.
    Ok(match all.is_empty() {
        true => Pointed::Unknown,
        false => Pointed::Within(all),
    })
}

/// An argument buffer an address loaded from memory points to: the outermost argument buffer's
/// parameter, its layout, its size, and how far past its start the address is.
type Pointee = (u32, crate::air::abi::StructRef, Option<u32>, i64);

/// What may have put an address where a load reads it.
struct Given {
    /// Where the pointer of it may come from.
    at: Vec<End>,
    /// For an address an argument buffer holds, how many bytes past there it lies and how the read
    /// of it is aligned; `None` for the pointer itself, which thread memory keeps.
    member: Option<(i64, u64)>,
}

/// One place a buffer pointer may come from.
enum End {
    /// An argument buffer an entry parameter binds, at these offsets.
    Bound(Within),
    /// The address this load read, displaced by these offsets.
    Loaded(InstId, Offsets),
}

impl End {
    /// The load that read the address, for an address loaded from memory.
    fn load(&self) -> Option<InstId> {
        match self {
            End::Bound(_) => None,
            End::Loaded(id, _) => Some(*id),
        }
    }
}

/// Where the pointers of `ends` point, given the argument buffers `held` each load's address points
/// to.
fn places(ends: &[End], held: &BTreeMap<InstId, BTreeSet<Pointee>>) -> Vec<Within> {
    let mut all = Vec::with_capacity(ends.len());
    for end in ends {
        match end {
            End::Bound(at) => all.push(*at),
            End::Loaded(load, offsets) => {
                all.extend(held.get(load).into_iter().flatten().filter_map(
                    |&(param, layout, element, base)| {
                        Within {
                            param,
                            layout,
                            element,
                            offsets: *offsets,
                        }
                        .ahead(base)
                    },
                ))
            }
        }
    }
    all
}

/// Where buffer pointer `ptr` may come from: [`bound`] when its roots are the argument buffers
/// entry parameters bind and the offsets the memory plan knows name one member of each, else each
/// end of its definitions ([`merged_ends`]). A `select` or `phi` of the addresses of two members of
/// one argument buffer (`c ? scene.items[i].map : scene.more[j]`) is such a pointer: the plan joins
/// the offsets of its sides, where each side's own name its member. Its run-time indices are read each
/// of three ways in turn ([`Read`]), from `read` on, until every end in an argument buffer an entry
/// parameter binds names a member. `None` where none does.
fn ends(
    e: &Entry,
    mp: &MemoryPlan,
    body: &Body,
    ptr: Value,
    read: Read,
    m: &mut Meter,
) -> Result<Option<Vec<End>>, Error> {
    let Some(Repr::BufPtr { roots, .. }) = mp.repr(ptr) else {
        return Ok(None);
    };
    let roots = mp.roots(roots);
    // `all`, each of which names a member, and whether each names one alone and no run of them.
    let named = |all: Vec<End>| -> Option<(Vec<End>, bool)> {
        let mut one = true;
        for end in &all {
            if let End::Bound(at) = end {
                let at = located_in(e, mp, *at, HANDLE_BYTES.into())?;
                one &= at.last == at.member.1;
            }
        }
        Some((all, one))
    };
    let bound = match roots.contains(&Root::Dynamic) {
        true => None,
        false => bound(e, mp, ptr, roots),
    };
    let run = match bound.and_then(|all| named(all.into_iter().map(End::Bound).collect())) {
        Some((all, true)) => return Ok(Some(all)),
        // The members between two others too, which may hold other textures than theirs.
        Some((all, false)) => Some(all),
        None => None,
    };
    for read in std::iter::successors(Some(read), |read| read.next()) {
        let ends = merged_ends(e, mp, body, ptr, read, m)?;
        match ends.filter(|ends| !ends.is_empty()).and_then(named) {
            Some((ends, one)) if one || run.is_none() => return Ok(Some(ends)),
            _ => {}
        }
    }
    Ok(run)
}

/// Where a buffer pointer of roots `roots` points, in the argument buffers entry parameters bind
/// (static roots: each a parameter, or an element of its buffer table; a merge of present argument
/// buffers' members has one per parameter), with or without the null root beside them (a select of
/// a gated-off argument buffer's member's address and a present one's), at the offsets the memory
/// plan knows. A load reads the candidate the pointer holds, as every access through static
/// candidate slots does. A load through the null root beside a single candidate reads that slot at
/// the null pointer's offset, as every access through one candidate slot and the null root does
/// (`lower::access::emit`): Metal leaves that dereference undefined, and containment keeps it
/// inside the slot.
///
/// A parameter whose address the function merges elsewhere with one loaded from memory is a device
/// address in every pointer (`Repr::BufPtr`'s `wide`): the members are the same.
fn bound(e: &Entry, mp: &MemoryPlan, ptr: Value, roots: &[Root]) -> Option<Vec<Within>> {
    let offsets = match (mp.offset(ptr), mp.strided(ptr)) {
        (Some(OffsetRange::Span { lo, hi }), _) => Offsets::Span { lo, hi },
        (_, Some((base, strides))) => Offsets::Strided { base, strides },
        _ => return None,
    };
    let mut candidates = Vec::with_capacity(roots.len());
    for root in roots {
        match root {
            Root::Null => {}
            Root::Param(param) | Root::BufferElement { param, .. } => {
                candidates.push(bound_at(e, mp, *param, offsets)?);
            }
            _ => return None,
        }
    }
    Some(candidates)
}

/// `offsets` in the argument buffer parameter `param` binds.
fn bound_at(e: &Entry, mp: &MemoryPlan, param: u32, offsets: Offsets) -> Option<Within> {
    let binding = mp.abi.binding(e, param);
    let Some(ParamRole::ArgumentBuffer(arg)) = binding.map(|b| &b.role) else {
        return None;
    };
    Some(Within {
        param,
        layout: arg.layout?,
        // The size of one argument buffer the parameter points to (`air.arg_type_size`).
        element: binding.and_then(|b| b.ty.size),
        offsets,
    })
}

/// How [`merged_ends`] reads a run-time index.
#[derive(Clone, Copy, Debug)]
enum Read {
    /// As an index over what its type path names, from the first.
    Index,
    /// As each value it may have, where those are few.
    Values,
    /// As a constant and multiples of a stride.
    Strides,
}

impl Read {
    /// The way tried after this one.
    fn next(self) -> Option<Read> {
        match self {
            Read::Index => Some(Read::Values),
            Read::Values => Some(Read::Strides),
            Read::Strides => None,
        }
    }
}

/// Where a `getelementptr` of `indices` points past its constant displacement, as `read` says: each a
/// distance from there and the strides of the multiples past that. The compiler scales the index of
/// `array[(k & 1) + 1]` itself, folds an array's place in its structure into it, and makes `k % 3` a
/// difference of two indices, so an index's own definition may say more than what it steps over
/// does. An index over an array of one element is 0. `None` for an index that is not read so.
fn index_ways(
    e: &Entry,
    layouts: &TypeLayouts,
    (src_ty, indices): (TypeId, &[Value]),
    read: Read,
) -> Option<Vec<(i64, Vec<u64>)>> {
    use super::provenance::{index_stride, index_values};
    use crate::air::ir::gep::Step;
    let mut run = Vec::new();
    for step in e.module.gep_steps(layouts, src_ty, indices) {
        if let Step::Elements {
            index,
            konst: None,
            elem,
            over,
        } = step?
        {
            let size = layouts.alloc_size(elem)?;
            if size > 0 && over.count() != Some(1) {
                run.push((index, size));
            }
        }
    }
    let scaled = |k: i64, size: u64| k.checked_mul(i64::try_from(size).ok()?);
    match (read, &run[..]) {
        (Read::Index, _) | (_, []) => Some(vec![(0, run.iter().map(|(_, size)| *size).collect())]),
        (Read::Values, [(index, size)]) => {
            let at = |k: i64| Some((scaled(k, *size)?, Vec::new()));
            index_values(e, *index)?.into_iter().map(at).collect()
        }
        (Read::Values, _) => None,
        (Read::Strides, _) => {
            let (mut past, mut strides) = (0i64, Vec::new());
            for (index, size) in run {
                let (k, stride) = index_stride(e, index);
                past = past.checked_add(scaled(k, size)?)?;
                strides.push(stride.checked_mul(size)?);
            }
            Some(vec![(past, strides)])
        }
    }
}

/// The most definitions [`merged_ends`] and [`plain_offsets`] follow back from a pointer.
const NESTED_ADDRESS_STEPS: usize = 64;

/// A definition [`merged_ends`] is to visit.
struct Step {
    at: Value,
    /// The pointer's constant displacement from `at`'s address.
    konst: i64,
    /// The strides of the pointer's dynamic displacements from it.
    strides: Option<Strides>,
    /// Each `phi` between the pointer and `at`, with the constant displacement from it.
    through: Vec<(InstId, i64)>,
}

/// Every place the address `ptr` holds may come from: an entry parameter's argument buffer or an
/// address loaded from memory, through `getelementptr`s (constant indices and dynamic ones),
/// pointer casts, `freeze`, `select`s, `phi`s and `extractvalue`s (each pointer inserted along the
/// member's path, as provenance resolves the extraction, `provenance::resolve_member`). The null
/// pointer is no place. A `phi` a loop moves by a constant (a pointer stepped along an array)
/// displaces the pointer by a multiple of that step, a stride of every end. `None` for any other
/// definition, more than [`MAX_DYNAMIC`](super::alloca::MAX_DYNAMIC) strides, or past
/// [`NESTED_ADDRESS_STEPS`] definitions. Metered: one work unit per definition, and an extraction's
/// walk's own.
fn merged_ends(
    e: &Entry,
    mp: &MemoryPlan,
    body: &Body,
    ptr: Value,
    read: Read,
    m: &mut Meter,
) -> Result<Option<Vec<End>>, Error> {
    use crate::air::ir::{CastOp, Const};
    /// An address a pointer may come from, before the loops' strides are known.
    enum From {
        Param(u32),
        Load(InstId),
    }
    let mut found: Vec<(From, i64, Option<Strides>)> = Vec::new();
    let mut steps: Option<Strides> = None;
    let mut seen: Vec<(Value, i64, Option<Strides>)> = Vec::new();
    let mut pending = vec![Step {
        at: ptr,
        konst: 0,
        strides: None,
        through: Vec::new(),
    }];
    while let Some(Step {
        at,
        konst,
        strides,
        mut through,
    }) = pending.pop()
    {
        m.tick(1)?;
        if let Value::Inst(id) = at {
            if let Some((_, first)) = through.iter().find(|(phi, _)| *phi == id) {
                let Some(step) = konst.checked_sub(*first) else {
                    return Ok(None);
                };
                if step != 0 {
                    let Some(with) = joined(steps, Strides::one(step.unsigned_abs())) else {
                        return Ok(None);
                    };
                    steps = Some(with);
                    continue;
                }
            }
        }
        if seen.contains(&(at, konst, strides)) {
            continue;
        }
        if seen.len() >= NESTED_ADDRESS_STEPS {
            return Ok(None);
        }
        seen.push((at, konst, strides));
        let id = match at {
            Value::Arg(_) => {
                let Some(Repr::BufPtr { roots, .. }) = mp.repr(at) else {
                    return Ok(None);
                };
                let [Root::Param(param)] = mp.roots(roots) else {
                    return Ok(None);
                };
                found.push((From::Param(*param), konst, strides));
                continue;
            }
            Value::Const(c) => match e.module.consts().get(c).map(|k| &k.value) {
                Some(Const::Null | Const::Undef | Const::Poison) => continue,
                _ => return Ok(None),
            },
            Value::Inst(id) => id,
        };
        let Some(inst) = body.insts.get(id) else {
            return Ok(None);
        };
        let mut to = |at: Value, konst: i64, strides: Option<Strides>, through| {
            pending.push(Step {
                at,
                konst,
                strides,
                through,
            });
        };
        match &inst.kind {
            InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            } => {
                let Ok((Some(delta), _)) =
                    super::provenance::gep_displacement(e, &mp.layouts, *src_ty, indices)
                else {
                    return Ok(None);
                };
                let read = index_ways(e, &mp.layouts, (*src_ty, indices), read);
                let Some(ways) = read else {
                    return Ok(None);
                };
                for (past, more) in ways {
                    let konst = (konst.checked_add(delta)).and_then(|k| k.checked_add(past));
                    let more = more
                        .into_iter()
                        .chain(strides.iter().flat_map(|s| s.iter()));
                    let (Some(konst), Some(strides)) = (konst, Strides::of(more)) else {
                        return Ok(None);
                    };
                    to(*base, konst, strides, through.clone());
                }
            }
            InstKind::Cast {
                op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                v,
            }
            | InstKind::Freeze(v) => to(*v, konst, strides, through),
            InstKind::Select { t, f, .. } => {
                to(*t, konst, strides, through.clone());
                to(*f, konst, strides, through);
            }
            InstKind::Phi { incoming, .. } => {
                through.push((id, konst));
                for (v, _) in incoming {
                    to(*v, konst, strides, through.clone());
                }
            }
            InstKind::ExtractValue { agg, indices } => {
                let x = super::provenance::resolve_member(e, body, *agg, indices, m)?;
                if x.dynamic || !x.intersections.is_empty() {
                    return Ok(None);
                }
                for v in &x.sources {
                    to(*v, konst, strides, through.clone());
                }
            }
            InstKind::Load { atomic: None, .. } => {
                found.push((From::Load(id), konst, strides));
            }
            // An address read as an integer: the copy of a member that holds one address alone.
            InstKind::Cast {
                op: CastOp::IntToPtr,
                ..
            } if member_load(e, mp, body, inst).is_some() => {
                found.push((From::Load(id), konst, strides));
            }
            _ => return Ok(None),
        }
    }
    let mut ends = Vec::with_capacity(found.len());
    for (from, konst, strides) in found {
        let offsets = match (strides, steps) {
            (None, None) => Offsets::Span {
                lo: konst,
                hi: konst,
            },
            (strides, steps) => {
                let Some(strides) = joined(strides, steps) else {
                    return Ok(None);
                };
                Offsets::Strided {
                    base: konst,
                    strides,
                }
            }
        };
        ends.push(match from {
            From::Load(id) => End::Loaded(id, offsets),
            From::Param(param) => match bound_at(e, mp, param, offsets) {
                Some(at) => End::Bound(at),
                None => return Ok(None),
            },
        });
    }
    Ok(Some(ends))
}

/// The strides of both, or `None` when neither has one or they are more than
/// [`MAX_DYNAMIC`](super::alloca::MAX_DYNAMIC).
fn joined(a: Option<Strides>, b: Option<Strides>) -> Option<Strides> {
    match (a, b) {
        (Some(a), Some(b)) => a.union(b),
        (a, b) => a.or(b),
    }
}

/// The heap array access of a texture declared `access`.
fn image_access(access: AbiAccess) -> ImageAccess {
    match access {
        AbiAccess::Sample | AbiAccess::Read => ImageAccess::Sampled,
        AbiAccess::Write | AbiAccess::ReadWrite => ImageAccess::Storage,
    }
}

/// What argument-buffer member `m` holds, if it is a texture or a sampler handle.
fn handle_of(m: &crate::air::abi::Member) -> Option<MemberHandle> {
    match m.handle()? {
        AbiHandle::Texture(access) => Some(MemberHandle::Texture(image_access(access))),
        AbiHandle::Sampler => Some(MemberHandle::Sampler),
        _ => None,
    }
}

/// The index of the last member of the run a load reads whose offsets span `lo..=hi` from member
/// `first` to member `last` (the frontend's load through a `select` of two members' addresses):
/// `first`, `last`, and every member between them in their one layout are single handles (no array)
/// of one kind and access, each starting where the one before it ends, and the load's alignment
/// `align` is a multiple of their size, which `lo` (the run's start) is too, so every offset the
/// load can have starts one of them. Any of them is the handle a load at that offset reads, all of
/// one access, so the load is that access's heap handle. `None` for any other span.
fn member_run(
    structs: &[crate::air::abi::StructInfo],
    (first, last): (
        ((usize, usize), &crate::air::abi::Member),
        ((usize, usize), &crate::air::abi::Member),
    ),
    (lo, hi): (u64, u64),
    align: u64,
) -> Option<usize> {
    let ((layout, i), (other, j)) = (first.0, last.0);
    if layout != other || j <= i {
        return None;
    }
    let members = &structs.get(layout)?.members;
    let size = u64::from(first.1.size);
    let kind = handle_of(first.1)?;
    if size == 0 || !align.is_multiple_of(size) || !lo.is_multiple_of(size) {
        return None;
    }
    let mut end = u64::from(first.1.offset);
    for m in members.get(i..=j)? {
        let single = m.array_len == 0 && u64::from(m.size) == size;
        if !single || handle_of(m) != Some(kind) || u64::from(m.offset) != end {
            return None;
        }
        end += size;
    }
    // `hi` is the run's last member's start, as `lo` is its first's.
    (hi - lo == u64::from(last.1.offset) - u64::from(first.1.offset)).then_some(j)
}

/// The argument-buffer member a load at `base` plus a dynamic multiple of each of `strides` reads,
/// in layout `layout` of argument buffers `element` bytes apart: the member at `base` (reduced into
/// the first argument buffer of an array of them), provided each index walks an array that holds
/// it, whose element is the index's stride: the array of argument buffers, or a member array on the
/// path to it (a nested struct array included). Every in-bounds element of those arrays holds the
/// member at the same place, and an index outside its array is undefined in Metal (MSL's arrays
/// follow C++'s), so the member is the one every defined load reads; an undefined one still reads a
/// resource id through the argument buffer's own contained slot and finds a valid element or the
/// neutral one. `None` when an index walks no such array or `base` names no member, a negative one
/// among them unless the array of argument buffers is all that is walked: the element before a
/// member array's first is another member's place. The member comes with its place in `structs`
/// (`member_place_at`).
fn strided_member<'s>(
    (abi, structs): (&AbiIndex, &'s [crate::air::abi::StructInfo]),
    layout: crate::air::abi::StructRef,
    element: Option<u32>,
    base: i64,
    strides: Strides,
) -> Option<((usize, usize), &'s crate::air::abi::Member)> {
    use crate::air::abi::MemberKind;
    // The strides no array on the path walked yet.
    let mut left: Vec<u64> = strides.iter().collect();
    let element = element.filter(|size| *size > 0);
    left.retain(|s| element.is_none_or(|size| s % u64::from(size) != 0));
    if base < 0 && !left.is_empty() {
        return None;
    }
    let off = element.map_or(base, |size| base.rem_euclid(i64::from(size)));
    let mut off = u64::try_from(off).ok()?;
    let mut s = layout;
    for _ in 0..crate::budget::LAYOUT_NESTING {
        let info = structs.get(s.0 as usize)?;
        let index = abi.member_index(s, off)?;
        let mem = info.members.get(index)?;
        // A member array, or one `array<T, N>` member of `N` handles, whose elements an index may
        // walk, each or every few (`maps[2 * i]`).
        let element = u64::from(member_element_size(mem));
        let bytes = u64::from(mem.size) * u64::from(mem.array_len.max(1));
        if element > 0 && (mem.array_len >= 1 || element != u64::from(mem.size)) {
            left.retain(|s| *s != element && (s % element != 0 || *s >= bytes));
        }
        let within = off - u64::from(mem.offset);
        let within = if mem.size > 0 {
            within % u64::from(mem.size)
        } else {
            within
        };
        match (mem.layout, &mem.kind) {
            (Some(inner), MemberKind::Plain | MemberKind::IndirectStruct { .. }) => {
                s = inner;
                off = within;
            }
            _ => {
                return (element > 0 && within.is_multiple_of(element) && left.is_empty())
                    .then_some(((s.0 as usize, index), mem))
            }
        }
    }
    None
}

/// The fewest texture slots a handle chooses among that a sample or gather reads as one set-1
/// element; below it, the operation is a switch over the slots.
pub const CHOSEN_SLOTS: usize = 8;

/// Whether the texture handle `v` is one and the same in the invocations that run beside each
/// other: a fragment function's of one quad, another function's of one workgroup.
pub type Alike<'a> = dyn FnMut(Value, &mut Meter) -> Result<bool, Error> + 'a;

/// Whether operation `op` on the texture handle `tex`, of the candidates `cands`, reads one set-1
/// element. The switch's cost grows with the slots and the element's does not, but an element that
/// differs between the invocations of a quad costs a device that reads its descriptor for one
/// invocation after another more than the switch does, and takes the coordinate's derivatives with
/// it.
///
/// A level query reads the element of any choice. Its other form asks every slot's level ahead of a
/// switch that takes one, and a compiler may move a query into the arm that takes it, where the
/// pixels of a quad that chose otherwise no longer give it their coordinates: a GeForce RTX 2080
/// answers level 0 for 2 there. The element's query needs quad operations (`quads`) where the
/// pixels of a quad may choose otherwise; without them few slots keep the switch.
pub fn chosen_by_element(
    op: &crate::air::intrinsics::TexOp,
    (tex, cands): (Value, &[Candidate]),
    quads: bool,
    alike: &mut Alike<'_>,
    m: &mut Meter,
) -> Result<bool, Error> {
    use crate::air::intrinsics::TexOp;
    let slots = (cands.iter()).filter(|c| matches!(c, Candidate::Texture(_)));
    let slots = slots.count();
    let many = slots >= CHOSEN_SLOTS;
    Ok(match op {
        TexOp::CalculateLod { .. } => many || (slots > 1 && (quads || alike(tex, m)?)),
        _ => many && alike(tex, m)?,
    })
}

/// The heap texture handles of a function, grouped by what `phi`, `select`, `freeze`, and casts
/// merge, and by the argument-buffer member their loads read: every handle of a group reaches one
/// heap array, whose class the texture family derives from all of the group's uses (as one
/// `[[texture(n)]]` slot's declaration comes from all of its uses). Loads of one member (or of
/// elements of one member array) name textures of its one declared type, so a read or write of the
/// member anywhere in the function types every handle loaded from it (the declared type itself is
/// only the MSL type name, which never decides anything). Each group has the access of the
/// argument-buffer members its loads read. Loads of the bytes at one offset of a plain buffer (a
/// buffer argument that binds no argument buffer, [`LoadKey::Bytes`]) join one group as loads of
/// one member do; such a group's access is the one the texture operations on its handles state
/// (the access-qualifier immediate of each operation that carries one): a storage image where
/// one states `write` or `read_write`, a sampled one otherwise, and `write` alone where every
/// stated access is `write`.
///
/// A handle loaded from thread memory is its own group, whose operations state the access: at an
/// index only the run knows, the load may read the places of several members. What is stored where
/// it may read says the access where they do not ([`held::Held`]), and a slot's texture stored
/// there is one the group's handles may hold.
///
/// A handle of static candidates that a sample, gather or level query reads as one element
/// ([`chosen_by_element`]) is a group of its own: those operations reach the texture its handle
/// index names by that slot's resource ID (`access::handle::plan_chosen`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeapGroups {
    /// The group of each instruction defining a heap texture handle, or a chosen static one.
    group: BTreeMap<InstId, u32>,
    /// Each group's heap array access, and whether some member of it is declared `write` alone.
    access: Vec<(ImageAccess, bool)>,
    /// The groups of [`HeapGroups::either`], and whether the operations of each state both accesses.
    either: BTreeMap<u32, bool>,
    /// The groups whose loads read no member the metadata describes, so that each operation that
    /// states an access states its own ([`HeapGroups::access_of`]).
    stated: BTreeSet<u32>,
    /// The texture slots each group's merges take beside its heap handles, as `(group, slot)`.
    slots: BTreeSet<(u32, u32)>,
    /// The texture slots whose textures thread memory held as data may give each group's loads, as
    /// `(group, slot)`.
    held: BTreeSet<(u32, u32)>,
    /// The groups whose handles are held alike, as their resource IDs or not, by a number they
    /// share: those one slot group of thread memory that forwards handles is stored from and loaded
    /// into.
    kept: Vec<u32>,
    /// The stores of textures into thread memory held as data whose bytes something may read.
    placed: BTreeSet<InstId>,
    /// Those whose bytes nothing reads.
    unread: BTreeSet<InstId>,
}

impl HeapGroups {
    /// Whether store `at` puts a texture's handle in thread memory held as data, where something may
    /// read it: a load of a handle, there or where a copy moves it, whose group then holds the
    /// texture; or a load or a copy of the bytes.
    pub fn placed(&self, at: InstId) -> bool {
        self.placed.contains(&at)
    }

    /// Whether store `at` puts one there that nothing reads.
    pub fn unread(&self, at: InstId) -> bool {
        self.unread.contains(&at)
    }

    /// The texture slots whose textures merges give handles of `group`.
    pub fn slots(&self, group: u32) -> impl Iterator<Item = u32> + '_ {
        (self.slots.range((group, 0)..=(group, u32::MAX))).map(|(_, slot)| *slot)
    }

    /// Each `(group, slot)` for which thread memory held as data may give the group's loads the
    /// slot's texture: it is stored at a place they may read, which may be another member's.
    pub fn held(&self) -> &BTreeSet<(u32, u32)> {
        &self.held
    }

    /// Every texture slot some group's handles may hold.
    pub fn every_slot(&self) -> BTreeSet<u32> {
        (self.slots.iter().chain(&self.held))
            .map(|(_, slot)| *slot)
            .collect()
    }

    /// Group the heap texture handles of `body`. A load (or the integer round trip of one,
    /// `member_load`) from threadgroup memory, a merge of a heap handle with anything but heap and
    /// null handles and, in a `phi` or `select`, slots' textures (an `extractvalue` merges the values
    /// inserted along its member's path, `provenance::resolve_member`), an `extractvalue` whose
    /// member a load of an aggregate may supply, another instruction defining a heap handle, and a
    /// group whose members are of two accesses, `MixedAccess`, are refused; so is a group of handles
    /// no metadata describes that an operation reaches whose declaration states no access (an
    /// emitter before AIR 2.0), `UnstatedAccess`. A member whose handle an operation takes as another
    /// access than it is declared counts as described by none.
    ///
    /// Metered: one work unit per instruction of the body, per heap handle, per value a handle
    /// merges, per step of an `extractvalue`'s walk along its member's path (whose visited set ends
    /// a cycle of `phi`s), per step of every find of the union-find ([`UnionFind`]), and, where some
    /// handle is loaded from thread memory held as data, per such load for each store of a slot's
    /// texture; the working
    /// tables are charged to the ledger and returned, and the groups, which the plan keeps, stay
    /// charged. `quads` and `alike` are [`chosen_by_element`]'s.
    pub fn analyze(
        e: &Entry,
        body: &Body,
        mp: &MemoryPlan,
        quads: bool,
        alike: &mut Alike<'_>,
        m: &mut Meter,
    ) -> Result<HeapGroups, Error> {
        let mut work = Working::default();
        let groups = work.group(e, body, mp, (quads, alike), m);
        m.release(work.charged.saturating_add(work.uf.charged()));
        groups
    }

    /// The group of the heap handle instruction `at` defines.
    pub fn group(&self, at: InstId) -> Option<u32> {
        self.group.get(&at).copied()
    }

    /// The number the groups held as group `g`'s handles are share.
    pub fn kept(&self, g: u32) -> Option<u32> {
        self.kept.get(g as usize).copied()
    }

    /// The heap handles of the groups that share number `kept`, each with its group.
    pub fn members(&self, kept: u32) -> impl Iterator<Item = (InstId, u32)> + '_ {
        (self.group.iter())
            .filter(move |(_, group)| self.kept(**group) == Some(kept))
            .map(|(id, group)| (*id, *group))
    }

    /// The heap array access of the texture whose resource ID load `at` of `body` reads: as a
    /// handle, or as an integer an `inttoptr` makes one of ([`member_load`]).
    pub fn loaded(&self, body: &Body, at: InstId) -> Option<ImageAccess> {
        let made = |id: InstId| {
            matches!(
                body.insts.get(id).map(|inst| &inst.kind),
                Some(InstKind::Cast {
                    op: crate::air::ir::CastOp::IntToPtr,
                    v: Value::Inst(l),
                }) if *l == at
            )
        };
        let group = self.group(at).or_else(|| {
            (self.group.iter())
                .find(|(id, _)| made(**id))
                .map(|(_, group)| *group)
        })?;
        self.access(group)
    }

    /// The heap array access of group `g`.
    pub fn access(&self, g: u32) -> Option<ImageAccess> {
        self.access.get(g as usize).map(|(access, _)| *access)
    }

    /// Whether some member group `g` loads is declared `write` alone, so the texture it holds
    /// need not have been made for shader reads.
    pub fn write_only(&self, g: u32) -> bool {
        (self.access.get(g as usize)).is_some_and(|(_, write_only)| *write_only)
    }

    /// The heap array access of the texture operation `t` reaches through a handle of group `g`: the
    /// one it states, where no metadata describes the members the group's loads read; else the
    /// group's.
    pub fn access_of(&self, g: u32, t: &crate::air::intrinsics::Texture) -> Option<ImageAccess> {
        let stated = Stated::of(t);
        match self.stated.contains(&g) && stated != Stated::default() {
            true => stated.access().ok().flatten(),
            false => self.access(g),
        }
    }

    /// Whether the textures group `g` may hold are of either access as far as a query of one can
    /// tell: its loads read places no metadata describes, where one load may be of a texture that is
    /// written where the run finds that kind and of one that is queried where it finds another
    /// (Metal's compiler makes the two loads of one place one). A query states no access, and what
    /// it asks of is an element of the storage images' array or of the sampled ones' beside it, or of
    /// both.
    pub fn either(&self, g: u32) -> bool {
        self.either.contains_key(&g)
    }

    /// Whether the operations of group `g` state both accesses.
    pub fn both(&self, g: u32) -> bool {
        self.either.get(&g).is_some_and(|both| *both)
    }

    /// The number of groups.
    pub(crate) fn count(&self) -> u32 {
        u32::try_from(self.access.len()).unwrap_or(u32::MAX)
    }
}

/// What may read a texture stored in thread memory.
#[derive(Clone, Copy)]
enum Reader {
    /// A load, by its index.
    Load(u32),
    /// The loads of a slot group that forwards handles, by its number (`Working::cells`).
    Cell(u32),
}

/// A texture stored in thread memory: a heap handle, by its index, a slot's, or an argument
/// buffer's member copied there, by its declared access.
#[derive(Clone, Copy)]
enum Texture {
    Handle(u32),
    Slot(u32),
    Member { storage: bool, write_only: bool },
}

/// The loads of handles from thread memory, and how its bytes move.
struct Threads {
    /// Each load of memory held as data, with the places it may read.
    loads: Vec<(u32, Vec<Place>)>,
    /// Each load of a slot group, as `(slot group, load, places)`, where places are told apart
    /// element by element.
    cell_loads: Vec<(u32, u32, Vec<Place>)>,
    moves: Moves,
}

/// Whether eight bytes at one of `a` and at one of `b` may share one.
fn meet<'p>(
    a: impl IntoIterator<Item = &'p Place> + Clone,
    b: &[Place],
    m: &mut Meter,
) -> Result<bool, Error> {
    for b in b {
        for a in a.clone() {
            m.tick(1)?;
            if a.meets(8, *b, Some(8)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The working tables of [`HeapGroups::analyze`], charged to the ledger as they grow.
#[derive(Default)]
struct Working {
    /// The union-find index of each heap handle, in instruction order.
    index: BTreeMap<InstId, u32>,
    /// Those of `index` that are static handles a sampling chooses among slots by.
    chosen: BTreeSet<InstId>,
    uf: UnionFind,
    /// What the load of each handle and the operations on it say of its texture.
    seed: Vec<Seed>,
    /// The pairs of handles a merge or a load of one member joins.
    links: Vec<(u32, u32)>,
    /// The texture slots each merge takes, as `(merge, slot)`.
    sides: Vec<(u32, u32)>,
    /// The textures stored in thread memory, each with what may read it.
    held: Vec<(Reader, Texture)>,
    /// The number of each slot group of thread memory that forwards the handles stored there
    /// (`provenance::CellFacts::groups`) and that a handle is loaded from.
    cells: BTreeMap<InstId, u32>,
    /// The loads of handles from those, as `(slot group, load, address)`.
    cell_loads: Vec<(u32, u32, Value)>,
    /// The loads of handles from thread memory held as data, each with its address.
    thread_loads: Vec<(u32, Value)>,
    /// [`HeapGroups`]' two sets of the stores of textures into such memory.
    placed: BTreeSet<InstId>,
    unread: BTreeSet<InstId>,
    /// The first load of each place, which every later load of it joins.
    first_load: BTreeMap<LoadKey, u32>,
    /// Each group's number, by its representative.
    number: BTreeMap<u32, u32>,
    /// The ledger bytes the tables hold, besides the union-find's.
    charged: usize,
}

impl Working {
    fn charge(&mut self, bytes: usize, m: &mut Meter) -> Result<(), Error> {
        m.charge(bytes)?;
        self.charged = self.charged.saturating_add(bytes);
        Ok(())
    }

    /// What is known of handle `me`.
    fn seed_of(&mut self, me: u32) -> Result<&mut Seed, Error> {
        (self.seed.get_mut(me as usize)).ok_or_else(|| invariant("a heap handle without a seed"))
    }

    fn group(
        &mut self,
        e: &Entry,
        body: &Body,
        mp: &MemoryPlan,
        (quads, alike): (bool, &mut Alike<'_>),
        m: &mut Meter,
    ) -> Result<HeapGroups, Error> {
        for (id, _) in body.insts.iter() {
            m.tick(1)?;
            if heap_handle(mp, Value::Inst(id)) == Some(HandleClass::Texture) {
                self.enter(id, m)?;
            }
        }
        for (_, inst) in body.insts.iter() {
            m.tick(1)?;
            self.choose(e, mp, inst, (quads, alike), m)?;
        }
        // What each texture operation on a heap handle states of its access.
        for (_, inst) in body.insts.iter() {
            m.tick(1)?;
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            let crate::air::ir::Callee::Air {
                op: crate::air::intrinsics::AirIntrinsic::Texture(t),
                ..
            } = &call.callee
            else {
                continue;
            };
            let operand = (t.layout())
                .index(crate::air::intrinsics::TexRole::Texture)
                .and_then(|i| call.args.get(i));
            if let Some(Value::Inst(d)) = operand {
                if let Some(&me) = self.index.get(d) {
                    let seed = self.seed_of(me)?;
                    seed.stated = seed.stated.join(Stated::of(t));
                    seed.used |= t.op != crate::air::intrinsics::TexOp::IsNull;
                    seed.spelled = seed.spelled.join(Spelled {
                        shape: Some(t.image),
                        texel: t.texel.map(|x| (x.ty, x.sign)),
                        several: false,
                    });
                }
            }
        }
        let mut at = self.index.keys().next().copied();
        while let Some(id) = at {
            m.tick(1)?;
            let me = *self
                .index
                .get(&id)
                .ok_or_else(|| invariant("a heap handle without an index"))?;
            let inst = body
                .insts
                .get(id)
                .ok_or_else(|| invariant("a heap handle outside the body"))?;
            if self.chosen.contains(&id) {
                self.merge(e, mp, me, Value::Inst(id), m)?;
                at = self
                    .index
                    .range((std::ops::Bound::Excluded(id), std::ops::Bound::Unbounded))
                    .next()
                    .map(|(k, _)| *k);
                continue;
            }
            // A load of a member, or the integer round trip of one.
            match (member_load(e, mp, body, inst), &inst.kind) {
                (Some((ptr, align)), kind) => {
                    let member = loaded_member(e, mp, body, ptr, align, HandleClass::Texture, m)?;
                    let load = match kind {
                        InstKind::Cast {
                            v: Value::Inst(l), ..
                        } => *l,
                        _ => id,
                    };
                    let cell = mp.cells.group(load);
                    let thread = cell.is_some() || matches!(mp.repr(ptr), Some(Repr::PrivPtr(_)));
                    if let Some(cell) = cell {
                        let cell = self.cell(cell, m)?;
                        push_working(&mut self.cell_loads, (cell, me, ptr), &mut self.charged, m)?;
                    } else if thread {
                        push_working(&mut self.thread_loads, (me, ptr), &mut self.charged, m)?;
                    }
                    let seed = self.seed_of(me)?;
                    // Where no metadata describes the bytes, or the operations on what is loaded
                    // state another access than it declares, the operations' is the access.
                    let another = seed.stated != Stated::default()
                        && member
                            .access
                            .is_some_and(|a| seed.stated.access().is_ok_and(|s| s != Some(a)));
                    seed.access = member.access.filter(|_| !another);
                    seed.plain = seed.access.is_none();
                    seed.bare = seed.plain && !thread;
                    seed.write_only |= member.write_only;
                    // Joined with every place it may read (a member, or a run of them, in each
                    // argument buffer it may read; or each offset of a plain buffer).
                    for key in member.keys {
                        m.tick(1)?;
                        match self.first_load.get(&key) {
                            Some(&o) => {
                                push_working(&mut self.links, (me, o), &mut self.charged, m)?
                            }
                            None => {
                                self.charge(map_entry_bytes::<LoadKey, u32>(), m)?;
                                self.first_load.insert(key, me);
                            }
                        }
                    }
                }
                (None, InstKind::Phi { incoming, .. }) => {
                    for (v, _) in incoming.iter() {
                        self.merge(e, mp, me, *v, m)?;
                    }
                }
                (None, InstKind::Select { t, f, .. }) => {
                    self.merge(e, mp, me, *t, m)?;
                    self.merge(e, mp, me, *f, m)?;
                }
                (None, InstKind::Freeze(v) | InstKind::Cast { v, .. }) => {
                    self.link(e, mp, me, *v, m)?
                }
                // A handle read out of an aggregate is each value inserted along the member's
                // path (through insertions, extractions, `phi`s, `select`s and `freeze`s, as
                // provenance resolves the extraction): each joins it as a merge's operand does,
                // and an undefined or null member joins nothing. A member a load of an aggregate
                // or an intersection may supply is refused.
                (None, InstKind::ExtractValue { agg, indices }) => {
                    let x = super::provenance::resolve_member(e, body, *agg, indices, m)?;
                    if x.dynamic || !x.intersections.is_empty() {
                        return Err(refused(Abc::HandleDefinition));
                    }
                    for v in x.sources {
                        self.link(e, mp, me, v, m)?;
                    }
                }
                _ => return Err(refused(Abc::HandleDefinition)),
            }
            at = self
                .index
                .range((std::ops::Bound::Excluded(id), std::ops::Bound::Unbounded))
                .next()
                .map(|(k, _)| *k);
        }
        let mut k = 0;
        while let Some(&(a, b)) = self.links.get(k) {
            m.tick(1)?;
            self.uf.union(a, b, m)?;
            k += 1;
        }
        // Number the groups densely in the order of their first handle, and join their accesses.
        let mut joined: Vec<Seed> = Vec::new();
        let mut group = BTreeMap::new();
        let mut at = self.index.iter().next().map(|(k, v)| (*k, *v));
        while let Some((id, me)) = at {
            m.tick(1)?;
            let root = self.uf.find(me, m)?;
            let g = match self.number.get(&root) {
                Some(&g) => g,
                None => {
                    let g = u32::try_from(self.number.len())
                        .map_err(|_| invariant("more heap handle groups than u32"))?;
                    self.charge(map_entry_bytes::<u32, u32>(), m)?;
                    self.number.insert(root, g);
                    g
                }
            };
            if g as usize == joined.len() {
                push_working(&mut joined, Seed::default(), &mut self.charged, m)?;
            }
            let seed = *self.seed_of(me)?;
            let slot = joined
                .get_mut(g as usize)
                .ok_or_else(|| invariant("a heap group out of range"))?;
            *slot = slot.join(seed)?;
            m.charge(map_entry_bytes::<InstId, u32>())?;
            group.insert(id, g);
            at = self
                .index
                .range((std::ops::Bound::Excluded(id), std::ops::Bound::Unbounded))
                .next()
                .map(|(k, v)| (*k, *v));
        }
        let groups = joined.len();
        for _ in 0..self.cells.len() {
            push_working(&mut joined, Seed::default(), &mut self.charged, m)?;
        }
        // The groups of loads of thread memory whose operations state no access: queries.
        let mut asked = BTreeSet::new();
        for (g, seed) in (0..).zip(&joined) {
            m.tick(1)?;
            if seed.used && seed.access.is_none() && seed.stated == Stated::default() {
                asked.insert(g);
            }
        }
        let mut held = held::Held::default();
        for close in [Closeness::Steps, Closeness::Elements] {
            self.held.clear();
            let mut threads = None;
            self.stored((e, body, mp), (&mut threads, close), m)?;
            if !asked.is_empty() {
                let threads = self.threads((e, body, mp), (&mut threads, close), m)?;
                self.copied((e, body, mp), (threads, &asked), m)?;
            }
            held = self.held(groups, m)?;
            held.told = close == Closeness::Elements;
            // A slot whose texture loads of several kinds may read is of the kind its own places
            // say, as is what a query reads.
            if !held.vague((&joined, &asked), |slot| slot_access(e, slot), m)? {
                break;
            }
        }
        m.charge(std::mem::size_of::<(ImageAccess, bool)>().saturating_mul(joined.len()))?;
        let (mut access, either) = held.accesses(&joined, |slot| slot_access(e, slot), m)?;
        access.truncate(groups);
        let own = |s: &Seed| s.plain && !s.stated.unstated;
        let stated: BTreeSet<u32> = (0..)
            .zip(joined.iter().take(groups))
            .filter(|(_, s)| own(s) && s.stated != Stated::default())
            .map(|(g, _)| g)
            .collect();
        m.charge(crate::budget::tree_bytes(
            stated.len(),
            std::mem::size_of::<u32>(),
        ))?;
        m.charge(std::mem::size_of::<u32>().saturating_mul(joined.len()))?;
        let mut kept = held.kept(joined.len(), m)?;
        kept.truncate(groups);
        let mut slots = BTreeSet::new();
        let mut k = 0;
        while let Some(&(me, slot)) = self.sides.get(k) {
            m.tick(1)?;
            k += 1;
            let g = self.number_of(me, m)?;
            m.charge(crate::budget::tree_bytes(
                1,
                std::mem::size_of::<(u32, u32)>(),
            ))?;
            slots.insert((g, slot));
        }
        let reached = held.reached(m)?;
        m.charge(crate::budget::tree_bytes(
            reached.len(),
            std::mem::size_of::<(u32, u32)>(),
        ))?;
        Ok(HeapGroups {
            group,
            access,
            either,
            stated,
            slots,
            held: reached,
            kept,
            placed: self.placed.clone(),
            unread: self.unread.clone(),
        })
    }

    /// Give the handle instruction `id` defines its index.
    fn enter(&mut self, id: InstId, m: &mut Meter) -> Result<(), Error> {
        self.charge(map_entry_bytes::<InstId, u32>(), m)?;
        let i = self.uf.push(m)?;
        push_working(&mut self.seed, Seed::default(), &mut self.charged, m)?;
        self.index.insert(id, i);
        Ok(())
    }

    /// Enter the texture `inst` samples, gathers or queries the level of, where it is a static
    /// handle [`chosen_by_element`].
    fn choose(
        &mut self,
        e: &Entry,
        mp: &MemoryPlan,
        inst: &crate::air::ir::Inst,
        (quads, alike): (bool, &mut Alike<'_>),
        m: &mut Meter,
    ) -> Result<(), Error> {
        use crate::air::intrinsics::{AirIntrinsic, TexOp, TexRole};
        let InstKind::Call(call) = &inst.kind else {
            return Ok(());
        };
        let crate::air::ir::Callee::Air {
            op: AirIntrinsic::Texture(t),
            ..
        } = &call.callee
        else {
            return Ok(());
        };
        if !matches!(
            t.op,
            TexOp::Sample { .. }
                | TexOp::SampleGrad { .. }
                | TexOp::Gather { .. }
                | TexOp::CalculateLod { .. }
        ) {
            return Ok(());
        }
        let operand = (t.layout().index(TexRole::Texture)).and_then(|i| call.args.get(i));
        let Some(&Value::Inst(id)) = operand else {
            return Ok(());
        };
        if self.index.contains_key(&id) || !is_static(mp, Value::Inst(id)) {
            return Ok(());
        }
        // A handle without static candidates is refused where the operation is selected.
        let cands = match candidates(e, mp, Value::Inst(id), HandleClass::Texture, m) {
            Err(Error::Unsupported(_)) => return Ok(()),
            cands => cands?,
        };
        if cands.len() > 1 && chosen_by_element(&t.op, (Value::Inst(id), &cands), quads, alike, m)?
        {
            self.enter(id, m)?;
            self.charge(
                crate::budget::tree_bytes(1, std::mem::size_of::<InstId>()),
                m,
            )?;
            self.chosen.insert(id);
        }
        Ok(())
    }

    /// Note what may read each handle stored in thread memory: the loads of its slot group, where the
    /// memory forwards handles, and where it holds data the loads at a place its bytes may be read
    /// from, there or where copies move them ([`Moves`]). Under [`Closeness::Elements`] a slot
    /// group's loads are told apart by their places too.
    fn stored(
        &mut self,
        (e, body, mp): (&Entry, &Body, &MemoryPlan),
        (threads, close): (&mut Option<Threads>, Closeness),
        m: &mut Meter,
    ) -> Result<(), Error> {
        let entry = crate::budget::tree_bytes(1, std::mem::size_of::<InstId>());
        for (at, inst) in body.insts.iter() {
            m.tick(1)?;
            let InstKind::Store { val, ptr, .. } = &inst.kind else {
                continue;
            };
            if let Some(group) = mp.cells.group(at) {
                let val = mp.cells.bits_of(*val).unwrap_or(*val);
                let Some(&cell) = self.cells.get(&group) else {
                    continue;
                };
                self.hold(e, mp, Reader::Cell(cell), val, m)?;
                if close == Closeness::Steps {
                    continue;
                }
                let threads = self.threads((e, body, mp), (threads, close), m)?;
                let places = places_of(e, body, mp, (*ptr, close), m)?;
                for (of, me, from) in &threads.cell_loads {
                    if *of == cell && meet(&places, from, m)? {
                        self.hold(e, mp, Reader::Load(*me), val, m)?;
                    }
                }
                continue;
            }
            let Some(val) = stored_handle(e, mp, body, *val) else {
                continue;
            };
            let texture = matches!(
                mp.repr(val),
                Some(Repr::Handle {
                    class: HandleClass::Texture,
                    ..
                })
            );
            if !texture
                || !matches!(mp.repr(*ptr), Some(Repr::PrivPtr(_)))
                || !(is_static(mp, val)
                    || is_null_handle(e, mp, val)
                    || heap_handle(mp, val).is_some())
            {
                continue;
            }
            let threads = self.threads((e, body, mp), (threads, close), m)?;
            let places = places_of(e, body, mp, (*ptr, close), m)?;
            let (places, mut read) = threads.moves.reached(places, m)?;
            for (me, from) in &threads.loads {
                if meet(&places, from, m)? {
                    self.hold(e, mp, Reader::Load(*me), val, m)?;
                    read = true;
                }
            }
            if close == Closeness::Steps {
                m.charge(entry)?;
                match read {
                    true => self.placed.insert(at),
                    false => self.unread.insert(at),
                };
            }
        }
        Ok(())
    }

    /// Note the access of each argument buffer's texture whose bytes a copy puts where a load of
    /// `asked` may read them: the member at that place of what is copied. A copy from memory no
    /// metadata describes says nothing.
    fn copied(
        &mut self,
        (e, body, mp): (&Entry, &Body, &MemoryPlan),
        (threads, asked): (&Threads, &BTreeSet<u32>),
        m: &mut Meter,
    ) -> Result<(), Error> {
        for (dst, src, len) in threads.moves.filled() {
            let Some(from) = within(e, mp, body, *src, m)? else {
                continue;
            };
            let to = places_of(e, body, mp, (*dst, threads.moves.close()), m)?;
            for at in (0..*len).step_by(HANDLE_BYTES as usize) {
                m.tick(1)?;
                let ahead = i64::try_from(at).map_err(|_| invariant("a copy past i64"))?;
                let mut held = BTreeSet::new();
                for from in &from {
                    let Some(from) = from.ahead(ahead) else {
                        continue;
                    };
                    let Some(member) = located_in(e, mp, from, HANDLE_BYTES.into()) else {
                        continue;
                    };
                    if let Some(AbiHandle::Texture(access)) = member.mem.handle() {
                        let storage = image_access(access) == ImageAccess::Storage;
                        held.insert((storage, access == AbiAccess::Write));
                    }
                }
                if held.is_empty() {
                    continue;
                }
                let to = to.iter().filter_map(|p| p.ahead(ahead)).collect();
                let (places, _) = threads.moves.reached(to, m)?;
                for (me, from) in &threads.loads {
                    if asked.contains(&self.number_of(*me, m)?) && meet(&places, from, m)? {
                        for (storage, write_only) in &held {
                            let held = Texture::Member {
                                storage: *storage,
                                write_only: *write_only,
                            };
                            let entry = (Reader::Load(*me), held);
                            push_working(&mut self.held, entry, &mut self.charged, m)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The loads of handles from thread memory, with their places, and how its bytes move, made once
    /// (`held`).
    fn threads<'t>(
        &mut self,
        (e, body, mp): (&Entry, &Body, &MemoryPlan),
        (held, close): (&'t mut Option<Threads>, Closeness),
        m: &mut Meter,
    ) -> Result<&'t Threads, Error> {
        if held.is_none() {
            let mut loads = Vec::with_capacity(self.thread_loads.len());
            for &(me, from) in &self.thread_loads {
                loads.push((me, places_of(e, body, mp, (from, close), m)?));
            }
            let mut cell_loads = Vec::new();
            if close == Closeness::Elements {
                for &(cell, me, from) in &self.cell_loads {
                    cell_loads.push((cell, me, places_of(e, body, mp, (from, close), m)?));
                }
            }
            *held = Some(Threads {
                loads,
                cell_loads,
                moves: Moves::of(e, body, mp, close, &mut self.charged, m)?,
            });
        }
        (held.as_ref()).ok_or_else(|| invariant("the loads of thread memory"))
    }

    /// The number of the slot group `group` of thread memory a handle is loaded from.
    fn cell(&mut self, group: InstId, m: &mut Meter) -> Result<u32, Error> {
        if let Some(&cell) = self.cells.get(&group) {
            return Ok(cell);
        }
        self.charge(map_entry_bytes::<InstId, u32>(), m)?;
        let cell = u32::try_from(self.cells.len())
            .map_err(|_| invariant("more groups of handle cells than u32"))?;
        self.cells.insert(group, cell);
        Ok(cell)
    }

    /// Note texture `v`, stored where `me` may read it.
    fn hold(
        &mut self,
        e: &Entry,
        mp: &MemoryPlan,
        me: Reader,
        v: Value,
        m: &mut Meter,
    ) -> Result<(), Error> {
        m.tick(1)?;
        if is_static(mp, v) {
            for c in candidates(e, mp, v, HandleClass::Texture, m)? {
                match c {
                    Candidate::Null => {}
                    Candidate::Texture(slot) => push_working(
                        &mut self.held,
                        (me, Texture::Slot(slot)),
                        &mut self.charged,
                        m,
                    )?,
                    _ => return Err(refused(Abc::StaticAndHeap)),
                }
            }
            return Ok(());
        }
        match v {
            Value::Inst(d) if self.index.contains_key(&d) => {
                let o =
                    *(self.index.get(&d)).ok_or_else(|| invariant("a handle without an index"))?;
                push_working(
                    &mut self.held,
                    (me, Texture::Handle(o)),
                    &mut self.charged,
                    m,
                )
            }
            _ if is_null_handle(e, mp, v) => Ok(()),
            _ => Err(refused(Abc::HandleDefinition)),
        }
    }

    /// What thread memory may give each group's loads, once each of the `groups` groups has its
    /// number. A slot group of memory that forwards handles stands between its stores and its loads,
    /// numbered after the groups.
    fn held(&mut self, groups: usize, m: &mut Meter) -> Result<held::Held, Error> {
        let groups =
            u32::try_from(groups).map_err(|_| invariant("more heap handle groups than u32"))?;
        let mut out = held::Held::default();
        let entry = crate::budget::tree_bytes(1, std::mem::size_of::<(u32, u32)>());
        let mut k = 0;
        while let Some(&(cell, me, _)) = self.cell_loads.get(k) {
            m.tick(1)?;
            k += 1;
            let to = self.number_of(me, m)?;
            if out.cells.insert((groups.saturating_add(cell), to)) {
                self.charge(entry, m)?;
            }
        }
        let mut k = 0;
        while let Some(&(to, held)) = self.held.get(k) {
            m.tick(1)?;
            k += 1;
            let to = match to {
                Reader::Load(me) => self.number_of(me, m)?,
                Reader::Cell(cell) => groups.saturating_add(cell),
            };
            let new = match held {
                Texture::Handle(from) => {
                    let from = self.number_of(from, m)?;
                    match to >= groups {
                        true => out.cells.insert((from, to)),
                        false => from != to && out.handles.insert((from, to)),
                    }
                }
                Texture::Slot(slot) => out.slots.insert((to, slot)),
                Texture::Member {
                    storage,
                    write_only,
                } => out.members.insert((to, storage, write_only)),
            };
            if new {
                self.charge(entry, m)?;
            }
        }
        Ok(out)
    }

    /// The number of the group of handle `me`.
    fn number_of(&mut self, me: u32, m: &mut Meter) -> Result<u32, Error> {
        let root = self.uf.find(me, m)?;
        (self.number.get(&root).copied()).ok_or_else(|| invariant("a handle in no group"))
    }

    /// Join heap handle `me` with operand `v` of its `phi` or `select`: the textures of slots,
    /// whose declared access its group must share, or an operand of [`link`](Self::link).
    fn merge(
        &mut self,
        e: &Entry,
        mp: &MemoryPlan,
        me: u32,
        v: Value,
        m: &mut Meter,
    ) -> Result<(), Error> {
        if !is_static(mp, v) {
            return self.link(e, mp, me, v, m);
        }
        for c in candidates(e, mp, v, HandleClass::Texture, m)? {
            let slot = match c {
                Candidate::Null => continue,
                // A sampling of it reads zero, as the null element's does.
                Candidate::Absent if matches!(v, Value::Inst(i) if self.chosen.contains(&i)) => {
                    continue
                }
                Candidate::Texture(slot) => slot,
                _ => return Err(refused(Abc::StaticAndHeap)),
            };
            let (access, write_only) =
                slot_access(e, slot).ok_or_else(|| invariant("a texture slot of no parameter"))?;
            let seed = self.seed_of(me)?;
            *seed = seed.join(Seed {
                access: Some(access),
                write_only,
                ..Seed::default()
            })?;
            push_working(&mut self.sides, (me, slot), &mut self.charged, m)?;
        }
        Ok(())
    }

    /// Join heap handle `me` with operand `v` of its merge: another heap handle, or a null handle
    /// (which joins nothing). Any other operand is refused: a heap handle's roots are those of its
    /// operands, so such an operand is a value the groups do not follow (an integer made a
    /// texture).
    fn link(
        &mut self,
        e: &Entry,
        mp: &MemoryPlan,
        me: u32,
        v: Value,
        m: &mut Meter,
    ) -> Result<(), Error> {
        m.tick(1)?;
        if let Value::Inst(d) = v {
            if let Some(&o) = self.index.get(&d) {
                return push_working(&mut self.links, (me, o), &mut self.charged, m);
            }
        }
        if is_null_handle(e, mp, v) {
            return Ok(());
        }
        Err(refused(Abc::HandleDefinition))
    }
}

/// What the loads and operations of a heap handle, or of a group of them, say of its texture.
#[derive(Clone, Copy, Default)]
struct Seed {
    /// The access of the members the loads read.
    access: Option<ImageAccess>,
    /// Whether a load reads a member declared `write` alone.
    write_only: bool,
    /// Whether a load reads bytes no metadata describes, or as another access than declared.
    plain: bool,
    /// Whether those bytes are a buffer's, not thread memory's.
    bare: bool,
    /// The accesses the texture operations state.
    stated: Stated,
    /// Whether a texture operation reaches it, but a test for null.
    used: bool,
    spelled: Spelled,
}

impl Seed {
    /// Both handles': members of two accesses are `MixedAccess`.
    fn join(self, o: Seed) -> Result<Seed, Error> {
        if matches!((self.access, o.access), (Some(a), Some(b)) if a != b) {
            return Err(refused(Abc::MixedAccess));
        }
        Ok(Seed {
            access: self.access.or(o.access),
            write_only: self.write_only || o.write_only,
            plain: self.plain || o.plain,
            bare: self.bare || o.bare,
            stated: self.stated.join(o.stated),
            used: self.used || o.used,
            spelled: self.spelled.join(o.spelled),
        })
    }

    /// The heap array access of a group, and whether it is declared `write` alone; `None` where its
    /// operations state two. A group that loads bytes no metadata describes, or that its operations
    /// take as another access than declared, takes the access the operations state.
    fn access(self) -> Result<Option<(ImageAccess, bool)>, Error> {
        // A plain group whose operations state nothing is of the members it loads too, if any.
        if !self.plain || (self.access.is_some() && self.stated == Stated::default()) {
            // A group with no load merges only null handles, which the domain calls static.
            let access =
                (self.access).ok_or_else(|| invariant("a heap handle group without a load"))?;
            return Ok(Some((access, self.write_only)));
        }
        let s = self.stated;
        let used = s.access()?;
        let write_only = s.write && !s.read_write && !s.sampled;
        Ok(used.map(|used| (used, self.write_only || write_only)))
    }
}

/// The accesses the texture operations on a heap handle state: the access-qualifier immediate of
/// each operation that carries one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stated {
    /// `sample` or `read`.
    sampled: bool,
    /// `write`.
    write: bool,
    /// `read_write`.
    read_write: bool,
    /// An operation that carries an access whose declaration states none (an emitter before AIR
    /// 2.0).
    unstated: bool,
}

/// The shape and the texel the operations on a handle spell, `None` where none does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Spelled {
    shape: Option<ImageShape>,
    texel: Option<(NumTy, Option<Sign>)>,
    /// Whether two spell another.
    several: bool,
}

impl Spelled {
    fn join(self, o: Spelled) -> Spelled {
        let other = matches!((self.shape, o.shape), (Some(a), Some(b)) if a != b)
            || matches!((self.texel, o.texel), (Some(a), Some(b)) if a != b);
        Spelled {
            shape: self.shape.or(o.shape),
            texel: self.texel.or(o.texel),
            several: self.several || o.several || other,
        }
    }
}

impl Stated {
    /// What texture operation `t` states.
    fn of(t: &crate::air::intrinsics::Texture) -> Stated {
        use crate::air::intrinsics::Access;
        use crate::air::intrinsics::TexOp;
        // Metal samples a texture of `sample` access alone.
        let sampled = matches!(
            t.op,
            TexOp::Sample { .. }
                | TexOp::SampleGrad { .. }
                | TexOp::Gather { .. }
                | TexOp::CalculateLod { .. }
        );
        let mut s = Stated {
            sampled,
            ..Stated::default()
        };
        match t.access {
            Some(Access::Sample | Access::Read) => s.sampled = true,
            Some(Access::Write) => s.write = true,
            Some(Access::ReadWrite) => s.read_write = true,
            None => s.unstated = !t.states_access,
        }
        s
    }

    fn join(self, o: Stated) -> Stated {
        Stated {
            sampled: self.sampled || o.sampled,
            write: self.write || o.write,
            read_write: self.read_write || o.read_write,
            unstated: self.unstated || o.unstated,
        }
    }

    /// The heap array access of a group no metadata describes whose operations state `self`: a storage
    /// image where one states `write` or `read_write`, a sampled one otherwise (where an operation
    /// states `sample` or `read`, or none states an access: a group whose handles are only tested
    /// for null). `None` where both do: each operation is of its own ([`HeapGroups::access_of`]). An
    /// access no declaration states is `UnstatedAccess`.
    fn access(self) -> Result<Option<ImageAccess>, Error> {
        if self.unstated {
            return Err(refused(Abc::UnstatedAccess));
        }
        Ok(match (self.sampled, self.write || self.read_write) {
            (true, true) => None,
            (_, true) => Some(ImageAccess::Storage),
            (_, false) => Some(ImageAccess::Sampled),
        })
    }
}

/// What a texture handle loaded from an argument buffer carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// The heap element.
    Element,
    /// The element with its out-of-bounds-alpha flag beside it, in [`HANDLE_ALPHA_ONE`]: the
    /// handle of a module whose shader-checked heap read observes the alpha. Every heap access
    /// masks it off ([`Lookup::element_mask`]).
    Flagged,
}

impl Lookup {
    /// The bits of a handle of this form that are its element, where it carries anything beside
    /// it: every bit but the flag's (`Flagged`).
    pub fn element_mask(self) -> Option<u32> {
        match self {
            Lookup::Element => None,
            Lookup::Flagged => Some(!HANDLE_ALPHA_ONE),
        }
    }
}

/// A field of an argument buffer's sampler handle, the sampler's resource ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerField {
    /// The element of the set-1 sampler array: the ID's guarded index.
    Element,
    /// The sampler's [`SamplerWord`](crate::metal::sampler::SamplerWord).
    Word,
}

/// An upper estimate of the words that read a [`SamplerField`], with their constants.
pub const SAMPLER_FIELD_WORDS: u32 = 32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_indices_keep_the_classes_apart() {
        assert_eq!(Candidate::Null.handle(), NULL_HANDLE);
        assert_eq!(Candidate::Texture(0).handle(), 1);
        assert_eq!(Candidate::Texture(127).handle(), 128);
        assert_eq!(Candidate::Sampler(15).handle(), 16);
        let g = GlobalId::new(3);
        assert_eq!(
            Candidate::Constexpr {
                ordinal: 0,
                global: g
            }
            .handle(),
            CONSTEXPR_SAMPLER_BASE
        );
        // No runtime sampler slot shares a constexpr sampler's index.
        assert!(Candidate::Sampler(SAMPLER_SLOTS - 1).handle() < CONSTEXPR_SAMPLER_BASE);
    }

    /// `air.struct_type_info` members for [`strided_member`]'s tests.
    mod layout {
        use crate::air::abi::{
            AbiInt, Access, ArgTypeInfo, IndirectArg, Member, MemberKind, ParamRole, Slot,
            StructInfo, StructRef, TextureArg,
        };
        use crate::air::error::DiagName;

        fn member(offset: u32, size: u32, array_len: u32, kind: MemberKind) -> Member {
            Member {
                offset,
                size,
                array_len,
                layout: None,
                kind,
                render_target: None,
                raster_order_group: None,
                type_name: DiagName::new("t"),
                name: DiagName::new("m"),
                key: crate::air::abi::UserKey(b"m".as_slice().into()),
            }
        }

        /// A texture member of `count` handles (an `array<texture2d, count>` when above 1).
        pub fn texture(offset: u32, size: u32, array_len: u32, count: u32) -> Member {
            member(
                offset,
                size,
                array_len,
                MemberKind::Indirect(IndirectArg {
                    ordinal: 0,
                    role: ParamRole::Texture(TextureArg {
                        location: Slot {
                            index: AbiInt::Const(0),
                            count: AbiInt::Const(count),
                        },
                        access: Access::Sample,
                        raster_order_group: None,
                    }),
                    ty: ArgTypeInfo {
                        size: None,
                        align: None,
                        name: None,
                    },
                    name: None,
                }),
            )
        }

        pub fn plain(offset: u32, size: u32) -> Member {
            member(offset, size, 0, MemberKind::Plain)
        }

        /// A member array of `array_len` structs of layout `inner`, each `size` bytes.
        pub fn structs(offset: u32, size: u32, array_len: u32, inner: u32) -> Member {
            Member {
                layout: Some(StructRef(inner)),
                ..member(offset, size, array_len, MemberKind::Plain)
            }
        }

        pub fn info(members: Vec<Member>) -> StructInfo {
            StructInfo { members }
        }
    }

    /// One dynamic index names a member exactly when it walks an array holding it: a member
    /// array, an `array<texture2d, N>` member, a nested struct array, or the array of argument
    /// buffers; an index that walks none, or a base between elements, names none.
    #[test]
    fn a_strided_load_names_the_member_its_array_holds() {
        use crate::air::abi::StructRef;
        use layout::*;
        // 0: { tex a[4] (0..32); tex b<4> (32..64, one array<> member); int x (64);
        //      Inner c[2] (72..104) } with Inner = 1: { int y (0); tex t (8) }.
        let structs = vec![
            info(vec![
                texture(0, 8, 4, 1),
                texture(32, 32, 0, 4),
                plain(64, 4),
                structs(72, 16, 2, 1),
            ]),
            info(vec![plain(0, 4), texture(8, 8, 0, 1)]),
        ];
        let root = StructRef(0);
        let abi =
            AbiIndex::layouts(&structs, &mut crate::pipeline::testing::meter()).expect("index");
        let walk = |element: Option<u32>, base: i64, strides: &[u64]| {
            let strides = Strides::of(strides.iter().copied())??;
            strided_member((&abi, &structs), root, element, base, strides).map(|(_, m)| m.offset)
        };
        let at = |element, base, stride| walk(element, base, &[stride]);
        // An element of the member array `a`, from its first element or a later one.
        assert_eq!(at(None, 0, 8), Some(0));
        assert_eq!(at(None, 16, 8), Some(0));
        // An element of the `array<>` member `b`.
        assert_eq!(at(None, 40, 8), Some(32));
        // The texture of an element of the struct array `c`.
        assert_eq!(at(None, 80, 16), Some(8));
        // The array of argument buffers (104 bytes each): member `a`, from a later element too.
        assert_eq!(at(Some(104), 8, 104), Some(0));
        assert_eq!(at(Some(104), 104 + 40, 104), Some(32));
        // Every second element of a member array, of an `array<>` member, and of the argument
        // buffers.
        assert_eq!(at(None, 0, 16), Some(0));
        assert_eq!(at(None, 40, 16), Some(32));
        assert_eq!(at(Some(104), 8, 208), Some(0));
        // A stride no array holding the member has, or one past its end, a base inside an element,
        // a plain member.
        assert_eq!(at(None, 0, 12), None);
        assert_eq!(at(None, 0, 32), None);
        assert_eq!(at(Some(104), 8, 156), None);
        assert_eq!(at(None, 4, 8), None);
        assert_eq!(at(None, 64, 8), None);
        // A constant argument buffer past the first, its own array walked.
        assert_eq!(at(Some(104), 104 + 40, 8), Some(32));
        // An index a level: the argument buffer and an element of a member array of it, or of a
        // struct array's texture.
        assert_eq!(walk(Some(104), 0, &[104, 8]), Some(0));
        assert_eq!(walk(Some(104), 40, &[8, 104]), Some(32));
        assert_eq!(walk(Some(104), 80, &[104, 16]), Some(8));
        // One of the indices walks no array that holds the member.
        assert_eq!(walk(Some(104), 80, &[104, 16, 8]), None);
        assert_eq!(walk(None, 0, &[104, 8]), None);
        // Before the first argument buffer: an element of the array of them, or a member array's
        // element before its first.
        assert_eq!(at(Some(104), -104 + 40, 104), Some(32));
        assert_eq!(walk(Some(104), -8, &[104, 8]), None);
    }

    #[test]
    fn array_elements_follow_the_offset_range() {
        let span = |lo, hi| OffsetRange::Span { lo, hi };
        assert_eq!(array_elements(span(8, 8), 8, 4), Some((1, 1)));
        assert_eq!(array_elements(span(0, 24), 8, 4), Some((0, 3)));
        assert_eq!(array_elements(OffsetRange::Top, 8, 4), Some((0, 3)));
        // Clipped to the array; wholly outside is none.
        assert_eq!(array_elements(span(-8, 40), 8, 4), Some((0, 3)));
        assert_eq!(array_elements(span(32, 64), 8, 4), None);
        assert_eq!(array_elements(span(-16, -8), 8, 4), None);
        assert_eq!(array_elements(span(0, 0), 8, 0), None);
    }

    /// The flagged form's element mask clears exactly the bit it carries.
    #[test]
    fn a_flagged_handle_masks_off_the_bit_it_carries() {
        assert_eq!(Lookup::Element.element_mask(), None);
        assert_eq!(Lookup::Flagged.element_mask(), Some(!HANDLE_ALPHA_ONE));
    }
}

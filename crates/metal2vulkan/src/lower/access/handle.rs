//! Texture and sampler handle values.
//!
//! A texture or sampler value with a static candidate set (`memory::handles`) is its `u32`
//! handle index (`DemoteTy::HandleIndex`): a handle parameter is its slot's constant index, the
//! null handle 0, and `select`, `phi`, `freeze`, and casts of handles are integer operations.
//! Operations that use a handle resolve it where they are selected (the texture and sampler
//! families, [`static_target`]).
//!
//! **Handle arrays** (`array<texture2d<T>, N> [[texture(n)]]`, `Repr::HandleArray`): the
//! parameter and every GEP, cast, `freeze`, `phi` or `select` of it are `u32` byte offsets, which
//! count from slot 0 of its class (`memory::handles::array_offset`), so that a pointer into one of
//! several arrays of a class tells which; a load of an element yields its slot's handle index, `1 +
//! k` for slot `k = offset / size`. As for a buffer table, the slot of a dynamic offset is
//! **clamped** into those the load may read (`memory::handles::array_elements`): Metal leaves an
//! index outside the array undefined, and the clamp keeps it on a bound slot, or, between two
//! arrays, on one of no candidate, which reads as null. The division is exact for
//! an aligned load, and a load with a smaller alignment (which would read parts of two handles) is
//! not implemented. The parameter's IR type (a thread pointer) makes it an array, not its location
//! count: an `array_ref` of one handle is an array too.
//!
//! **Handle words**. A plain load of an integer as wide as a handle through a handle-array element
//! pointer, whose every use is an `inttoptr` that provenance made that element's handle (the
//! frontend's integer copy of a handle, `memory::provenance::round_trip`), is the element's handle
//! index ([`plan_words`]), and each `inttoptr` a copy of it. The integer, the guest's bits of the
//! handle, is never observed: a load with any other use stays refused there. The same holds for a plain
//! integer load of an argument-buffer member's resource id whose every use is an `inttoptr` to a
//! heap texture or sampler (the frontend's form of a `select` between two members, `cond ? ab.a :
//! ab.b`): the load is the member's heap lookup ([`HandleStrategy::Lookup`]), as a pointer load of
//! the member is, and each `inttoptr` a copy. Where such an integer is used otherwise too (stored
//! into another argument buffer), its load is an integer's, and each `inttoptr` makes the handle of
//! it ([`HandleStrategy::OfInteger`]).
//!
//! **Handle words merged at a join** (`memory::provenance::WordWebs`). An older frontend spells
//! `cond ? samplers[i] : constexpr_sampler` by copying each branch's handle as an integer (an
//! element's as a plain integer load, a handle parameter's or a constexpr sampler's as the
//! `ptrtoint` of its pointer) and merging the integers in a `phi`, `select`, or `freeze`, whose
//! every use is another such merge or an `inttoptr` back to a handle. Provenance makes each
//! `inttoptr` one of the handles the web's sources hold; where every one of them is a handle of
//! one class, and each constant one with exactly one candidate, the web's loads are their
//! elements' handle indices, its merges and `ptrtoint`s the handle index of the branch taken
//! ([`HandleWord::Joined`]), its constants their handles' indices, and each `inttoptr` a copy
//! ([`plan_words`]). A web with any other use of its integers is no web, and stays refused. A
//! handle phi itself takes a constant in only where the constant has exactly one candidate of
//! the phi's class (the null handle, a constexpr sampler), as a handle `select` does.
//!
//! **Heap handles** (`memory::handles`). A texture handle loaded from an argument buffer is its
//! set-1 array element: the load reads the member's 8-byte resource ID (`docs/RESOURCE-ID.md`) as
//! two words through the argument buffer's slot, an ordinary leaf access
//! ([`HandleStrategy::Lookup`], `access.handle.lookup`), and the handle is the ID's index masked
//! below the arrays' length (`pipeline::link::IDENTITY_TEXTURES`), no table searched
//! (`identity_handle`). Where a shader-checked heap read observes its alpha, the handle also
//! carries the texture word's out-of-bounds-alpha flag in `HANDLE_ALPHA_ONE` (bit 31,
//! `memory::handles::Lookup::Flagged`), and where the function reaches an argument buffer's
//! texture buffer held as words, the word's low bits above the index while the stage's
//! `SpecKey::TexelBufferWords` holds (`lower::texture`'s `HANDLE_WORD`). Merges of heap handles
//! are the integer operations above; a texture operation on one indexes its group's array
//! ([`heap_target`], the texture family). A sample, gather or level query through a static handle
//! of several slots indexes it too, by the pushed resource ID of the slot the handle's index names
//! ([`plan_chosen`], [`heap_value`]).
//!
//! **Heap samplers** (the sampler half). A sampler handle loaded from an argument buffer is its
//! resource ID itself, a `uvec2` read the same way ([`HandleStrategy::Lookup`],
//! `access.handle.sampler_lookup`): its index replaced by 0, the default sampler, where it is not
//! below the set-1 sampler arrays' length (`pipeline::link::IDENTITY_SAMPLERS`), and its word, the
//! sampler's state (`metal::sampler::SamplerWord`), as the program wrote it
//! (`identity_sampler_id`).
//!
//! **Bound handles merged with an argument buffer's** ([`plan_sides`]). A `select` or `phi` that
//! takes a slot's texture or sampler, or a constexpr sampler, beside an argument buffer's is a heap
//! handle: a slot's `gpuResourceID` is pushed for it, so the side is made the heap handle of that
//! ID as a loaded one is ([`emit_side`]), where the `select` is or on the `phi`'s incoming edge. A
//! constexpr sampler's ID is its pushed index and the word of its state. A side that is itself
//! several candidates is chosen by its handle index. A constexpr sampler with a level bias of its
//! own or Metal's bicubic filter, which no word states, and a removed argument's absent handle are
//! refused there.
//!
//! **Handles in thread memory**. An argument buffer's handle loaded from thread memory that
//! forwards the pointers stored there is the heap handle stored (`access::cell`). Where the memory
//! holds data (the frontend copies an argument buffer's member into a local array or struct as an
//! integer, and the whole argument buffer by `memcpy`), the bytes are the member's resource ID, and
//! the load makes the handle of that ID, as one of the member itself does ([`Source::Arena`]).
//!
//! **Handles written into device memory**. A store of a handle there writes the eight bytes an
//! argument buffer's member holds, its resource ID ([`HandleStrategy::Store`]): a slot texture's as it is
//! pushed, the null handle's zeros, and an argument buffer's own, for which its texture is held as
//! its ID wherever it is, the handle made of it where an operation uses it ([`keep_id`],
//! [`heap_value`]). A store of a handle's `ptrtoint` is a store of the handle ([`plan_bits`]). The
//! Metal Shading Language copies a sampler there straight from another argument buffer alone
//! (2.13.1): the store of a bound or constexpr one is refused.
//!
//! Every other use of a handle value here (a store into threadgroup memory, a compare, another
//! `ptrtoint`, a load through a handle) is refused. A static handle parked in a forwarding private cell is its index
//! there (`access::cell`); one loaded from threadgroup memory stays `Lowering(Access)`, and a heap
//! handle merged with static candidates in any other way, or one loaded from a buffer whose member
//! is not known, is `ArgumentBufferTextures`
//! with the structure it met as its cause (`memory::handles::domain`, `member_access`); one an
//! atomic load reads from an argument buffer is its `MemoryLoadForm`.
//!
//! The read sampler (`get_read_sampler`) is no handle value: it has no handle index, so a merge or
//! copy of it is refused here (`Lowering(Sampler)`). Its strategy yields no value, so it is never
//! carried between blocks, and the texture `read` that uses it, in any block, ignores it.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::air::ir::{AddrSpace, CastOp, Inst, InstId, InstKind, Value, ValueId};
use crate::budget::{tree_bytes, Meter};
use crate::error::{AccessCause, ArgumentBufferCause, Error, Feature, LowerFamily, Unsupported};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::handles::{self, Candidate, Domain, DomainKind, NULL_HANDLE};
use crate::memory::provenance::{HandleClass, OffsetRange, Repr, Root};
use crate::pipeline::sym::{PushField, SlotClass, SlotRef};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, Value as SValue};
use crate::spirv::ir::{BinOp, ConvOp};

use super::dynamic::{self, Source};
use super::{is_ptr_ty, operand, refuse, AccessPlan, GepTerms};

/// The binding of `v` when it is a texture or sampler parameter (or a table of them) a function
/// constant removed that the body still reads (`Entry::absent_handles`).
pub fn absent_param(e: &crate::air::Entry, v: Value) -> Option<&crate::air::abi::ParamBinding> {
    let Value::Arg(a) = v else { return None };
    e.absent_handles.iter().find(|b| b.param == a.raw())
}

/// The value of removed texture or sampler parameter `b` ([`absent_param`]): the absent handle
/// (`memory::handles::ABSENT_HANDLE`), or offset 0 into a removed table, whose every element
/// loads as the absent handle.
pub fn absent_param_value(
    cx: &EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: &crate::air::abi::ParamBinding,
) -> BResult<SValue> {
    let v = match crate::memory::provenance::handle_array_of(cx.entry, b) {
        Some(_) => 0,
        None => handles::ABSENT_HANDLE,
    };
    fb.u32_value(v)
}

/// A handle operand: an instruction or parameter value, or a constant handle (null).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HandleOperand {
    Value(ValueId),
    Const(u32),
    /// The null handle of an argument buffer's sampler under the identity domains: the nil
    /// resource ID, a `uvec2` of zeros ([`identity_sampler_id`]).
    NullId,
    /// A handle of static candidates (their count beside it) that a merge takes as a heap handle
    /// ([`plan_sides`]).
    Side(ValueId, u32),
    /// Such a handle that a merge of handles held as their resource IDs ([`keep_id`]) takes, or a
    /// store writes: its ID.
    SideId(ValueId, u32),
}

/// The heap handle a static handle is where a merge takes it beside an argument buffer's
/// ([`plan_sides`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapSide {
    class: HandleClass,
    /// Each candidate's handle index and what its heap handle is made of.
    ids: Vec<(u32, SideId)>,
}

impl HeapSide {
    /// An upper estimate of the words that make the heap handle of a sampling's texture: the load
    /// of each pushed ID with its access chain, its test and its select, and the handle made of the
    /// ID chosen.
    fn words(&self) -> u32 {
        (18u32.saturating_mul(self.ids.len() as u32)).saturating_add(LOOKUP_CALL_WORDS)
    }
}

/// What the heap handle of a static candidate is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SideId {
    /// The null handle.
    Null,
    /// A slot's pushed `gpuResourceID`.
    Slot(SlotRef),
    /// The constexpr sampler of these state words: its pushed index, and its state's
    /// [`SamplerWord`](crate::metal::sampler::SamplerWord).
    Constexpr { words: [u64; 2], word: u32 },
}

impl HandleOperand {
    /// The handle in the open block: a `u32` handle index, or for [`HandleOperand::NullId`] the
    /// `uvec2` nil resource ID, for [`HandleOperand::Side`] a heap handle, and for
    /// [`HandleOperand::SideId`] the `uvec2` ID it is made of.
    pub fn emit(self, cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
        match self {
            HandleOperand::Side(v, _) => emit_side(cx, fb, v, false),
            HandleOperand::SideId(v, _) => emit_side(cx, fb, v, true),
            HandleOperand::Value(v) => cx.operand(fb, v),
            HandleOperand::Const(k) => fb.u32_value(k),
            HandleOperand::NullId => {
                let ty = id_type(fb.module())?;
                let zero = fb
                    .module()
                    .constant(crate::spirv::ir::Constant::Null { ty })?;
                fb.module().const_value(zero)
            }
        }
    }
}

/// The `uvec2` of a resource ID, low word first.
fn id_type(mb: &mut ModuleBuilder) -> BResult<crate::spirv::ids::TypeId> {
    use crate::spirv::ir::Type as SType;
    let u = mb.uint_ty(32)?;
    mb.ty(SType::Vector { elem: u, len: 2 })
}

/// The representation of an argument buffer's sampler handle ([`identity_sampler_id`]), and of its
/// texture's where some store writes the ID ([`keep_id`]): its resource ID, a `uvec2`.
const IDENTITY_ID: DemoteTy = DemoteTy::Vector {
    elem: crate::spirv::ids::ScalarTy::Int { bits: 32 },
    len: 2,
};

/// Whether handle value `v` is held as its resource ID ([`IDENTITY_ID`]): an argument buffer's
/// sampler, or its texture where some store writes the ID ([`keep_id`]).
fn holds_id(cx: &SelectCx<'_>, v: Value) -> bool {
    handles::heap_handle(cx.memory, v) == Some(HandleClass::Sampler)
        || matches!(v, Value::Inst(id) if cx.families.access.kept_ids.contains(&id))
}

/// The representation of handle word `v` ([`is_word`]): an argument buffer's sampler's resource
/// ID ([`IDENTITY_ID`]), every other word's handle index.
pub fn word_repr(cx: &SelectCx<'_>, v: Value) -> DemoteTy {
    match member_word(&cx.families.access, v) {
        Some(HandleClass::Sampler) => IDENTITY_ID,
        _ => DemoteTy::HandleIndex,
    }
}

/// The element a handle-array load yields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Element {
    /// A constant handle: one element's, or null for a read wholly outside the array.
    Handle(u32),
    /// The clamped slot of a dynamic offset.
    Dynamic {
        /// The array pointer.
        ptr: ValueId,
        /// A handle's size in bytes.
        size: u32,
        /// The handle index of slot `lo`, and the range of slots the load may read.
        handle_lo: u32,
        lo: u32,
        hi: u32,
    },
}

/// The handle strategies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandleStrategy {
    /// `getelementptr` on a handle-array offset: `base + konst + Σ index · stride` (wrapping).
    ArrayGep {
        base: ValueId,
        konst: u32,
        terms: GepTerms,
    },
    /// A copy of a handle or handle-array offset (`bitcast`, `addrspacecast`, `freeze`).
    Copy { of: HandleOperand },
    /// `select c, t, f` of two handles or two offsets into one handle array.
    Select {
        c: ValueId,
        t: HandleOperand,
        f: HandleOperand,
    },
    /// A load of an element of a handle array.
    Load(Element),
    /// A texture or sampler handle loaded from an argument buffer, by its class: the 8-byte
    /// resource id (two words) the access reads.
    Lookup(HandleClass, Box<Source>),
    /// A texture or sampler handle loaded through a buffer pointer that can only be null (a
    /// gated-off argument buffer, or a pointer loaded through one), or the `inttoptr` of an
    /// integer so loaded: the null handle, as the zero a load there reads; no memory is read.
    /// Where it meets an argument buffer's sampler, held as its resource ID, it is the nil ID.
    NullLoad,
    /// The `inttoptr` of a resource ID the function loaded as an integer and uses otherwise too.
    OfInteger(HandleClass, ValueId),
    /// A store of a handle into device memory: its resource ID.
    Store {
        to: Box<Source>,
        value: HandleOperand,
    },
}

impl HandleStrategy {
    /// The census name (`access.handle.<op>`) in the finished plan `slots`: a lookup qualified by
    /// the reach of the id's load ([`BufferReach`](super::BufferReach)).
    pub fn name(&self, slots: &AccessPlan) -> Cow<'static, str> {
        match self {
            HandleStrategy::ArrayGep { .. } => "access.handle.array_gep".into(),
            HandleStrategy::Copy { .. } => "access.handle.copy".into(),
            HandleStrategy::Select { .. } => "access.handle.select".into(),
            HandleStrategy::Load(Element::Handle(_)) => "access.handle.array_load".into(),
            HandleStrategy::Load(Element::Dynamic { .. }) => {
                "access.handle.array_load.clamped".into()
            }
            HandleStrategy::Lookup(class, a) => a.reach(slots).qualify(match class {
                HandleClass::Sampler => "access.handle.sampler_lookup",
                _ => "access.handle.lookup",
            }),
            HandleStrategy::NullLoad => "access.handle.null_load".into(),
            HandleStrategy::OfInteger(..) => "access.handle.of_integer".into(),
            HandleStrategy::Store { to, .. } => to.qualify("access.handle.store", slots),
        }
    }

    /// An upper estimate of the SPIR-V words one use emits.
    pub fn words(&self) -> u32 {
        match self {
            HandleStrategy::ArrayGep { terms, .. } => {
                12u32.saturating_add(16u32.saturating_mul(terms.len() as u32))
            }
            HandleStrategy::Copy { .. } => 2,
            HandleStrategy::Select { t, f, .. } => {
                let side = |o: &HandleOperand| match o {
                    HandleOperand::Side(_, n) | HandleOperand::SideId(_, n) => {
                        LOOKUP_CALL_WORDS.saturating_mul(*n)
                    }
                    _ => 0,
                };
                6u32.saturating_add(side(t)).saturating_add(side(f))
            }
            HandleStrategy::Load(Element::Handle(_)) => 4,
            HandleStrategy::Load(Element::Dynamic { .. }) => 40,
            // The id's load, its two words, and their handle's arithmetic.
            HandleStrategy::Lookup(_, a) => LOOKUP_CALL_WORDS.saturating_add(a.words()),
            HandleStrategy::NullLoad => 2,
            HandleStrategy::OfInteger(..) => LOOKUP_CALL_WORDS,
            HandleStrategy::Store { to, value } => {
                let side = match value {
                    HandleOperand::Side(_, n) | HandleOperand::SideId(_, n) => {
                        LOOKUP_CALL_WORDS.saturating_mul(*n)
                    }
                    _ => 0,
                };
                to.words().saturating_add(side).saturating_add(8)
            }
        }
    }
}

/// Whether this module lowers handles of `class` (textures and samplers; the other classes are
/// refused by their families' routes).
fn lowered_class(class: HandleClass) -> bool {
    matches!(class, HandleClass::Texture | HandleClass::Sampler)
}

/// The class of handle value `v`, if it is a texture or sampler handle.
fn handle_class(cx: &SelectCx<'_>, v: Value) -> Option<HandleClass> {
    match cx.memory.repr(v)? {
        Repr::Handle { class, .. } if lowered_class(class) => Some(class),
        _ => None,
    }
}

/// The class of texture- or sampler-array pointer `v`.
fn array_class(cx: &SelectCx<'_>, v: Value) -> Option<HandleClass> {
    match cx.memory.repr(v)? {
        Repr::HandleArray { class } if lowered_class(class) => Some(class),
        _ => None,
    }
}

/// The domain of handle value `v` of class `class` (texture or sampler only): whether its
/// static candidates are one, or a heap handle ([`domain_kind`]).
fn handle_domain(cx: &SelectCx<'_>, v: Value, class: HandleClass) -> Result<DomainKind, Error> {
    if !lowered_class(class) {
        return Err(refuse(AccessCause::HandleClass));
    }
    domain_kind(cx, v, class)
}

/// The [`DomainKind`] of `handles::domain` for value `v` and class `class`, without a walk of
/// `v`'s roots: a parameter's or constant's from its one candidate, an instruction's from the table
/// selection read once per handle key before any instruction (`root_sets`).
pub(crate) fn domain_kind(
    cx: &SelectCx<'_>,
    v: Value,
    class: HandleClass,
) -> Result<DomainKind, Error> {
    if let Some(r) = handles::value_candidates(cx.entry, &cx.memory.abi, v, class) {
        return r.map(|c| Domain::Static(c).kind());
    }
    match cx.memory.repr(v) {
        // `handles::domain`'s answer for a handle of another class, dynamic root or not.
        Some(Repr::Handle { class: c, .. }) if c != class => {
            Err(Unsupported::not_implemented(Feature::HandleAsPointer).into())
        }
        Some(Repr::Handle { cands, .. }) => cx
            .root_sets
            .handle(cx.entry, cx.memory, v, class, cands)
            .cloned()
            .unwrap_or_else(|| Err(cx.invariant("a handle's root set was not read"))),
        _ => Err(Unsupported::access(AccessCause::PointerForm).into()),
    }
}

/// The static candidates of handle value `v` of class `class` (texture or sampler only): a walk
/// of its roots, metered (`handles::candidates`).
fn static_candidates(
    cx: &SelectCx<'_>,
    v: Value,
    class: HandleClass,
    m: &mut Meter,
) -> Result<Vec<Candidate>, Error> {
    if !lowered_class(class) {
        return Err(refuse(AccessCause::HandleClass));
    }
    handles::candidates(cx.entry, cx.memory, v, class, m)
}

/// Handle operand `v` of a handle-valued instruction of class `class`.
fn handle_operand(cx: &SelectCx<'_>, v: Value, class: HandleClass) -> Result<HandleOperand, Error> {
    if handles::null_or_undef(cx.entry, v) {
        return Ok(HandleOperand::Const(NULL_HANDLE));
    }
    if matches!(v, Value::Const(_)) {
        // A constexpr sampler's address.
        if !lowered_class(class) {
            return Err(refuse(AccessCause::HandleClass));
        }
        let cands = handles::value_candidates(cx.entry, &cx.memory.abi, v, class)
            .unwrap_or_else(|| Err(cx.invariant("a constant handle without a candidate")))?;
        return match cands.as_slice() {
            [c] => Ok(HandleOperand::Const(c.handle())),
            _ => Err(refuse(AccessCause::ConstantOperand)),
        };
    }
    if cx.param(v).is_none() && handle_class(cx, v) != Some(class) {
        return Err(refuse(AccessCause::HandleUse));
    }
    handle_domain(cx, v, class)?;
    Ok(HandleOperand::Value(operand(cx, v)?))
}

/// The lowered representation of a handle (a `u32` handle index) or a handle-array offset (a
/// `u32` byte offset), `None` for any other value.
pub fn lowered_pointer(cx: &SelectCx<'_>, v: Value) -> Result<Option<DemoteTy>, Error> {
    if array_class(cx, v).is_some() {
        return Ok(Some(DemoteTy::ArenaOffset));
    }
    let Some(class) = handle_class(cx, v) else {
        return Ok(None);
    };
    handle_domain(cx, v, class)?;
    // A phi's incoming constant is a handle only with exactly one candidate of the phi's class
    // ([`plan_phi_constants`]).
    let planned = matches!(v, Value::Inst(p) if cx.families.access.constant_phis.contains(&p));
    if !planned && super::phis::incoming(cx, v)?.is_some_and(|i| i.constant) {
        return Err(refuse(AccessCause::ConstantOperand));
    }
    if holds_id(cx, v) {
        return Ok(Some(IDENTITY_ID));
    }
    Ok(Some(DemoteTy::HandleIndex))
}

/// The element a load of a value of AIR type `ty` (a handle, or a handle word's integer)
/// through handle-array pointer `ptr` of `class` yields.
fn element(
    cx: &SelectCx<'_>,
    ptr: Value,
    ty: crate::air::ir::TypeId,
    class: HandleClass,
    align: Option<crate::air::ir::Align>,
) -> Result<Element, Error> {
    let abi = &cx.memory.abi;
    let mut arrays = Vec::new();
    for root in cx.memory.roots_of(ptr).unwrap_or_default() {
        let Root::Param(p) = root else {
            return Err(cx.invariant("a handle-array load with a root outside its arrays"));
        };
        match abi.absent(*p) {
            Some(c) if c != class => {
                return Err(Unsupported::not_implemented(Feature::HandleAsPointer).into())
            }
            Some(_) => {}
            None => {
                let (pc, first, count) = handles::param_slots(cx.entry, abi, *p)
                    .ok_or_else(|| refuse(AccessCause::HandleUse))?;
                if pc != class {
                    return Err(Unsupported::not_implemented(Feature::HandleAsPointer).into());
                }
                arrays.push((first, count));
                continue;
            }
        }
        // Every element of a removed table is the absent handle, which no slot number is.
        return match cx.memory.roots_of(ptr) {
            Some([_]) => Ok(Element::Handle(handles::ABSENT_HANDLE)),
            _ => Err(refuse(AccessCause::HandleUse)),
        };
    }
    let size = cx
        .memory
        .layouts
        .store_size(ty)
        .and_then(|s| u32::try_from(s).ok())
        .filter(|s| *s > 0)
        .ok_or_else(|| refuse(AccessCause::HandleUse))?;
    // The slots the pointer may name: its offset from the start of the one array it points into,
    // or any slot from the first of its arrays' to the last.
    let range = match arrays.len() {
        1 => cx.memory.offset(ptr).unwrap_or(OffsetRange::Top),
        _ => OffsetRange::Top,
    };
    let mut slots: Option<(u32, u32)> = None;
    for (first, count) in arrays {
        let Some((lo, hi)) = handles::array_elements(range, u64::from(size), count) else {
            continue;
        };
        let at = |k: u32| (first.checked_add(k)).ok_or_else(|| refuse(AccessCause::OffsetWidth));
        let (lo, hi) = (at(lo)?, at(hi)?);
        slots = Some(slots.map_or((lo, hi), |(l, h)| (l.min(lo), h.max(hi))));
    }
    let Some((lo, hi)) = slots else {
        return Ok(Element::Handle(NULL_HANDLE));
    };
    let handle = |n: u32| -> Result<u32, Error> {
        let c = match class {
            HandleClass::Texture => Candidate::Texture(n),
            HandleClass::Sampler => Candidate::Sampler(n),
            _ => return Err(refuse(AccessCause::HandleClass)),
        };
        Ok(c.handle())
    };
    if lo == hi {
        return Ok(Element::Handle(handle(lo)?));
    }
    // The division by the handle size is exact only for an aligned load.
    if align.map_or(1, |a| a.bytes()) < u64::from(size) {
        return Err(refuse(AccessCause::UnderAligned));
    }
    Ok(Element::Dynamic {
        ptr: operand(cx, ptr)?,
        size,
        handle_lo: handle(lo)?,
        lo,
        hi,
    })
}

/// What a planned handle word ([`plan_words`]) is the integer of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleWord {
    /// An element of a handle array of this class.
    Element(HandleClass),
    /// An argument-buffer member's resource id, a heap handle of this class.
    Member(HandleClass),
    /// A merge of a word web's handle words, or the bits of one of its handles, of this class
    /// (`memory::provenance::WordWebs`).
    Joined(HandleClass),
}

/// Plan the function's handle words before any instruction is selected: each plain load of an
/// integer through a handle-array element pointer whose every use is an `inttoptr` round trip
/// (`memory::provenance::round_trip`) that provenance made the element's handle, and each plain
/// integer load through a buffer pointer, or from thread memory that does not forward the pointers
/// stored there, whose every use is an `inttoptr` round trip to a heap
/// texture or sampler of one class (the member it reads is the selection's,
/// `memory::handles::member_load`). The integer (the guest's bits of the handle) is never
/// observed, so the load is the element's handle index, or the member's heap lookup, as a
/// pointer load of it is, and each `inttoptr` a copy of it. A load with any other use stays
/// refused. One pass finds the candidates and one reads every use.
pub fn plan_words(cx: &mut SelectCx<'_>, m: &mut Meter) -> Result<(), Error> {
    let body = cx.body;
    let entry = tree_bytes(1, std::mem::size_of::<(InstId, Option<HandleWord>)>());
    // A member word's class is the first `inttoptr`'s; `None` before one is read.
    let mut words: BTreeMap<InstId, Option<HandleWord>> = BTreeMap::new();
    let mut charged = 0usize;
    let plan = || -> Result<BTreeMap<InstId, HandleWord>, Error> {
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let InstKind::Load {
                ptr,
                volatile: false,
                atomic: None,
                ..
            } = &inst.kind
            else {
                continue;
            };
            if is_ptr_ty(cx, inst.ty) {
                continue;
            }
            // A resource id is an integer as wide as a pointer (`provenance::round_trip`).
            let id_wide = matches!(
                cx.entry.module.types().get(inst.ty),
                Some(crate::air::ir::Type::Int(_))
            ) && cx.memory.layouts.store_size(inst.ty) == Some(8);
            let word = match (array_class(cx, *ptr), cx.memory.repr(*ptr)) {
                (Some(class), _) => Some(HandleWord::Element(class)),
                (None, _) if !id_wide => continue,
                (None, Some(Repr::BufPtr { wide: false, .. })) => None,
                (None, Some(Repr::PrivPtr(_))) if !cx.memory.cells.words.contains_key(&id) => None,
                _ => continue,
            };
            m.charge(entry)?;
            charged += entry;
            words.insert(id, word);
        }
        if words.is_empty() {
            return Ok(BTreeMap::new());
        }
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            // The candidate this instruction round-trips to its handle, if it does.
            let kept = match &inst.kind {
                InstKind::Cast {
                    op: CastOp::IntToPtr,
                    v: Value::Inst(l),
                } => match words.get(l) {
                    Some(word) => {
                        let here = Value::Inst(id);
                        let ptr = crate::memory::provenance::round_trip(
                            cx.entry,
                            &cx.memory.layouts,
                            body,
                            Value::Inst(*l),
                            inst.ty,
                        );
                        let class = handle_class(cx, here);
                        match (ptr, word) {
                            (Some(ptr), Some(HandleWord::Element(c))) => {
                                let same = cx.memory.roots_of(here).is_some()
                                    && cx.memory.roots_of(here) == cx.memory.roots_of(ptr);
                                (same && class == Some(*c)).then_some(*l)
                            }
                            (Some(_), member) => {
                                let heap = handles::heap_handle(cx.memory, here);
                                let agrees = match member {
                                    Some(HandleWord::Member(c)) => heap == Some(*c),
                                    _ => heap.is_some(),
                                };
                                match (agrees, heap) {
                                    (true, Some(c)) => {
                                        words.insert(*l, Some(HandleWord::Member(c)));
                                        Some(*l)
                                    }
                                    _ => None,
                                }
                            }
                            (None, _) => None,
                        }
                    }
                    None => None,
                },
                _ => None,
            };
            inst.kind.for_each_value(|v| {
                if let Value::Inst(l) = v {
                    if kept != Some(l) {
                        words.remove(&l);
                    }
                }
            });
        }
        // A candidate no `inttoptr` read has no class: it is no word.
        Ok(words
            .into_iter()
            .filter_map(|(id, word)| Some((id, word?)))
            .collect())
    };
    let planned = plan();
    m.release(charged);
    cx.families.access.handle_words = planned?;
    plan_webs(cx, m)?;
    plan_sides(cx, m)?;
    plan_phi_constants(cx, m)
}

/// Plan the merges that take static handles beside an argument buffer's
/// (`memory::handles::mixed_handle`): each `select` and `phi` of them, in `AccessPlan::heap_merges`,
/// and each static operand with what its heap handle is made of, in `AccessPlan::heap_sides`. A
/// `freeze` or cast of such a merge is a copy of it, and a load from thread memory reads the heap
/// handle stored there. A static handle stored in thread memory that a heap handle is loaded from
/// is planned as a merge's operand is ([`stored_side`]). Any other instruction that defines such a
/// handle (an `extractvalue`, or the `inttoptr` of merged integers), and an operand whose candidate
/// has no heap handle ([`side_id`]), is `StaticAndHeap`. One pass over the body, and one work unit
/// per operand beside the candidates' walk.
fn plan_sides(cx: &mut SelectCx<'_>, m: &mut Meter) -> Result<(), Error> {
    let body = cx.body;
    let merge = tree_bytes(1, std::mem::size_of::<InstId>());
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        if let InstKind::Store { val, ptr, .. } = &inst.kind {
            stored_side(cx, id, *val, *ptr, m)?;
            continue;
        }
        let Some(class) = handles::mixed_handle(cx.memory, Value::Inst(id)) else {
            continue;
        };
        let operands: Vec<Value> = match &inst.kind {
            InstKind::Select { t, f, .. } => vec![*t, *f],
            InstKind::Phi { incoming, .. } => incoming.iter().map(|(v, _)| *v).collect(),
            InstKind::Freeze(_)
            | InstKind::Cast {
                op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                ..
            }
            | InstKind::Load { .. } => continue,
            InstKind::Cast {
                op: CastOp::IntToPtr,
                v: Value::Inst(l),
            } if cx.memory.cells.words.contains_key(l) => continue,
            _ => return Err(static_and_heap()),
        };
        for v in operands {
            m.tick(1)?;
            plan_side(cx, v, class, m)?;
        }
        m.charge(merge)?;
        cx.families.access.heap_merges.insert(id);
    }
    plan_bits(cx, m)
}

/// Plan the `ptrtoint`s of handles whose every use is a store that writes the handle
/// ([`stored_side`]), in `AccessPlan::handle_bits`. One pass over the body where some store writes
/// one, and one work unit per instruction.
fn plan_bits(cx: &mut SelectCx<'_>, m: &mut Meter) -> Result<(), Error> {
    let access = &cx.families.access;
    if access.data_handles.is_empty() && access.unread_handles.is_empty() {
        return Ok(());
    }
    let body = cx.body;
    let mut bits: BTreeSet<InstId> = BTreeSet::new();
    let mut other: BTreeSet<InstId> = BTreeSet::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let writes = access.data_handles.contains(&id) || access.unread_handles.contains(&id);
        let stored = match &inst.kind {
            InstKind::Store { val, .. } if writes => Some(*val),
            _ => None,
        };
        inst.kind.for_each_value(|v| {
            let Value::Inst(def) = v else { return };
            let cast = body.insts.get(def).map(|i| &i.kind);
            let to_int = CastOp::PtrToInt;
            if matches!(cast, Some(InstKind::Cast { op, .. }) if *op == to_int) {
                match stored == Some(v) {
                    true => bits.insert(def),
                    false => other.insert(def),
                };
            }
        });
    }
    m.charge(tree_bytes(bits.len(), std::mem::size_of::<InstId>()))?;
    cx.families.access.handle_bits = bits.difference(&other).copied().collect();
    Ok(())
}

/// Plan what the heap handle of `v` is made of, when `v` is a static handle of class `class`
/// (`AccessPlan::heap_sides`); whether it is one.
fn plan_side(
    cx: &mut SelectCx<'_>,
    v: Value,
    class: HandleClass,
    m: &mut Meter,
) -> Result<bool, Error> {
    if handles::null_or_undef(cx.entry, v)
        || handles::heap_handle(cx.memory, v).is_some()
        || super::pointer::null_load(cx, v)
    {
        return Ok(false);
    }
    let key = cx
        .values
        .id(v)
        .ok_or_else(|| cx.invariant("a merged handle out of range"))?;
    if cx.families.access.heap_sides.contains_key(&key) {
        return Ok(true);
    }
    let cands = handles::candidates(cx.entry, cx.memory, v, class, m)?;
    let side = tree_bytes(1, std::mem::size_of::<(ValueId, HeapSide)>());
    m.charge(side + cands.len() * std::mem::size_of::<(u32, SideId)>())?;
    let ids = (cands.into_iter())
        .map(|c| {
            let id = match c {
                // A merge that takes it is refused by its group (`HeapGroups`), whose handles are
                // tested for null; a sampling through it alone reads zero, as the null element's.
                Candidate::Absent if class == HandleClass::Texture => SideId::Null,
                c => side_id(cx, c)?,
            };
            Ok((c.handle(), id))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    (cx.families.access.heap_sides).insert(key, HeapSide { class, ids });
    Ok(true)
}

/// Plan the heap handle a sampling reads static texture handle `v` of several slots through, and
/// answer its value, which [`heap_value`] makes one where it is used.
pub fn plan_chosen(cx: &mut SelectCx<'_>, v: Value, m: &mut Meter) -> Result<ValueId, Error> {
    if !plan_side(cx, v, HandleClass::Texture, m)? {
        return Err(cx.invariant("a chosen texture without slots"));
    }
    let id = operand(cx, v)?;
    let access = &mut cx.families.access;
    let made = (access.heap_sides.get(&id)).map_or(0, |side| side.words());
    access.chosen_words = access.chosen_words.saturating_add(made);
    Ok(id)
}

/// The heap handle of texture handle value `v` in the open block: `v` itself where it is one, or
/// what [`plan_chosen`] planned of a static handle of several slots; another lane's while its
/// query is emitted (`EmitCx::lane_handle`).
pub(crate) fn heap_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    v: ValueId,
) -> BResult<SValue> {
    if let Some((_, h)) = cx.lane_handle.filter(|(of, _)| *of == v) {
        return Ok(h);
    }
    match cx.plan.families.access.heap_sides.contains_key(&v) {
        true => {
            let id = emit_side(cx, fb, v, true)?;
            identity_handle(cx, fb, id)
        }
        false if kept(cx, v) => {
            let id = cx.operand(fb, v)?;
            texture_of(cx, fb, v, id)
        }
        false => cx.operand(fb, v),
    }
}

/// Plan the store `at` of handle `val` at `ptr`, where `val` is one: into thread memory that
/// forwards the pointers stored there, a static handle is made a heap one where the loads of the
/// slot read heap handles; into thread memory that holds data, and into device memory, the handle's
/// resource ID is written (`AccessPlan::data_handles`), a texture's into thread memory only where
/// something may read it (`HeapGroups::placed`); one nothing reads is not written
/// (`AccessPlan::unread_handles`). An argument buffer's texture keeps its ID for it ([`keep_id`]).
/// The Metal Shading Language copies a sampler into device memory straight from another argument
/// buffer alone (2.13.1), so the store of a bound or constexpr one stays refused.
fn stored_side(
    cx: &mut SelectCx<'_>,
    at: InstId,
    val: Value,
    ptr: Value,
    m: &mut Meter,
) -> Result<(), Error> {
    if let Some(group) = cx.memory.cells.group(at) {
        let val = cx.memory.cells.bits_of(val).unwrap_or(val);
        let read = cx.families.access.cell_reads.get(&group);
        if let Some(class) = read.and_then(|r| r.heap()) {
            if handle_class(cx, val) == Some(class) {
                plan_side(cx, val, class, m)?;
            }
        }
        return Ok(());
    }
    let device = match cx.memory.repr(ptr) {
        Some(Repr::PrivPtr(_)) => false,
        Some(Repr::BufPtr { .. }) => true,
        _ => return Ok(()),
    };
    let val = handles::stored_handle(cx.entry, cx.memory, cx.body, val).unwrap_or(val);
    let Some(class) = stored_class(cx, val) else {
        return Ok(());
    };
    let entry = tree_bytes(1, std::mem::size_of::<InstId>());
    if class == HandleClass::Texture && !device {
        let groups = crate::lower::texture::heap_groups(cx, m)?;
        if groups.unread(at) {
            m.charge(entry)?;
            cx.families.access.unread_handles.insert(at);
            return Ok(());
        }
        if !groups.placed(at) {
            return Ok(());
        }
    }
    let writes = match handles::heap_handle(cx.memory, val) {
        // Held as its ID wherever it is.
        Some(HandleClass::Sampler) => true,
        Some(_) => keep_id(cx, val, m)?,
        None if device && class == HandleClass::Sampler => false,
        None => plan_side(cx, val, class, m)?,
    };
    if writes {
        m.charge(entry)?;
        cx.families.access.data_handles.insert(at);
    }
    Ok(())
}

/// Hold argument buffers' texture `v` as its resource ID, for a store of it to write, and with it
/// every handle of its group (`HeapGroups`): the loads of its members, and the `phi`s, `select`s and
/// copies that merge them; whether they are. Each is made the heap handle of its ID where an
/// operation uses it ([`heap_value`]). A group one of whose handles is made or kept otherwise (of
/// merged integers, an aggregate's member, or one a pointer cell holds) is not. One work unit per handle
/// of the function and per instruction, once a group.
fn keep_id(cx: &mut SelectCx<'_>, v: Value, m: &mut Meter) -> Result<bool, Error> {
    let Value::Inst(at) = v else {
        return Ok(false);
    };
    let groups = crate::lower::texture::heap_groups(cx, m)?;
    let Some(group) = groups.group(at) else {
        return Ok(false);
    };
    let storage = groups.access(group) == Some(crate::pipeline::sym::ImageAccess::Storage);
    let members: BTreeSet<InstId> = groups.members(group).collect();
    if let Some(kept) = cx.families.access.kept_groups.get(&group) {
        return Ok(*kept);
    }
    let body = cx.body;
    let mut kept = true;
    // The integers that hold only the handles' IDs, which are loaded as integers once those are
    // held.
    let mut words: Vec<InstId> = Vec::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        if let InstKind::Store { val, .. } = &inst.kind {
            let val = cx.memory.cells.bits_of(*val).unwrap_or(*val);
            let member = matches!(val, Value::Inst(val) if members.contains(&val));
            kept &= !member || cx.memory.cells.group(id).is_none();
        }
        if !members.contains(&id) || handles::heap_handle(cx.memory, Value::Inst(id)).is_none() {
            continue;
        }
        kept &= match &inst.kind {
            InstKind::Load { .. } => cx.memory.cells.group(id).is_none(),
            InstKind::Phi { .. } | InstKind::Select { .. } | InstKind::Freeze(_) => true,
            InstKind::Cast {
                op: CastOp::IntToPtr,
                v: Value::Inst(l),
            } => {
                let word = cx.families.access.handle_words.get(l);
                words.extend(word.is_some().then_some(*l));
                !cx.memory.cells.words.contains_key(l)
                    && matches!(word, None | Some(HandleWord::Member(_)))
                    && handles::member_load(cx.entry, cx.memory, body, inst).is_some()
            }
            InstKind::Cast { op, .. } => {
                matches!(op, CastOp::Bitcast | CastOp::AddrSpaceCast)
            }
            _ => false,
        };
    }
    let bytes = tree_bytes(1, std::mem::size_of::<(u32, bool)>())
        + match kept {
            true => tree_bytes(members.len(), 2 * std::mem::size_of::<InstId>()),
            false => 0,
        };
    m.charge(bytes)?;
    cx.families.access.kept_groups.insert(group, kept);
    if kept {
        for l in words {
            cx.families.access.handle_words.remove(&l);
        }
        for id in members {
            if handles::heap_handle(cx.memory, Value::Inst(id)).is_none() {
                continue;
            }
            cx.families.access.kept_ids.insert(id);
            // A null handle beside them is the nil ID.
            if let Some(InstKind::Phi { incoming, .. }) = body.insts.get(id).map(|i| &i.kind) {
                for (v, _) in incoming {
                    m.tick(1)?;
                    if matches!(v, Value::Inst(_))
                        && handles::is_null_handle(cx.entry, cx.memory, *v)
                        && plan_side(cx, *v, HandleClass::Texture, m)?
                    {
                        cx.families.access.heap_merges.insert(id);
                    }
                }
            }
            if storage && cx.inputs.alias_handles {
                let v = (cx.values.id(Value::Inst(id)))
                    .ok_or_else(|| cx.invariant("a held handle out of range"))?;
                cx.families.access.stored_handles.insert(v);
            }
        }
    }
    Ok(kept)
}

/// The class of handle `v`, a constexpr sampler's address included.
fn stored_class(cx: &SelectCx<'_>, v: Value) -> Option<HandleClass> {
    use crate::air::ir::Const;
    let Value::Const(c) = v else {
        return handle_class(cx, v);
    };
    match cx.entry.module.consts().get(c).map(|k| &k.value) {
        Some(Const::GlobalAddr(g)) => (cx.entry.static_samplers.iter())
            .any(|(s, _)| s == g)
            .then_some(HandleClass::Sampler),
        _ => None,
    }
}

/// The refusal of a static candidate merged with an argument buffer's handle where none is made one
/// ([`plan_sides`]).
fn static_and_heap() -> Error {
    Unsupported::argument_buffer(ArgumentBufferCause::StaticAndHeap).into()
}

/// What the heap handle of static candidate `c` is made of. A sampler's is noted for
/// `lower::sampler::finish`, which pushes a constexpr one's index for the uses the function makes of
/// argument buffers' samplers. The absent handle has none, nor has a constexpr sampler whose state
/// no [`SamplerWord`](crate::metal::sampler::SamplerWord) holds.
fn side_id(cx: &mut SelectCx<'_>, c: Candidate) -> Result<SideId, Error> {
    Ok(match c {
        Candidate::Null => SideId::Null,
        Candidate::Texture(index) => SideId::Slot(SlotRef {
            stage: cx.stage,
            class: SlotClass::Texture,
            index,
        }),
        Candidate::Sampler(index) => {
            cx.families.sampler.merged_slots.insert(index);
            SideId::Slot(SlotRef {
                stage: cx.stage,
                class: SlotClass::Sampler,
                index,
            })
        }
        Candidate::Constexpr { .. } => {
            let (words, word) =
                crate::lower::sampler::argument_form(cx, c)?.ok_or_else(static_and_heap)?;
            cx.families.sampler.merged_constexprs.insert(words, None);
            SideId::Constexpr {
                words,
                word: word.0,
            }
        }
        Candidate::Absent => return Err(static_and_heap()),
    })
}

/// Operand `v` of merge `at` of handles of class `class`: a static handle a mixed merge takes is
/// made a heap one ([`plan_sides`]).
fn merge_operand(
    cx: &SelectCx<'_>,
    at: InstId,
    v: Value,
    class: HandleClass,
) -> Result<HandleOperand, Error> {
    let access = &cx.families.access;
    if access.heap_merges.contains(&at) && !handles::null_or_undef(cx.entry, v) {
        let side = (cx.values.id(v)).and_then(|id| Some((id, access.heap_sides.get(&id)?)));
        if let Some((id, side)) = side {
            return Ok(HandleOperand::Side(id, side.ids.len() as u32));
        }
    }
    handle_operand(cx, v, class)
}

/// The heap handle of static handle `v` in the open block ([`plan_sides`]): its one candidate's, or
/// the one its handle index names; or, `bare`, the resource ID that handle is made of.
pub(super) fn emit_side(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    v: ValueId,
    bare: bool,
) -> BResult<SValue> {
    let Some(side) = cx.plan.families.access.heap_sides.get(&v).cloned() else {
        return Err(cx.fail("a merged handle's side is not planned"));
    };
    let mut made = None;
    for (handle, id) in side.ids {
        let one = emit_side_id(cx, fb, side.class, bare, id)?;
        made = Some(match made {
            // The handle is one of the candidates', so the first is every other value's.
            None => one,
            Some(other) => {
                let h = cx.operand(fb, v)?;
                let k = fb.u32_value(handle)?;
                let is = fb.binary(BinOp::IEqual, h, k)?;
                fb.select(is, one, other)?
            }
        });
    }
    made.ok_or_else(|| cx.fail("a merged handle's side without a candidate"))
}

/// The heap handle of class `class` made of `id`, as one loaded from an argument buffer is made of
/// the ID it holds. A sampler's is its resource ID, so `bare` changes a texture's alone: its ID as
/// the slot's is, every index of a texture in it, for the load that makes the handle of it.
fn emit_side_id(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    class: HandleClass,
    bare: bool,
    id: SideId,
) -> BResult<SValue> {
    let texture = class == HandleClass::Texture;
    match id {
        SideId::Null if texture && !bare => fb.u32_value(NULL_HANDLE),
        SideId::Null => HandleOperand::NullId.emit(cx, fb),
        SideId::Slot(slot) => {
            let id = cx.push_field(fb, PushField::SlotGuestBase(slot))?;
            match (texture, bare) {
                (true, true) => Ok(id),
                (true, false) => identity_handle(cx, fb, id),
                (false, _) => identity_sampler_id(fb, id),
            }
        }
        SideId::Constexpr { words, word } => {
            let pushed = (cx.plan.families.sampler.merged_constexprs.get(&words)).copied();
            let Some(pushed) = pushed.flatten() else {
                return Err(cx.fail("a merged constexpr sampler without its pushed index"));
            };
            let index = cx.push_field(fb, PushField::ConstexprSampler(pushed))?;
            let word = fb.u32_value(word)?;
            let ty = id_type(fb.module())?;
            fb.composite_construct(ty, &[index, word])
        }
    }
}

/// Plan the word webs (`memory::provenance::WordWebs`, handles copied as integers and merged as
/// integers) whose every handle is one class's: provenance made each sink one of the handles its
/// web's sources hold, and here every sink is a handle of that class, every load reads an element
/// of a handle array of it, every `ptrtoint` converts a handle of it, and every constant
/// `ptrtoint` a constant handle of it with exactly one candidate. The integers are never
/// observed, so each load is its element's handle index ([`HandleWord::Element`]), each merge
/// and `ptrtoint` the handle index of the branch taken ([`HandleWord::Joined`]), each constant
/// its handle's index (`AccessPlan::handle_constants`), and each sink a copy. Any other web stays
/// refused where its instructions are selected. One pass reads the sinks, one the other members,
/// and one the constants.
fn plan_webs(cx: &mut SelectCx<'_>, m: &mut Meter) -> Result<(), Error> {
    use crate::memory::provenance::{Root, WordMember, WordSource};
    let memory = cx.memory;
    let webs = &memory.words;
    let n = webs.count() as usize;
    if n == 0 {
        return Ok(());
    }
    // By web: the class every member read so far agrees on, `Err` once one does not.
    let mut class: Vec<Result<Option<HandleClass>, ()>> = Vec::new();
    m.reserve_exact(&mut class, n)?;
    class.resize(n, Ok(None));
    let bytes = class.capacity() * std::mem::size_of::<Result<Option<HandleClass>, ()>>();
    let mut constants: Vec<(u32, crate::air::ir::ConstId, u32)> = Vec::new();
    let mut constant_bytes = 0usize;
    let planned = (|| {
        let agree = |slot: &mut Result<Option<HandleClass>, ()>, c: Option<HandleClass>| {
            *slot = match (*slot, c) {
                (Ok(None), Some(c)) => Ok(Some(c)),
                (Ok(Some(k)), Some(c)) if k == c => Ok(Some(k)),
                _ => Err(()),
            };
        };
        // The sinks name the class: each a handle whose roots provenance read from its sources.
        for &(id, w, kind) in webs.members() {
            m.tick(1)?;
            if kind != WordMember::Sink {
                continue;
            }
            let here = Value::Inst(id);
            let held = cx
                .memory
                .roots_of(here)
                .is_some_and(|r| !r.contains(&Root::Dynamic));
            if let Some(slot) = class.get_mut(w as usize) {
                agree(slot, handle_class(cx, here).filter(|_| held));
            }
        }
        for &(id, w, kind) in webs.members() {
            m.tick(1)?;
            let Some(Ok(Some(c))) = class.get(w as usize).copied() else {
                continue;
            };
            let Some(inst) = cx.body.insts.get(id) else {
                return Err(cx.invariant("a word web member out of range"));
            };
            let holds = match (kind, &inst.kind) {
                (WordMember::Load, InstKind::Load { ptr, .. }) => array_class(cx, *ptr) == Some(c),
                (WordMember::Bits, InstKind::Cast { v, .. }) => handle_operand(cx, *v, c).is_ok(),
                (WordMember::Merge | WordMember::Sink, _) => true,
                _ => false,
            };
            if !holds {
                if let Some(slot) = class.get_mut(w as usize) {
                    *slot = Err(());
                }
            }
        }
        for w in 0..webs.count() {
            for &(_, s) in webs.sources(w) {
                m.tick(1)?;
                let WordSource::Bits {
                    ptr,
                    expr: Some(expr),
                } = s
                else {
                    continue;
                };
                let Some(Ok(Some(c))) = class.get(w as usize).copied() else {
                    continue;
                };
                match handle_operand(cx, ptr, c) {
                    Ok(HandleOperand::Const(h)) => {
                        crate::memory::provenance::grow_working(
                            &mut constants,
                            1,
                            &mut constant_bytes,
                            m,
                        )?;
                        constants.push((w, expr, h));
                    }
                    _ => {
                        if let Some(slot) = class.get_mut(w as usize) {
                            *slot = Err(());
                        }
                    }
                }
            }
        }
        let entry = tree_bytes(1, std::mem::size_of::<(InstId, HandleWord)>());
        for &(id, w, kind) in webs.members() {
            m.tick(1)?;
            let Some(Ok(Some(c))) = class.get(w as usize).copied() else {
                continue;
            };
            let word = match kind {
                WordMember::Load => HandleWord::Element(c),
                WordMember::Merge | WordMember::Bits => HandleWord::Joined(c),
                WordMember::Sink => continue,
            };
            if !cx.families.access.handle_words.contains_key(&id) {
                m.charge(entry)?;
            }
            cx.families.access.handle_words.insert(id, word);
        }
        let entry = tree_bytes(1, std::mem::size_of::<(crate::air::ir::ConstId, u32)>());
        for &(w, expr, h) in &constants {
            m.tick(1)?;
            if !matches!(class.get(w as usize), Some(Ok(Some(_)))) {
                continue;
            }
            if !cx.families.access.handle_constants.contains_key(&expr) {
                m.charge(entry)?;
            }
            cx.families.access.handle_constants.insert(expr, h);
        }
        Ok(())
    })();
    m.release(bytes.saturating_add(constant_bytes));
    planned
}

/// Plan the constant incoming values of the function's handle phis: a handle phi takes a constant
/// in only when the constant has exactly one candidate of the phi's class (`memory::handles`'
/// `value_candidates`), the null handle or a constexpr sampler's; under the identity domains an
/// argument buffer's sampler, held as its resource ID, takes the null one, the nil ID, and a
/// constexpr one as [`plan_sides`] planned it. A
/// phi whose every constant is one is in `AccessPlan::constant_phis`, each non-null constant's
/// handle index in `AccessPlan::handle_constants`, and the phi's incoming edge materializes it
/// ([`phi_constant`]); any other phi with a constant incoming value is refused
/// ([`lowered_pointer`]). One pass over the phis.
fn plan_phi_constants(cx: &mut SelectCx<'_>, m: &mut Meter) -> Result<(), Error> {
    let body = cx.body;
    let entry = tree_bytes(1, std::mem::size_of::<InstId>());
    let constant = tree_bytes(1, std::mem::size_of::<(crate::air::ir::ConstId, u32)>());
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Phi { incoming, .. } = &inst.kind else {
            continue;
        };
        let here = Value::Inst(id);
        if !incoming.iter().any(|(v, _)| matches!(v, Value::Const(_))) {
            continue;
        }
        let Some(class) = handle_class(cx, here) else {
            continue;
        };
        let identity = holds_id(cx, here);
        let mut all = true;
        for (v, _) in incoming.iter() {
            m.tick(1)?;
            let Value::Const(c) = v else { continue };
            if handles::null_or_undef(cx.entry, *v) {
                continue;
            }
            // A constexpr sampler beside an argument buffer's ([`plan_sides`]).
            if cx.families.access.heap_merges.contains(&id) {
                continue;
            }
            let one = match handles::value_candidates(cx.entry, &cx.memory.abi, *v, class) {
                Some(Ok(cands)) if !identity => match cands.as_slice() {
                    [k] => Some(k.handle()),
                    _ => None,
                },
                _ => None,
            };
            match one {
                Some(h) => {
                    if !cx.families.access.handle_constants.contains_key(c) {
                        m.charge(constant)?;
                    }
                    cx.families.access.handle_constants.insert(*c, h);
                }
                None => all = false,
            }
        }
        if all {
            m.charge(entry)?;
            cx.families.access.constant_phis.insert(id);
        }
    }
    Ok(())
}

/// The value phi `phi` (a handle phi, or a handle word's) takes on its incoming edge from constant
/// `src`, as [`plan_phi_constants`] and [`plan_webs`] planned it: the null handle (the nil
/// resource ID for an argument buffer's sampler under the identity domains), or a constant
/// handle's index; and from a sampler loaded through the null pointer
/// ([`HandleStrategy::NullLoad`]) into an argument buffer's sampler's phi, the nil ID; and from a
/// static handle into a phi of argument buffers' handles, its heap handle ([`plan_sides`]). `None`
/// for any other phi or incoming value.
pub fn phi_constant(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    phi: ValueId,
    src: ValueId,
) -> BResult<Option<SValue>> {
    let access = &cx.plan.families.access;
    if matches!(cx.plan.values.value(phi), Some(Value::Inst(p)) if access.heap_merges.contains(&p))
        && access.heap_sides.contains_key(&src)
    {
        return emit_side(cx, fb, src, kept(cx, phi)).map(Some);
    }
    let ty = super::pointer::phi_ty(cx, phi);
    if matches!(
        cx.plan.strategy(src),
        Some(crate::lower::strategy::Strategy::Access(
            super::AccessStrategy::Handle(HandleStrategy::NullLoad)
        ))
    ) {
        return match ty {
            Some(t) if t == IDENTITY_ID => Ok(Some(HandleOperand::NullId.emit(cx, fb)?)),
            _ => Ok(None),
        };
    }
    let Some(v @ Value::Const(c)) = cx.plan.values.value(src) else {
        return Ok(None);
    };
    let null = handles::null_or_undef(cx.entry, v);
    let handle = match cx.plan.families.access.handle_constants.get(&c) {
        _ if null => NULL_HANDLE,
        Some(h) => *h,
        None => return Ok(None),
    };
    match ty {
        Some(DemoteTy::HandleIndex) => Ok(Some(fb.u32_value(handle)?)),
        Some(t) if t == IDENTITY_ID && null => Ok(Some(HandleOperand::NullId.emit(cx, fb)?)),
        _ => Ok(None),
    }
}

/// Whether `v` is a planned handle word ([`plan_words`]): held as its handle index.
pub fn is_word(plan: &super::AccessPlan, v: Value) -> bool {
    matches!(v, Value::Inst(l) if plan.handle_words.contains_key(&l))
}

/// The class of the word web planned word `v` merges, or whose handle's bits it is
/// ([`HandleWord::Joined`]).
fn joined_word(plan: &super::AccessPlan, v: Value) -> Option<HandleClass> {
    match v {
        Value::Inst(l) => match plan.handle_words.get(&l) {
            Some(HandleWord::Joined(class)) => Some(*class),
            _ => None,
        },
        _ => None,
    }
}

/// Operand `v` of a merge of a planned word web: a handle word's handle index, or a constant
/// handle's (`AccessPlan::handle_constants`).
fn word_operand(cx: &SelectCx<'_>, v: Value) -> Result<HandleOperand, Error> {
    if is_word(&cx.families.access, v) {
        return Ok(HandleOperand::Value(operand(cx, v)?));
    }
    match v {
        Value::Const(c) => cx
            .families
            .access
            .handle_constants
            .get(&c)
            .map(|h| HandleOperand::Const(*h))
            .ok_or_else(|| refuse(AccessCause::ConstantOperand)),
        _ => Err(refuse(AccessCause::HandleUse)),
    }
}

/// The class of the heap handle planned word `v` is the resource id of ([`HandleWord::Member`]).
fn member_word(plan: &super::AccessPlan, v: Value) -> Option<HandleClass> {
    match v {
        Value::Inst(l) => match plan.handle_words.get(&l) {
            Some(HandleWord::Member(class)) => Some(*class),
            _ => None,
        },
        _ => None,
    }
}

/// The class of the heap handle the load `v` reads: a handle word's ([`member_word`]), or its
/// result's class `result` where that is a heap handle.
fn loaded_class(
    cx: &SelectCx<'_>,
    v: Value,
    result: Option<HandleClass>,
) -> Result<Option<HandleClass>, Error> {
    Ok(match (member_word(&cx.families.access, v), result) {
        (Some(class), _) => Some(class),
        (None, Some(class)) if handle_domain(cx, v, class)? == DomainKind::Heap => Some(class),
        _ => None,
    })
}

/// Select the handle strategy of `inst`, or `None` when it involves no handle or handle array.
pub fn select(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
    m: &mut Meter,
) -> Result<Option<HandleStrategy>, Error> {
    let here = Value::Inst(at);
    let result = handle_class(cx, here);
    let array = array_class(cx, here);
    let joined = joined_word(&cx.families.access, here);
    Ok(Some(match &inst.kind {
        // A handle stored in device memory: an argument buffer's member the program writes.
        InstKind::Store {
            val,
            ptr,
            align,
            volatile: false,
            atomic: None,
        } if cx.families.access.data_handles.contains(&at) => {
            let val = handles::stored_handle(cx.entry, cx.memory, cx.body, *val).unwrap_or(*val);
            let v = operand(cx, val)?;
            let value = match cx.families.access.heap_sides.get(&v) {
                Some(side) => HandleOperand::SideId(v, side.ids.len() as u32),
                None => HandleOperand::Value(v),
            };
            let leaf = super::cell::leaf(super::cell::Encoding::Pair, *align);
            let to = Box::new(dynamic::source(cx, *ptr, leaf, (true, false), m)?);
            HandleStrategy::Store { to, value }
        }
        // A merge of a word web's handle words, or the bits of one of its handles: the handle
        // index of the branch taken ([`plan_words`]).
        InstKind::Select { c, t, f, .. } if joined.is_some() => {
            let c = match c {
                Value::Const(_) => return Err(refuse(AccessCause::ConstantCondition)),
                c => operand(cx, *c)?,
            };
            HandleStrategy::Select {
                c,
                t: word_operand(cx, *t)?,
                f: word_operand(cx, *f)?,
            }
        }
        InstKind::Freeze(v) if joined.is_some() => HandleStrategy::Copy {
            of: word_operand(cx, *v)?,
        },
        InstKind::Cast {
            op: CastOp::PtrToInt,
            v,
        } if joined.is_some() => {
            let class = joined.ok_or_else(|| refuse(AccessCause::HandleUse))?;
            HandleStrategy::Copy {
                of: handle_operand(cx, *v, class)?,
            }
        }
        InstKind::Gep {
            src_ty,
            base,
            indices,
            ..
        } if array.is_some() => {
            if array_class(cx, *base) != array {
                return Err(refuse(AccessCause::HandleUse));
            }
            let base = operand(cx, *base)?;
            let (konst, terms) = super::gep_offset(cx, *src_ty, indices)?;
            HandleStrategy::ArrayGep { base, konst, terms }
        }
        InstKind::Cast {
            op: CastOp::Bitcast | CastOp::AddrSpaceCast,
            v,
        }
        | InstKind::Freeze(v)
            if is_ptr_ty(cx, inst.ty) && (result.is_some() || array.is_some()) =>
        {
            let of = match (result, array) {
                (Some(class), _) => handle_operand(cx, *v, class)?,
                (None, class) if array_class(cx, *v) == class => {
                    HandleOperand::Value(operand(cx, *v)?)
                }
                _ => return Err(refuse(AccessCause::HandleUse)),
            };
            HandleStrategy::Copy { of }
        }
        InstKind::Select { c, t, f, .. } if result.is_some() || array.is_some() => {
            let c = match c {
                Value::Const(_) => return Err(refuse(AccessCause::ConstantCondition)),
                c => operand(cx, *c)?,
            };
            let (t, f) = match (result, array) {
                // A handle held as its resource ID takes the nil ID for a null operand, and a
                // slot's ID for the slot's.
                (Some(class), _) if holds_id(cx, here) => {
                    let id = |v: Value| match merge_operand(cx, at, v, class)? {
                        // A sampler loaded through the null pointer: the nil ID.
                        _ if super::pointer::null_load(cx, v) => Ok(HandleOperand::NullId),
                        _ if handles::is_null_handle(cx.entry, cx.memory, v) => {
                            Ok(HandleOperand::NullId)
                        }
                        HandleOperand::Side(v, n) => Ok(HandleOperand::SideId(v, n)),
                        HandleOperand::Const(NULL_HANDLE) => Ok(HandleOperand::NullId),
                        HandleOperand::Const(_) => Err(refuse(AccessCause::ConstantOperand)),
                        op => Ok(op),
                    };
                    (id(*t)?, id(*f)?)
                }
                (Some(class), _) => (
                    merge_operand(cx, at, *t, class)?,
                    merge_operand(cx, at, *f, class)?,
                ),
                (None, class) if array_class(cx, *t) == class && array_class(cx, *f) == class => (
                    HandleOperand::Value(operand(cx, *t)?),
                    HandleOperand::Value(operand(cx, *f)?),
                ),
                _ => return Err(refuse(AccessCause::HandleUse)),
            };
            HandleStrategy::Select { c, t, f }
        }
        InstKind::Load {
            ptr,
            align,
            volatile: false,
            atomic: None,
            ..
        } if array_class(cx, *ptr).is_some() => {
            let class = array_class(cx, *ptr).ok_or_else(|| refuse(AccessCause::HandleUse))?;
            // A handle, or a handle word's integer.
            if result != Some(class) && !is_word(&cx.families.access, here) {
                return Err(refuse(AccessCause::HandleUse));
            }
            HandleStrategy::Load(element(cx, *ptr, inst.ty, class, *align)?)
        }
        // The `inttoptr` of a handle word is its handle.
        InstKind::Cast {
            op: CastOp::IntToPtr,
            v,
        } if result.is_some() && is_word(&cx.families.access, *v) => HandleStrategy::Copy {
            of: HandleOperand::Value(operand(cx, *v)?),
        },
        // The `inttoptr` of a resource ID loaded as an integer with other uses (a store of it).
        InstKind::Cast {
            op: CastOp::IntToPtr,
            v: v @ Value::Inst(l),
        } if handles::heap_handle(cx.memory, here).is_some()
            && !cx.memory.cells.words.contains_key(l)
            && crate::memory::provenance::round_trip(
                cx.entry,
                &cx.memory.layouts,
                cx.body,
                *v,
                inst.ty,
            )
            .is_some() =>
        {
            let class = result.ok_or_else(|| refuse(AccessCause::HandleUse))?;
            if let Some((ptr, bytes)) = handles::member_load(cx.entry, cx.memory, cx.body, inst) {
                handles::member_access(cx.entry, cx.memory, cx.body, ptr, bytes, class, m)?;
            }
            if cx.inputs.alias_handles && class == HandleClass::Texture {
                note_stored(cx, at, m)?;
            }
            HandleStrategy::OfInteger(class, operand(cx, *v)?)
        }
        // A heap handle, or an argument-buffer member's resource id loaded as an integer whose every
        // use is an `inttoptr` to it.
        InstKind::Load {
            ptr,
            align,
            volatile: false,
            atomic: None,
            ..
        } if loaded_class(cx, here, result)?.is_some() => {
            let class =
                loaded_class(cx, here, result)?.ok_or_else(|| refuse(AccessCause::HandleUse))?;
            if cx.inputs.alias_handles && class == HandleClass::Texture {
                note_stored(cx, at, m)?;
            }
            HandleStrategy::Lookup(class, Box::new(lookup(cx, *ptr, *align, class, m)?))
        }
        // A handle loaded through a buffer pointer that can only be null, or the integer round
        // trip of such a load: provenance makes it the null handle alone.
        InstKind::Load {
            volatile: false,
            atomic: None,
            ..
        }
        | InstKind::Cast {
            op: CastOp::IntToPtr,
            ..
        } if result.is_some() && super::pointer::null_load(cx, here) => HandleStrategy::NullLoad,
        InstKind::Load { ptr, .. } if result.is_some() => {
            // A handle loaded from memory otherwise: an atomic load of an argument-buffer
            // member, or a handle kept in a threadgroup object. A
            // volatile load is selected as its plain twin (`access::volatile_form`) and never
            // reaches this arm.
            let space = cx
                .value_ty(*ptr)
                .and_then(|t| cx.entry.module.types().ptr_space(t));
            return Err(match space {
                Some(AddrSpace::Device | AddrSpace::Constant) => {
                    Unsupported::argument_buffer(ArgumentBufferCause::MemoryLoadForm).into()
                }
                _ => refuse(AccessCause::HandleUse),
            });
        }
        _ => {
            // Any other access-family instruction on a handle has no model.
            let mut touches = result.is_some() || array.is_some();
            inst.kind.for_each_value(|v| {
                touches |= handle_class(cx, v).is_some() || array_class(cx, v).is_some()
            });
            if touches {
                return Err(refuse(AccessCause::HandleUse));
            }
            return Ok(None);
        }
    }))
}

/// Note the texture handle load `at` reads where it is a storage image's
/// (`AccessPlan::stored_handles`), under `LoweringInputs::alias_handles`. `StaticAndHeap` where no
/// group of handles is the load's, whose texture's format the function then could not tell.
fn note_stored(cx: &mut SelectCx<'_>, at: InstId, m: &mut Meter) -> Result<(), Error> {
    let body = cx.body;
    let groups = crate::lower::texture::heap_groups(cx, m)?;
    let access = groups.loaded(body, at).ok_or_else(static_and_heap)?;
    if access == crate::pipeline::sym::ImageAccess::Storage {
        let id = (cx.values.id(Value::Inst(at)))
            .ok_or_else(|| cx.invariant("a handle load out of range"))?;
        m.charge(tree_bytes(1, std::mem::size_of::<ValueId>()))?;
        cx.families.access.stored_handles.insert(id);
    }
    Ok(())
}

/// The handle `vid` of class `class` whose resource ID `id` was loaded.
fn loaded(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    class: HandleClass,
    id: SValue,
) -> BResult<SValue> {
    match class {
        HandleClass::Sampler => identity_sampler_id(fb, id),
        // `heap_value` makes the handle of it where it is used.
        _ if kept(cx, vid) => Ok(id),
        _ => texture_of(cx, fb, vid, id),
    }
}

/// The heap handle of texture `vid`, whose resource ID is `id`.
fn texture_of(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    id: SValue,
) -> BResult<SValue> {
    let h = identity_handle(cx, fb, id)?;
    let access = &cx.plan.families.access;
    match access.heap_aliased && access.stored_handles.contains(&vid) {
        true => crate::lower::texture::alias::marked(cx, fb, id, h),
        false => Ok(h),
    }
}

/// Whether the handle `v` is an argument buffer's texture held as its resource ID (the emitter's
/// view of [`holds_id`]).
fn kept(cx: &EmitCx<'_>, v: ValueId) -> bool {
    matches!(cx.plan.values.value(v), Some(Value::Inst(id))
        if cx.plan.families.access.kept_ids.contains(&id))
}

/// The resource-id load of a heap handle of class `class` through buffer pointer `ptr` (the
/// argument buffer's member) or thread pointer `ptr`: two words, contained like any leaf access
/// there. The ID is the handle: its index is the element of the set-1 arrays (`identity_handle`,
/// `identity_sampler_id`).
fn lookup(
    cx: &mut SelectCx<'_>,
    ptr: Value,
    align: Option<crate::air::ir::Align>,
    class: HandleClass,
    m: &mut Meter,
) -> Result<Source, Error> {
    let bytes = align.map_or(1, |a| a.bytes());
    handles::member_access(cx.entry, cx.memory, cx.body, ptr, bytes, class, m)?;
    let leaf = super::cell::leaf(super::cell::Encoding::Pair, align);
    if matches!(cx.memory.repr(ptr), Some(Repr::PrivPtr(_))) {
        return super::cell::id_access(cx, ptr, align).map(Source::Arena);
    }
    dynamic::source(cx, ptr, leaf, (false, false), m)
}

/// The words of a heap handle load besides its id's access: the id's two words and their
/// handle's arithmetic (`OpCompositeExtract` of 5 words each, and the rest's).
const LOOKUP_CALL_WORDS: u32 = 24;

/// Emit handle strategy `s`, defining value `vid`.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    s: &HandleStrategy,
) -> BResult<()> {
    let r = match s {
        HandleStrategy::ArrayGep { base, konst, terms } => {
            let base = cx.operand(fb, *base)?;
            super::emit::gep_offset(cx, fb, base, (*konst, terms), None)?
        }
        HandleStrategy::Copy { of } => of.emit(cx, fb)?,
        HandleStrategy::Select { c, t, f } => {
            let c = cx.operand(fb, *c)?;
            let t = t.emit(cx, fb)?;
            let f = f.emit(cx, fb)?;
            fb.select(c, t, f)?
        }
        HandleStrategy::Load(Element::Handle(h)) => fb.u32_value(*h)?,
        HandleStrategy::NullLoad => fb.u32_value(NULL_HANDLE)?,
        HandleStrategy::Load(Element::Dynamic {
            ptr,
            size,
            handle_lo,
            lo,
            hi,
        }) => {
            let off = cx.operand(fb, *ptr)?;
            super::emit::table_entry(fb, off, *size, (*handle_lo, [*lo, *hi]))?
        }
        HandleStrategy::Store { to, value } => {
            let id = value.emit(cx, fb)?;
            dynamic::emit_source(cx, fb, to, Some(id))?;
            return Ok(());
        }
        HandleStrategy::Lookup(class, a) => {
            let id = dynamic::emit_word(cx, fb, a)?;
            loaded(cx, fb, vid, *class, id)?
        }
        HandleStrategy::OfInteger(class, v) => {
            let bits = cx.operand(fb, *v)?;
            let ty = id_type(fb.module())?;
            let id = fb.convert(ConvOp::Bitcast, bits, ty)?;
            loaded(cx, fb, vid, *class, id)?
        }
    };
    cx.define(vid, r);
    Ok(())
}

/// The handle of a texture whose resource ID `id` (`uvec2`, low word
/// first) an argument buffer holds (`docs/RESOURCE-ID.md`): the id's index masked
/// below the set-1 image arrays' length (`pipeline::link::IDENTITY_TEXTURES`, a power of two), the
/// element of those arrays (0, nil, the null descriptor), with the word's missing-alpha bit
/// (`TextureWord::OUT_OF_BOUNDS_ALPHA_ONE`) moved to `HANDLE_ALPHA_ONE` where the function's
/// handles carry it (`memory::handles::Lookup::Flagged`), and the word's low bits
/// above the index where the function reads an argument buffer's texture through a sampler, whose
/// border texels they hold (`AccessPlan::heap_border`), or samples, gathers or reads an argument
/// buffer's texture as a `float` sampled image, with `lower::texture::extended_unorm`'s
/// `HANDLE_EXTENDED` where the word names a format held as UNORM codes, and
/// `lower::texture::planes::HANDLE_PLANES` beside it for `RGB10A8_2P_XR10`
/// (`AccessPlan::marks_handles`), or reaches an argument buffer's texture
/// buffer held as words and its stage's `SpecKey::TexelBufferWords` holds
/// (`lower::texture::HANDLE_WORD`). The program writes the ID, so
/// the mask keeps any value it holds inside the arrays: a bad ID reads the element at its masked
/// index. The admission allows no other form (`select::identity_admits`).
fn identity_handle(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    id: SValue,
) -> BResult<SValue> {
    use crate::metal::resource_word::TextureWord;
    let low = fb.composite_extract(id, &[0])?;
    let mask = fb.u32_value(crate::pipeline::link::IDENTITY_TEXTURES - 1)?;
    let index = fb.binary(BinOp::BitwiseAnd, low, mask)?;
    let h = match cx.plan.families.access.lookup() {
        handles::Lookup::Element => index,
        handles::Lookup::Flagged => {
            let word = fb.composite_extract(id, &[1])?;
            let shift = handles::HANDLE_ALPHA_ONE.trailing_zeros()
                - TextureWord::OUT_OF_BOUNDS_ALPHA_ONE.trailing_zeros();
            let shift = fb.u32_value(shift)?;
            let moved = fb.binary(BinOp::ShiftLeftLogical, word, shift)?;
            let bit = fb.u32_value(handles::HANDLE_ALPHA_ONE)?;
            let alpha = fb.binary(BinOp::BitwiseAnd, moved, bit)?;
            fb.binary(BinOp::BitwiseOr, index, alpha)?
        }
    };
    // Where the function reads an argument buffer's texture through a sampler, samples, gathers or
    // reads one as a `float` sampled image, or reaches an argument buffer's texture buffer held as
    // words, the word's low bits, which the heap accesses mask off.
    let extended = cx.plan.families.access.marks_handles();
    let border = cx.plan.families.access.heap_border || extended;
    let h = match border || cx.plan.families.texture.words.heap {
        true => {
            use crate::lower::texture::{HANDLE_WORD, HANDLE_WORD_SHIFT};
            let word = fb.composite_extract(id, &[1])?;
            let bits = fb.u32_value(HANDLE_WORD)?;
            let low = fb.binary(BinOp::BitwiseAnd, word, bits)?;
            let shift = fb.u32_value(HANDLE_WORD_SHIFT)?;
            let carried = fb.binary(BinOp::ShiftLeftLogical, low, shift)?;
            // For the words alone, only where the stage's `SpecKey::TexelBufferWords` holds.
            let carried = match border {
                true => carried,
                false => {
                    let gate = crate::lower::texture::words_gate(cx, fb)?;
                    let none = fb.u32_value(0)?;
                    fb.select(gate, carried, none)?
                }
            };
            fb.binary(BinOp::BitwiseOr, h, carried)?
        }
        false => h,
    };
    // Where the function maps an argument buffer's extended-range texture's codes, whether the
    // word names such a format, and `RGB10A8_2P_XR10`'s plane mark beside it, and under
    // `LoweringInputs::xr_srgb_handles` `BGR10_XR_sRGB`'s marks
    // (`lower::texture::extended_unorm::handle_marks`).
    let h = match extended {
        true => {
            use crate::metal::resource_word::TextureWord;
            let word = fb.composite_extract(id, &[1])?;
            let shift = fb.u32_value(TextureWord::PIXEL_FORMAT_SHIFT)?;
            let format = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
            let marks = crate::lower::texture::extended_unorm::handle_marks(
                fb,
                format,
                cx.plan.families.access.heap_xr_srgb,
            )?;
            let h = fb.binary(BinOp::BitwiseOr, h, marks)?;
            let h = if cx.plan.families.access.heap_padded {
                use crate::metal::PixelFormat;
                let one = fb.u32_value(PixelFormat::R10UnormX6.as_raw())?;
                let two = fb.u32_value(PixelFormat::RG10UnormX12.as_raw())?;
                let r = fb.binary(BinOp::IEqual, format, one)?;
                let rg = fb.binary(BinOp::IEqual, format, two)?;
                let photo = fb.binary(BinOp::LogicalOr, r, rg)?;
                let mark = fb.u32_value(crate::lower::texture::PADDED_MARK)?;
                let marked = fb.binary(BinOp::BitwiseOr, h, mark)?;
                fb.select(photo, marked, h)?
            } else {
                h
            };
            // And, under `LoweringInputs::chroma_handles`, a 4:2:2 texture's marks in place of
            // the word's low bits (`lower::texture::chroma`), and under
            // `LoweringInputs::two_plane_handles` a texture held as its planes' marks, range and
            // matrix (`lower::texture::planes`).
            let h = crate::lower::texture::chroma::marked(cx, fb, word, h)?;
            crate::lower::texture::planes::marked(cx, fb, word, h)?
        }
        false => h,
    };
    Ok(h)
}

/// The handle of a sampler whose resource ID `id` (`uvec2`, low word
/// first) an argument buffer holds (`docs/RESOURCE-ID.md`): the ID itself, its index
/// replaced by 0 (the default sampler) where it is not below the set-1 sampler arrays' length
/// (`pipeline::link::IDENTITY_SAMPLERS`), and its word as the program wrote it. The program writes
/// the ID, so the guard keeps any index it holds inside the arrays: a bad ID samples through
/// element 0 by its word's fields.
fn identity_sampler_id(fb: &mut FunctionBuilder<'_>, id: SValue) -> BResult<SValue> {
    let low = fb.composite_extract(id, &[0])?;
    let word = fb.composite_extract(id, &[1])?;
    let length = fb.u32_value(crate::pipeline::link::IDENTITY_SAMPLERS)?;
    let within = fb.binary(BinOp::ULessThan, low, length)?;
    let zero = fb.u32_value(0)?;
    let index = fb.select(within, low, zero)?;
    let ty = id_type(fb.module())?;
    fb.composite_construct(ty, &[index, word])
}

/// How an operation reaches its texture or sampler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandleTarget {
    /// One candidate: its binding directly (a null candidate alone is `Switch` with no arm).
    One(Candidate),
    /// Several candidates: a switch-at-use on handle `handle`, one arm per non-null candidate
    /// (sorted), the null handle and every other value taking the null arm.
    Switch {
        handle: ValueId,
        cands: Vec<Candidate>,
    },
    /// The constant null handle (a `null`, `undef`, or `poison` operand; an absent sampler
    /// argument read only beside its texture reads as `null`): the operation is its null arm.
    Null,
}

impl HandleTarget {
    /// Whether the use is not one static binding: a switch-at-use, or the null arm alone.
    pub fn switched(&self) -> bool {
        matches!(self, HandleTarget::Switch { .. } | HandleTarget::Null)
    }
}

/// How a use reaches handle `v` of class `class` ([`static_target`]). The candidates are walked for the use, metered
/// (`handles::candidates`), and a switch's are charged to the ledger for the rest of the
/// attempt, as the plan holds its strategies until emission ends.
fn target(
    cx: &SelectCx<'_>,
    v: Value,
    class: HandleClass,
    m: &mut Meter,
) -> Result<HandleTarget, Error> {
    if handles::null_or_undef(cx.entry, v) {
        if !lowered_class(class) {
            return Err(refuse(AccessCause::HandleClass));
        }
        return Ok(HandleTarget::Null);
    }
    let cands = static_candidates(cx, v, class, m)?;
    match cands.as_slice() {
        [c] if *c != Candidate::Null => Ok(HandleTarget::One(*c)),
        _ => {
            if matches!(v, Value::Const(_)) {
                // A constant that is neither null nor one candidate (a constexpr sampler's
                // address takes `One` above).
                return Err(refuse(AccessCause::ConstantOperand));
            }
            let handle = operand(cx, v)?;
            let cands: Vec<Candidate> = cands
                .into_iter()
                .filter(|c| *c != Candidate::Null)
                .collect();
            m.charge(cands.len().saturating_mul(std::mem::size_of::<Candidate>()))?;
            Ok(HandleTarget::Switch { handle, cands })
        }
    }
}

/// The handle value of operand `v` of class `class` when it is a heap handle: an argument buffer's
/// texture, the set-1 heap element the texture family indexes its group's heap array with, or its
/// sampler, the element in the set-1 sampler arrays with its pixel-coordinate flag. `None` for a
/// handle with static candidates ([`static_target`]).
pub fn heap_target(
    cx: &SelectCx<'_>,
    v: Value,
    class: HandleClass,
) -> Result<Option<ValueId>, Error> {
    if !matches!(v, Value::Inst(_)) {
        return Ok(None);
    }
    match domain_kind(cx, v, class) {
        Ok(DomainKind::Heap) => Ok(Some(operand(cx, v)?)),
        // A static handle, or a refusal `static_target` reports with the family's feature.
        Ok(DomainKind::Static(_)) | Err(_) => Ok(None),
    }
}

/// How an operation reaches its texture or sampler operand `v`, by `class` (its candidates walked
/// for the use, metered). A refusal is the class's family's.
pub fn static_target(
    cx: &SelectCx<'_>,
    v: Value,
    class: HandleClass,
    m: &mut Meter,
) -> Result<HandleTarget, Error> {
    let family = match class {
        HandleClass::Sampler => LowerFamily::Sampler,
        _ => LowerFamily::Texture,
    };
    target(cx, v, class, m).map_err(|e| match e {
        Error::Unsupported(u) if u.feature == Feature::Lowering(LowerFamily::Access) => {
            Unsupported::not_implemented(Feature::Lowering(family)).into()
        }
        e => e,
    })
}

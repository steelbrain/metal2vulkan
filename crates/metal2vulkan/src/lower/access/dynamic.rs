//! Dynamic buffer roots and stored pointers.
//!
//! **Wide pointers.** A buffer pointer whose root set meets the component of the dynamic root
//! (`memory::roots`) is a wide pointer: the device address of the byte it names, a `u64`
//! (`DemoteTy::Address`), which is also its Metal address. A wide buffer parameter is its slot's
//! address (`SlotGuestBase`, the bias added back), read where it is needed ([`param_value`]); a
//! GEP adds its 64-bit datalayout offset to the address in wrapping arithmetic
//! (`access::gep_offset_wide`, reading indices through the index-extension rule, and extending
//! each by its [`IndexForm`]); casts and `freeze` copy it and `select` selects it.
//!
//! **Where dynamic roots come from.** A load of a device or constant pointer from memory reads
//! its 8-byte Metal address (stored pointers are Metal addresses): from a buffer through a static
//! or a wide pointer, or from a **pointer cell** in the threadgroup arena or an open one in the
//! private arena (an alloca holding a pointer is an arena object, never typed; a closed private
//! cell forwards its pointers instead, `access::cell`); and `inttoptr` takes one from an `i64`.
//! The loaded word or the `inttoptr` operand is the pointer itself, with no search.
//!
//! **Constant tables.** A pointer that is either a program-scope constant or a loaded address
//! (`args.weights ? args.weights : defaults`) is wide, so the constant is in the wide component and
//! needs an address: its blob is the pipeline's data (`memory::plan::ConstantBlob::device`), and a
//! constant pointer into it is the data's pushed address plus its offset
//! ([`DynamicPlan::tables`]). Its accesses are every wide pointer's.
//!
//! **Accesses** through a wide pointer are at the address it holds: the leaf's words from the
//! 4-aligned address below it ([`wide_at`]). No access through a wide pointer is checked against
//! a binding or counted: a loaded address is used as it is, but for the **null floor**. In a
//! function that dereferences a wide pointer ([`DynamicPlan::derefs`]), an access at an address
//! under 64 KiB ([`NULL_FLOOR`]), a null pointer or a member of one, loads each unit at the zero
//! range (`PushField::ZeroAddress`) and stores nothing, on every device. Every slot a wide pointer may reach is reached by
//! its device address (`BufferForm::Psb`, `access::finish_slots`), on a device that binds a
//! kernel's buffers too. A speculative load (`InstKind::Load`'s `speculative`, one canon makes
//! where the program did not run it) through a wide pointer is the exception: canon marks only a
//! load of a `constant` reference at an offset fixed at translation time, so its pointer names one
//! slot at that offset, and the load is that slot's access there, checked against the slot's buffer
//! as a static-root speculative load is ([`DynStrategy::SpeculativeLoad`]).
//!
//! **As a value** a wide pointer is the address it holds: `access::pointer` compares, converts and
//! stores it beside a static-root one's.
//!
//! **Null constants** (`null`, `undef`, `poison`) are address 0 as a `select` side or a phi's
//! incoming value.
//!
//! **Coherent accesses** (`air.{load,store}.{device,system}_coherent`) through a wide pointer are
//! the wide leaf access with `NonPrivatePointer` and `MakePointerVisible` (a load) or
//! `MakePointerAvailable` (a store) at `Device` scope, selecting the Vulkan memory model, as
//! through a static-root pointer.
//!
//! **Atomics** through a wide pointer are `access::atomic`'s, at the device address
//! [`atomic_address`] computes from the address the pointer holds; under the null floor an atomic
//! runs nothing and answers 0.
//!
//! **Memory intrinsics** (`access::copy`) take a wide endpoint's address once ([`wide_base`]) and
//! access each unit at its displacement from it ([`wide_at`]), under the null floor as a leaf
//! access is. A
//! `memmove` that may alias compares the endpoints' Metal addresses: a wide pointer's address, and
//! a static-root pointer's (`pointer::static_address`).
//!
//! **Joined loads** (`access::joined`): loads of one block at neighbouring offsets of one `constant`
//! pointer are read from one address, under the null floor once.
//!
//! A volatile access (a leaf, or a pointer's guest address) is the same access whose words carry
//! `Volatile` (`access::volatile_form`).
//!
//! Not lowered yet (`Unsupported{Lowering(Access), NotImplemented}`): pointers stored in a typed
//! object or a constant global, and aggregate accesses.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::air::abi::{AbiInt, ParamBinding, ParamRole};
use crate::air::intrinsics::{AccessKind, AirIntrinsic, Coherent as CoherentAccess};
use crate::air::ir::{
    AddrSpace, Align, Call, Callee, CastOp, Inst, InstId, InstKind, Type, Value, ValueId,
};
use crate::budget::Meter;
use crate::device::requirements::VkFeature;
use crate::error::{AccessCause, Error};
use crate::lower::arith::math::sum_in_parts;
use crate::lower::arith::{Form, Held};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::leaf::{self, Coherence, Leaf, Path, Units, WordOps};
use crate::memory::provenance::{Repr, RootSetId};
use crate::pipeline::sym::{PushField, SlotClass, SlotRef, Stage};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, Value as SValue};
use crate::spirv::ir::{BinOp, ConvOp};

use super::emit::access;
use super::local::{self, Home, LocalAccess};
use super::pointer::{emit_address, Addr};
use super::psb::PsbMem;
use super::{
    blob, is_ptr_ty, operand, refuse, Access, AccessPlan, BufferReach, IndexForm, SideReach,
    WideGepTerms,
};

/// The access family's dynamic-root plan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DynamicPlan {
    /// Memory-plan slots a wide access may reach: each is reached by its device address
    /// (`BufferForm::Psb`).
    pub slots: BTreeSet<usize>,
    /// Buffer parameters whose value is a wide pointer.
    pub params: BTreeSet<u32>,
    /// The constant pointers into the pipeline's constant data the function uses as wide ones,
    /// each with its byte offset from the data's start, negative before it: its value is the
    /// data's address plus the offset ([`table_operand`]).
    pub tables: BTreeMap<ValueId, i64>,
    /// The function dereferences a wide pointer ([`plan_deref`]): its accesses take the null
    /// floor ([`NULL_FLOOR`]), its loads under it reading the zero range
    /// (`PushField::ZeroAddress`).
    pub derefs: bool,
}

/// The addresses a null pointer and its members reach: an access through a wide pointer at an
/// address under it reads zeros at the zero range (`PushField::ZeroAddress`), and a store or an
/// atomic there runs nothing, so a guest's null pointer loaded from memory reads no byte near
/// address 0.
pub const NULL_FLOOR: u64 = 1 << 16;

/// A leaf access through a wide pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WideAccess {
    pub ptr: ValueId,
    /// The stored value (stores only).
    pub value: Option<ValueId>,
    pub leaf: Leaf,
    /// The coherence of a `*_coherent` access; `None` for the function's own.
    pub coherence: Option<Coherence>,
    /// A volatile access: every word it loads or stores carries `Volatile`.
    pub volatile: bool,
    /// The access's own pointer is a `constant` one: Metal's `constant` address space is
    /// read-only, so no write of a Metal program lands on what a load through it reads
    /// ([`WideAccess::unwritten`]).
    pub constant: bool,
}

/// Where 8 bytes are read from or written to: a loaded pointer's guest address, a stored one's, or
/// a heap handle's resource ID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// Through a static-root pointer (a descriptor view or a static device-address slot).
    Static(Access),
    /// Through a pointer into the constant blob alone.
    Blob(blob::BlobLoad),
    /// Through a wide pointer.
    Wide(WideAccess),
    /// A pointer cell in the private or threadgroup arena.
    Arena(LocalAccess),
}

impl Source {
    pub(super) fn words(&self) -> u32 {
        match self {
            Source::Static(a) => a.words(),
            Source::Blob(l) => l.words(),
            Source::Wide(a) => a.leaf.cost().saturating_add(ACCESS_WORDS),
            Source::Arena(a) => a.leaf.cost().saturating_add(96),
        }
    }

    /// The census name `base` of an access here: a static-root one's by its reach
    /// ([`BufferReach`]), any other's named apart.
    pub(super) fn qualify(&self, base: &'static str, slots: &AccessPlan) -> Cow<'static, str> {
        match self {
            Source::Static(a) => a.reach(slots).qualify(base),
            Source::Blob(_) => format!("{base}.blob").into(),
            Source::Wide(_) => format!("{base}.wide").into(),
            Source::Arena(_) => format!("{base}.arena").into(),
        }
    }

    /// What the access reaches in the finished plan `slots`: a static-root pointer's targets, a
    /// wide pointer's device address, or an arena cell's arena.
    pub fn reach(&self, slots: &AccessPlan) -> SideReach {
        match self {
            Source::Static(a) => SideReach::Buffer(a.reach(slots)),
            Source::Blob(_) => SideReach::Buffer(BufferReach::VIEWS),
            Source::Wide(_) => SideReach::Buffer(BufferReach::ADDRESSES),
            Source::Arena(_) => SideReach::Arena,
        }
    }

    /// The same access, volatile. The constant blob's words are the same on every load, which stay
    /// plain.
    pub(super) fn volatile(self) -> Source {
        match self {
            Source::Static(a) => Source::Static(Access {
                volatile: true,
                ..a
            }),
            Source::Blob(l) => Source::Blob(l),
            Source::Wide(a) => Source::Wide(WideAccess {
                volatile: true,
                ..a
            }),
            Source::Arena(a) => Source::Arena(LocalAccess {
                volatile: true,
                ..a
            }),
        }
    }
}

/// The dynamic-root strategies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DynStrategy {
    /// `getelementptr` on a wide pointer: `offset + konst + Σ index · stride` (wrapping `u64`).
    Gep {
        base: ValueId,
        konst: u64,
        terms: WideGepTerms,
        /// Whether the terms are added in two parts: a step of a pointer a loop walks by what counts
        /// up itself (`arith::running`).
        running: bool,
    },
    /// `bitcast`, `addrspacecast`, or `freeze`: the operand itself.
    Copy { of: ValueId },
    /// `select c, t, f`, a side a wide pointer or null.
    Select { c: ValueId, t: Addr, f: Addr },
    /// A pointer loaded from memory: its guest address.
    LoadPointer(Source),
    /// `inttoptr` of an `i64`.
    FromInt { of: ValueId },
    /// A leaf load through a wide pointer.
    Load(WideAccess),
    /// A speculative load of a leaf, or of a pointer's guest address where `pointer`, through a
    /// wide pointer whose root set is one buffer slot: the static-root access of that slot at the
    /// pointer's fixed byte offset `at` from its bind offset (`u32`, read as signed), checked
    /// against the slot's buffer at any offset (`access::note_variable`, `emit::prepare`).
    SpeculativeLoad {
        access: Access,
        at: u32,
        pointer: bool,
    },
    /// A leaf store through a wide pointer.
    Store(WideAccess),
}

/// SPIR-V words added for an operation that takes a pointer in or out as its address.
const CALL_WORDS: u32 = 24;
/// An upper estimate of the SPIR-V words of one wide access before its leaf.
const ACCESS_WORDS: u32 = 320;
/// An upper estimate of the SPIR-V words of one [`WideBase`].
pub const BASE_WORDS: u32 = 256;

impl WideAccess {
    /// A plain load of `leaf` through wide pointer `ptr`, in `ptr`'s own address space whatever
    /// its roots' are; an access that stores, or is volatile or coherent, says so over it.
    pub(super) fn of(cx: &mut SelectCx<'_>, ptr: Value, leaf: Leaf) -> Result<WideAccess, Error> {
        Ok(WideAccess {
            constant: matches!(space(cx, ptr), Some(AddrSpace::Constant)),
            ptr: plan_deref(cx, ptr)?,
            value: None,
            leaf,
            coherence: None,
            volatile: false,
        })
    }

    /// Whether the access's loads read memory nothing writes while the module runs, so they go
    /// through `NonWritable` places (`psb::PsbMem::read_only`): those through a `constant` pointer
    /// that are neither volatile nor coherent.
    pub(super) fn unwritten(&self) -> bool {
        self.constant && !self.volatile && self.coherence.is_none()
    }
}

impl DynStrategy {
    /// The volatile form of a load or store (`access::volatile_form`): the word loads and stores of
    /// its leaf (a value's, or a pointer's guest address) carry `Volatile`; the refusal of any
    /// other strategy.
    pub(super) fn volatile(self) -> Result<DynStrategy, Error> {
        Ok(match self {
            DynStrategy::Load(a) => DynStrategy::Load(WideAccess {
                volatile: true,
                ..a
            }),
            DynStrategy::Store(a) => DynStrategy::Store(WideAccess {
                volatile: true,
                ..a
            }),
            DynStrategy::LoadPointer(s) => DynStrategy::LoadPointer(s.volatile()),
            _ => return Err(refuse(AccessCause::Volatile)),
        })
    }

    /// The census name (`access.dynamic.<op>`) in the finished plan `slots`: a pointer loaded
    /// through a static-root pointer is qualified by the reach of its targets
    /// ([`BufferReach`]); through a wide pointer or an arena cell it is named apart.
    pub fn name(&self, slots: &AccessPlan) -> Cow<'static, str> {
        match self {
            DynStrategy::Gep { .. } => "access.dynamic.gep".into(),
            DynStrategy::Copy { .. } => "access.dynamic.pointer_copy".into(),
            DynStrategy::Select { .. } => "access.dynamic.pointer_select".into(),
            DynStrategy::LoadPointer(s) => s.qualify("access.dynamic.load_pointer", slots),
            DynStrategy::FromInt { .. } => "access.dynamic.inttoptr".into(),
            DynStrategy::Load(_) => "access.dynamic.load".into(),
            // Named as the static-root load it emits.
            DynStrategy::SpeculativeLoad {
                access,
                pointer: true,
                ..
            } => access.reach(slots).qualify("access.dynamic.load_pointer"),
            DynStrategy::SpeculativeLoad { access, .. } => access.name("access.load", slots),
            DynStrategy::Store(_) => "access.dynamic.store".into(),
        }
    }

    /// An upper estimate of the SPIR-V words one use emits.
    pub fn words(&self) -> u32 {
        match self {
            DynStrategy::Gep { terms, running, .. } => {
                let term = if *running { 70u32 } else { 20 };
                16u32.saturating_add(term.saturating_mul(terms.len() as u32))
            }
            DynStrategy::Copy { .. } => 2,
            DynStrategy::Select { .. } => 6,
            DynStrategy::LoadPointer(s) => s.words().saturating_add(CALL_WORDS),
            DynStrategy::FromInt { .. } => CALL_WORDS,
            DynStrategy::Load(a) | DynStrategy::Store(a) => {
                a.leaf.cost().saturating_add(ACCESS_WORDS)
            }
            DynStrategy::SpeculativeLoad { access, .. } => access.words(),
        }
    }
}

/// Whether `v` is a wide pointer.
pub(super) fn is_wide(cx: &SelectCx<'_>, v: Value) -> bool {
    wide(cx, v).is_some()
}

/// The root set of `v` when it is a wide pointer.
fn wide(cx: &SelectCx<'_>, v: Value) -> Option<RootSetId> {
    match cx.memory.repr(v)? {
        Repr::BufPtr { roots, wide: true } => Some(roots),
        _ => None,
    }
}

/// The wide operand `v`: a wide pointer value, or a constant pointer into the pipeline's constant
/// data ([`DynamicPlan::tables`]); any other is refused.
fn wide_operand(cx: &mut SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    if wide(cx, v).is_none() {
        return Err(refuse(AccessCause::ConstantOperand));
    }
    if table(cx, v)? {
        return cx
            .values
            .id(v)
            .ok_or_else(|| cx.invariant("a constant pointer out of the value range"));
    }
    operand(cx, v)
}

/// Whether `v` is a constant pointer into the pipeline's constant data where a wide pointer is
/// used, which joins the plan's ([`DynamicPlan::tables`]).
pub(super) fn table(cx: &mut SelectCx<'_>, v: Value) -> Result<bool, Error> {
    let Value::Const(c) = v else {
        return Ok(false);
    };
    if wide(cx, v).is_none() {
        return Ok(false);
    }
    let (Some(offset), Some(id)) = (blob::constant_place(cx, c), cx.values.id(v)) else {
        return Ok(false);
    };
    blob::use_blob(cx)?;
    cx.families.access.dynamic.tables.insert(id, offset);
    Ok(true)
}

/// The value of constant pointer `v` into the pipeline's constant data ([`DynamicPlan::tables`]):
/// the data's address (`PushField::ConstantDataAddress`) plus its offset there. `None` for any
/// other value.
pub fn table_operand(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    v: ValueId,
) -> BResult<Option<SValue>> {
    let Some(&offset) = cx.plan.families.access.dynamic.tables.get(&v) else {
        return Ok(None);
    };
    let data = cx.push_field(fb, PushField::ConstantDataAddress)?;
    if offset == 0 {
        return Ok(Some(data));
    }
    let offset = fb.u64_value(offset.cast_unsigned())?;
    fb.binary(BinOp::IAdd, data, offset).map(Some)
}

/// Plan a use of wide pointer `v`, the address it holds: its static slots are reached by their
/// device addresses. The slots are its root set's (`root_sets::SetFacts`), one the function only
/// compares among them, which gets a window (`access::finish_slots`); a root that is neither null,
/// dynamic, a constant of the pipeline's data, nor a buffer slot (an arena) is refused. A set's
/// slots join the plan's once, at its first such use.
pub(super) fn plan_entry(cx: &mut SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    let roots = wide(cx, v).ok_or_else(|| refuse(AccessCause::PointerForm))?;
    let Some(set) = cx.root_sets.get_mut(roots) else {
        return Err(cx.invariant("a wide pointer's root set was not read"));
    };
    let slots = set
        .wide_slots
        .as_deref()
        .ok_or_else(|| refuse(AccessCause::PointerForm))?;
    if !set.merged {
        cx.families
            .access
            .dynamic
            .slots
            .extend(slots.iter().copied());
        set.merged = true;
    }
    wide_operand(cx, v)
}

/// Plan a dereference of wide pointer `v` ([`plan_entry`]): the pointer is the address it holds,
/// used as it is, unchecked and uncounted.
pub(super) fn plan_deref(cx: &mut SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    cx.families.access.dynamic.derefs = true;
    plan_entry(cx, v)
}

/// The feature the product's own stores (a vertex function's capture records) need in `stage`
/// besides what any module needs: stage stores and atomics outside compute.
pub(crate) fn stage_stores(stage: Stage) -> impl Iterator<Item = VkFeature> {
    match stage {
        Stage::Vertex => Some(VkFeature::VertexPipelineStoresAndAtomics),
        Stage::Fragment => Some(VkFeature::FragmentStoresAndAtomics),
        // Vulkan's stage store features name no task or mesh stage: their stores need none.
        Stage::Kernel | Stage::Object | Stage::Mesh => None,
    }
    .into_iter()
}

/// The lowered representation of a wide pointer value `v` (`None` for any other value). A phi's
/// incoming null constant is the null wide pointer (`pointer::phi_incoming`), one into the
/// pipeline's constant data its address there ([`table`]); a phi whose incoming value is another
/// constant or not wide is refused.
pub fn lowered_pointer(cx: &SelectCx<'_>, v: Value) -> Result<Option<DemoteTy>, Error> {
    if wide(cx, v).is_none() {
        return Ok(None);
    }
    if super::phis::incoming(cx, v)?.is_some_and(|i| i.not_wide) {
        return Err(refuse(AccessCause::PointerJoin));
    }
    Ok(Some(DemoteTy::Address))
}

/// Whether buffer parameter `b`'s value is a wide pointer.
pub fn is_wide_param(cx: &SelectCx<'_>, b: &ParamBinding) -> bool {
    wide(cx, Value::Arg(crate::air::ir::ArgIdx::new(b.param))).is_some()
}

/// Plan a buffer parameter whose value is a wide pointer: its slot's address is read from its
/// `SlotGuestBase`.
pub fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<(), Error> {
    let slot = param_slot(cx.entry, b).ok_or_else(|| refuse(AccessCause::Parameter))?;
    cx.push.insert(PushField::SlotGuestBase(slot));
    cx.families.access.dynamic.params.insert(b.param);
    Ok(())
}

/// The slot of buffer parameter `b`, `[[buffer(n)]]` of its function's stage, or `None` when it
/// is not one.
fn param_slot(entry: &crate::air::Entry, b: &ParamBinding) -> Option<SlotRef> {
    match &b.role {
        ParamRole::Buffer(arg) | ParamRole::ArgumentBuffer(arg) => match arg.location.index {
            AbiInt::Const(index) => Some(SlotRef {
                stage: crate::memory::plan::stage_of(entry),
                class: SlotClass::Buffer,
                index,
            }),
            _ => None,
        },
        _ => None,
    }
}

/// The value of a wide buffer parameter, its slot's address (`pointer::slot_address`), read where
/// it is needed, or `None` when `b` is not one.
pub fn param_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: &ParamBinding,
) -> BResult<Option<SValue>> {
    if !cx.plan.families.access.dynamic.params.contains(&b.param) {
        return Ok(None);
    }
    let Some(slot) = param_slot(cx.entry, b) else {
        return Err(cx.fail(format!("parameter {} is no buffer slot", b.param)));
    };
    super::pointer::slot_address(cx, fb, slot).map(Some)
}

/// The 8-byte leaf of a stored pointer (its guest address, a `u64`).
pub(super) fn pointer_leaf(
    cx: &SelectCx<'_>,
    ty: crate::air::ir::TypeId,
    align: Option<Align>,
) -> Result<Leaf, Error> {
    let bytes = cx
        .memory
        .layouts
        .store_size(ty)
        .ok_or_else(|| refuse(AccessCause::PointerSize))?;
    if bytes != 8 {
        return Err(refuse(AccessCause::PointerSize));
    }
    let align = align.map_or(1, |a| a.bytes());
    Ok(Leaf {
        form: Form {
            held: Held::Int {
                bits: 64,
                container: 64,
            },
            lanes: 1,
        },
        bytes: 8,
        path: if align >= 4 {
            Path::Aligned
        } else {
            Path::Bytes
        },
        on_word: false,
    })
}

/// Where the 8-byte `leaf` of a stored pointer is read through `ptr`, or written where `write`, by
/// a speculative load where `speculative`: a static-root access, placed as every one is
/// (`access::access_with_leaf`), at the address a wide pointer holds, or a pointer cell in an arena.
/// The constant blob holds a stored pointer as any other word, and is never written; a pointer into
/// a typed object is refused.
pub(super) fn source(
    cx: &mut SelectCx<'_>,
    ptr: Value,
    leaf: Leaf,
    (write, speculative): (bool, bool),
    m: &mut Meter,
) -> Result<Source, Error> {
    Ok(match cx.memory.repr(ptr) {
        Some(Repr::BufPtr { wide: false, .. }) if blob::is_blob(cx, ptr)? => {
            if write {
                return Err(refuse(AccessCause::ReadOnlyStore));
            }
            blob::use_blob(cx)?;
            Source::Blob(blob::BlobLoad {
                ptr: blob::blob_ptr(cx, ptr)?,
                leaf,
            })
        }
        Some(Repr::BufPtr { wide: false, .. }) => {
            let roots = super::blob_roots(cx, ptr, write, m)?;
            let flags = (write, speculative);
            Source::Static(super::access_with_leaf(cx, ptr, leaf, roots, flags)?)
        }
        Some(Repr::BufPtr { wide: true, .. }) => Source::Wide(WideAccess::of(cx, ptr, leaf)?),
        _ => Source::Arena(cell(cx, ptr, leaf, write)?),
    })
}

/// Select the dynamic-root strategy of `inst`, or `None` when it involves no wide pointer (or
/// is an operation another family selects, such as an atomic).
pub fn select(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
    m: &mut Meter,
) -> Result<Option<DynStrategy>, Error> {
    let here = Value::Inst(at);
    let result_wide = wide(cx, here).is_some();
    if let InstKind::Call(call) = &inst.kind {
        if let Callee::Air {
            op: AirIntrinsic::Coherent(c),
            ..
        } = &call.callee
        {
            return coherent(cx, inst, call, c);
        }
    }
    if let Some(s) = speculative_load(cx, inst, result_wide, m)? {
        return Ok(Some(s));
    }
    Ok(Some(match &inst.kind {
        InstKind::Gep {
            src_ty,
            base,
            indices,
            ..
        } if result_wide => {
            let base = wide_operand(cx, *base)?;
            let (konst, terms) = super::gep_offset_wide(cx, *src_ty, indices)?;
            let running = cx.families.arith.running.contains_key(&at);
            DynStrategy::Gep {
                base,
                konst,
                terms,
                running,
            }
        }
        InstKind::Cast {
            op: CastOp::Bitcast | CastOp::AddrSpaceCast,
            v,
        }
        | InstKind::Freeze(v)
            if result_wide && is_ptr_ty(cx, inst.ty) =>
        {
            DynStrategy::Copy {
                of: wide_operand(cx, *v)?,
            }
        }
        InstKind::Select { c, t, f, .. } if result_wide && is_ptr_ty(cx, inst.ty) => {
            let c = match c {
                Value::Const(_) => return Err(refuse(AccessCause::ConstantCondition)),
                c => operand(cx, *c)?,
            };
            let mut side = |v: Value| -> Result<Addr, Error> {
                if super::pointer::null_pointer(cx, v) {
                    return Ok(Addr::Null);
                }
                wide_operand(cx, v).map(Addr::Wide)
            };
            DynStrategy::Select {
                c,
                t: side(*t)?,
                f: side(*f)?,
            }
        }
        InstKind::Cast {
            op: CastOp::IntToPtr,
            v,
        } if result_wide => {
            if !matches!(
                cx.value_ty(*v).and_then(|t| cx.entry.module.types().get(t)),
                Some(Type::Int(64))
            ) {
                return Err(refuse(AccessCause::PointerInteger));
            }
            // A literal too: a mark no buffer has (`air::canon::addresses`).
            let of = cx.values.id(*v);
            DynStrategy::FromInt {
                of: of.ok_or_else(|| cx.invariant("an integer out of the value range"))?,
            }
        }
        InstKind::Load {
            ptr,
            align,
            volatile: false,
            atomic: None,
            speculative,
            ..
        } if result_wide => {
            let leaf = pointer_leaf(cx, inst.ty, *align)?;
            // An element of a buffer table is its slot's address (`buffer_table`).
            if matches!(cx.memory.repr(*ptr), Some(Repr::BufferTable { .. })) {
                return Ok(None);
            }
            let source = source(cx, *ptr, leaf, (false, *speculative), m)?;
            DynStrategy::LoadPointer(source)
        }
        InstKind::Load {
            ptr,
            align,
            volatile: false,
            atomic: None,
            ..
        } if wide(cx, *ptr).is_some() && !is_ptr_ty(cx, inst.ty) => {
            let leaf = leaf::leaf_of(
                cx.entry,
                cx.profile,
                &cx.memory.layouts,
                inst.ty,
                align_of(*align),
                cx.proven_align(*ptr),
            )?;
            DynStrategy::Load(WideAccess::of(cx, *ptr, leaf)?)
        }
        InstKind::Store {
            val,
            ptr,
            align,
            volatile: false,
            atomic: None,
        } if wide(cx, *ptr).is_some() => {
            let ty = cx
                .value_ty(*val)
                .ok_or_else(|| cx.invariant("a stored value without a type"))?;
            if is_ptr_ty(cx, ty) {
                return Err(refuse(AccessCause::PointerStore));
            }
            let leaf = leaf::leaf_of(
                cx.entry,
                cx.profile,
                &cx.memory.layouts,
                ty,
                align_of(*align),
                cx.proven_align(*ptr),
            )?;
            let value = cx.value_operand(*val)?;
            DynStrategy::Store(WideAccess {
                value: Some(value),
                ..WideAccess::of(cx, *ptr, leaf)?
            })
        }
        _ => return Ok(None),
    }))
}

/// A speculative load (`InstKind::Load`'s `speculative`) through a wide pointer, of a leaf or of a
/// pointer (the result a wide pointer, `result_wide`): [`DynStrategy::SpeculativeLoad`], or `None`
/// for any other instruction. Canon marks a load speculative only where it reads a `constant`
/// reference at an offset fixed at translation time inside the referenced object (`air::canon`'s
/// arm speculation and constant-reference hoist), so the pointer's root set is that parameter's
/// slot and its offset is exact; a wide pointer of another set or offset is an invariant violation.
/// The slot joins the dynamic plan's, as every slot a wide pointer reaches does ([`plan_entry`]),
/// and keeps its device address.
fn speculative_load(
    cx: &mut SelectCx<'_>,
    inst: &Inst,
    result_wide: bool,
    m: &mut Meter,
) -> Result<Option<DynStrategy>, Error> {
    let InstKind::Load {
        ptr,
        align,
        volatile: false,
        atomic: None,
        speculative: true,
        ..
    } = &inst.kind
    else {
        return Ok(None);
    };
    let Some(roots) = wide(cx, *ptr) else {
        return Ok(None);
    };
    let leaf = match (result_wide, is_ptr_ty(cx, inst.ty)) {
        (true, _) => pointer_leaf(cx, inst.ty, *align)?,
        (false, false) => leaf::leaf_of(
            cx.entry,
            cx.profile,
            &cx.memory.layouts,
            inst.ty,
            align_of(*align),
            cx.proven_align(*ptr),
        )?,
        (false, true) => return Ok(None),
    };
    plan_entry(cx, *ptr)?;
    let targets = match cx.root_sets.get(roots).map(|set| set.statics.as_ref()) {
        Some(Ok(s)) if !s.null && !s.in_blob && s.targets.len() == 1 => super::held(s, m)?,
        _ => {
            return Err(
                cx.invariant("a speculative load through a wide pointer of no one buffer slot")
            )
        }
    };
    let Some(at) = (cx.memory.offset(*ptr))
        .and_then(|o| o.exact())
        .and_then(|k| i32::try_from(k).ok())
    else {
        return Err(
            cx.invariant("a speculative load through a wide pointer at an offset not fixed")
        );
    };
    let roots = (targets, false, false);
    let access = super::access_with_leaf(cx, *ptr, leaf, roots, (false, true))?;
    Ok(Some(DynStrategy::SpeculativeLoad {
        access,
        at: at.cast_unsigned(),
        pointer: result_wide,
    }))
}

/// A `air.{load,store}.{device,system}_coherent` access through a wide pointer: the wide leaf
/// access with the coherent memory operands at `Device` scope, which selects the Vulkan memory
/// model, as for a static-root pointer (`select_coherent`); `None` for another pointer.
fn coherent(
    cx: &mut SelectCx<'_>,
    inst: &Inst,
    call: &Call,
    c: &CoherentAccess,
) -> Result<Option<DynStrategy>, Error> {
    let arg = |i: usize| -> Result<Value, Error> {
        call.args
            .get(i)
            .copied()
            .ok_or_else(|| cx.invariant("a coherent access without its operands"))
    };
    let (ptr, value) = match c.kind {
        AccessKind::Load => (arg(0)?, None),
        AccessKind::Store => (arg(1)?, Some(arg(0)?)),
    };
    if wide(cx, ptr).is_none() {
        return Ok(None);
    }
    if !matches!(c.space, AddrSpace::Device | AddrSpace::Constant) {
        return Err(refuse(AccessCause::CoherentMemory));
    }
    let ty = match value {
        None => inst.ty,
        Some(v) => cx
            .value_ty(v)
            .ok_or_else(|| cx.invariant("a coherent store's value without a type"))?,
    };
    // The intrinsic states no alignment: the value's natural (ABI) one.
    let align = cx.memory.layouts.abi_align(ty).unwrap_or(1);
    let proven = cx.proven_align(ptr);
    let leaf = leaf::leaf_of(cx.entry, cx.profile, &cx.memory.layouts, ty, align, proven)?;
    let value = match value {
        Some(v) => Some(cx.value_operand(v)?),
        None => None,
    };
    let a = WideAccess {
        value,
        coherence: Some(Coherence::Device),
        volatile: c.volatile,
        ..WideAccess::of(cx, ptr, leaf)?
    };
    crate::lower::sync::memory_model::require_vulkan(cx);
    Ok(Some(match c.kind {
        AccessKind::Load => DynStrategy::Load(a),
        AccessKind::Store => DynStrategy::Store(a),
    }))
}

/// A memory intrinsic's endpoint `v` when it is a wide pointer, as a leaf access's (the access's
/// leaf is replaced per unit); `None` for another pointer.
pub(super) fn memory_endpoint(
    cx: &mut SelectCx<'_>,
    v: Value,
) -> Result<Option<WideAccess>, Error> {
    if wide(cx, v).is_none() {
        return Ok(None);
    }
    let leaf = leaf::Leaf {
        form: Form {
            held: Held::Int {
                bits: 8,
                container: 32,
            },
            lanes: 1,
        },
        bytes: 1,
        path: Path::OneWord,
        on_word: false,
    };
    WideAccess::of(cx, v, leaf).map(Some)
}

/// The address space of the buffer pointer `v`'s own type; `None` for any other value.
fn space(cx: &SelectCx<'_>, v: Value) -> Option<AddrSpace> {
    match cx.value_ty(v).and_then(|t| cx.entry.module.types().get(t)) {
        Some(Type::Ptr {
            space: space @ (AddrSpace::Device | AddrSpace::Constant),
        }) => Some(*space),
        _ => None,
    }
}

/// The 8-byte access of pointer cell `ptr` (a pointer into an arena), a store of one where `write`:
/// its leaf holds a guest address.
fn cell(cx: &mut SelectCx<'_>, ptr: Value, leaf: Leaf, write: bool) -> Result<LocalAccess, Error> {
    let Some(home @ Home::Arena(arena)) = local::home_of(cx, ptr) else {
        return Err(refuse(AccessCause::PointerCell));
    };
    local::use_arena(cx, arena)?;
    local::composed(cx, arena);
    if write {
        local::writable(cx, arena)?;
    }
    Ok(LocalAccess {
        arena,
        ptr: local::local_ptr(cx, ptr, home)?,
        value: None,
        leaf,
        volatile: false,
    })
}

fn align_of(a: Option<Align>) -> u64 {
    a.map_or(1, |a| a.bytes())
}

// ---- Emission ----

/// The index operand `x` (held in `form`) as its 64-bit value.
fn index_u64(fb: &mut FunctionBuilder<'_>, x: SValue, form: IndexForm) -> BResult<SValue> {
    let u64_ = fb.uint_ty(64)?;
    match form {
        IndexForm::Wide => Ok(x),
        IndexForm::WordZero => fb.convert(ConvOp::UConvert, x, u64_),
        IndexForm::Word => fb.convert(ConvOp::SConvert, x, u64_),
        IndexForm::Narrow { bits } => {
            let s = fb.u32_value(32 - u32::from(bits))?;
            let up = fb.binary(BinOp::ShiftLeftLogical, x, s)?;
            let v = fb.binary(BinOp::ShiftRightArithmetic, up, s)?;
            fb.convert(ConvOp::SConvert, v, u64_)
        }
        IndexForm::Bool => {
            let ones = fb.u64_value(u64::MAX)?;
            let zero = fb.u64_value(0)?;
            fb.select(x, ones, zero)
        }
        IndexForm::BoolZero => {
            let one = fb.u64_value(1)?;
            let zero = fb.u64_value(0)?;
            fb.select(x, one, zero)
        }
    }
}

/// The access `a` through its wide pointer: the loaded value, or the stored value's store.
pub(super) fn wide_access(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    a: &WideAccess,
    stored: Option<SValue>,
) -> BResult<Option<SValue>> {
    let p = cx.operand(fb, a.ptr)?;
    let b = wide_base(cx, fb, p, a)?;
    wide_at(fb, b, None, &a.leaf, stored)
}

/// A wide pointer in the open block, for the leaf accesses at displacements from it (a memory
/// intrinsic's units).
#[derive(Clone, Copy, Debug)]
pub struct WideBase {
    /// The address the pointer holds (a `u64`).
    at: SValue,
    /// The zero range's address (`PushField::ZeroAddress`), where the function's accesses take the
    /// null floor ([`DynamicPlan::derefs`]).
    zero: Option<SValue>,
    ops: WordOps,
    /// The narrow units the profile stores and loads directly (`psb::narrow_units`).
    units: Units,
    /// Its loads go through `NonWritable` places ([`WideAccess::unwritten`]).
    read_only: bool,
}

/// Resolve wide pointer value `p` (a `u64`) for the accesses of `a`: with its
/// coherence (a `*_coherent` access's, or the function's own) and volatility, its loads those of
/// memory nothing writes where `a` reads such ([`WideAccess::unwritten`]).
pub(super) fn wide_base(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    p: SValue,
    a: &WideAccess,
) -> BResult<WideBase> {
    let zero = match cx.plan.families.access.dynamic.derefs {
        true => Some(cx.push_field(fb, PushField::ZeroAddress)?),
        false => None,
    };
    Ok(WideBase {
        at: p,
        zero,
        units: cx.plan.families.access.psb_units,
        read_only: a.unwritten(),
        ops: WordOps {
            coherence: (a.coherence)
                .unwrap_or_else(|| crate::lower::sync::memory_model::coherence(cx.plan)),
            volatile: a.volatile,
        },
    })
}

/// The words from `at & ~3` for the access of `b` at address `at`, the byte offset of `at` in the
/// first, and whether `at` is at or past the null floor, where the function takes one: under it a
/// load (`load`) reads each unit at the zero range, and a store runs nothing.
pub(super) fn wide_memory(
    fb: &mut FunctionBuilder<'_>,
    b: WideBase,
    at: SValue,
    load: bool,
) -> BResult<(PsbMem, SValue, Option<SValue>)> {
    let (aligned, low) = super::psb::split_word(fb, at)?;
    let mem = PsbMem::at(aligned)
        .with(b.ops)
        .with_units(b.units)
        .read_only(b.read_only);
    let Some(zero) = b.zero else {
        return Ok((mem, low, None));
    };
    let floor = fb.u64_value(NULL_FLOOR)?;
    let live = fb.binary(BinOp::UGreaterThanEqual, at, floor)?;
    let mem = match load {
        true => mem.outside(live, zero),
        false => mem,
    };
    Ok((mem, low, Some(live)))
}

/// Load (or store `stored`) `leaf` at `d` bytes (a `u64`; `None` for 0) past `b`: the words from
/// `a & ~3` for `a = at + d`, under the null floor where the function takes one.
pub(super) fn wide_at(
    fb: &mut FunctionBuilder<'_>,
    b: WideBase,
    d: Option<SValue>,
    leaf: &Leaf,
    stored: Option<SValue>,
) -> BResult<Option<SValue>> {
    let at = match d {
        Some(d) => fb.binary(BinOp::IAdd, b.at, d)?,
        None => b.at,
    };
    let (mut mem, low, live) = wide_memory(fb, b, at, stored.is_none())?;
    match stored {
        None => leaf::load(fb, &mut mem, leaf, low).map(Some),
        Some(v) => match live {
            Some(live) => {
                let leaf = *leaf;
                let then: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    leaf::store(fb, &mut mem, &leaf, low, v)?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), live, then, None)?;
                Ok(None)
            }
            None => {
                leaf::store(fb, &mut mem, leaf, low, v)?;
                Ok(None)
            }
        },
    }
}

/// Where an atomic through a wide pointer operates.
#[derive(Clone, Copy, Debug)]
pub(super) struct AtomicAddress {
    /// The device address (a `u64`) of the atomic's word: its object, or a narrow atomic's
    /// containing `u32` word.
    pub(super) addr: SValue,
    /// A narrow atomic's byte offset (a `u32`, 0 to 3) within its word.
    pub(super) byte: Option<SValue>,
    /// The null floor's condition ([`NULL_FLOOR`]): the atomic runs only where it holds, and
    /// answers 0 where it fails (`None` in a function that takes no floor).
    pub(super) inb: Option<SValue>,
}

/// Where an atomic of `n` bytes (1, 2, 4, or 8) through wide pointer `ptr` operates: `at & ~(w -
/// 1)` for the address `at` it holds and the word size `w = max(n, 4)`, naturally aligned as Metal
/// atomic objects are, with the null floor's condition where the function dereferences a wide
/// pointer ([`DynamicPlan::derefs`]).
pub(super) fn atomic_address(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    ptr: ValueId,
    n: u32,
) -> BResult<AtomicAddress> {
    let at = cx.operand(fb, ptr)?;
    let word = u64::from(n.max(4));
    let mask = fb.u64_value(!(word - 1))?;
    let addr = fb.binary(BinOp::BitwiseAnd, at, mask)?;
    let byte = if n < 4 {
        let three = fb.u64_value(3)?;
        let low = fb.binary(BinOp::BitwiseAnd, at, three)?;
        let u32_ = fb.uint_ty(32)?;
        Some(fb.convert(ConvOp::UConvert, low, u32_)?)
    } else {
        None
    };
    // Under the null floor an atomic runs nothing.
    let inb = match cx.plan.families.access.dynamic.derefs {
        true => {
            let floor = fb.u64_value(NULL_FLOOR)?;
            Some(fb.binary(BinOp::UGreaterThanEqual, at, floor)?)
        }
        false => None,
    };
    Ok(AtomicAddress { addr, byte, inb })
}

/// Emit dynamic strategy `s`, defining value `vid`.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    s: &DynStrategy,
) -> BResult<()> {
    let r = match s {
        DynStrategy::Gep {
            base,
            konst,
            terms,
            running,
        } => {
            let mut at = cx.operand(fb, *base)?;
            if *konst != 0 {
                let c = fb.u64_value(*konst)?;
                at = fb.binary(BinOp::IAdd, at, c)?;
            }
            for (v, stride, form) in terms {
                let x = cx.operand(fb, *v)?;
                let mut x = index_u64(fb, x, *form)?;
                if *stride != 1 {
                    let s = fb.u64_value(*stride)?;
                    x = fb.binary(BinOp::IMul, x, s)?;
                }
                at = match running {
                    true => {
                        let held = Held::Int {
                            bits: 64,
                            container: 64,
                        };
                        sum_in_parts(fb, Form { held, lanes: 1 }, at, x)?
                    }
                    false => fb.binary(BinOp::IAdd, at, x)?,
                };
            }
            at
        }
        DynStrategy::Copy { of } => cx.operand(fb, *of)?,
        DynStrategy::Select { c, t, f } => {
            let c = cx.operand(fb, *c)?;
            let t = emit_address(cx, fb, t)?;
            let f = emit_address(cx, fb, f)?;
            fb.select(c, t, f)?
        }
        DynStrategy::FromInt { of } => {
            // The address is the pointer, with no search.
            cx.operand(fb, *of)?
        }
        DynStrategy::LoadPointer(s) => emit_word(cx, fb, s)?,
        DynStrategy::Load(a) => match wide_access(cx, fb, a, None)? {
            Some(v) => v,
            None => return Err(cx.fail("a load without a value")),
        },
        DynStrategy::SpeculativeLoad { access, at, .. } => {
            // One candidate slot and no blob: the access reads no part of the pointer's value,
            // only its slot's address and bounds at offset `at`.
            let p = cx.operand(fb, access.ptr)?;
            let m = fb.u32_value(*at)?;
            match super::emit::access_at(cx, fb, access, p, m, None)? {
                Some(v) => v,
                None => return Err(cx.fail("a load without a value")),
            }
        }
        DynStrategy::Store(a) => {
            let Some(val) = a.value else {
                return Err(cx.fail("a store without a value"));
            };
            let v = cx.operand(fb, val)?;
            wide_access(cx, fb, a, Some(v))?;
            return Ok(());
        }
    };
    cx.define(vid, r);
    Ok(())
}

/// Plan a load of the 8-byte word at buffer pointer `ptr` (of AIR type `ty`, aligned `align`) as
/// data, a `u64`: through a static root (a descriptor view or a static device-address slot), or
/// a wide pointer. An indirect-command object's handle load reads its field this
/// way (`access::object`).
pub(super) fn plan_word(
    cx: &mut SelectCx<'_>,
    ptr: Value,
    ty: crate::air::ir::TypeId,
    align: Option<Align>,
    m: &mut Meter,
) -> Result<Source, Error> {
    if !matches!(cx.memory.repr(ptr), Some(Repr::BufPtr { .. })) {
        return Err(refuse(AccessCause::PointerForm));
    }
    let leaf = pointer_leaf(cx, ty, align)?;
    source(cx, ptr, leaf, (false, false), m)
}

/// The access `s` in the open block: the 8-byte word it reads, or the store of `stored` where it
/// writes.
pub(super) fn emit_source(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Source,
    stored: Option<SValue>,
) -> BResult<Option<SValue>> {
    match s {
        Source::Static(a) => access(cx, fb, a, stored),
        Source::Blob(l) => blob::load_through(cx, fb, l).map(Some),
        Source::Wide(a) => wide_access(cx, fb, a, stored),
        Source::Arena(a) => local::emit_access(cx, fb, a, stored),
    }
}

/// The 8-byte word `s` reads: a stored pointer or an object's word, a `u64`, or a resource ID, a
/// `uvec2`.
pub(super) fn emit_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Source,
) -> BResult<SValue> {
    emit_source(cx, fb, s, None)?.ok_or_else(|| cx.fail("a loaded word without a value"))
}

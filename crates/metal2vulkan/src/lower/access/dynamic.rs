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
//! **Stored and converted pointers**. A buffer pointer stored as a value (into a buffer, a wide
//! pointer's memory, or a pointer cell) is its Metal address, an 8-byte leaf, and `ptrtoint` is
//! the same address truncated to the integer's width, 0 for the null constant. A slot root whose
//! pointer escapes this way stays static (`memory::plan`), so a stored or converted slot pointer
//! is `SlotGuestBase` plus its displacement (`access::pointer`). A pointer into the constant blob
//! has no Metal address and is refused.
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
//! **Compares.** `icmp` of wide pointers, or of a wide pointer and the null constant, compares
//! the addresses they hold, null being 0. A compare of a wide pointer with a static one is
//! `access::pointer`'s.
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
//! a static-root pointer's `static_guest_address` (`SlotGuestBase` plus its displacement).
//!
//! A volatile access (a leaf, or a pointer's guest address) is the same access whose words carry
//! `Volatile` (`access::volatile_form`).
//!
//! Not lowered yet (`Unsupported{Lowering(Access), NotImplemented}`): pointers stored in a typed
//! object or a constant global, a wide root set holding the constant blob, and aggregate
//! accesses.

use std::borrow::Cow;
use std::collections::BTreeSet;

use crate::air::abi::{AbiInt, ParamBinding, ParamRole};
use crate::air::intrinsics::{AccessKind, AirIntrinsic, Coherent as CoherentAccess};
use crate::air::ir::{
    AddrSpace, Align, Call, Callee, CastOp, Inst, InstId, InstKind, IntPredicate, Type, Value,
    ValueId,
};
use crate::budget::Meter;
use crate::device::requirements::VkFeature;
use crate::error::{AccessCause, Error, LowerFamily};
use crate::lower::arith::{Form, Held};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::contain;
use crate::memory::leaf::{self, k32, Coherence, Leaf, Path, Units, WordOps};
use crate::memory::provenance::{Repr, RootSetId};
use crate::memory::roots::k64;
use crate::pipeline::sym::{PushField, SlotClass, SlotRef, Stage};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, ConvOp, Type as SType};

use super::local::{self, Home, LocalAccess};
use super::psb::PsbMem;
use super::{
    is_ptr_ty, not_lowered, operand, refuse, static_roots, Access, AccessPlan, BufferReach,
    IndexForm, SideReach, Target, WideGepTerms,
};

/// The access family's dynamic-root plan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DynamicPlan {
    /// Memory-plan slots a wide access may reach: each is reached through the root table
    /// (`BufferForm::Psb`).
    pub slots: BTreeSet<usize>,
    /// Buffer parameters whose value is a wide pointer.
    pub params: BTreeSet<u32>,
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
}

/// Where a loaded pointer's guest address is read from, or a stored one's is written to (its
/// 8-byte leaf).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// Through a static-root pointer (a descriptor view or a static device-address slot).
    Static(Access),
    /// Through a wide pointer.
    Wide(WideAccess),
    /// A pointer cell in the private or threadgroup arena.
    Arena(LocalAccess),
}

impl Source {
    pub(super) fn words(&self) -> u32 {
        match self {
            Source::Static(a) => a.words(),
            Source::Wide(a) => a.leaf.cost().saturating_add(ACCESS_WORDS),
            Source::Arena(a) => a.leaf.cost().saturating_add(96),
        }
    }

    /// What the access reaches in the finished plan `slots`: a static-root pointer's targets, a
    /// wide pointer's device address, or an arena cell's arena.
    pub fn reach(&self, slots: &AccessPlan) -> SideReach {
        match self {
            Source::Static(a) => SideReach::Buffer(a.reach(slots)),
            Source::Wide(_) => SideReach::Buffer(BufferReach::ADDRESSES),
            Source::Arena(_) => SideReach::Arena,
        }
    }

    /// The same access, volatile.
    pub(super) fn volatile(self) -> Source {
        match self {
            Source::Static(a) => Source::Static(Access {
                volatile: true,
                ..a
            }),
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
    },
    /// `bitcast`, `addrspacecast`, or `freeze`: the operand itself.
    Copy { of: ValueId },
    /// `select c, t, f` (a side may be the null constant).
    Select { c: ValueId, t: Side, f: Side },
    /// A pointer loaded from memory: its guest address, then the resident-set search.
    LoadPointer(Source),
    /// A buffer pointer stored as a value: its guest address, an 8-byte leaf.
    StorePointer { to: Source, value: Side },
    /// `ptrtoint` of a buffer pointer to an `i<bits>` (at most 64): its guest address, truncated
    /// to the width.
    ToInt { of: Side, bits: u8 },
    /// `inttoptr` of an `i64`: the resident-set search.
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
    /// `icmp` of wide pointers (or the null constant): their Metal addresses compared.
    Compare {
        pred: IntPredicate,
        a: Side,
        b: Side,
    },
}

/// An operand of a wide pointer compare, `select`, store, or conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Ptr(ValueId),
    /// The null pointer constant (Metal address 0; the wide pointer `(0, 0, 0, 0)`).
    Null,
}

/// SPIR-V words of one use of the search: the root table's address and the call.
const CALL_WORDS: u32 = 24;
/// SPIR-V words of one wide access before its leaf: the pointer's fields, the check, the sink
/// selects, and the miss counter.
const ACCESS_WORDS: u32 = 320;
/// SPIR-V words of one wide pointer's Metal address: an entry read and an addition.
const ADDRESS_WORDS: u32 = 72;
/// SPIR-V words of one [`WideBase`]: the pointer's fields, the sink's address, and the miss
/// counter.
pub const BASE_WORDS: u32 = 256;

impl WideAccess {
    /// An upper estimate of the SPIR-V words of the access.
    pub(super) fn words(&self) -> u32 {
        self.leaf.cost().saturating_add(ACCESS_WORDS)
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
            DynStrategy::StorePointer { to, value } => DynStrategy::StorePointer {
                to: to.volatile(),
                value,
            },
            _ => return Err(refuse(AccessCause::Volatile)),
        })
    }

    /// The census name (`access.dynamic.<op>`) in the finished plan `slots`: a pointer loaded
    /// from or stored through a static-root pointer is qualified by the reach of its targets
    /// ([`BufferReach`]); through a wide pointer or an arena cell it is named apart.
    pub fn name(&self, slots: &AccessPlan) -> Cow<'static, str> {
        match self {
            DynStrategy::Gep { .. } => "access.dynamic.gep".into(),
            DynStrategy::Copy { .. } => "access.dynamic.pointer_copy".into(),
            DynStrategy::Select { .. } => "access.dynamic.pointer_select".into(),
            DynStrategy::LoadPointer(s) => match s {
                Source::Static(a) => a.reach(slots).qualify("access.dynamic.load_pointer"),
                Source::Wide(_) => "access.dynamic.load_pointer.wide".into(),
                Source::Arena(_) => "access.dynamic.load_pointer.arena".into(),
            },
            DynStrategy::StorePointer { to, .. } => match to {
                Source::Static(a) => a.reach(slots).qualify("access.dynamic.store_pointer"),
                Source::Wide(_) => "access.dynamic.store_pointer.wide".into(),
                Source::Arena(_) => "access.dynamic.store_pointer.arena".into(),
            },
            DynStrategy::ToInt { .. } => "access.dynamic.ptrtoint".into(),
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
            DynStrategy::Compare { .. } => "access.dynamic.compare".into(),
        }
    }

    /// An upper estimate of the SPIR-V words one use emits.
    pub fn words(&self) -> u32 {
        match self {
            DynStrategy::Gep { terms, .. } => {
                16u32.saturating_add(20u32.saturating_mul(terms.len() as u32))
            }
            DynStrategy::Copy { .. } => 2,
            DynStrategy::Select { .. } => 6,
            DynStrategy::LoadPointer(s) => s.words().saturating_add(CALL_WORDS),
            DynStrategy::StorePointer { to, .. } => to.words().saturating_add(ADDRESS_WORDS),
            DynStrategy::ToInt { .. } => ADDRESS_WORDS,
            DynStrategy::FromInt { .. } => CALL_WORDS,
            DynStrategy::Load(a) | DynStrategy::Store(a) => {
                a.leaf.cost().saturating_add(ACCESS_WORDS)
            }
            DynStrategy::SpeculativeLoad { access, .. } => access.words(),
            DynStrategy::Compare { .. } => 2 * ADDRESS_WORDS + 8,
        }
    }
}

/// The root set of `v` when it is a wide pointer.
/// Whether `v` is a wide pointer.
pub(super) fn is_wide(cx: &SelectCx<'_>, v: Value) -> bool {
    wide(cx, v).is_some()
}

fn wide(cx: &SelectCx<'_>, v: Value) -> Option<RootSetId> {
    match cx.memory.repr(v)? {
        Repr::BufPtr { roots, wide: true } => Some(roots),
        _ => None,
    }
}

/// The wide operand `v`: refused unless it is a wide pointer value (a constant pointer is not
/// materialized).
fn wide_operand(cx: &SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    if wide(cx, v).is_none() {
        return Err(refuse(AccessCause::ConstantOperand));
    }
    operand(cx, v)
}

/// Plan a read of wide pointer `v`'s root entry: its static slots go through the root table, so
/// the binder writes their entries. The slots are its root set's (`root_sets::SetFacts`), each
/// with a window; a root that is neither null, dynamic, nor an accessed buffer slot (the constant
/// blob, an arena, a slot the function never accesses and therefore has no root entry for) is
/// refused. A set's slots join the plan's once, at its first such read. Under the identity domains
/// the pointer carries its address, and no entry is read.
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
    operand(cx, v)
}

/// Plan a dereference of wide pointer `v` ([`plan_entry`]): the pointer is the address it holds,
/// used as it is, unchecked and uncounted.
pub(super) fn plan_deref(cx: &mut SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    plan_entry(cx, v)?;
    cx.families.access.dynamic.derefs = true;
    operand(cx, v)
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
/// incoming null constant is the null wide pointer (`pointer::phi_incoming`); a phi whose incoming
/// value is another constant or not wide is refused.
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
                stage: crate::memory::static_root::stage_of(entry),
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
fn pointer_leaf(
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
    })
}

/// A static-root load (or, `write`, store) of `leaf` through `ptr` (the access family's
/// `Access`), a speculative load where `speculative`: checked as at an offset that is not a
/// translation-time constant.
fn static_access(
    cx: &mut SelectCx<'_>,
    ptr: Value,
    leaf: Leaf,
    (write, speculative): (bool, bool),
    m: &mut Meter,
) -> Result<Access, Error> {
    let (targets, null) = static_roots(cx, ptr, m)?;
    let constant = super::fixed_offset(cx, ptr);
    let fixed = constant && !speculative;
    for t in &targets {
        let plan = cx
            .memory
            .slots
            .get(t.slot)
            .ok_or_else(|| cx.invariant("a target names a missing slot"))?;
        let slot = plan.slot;
        cx.push.insert(PushField::SlotBindOffset(slot));
        super::note_variable(cx, slot, fixed, !write);
        if !constant {
            super::note_indexed(cx, slot);
        }
    }
    Ok(Access {
        ptr: operand(cx, ptr)?,
        value: None,
        leaf,
        targets,
        null,
        coherence: None,
        volatile: false,
        blob: false,
        speculative,
    })
}

/// A stored value operand: an instruction or parameter value, or a constant the arith family
/// materializes.
fn stored_value(cx: &SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    if matches!(v, Value::Const(_)) {
        if cx.constant(v).is_none() {
            return Err(not_lowered(LowerFamily::Arith));
        }
        return cx
            .values
            .id(v)
            .ok_or_else(|| cx.invariant("a stored value out of range"));
    }
    operand(cx, v)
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
            DynStrategy::Gep { base, konst, terms }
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
            let side = |v: Value| -> Result<Side, Error> {
                if super::pointer::null_pointer(cx, v) {
                    return Ok(Side::Null);
                }
                wide_operand(cx, v).map(Side::Ptr)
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
            DynStrategy::FromInt {
                of: operand(cx, *v)?,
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
            let source = match cx.memory.repr(*ptr) {
                Some(Repr::BufPtr { wide: false, .. }) => {
                    Source::Static(static_access(cx, *ptr, leaf, (false, *speculative), m)?)
                }
                Some(Repr::BufPtr { wide: true, .. }) => Source::Wide(WideAccess {
                    ptr: plan_deref(cx, *ptr)?,
                    value: None,
                    leaf,
                    coherence: None,
                    volatile: false,
                }),
                // A pointer cell in threadgroup or private memory.
                _ => Source::Arena(cell(cx, *ptr, leaf, false)?),
            };
            DynStrategy::LoadPointer(source)
        }
        InstKind::Store {
            val,
            ptr,
            align,
            volatile: false,
            atomic: None,
        } if is_buffer_ptr(cx, *val) => {
            let value = stored(cx, *val)?;
            let ty = cx
                .value_ty(*val)
                .ok_or_else(|| cx.invariant("a stored pointer without a type"))?;
            let leaf = pointer_leaf(cx, ty, *align)?;
            let to = match cx.memory.repr(*ptr) {
                Some(Repr::BufPtr { wide: false, .. }) => {
                    Source::Static(static_access(cx, *ptr, leaf, (true, false), m)?)
                }
                _ => store_destination(cx, *ptr, leaf)?,
            };
            DynStrategy::StorePointer { to, value }
        }
        InstKind::Cast {
            op: CastOp::PtrToInt,
            v,
        } if is_buffer_ptr(cx, *v) => {
            let bits = match cx.entry.module.types().get(inst.ty) {
                Some(Type::Int(b @ 1..=64)) => *b,
                _ => return Err(refuse(AccessCause::PointerInteger)),
            };
            DynStrategy::ToInt {
                of: stored(cx, *v)?,
                bits,
            }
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
                cx.memory.proven_align(cx.entry, *ptr),
            )?;
            DynStrategy::Load(WideAccess {
                ptr: plan_deref(cx, *ptr)?,
                value: None,
                leaf,
                coherence: None,
                volatile: false,
            })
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
                cx.memory.proven_align(cx.entry, *ptr),
            )?;
            let value = stored_value(cx, *val)?;
            DynStrategy::Store(WideAccess {
                ptr: plan_deref(cx, *ptr)?,
                value: Some(value),
                leaf,
                coherence: None,
                volatile: false,
            })
        }
        InstKind::ICmp { pred, a, b } if wide(cx, *a).is_some() || wide(cx, *b).is_some() => {
            let mut side = |v: Value| -> Result<Side, Error> {
                if is_null(cx, v) {
                    return Ok(Side::Null);
                }
                plan_entry(cx, v).map(Side::Ptr)
            };
            DynStrategy::Compare {
                pred: *pred,
                a: side(*a)?,
                b: side(*b)?,
            }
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
            cx.memory.proven_align(cx.entry, *ptr),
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
    let access = super::access_with_leaf(cx, (*ptr, None), leaf, targets, (false, false, true))?;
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
    let proven = cx.memory.proven_align(cx.entry, ptr);
    let leaf = leaf::leaf_of(cx.entry, cx.profile, &cx.memory.layouts, ty, align, proven)?;
    let value = match value {
        Some(v) => Some(stored_value(cx, v)?),
        None => None,
    };
    let a = WideAccess {
        ptr: plan_deref(cx, ptr)?,
        value,
        leaf,
        coherence: Some(Coherence::Device),
        volatile: c.volatile,
    };
    crate::lower::sync::memory_model::require_vulkan(cx);
    Ok(Some(match c.kind {
        AccessKind::Load => DynStrategy::Load(a),
        AccessKind::Store => DynStrategy::Store(a),
    }))
}

/// A memory intrinsic's endpoint `v` when it is a wide pointer: its allocation, reached through the
/// root entry as a leaf access's (the access's leaf is replaced per unit); `None` for another
/// pointer.
pub(super) fn memory_endpoint(
    cx: &mut SelectCx<'_>,
    v: Value,
) -> Result<Option<WideAccess>, Error> {
    if wide(cx, v).is_none() {
        return Ok(None);
    }
    Ok(Some(WideAccess {
        ptr: plan_deref(cx, v)?,
        value: None,
        leaf: leaf::Leaf {
            form: Form {
                held: Held::Int {
                    bits: 8,
                    container: 32,
                },
                lanes: 1,
            },
            bytes: 1,
            path: Path::OneWord,
        },
        coherence: None,
        volatile: false,
    }))
}

/// Whether `v` is a device or constant pointer (a buffer pointer, whatever its roots).
fn is_buffer_ptr(cx: &SelectCx<'_>, v: Value) -> bool {
    matches!(
        cx.value_ty(v).and_then(|t| cx.entry.module.types().get(t)),
        Some(Type::Ptr {
            space: AddrSpace::Device | AddrSpace::Constant
        })
    )
}

/// A buffer pointer stored or converted to an integer: the null constant, or a wide pointer (every
/// root whose pointer escapes is in the dynamic component, so its guest address is exact from its
/// root entry). A pointer into the constant blob has no guest address, and any other operand is
/// refused.
fn stored(cx: &mut SelectCx<'_>, v: Value) -> Result<Side, Error> {
    if is_null(cx, v) {
        return Ok(Side::Null);
    }
    plan_entry(cx, v).map(Side::Ptr)
}

/// Where a stored pointer's 8-byte `leaf` is written through `ptr` when `ptr` is no static-root
/// buffer pointer: the address a wide pointer holds, or a pointer cell in an arena. Any other
/// destination (a typed object, a constant global) is refused.
pub(super) fn store_destination(
    cx: &mut SelectCx<'_>,
    ptr: Value,
    leaf: Leaf,
) -> Result<Source, Error> {
    Ok(match cx.memory.repr(ptr) {
        Some(Repr::BufPtr { wide: false, .. }) => {
            return Err(cx.invariant("a static-root destination of a stored pointer"))
        }
        Some(Repr::BufPtr { wide: true, .. }) => Source::Wide(WideAccess {
            ptr: plan_deref(cx, ptr)?,
            value: None,
            leaf,
            coherence: None,
            volatile: false,
        }),
        _ => Source::Arena(cell(cx, ptr, leaf, true)?),
    })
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
        contained: local::contained(cx, arena),
        volatile: false,
    })
}

/// Whether `v` is the null pointer: a null pointer constant (`null`, `undef`, or `poison`), or a
/// pointer whose only root is null at offset 0 (`pointer::null_pointer`).
fn is_null(cx: &SelectCx<'_>, v: Value) -> bool {
    super::pointer::null_pointer(cx, v)
}

fn align_of(a: Option<Align>) -> u64 {
    a.map_or(1, |a| a.bytes())
}

// ---- Emission ----

fn u64_ty(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })
}

/// The index operand `x` (held in `form`) as its 64-bit value.
fn index_u64(fb: &mut FunctionBuilder<'_>, x: SValue, form: IndexForm) -> BResult<SValue> {
    let u64_ = u64_ty(fb)?;
    match form {
        IndexForm::Wide => Ok(x),
        IndexForm::WordZero => fb.convert(ConvOp::UConvert, x, u64_),
        IndexForm::Word => fb.convert(ConvOp::SConvert, x, u64_),
        IndexForm::Narrow { bits } => {
            let s = k32(fb, 32 - u32::from(bits))?;
            let up = fb.binary(BinOp::ShiftLeftLogical, x, s)?;
            let v = fb.binary(BinOp::ShiftRightArithmetic, up, s)?;
            fb.convert(ConvOp::SConvert, v, u64_)
        }
        IndexForm::Bool => {
            let ones = k64(fb, u64::MAX)?;
            let zero = k64(fb, 0)?;
            fb.select(x, ones, zero)
        }
        IndexForm::BoolZero => {
            let one = k64(fb, 1)?;
            let zero = k64(fb, 0)?;
            fb.select(x, one, zero)
        }
    }
}

/// The wide pointer of fields `parts` (`[root, at, host, size]`): a pointer has no root entry
/// (every field but `at` is 0), so it is the address `at` alone.
fn wide_of(parts: [SValue; 4]) -> SValue {
    parts[1]
}

/// The fields of wide pointer value `p`, the address it holds: `[0, p, 0, 0]`, the constant zeros
/// folding where they are used ([`add64`]).
fn fields(fb: &mut FunctionBuilder<'_>, p: SValue) -> BResult<[SValue; 4]> {
    let zero = k64(fb, 0)?;
    Ok([zero, p, zero, zero])
}

/// `a + b` in `u64`: the other operand where one is the constant 0 (the `host` of an identity
/// wide pointer, [`fields`]).
fn add64(fb: &mut FunctionBuilder<'_>, a: SValue, b: SValue) -> BResult<SValue> {
    if fb.const_scalar(a)? == Some(0) {
        return Ok(b);
    }
    if fb.const_scalar(b)? == Some(0) {
        return Ok(a);
    }
    fb.binary(BinOp::IAdd, a, b)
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

/// A wide pointer's allocation in the open block: the root entry's fields the pointer carries and
/// the containment bounds, for the leaf accesses at displacements from it (a memory intrinsic's
/// units).
#[derive(Clone, Copy, Debug)]
pub struct WideBase {
    /// The entry's `host` (a `u64`).
    host: SValue,
    /// The pointer's `at` (a `u64`).
    at: SValue,
    /// The entry's `size` and the sink's address, under containment.
    bounds: Option<(SValue, SValue)>,
    /// The zero range's address (`PushField::ZeroAddress`), where the function's accesses take the
    /// null floor ([`DynamicPlan::derefs`]).
    zero: Option<SValue>,
    ops: WordOps,
    /// The narrow units the profile stores and loads directly (`psb::narrow_units`).
    units: Units,
}

/// Resolve wide pointer value `p` (a `u64vec4`, or an identity `u64`) for the accesses of `a`: with
/// its coherence (a `*_coherent` access's, or the function's own) and volatility.
pub(super) fn wide_base(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    p: SValue,
    a: &WideAccess,
) -> BResult<WideBase> {
    base_with(cx, fb, p, (a.coherence, a.volatile))
}

/// [`wide_base`] with the coherence (`None`: the function's own) and volatility `ops`.
fn base_with(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    p: SValue,
    ops: (Option<Coherence>, bool),
) -> BResult<WideBase> {
    let [_, at, host, _] = fields(fb, p)?;
    let zero = match cx.plan.families.access.dynamic.derefs {
        true => Some(cx.push_field(fb, PushField::ZeroAddress)?),
        false => None,
    };
    Ok(WideBase {
        host,
        at,
        bounds: None,
        zero,
        units: cx.plan.families.access.psb_units,
        ops: WordOps {
            coherence: ops
                .0
                .unwrap_or_else(|| crate::lower::sync::memory_model::coherence(cx.plan)),
            volatile: ops.1,
        },
    })
}

/// Load (or store `stored`) `leaf` at `d` bytes (a `u64`; `None` for 0) past `b`: the words at
/// `host + (a & ~3)` for `a = at + d`, contained: the normative check in `u64`, the access at
/// `select(inb, address, sink)`, and a load's value `select(inb, v, 0)`; an out-of-bounds store
/// lands in the write-only sink.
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
    let (aligned, low) = super::psb::split_word(fb, at)?;
    let base = add64(fb, b.host, aligned)?;
    let (base, low, inb) = match b.bounds {
        Some((size, sink)) => {
            let inb = contain::in_bounds(fb, at, size, u64::from(leaf.bytes))?;
            let base = fb.select(inb, base, sink)?;
            let zero = k32(fb, 0)?;
            let low = fb.select(inb, low, zero)?;
            (base, low, Some(inb))
        }
        None => (base, low, None),
    };
    let mut mem = PsbMem::at(base).with(b.ops).with_units(b.units);
    // Under the null floor a load reads each unit at the zero range, and a store runs nothing.
    let live = match b.zero {
        Some(zero) => {
            let floor = k64(fb, NULL_FLOOR)?;
            let live = fb.binary(BinOp::UGreaterThanEqual, at, floor)?;
            if stored.is_none() {
                mem = mem.outside(live, zero);
            }
            Some(live)
        }
        None => None,
    };
    match stored {
        None => {
            let v = leaf::load(fb, &mut mem, leaf, low)?;
            Ok(Some(match inb {
                Some(inb) => leaf::contained(fb, leaf, inb, v)?,
                None => v,
            }))
        }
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
                // An out-of-bounds store writes the sink, which no shader reads observably.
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

/// Where an atomic of `n` bytes (1, 2, 4, or 8) through wide pointer `ptr` operates: `host +
/// (at & ~(w - 1))` of the pointer's fields for the word size `w =
/// max(n, 4)`, naturally aligned as Metal atomic objects are, with the null floor's condition
/// where the function dereferences a wide pointer ([`DynamicPlan::derefs`]).
pub(super) fn atomic_address(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    ptr: ValueId,
    n: u32,
) -> BResult<AtomicAddress> {
    let p = cx.operand(fb, ptr)?;
    let [_, at, host, _] = fields(fb, p)?;
    let word = u64::from(n.max(4));
    let mask = k64(fb, !(word - 1))?;
    let aligned = fb.binary(BinOp::BitwiseAnd, at, mask)?;
    let addr = add64(fb, host, aligned)?;
    let byte = if n < 4 {
        let three = k64(fb, 3)?;
        let low = fb.binary(BinOp::BitwiseAnd, at, three)?;
        let u32_ = fb.module().ty(SType::Int {
            width: 32,
            signed: false,
        })?;
        Some(fb.convert(ConvOp::UConvert, low, u32_)?)
    } else {
        None
    };
    // Under the null floor an atomic runs nothing.
    let inb = match cx.plan.families.access.dynamic.derefs {
        true => {
            let floor = k64(fb, NULL_FLOOR)?;
            Some(fb.binary(BinOp::UGreaterThanEqual, at, floor)?)
        }
        false => None,
    };
    Ok(AtomicAddress { addr, byte, inb })
}

/// The `u64` `a` truncated to `i<bits>`, held as its value family holds it: an `i1` as a `bool`
/// (its low bit), a wider integer zero-extended in its container (a `u32` up to 32 bits, else a
/// `u64`).
fn truncated(fb: &mut FunctionBuilder<'_>, a: SValue, bits: u8) -> BResult<SValue> {
    match bits {
        1 => {
            let one = k64(fb, 1)?;
            let low = fb.binary(BinOp::BitwiseAnd, a, one)?;
            let zero = k64(fb, 0)?;
            fb.binary(BinOp::INotEqual, low, zero)
        }
        64 => Ok(a),
        33..=63 => {
            let m = k64(fb, (1u64 << bits) - 1)?;
            fb.binary(BinOp::BitwiseAnd, a, m)
        }
        _ => {
            let u32_ = fb.module().ty(SType::Int {
                width: 32,
                signed: false,
            })?;
            let w = fb.convert(ConvOp::UConvert, a, u32_)?;
            if bits == 32 {
                return Ok(w);
            }
            let m = k32(fb, (1u32 << bits) - 1)?;
            fb.binary(BinOp::BitwiseAnd, w, m)
        }
    }
}

/// The wide pointer of `side`: the operand, or `(0, 0, 0, 0)` for the null constant.
fn wide_side(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, side: Side) -> BResult<SValue> {
    match side {
        Side::Ptr(p) => cx.operand(fb, p),
        Side::Null => {
            let zero = k64(fb, 0)?;
            Ok(wide_of([zero; 4]))
        }
    }
}

/// The Metal address of wide pointer `side`, the address it holds (0 for the null constant).
fn metal_address(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, side: Side) -> BResult<SValue> {
    let p = match side {
        Side::Null => return k64(fb, 0),
        Side::Ptr(p) => cx.operand(fb, p)?,
    };
    // A wide pointer is the address it holds.
    Ok(p)
}

/// The Metal (guest) address of static-root fat pointer `fat` whose candidates are `targets`: for
/// the candidate its root names, `SlotGuestBase(slot)` (the bound buffer's `gpu_address + offset`)
/// plus the 64-bit displacement its `u32` offset stands for in the slot's window
/// (`psb::displacement`); 0 through the null root. Exact for every offset a Metal-defined access of
/// the window reaches.
pub(super) fn static_guest_address(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    targets: &[Target],
    fat: SValue,
) -> BResult<SValue> {
    let root = fb.composite_extract(fat, &[0])?;
    let m = fb.composite_extract(fat, &[1])?;
    let mut acc = k64(fb, 0)?;
    for t in targets {
        let Some(choice) = cx.plan.slots.get(t.slot).copied().flatten() else {
            return Err(cx.fail("a guest address names an unplanned slot"));
        };
        let start = match choice.window {
            crate::pipeline::interface::Window::Bounded { start, .. } => start,
            crate::pipeline::interface::Window::Whole => 0,
        };
        let base = super::pointer::slot_address(cx, fb, choice.slot)?;
        let disp = super::psb::displacement(fb, m, start)?;
        let guest = fb.binary(BinOp::IAdd, base, disp)?;
        let r = k32(fb, t.root)?;
        let here = fb.binary(BinOp::IEqual, root, r)?;
        acc = fb.select(here, guest, acc)?;
    }
    Ok(acc)
}

/// Plan the Metal addresses of the static-root candidates `targets` ([`static_guest_address`]):
/// their `SlotGuestBase` push fields, summed with displacements in `u64` arithmetic.
pub(super) fn plan_static_guest(cx: &mut SelectCx<'_>, targets: &[Target]) -> Result<(), Error> {
    for t in targets {
        let slot = cx
            .memory
            .slots
            .get(t.slot)
            .ok_or_else(|| cx.invariant("a guest address names a missing slot"))?
            .slot;
        cx.push.insert(PushField::SlotGuestBase(slot));
    }
    Ok(())
}

/// Emit dynamic strategy `s`, defining value `vid`.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    s: &DynStrategy,
) -> BResult<()> {
    let r = match s {
        DynStrategy::Gep { base, konst, terms } => {
            let p = cx.operand(fb, *base)?;
            let [root, mut off, host, size] = fields(fb, p)?;
            if *konst != 0 {
                let c = k64(fb, *konst)?;
                off = fb.binary(BinOp::IAdd, off, c)?;
            }
            for (v, stride, form) in terms {
                let x = cx.operand(fb, *v)?;
                let mut x = index_u64(fb, x, *form)?;
                if *stride != 1 {
                    let s = k64(fb, *stride)?;
                    x = fb.binary(BinOp::IMul, x, s)?;
                }
                off = fb.binary(BinOp::IAdd, off, x)?;
            }
            wide_of([root, off, host, size])
        }
        DynStrategy::Copy { of } => cx.operand(fb, *of)?,
        DynStrategy::Select { c, t, f } => {
            let c = cx.operand(fb, *c)?;
            let t = wide_side(cx, fb, *t)?;
            let f = wide_side(cx, fb, *f)?;
            fb.select(c, t, f)?
        }
        DynStrategy::FromInt { of } => {
            // The address is the pointer, with no search.
            cx.operand(fb, *of)?
        }
        DynStrategy::LoadPointer(Source::Static(a)) => {
            let p = cx.operand(fb, a.ptr)?;
            let m = fb.composite_extract(p, &[1])?;
            let Some(guest) = super::emit::access_at(cx, fb, a, p, m, None)? else {
                return Err(cx.fail("a pointer load without a value"));
            };
            guest
        }
        DynStrategy::LoadPointer(Source::Wide(a)) => {
            let Some(guest) = wide_access(cx, fb, a, None)? else {
                return Err(cx.fail("a pointer load without a value"));
            };
            guest
        }
        DynStrategy::LoadPointer(Source::Arena(a)) => {
            let Some(guest) = local::emit_access(cx, fb, a, None)? else {
                return Err(cx.fail("a pointer load without a value"));
            };
            guest
        }
        DynStrategy::StorePointer { to, value } => {
            let guest = metal_address(cx, fb, *value)?;
            return emit_store_word(cx, fb, to, guest);
        }
        DynStrategy::ToInt { of, bits } => {
            let a = metal_address(cx, fb, *of)?;
            truncated(fb, a, *bits)?
        }
        DynStrategy::Load(a) => match wide_access(cx, fb, a, None)? {
            Some(v) => v,
            None => return Err(cx.fail("a load without a value")),
        },
        DynStrategy::SpeculativeLoad { access, at, .. } => {
            // One candidate slot and no blob: the access reads no part of the pointer's value,
            // only its slot's address and bounds at offset `at`.
            let p = cx.operand(fb, access.ptr)?;
            let m = k32(fb, *at)?;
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
        DynStrategy::Compare { pred, a, b } => {
            let a = metal_address(cx, fb, *a)?;
            let b = metal_address(cx, fb, *b)?;
            let op = match pred {
                IntPredicate::Eq => BinOp::IEqual,
                IntPredicate::Ne => BinOp::INotEqual,
                IntPredicate::Ugt => BinOp::UGreaterThan,
                IntPredicate::Uge => BinOp::UGreaterThanEqual,
                IntPredicate::Ult => BinOp::ULessThan,
                IntPredicate::Ule => BinOp::ULessThanEqual,
                IntPredicate::Sgt => BinOp::SGreaterThan,
                IntPredicate::Sge => BinOp::SGreaterThanEqual,
                IntPredicate::Slt => BinOp::SLessThan,
                IntPredicate::Sle => BinOp::SLessThanEqual,
            };
            fb.binary(op, a, b)?
        }
    };
    cx.define(vid, r);
    Ok(())
}

/// Plan a load of the 8-byte word at buffer pointer `ptr` (of AIR type `ty`, aligned `align`) as
/// data, a `u64`: through a static root (a descriptor view or a static device-address slot), or
/// a wide pointer's root entry. An indirect-command object's handle load reads its field this
/// way (`access::object`).
pub(super) fn plan_word(
    cx: &mut SelectCx<'_>,
    ptr: Value,
    ty: crate::air::ir::TypeId,
    align: Option<Align>,
    m: &mut Meter,
) -> Result<Source, Error> {
    let leaf = pointer_leaf(cx, ty, align)?;
    Ok(match cx.memory.repr(ptr) {
        Some(Repr::BufPtr { wide: false, .. }) => {
            Source::Static(static_access(cx, ptr, leaf, (false, false), m)?)
        }
        Some(Repr::BufPtr { wide: true, .. }) => Source::Wide(WideAccess {
            ptr: plan_deref(cx, ptr)?,
            value: None,
            leaf,
            coherence: None,
            volatile: false,
        }),
        _ => return Err(refuse(AccessCause::PointerForm)),
    })
}

/// Store `word`, a stored pointer's 8-byte leaf value, where `s` writes it.
pub(super) fn emit_store_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Source,
    word: SValue,
) -> BResult<()> {
    match s {
        Source::Static(a) => {
            let p = cx.operand(fb, a.ptr)?;
            let m = fb.composite_extract(p, &[1])?;
            super::emit::access_at(cx, fb, a, p, m, Some(word))?;
        }
        Source::Wide(a) => {
            wide_access(cx, fb, a, Some(word))?;
        }
        Source::Arena(a) => {
            local::emit_access(cx, fb, a, Some(word))?;
        }
    }
    Ok(())
}

/// The 8-byte word `s` reads ([`plan_word`]), a `u64`.
pub(super) fn emit_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Source,
) -> BResult<SValue> {
    let word = match s {
        Source::Static(a) => {
            let p = cx.operand(fb, a.ptr)?;
            let m = fb.composite_extract(p, &[1])?;
            super::emit::access_at(cx, fb, a, p, m, None)?
        }
        Source::Wide(a) => wide_access(cx, fb, a, None)?,
        Source::Arena(a) => local::emit_access(cx, fb, a, None)?,
    };
    word.ok_or_else(|| cx.fail("an object word without a value"))
}

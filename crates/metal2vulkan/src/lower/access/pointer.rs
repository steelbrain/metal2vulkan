//! Pointer values.
//!
//! **Null constants.** `null`, `undef`, and `poison` pointers are the null root (provenance's
//! `Root::Null`, a valid refinement of the undefined ones). As a buffer pointer's operand they
//! are the null fat pointer of the value's width, `uvec2(0, 0)` or `u64vec2(0, 0)`
//! ([`null_value`]): the side of a `select` and a phi's incoming value, which the phi's copy on
//! its incoming edge materializes ([`phi_incoming`]), a GEP's base, and an access's pointer
//! ([`null_operand`]). Canonicalization rewrites every read of a gated-off buffer argument to
//! such a constant, so a null base is common. A dereference through the null root, which Metal
//! leaves undefined, keeps the access family's rules: a pointer that can only be null loads 0 and
//! drops its stores, one whose other candidates are slots is contained in them (one slot:
//! dereferenced at the null pointer's offset; several: the switch-at-use's default arm), and a wide
//! one is out of bounds. A pointer loaded through one that can only be null is the null pointer
//! itself (`PtrOp::NullLoad`), and a texture or sampler so loaded the null handle
//! (`HandleStrategy::NullLoad`): provenance makes each a value of the null root alone, as the zero
//! that load reads, so what a gated-off argument buffer holds is null however deep it is reached.
//!
//! **Compares** of device and constant pointers ([`PointerValue::CompareOffsets`],
//! [`PointerValue::CompareAddresses`]) compare Metal addresses:
//!
//! - Two pointers into one object whose address never enters the result compare their offsets:
//!   two static fat pointers whose root sets are the same single slot (no null), two pointers
//!   into the constant blob, or two into one typed constant global (`memory::alloca`). Equality
//!   compares the `u32` offsets; an unsigned order compares them relative to the start of the
//!   2³² bytes both displacements lie in (the proven offset range's start when both ranges fit
//!   one such span, else the slot's span below). The blob and a typed constant have no
//!   Metal address the function can read, so a signed order on them, and any compare between
//!   them and another object, stays refused.
//! - Every other compare of static fat pointers, wide pointers, and null compares addresses. A
//!   static fat pointer's address is its candidate slot's `SlotGuestBase` (the bound buffer's
//!   `gpu_address + offset`; 0 when the slot is unbound, which is what Metal passes for a `nil`
//!   buffer) plus the 64-bit displacement its `u32` offset stands for, and through the null root
//!   that displacement alone. The displacement is the unique value congruent to the offset in the
//!   2³² bytes starting at the pointer's proven offset range when that range fits them (exact by
//!   the analysis), else in the slot's span: the binding's first 2³² bytes when the slot's window
//!   lies in them, which hold every pointer an access reaches and every pointer MSL lets the
//!   function form from the argument (C++ pointer arithmetic stays within `[b, b + size]`, and a
//!   descriptor slot's range is at most `maxStorageBufferRange`), else the 2³² bytes from the
//!   window's start (every pointer an access reaches). A slot whose address only a compare observes
//!   is a `Whole` window. A wide pointer's address is the `u64` it holds. Every address is a
//!   `u64`, and `SlotGuestBase` is placed as a `uvec2` (the same eight bytes).
//!
//! **Stored and converted pointers** ([`PointerValue::ToInt`], [`PointerValue::StorePointer`]).
//! An escaping slot root stays static (`memory::plan`), so `ptrtoint` of a static fat pointer is
//! its Metal address as above, truncated to the integer's width (a `bool` its low bit), and a
//! stored one is that address as an 8-byte leaf (stored pointers are guest addresses) through its
//! destination, as `dynamic` stores a wide pointer's: a static-root pointer, a wide pointer (a
//! pointer loaded from memory or made from an integer, at the address it holds), or a pointer cell
//! in an arena (an open cell, whose bytes are read at an offset only the run knows).
//!
//! **Handles of the other families.** A command buffer, pipeline state, acceleration structure, or
//! function table loaded from an argument buffer, or any access-family instruction on one, is
//! refused as its family is when it is a parameter (`lower::select::param_family`):
//! `ArgumentBufferObjects`, `RayTracing`, or `DynamicCall`, all `NotImplemented`.

use std::borrow::Cow;

use crate::air::ir::{
    Align, CastOp, Const, Inst, InstId, InstKind, IntPredicate, Type, TypeId, Value, ValueId,
};
use crate::budget::Meter;
use crate::error::{AccessCause, Error, Feature, Unsupported};
use crate::lower::arith::{Form, Held};
use crate::lower::emit::{EmitCx, SlotMemo};
use crate::lower::select::SelectCx;
use crate::memory::leaf::{k32, Leaf, Path};
use crate::memory::provenance::{HandleClass, OffsetRange, Repr};
use crate::memory::roots::k64;
use crate::pipeline::interface::Window;
use crate::pipeline::sym::{PushField, SlotRef};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, Value as SValue};
use crate::spirv::ir::{BinOp, ConstBits, Constant, ConvOp, Type as SType};

use super::dynamic::Source;
use super::emit::fat_part;
use super::local::{self, Home, LocalPtr};
use super::{blob, buffer_roots, dynamic, operand, psb, refuse, statics, AccessPlan};

/// Bytes a `u32` offset tells apart.
const SPAN: i128 = 1 << 32;

/// Where a compare operand's Metal address comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Addr {
    /// The null pointer constant (`null`, `undef`, or `poison`): address 0.
    Null,
    /// A static-root fat pointer.
    Static(StaticAddr),
    /// A wide pointer: `guest + bind_offset + offset` of its root entry.
    Wide(ValueId),
}

/// A static-root fat pointer's address: per candidate, `SlotGuestBase` plus its displacement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticAddr {
    pub ptr: ValueId,
    /// The candidate slots: (memory-plan slot, root number).
    pub targets: Vec<(usize, u32)>,
    /// The pointer may be null (root 0), whose address is its displacement alone.
    pub null: bool,
    /// The start of the 2³² bytes the displacement lies in when the proven offset range fixes
    /// one; else each candidate slot's span (`window_start`; 0 through the null root).
    pub start: Option<i64>,
}

/// An offset operand of a same-object compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Offset {
    /// A static fat pointer (its offset part).
    Fat(ValueId),
    /// A blob or typed-constant offset.
    Local(LocalPtr),
}

/// The pointer-value strategies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointerValue {
    /// `icmp` of two pointers into one object, by their offsets (`start` for an unsigned
    /// order; `slot` names the slot whose span applies when `start` is `None`).
    CompareOffsets {
        pred: IntPredicate,
        a: Offset,
        b: Offset,
        start: Option<i64>,
        slot: Option<usize>,
    },
    /// `icmp` of Metal addresses.
    CompareAddresses {
        pred: IntPredicate,
        a: Addr,
        b: Addr,
    },
    /// `ptrtoint` of a static fat pointer to `i<bits>`.
    ToInt { of: Addr, bits: u8 },
    /// A static fat pointer stored as its 8-byte Metal address through a static-root pointer, a
    /// wide pointer, or an arena's pointer cell.
    StorePointer { to: Box<Source>, value: Addr },
}

/// SPIR-V words of one candidate's address: the guest base, the displacement, the sum, and the
/// root select.
const CANDIDATE_WORDS: u32 = 48;

impl Addr {
    fn words(&self) -> u32 {
        match self {
            Addr::Null => 4,
            Addr::Static(s) => (s.targets.len() as u32 + u32::from(s.null))
                .saturating_add(1)
                .saturating_mul(CANDIDATE_WORDS),
            Addr::Wide(_) => 80,
        }
    }
}

impl PointerValue {
    /// The volatile form of a pointer store (`access::volatile_form`): the words of the stored
    /// Metal address carry `Volatile`; the refusal of any other strategy.
    pub(super) fn volatile(self) -> Result<PointerValue, Error> {
        match self {
            PointerValue::StorePointer { to, value } => Ok(PointerValue::StorePointer {
                to: Box::new((*to).volatile()),
                value,
            }),
            _ => Err(refuse(AccessCause::Volatile)),
        }
    }

    /// The census name (`access.pointer.<op>`) in the finished plan `slots`: a pointer store
    /// through a static-root pointer qualified by the reach of its destination
    /// ([`BufferReach`](super::BufferReach)); through a wide pointer or an arena cell it is named
    /// apart.
    pub fn name(&self, slots: &AccessPlan) -> Cow<'static, str> {
        match self {
            PointerValue::CompareOffsets { .. } => "access.pointer.compare_offsets".into(),
            PointerValue::CompareAddresses { .. } => "access.pointer.compare_addresses".into(),
            PointerValue::ToInt { .. } => "access.pointer.ptrtoint".into(),
            PointerValue::StorePointer { to, .. } => match &**to {
                Source::Static(a) => a.reach(slots).qualify("access.pointer.store_pointer"),
                Source::Wide(_) => "access.pointer.store_pointer.wide".into(),
                Source::Arena(_) => "access.pointer.store_pointer.arena".into(),
            },
        }
    }

    /// An upper estimate of the SPIR-V words one use emits.
    pub fn words(&self) -> u32 {
        match self {
            PointerValue::CompareOffsets { .. } => 24,
            PointerValue::CompareAddresses { a, b, .. } => {
                a.words().saturating_add(b.words()).saturating_add(8)
            }
            PointerValue::ToInt { of, .. } => of.words().saturating_add(16),
            PointerValue::StorePointer { to, value } => {
                to.words().saturating_add(value.words()).saturating_add(8)
            }
        }
    }
}

/// Whether `v` is a device or constant pointer constant that is the null root: `null`, `undef`,
/// or `poison`. A threadgroup or private null is not: the arena families hold those pointers as
/// offsets with no null value, so such a constant operand stays refused there.
/// Whether `v` is the null pointer constant (or an undefined pointer), in any space.
pub(super) fn null_pointer_constant(cx: &SelectCx<'_>, v: Value) -> bool {
    let Value::Const(c) = v else { return false };
    matches!(
        cx.entry.module.consts().get(c).map(|k| &k.value),
        Some(Const::Null | Const::Undef | Const::Poison)
    )
}

pub(super) fn null_constant(cx: &SelectCx<'_>, v: Value) -> bool {
    let Value::Const(c) = v else { return false };
    matches!(
        cx.entry.module.consts().get(c).map(|k| &k.value),
        Some(Const::Null | Const::Undef | Const::Poison)
    ) && buffer_space(cx, v)
}

/// Whether `v` is a device or constant pointer that can only be null: the null constant, or a
/// pointer whose only root is null (`memory::provenance`: a null constant displaced, or a pointer
/// loaded through one, as a load through a gated-off buffer argument reads zero).
pub(super) fn only_null(cx: &SelectCx<'_>, v: Value) -> bool {
    null_constant(cx, v)
        || matches!(
            cx.memory.repr(v),
            Some(Repr::BufPtr { roots, .. })
                if cx.memory.roots(roots) == [crate::memory::provenance::Root::Null]
        )
}

/// Whether `v` is the null pointer, Metal address 0: the null constant, or a device or constant
/// pointer whose only root is null at offset 0 (a pointer loaded through the null pointer, or a
/// merge of such pointers). A wide pointer's `select` or compare takes it as its null side.
pub(super) fn null_pointer(cx: &SelectCx<'_>, v: Value) -> bool {
    null_constant(cx, v)
        || (only_null(cx, v) && cx.memory.offset(v) == Some(OffsetRange::Span { lo: 0, hi: 0 }))
}

/// Whether instruction value `v` reads a pointer through one that can only be null: a load
/// through such a pointer, or the `inttoptr` of an integer so loaded (the integer round trip of a
/// pointer, `memory::provenance::round_trip`). Such a load reads zero, so provenance makes the
/// pointer it reads null alone (a texture or sampler the null handle), and its value is the null
/// pointer of its form, read from no memory (`PtrOp::NullLoad`, `HandleStrategy::NullLoad`).
pub(super) fn null_load(cx: &SelectCx<'_>, v: Value) -> bool {
    let Value::Inst(id) = v else { return false };
    let address = match cx.body.insts.get(id).map(|i| &i.kind) {
        Some(InstKind::Load {
            ptr, atomic: None, ..
        }) => *ptr,
        Some(InstKind::Cast {
            op: CastOp::IntToPtr,
            v: Value::Inst(l),
        }) => match cx.body.insts.get(*l).map(|i| &i.kind) {
            Some(InstKind::Load {
                ptr,
                volatile: false,
                atomic: None,
                ..
            }) => *ptr,
            _ => return false,
        },
        _ => return false,
    };
    let null_only = |roots: &[crate::memory::provenance::Root]| {
        roots == [crate::memory::provenance::Root::Null]
    };
    only_null(cx, address)
        && match cx.memory.repr(v) {
            Some(Repr::BufPtr { roots, .. } | Repr::Handle { cands: roots, .. }) => {
                null_only(cx.memory.roots(roots))
            }
            _ => false,
        }
}

/// Whether AIR value `src` is a pointer loaded through the null pointer, as selection lowered it
/// (`PtrOp::NullLoad`): the null pointer, whatever the phi it enters holds.
fn null_load_source(cx: &EmitCx<'_>, src: ValueId) -> bool {
    matches!(
        cx.plan.strategy(src),
        Some(crate::lower::strategy::Strategy::Access(
            super::AccessStrategy::Pointer(super::PtrOp::NullLoad)
        ))
    )
}

/// The feature a handle of `class` is refused as, when no lowering here owns it: as its family
/// is for a parameter of that role (`lower::select::param_family`).
fn unlowered(class: HandleClass) -> Option<Feature> {
    match class {
        HandleClass::Texture | HandleClass::Sampler | HandleClass::Event => None,
        HandleClass::MeshGrid | HandleClass::Mesh => Some(Feature::MeshShading),
        // Read only as the interpolant of an interpolation function (`lower::stage_io`).
        HandleClass::Interpolant => Some(Feature::PullModelInterpolation),
        HandleClass::AccelerationStructure => Some(Feature::RayTracing),
        HandleClass::FunctionTable => Some(Feature::DynamicCall),
        HandleClass::IntersectionTable => Some(Feature::IntersectionFunctionTable),
        HandleClass::Command
        | HandleClass::ComputePipelineState
        | HandleClass::RenderPipelineState => Some(Feature::ArgumentBufferObjects),
        // Read for a render command's setter alone, whose state no record holds.
        HandleClass::DepthStencilState => Some(Feature::IndirectRenderState),
    }
}

/// The feature of value `v`'s handle class, when it is a handle no lowering here owns.
fn unlowered_handle(cx: &SelectCx<'_>, v: Value) -> Option<Feature> {
    match cx.memory.repr(v)? {
        Repr::Handle { class, .. } | Repr::HandleArray { class } => unlowered(class),
        _ => None,
    }
}

/// Whether `v` is a device or constant pointer.
fn buffer_space(cx: &SelectCx<'_>, v: Value) -> bool {
    matches!(
        cx.value_ty(v).and_then(|t| cx.entry.module.types().get(t)),
        Some(Type::Ptr {
            space: crate::air::ir::AddrSpace::Device | crate::air::ir::AddrSpace::Constant
        })
    )
}

/// The start of the 2³² bytes pointer `v`'s proven offset range lies in, when it fits them.
fn range_start(cx: &SelectCx<'_>, v: Value) -> Option<i64> {
    match cx.memory.offset(v)? {
        OffsetRange::Span { lo, hi } if i128::from(hi) - i128::from(lo) < SPAN => Some(lo),
        _ => None,
    }
}

/// The start of the 2³² bytes both `a`'s and `b`'s proven offset ranges lie in, if any.
fn common_start(cx: &SelectCx<'_>, a: Value, b: Value) -> Option<i64> {
    match (cx.memory.offset(a)?, cx.memory.offset(b)?) {
        (OffsetRange::Span { lo: l1, hi: h1 }, OffsetRange::Span { lo: l2, hi: h2 }) => {
            let (lo, hi) = (l1.min(l2), h1.max(h2));
            (i128::from(hi) - i128::from(lo) < SPAN).then_some(lo)
        }
        _ => None,
    }
}

/// A compare operand, classified.
enum Kind {
    Null,
    Wide,
    Fat,
    Blob,
    Constant(u32),
}

fn kind(cx: &SelectCx<'_>, v: Value) -> Result<Kind, Error> {
    if null_constant(cx, v) {
        return Ok(Kind::Null);
    }
    match cx.memory.repr(v) {
        Some(Repr::BufPtr { wide: true, .. }) => Ok(Kind::Wide),
        Some(Repr::BufPtr { wide: false, .. }) => match blob::is_blob(cx, v)? {
            true => Ok(Kind::Blob),
            false => Ok(Kind::Fat),
        },
        _ => match local::home_of(cx, v) {
            Some(Home::Constant(k)) => Ok(Kind::Constant(k)),
            _ => Err(refuse(AccessCause::PointerForm)),
        },
    }
}

fn unsigned_or_equality(pred: IntPredicate) -> bool {
    !matches!(
        pred,
        IntPredicate::Sgt | IntPredicate::Sge | IntPredicate::Slt | IntPredicate::Sle
    )
}

/// The single candidate slot of static fat pointer `v` when it has exactly one and may be
/// neither null nor in the blob.
fn single_slot(cx: &SelectCx<'_>, v: Value) -> Result<Option<usize>, Error> {
    let s = statics(cx, v)?;
    Ok(match &*s.targets {
        [t] if !s.null && !s.in_blob => Some(t.slot),
        _ => None,
    })
}

/// The address of compare operand `v`: its slots' guest bases become push fields, and a slot
/// whose address only a compare observes gets a window (`access::finish_slots`).
fn address(cx: &mut SelectCx<'_>, v: Value, k: &Kind, m: &mut Meter) -> Result<Addr, Error> {
    match k {
        Kind::Null => Ok(Addr::Null),
        Kind::Wide => Ok(Addr::Wide(dynamic::plan_entry(cx, v)?)),
        Kind::Fat => {
            let (targets, null, in_blob) = buffer_roots(cx, v, m)?;
            // The blob has no Metal address the function can read.
            if in_blob {
                return Err(refuse(AccessCause::ConstantAddress));
            }
            let mut out = Vec::with_capacity(targets.len());
            for t in &targets {
                let slot = cx
                    .memory
                    .slots
                    .get(t.slot)
                    .ok_or_else(|| cx.invariant("a compared pointer names a missing slot"))?
                    .slot;
                cx.push.insert(PushField::SlotGuestBase(slot));
                cx.families.access.observed.insert(t.slot);
                out.push((t.slot, t.root));
            }
            Ok(Addr::Static(StaticAddr {
                ptr: operand(cx, v)?,
                targets: out,
                null,
                start: range_start(cx, v),
            }))
        }
        Kind::Blob | Kind::Constant(_) => Err(refuse(AccessCause::ConstantAddress)),
    }
}

/// Select `icmp pred a, b` of device or constant pointers, or `None` for a compare another
/// module selects: of thread or threadgroup pointers (the arena family's), and of wide pointers
/// with each other or with null (`dynamic`).
fn compare(
    cx: &mut SelectCx<'_>,
    pred: IntPredicate,
    a: Value,
    b: Value,
    m: &mut Meter,
) -> Result<Option<PointerValue>, Error> {
    if !buffer_space(cx, a) {
        return Ok(None);
    }
    let (ka, kb) = (kind(cx, a)?, kind(cx, b)?);
    Ok(Some(match (&ka, &kb) {
        (Kind::Wide, Kind::Wide | Kind::Null) | (Kind::Null, Kind::Wide) => return Ok(None),
        (Kind::Blob, Kind::Blob) if unsigned_or_equality(pred) => PointerValue::CompareOffsets {
            pred,
            a: Offset::Local(blob::blob_ptr(cx, a)?),
            b: Offset::Local(blob::blob_ptr(cx, b)?),
            start: Some(0),
            slot: None,
        },
        (Kind::Constant(i), Kind::Constant(j)) if i == j && unsigned_or_equality(pred) => {
            let home = Home::Constant(*i);
            PointerValue::CompareOffsets {
                pred,
                a: Offset::Local(local::local_ptr(cx, a, home)?),
                b: Offset::Local(local::local_ptr(cx, b, home)?),
                start: Some(0),
                slot: None,
            }
        }
        (Kind::Fat, Kind::Fat)
            if unsigned_or_equality(pred)
                && single_slot(cx, a)?.is_some()
                && single_slot(cx, a)? == single_slot(cx, b)? =>
        {
            PointerValue::CompareOffsets {
                pred,
                a: Offset::Fat(operand(cx, a)?),
                b: Offset::Fat(operand(cx, b)?),
                start: common_start(cx, a, b),
                slot: single_slot(cx, a)?,
            }
        }
        (Kind::Null | Kind::Fat | Kind::Wide, Kind::Null | Kind::Fat | Kind::Wide) => {
            PointerValue::CompareAddresses {
                pred,
                a: address(cx, a, &ka, m)?,
                b: address(cx, b, &kb, m)?,
            }
        }
        _ => return Err(refuse(AccessCause::PointerCompare)),
    }))
}

/// Whether stored or converted pointer `v` takes the static form here: a static fat pointer, whose
/// root stays static where it escapes (`memory::plan`). Every other pointer is `dynamic`'s (or
/// refused there).
fn static_escape(cx: &SelectCx<'_>, v: Value) -> Result<Option<Kind>, Error> {
    if !buffer_space(cx, v) {
        return Ok(None);
    }
    Ok(match kind(cx, v) {
        Ok(Kind::Fat) => Some(Kind::Fat),
        _ => None,
    })
}

/// The 8-byte leaf of a stored Metal address of AIR pointer type `ty` (a `u64`).
fn address_leaf(cx: &SelectCx<'_>, ty: TypeId, align: Option<Align>) -> Result<Leaf, Error> {
    if cx.memory.layouts.store_size(ty) != Some(8) {
        return Err(refuse(AccessCause::PointerSize));
    }
    let held = Held::Int {
        bits: 64,
        container: 64,
    };
    Ok(Leaf {
        form: Form { held, lanes: 1 },
        bytes: 8,
        path: if align.map_or(1, |a| a.bytes()) >= 4 {
            Path::Aligned
        } else {
            Path::Bytes
        },
    })
}

/// A store of pointer `val` (taking the static form) through `ptr`: a leaf store of its
/// address through a static-root destination, at the address a wide one holds, or into an arena's
/// pointer cell (`dynamic::store_destination`). A destination in the blob, a typed object or a
/// constant global is refused.
fn store_pointer(
    cx: &mut SelectCx<'_>,
    val: Value,
    k: Kind,
    ptr: Value,
    align: Option<Align>,
    m: &mut Meter,
) -> Result<PointerValue, Error> {
    let ty = cx
        .value_ty(val)
        .ok_or_else(|| cx.invariant("a stored pointer without a type"))?;
    let leaf = address_leaf(cx, ty, align)?;
    let to = match cx.memory.repr(ptr) {
        Some(Repr::BufPtr { wide: false, .. }) => {
            let (targets, null, in_blob) = buffer_roots(cx, ptr, m)?;
            if in_blob {
                return Err(refuse(AccessCause::ConstantAddress));
            }
            Source::Static(super::access_with_leaf(
                cx,
                (ptr, None),
                leaf,
                targets,
                (null, false, false),
            )?)
        }
        _ => dynamic::store_destination(cx, ptr, leaf)?,
    };
    Ok(PointerValue::StorePointer {
        to: Box::new(to),
        value: address(cx, val, &k, m)?,
    })
}

/// Select the pointer-value strategy of `inst`, or `None` when another module selects it. An
/// instruction on a handle of another family is refused as that family.
pub fn select(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
    m: &mut Meter,
) -> Result<Option<PointerValue>, Error> {
    let mut family = unlowered_handle(cx, Value::Inst(at));
    inst.kind.for_each_value(|v| {
        if family.is_none() {
            family = unlowered_handle(cx, v);
        }
    });
    if let Some(f) = family {
        return Err(Unsupported::not_implemented(f).into());
    }
    match &inst.kind {
        InstKind::ICmp { pred, a, b } => compare(cx, *pred, *a, *b, m),
        InstKind::Cast {
            op: CastOp::PtrToInt,
            v,
        } => {
            let Some(k) = static_escape(cx, *v)? else {
                return Ok(None);
            };
            let bits = match cx.entry.module.types().get(inst.ty) {
                Some(Type::Int(b @ 1..=64)) => *b,
                _ => return Err(refuse(AccessCause::PointerInteger)),
            };
            Ok(Some(PointerValue::ToInt {
                of: address(cx, *v, &k, m)?,
                bits,
            }))
        }
        InstKind::Store {
            val,
            ptr,
            align,
            volatile: false,
            atomic: None,
        } => match static_escape(cx, *val)? {
            Some(k) => store_pointer(cx, *val, k, *ptr, *align, m).map(Some),
            None => Ok(None),
        },
        _ => Ok(None),
    }
}

// ---- Emission ----

/// The null pointer in representation `ty` (a narrow or wide fat pointer, or a device address),
/// or `None` for another representation.
pub fn null_value(fb: &mut FunctionBuilder<'_>, ty: &DemoteTy) -> BResult<Option<SValue>> {
    if *ty == DemoteTy::Address {
        return super::psb::k64(fb, 0).map(Some);
    }
    // A fat pointer `(root, offset)`.
    let (width, len) = match ty {
        DemoteTy::FatPtr => (32, 2),
        _ => return Ok(None),
    };
    let elem = fb.module().ty(SType::Int {
        width,
        signed: false,
    })?;
    let vec = fb.module().ty(SType::Vector { elem, len })?;
    let zero = fb.module().constant(Constant::Scalar {
        ty: elem,
        bits: ConstBits(0),
    })?;
    let c = fb.module().constant(Constant::Composite {
        ty: vec,
        parts: vec![zero; len as usize].into(),
    })?;
    Ok(Some(fb.module().const_value(c)?))
}

/// Whether AIR value `v` is a device or constant pointer constant that is the null root (the
/// emitter's view of [`null_constant`]).
fn null_source(cx: &EmitCx<'_>, v: ValueId) -> bool {
    let Some(Value::Const(c)) = cx.plan.values.value(v) else {
        return false;
    };
    let Some(k) = cx.entry.module.consts().get(c) else {
        return false;
    };
    matches!(k.value, Const::Null | Const::Undef | Const::Poison)
        && matches!(
            cx.entry.module.types().get(k.ty),
            Some(Type::Ptr {
                space: crate::air::ir::AddrSpace::Device | crate::air::ir::AddrSpace::Constant
            })
        )
}

/// The value of AIR value `v` when it is a null device or constant pointer constant used as a
/// plain operand: the null narrow fat pointer `uvec2(0, 0)`, the only representation such an
/// operand takes (a null root joins no wide component, and the wide forms' null sides are
/// explicit). `None` for any other value.
pub fn null_operand(
    cx: &EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    v: ValueId,
) -> BResult<Option<SValue>> {
    if !null_source(cx, v) {
        return Ok(None);
    }
    null_value(fb, &DemoteTy::FatPtr)
}

/// The value phi `phi`'s copy on an incoming edge stores for incoming value `src`: a null
/// pointer constant in the phi's representation, else `src`'s value.
pub fn phi_incoming(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    phi: ValueId,
    src: ValueId,
) -> BResult<SValue> {
    // A handle phi's constant handle, or a handle word's.
    if let Some(x) = super::handle::phi_constant(cx, fb, phi, src)? {
        return Ok(x);
    }
    // A null thread pointer into an arena that keeps its first word for null is offset 0
    // (`memory::plan::ArenaLayout::null_word`); the families whose offsets have no null refuse
    // a phi with a constant incoming value (`access::local::lowered_pointer`).
    if null_thread_source(cx, src) && phi_ty(cx, phi) == Some(DemoteTy::ArenaOffset) {
        return k32(fb, 0);
    }
    if null_source(cx, src) || null_load_source(cx, src) {
        let ty = cx
            .plan
            .phis
            .binary_search_by_key(&phi, |(v, _)| *v)
            .ok()
            .and_then(|i| cx.plan.phis.get(i))
            .map(|(_, t)| t.clone());
        if let Some(ty) = ty {
            if let Some(x) = null_value(fb, &ty)? {
                return Ok(x);
            }
        }
    }
    cx.operand(fb, src)
}

/// The lowered type of phi `phi`.
fn phi_ty(cx: &EmitCx<'_>, phi: ValueId) -> Option<DemoteTy> {
    cx.plan
        .phis
        .binary_search_by_key(&phi, |(v, _)| *v)
        .ok()
        .and_then(|i| cx.plan.phis.get(i))
        .map(|(_, t)| t.clone())
}

/// Whether AIR value `v` is a thread pointer constant that is the null root.
fn null_thread_source(cx: &EmitCx<'_>, v: ValueId) -> bool {
    let Some(Value::Const(c)) = cx.plan.values.value(v) else {
        return false;
    };
    let Some(k) = cx.entry.module.consts().get(c) else {
        return false;
    };
    matches!(k.value, Const::Null | Const::Undef | Const::Poison)
        && matches!(
            cx.entry.module.types().get(k.ty),
            Some(Type::Ptr {
                space: crate::air::ir::AddrSpace::Thread
            })
        )
}

/// Whether buffer slots' `SlotGuestBase` words are their Metal addresses less
/// [`SLOT_ADDRESS_BIAS`](super::SLOT_ADDRESS_BIAS), as the runtime pushes them. A replay variant
/// reads each slot's address itself from its root entry.
fn biased(cx: &EmitCx<'_>) -> bool {
    !cx.plan.families.access.replay
}

/// Buffer slot `slot`'s `SlotGuestBase` word (a `uvec2`, low word first) as a `u64`.
fn slot_word(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, slot: SlotRef) -> BResult<SValue> {
    let v = cx.push_field(fb, PushField::SlotGuestBase(slot))?;
    let u64_ = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;
    fb.convert(ConvOp::Bitcast, v, u64_)
}

/// Buffer slot `slot`'s Metal address, the bound buffer's `gpuAddress` plus the bind offset, as a
/// `u64`: its `SlotGuestBase` word, plus
/// [`SLOT_ADDRESS_BIAS`](super::SLOT_ADDRESS_BIAS) where the word is biased ([`biased`]), added to
/// the low word with the carry into the high word (`psb::add_slot_offset`). Made once, before the
/// body ([`make_ahead`]). What a pointer compare, a converted or stored pointer, and an access
/// from the word below it read.
pub(super) fn slot_address(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    slot: SlotRef,
) -> BResult<SValue> {
    let key = SlotMemo::Address(slot);
    if let Some(address) = cx.recall_slot(fb, key) {
        return Ok(address);
    }
    let address = match biased(cx) {
        false => slot_word(cx, fb, slot)?,
        true => {
            let base = direct_base(cx, fb, slot)?;
            let bias = k32(fb, super::SLOT_ADDRESS_BIAS as u32)?;
            psb::add_slot_offset(fb, base, bias)?
        }
    };
    cx.remember_slot(fb, key, address);
    Ok(address)
}

/// Make buffer slot `slot`'s direct base ([`direct_base`]) and Metal address ([`slot_address`])
/// in the open block, where every later block recalls them: `EmitCx::load_push_fields` makes them
/// in the function's first block, before the body, so no application of a function the body
/// repeats makes them inside itself.
pub(crate) fn make_ahead(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    slot: SlotRef,
) -> BResult<()> {
    direct_base(cx, fb, slot)?;
    slot_address(cx, fb, slot)?;
    Ok(())
}

/// Buffer slot `slot`'s Metal address less [`SLOT_ADDRESS_BIAS`](super::SLOT_ADDRESS_BIAS), as its
/// low and high words: its biased `SlotGuestBase` word ([`biased`]). The base an access reached
/// from the slot's own address adds its biased offset to (`psb::prepare_direct`), made once,
/// before the body ([`make_ahead`]), so each access adds its offset to the low word and the carry
/// to the high word, and no more. Only the identity domains reach a slot so, and they refuse a
/// device-replay variant, whose word is not biased (`select::identity_admits`): an unbiased word
/// here is an invariant error.
pub(super) fn direct_base(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    slot: SlotRef,
) -> BResult<psb::Pair> {
    let (lo, hi) = (
        SlotMemo::DirectBase(slot, false),
        SlotMemo::DirectBase(slot, true),
    );
    if let (Some(lo), Some(hi)) = (cx.recall_slot(fb, lo), cx.recall_slot(fb, hi)) {
        return Ok(psb::Pair { lo, hi });
    }
    if !biased(cx) {
        return Err(cx.fail("a direct access of a slot whose SlotGuestBase word is not biased"));
    }
    let v = cx.push_field(fb, PushField::SlotGuestBase(slot))?;
    let base = psb::split(fb, v)?;
    cx.remember_slot(fb, lo, base.lo);
    cx.remember_slot(fb, hi, base.hi);
    Ok(base)
}

/// The start of the 2³² bytes a pointer into plan slot `slot` whose offset range the analysis
/// does not bound is taken to lie in. 0 when the slot's window lies in the binding's first 2³²
/// bytes (`Whole`, or `Bounded` within them): that span holds every pointer an access of the
/// window reaches and every pointer an MSL function can form from the argument (C++ pointer
/// arithmetic stays within `[b, b + size]`, and a descriptor slot's bound range is at most
/// `maxStorageBufferRange`). Else the window's start (every pointer an access of the window
/// reaches).
fn window_start(cx: &mut EmitCx<'_>, slot: usize) -> BResult<(SlotRef, i64)> {
    let Some(choice) = cx.plan.slots.get(slot).copied().flatten() else {
        return Err(cx.fail("a pointer address names an unplanned slot"));
    };
    let start = match choice.window {
        Window::Bounded { start, len }
            if start < 0 || i128::from(start) + i128::from(len) > SPAN =>
        {
            start
        }
        Window::Bounded { .. } | Window::Whole => 0,
    };
    Ok((choice.slot, start))
}

/// The Metal address of `a` (a `u64`) in the open block.
fn emit_address(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, a: &Addr) -> BResult<SValue> {
    match a {
        Addr::Null => k64(fb, 0),
        // A wide pointer is the address it holds.
        Addr::Wide(p) => cx.operand(fb, *p),
        Addr::Static(s) => {
            let fat = cx.operand(fb, s.ptr)?;
            let root = fat_part(fb, fat, 0)?;
            let m = fat_part(fb, fat, 1)?;
            let mut acc = if s.null {
                Some(psb::displacement(fb, m, s.start.unwrap_or(0))?)
            } else {
                None
            };
            for &(slot, r) in &s.targets {
                let (slot, window) = window_start(cx, slot)?;
                let base = slot_address(cx, fb, slot)?;
                let d = psb::displacement(fb, m, s.start.unwrap_or(window))?;
                let here = fb.binary(BinOp::IAdd, base, d)?;
                acc = Some(match acc {
                    None => here,
                    Some(prev) => {
                        let rk = k32(fb, r)?;
                        let is = fb.binary(BinOp::IEqual, root, rk)?;
                        fb.select(is, here, prev)?
                    }
                });
            }
            match acc {
                Some(x) => Ok(x),
                None => Err(cx.fail("a static address with no candidate")),
            }
        }
    }
}

/// The SPIR-V comparison of `pred` on scalars.
pub(super) fn predicate_op(pred: IntPredicate) -> BinOp {
    match pred {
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
    }
}

fn offset_value(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, o: Offset) -> BResult<SValue> {
    match o {
        Offset::Fat(v) => {
            let p = cx.operand(fb, v)?;
            fat_part(fb, p, 1)
        }
        Offset::Local(p) => blob::ptr_value(cx, fb, p),
    }
}

/// Address `x` (a `u64`) truncated to `i<bits>`, held as its value family holds it: an `i1` as a
/// `bool` (the low bit), up to 32 bits zero-extended in a `u32`, a wider integer masked in a `u64`.
fn truncated(fb: &mut FunctionBuilder<'_>, x: SValue, bits: u8) -> BResult<SValue> {
    if bits > 32 {
        if bits == 64 {
            return Ok(x);
        }
        let m = k64(fb, (1u64 << bits) - 1)?;
        return fb.binary(BinOp::BitwiseAnd, x, m);
    }
    let u32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    let low = fb.convert(ConvOp::UConvert, x, u32_)?;
    match bits {
        1 => {
            let one = k32(fb, 1)?;
            let b = fb.binary(BinOp::BitwiseAnd, low, one)?;
            let z = k32(fb, 0)?;
            fb.binary(BinOp::INotEqual, b, z)
        }
        32 => Ok(low),
        _ => {
            let m = k32(fb, (1u32 << bits) - 1)?;
            fb.binary(BinOp::BitwiseAnd, low, m)
        }
    }
}

/// Emit pointer-value strategy `s`, defining value `vid`.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    s: &PointerValue,
) -> BResult<()> {
    let r = match s {
        PointerValue::CompareOffsets {
            pred,
            a,
            b,
            start,
            slot,
        } => {
            let mut x = offset_value(cx, fb, *a)?;
            let mut y = offset_value(cx, fb, *b)?;
            if !matches!(pred, IntPredicate::Eq | IntPredicate::Ne) {
                let start = match (start, slot) {
                    (Some(s), _) => *s,
                    (None, Some(slot)) => window_start(cx, *slot)?.1,
                    (None, None) => 0,
                };
                if start as u32 != 0 {
                    let k = k32(fb, start as u32)?;
                    x = fb.binary(BinOp::ISub, x, k)?;
                    y = fb.binary(BinOp::ISub, y, k)?;
                }
            }
            fb.binary(predicate_op(*pred), x, y)?
        }
        PointerValue::CompareAddresses { pred, a, b } => {
            let x = emit_address(cx, fb, a)?;
            let y = emit_address(cx, fb, b)?;
            fb.binary(predicate_op(*pred), x, y)?
        }
        PointerValue::ToInt { of, bits } => {
            let a = emit_address(cx, fb, of)?;
            truncated(fb, a, *bits)?
        }
        PointerValue::StorePointer { to, value } => {
            let v = emit_address(cx, fb, value)?;
            match &**to {
                Source::Static(to) => {
                    let p = cx.operand(fb, to.ptr)?;
                    let m = fat_part(fb, p, 1)?;
                    super::emit::access_at(cx, fb, to, p, m, Some(v))?;
                }
                to => dynamic::emit_store_word(cx, fb, to, v)?,
            }
            return Ok(());
        }
    };
    cx.define(vid, r);
    Ok(())
}

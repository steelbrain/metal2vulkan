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
//!   one such span, else the bound address or [`NEAREST`], as below). The blob and a typed
//!   constant have no Metal address the function can read, so a signed order on them, and any
//!   compare between them and a buffer's pointer, stays refused.
//! - A pointer into the constant blob or a typed constant is above null, and never one into another
//!   of them, before or behind which it lies in one order of them all; so either compare is a
//!   constant ([`PointerValue::CompareKnown`]).
//! - Every other compare of static fat pointers, wide pointers, and null compares addresses. A
//!   static fat pointer's address is its candidate slot's `SlotGuestBase` (the bound buffer's
//!   `gpu_address + offset`; 0 when the slot is unbound, which is what Metal passes for a `nil`
//!   buffer) plus the 64-bit displacement its `u32` offset stands for, and through the null root
//!   that displacement alone. The displacement is the unique value congruent to the offset in the
//!   2³² bytes from a start ([`displaced_from`]): the pointer's proven offset range's when that
//!   range fits them, the bound address where the pointer is proven not to lie before it
//!   ([`at_or_after`]), else [`NEAREST`] bytes from it, a span that holds every byte of the buffer,
//!   before the address and after it. A slot whose address only a compare observes
//!   is a `Whole` window. A wide pointer's address is the `u64` it holds. Every address is a
//!   `u64`, and `SlotGuestBase` is placed as a `uvec2` (the same eight bytes).
//!
//! **Stored and converted pointers** ([`PointerValue::ToInt`], [`PointerValue::StorePointer`]).
//! An escaping slot root stays static (`memory::plan`), so `ptrtoint` of a static fat pointer is
//! its Metal address as above, a wide pointer's the address it holds and null's 0, truncated to the
//! integer's width (a `bool` its low bit), and a stored one is that address as an 8-byte leaf
//! (stored pointers are guest addresses) through its destination (`dynamic::source`): a static-root
//! pointer, a wide pointer (a pointer loaded from memory or made from an integer, at the address it
//! holds), or a pointer cell in an arena (an open cell, whose bytes are read at an offset only the
//! run knows). A pointer into the constant blob or a typed constant has no Metal address and is
//! refused.
//!
//! **Handles of the other families.** A command buffer, pipeline state, acceleration structure, or
//! function table loaded from an argument buffer, or any access-family instruction on one, is
//! refused as its family is when it is a parameter (`lower::select::param_family`):
//! `ArgumentBufferObjects`, `RayTracing`, or `DynamicCall`, all `NotImplemented`.

use std::borrow::Cow;

use crate::air::ir::{
    AddrSpace, Align, BinOp as AirBin, CastOp, Inst, InstId, InstKind, IntPredicate, Type, Value,
    ValueId,
};
use crate::budget::Meter;
use crate::error::{AccessCause, Error, Feature, Unsupported};
use crate::lower::emit::{EmitCx, SlotMemo};
use crate::lower::select::SelectCx;
use crate::memory::handles::null_or_undef;
use crate::memory::provenance::{gep_displacement, HandleClass, OffsetRange, Repr, Root};
use crate::pipeline::sym::{PushField, SlotRef};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, Value as SValue};
use crate::spirv::ir::{BinOp, Constant, ConvOp, Type as SType};

use super::dynamic::Source;
use super::emit::{blob_side, fat_part, side};
use super::local::{self, Home, LocalPtr};
use super::{blob, buffer_roots, dynamic, operand, psb, refuse, statics, AccessPlan, PtrSide};

/// Bytes a `u32` offset tells apart.
const SPAN: i128 = 1 << 32;

/// The start of the 2³² bytes around a bound address that every pointer into its buffer lies in.
/// No buffer is longer than 2³¹ bytes (`metal2vulkan_runtime::MAX_BUFFER_LENGTH`) and each is bound
/// at one of its bytes, so its first byte lies less than 2³¹ bytes before the address, and the
/// address one past its last, which a program may form and compare, at most 2³¹ after it.
const NEAREST: i64 = 1 - (1 << 31);

/// The most pointers [`at_or_after`] follows from one pointer.
const POINTERS: usize = 64;

/// The deepest operand [`significant`] reads.
const OPERANDS: u32 = 6;

/// Where a pointer's Metal address comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Addr {
    /// The null pointer constant (`null`, `undef`, or `poison`): address 0.
    Null,
    /// A static-root fat pointer.
    Static(StaticAddr),
    /// A wide pointer: the address it holds.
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
    /// The start of the 2³² bytes the displacement lies in ([`displaced_from`]).
    pub start: i64,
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
    /// `icmp` of two pointers into one object, by their offsets (from `start` for an unsigned
    /// order).
    CompareOffsets {
        pred: IntPredicate,
        a: Offset,
        b: Offset,
        start: i64,
    },
    /// `icmp` of Metal addresses.
    CompareAddresses {
        pred: IntPredicate,
        a: Addr,
        b: Addr,
    },
    /// `icmp` of a pointer into a program-scope constant with null, whose address is below every
    /// object's, or with one into another constant.
    CompareKnown { result: bool },
    /// `ptrtoint` of a buffer pointer to `i<bits>` (at most 64): its address, truncated.
    ToInt { of: Addr, bits: u8 },
    /// A buffer pointer stored as its 8-byte Metal address through a static-root pointer, a wide
    /// pointer, or an arena's pointer cell.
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
            PointerValue::CompareKnown { .. } => "access.pointer.compare_known".into(),
            PointerValue::ToInt { .. } => "access.pointer.ptrtoint".into(),
            PointerValue::StorePointer { to, .. } => {
                to.qualify("access.pointer.store_pointer", slots)
            }
        }
    }

    /// An upper estimate of the SPIR-V words one use emits.
    pub fn words(&self) -> u32 {
        match self {
            PointerValue::CompareOffsets { .. } => 24,
            PointerValue::CompareAddresses { a, b, .. } => {
                a.words().saturating_add(b.words()).saturating_add(8)
            }
            PointerValue::CompareKnown { .. } => 2,
            PointerValue::ToInt { of, .. } => of.words().saturating_add(16),
            PointerValue::StorePointer { to, value } => {
                to.words().saturating_add(value.words()).saturating_add(8)
            }
        }
    }
}

/// Whether `v` is a device or constant pointer constant that is the null root: `null`, `undef`,
/// or `poison`. A threadgroup or private null is not: the arena families hold those pointers as
/// offsets, whose null is a 0 of their own (`local::arena_null`).
pub(super) fn null_constant(cx: &SelectCx<'_>, v: Value) -> bool {
    null_or_undef(cx.entry, v) && buffer_space(cx, v)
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
        cx.plan.strategy(src).and_then(|s| s.access()),
        Some(super::AccessStrategy::Pointer(super::PtrOp::NullLoad))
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

/// The start of the 2³² bytes the displacement of buffer pointer `v` from its slot's bound address
/// lies in: its proven offset range's where that fits them, else the bound address where `v` is
/// proven not to lie before it, else [`NEAREST`].
pub(super) fn displaced_from(cx: &SelectCx<'_>, v: Value, m: &mut Meter) -> Result<i64, Error> {
    if let Some(start) = range_start(cx, v) {
        return Ok(start);
    }
    Ok(match at_or_after(cx, v, m)? {
        true => 0,
        false => NEAREST,
    })
}

/// Whether buffer pointer `v` is proven to lie at or after the address its slot is bound at: every
/// pointer it is made from does, and every displacement added on the way is a sum of constants and
/// indices none of whose sums is negative. A pointer a loop steps forward is proven so too: each of
/// its steps is, where the pointer before it was. At most [`POINTERS`] pointers are followed.
fn at_or_after(cx: &SelectCx<'_>, v: Value, m: &mut Meter) -> Result<bool, Error> {
    let mut reached = vec![v];
    let mut next = 0;
    while let Some(&p) = reached.get(next) {
        next += 1;
        m.tick(1)?;
        match cx.memory.offset(p) {
            Some(OffsetRange::Span { lo, .. }) if lo >= 0 => continue,
            Some(OffsetRange::Top) => {}
            _ => return Ok(false),
        }
        let Value::Inst(id) = p else {
            return Ok(false);
        };
        let mut from = |p: Value| {
            if reached.len() <= POINTERS && !reached.contains(&p) {
                reached.push(p);
            }
        };
        match cx.body.insts.get(id).map(|i| &i.kind) {
            Some(InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            }) => {
                let layouts = &cx.memory.layouts;
                let (konst, _) = gep_displacement(cx.entry, layouts, *src_ty, indices)?;
                if konst.is_none_or(|k| k < 0) {
                    return Ok(false);
                }
                for &i in indices {
                    m.tick(1)?;
                    if cx.entry.module.signed_int(i).is_none() && !not_negative(cx, i, OPERANDS) {
                        return Ok(false);
                    }
                }
                from(*base);
            }
            Some(InstKind::Cast {
                op: CastOp::Bitcast,
                v,
            })
            | Some(InstKind::Freeze(v)) => from(*v),
            Some(InstKind::Select { t, f, .. }) => {
                from(*t);
                from(*f);
            }
            Some(InstKind::Phi { incoming, .. }) => incoming.iter().for_each(|(v, _)| from(*v)),
            _ => return Ok(false),
        }
        if reached.len() > POINTERS {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether integer `v` is proven, within `depth` operands of it, not negative, read as signed: its
/// top bit is clear.
fn not_negative(cx: &SelectCx<'_>, v: Value, depth: u32) -> bool {
    match (significant(cx, v, depth), width(cx, v)) {
        (Some(bits), Some(width)) => bits < width,
        _ => false,
    }
}

/// The width of integer `v`; `None` for a value of another type.
fn width(cx: &SelectCx<'_>, v: Value) -> Option<u32> {
    match cx.value_ty(v).and_then(|t| cx.entry.module.types().get(t)) {
        Some(Type::Int(bits)) => Some(u32::from(*bits)),
        _ => None,
    }
}

/// A number of low bits that hold integer `v`, read as unsigned: its width where nothing smaller is
/// proven within `depth` operands of it; `None` for a value of another type.
fn significant(cx: &SelectCx<'_>, v: Value, depth: u32) -> Option<u32> {
    let width = width(cx, v)?;
    if let Some(k) = cx.entry.module.signed_int(v) {
        return Some(match u64::try_from(k) {
            Ok(k) => u64::BITS - k.leading_zeros(),
            Err(_) => width,
        });
    }
    let (Value::Inst(id), Some(depth)) = (v, depth.checked_sub(1)) else {
        return Some(width);
    };
    let of = |v: Value| significant(cx, v, depth);
    let bits = match cx.body.insts.get(id).map(|i| &i.kind) {
        Some(InstKind::Cast {
            op: CastOp::ZExt | CastOp::Trunc,
            v,
        })
        | Some(InstKind::Freeze(v)) => of(*v)?,
        Some(InstKind::Cast {
            op: CastOp::SExt,
            v,
        }) if not_negative(cx, *v, depth) => of(*v)?,
        Some(InstKind::Select { t, f, .. }) => of(*t)?.max(of(*f)?),
        Some(InstKind::BinOp { op, a, b, .. }) => match op {
            AirBin::And | AirBin::URem => of(*a)?.min(of(*b)?),
            AirBin::Or | AirBin::Xor => of(*a)?.max(of(*b)?),
            AirBin::Add => of(*a)?.max(of(*b)?) + 1,
            AirBin::Mul => of(*a)? + of(*b)?,
            AirBin::UDiv => of(*a)?,
            AirBin::Shl | AirBin::LShr => {
                let by = cx
                    .entry
                    .module
                    .signed_int(*b)
                    .and_then(|k| u32::try_from(k).ok());
                match (by.filter(|&k| k < width), op) {
                    (Some(k), AirBin::Shl) => of(*a)? + k,
                    (Some(k), _) => of(*a)?.saturating_sub(k),
                    (None, _) => width,
                }
            }
            _ => width,
        },
        _ => width,
    };
    Some(bits.min(width))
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

/// The Metal address of buffer pointer `v` as an operand reads it, planned: an encoded command's
/// (`icb`). A pointer into the constant blob or a typed constant has none and is refused.
pub(super) fn metal_address(cx: &mut SelectCx<'_>, v: Value, m: &mut Meter) -> Result<Addr, Error> {
    let k = kind(cx, v)?;
    address(cx, v, &k, m)
}

/// The Metal address of buffer pointer `v` where it is one that memory held or an integer made (a
/// wide pointer), or null: the eight bytes themselves. `None` for any other pointer.
pub(super) fn loaded_address(cx: &mut SelectCx<'_>, v: Value) -> Result<Option<Addr>, Error> {
    Ok(match kind(cx, v) {
        Ok(Kind::Null) => Some(Addr::Null),
        Ok(Kind::Wide) => Some(Addr::Wide(dynamic::plan_entry(cx, v)?)),
        _ => None,
    })
}

/// Read memory-plan slot `slot`'s Metal address: its guest base becomes a push field, and a slot
/// whose address only such a read observes gets a window (`access::finish_slots`).
pub(super) fn observe(cx: &mut SelectCx<'_>, slot: usize) -> Result<(), Error> {
    let named = cx
        .memory
        .slots
        .get(slot)
        .ok_or_else(|| cx.invariant("a pointer's address names a missing slot"))?
        .slot;
    cx.push.insert(PushField::SlotGuestBase(named));
    cx.families.access.observed.insert(slot);
    Ok(())
}

/// The address of pointer `v` of kind `k`, its slots observed ([`observe`]).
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
                observe(cx, t.slot)?;
                out.push((t.slot, t.root));
            }
            Ok(Addr::Static(StaticAddr {
                ptr: operand(cx, v)?,
                targets: out,
                null,
                start: displaced_from(cx, v, m)?,
            }))
        }
        Kind::Blob | Kind::Constant(_) => Err(refuse(AccessCause::ConstantAddress)),
    }
}

/// Select `icmp pred a, b` of device or constant pointers, or `None` for one of thread or
/// threadgroup pointers, which the arena family selects.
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
        (Kind::Blob, Kind::Blob) if unsigned_or_equality(pred) => PointerValue::CompareOffsets {
            pred,
            a: Offset::Local(blob::blob_ptr(cx, a)?),
            b: Offset::Local(blob::blob_ptr(cx, b)?),
            start: 0,
        },
        (Kind::Constant(i), Kind::Constant(j)) if i == j && unsigned_or_equality(pred) => {
            let home = Home::Constant(*i);
            PointerValue::CompareOffsets {
                pred,
                a: Offset::Local(local::local_ptr(cx, a, home)?),
                b: Offset::Local(local::local_ptr(cx, b, home)?),
                start: 0,
            }
        }
        (Kind::Fat, Kind::Fat)
            if unsigned_or_equality(pred)
                && single_slot(cx, a)?.is_some()
                && single_slot(cx, a)? == single_slot(cx, b)? =>
        {
            let start = match common_start(cx, a, b) {
                Some(start) => start,
                // An equality is of the offsets alone.
                None if matches!(pred, IntPredicate::Eq | IntPredicate::Ne) => 0,
                None if at_or_after(cx, a, m)? && at_or_after(cx, b, m)? => 0,
                None => NEAREST,
            };
            PointerValue::CompareOffsets {
                pred,
                a: Offset::Fat(operand(cx, a)?),
                b: Offset::Fat(operand(cx, b)?),
                start,
            }
        }
        (Kind::Null | Kind::Fat | Kind::Wide, Kind::Null | Kind::Fat | Kind::Wide) => {
            PointerValue::CompareAddresses {
                pred,
                a: address(cx, a, &ka, m)?,
                b: address(cx, b, &kb, m)?,
            }
        }
        (Kind::Constant(_) | Kind::Blob, Kind::Null) if in_an_object(cx, a) => {
            PointerValue::CompareKnown {
                result: match pred {
                    IntPredicate::Eq | IntPredicate::Ult | IntPredicate::Ule => false,
                    IntPredicate::Ne | IntPredicate::Ugt | IntPredicate::Uge => true,
                    _ => return Err(refuse(AccessCause::PointerCompare)),
                },
            }
        }
        (Kind::Null, Kind::Constant(_) | Kind::Blob) if in_an_object(cx, b) => {
            PointerValue::CompareKnown {
                result: match pred {
                    IntPredicate::Eq | IntPredicate::Ugt | IntPredicate::Uge => false,
                    IntPredicate::Ne | IntPredicate::Ult | IntPredicate::Ule => true,
                    _ => return Err(refuse(AccessCause::PointerCompare)),
                },
            }
        }
        // Two of the program's constants that are not data of one block are never one address, and
        // Metal does not say which comes first: here the constants held by themselves do, in their
        // own order, and the data behind them.
        (Kind::Constant(_) | Kind::Blob, Kind::Constant(_) | Kind::Blob)
            if unsigned_or_equality(pred) && in_an_object(cx, a) && in_an_object(cx, b) =>
        {
            let place = |k: &Kind| match k {
                Kind::Constant(i) => Some(*i),
                _ => None,
            };
            let first = place(&ka).is_some_and(|i| place(&kb).is_none_or(|j| i < j));
            PointerValue::CompareKnown {
                result: match pred {
                    IntPredicate::Eq => false,
                    IntPredicate::Ne => true,
                    IntPredicate::Ult | IntPredicate::Ule => first,
                    _ => !first,
                },
            }
        }
        _ => return Err(refuse(AccessCause::PointerCompare)),
    }))
}

/// Whether every root of `v` is an object, so that `v` is never null.
fn in_an_object(cx: &SelectCx<'_>, v: Value) -> bool {
    cx.memory
        .roots_of(v)
        .is_some_and(|roots| !(roots.iter()).any(|root| matches!(root, Root::Dynamic | Root::Null)))
}

/// A store of buffer pointer `val` through `ptr`: a leaf store of its address where
/// `dynamic::source` finds the destination.
fn store_pointer(
    cx: &mut SelectCx<'_>,
    val: Value,
    ptr: Value,
    align: Option<Align>,
    m: &mut Meter,
) -> Result<PointerValue, Error> {
    let k = kind(cx, val)?;
    let ty = cx
        .value_ty(val)
        .ok_or_else(|| cx.invariant("a stored pointer without a type"))?;
    let leaf = dynamic::pointer_leaf(cx, ty, align)?;
    let to = dynamic::source(cx, ptr, leaf, (true, false), m)?;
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
        } if buffer_space(cx, *v) => {
            let k = kind(cx, *v)?;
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
        } if buffer_space(cx, *val) => store_pointer(cx, *val, *ptr, *align, m).map(Some),
        _ => Ok(None),
    }
}

// ---- Emission ----

/// The null pointer in representation `ty` (a narrow or wide fat pointer, or a device address),
/// or `None` for another representation.
pub fn null_value(fb: &mut FunctionBuilder<'_>, ty: &DemoteTy) -> BResult<Option<SValue>> {
    if *ty == DemoteTy::Address {
        return fb.u64_value(0).map(Some);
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
    let zero = fb.module().scalar_const(elem, 0)?;
    let c = fb.module().constant(Constant::Composite {
        ty: vec,
        parts: vec![zero; len as usize].into(),
    })?;
    Ok(Some(fb.module().const_value(c)?))
}

/// Whether AIR value `v` is a device or constant pointer constant that is the null root (the
/// emitter's view of [`null_constant`]).
fn null_source(cx: &EmitCx<'_>, v: ValueId) -> bool {
    use crate::air::ir::AddrSpace;
    cx.plan.values.value(v).is_some_and(|v| {
        null_or_undef(cx.entry, v)
            && matches!(
                pointer_space(cx, v),
                Some(AddrSpace::Device | AddrSpace::Constant)
            )
    })
}

/// The address space of pointer value `v`, `None` for a value that is no pointer.
fn pointer_space(cx: &EmitCx<'_>, v: Value) -> Option<crate::air::ir::AddrSpace> {
    let module = &cx.entry.module;
    module
        .value_ty(cx.entry.func, v)
        .and_then(|t| module.types().ptr_space(t))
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

/// The value phi `phi`'s copy on an incoming edge stores for incoming value `src`: a planned
/// constant (including threadgroup offsets), a null in the phi's representation, or `src`'s value;
/// a place in the constant blob as the fat pointer `(BLOB_ROOT, offset)` where the phi is one.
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
    let ty = phi_ty(cx, phi);
    if let Some(offset) = arena_constant(cx, src) {
        if let Some(d @ (DemoteTy::ArenaOffset | DemoteTy::FatPtr)) = &ty {
            return place(cx, fb, d, offset);
        }
    }
    if null_source(cx, src) || null_load_source(cx, src) {
        if let Some(ty) = &ty {
            if let Some(x) = null_value(fb, ty)? {
                return Ok(x);
            }
        }
    }
    let x = cx.operand(fb, src)?;
    // A blob pointer, its offset, where the phi is a fat pointer: placed under `BLOB_ROOT`.
    let word = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    if ty == Some(DemoteTy::FatPtr) && fb.value_ty(x)? == word {
        return blob_side(fb, x);
    }
    Ok(x)
}

/// The pointer at offset `at` of the constant blob, an arena or a typed object, in representation
/// `d`: that offset, or the fat pointer `(BLOB_ROOT, at)` for a place in the blob.
pub(crate) fn place(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    d: &DemoteTy,
    at: u32,
) -> BResult<SValue> {
    match d {
        DemoteTy::ArenaOffset => fb.u32_value(at),
        DemoteTy::FatPtr => side(cx, fb, PtrSide::Blob(LocalPtr::Offset(at))),
        _ => Err(cx.fail("a global's address in a representation that holds none")),
    }
}

/// The lowered type of phi `phi`.
pub(super) fn phi_ty(cx: &EmitCx<'_>, phi: ValueId) -> Option<DemoteTy> {
    cx.plan
        .phis
        .binary_search_by_key(&phi, |(v, _)| *v)
        .ok()
        .and_then(|i| cx.plan.phis.get(i))
        .map(|(_, t)| t.clone())
}

/// A threadgroup global's planned pointer value, or a thread, threadgroup or imageblock null's 0
/// (`access::local::lowered_pointer`).
fn arena_constant(cx: &EmitCx<'_>, v: ValueId) -> Option<u32> {
    let v @ Value::Const(c) = cx.plan.values.value(v)? else {
        return None;
    };
    if null_or_undef(cx.entry, v)
        && matches!(
            pointer_space(cx, v),
            Some(AddrSpace::Thread | AddrSpace::Threadgroup | AddrSpace::ThreadgroupImageblock)
        )
    {
        return Some(0);
    }
    cx.plan.families.access.local.phi_offsets.get(&c).copied()
}

/// Buffer slot `slot`'s Metal address, the bound buffer's `gpuAddress` plus the bind offset, as a
/// `u64`: its `SlotGuestBase` word, the address less
/// [`SLOT_ADDRESS_BIAS`](super::SLOT_ADDRESS_BIAS) as the runtime pushes it, plus that bias, added
/// to the low word with the carry into the high word (`psb::add_slot_offset`). Made once, before the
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
    let base = direct_base(cx, fb, slot)?;
    let bias = fb.u32_value(super::SLOT_ADDRESS_BIAS as u32)?;
    let address = psb::add_slot_offset(fb, base, bias)?;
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
/// low and high words: its `SlotGuestBase` word. The base an access reached
/// from the slot's own address adds its biased offset to (`psb::prepare_direct`), made once,
/// before the body ([`make_ahead`]), so each access adds its offset to the low word and the carry
/// to the high word, and no more.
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
    let v = cx.push_field(fb, PushField::SlotGuestBase(slot))?;
    let base = psb::split(fb, v)?;
    cx.remember_slot(fb, lo, base.lo);
    cx.remember_slot(fb, hi, base.hi);
    Ok(base)
}

/// The Metal address of `a` (a `u64`) in the open block.
pub(super) fn emit_address(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    a: &Addr,
) -> BResult<SValue> {
    match a {
        Addr::Null => fb.u64_value(0),
        // A wide pointer is the address it holds.
        Addr::Wide(p) => cx.operand(fb, *p),
        Addr::Static(s) => {
            let fat = cx.operand(fb, s.ptr)?;
            static_address(cx, fb, fat, (s.targets.iter().copied(), s.null), s.start)
        }
    }
}

/// The Metal address (a `u64`) of static-root fat pointer `fat`, whose candidates are `targets`
/// (memory-plan slot, root number) and, where `null`, the null root: the slot's address its root
/// names plus the displacement its `u32` offset stands for in the 2³² bytes from `start`
/// ([`displaced_from`]).
/// The pointer need not lie in its slot's window: a stored, compared or encoded pointer is not an
/// access.
pub(super) fn static_address(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    fat: SValue,
    (targets, null): (impl Iterator<Item = (usize, u32)>, bool),
    start: i64,
) -> BResult<SValue> {
    let root = fat_part(fb, fat, 0)?;
    let m = fat_part(fb, fat, 1)?;
    let mut acc = if null {
        Some(psb::displacement(fb, m, start)?)
    } else {
        None
    };
    for (slot, r) in targets {
        let Some(choice) = cx.plan.slots.get(slot).copied().flatten() else {
            return Err(cx.fail("a pointer address names an unplanned slot"));
        };
        let base = slot_address(cx, fb, choice.slot)?;
        let d = psb::displacement(fb, m, start)?;
        let here = fb.binary(BinOp::IAdd, base, d)?;
        acc = Some(match acc {
            None => here,
            Some(prev) => {
                let rk = fb.u32_value(r)?;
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
        Offset::Local(p) => local::ptr_value(cx, fb, p),
    }
}

/// Address `x` (a `u64`) truncated to `i<bits>`, held as its value family holds it: an `i1` as a
/// `bool` (the low bit), up to 32 bits zero-extended in a `u32`, a wider integer masked in a `u64`.
pub(super) fn truncated(fb: &mut FunctionBuilder<'_>, x: SValue, bits: u8) -> BResult<SValue> {
    if bits > 32 {
        if bits == 64 {
            return Ok(x);
        }
        let m = fb.u64_value((1u64 << bits) - 1)?;
        return fb.binary(BinOp::BitwiseAnd, x, m);
    }
    let u32_ = fb.uint_ty(32)?;
    let low = fb.convert(ConvOp::UConvert, x, u32_)?;
    match bits {
        1 => {
            let one = fb.u32_value(1)?;
            let b = fb.binary(BinOp::BitwiseAnd, low, one)?;
            let z = fb.u32_value(0)?;
            fb.binary(BinOp::INotEqual, b, z)
        }
        32 => Ok(low),
        _ => {
            let m = fb.u32_value((1u32 << bits) - 1)?;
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
        PointerValue::CompareOffsets { pred, a, b, start } => {
            let mut x = offset_value(cx, fb, *a)?;
            let mut y = offset_value(cx, fb, *b)?;
            if !matches!(pred, IntPredicate::Eq | IntPredicate::Ne) && *start as u32 != 0 {
                let k = fb.u32_value(*start as u32)?;
                x = fb.binary(BinOp::ISub, x, k)?;
                y = fb.binary(BinOp::ISub, y, k)?;
            }
            fb.binary(predicate_op(*pred), x, y)?
        }
        PointerValue::CompareAddresses { pred, a, b } => {
            let x = emit_address(cx, fb, a)?;
            let y = emit_address(cx, fb, b)?;
            fb.binary(predicate_op(*pred), x, y)?
        }
        PointerValue::CompareKnown { result } => {
            let ty = fb.module().ty(SType::Bool)?;
            fb.scalar_value(ty, u64::from(*result))?
        }
        PointerValue::ToInt { of, bits } => {
            let a = emit_address(cx, fb, of)?;
            truncated(fb, a, *bits)?
        }
        PointerValue::StorePointer { to, value } => {
            let v = emit_address(cx, fb, value)?;
            dynamic::emit_source(cx, fb, to, Some(v))?;
            return Ok(());
        }
    };
    cx.define(vid, r);
    Ok(())
}

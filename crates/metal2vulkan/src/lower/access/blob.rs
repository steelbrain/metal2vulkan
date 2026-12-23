//! Pointers into the pipeline constant blob and loads through them.
//!
//! A buffer pointer whose every root is a constant global placed in the blob
//! (`ConstGlobalForm::Blob`, `memory::plan`) is the `u32` byte offset from the blob's start
//! (`DemoteTy::ArenaOffset`): a global's address is its blob offset, a GEP adds its datalayout
//! offsets with the buffer family's index rule (`access::gep_offset`), and `bitcast`,
//! `addrspacecast`, `freeze`, and `select` copy or select the offset. Several blob globals in one
//! root set share the representation, since their offsets are all blob offsets. A load is a
//! word-composed leaf from the blob's words (`memory::blob`), the module's or the pipeline's at
//! their pushed address, checked against their length on every load.
//!
//! The blob is constant: a store through a blob pointer is refused. A pointer that is either into
//! the blob or into a parameter slot is a static fat pointer, which names the blob
//! `access::BLOB_ROOT`; one that is either into the blob or an address loaded from memory is a wide
//! pointer, and the blob the pipeline's, whose bytes have an address (`access::dynamic`).

use crate::air::ir::{CastOp, Const, ConstId, Inst, InstId, InstKind, Value, ValueId};
use crate::error::{AccessCause, Error};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::blob::{BlobPlace, BlobWords};
use crate::memory::contain;
use crate::memory::leaf::{self, Leaf, WordMem};
use crate::memory::plan::{ConstGlobalForm, MemoryPlan};
use crate::memory::provenance::Repr;
use crate::pipeline::sym::PushField;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, Value as SValue};
use crate::spirv::ir::BinOp;

use super::emit::index_u32;
use super::local::LocalPtr;
use super::{is_ptr_ty, operand, refuse, GepTerms};

/// A leaf load from the blob, checked in the shader against the blob's length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobLoad {
    pub ptr: LocalPtr,
    pub leaf: Leaf,
}

/// The blob strategies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlobStrategy {
    /// `getelementptr` on a blob offset: `base + konst + Σ index · stride` (wrapping `u32`).
    Gep {
        base: LocalPtr,
        konst: u32,
        terms: GepTerms,
    },
    /// `bitcast`, `addrspacecast`, or `freeze` of a blob pointer.
    Copy {
        of: LocalPtr,
    },
    /// `select c, t, f` of two blob pointers, each a value or a constant's blob offset
    /// ([`blob_ptr`]).
    Select {
        c: ValueId,
        t: LocalPtr,
        f: LocalPtr,
    },
    Load(BlobLoad),
}

impl BlobStrategy {
    /// The census name (`access.blob.<op>`).
    pub fn name(&self) -> &'static str {
        match self {
            BlobStrategy::Gep { .. } => "access.blob.gep",
            BlobStrategy::Copy { .. } => "access.blob.pointer_copy",
            BlobStrategy::Select { .. } => "access.blob.pointer_select",
            BlobStrategy::Load(_) => "access.blob.load.checked",
        }
    }

    /// An upper estimate of the SPIR-V words one use emits.
    pub fn words(&self) -> u32 {
        match self {
            BlobStrategy::Gep { terms, .. } => {
                12u32.saturating_add(16u32.saturating_mul(terms.len() as u32))
            }
            BlobStrategy::Copy { .. } => 4,
            BlobStrategy::Select { .. } => 6,
            BlobStrategy::Load(l) => l.leaf.cost().saturating_add(64).saturating_add(16),
        }
    }
}

/// The blob offset of constant global `g`, when it is in the blob.
pub(super) fn global_offset(mp: &MemoryPlan, g: crate::air::ir::GlobalId) -> Option<u64> {
    mp.const_global(g).and_then(|c| match c.form {
        ConstGlobalForm::Blob { offset } => Some(offset),
        ConstGlobalForm::Private => None,
    })
}

/// Whether pointer `v` points into the blob: every root is a blob-form constant global (its set's
/// facts, read once for the function).
pub fn is_blob(cx: &SelectCx<'_>, v: Value) -> Result<bool, Error> {
    let Some(Repr::BufPtr { roots, wide: false }) = cx.memory.repr(v) else {
        return Ok(false);
    };
    cx.root_sets
        .get(roots)
        .map(|set| set.blob)
        .ok_or_else(|| cx.invariant("a buffer pointer's root set was not read"))
}

/// The lowered representation of blob pointer `v` (`DemoteTy::ArenaOffset`), `None` for any other
/// pointer. A phi's constant incoming pointer is its blob offset (`local::plan_phi_offset`).
pub fn lowered_pointer(cx: &SelectCx<'_>, v: Value) -> Result<Option<DemoteTy>, Error> {
    if !is_blob(cx, v)? {
        return Ok(None);
    }
    if super::phis::incoming(cx, v)?.is_some_and(|i| i.constant && !i.placed_only) {
        return Err(refuse(AccessCause::ConstantOperand));
    }
    Ok(Some(DemoteTy::ArenaOffset))
}

/// Record that the function reads the blob, its bytes shared with the memory plan's, and where the
/// pipeline holds it, that the function is pushed its address.
pub fn use_blob(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    if cx.families.access.blob.is_some() {
        return Ok(());
    }
    let Some(blob) = cx.memory.blob.clone() else {
        return Err(cx.invariant("a blob pointer without a blob"));
    };
    if blob.device {
        cx.push.insert(PushField::ConstantDataAddress);
    }
    cx.families.access.blob = Some(blob);
    Ok(())
}

/// The operand form of blob pointer `v`: a value, or a constant's blob offset: a blob global's
/// address is the global's offset, and a constant `getelementptr` or same-space cast of one adds
/// its exact displacement, modulo 2³² as a `getelementptr`'s constant (a load is contained
/// wherever it lands).
pub fn blob_ptr(cx: &SelectCx<'_>, v: Value) -> Result<LocalPtr, Error> {
    match v {
        Value::Const(c) => constant_offset(cx, c)
            .map(LocalPtr::Offset)
            .ok_or_else(|| refuse(AccessCause::ConstantOperand)),
        _ => Ok(LocalPtr::Value(operand(cx, v)?)),
    }
}

/// The blob offset constant pointer `c` names ([`blob_ptr`]); `None` for a constant that names no
/// place in the blob.
pub(super) fn constant_offset(cx: &SelectCx<'_>, c: ConstId) -> Option<u32> {
    // The truncation is the wrap.
    constant_place(cx, c).map(|at| at as u32)
}

/// Where constant pointer `c` points, in bytes from the blob's start: negative before it, as an
/// address made of it needs. `None` for a constant that names no place in the blob.
pub(super) fn constant_place(cx: &SelectCx<'_>, c: ConstId) -> Option<i64> {
    let g = super::local::addressed_global(cx, c)?;
    let off = i64::try_from(global_offset(cx.memory, g)?).ok()?;
    let displacement = match cx.entry.module.consts().get(c).map(|k| &k.value) {
        Some(Const::GlobalAddr(_)) => 0,
        _ => cx.memory.offset(Value::Const(c))?.exact()?,
    };
    Some(off.wrapping_add(displacement))
}

/// A leaf load of AIR type `ty` with alignment `align` through blob pointer `ptr`.
pub fn load(
    cx: &mut SelectCx<'_>,
    ptr: Value,
    ty: crate::air::ir::TypeId,
    align: Option<crate::air::ir::Align>,
) -> Result<BlobLoad, Error> {
    use_blob(cx)?;
    let align = align.map_or(1, |a| a.bytes());
    let proven = cx.memory.proven_align(cx.entry, ptr);
    let leaf = leaf::leaf_of(cx.entry, cx.profile, &cx.memory.layouts, ty, align, proven)?;
    Ok(BlobLoad {
        ptr: blob_ptr(cx, ptr)?,
        leaf,
    })
}

/// Select the blob strategy of `inst`, or `None` when it involves no blob pointer.
pub fn select(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
) -> Result<Option<BlobStrategy>, Error> {
    let here = Value::Inst(at);
    let blob = |cx: &SelectCx<'_>, v: Value| -> Result<(), Error> {
        if is_blob(cx, v)? {
            Ok(())
        } else {
            Err(refuse(AccessCause::PointerJoin))
        }
    };
    Ok(Some(match &inst.kind {
        InstKind::Gep {
            src_ty,
            base,
            indices,
            ..
        } => {
            if !is_blob(cx, here)? {
                return Ok(None);
            }
            blob(cx, *base)?;
            use_blob(cx)?;
            let base = blob_ptr(cx, *base)?;
            let (konst, terms) = super::gep_offset(cx, *src_ty, indices)?;
            BlobStrategy::Gep { base, konst, terms }
        }
        InstKind::Cast {
            op: CastOp::Bitcast | CastOp::AddrSpaceCast,
            v,
        }
        | InstKind::Freeze(v)
            if is_ptr_ty(cx, inst.ty) =>
        {
            if !is_blob(cx, here)? {
                return Ok(None);
            }
            blob(cx, *v)?;
            use_blob(cx)?;
            BlobStrategy::Copy {
                of: blob_ptr(cx, *v)?,
            }
        }
        InstKind::Select { c, t, f, .. } if is_ptr_ty(cx, inst.ty) => {
            if !is_blob(cx, here)? {
                return Ok(None);
            }
            blob(cx, *t)?;
            blob(cx, *f)?;
            use_blob(cx)?;
            BlobStrategy::Select {
                c: operand(cx, *c)?,
                t: blob_ptr(cx, *t)?,
                f: blob_ptr(cx, *f)?,
            }
        }
        InstKind::Load {
            ptr,
            align,
            volatile: false,
            atomic: None,
            ..
        } if !is_ptr_ty(cx, inst.ty) => {
            if !is_blob(cx, *ptr)? {
                return Ok(None);
            }
            BlobStrategy::Load(load(cx, *ptr, inst.ty, *align)?)
        }
        // The blob is constant: a store through it has no Metal meaning here.
        InstKind::Store { ptr, .. } => {
            return match is_blob(cx, *ptr)? {
                true => Err(refuse(AccessCause::ReadOnlyStore)),
                false => Ok(None),
            }
        }
        _ => return Ok(None),
    }))
}

/// The offset value of blob pointer operand `p`.
pub fn ptr_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    p: LocalPtr,
) -> BResult<SValue> {
    match p {
        LocalPtr::Value(v) => cx.operand(fb, v),
        LocalPtr::Offset(o) => fb.u32_value(o),
    }
}

/// The declared blob's words as the open function reaches them: where the pipeline holds them, at
/// the function's placed address of them.
pub(super) fn words_of(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<BlobWords> {
    let Some(mut words) = cx.decl.families.access.blob else {
        return Err(cx.fail("the constant blob is not declared"));
    };
    if let BlobPlace::Device(_) = words.place {
        words.place = BlobPlace::Device(Some(cx.constant_data(fb)?));
    }
    Ok(words)
}

/// Load `leaf` at blob byte offset `off`, contained.
pub fn load_at(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    leaf: &Leaf,
    off: SValue,
) -> BResult<SValue> {
    let words = words_of(cx, fb)?;
    load_decl(fb, words, leaf, off)
}

/// Load `leaf` at byte offset `off` of the declared blob `words`, contained.
pub fn load_decl(
    fb: &mut FunctionBuilder<'_>,
    mut words: BlobWords,
    leaf: &Leaf,
    off: SValue,
) -> BResult<SValue> {
    // The blob is read-only: its words are the same on every load, which stay plain.
    let size = fb.u32_value(words.words.saturating_mul(4))?;
    contained(fb, &mut words, leaf, off, size)
}

/// Load `leaf` at byte offset `off` of `mem`, whose bytes number `size`: the leaf, or zero where
/// it does not lie wholly inside.
fn contained(
    fb: &mut FunctionBuilder<'_>,
    mem: &mut dyn WordMem,
    leaf: &Leaf,
    off: SValue,
    size: SValue,
) -> BResult<SValue> {
    let inb = contain::in_bounds(fb, off, size, u64::from(leaf.bytes))?;
    let zero = fb.u32_value(0)?;
    let at = fb.select(inb, off, zero)?;
    let v = leaf::load(fb, mem, leaf, at)?;
    leaf::contained(fb, leaf, inb, v)
}

/// Emit blob strategy `s`, defining value `vid`.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    s: &BlobStrategy,
) -> BResult<()> {
    let r = match s {
        BlobStrategy::Gep { base, konst, terms } => {
            let mut off = ptr_value(cx, fb, *base)?;
            if *konst != 0 {
                let c = fb.u32_value(*konst)?;
                off = fb.binary(BinOp::IAdd, off, c)?;
            }
            for (v, stride, form) in terms {
                let x = cx.operand(fb, *v)?;
                let mut x = index_u32(fb, x, *form)?;
                if *stride != 1 {
                    let s = fb.u32_value(*stride)?;
                    x = fb.binary(BinOp::IMul, x, s)?;
                }
                off = fb.binary(BinOp::IAdd, off, x)?;
            }
            off
        }
        BlobStrategy::Copy { of } => ptr_value(cx, fb, *of)?,
        BlobStrategy::Select { c, t, f } => {
            let c = cx.operand(fb, *c)?;
            let t = ptr_value(cx, fb, *t)?;
            let f = ptr_value(cx, fb, *f)?;
            fb.select(c, t, f)?
        }
        BlobStrategy::Load(l) => {
            let off = ptr_value(cx, fb, l.ptr)?;
            load_at(cx, fb, &l.leaf, off)?
        }
    };
    cx.define(vid, r);
    Ok(())
}

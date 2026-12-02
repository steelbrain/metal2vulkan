//! Descriptor views of a static-root buffer slot.
//!
//! A descriptor-form slot has exactly one view, a word array over the slot's descriptor range: a
//! `StorageBuffer` block `{ u32 words[]; }` (std430, `ArrayStride` 4). It is valid on every
//! profile, reads and writes every leaf through word composition (`memory::leaf`), and its
//! `OpArrayLength` is the bound range in words, so the padded byte size is available to the
//! in-shader containment check. The serializer decorates it `Aliased`: two Metal buffer slots may
//! be bound to the same memory.
//!
//! A slot may also have **narrow views** ([`NarrowView`]): `StorageBuffer { u16[] }` and `{
//! u8[] }` blocks at the slot's binding (`ModuleBuilder::resource_view`), declared only where the
//! profile has the width's storage access and arithmetic type (`storageBuffer16BitAccess` and
//! `shaderInt16`, `storageBuffer8BitAccess` and `shaderInt8`) and an access of the slot reads or
//! writes a leaf in one such unit. A unit holds exactly the leaf's bytes, so it is loaded and
//! stored plainly, without the word's shift or the sub-word store's two atomics (`memory::leaf`).
//! The binder contract (descriptor bases congruent to the Metal address modulo 16) carries a leaf's
//! alignment of 1 or 2 to the unit index, and the word view's `OpArrayLength` still contains every
//! access.
//!
//! A slot may also have a **`uvec4` view** or a **`uvec2` view** ([`VecView`]): `StorageBuffer {
//! uvec4[] }` or `StorageBuffer { uvec2[] }` at the slot's binding, declared where an access of
//! the slot moves a 16-byte (8-byte) leaf whose AIR alignment is at least 16 (8) at an offset
//! `residual + m` proven a multiple of 16 (8) (`memory::leaf`'s placement: the residual's alignment
//! is the bind offset's, and `m`'s is its structure's), and the `uvec4` view also where four word
//! stores of one block at consecutive words of the slot are one 16-byte store at an offset each
//! invocation finds a multiple of 16 (`lower::access::quad`). The binder's 16-byte-aligned
//! descriptor bases carry that alignment to the unit index `(residual + m) / 16` or `/ 8`. A bound
//! range ends at its bind offset plus the buffer's length, rounded up only to
//! `robustStorageBufferAccessSizeAlignment` (at most 4), so such a unit can straddle the range's
//! end; it then holds bytes past the end of the Metal buffer, which only a program that accesses
//! past its buffer's end reaches, and Metal does not define that. Every other unit lies wholly
//! inside the range, so the word view's containment check of the leaf's bytes is the unit's.
//! `u64[]` views are not declared.

use crate::pipeline::sym::{ResourceKind, ResourceSlot, SlotRef};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, TypeId, Value};
use crate::spirv::ir::{natural_layout, BinOp, ConvOp, LayoutRule, MemAccess, StorageClass, Type};

/// A declared view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub global: GlobalId,
    /// The `u32` type.
    pub u32_ty: TypeId,
}

/// The least alignment of a Metal buffer slot's descriptor base: the binder starts every view's
/// range at a multiple of `max(minStorageBufferOffsetAlignment, 16)` bytes from the allocation's
/// start ([`base_alignment`]), so with the allocation's first byte at a 16-byte-aligned Metal
/// address, a descriptor byte is congruent to its Metal address modulo 16 and a 16-byte leaf whose
/// Metal address is a multiple of 16 is one `uvec4` element.
pub const BASE_ALIGNMENT: u64 = 16;

/// The alignment of a Metal buffer slot's descriptor base for a view whose minimum offset
/// alignment is `min_offset` (`minStorageBufferOffsetAlignment`): the larger of it and
/// [`BASE_ALIGNMENT`].
pub fn base_alignment(min_offset: u64) -> u64 {
    min_offset.max(BASE_ALIGNMENT)
}

/// The byte size of the descriptor range a view of a `Bounded` window of `len` bytes must cover,
/// for a descriptor base alignment of `align` bytes ([`base_alignment`] of the view's minimum
/// offset alignment): the binder binds from `align_down(bind_offset + start, align)` to
/// `round_up(bind_offset + start + len, 16)`, so a shader offset (bind residual plus Metal
/// offset) stays below `align - 1 + len`, and a word read ends at most at the next multiple of 16.
/// `None` on overflow.
///
/// The binder states the bound as `round_up(len + align - 4, 16)`, which assumes `bind_offset +
/// start` is a multiple of 4; a window may start at any byte (a `char` at offset 5), so the bound
/// here uses `align - 1`.
pub fn descriptor_range(len: u64, align: u64) -> Option<u64> {
    len.checked_add(align.max(4))?
        .checked_sub(1)?
        .checked_next_multiple_of(16)
}

fn u32_type(mb: &mut ModuleBuilder) -> BResult<TypeId> {
    mb.ty(Type::Int {
        width: 32,
        signed: false,
    })
}

/// The `Buffer` descriptor binding symbol of `slot`, which every view of the slot is declared at.
pub fn binding_symbol(slot: SlotRef) -> ResourceSlot {
    ResourceSlot {
        stage: slot.stage,
        kind: ResourceKind::Buffer,
        index: slot.index,
    }
}

/// Declare the view of `slot` (its `Buffer` descriptor binding symbol).
pub fn declare(mb: &mut ModuleBuilder, slot: SlotRef) -> BResult<View> {
    declare_at(mb, binding_symbol(slot))
}

/// Declare a word view at binding symbol `sym` (a Metal buffer slot, or a synthetic binding such
/// as the constant blob, `memory::blob`).
pub fn declare_at(mb: &mut ModuleBuilder, sym: ResourceSlot) -> BResult<View> {
    let u32_ty = u32_type(mb)?;
    let member = mb.ty(Type::RuntimeArray {
        elem: u32_ty,
        stride: Some(4),
    })?;
    let layout = natural_layout(mb.types(), LayoutRule::Std430, true, &[member])?;
    let block = mb.ty(Type::Struct {
        members: [member].into(),
        layout: Some(layout),
    })?;
    let global = mb.resource(sym, StorageClass::StorageBuffer, block)?;
    Ok(View { global, u32_ty })
}

fn k(fb: &mut FunctionBuilder<'_>, v: u32) -> BResult<Value> {
    let c = fb.u32_const(v)?;
    fb.module().const_value(c)
}

/// A pointer to word `word` (a `u32` index) of `view`.
pub fn word_ptr(fb: &mut FunctionBuilder<'_>, view: View, word: Value) -> BResult<Value> {
    let base = fb.module().global_value(view.global)?;
    let zero = k(fb, 0)?;
    fb.access_chain(base, &[zero, word])
}

/// Load word `word` (a `u32` index) of `view`.
pub fn read_word(fb: &mut FunctionBuilder<'_>, view: View, word: Value) -> BResult<Value> {
    let base = fb.module().global_value(view.global)?;
    let zero = k(fb, 0)?;
    let p = fb.access_chain(base, &[zero, word])?;
    fb.load(p, MemAccess::default())
}

/// A typed narrow view of a storage slot: `StorageBuffer { u<8·bytes>[] }` at the slot's binding,
/// beside its word view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NarrowView {
    pub global: GlobalId,
    /// The unit's bytes: 1 or 2.
    pub bytes: u32,
    /// The unit's type (`u8` or `u16`).
    pub unit_ty: TypeId,
    /// The `u32` type.
    pub u32_ty: TypeId,
}

/// A `uvec4` or `uvec2` view of a descriptor slot: `StorageBuffer { uvec4[] }` or `StorageBuffer {
/// uvec2[] }` at the slot's binding beside its word view. A unit is vector element `index` of
/// member 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VecView {
    pub global: GlobalId,
}

/// The unit views of a descriptor slot beside its word view: its narrow, `uvec2` and `uvec4`
/// views.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnitViews {
    pub u16: Option<NarrowView>,
    pub u8: Option<NarrowView>,
    pub vec2: Option<VecView>,
    pub vec4: Option<VecView>,
}

impl UnitViews {
    /// No unit view.
    pub const NONE: UnitViews = UnitViews {
        u16: None,
        u8: None,
        vec2: None,
        vec4: None,
    };

    /// The units these views load and store.
    pub fn units(&self) -> crate::memory::leaf::Units {
        crate::memory::leaf::Units {
            u16: self.u16.is_some(),
            u8: self.u8.is_some(),
            vec2: self.vec2.is_some(),
            vec4: self.vec4.is_some(),
        }
    }

    /// The vector view of `lanes`-word units (2 or 4).
    pub fn vec(&self, lanes: u32) -> Option<VecView> {
        match lanes {
            2 => self.vec2,
            4 => self.vec4,
            _ => None,
        }
    }

    /// The view of `bytes`-byte units (1 or 2).
    pub fn of(&self, bytes: u32) -> Option<NarrowView> {
        match bytes {
            1 => self.u8,
            2 => self.u16,
            _ => None,
        }
    }

    /// Declare the unit views of `units` for `slot`, whose word view [`declare`] declared.
    pub fn declare(
        mb: &mut ModuleBuilder,
        slot: SlotRef,
        units: crate::memory::leaf::Units,
    ) -> BResult<UnitViews> {
        Ok(UnitViews {
            u16: if units.u16 {
                Some(declare_narrow(mb, slot, 2)?)
            } else {
                None
            },
            u8: if units.u8 {
                Some(declare_narrow(mb, slot, 1)?)
            } else {
                None
            },
            vec2: if units.vec2 {
                Some(declare_vec(mb, slot, 2)?)
            } else {
                None
            },
            vec4: if units.vec4 {
                Some(declare_vec(mb, slot, 4)?)
            } else {
                None
            },
        })
    }
}

/// Declare the `uvecN` view (`N = lanes`, 2 or 4) of `slot`, whose word view [`declare`]
/// declared: `StorageBuffer { uvecN[] }` (std430, `ArrayStride` `4N`). The serializer decorates it
/// `Aliased` as every storage view of a Metal buffer.
pub fn declare_vec(mb: &mut ModuleBuilder, slot: SlotRef, lanes: u32) -> BResult<VecView> {
    let sym = binding_symbol(slot);
    let u32_ty = u32_type(mb)?;
    let len = u8::try_from(lanes)
        .ok()
        .filter(|&l| matches!(l, 2 | 4))
        .ok_or(crate::spirv::error::BuildError::Global(
            crate::spirv::error::GlobalRule::ResourceType,
        ))?;
    let vec = mb.ty(Type::Vector { elem: u32_ty, len })?;
    let member = mb.ty(Type::RuntimeArray {
        elem: vec,
        stride: Some(4 * lanes),
    })?;
    let layout = natural_layout(mb.types(), LayoutRule::Std430, true, &[member])?;
    let block = mb.ty(Type::Struct {
        members: [member].into(),
        layout: Some(layout),
    })?;
    let global = mb.resource_view(sym, StorageClass::StorageBuffer, block)?;
    Ok(VecView { global })
}

/// Load vector unit `index` of `view` with memory operands `ops`.
pub fn read_vec(
    fb: &mut FunctionBuilder<'_>,
    view: VecView,
    index: Value,
    ops: MemAccess,
) -> BResult<Value> {
    let base = fb.module().global_value(view.global)?;
    let zero = k(fb, 0)?;
    let p = fb.access_chain(base, &[zero, index])?;
    fb.load(p, ops)
}

/// Store the vector `value` to unit `index` of storage view `view` with memory operands `ops`.
pub fn write_vec(
    fb: &mut FunctionBuilder<'_>,
    view: VecView,
    index: Value,
    value: Value,
    ops: MemAccess,
) -> BResult<()> {
    let base = fb.module().global_value(view.global)?;
    let zero = k(fb, 0)?;
    let p = fb.access_chain(base, &[zero, index])?;
    fb.store(p, value, ops)
}

/// Declare the `bytes`-byte (1 or 2) narrow view of `slot`, whose word view [`declare`] declared.
pub fn declare_narrow(mb: &mut ModuleBuilder, slot: SlotRef, bytes: u32) -> BResult<NarrowView> {
    let sym = binding_symbol(slot);
    let u32_ty = u32_type(mb)?;
    let width = match bytes {
        1 => 8,
        2 => 16,
        _ => {
            return Err(crate::spirv::error::BuildError::Global(
                crate::spirv::error::GlobalRule::ResourceType,
            ))
        }
    };
    let unit_ty = mb.ty(Type::Int {
        width,
        signed: false,
    })?;
    let member = mb.ty(Type::RuntimeArray {
        elem: unit_ty,
        stride: Some(bytes),
    })?;
    let layout = natural_layout(mb.types(), LayoutRule::Std430, true, &[member])?;
    let block = mb.ty(Type::Struct {
        members: [member].into(),
        layout: Some(layout),
    })?;
    let global = mb.resource_view(sym, StorageClass::StorageBuffer, block)?;
    Ok(NarrowView {
        global,
        bytes,
        unit_ty,
        u32_ty,
    })
}

/// A pointer to unit `index` (a `u32` index of `view.bytes`-byte units) of narrow view `view`.
fn unit_ptr(fb: &mut FunctionBuilder<'_>, view: NarrowView, index: Value) -> BResult<Value> {
    let base = fb.module().global_value(view.global)?;
    let zero = k(fb, 0)?;
    fb.access_chain(base, &[zero, index])
}

/// Load unit `index` of `view` with memory operands `ops`, zero-extended to a `u32`; a 16-bit
/// unit's extension is noted (`FunctionBuilder::note_widened16`), so a `half` read from it may
/// take the unit itself (`narrow::from_word_halves`).
pub fn read_unit(
    fb: &mut FunctionBuilder<'_>,
    view: NarrowView,
    index: Value,
    ops: MemAccess,
) -> BResult<Value> {
    let p = unit_ptr(fb, view, index)?;
    let x = fb.load(p, ops)?;
    let y = fb.convert(ConvOp::UConvert, x, view.u32_ty)?;
    if view.bytes == 2 {
        fb.note_widened16(y, x);
    }
    Ok(y)
}

/// Store the low `8 · view.bytes` bits of `value` (a `u32`) to unit `index` of `view` with
/// memory operands `ops`.
pub fn write_unit(
    fb: &mut FunctionBuilder<'_>,
    view: NarrowView,
    index: Value,
    value: Value,
    ops: MemAccess,
) -> BResult<()> {
    let x = fb.convert(ConvOp::UConvert, value, view.unit_ty)?;
    let p = unit_ptr(fb, view, index)?;
    fb.store(p, x, ops)
}

/// The byte size of a view's bound range, as a `u32` (`OpArrayLength · 4`): the padded size. A
/// range of `2^30` words or more wraps to a smaller size, which only makes a containment check
/// stricter.
pub fn storage_bytes(fb: &mut FunctionBuilder<'_>, view: View) -> BResult<Value> {
    let base = fb.module().global_value(view.global)?;
    let len = fb.array_length(base, 0)?;
    let four = k(fb, 4)?;
    fb.binary(BinOp::IMul, len, four)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_descriptor_range_covers_any_start_residue() {
        // A 1-byte window at an odd start with 16-byte alignment: the residue can be 15, and the
        // word read ends at 16.
        assert_eq!(descriptor_range(1, 16), Some(16));
        // The `- 4` form would give 16 here, but a window of 4 bytes starting at residue 15 reads
        // up to byte 19 (word 4): the range must be 32.
        assert_eq!(descriptor_range(4, 16), Some(32));
        assert_eq!(descriptor_range(6, 256), Some(272));
        assert_eq!(descriptor_range(u64::MAX, 16), None);
    }
}

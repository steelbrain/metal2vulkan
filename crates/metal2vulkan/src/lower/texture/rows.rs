//! Textures that are rows of their buffers (`LoweringInputs::texture_rows`).
//!
//! A 2D texture over a buffer whose rows the device's linear image does not lay at the texture's
//! pitch is reached as those rows: the element of set 1's texel-buffer arrays at the texture's
//! index views its buffer from the texture's first texel, and texel `(x, y)` is that view's
//! element `y * pitch + x`. The runtime says per texture whether it is so held; this module
//! lowers the accesses of a rows-capable slot (`TextureSlot::rows`, `slot::rows_capable`), beside
//! their image's form: its reads, writes and width and height queries read the slot's
//! `PushField::TextureRows`: its pitch in texels, 0 where the bound texture is not rows, and its
//! width and height, 16 bits each. A texture reached through a handle is its image.
//!
//! Each such access tests the stage's `SpecKey::TextureRows` and the pitch ([`gate`]): where the
//! constant is false, as it is by default, the rows arm is dead code at pipeline creation; where
//! it is true and the pitch is not 0, the access is the rows'; else it is the image's, as without
//! the input ([`Rows::native`]).
//!
//! A rows read is `OpImageFetch` of the uniform texel-buffer array's element (a `sample` or
//! `read` slot) or `OpImageRead` of the storage one's (a `write` or `read_write` slot), declared without a format and of the texture's
//! texel class; a write is `OpImageWrite` of the storage one's. The texel converts as the image's
//! does (a rows-capable slot's class is `Identity`, `emit::from_image` and `emit::to_image`), and
//! an integer write saturates as the image's does (`emit::saturated`). Out of bounds is decided
//! in the shader on every profile: `x` below the width, `y` below the height and, for a sampled
//! read, its level 0, since the texture has one level. Outside, a read hands back Metal's
//! out-of-bounds texel (zero, alpha 1 for a format without alpha: the slot's resource ID's word,
//! `emit::out_of_bounds_texel`), the image's answer for the same read, and
//! a write is dropped. A width or height query answers the pushed number, at a level `l` Metal's
//! `max(1, e >> l)` (`emit::level_extent`), as the image's query does.

use std::collections::{BTreeMap, BTreeSet};

use crate::air::intrinsics::{ImageDim, ImageShape};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::leaf::Coherence;
use crate::pipeline::lower_inputs::StorageImageClass;
use crate::pipeline::sym::{ImageHandleClass, PushField, SpecKey};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConstBits, Dim, ImageOperands, ImageUsage, MemAccess, TexelMemory, Type as SType,
};

use super::emit::{
    coordinate, from_image, identity_id, level_extent, out_of_bounds_texel, saturated, to_image,
    u32s, with_word,
};
use super::{ImageDecl, ImageRef, QueryKind, TexelClass, TexelConv, TextureStrategy};

/// The estimated words a rows arm adds to its access: the gate, the pitch test and its branch,
/// the width and height, the bounds test, the index, the element's load, the access and the
/// out-of-bounds select.
pub(super) const SITE_WORDS: u32 = 96;

/// The rows the function's accesses reach (`TexturePlan::rows`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowsPlan {
    /// The texel classes of the uniform texel-buffer arrays the rows reads reach: a rows-capable
    /// `sample` or `read` slot's.
    pub uniform: BTreeSet<TexelClass>,
    /// The texel classes of the storage texel-buffer arrays the rows accesses reach: a
    /// rows-capable `write` or `read_write` slot's.
    pub storage: BTreeSet<TexelClass>,
}

/// The module-scope objects of [`RowsPlan`].
#[derive(Clone, Debug, Default)]
pub struct RowsDecl {
    /// The uniform texel-buffer array of each texel class.
    pub uniform: BTreeMap<TexelClass, GlobalId>,
    /// The storage texel-buffer array of each texel class, declared without a format.
    pub storage: BTreeMap<TexelClass, GlobalId>,
    /// The storage accesses carry the Vulkan memory model's `VolatileTexel`: a storage texture
    /// buffer slot of the function is volatile, whose array the rows share.
    pub volatile: bool,
}

/// A read, write or width or height query of a plain 2D texture that may be rows of its buffer:
/// the rows' access where the stage's `SpecKey::TextureRows` holds and the texture's pitch is
/// not 0, else `native`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rows {
    /// The texture's slot.
    pub slot: u32,
    /// The access through the texture's image.
    pub native: TextureStrategy,
}

impl Rows {
    /// The census name.
    pub(super) fn name(&self) -> &'static str {
        match self.native {
            TextureStrategy::Read(_) => "texture.read.rows",
            TextureStrategy::Write(_) => "texture.write.rows",
            _ => "texture.query.rows",
        }
    }
}

/// Strategy `s` of a texture operation of shape `shape` on `image`: under
/// `LoweringInputs::texture_rows`, a plain 2D texture's read (not through a sampler, at a level
/// views do not take, of four lanes), write (at the constant level 0, of a class that keeps its
/// texels' own form) or width or height query becomes [`Rows`]. A texture reached through a handle
/// keeps its image. A slot's rows are planned once its uses are whole (`slot::finish`); a slot
/// that is not rows-capable then keeps its image's access alone ([`emit`]). Any other strategy is
/// `s`.
pub(super) fn wrap(
    cx: &SelectCx<'_>,
    (image, shape): (ImageRef, ImageShape),
    s: TextureStrategy,
) -> TextureStrategy {
    let ImageRef::Slot(slot) = image else {
        return s;
    };
    let plain = shape.dim == ImageDim::D2 && !shape.array && !shape.ms && !shape.depth;
    let built = match &s {
        _ if !cx.inputs.texture_rows || !plain => false,
        TextureStrategy::Read(r) => {
            r.through.is_none()
                && !r.level_views
                && r.sample.is_none()
                && r.extended.is_none()
                && !r.srgb_codes
                && r.texel.lanes == 4
                && r.texel.conv != TexelConv::U64Words
        }
        TextureStrategy::Write(w) => {
            w.level.is_none()
                && w.extended.is_none()
                && w.class == StorageImageClass::Identity
                && w.texel.conv != TexelConv::U64Words
        }
        TextureStrategy::Query(q) => {
            matches!(q.kind, QueryKind::Size { component: 0 | 1 }) && !q.volume
        }
        _ => false,
    };
    match built {
        true => TextureStrategy::Rows(Box::new(Rows { slot, native: s })),
        false => s,
    }
}
/// Whether profile `p` holds the set-1 texel-buffer arrays a texture's rows reach: the storage
/// array (`storage`) or the uniform one, each an array of run-time length, partially bound and
/// updated after bind as every set-1 array is, and for a storage access read (`read`) or written (`write`) without a format
/// (`DeviceProfile::accesses_without_format`). Where it does not, the texture keeps its image's
/// access alone, so the input never turns a compile into a refusal.
pub(super) fn arrays_held(
    p: &crate::device::profile::DeviceProfile,
    storage: bool,
    (read, write): (bool, bool),
) -> bool {
    let d = p.descriptors();
    let typed = match storage {
        true => d.update_after_bind_storage_texel_buffer && p.accesses_without_format(read, write),
        false => d.update_after_bind_uniform_texel_buffer,
    };
    d.runtime_descriptor_array && d.partially_bound && typed
}

/// Plan the rows of rows-capable slot `slot`, of texel class `texel` where it has one, which is
/// read where `read`, written where `write`, and a storage slot where `storage`: the array its
/// reads and writes reach. A slot only queried reaches none.
pub(super) fn plan_slot(
    plan: &mut RowsPlan,
    texel: Option<TexelClass>,
    (read, write, storage): (bool, bool, bool),
) {
    let Some(class) = texel.filter(|c| *c != TexelClass::Uint64) else {
        return;
    };
    if !(read || write) {
        return;
    }
    match storage {
        true => plan.storage.insert(class),
        false => plan.uniform.insert(class),
    };
}

/// The declaration of a texel-buffer array of texel class `class`: the uniform one, or the
/// storage one declared without a format (`storage`).
fn array_decl(class: TexelClass, storage: bool) -> ImageDecl {
    ImageDecl {
        dim: Dim::Buffer,
        arrayed: false,
        multisampled: false,
        depth: false,
        usage: match storage {
            true => ImageUsage::Storage,
            false => ImageUsage::Sampled,
        },
        format: crate::spv::ImageFormat::Unknown,
        texel: class,
        cube_as_array: false,
        class: StorageImageClass::Identity,
        level_views: None,
        extended: None,
        x_channel: false,
        swizzle: None,
    }
}

/// Declare `plan`'s arrays, each once among the module's heap classes (`heap`, `array` making a
/// new one); their storage accesses are volatile where `volatile`.
pub(super) fn declare(
    mb: &mut ModuleBuilder,
    plan: &RowsPlan,
    heap: &mut BTreeMap<ImageHandleClass, GlobalId>,
    array: &mut dyn FnMut(&mut ModuleBuilder, ImageHandleClass, ImageDecl) -> BResult<GlobalId>,
    volatile: bool,
) -> BResult<RowsDecl> {
    let mut d = RowsDecl {
        volatile,
        ..RowsDecl::default()
    };
    for (storage, classes) in [(false, &plan.uniform), (true, &plan.storage)] {
        for &class in classes {
            let decl = array_decl(class, storage);
            let Some(handle_class) = super::slot::identity_class(&decl) else {
                continue;
            };
            let g = match heap.get(&handle_class) {
                Some(g) => *g,
                None => {
                    let g = array(mb, handle_class, decl)?;
                    heap.insert(handle_class, g);
                    g
                }
            };
            match storage {
                true => d.storage.insert(class, g),
                false => d.uniform.insert(class, g),
            };
        }
    }
    Ok(d)
}

/// The stage's `SpecKey::TextureRows`, a `bool` fixed at pipeline creation (false by default),
/// which gates every rows arm: where it is false they are dead code, and each access is its
/// texture's image's alone.
fn gate(cx: &EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let ty = fb.module().ty(SType::Bool)?;
    let key = SpecKey::TextureRows {
        stage: cx.plan.stage,
    };
    let c = fb.module().spec(key, ty, ConstBits(0))?;
    fb.module().const_value(c)
}

/// The site of [`Rows`] `r`: the rows' access where the stage's `SpecKey::TextureRows` holds and
/// the texture's pitch is not 0, else `r.native`'s.
pub(super) fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    r: &Rows,
) -> BResult<Option<SValue>> {
    let native = &r.native;
    let index = r.slot;
    let Some(s) = cx.plan.families.texture.slots.get(&index) else {
        return Err(cx.fail(format!("texture slot {index} is not planned")));
    };
    // A slot that is not rows-capable keeps its image's access alone.
    if !s.rows {
        return super::emit::value(cx, fb, native, None);
    }
    // Its declaration (the class its texels convert by), its array's texel class, and whether that
    // array is the storage one.
    let (slot, decl, texel, storage) = (s.slot, s.decl, s.texel, s.storage());
    let Some(decl) = decl else {
        return Err(cx.fail(format!("texture slot {index} is not declared")));
    };
    // The texture's element in set 1's arrays, and its rows: its pitch, then width and height.
    let (element, _) = identity_id(cx, fb, index)?;
    let rows = cx.push_field(fb, PushField::TextureRows(slot))?;
    let pitch = fb.composite_extract(rows, &[0])?;
    let zero = u32s(fb, 1, 0)?;
    let held = fb.binary(BinOp::INotEqual, pitch, zero)?;
    let gate = gate(cx, fb)?;
    let held = fb.binary(BinOp::LogicalAnd, gate, held)?;
    let other: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let v = super::emit::value(cx, fb, native, None)?;
        Ok(ArmEnd::FallThrough(v.into_iter().collect()))
    });
    let class = texel.unwrap_or(TexelClass::Float);
    let rows_arm: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let size = fb.composite_extract(rows, &[1])?;
        let low = u32s(fb, 1, 0xffff)?;
        let width = fb.binary(BinOp::BitwiseAnd, size, low)?;
        let sixteen = u32s(fb, 1, 16)?;
        let height = fb.binary(BinOp::ShiftRightLogical, size, sixteen)?;
        match native {
            TextureStrategy::Query(q) => {
                let e = match q.kind {
                    QueryKind::Size { component: 0 } => width,
                    _ => height,
                };
                let v = match q.level {
                    Some(l) => {
                        let l = cx.operand(fb, l)?;
                        level_extent(fb, e, l)?
                    }
                    None => e,
                };
                Ok(ArmEnd::FallThrough(vec![v]))
            }
            TextureStrategy::Read(read) => {
                let at = coordinate(cx, fb, &decl, &read.at)?;
                let (inb, index) = addressed(fb, at, (width, height, pitch))?;
                // A sampled read's level: the texture has one, so any other is out of bounds.
                let inb = match read.level {
                    Some(l) if !read.level_views => {
                        let l = cx.operand(fb, l)?;
                        let zero = u32s(fb, 1, 0)?;
                        let first = fb.binary(BinOp::IEqual, l, zero)?;
                        fb.binary(BinOp::LogicalAnd, inb, first)?
                    }
                    _ => inb,
                };
                let img = element_image(cx, fb, (class, storage), element)?;
                let texel = match storage {
                    true => {
                        let mem = memory(cx, fb, read.coherent, false)?;
                        fb.read(img, index, &ImageOperands::default(), mem)?
                    }
                    false => {
                        let mem = read.coherent.unwrap_or_default().fetched();
                        fb.fetch_ordered(img, index, &ImageOperands::default(), mem)?
                    }
                };
                let image = ImageRef::Slot(r.slot);
                let oob = out_of_bounds_texel(cx, fb, &decl, &image, true, None)?;
                let texel = fb.select(inb, texel, oob)?;
                let texel = from_image(fb, &decl, read.texel, texel)?;
                let texel = with_word(cx, fb, &read.result, texel)?;
                Ok(ArmEnd::FallThrough(vec![texel]))
            }
            TextureStrategy::Write(w) => {
                let at = coordinate(cx, fb, &decl, &w.at)?;
                let (inb, index) = addressed(fb, at, (width, height, pitch))?;
                let v = cx.operand(fb, w.value)?;
                let texel = to_image(fb, &decl, (w.texel, w.half_up), v)?;
                let texel = saturated(cx, fb, &decl, (w.saturate, w.texel), texel)?;
                let mem = memory(cx, fb, w.coherent, true)?;
                let img = element_image(cx, fb, (class, true), element)?;
                let then: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    fb.write(img, index, texel, &ImageOperands::default(), mem)?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), inb, then, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            }
            _ => Err(crate::spirv::error::BuildError::Type(
                crate::spirv::error::TypeRule::FunctionSignature,
            )),
        }
    });
    let Merged(m) = fb.if_(cx, held, rows_arm, Some(other))?;
    Ok(m.first().copied())
}

/// Whether `at` (a `uvec2`) is inside rows of `width` by `height` texels at `pitch`, and the
/// element it addresses there: `y * pitch + x` inside, 0 outside, so the access stays in the
/// view.
fn addressed(
    fb: &mut FunctionBuilder<'_>,
    at: SValue,
    (width, height, pitch): (SValue, SValue, SValue),
) -> BResult<(SValue, SValue)> {
    let x = fb.composite_extract(at, &[0])?;
    let y = fb.composite_extract(at, &[1])?;
    let in_x = fb.binary(BinOp::ULessThan, x, width)?;
    let in_y = fb.binary(BinOp::ULessThan, y, height)?;
    let inb = fb.binary(BinOp::LogicalAnd, in_x, in_y)?;
    let row = fb.binary(BinOp::IMul, y, pitch)?;
    let index = fb.binary(BinOp::IAdd, row, x)?;
    let zero = u32s(fb, 1, 0)?;
    let index = fb.select(inb, index, zero)?;
    Ok((inb, index))
}

/// The texel-buffer view of texture element `element`: the element of the uniform array of
/// `class` (or the storage one, `storage`).
fn element_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (class, storage): (TexelClass, bool),
    element: SValue,
) -> BResult<SValue> {
    let arrays = &cx.decl.families.texture.rows;
    let g = match storage {
        true => arrays.storage.get(&class),
        false => arrays.uniform.get(&class),
    };
    let Some(&g) = g else {
        return Err(cx.fail("a texture's rows array is not declared"));
    };
    let base = fb.module().global_value(g)?;
    let p = fb.access_chain(base, &[element])?;
    fb.load(p, MemAccess::default())
}

/// The texel operands of a rows storage read or (`store`) write: the access's own coherence where it
/// has one (`coherent`, a device-coherent texture's), else the function's, and `VolatileTexel` where
/// the rows arrays' storage accesses are volatile and the module does not decorate them `Volatile`
/// (`super::volatile_decorated`, [`RowsDecl::volatile`]).
fn memory(
    cx: &EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    coherent: Option<Coherence>,
    store: bool,
) -> BResult<TexelMemory> {
    let coherence =
        coherent.unwrap_or_else(|| crate::lower::sync::memory_model::coherence(cx.plan));
    let volatile = cx.decl.families.texture.rows.volatile && !super::volatile_decorated(cx.plan);
    coherence.texel(fb, store, volatile)
}

//! Emission of the texture strategies.

use crate::air::ir::{InstId, ValueId};
use crate::lower::access::imageblock;
use crate::lower::arith::narrow;
use crate::lower::emit::EmitCx;
use crate::lower::sync::barrier::memory_model;
use crate::pipeline::lower_inputs::{PlaneStore, StorageImageClass};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{ConstId, TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, Constant, ConvOp, Dim, GlslOp, ImageOperands, ImageQuery, ImageUsage, MemAccess,
    MemoryOrder, Scope, TexelMemory, Type as SType, UnOp,
};

use super::slice::Slice;
use super::{
    Coord, ImageDecl, ImageRef, QueryKind, QueryOp, Read, TexelClass, TexelConv, TexelForm,
};
use super::{NullArm, Prelude, Switch, TextureStrategy, Write};
use crate::memory::handles::{HANDLE_ALPHA_ONE, NEUTRAL_ELEMENT, NULL_HANDLE};
use crate::memory::leaf::Coherence;

pub(super) mod through;

/// Emit strategy `s` of instruction `at` into the open block.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    s: &TextureStrategy,
) -> BResult<()> {
    match value(cx, fb, s, None)? {
        Some(v) => define(cx, at, v),
        None => Ok(()),
    }
}

/// The value of strategy `s` (`None` for one without a result), emitted into the open block.
/// `grads` are the gradients a switch-at-use hoisted for its sampling arms.
pub(super) fn value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &TextureStrategy,
    grads: Option<(SValue, SValue)>,
) -> BResult<Option<SValue>> {
    Ok(Some(match s {
        TextureStrategy::Read(r) => read(cx, fb, r)?,
        TextureStrategy::Write(w) => {
            write(cx, fb, w)?;
            return Ok(None);
        }
        TextureStrategy::Atomic(a) => return super::atomic::emit(cx, fb, a),
        TextureStrategy::Query(q) => query(cx, fb, q)?,
        TextureStrategy::Fence => return Ok(None),
        TextureStrategy::Sampling(x) => crate::lower::sampler::sampling_value(cx, fb, x, grads)?,
        // A slot is nil where its resource ID's index is 0.
        TextureStrategy::IsNull { index } => {
            let (element, _) = identity_id(cx, fb, *index)?;
            let null = u32s(fb, 1, 0)?;
            fb.binary(BinOp::IEqual, element, null)?
        }
        TextureStrategy::HeapIsNull { handle } => {
            let h = crate::lower::access::handle::heap_value(cx, fb, *handle)?;
            let e = heap_element_index(cx, fb, h)?;
            let null = u32s(fb, 1, NEUTRAL_ELEMENT)?;
            fb.binary(BinOp::IEqual, e, null)?
        }
        TextureStrategy::NullHandle => fb.u32_value(NULL_HANDLE)?,
        TextureStrategy::Switch(sw) => return switch(cx, fb, sw),
        TextureStrategy::ImageblockSlice(sl) => {
            slice(cx, fb, sl)?;
            return Ok(None);
        }
        TextureStrategy::ExtendedSample(e) => {
            crate::lower::sampler::extended::emit(cx, fb, e, grads)?
        }
        TextureStrategy::AbsentArgument(a) => {
            return Ok(null_value(cx, fb, &a.value)?.first().copied());
        }
        TextureStrategy::Words(w) => return super::words::emit(cx, fb, w),
        TextureStrategy::Rows(r) => return super::rows::emit(cx, fb, r),
    }))
}

/// A switch-at-use over the candidates of a multi-candidate texture or sampler: nested
/// `switch_at_use`s on each handle in turn, one arm per candidate combination, and the null arm for
/// every other handle value. A rule-2 sampling switch computes its gradients first, in the use's
/// own position; an LOD query's switch computes every arm's value there, and its arms only select
/// one. A sampling switch whose arms take one emulation on their own texture slots
/// ([`Switch::shared`]) emulates once, its arms reading only their images
/// (`sampler::shared_value`).
fn switch(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sw: &Switch,
) -> BResult<Option<SValue>> {
    let grads = match &sw.prelude {
        Prelude::Gradients(h) => Some(crate::lower::sampler::hoisted_gradients(cx, fb, h)?),
        Prelude::Nothing | Prelude::Arms => None,
    };
    if let Some(shared) = sw.shared() {
        let sels = selectors(cx, fb, &sw.handles)?;
        let c = crate::lower::sampler::Candidates { sels, arms: shared };
        let null = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>| null_value(cx, fb, &sw.null);
        return Ok(Some(crate::lower::sampler::shared_value(
            cx, fb, &c, &null,
        )?));
    }
    let mut arms: Vec<(&[u32], Leaf<'_>)> = Vec::with_capacity(sw.arms.len());
    for (l, s) in &sw.arms {
        let leaf = match sw.prelude {
            // The absent handle's arm marks the status where it runs, so it stays in its arm; it
            // has no tangled instruction.
            Prelude::Arms if matches!(s, TextureStrategy::AbsentArgument(_)) => Leaf::Strategy(s),
            Prelude::Arms => match value(cx, fb, s, None)? {
                Some(v) => Leaf::Ready(v),
                None => return Err(cx.fail("an arm evaluated before its switch without a value")),
            },
            Prelude::Nothing | Prelude::Gradients(_) => Leaf::Strategy(s),
        };
        arms.push((l.as_slice(), leaf));
    }
    let sels = selectors(cx, fb, &sw.handles)?;
    let leaf = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, l: Leaf<'_>| match l {
        Leaf::Strategy(s) => Ok(value(cx, fb, s, grads)?.into_iter().collect()),
        Leaf::Ready(v) => Ok(vec![v]),
    };
    let null = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>| null_value(cx, fb, &sw.null);
    let merged = dispatch(cx, fb, &sels, &arms, &leaf, &null)?;
    Ok(merged.first().copied())
}

/// The values of a switch-at-use's `handles`, outermost first.
fn selectors(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    handles: &[ValueId],
) -> BResult<Vec<SValue>> {
    let mut sels = Vec::with_capacity(handles.len());
    for h in handles {
        sels.push(cx.operand(fb, *h)?);
    }
    Ok(sels)
}

/// What an arm of a switch-at-use yields: its strategy, emitted inside the arm, or the value
/// the switch computed before its dispatch.
#[derive(Clone, Copy)]
enum Leaf<'a> {
    Strategy(&'a TextureStrategy),
    Ready(SValue),
}

/// The value of the null arm.
fn null_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    null: &NullArm,
) -> BResult<Vec<SValue>> {
    Ok(match null {
        NullArm::Nothing => Vec::new(),
        NullArm::True => {
            let b = fb.module().ty(SType::Bool)?;
            let t = fb.module().scalar_const(b, 1)?;
            vec![fb.module().const_value(t)?]
        }
        NullArm::Zero(d) => {
            let Some(ty) = crate::lower::arith::spirv_type(fb.module(), d)? else {
                return Err(cx.fail("a null arm without a lowered result type"));
            };
            let z = fb.module().constant(Constant::Null { ty })?;
            vec![fb.module().const_value(z)?]
        }
    })
}

/// What a switch-at-use's arm yields in its own arm: an arm's values from its leaf `L`.
pub(crate) type ArmLeaf<'a, L> =
    dyn Fn(&mut EmitCx<'_>, &mut FunctionBuilder<'_>, L) -> BResult<Vec<SValue>> + 'a;

/// What a switch-at-use's null arm yields.
pub(crate) type NullLeaf<'a> =
    dyn Fn(&mut EmitCx<'_>, &mut FunctionBuilder<'_>) -> BResult<Vec<SValue>> + 'a;

/// Dispatch `arms` (each with one case literal per selector left in `sels`) on `sels[0]`,
/// recursing on the rest within each arm: `leaf` emits an arm's values in the arm, and `null`
/// the null arm's, which every other handle value takes; with no selector and no arm, the null
/// arm. The arms' values are merged in order.
pub(crate) fn dispatch<L: Copy>(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sels: &[SValue],
    arms: &[(&[u32], L)],
    leaf: &ArmLeaf<'_, L>,
    null: &NullLeaf<'_>,
) -> BResult<Vec<SValue>> {
    let Some((&sel, rest)) = sels.split_first() else {
        return match arms {
            [(_, l)] => leaf(cx, fb, *l),
            // A constant null handle: nothing to dispatch on, the null arm alone.
            [] => null(cx, fb),
            _ => Err(cx.fail("a switch-at-use arm without exactly one strategy")),
        };
    };
    // The arms grouped by their first literal, in order.
    let mut groups: Vec<(u32, Vec<(&[u32], L)>)> = Vec::new();
    for (lits, s) in arms {
        let Some((&first, tail)) = lits.split_first() else {
            return Err(cx.fail("a switch-at-use arm without a literal"));
        };
        match groups.last_mut() {
            Some((l, g)) if *l == first => g.push((tail, *s)),
            _ => groups.push((first, vec![(tail, *s)])),
        }
    }
    let mut cases: Vec<(Vec<u32>, ArmFn<'_, EmitCx<'_>>)> = Vec::with_capacity(groups.len());
    for (lit, group) in groups {
        let arm: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
            let v = dispatch(cx, fb, rest, &group, leaf, null)?;
            Ok(ArmEnd::FallThrough(v))
        });
        cases.push((vec![lit], arm));
    }
    let default: ArmFn<'_, EmitCx<'_>> =
        Box::new(move |fb, cx| Ok(ArmEnd::FallThrough(null(cx, fb)?)));
    let merged = fb.switch_at_use(cx, sel, cases, default)?;
    Ok(merged.0)
}

fn define(cx: &mut EmitCx<'_>, at: InstId, x: SValue) -> BResult<()> {
    match cx.plan.values.inst(at) {
        Some(v) => {
            cx.define(v, x);
            Ok(())
        }
        None => Err(cx.fail(format!("{at:?} is out of the value range"))),
    }
}

/// Metal's `ulong` texel `(R | G << 32, 0, 0, 1)` of `RG32` image texel `x`: the low word in R and
/// the high word in G (measured on Apple M3 Max), and Metal's constant lanes past the first, which
/// out of bounds, where R and G are 0, are the same.
fn join_words(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    let lo = fb.composite_extract(x, &[0])?;
    let hi = fb.composite_extract(x, &[1])?;
    let u64_ = fb.uint_ty(64)?;
    let lo = fb.convert(ConvOp::UConvert, lo, u64_)?;
    let hi = fb.convert(ConvOp::UConvert, hi, u64_)?;
    let shift = splat(fb, u64_, 1, 32)?;
    let hi = fb.binary(BinOp::ShiftLeftLogical, hi, shift)?;
    let v = fb.binary(BinOp::BitwiseOr, lo, hi)?;
    let zero = splat(fb, u64_, 1, 0)?;
    let one = splat(fb, u64_, 1, 1)?;
    let ty = fb.vec_of(u64_, 4)?;
    fb.composite_construct(ty, &[v, zero, zero, one])
}

/// The `RG32` image texel `(low, high, 0, 0)` of lane 0 of held `ulong` texel `v`: Metal's write
/// stores that lane only, its low word in R and its high word in G.
fn split_words(fb: &mut FunctionBuilder<'_>, v: SValue) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let u64_ = fb.uint_ty(64)?;
    let x = fb.composite_extract(v, &[0])?;
    let lo = fb.convert(ConvOp::UConvert, x, u)?;
    let shift = splat(fb, u64_, 1, 32)?;
    let hi = fb.binary(BinOp::ShiftRightLogical, x, shift)?;
    let hi = fb.convert(ConvOp::UConvert, hi, u)?;
    let zero = u32s(fb, 1, 0)?;
    let ty = fb.vec_of(u, 4)?;
    fb.composite_construct(ty, &[lo, hi, zero, zero])
}

/// The `RG32` image texel `(low, high, 0, 1)` of image texel `x` of an `R64ui` image, whose first
/// lane is the texel's word.
fn word_texel(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let word = fb.composite_extract(x, &[0])?;
    let two = fb.vec_of(u, 2)?;
    let two = fb.convert(ConvOp::Bitcast, word, two)?;
    let lo = fb.composite_extract(two, &[0])?;
    let hi = fb.composite_extract(two, &[1])?;
    let (zero, one) = (u32s(fb, 1, 0)?, u32s(fb, 1, 1)?);
    let ty = fb.vec_of(u, 4)?;
    fb.composite_construct(ty, &[lo, hi, zero, one])
}

/// The constant `bits` of scalar type `elem`, splatted to `n` lanes.
fn splat(fb: &mut FunctionBuilder<'_>, elem: TypeId, n: u8, bits: u64) -> BResult<SValue> {
    let s = fb.module().scalar_const(elem, bits)?;
    if n == 1 {
        return fb.module().const_value(s);
    }
    let ty = fb.vec_of(elem, n)?;
    let c = fb.module().constant(Constant::Composite {
        ty,
        parts: vec![s; usize::from(n)].into(),
    })?;
    fb.module().const_value(c)
}

pub(super) fn u32s(fb: &mut FunctionBuilder<'_>, n: u8, v: u32) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    splat(fb, u, n, u64::from(v))
}

fn f32s(fb: &mut FunctionBuilder<'_>, n: u8, v: f32) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    splat(fb, f, n, u64::from(v.to_bits()))
}

/// A loaded image.
pub(super) struct Loaded {
    pub(super) decl: ImageDecl,
    img: SValue,
    /// The level of a slot's level views, or of a handle's texture (`levels::element`), is one of
    /// the texture's.
    within: Option<SValue>,
    /// A heap element's flags, where its handle carries the out-of-bounds-alpha flag.
    flagged: Option<HeapFlags>,
}

/// The declaration of `image`.
fn decl_of(cx: &EmitCx<'_>, image: &ImageRef) -> Option<ImageDecl> {
    let t = &cx.plan.families.texture;
    match *image {
        ImageRef::Slot(index) => t.slots.get(&index).and_then(|s| s.decl),
        ImageRef::Heap { group, .. } => t.heap.get(&group).and_then(|h| h.decl),
    }
}

/// Whether `decl` is a slot's 3D texture whose variant binds a two-plane extended-range format
/// (`ExtendedRange::Planes`). Metal addresses such a texture's texels as one 2D slice's: every
/// read and sample of it, at every coordinate and level, in bounds or not, takes its first
/// texel; a write at `(x, y, z)` of level 0 stores texel `(x, y)` of its first slice whatever
/// `z`, and one past the level's width or height or of another level stores nothing; its depth
/// query answers `⌈w / 4⌉` of its first level's width `w` at level 0, and at level `l`
/// [`level_extent`] of that (`max(1, ⌈w / 4⌉ >> (l & 255))`), and a one-level texture's
/// level count `1 - ⌊(w - 1) / 16⌋` (as a `uint`). Measured on an Apple M3 Max under macOS 27.0.1
/// (`Shared` and `Private`, in a heap and of its own memory; depths 1 to 64; every width from 1
/// to 130 at heights 1, 5, 64 and 300 for the queries). A mipmapped one's reads take bytes that
/// vary from run to run there; they read here as a one-level texture's.
fn planes_volume(decl: &ImageDecl) -> bool {
    decl.dim == Dim::D3
        && !decl.arrayed
        && matches!(
            decl.extended,
            Some(crate::metal::format::ExtendedRange::Planes { .. })
        )
}

/// The loaded image of `image`: for a slot's level views and a handle's storage texture, the
/// element of level `level` (`None`: the constant 0, the only level of every other access).
fn image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    image: &ImageRef,
    level: Option<ValueId>,
) -> BResult<Loaded> {
    image_as(cx, fb, image, level, View::Own)
}

/// The view of a heap handle's texture an access goes through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    /// The element its group's class declares.
    Own,
    /// The unsigned image of the padded plane it names ([`padded_image`]).
    Padded,
    /// The 64-bit view of a `ulong` texture a texture atomic may update ([`words_test`]).
    Words,
}

impl View {
    /// The view of an access whose texels are an extended-range format's raw codes, or not.
    fn of(extended: bool) -> View {
        match extended {
            true => View::Padded,
            false => View::Own,
        }
    }
}

/// [`image`], through view `view` of the texture a heap handle names.
fn image_as(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    image: &ImageRef,
    level: Option<ValueId>,
    view: View,
) -> BResult<Loaded> {
    let index = match *image {
        ImageRef::Slot(index) => index,
        ImageRef::Heap { group, handle } => {
            let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
            let declared = match view {
                View::Own => heap_declared(cx, group)?,
                View::Padded => padded_declared(cx, group)?,
                View::Words => atomic_declared(cx, group)?,
            };
            let loaded = heap_loaded(cx, fb, declared, h, level)?;
            return Ok(match view {
                View::Own | View::Words => loaded,
                View::Padded => Loaded {
                    flagged: None,
                    ..loaded
                },
            });
        }
    };
    identity_image(cx, fb, index, level)
}

/// Under the identity domains, texture slot `index`'s resource ID as pushed, a `uvec2`.
fn pushed_id(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, index: u32) -> BResult<SValue> {
    let Some(slot) = cx.plan.families.texture.slots.get(&index).map(|s| s.slot) else {
        return Err(cx.fail(format!("texture slot {index} is not planned")));
    };
    cx.push_field(fb, crate::pipeline::sym::PushField::SlotGuestBase(slot))
}

/// Under the identity domains, texture slot `index`'s resource ID, from its push field: the index
/// of its element in the set-1 arrays (the low word) and its word (the high word,
/// `metal::resource_word::TextureWord`).
pub(crate) fn identity_id(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: u32,
) -> BResult<(SValue, SValue)> {
    let id = pushed_id(cx, fb, index)?;
    let low = fb.composite_extract(id, &[0])?;
    // An in-place slot's low word holds its element's index in its low bits
    // (`fragment::input::INDEX_MASK`), beside the in-place bit and color its texel read tests.
    let low = match cx.plan.families.texture.in_place.contains_key(&index) {
        true => {
            let mask = fb.u32_value(crate::lower::fragment::input::INDEX_MASK)?;
            fb.binary(BinOp::BitwiseAnd, low, mask)?
        }
        false => low,
    };
    Ok((low, fb.composite_extract(id, &[1])?))
}

/// Under the identity domains, in-place texture slot `index`'s low word as pushed
/// (`TexturePlan::in_place`): its element's index, and where bit 31 is set the color whose input
/// attachment its texel read reads (`fragment::input`).
fn in_place_word(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, index: u32) -> BResult<SValue> {
    let id = pushed_id(cx, fb, index)?;
    fb.composite_extract(id, &[0])
}

/// Under the identity domains, texture slot `index`'s word alone ([`identity_id`]'s high word).
pub(crate) fn identity_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: u32,
) -> BResult<SValue> {
    let id = pushed_id(cx, fb, index)?;
    fb.composite_extract(id, &[1])
}

/// Under the identity domains, texture slot `index`'s image: the element of its class's set-1
/// array (`slot::identity_class`) at the index its resource ID holds, which is uniform over the
/// call; a slot with level views reads level `level` (`None`: 0) of the run of that array its
/// `PushField::TextureLevelBase` names ([`level_element`]). A slot without them has one level
/// here (`level` is `None`).
fn identity_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: u32,
    level: Option<ValueId>,
) -> BResult<Loaded> {
    let slot = cx.plan.families.texture.slots.get(&index);
    let (decl, at) = (slot.and_then(|s| s.decl), slot.map(|s| s.slot));
    let global = cx.decl.families.texture.images.get(&index).copied();
    let (Some(decl), Some(at), Some((g, _))) = (decl, at, global) else {
        return Err(cx.fail(format!("texture slot {index} is not declared")));
    };
    let base = fb.module().global_value(g)?;
    if decl.level_views.is_some() {
        let (img, within) = level_element(cx, fb, at, base, level)?;
        return Ok(Loaded {
            decl,
            img,
            within: Some(within),
            flagged: None,
        });
    }
    if level.is_some() {
        return Err(cx.fail(format!(
            "a level of texture slot {index} without level views"
        )));
    }
    let (element, _) = identity_id(cx, fb, index)?;
    let p = fb.access_chain(base, &[element])?;
    let img = fb.load(p, MemAccess::default())?;
    Ok(Loaded {
        decl,
        img,
        within: None,
        flagged: None,
    })
}

/// Texture slot `index`'s image, loaded in the open block, with its declaration: an
/// extended-range sample fetches its raw texels from it (`sampler::extended`).
pub(crate) fn slot_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: u32,
) -> BResult<(ImageDecl, SValue)> {
    let Loaded { decl, img, .. } = image(cx, fb, &ImageRef::Slot(index), None)?;
    Ok((decl, img))
}

/// Element `level` (`None`: 0) of slot `slot`'s level views, and whether the level is below the
/// bound texture's level count (`PushField::TextureLevels`). The views are the run of the set-1
/// array `ptr` points to from the element the slot's `PushField::TextureLevelBase` names
/// ([`level_base`]). The
/// constant level 0 is the run's first element; any other level is clamped below the count first
/// (the first element for a count of 0), so the access never leaves the views, and indexes them
/// `NonUniform` where the level is not a constant.
fn level_element(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    slot: crate::pipeline::sym::SlotRef,
    ptr: SValue,
    level: Option<ValueId>,
) -> BResult<(SValue, SValue)> {
    use crate::pipeline::sym::PushField;
    let count = cx.push_field(fb, PushField::TextureLevels(slot))?;
    let l = match level {
        Some(l) => cx.operand(fb, l)?,
        None => u32s(fb, 1, 0)?,
    };
    let within = fb.binary(BinOp::ULessThan, l, count)?;
    let constant = fb.const_scalar(l)?;
    let element = if constant == Some(0) {
        first_level(cx, fb, slot, ptr)?
    } else {
        let first = level_base(cx, fb, slot)?;
        let one = u32s(fb, 1, 1)?;
        let some = fb.glsl(GlslOp::UMax, &[count, one])?;
        let top = fb.binary(BinOp::ISub, some, one)?;
        let index = fb.glsl(GlslOp::UMin, &[l, top])?;
        let index = fb.binary(BinOp::IAdd, first, index)?;
        match constant {
            Some(_) => fb.access_chain(ptr, &[index])?,
            None => fb.access_chain_non_uniform(ptr, index)?,
        }
    };
    let img = fb.load(element, MemAccess::default())?;
    Ok((img, within))
}

/// The pointer to the first of slot `slot`'s level views in the set-1 array `ptr` points to: the element
/// every access at level 0 reaches, an atomic's too. The element the texture's resource ID names holds
/// the same view, but a barrier in a shader orders two accesses only through one reference, and each
/// element of an array may be its own (Vulkan's memory model, References).
pub(super) fn first_level(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    slot: crate::pipeline::sym::SlotRef,
    ptr: SValue,
) -> BResult<SValue> {
    let first = level_base(cx, fb, slot)?;
    fb.access_chain(ptr, &[first])
}

/// The first element of slot `slot`'s level views: of its texture's 64-bit views where the slot is
/// declared of them.
fn level_base(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    slot: crate::pipeline::sym::SlotRef,
) -> BResult<SValue> {
    use crate::pipeline::sym::PushField;
    let words = (cx.plan.families.texture.slots.values())
        .any(|s| s.slot == slot && s.decl.is_some_and(|d| d.whole_words()));
    let field = match words {
        true => PushField::TextureWordBase(slot),
        false => PushField::TextureLevelBase(slot),
    };
    cx.push_field(fb, field)
}

/// A heap element. Element 0, a null handle's, is a null descriptor, which answers as Metal's nil
/// texture does.
pub(crate) struct HeapElement {
    pub decl: ImageDecl,
    /// The image, loaded through a `NonUniform` access chain.
    pub img: SValue,
    /// The handle's flags, where the function's heap handles carry the texture's
    /// out-of-bounds-alpha flag (`memory::handles::Lookup::Flagged`): `heap_alpha_one` reads the
    /// flag.
    pub flagged: Option<HeapFlags>,
}

/// The element of heap handle `h`: the handle masked to its element where it carries the
/// out-of-bounds alpha beside it (`memory::handles::Lookup::element_mask`), or where the handle
/// carries its word's low bits (`words::HANDLE_WORD`: always where the function reads a heap
/// texture's border texels, `AccessPlan::heap_border`, else where the stage's
/// `SpecKey::TexelBufferWords` holds), else the handle itself.
pub(crate) fn heap_element_index(
    cx: &EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    h: SValue,
) -> BResult<SValue> {
    let access = &cx.plan.families.access;
    // Every handle carries its word's low bits where the function reads a heap texture's border
    // texels (`AccessPlan::heap_border`) or maps an extended-range texture's codes
    // (`AccessPlan::marks_handles`, beside `extended_unorm::HANDLE_EXTENDED`), and a storage image's
    // its form's mark where the function stores the texels of other formats' views
    // (`AccessPlan::heap_aliased`).
    if access.heap_border || access.marks_handles() || access.heap_aliased {
        let element = u32s(fb, 1, crate::pipeline::link::IDENTITY_TEXTURES - 1)?;
        return fb.binary(BinOp::BitwiseAnd, h, element);
    }
    let form = access.lookup();
    let carried = cx.plan.families.texture.words.heap;
    let mask = match (carried, form.element_mask()) {
        (false, None) => return Ok(h),
        (false, Some(element)) => u32s(fb, 1, element)?,
        // The word's bits, which the handle carries only where the stage's
        // `SpecKey::TexelBufferWords` holds (`words::gate`).
        (true, plain) => {
            let gate = super::words::gate(cx, fb)?;
            let words = u32s(fb, 1, crate::pipeline::link::IDENTITY_TEXTURES - 1)?;
            let plain = u32s(fb, 1, plain.unwrap_or(u32::MAX))?;
            fb.select(gate, words, plain)?
        }
    };
    fb.binary(BinOp::BitwiseAnd, h, mask)
}

/// The flag of a heap handle its uses read (its out-of-bounds-alpha flag), in the layout of a
/// flagged handle (`memory::handles::Lookup::Flagged`: `HANDLE_ALPHA_ONE`): the handle itself,
/// which carries it.
#[derive(Clone, Copy)]
pub(crate) struct HeapFlags(pub(super) SValue);

/// The border texels of the texture of heap handle `h`: a `u32` in the layout of a slot's
/// (`emit::through`'s `border_bits`), bits 0-11 of the resource ID's word the handle carries
/// (`words::HANDLE_WORD`, `AccessPlan::heap_border`), as a slot's are its resource ID's; for a
/// texture buffer, `buffer`, whose word holds a word layout's fields there
/// (`TextureWord::TEXEL_BUFFER_LAYOUT`), its format's from its code.
pub(super) fn heap_border_texels(
    fb: &mut FunctionBuilder<'_>,
    h: SValue,
    buffer: bool,
) -> BResult<SValue> {
    let shift = u32s(fb, 1, super::words::HANDLE_WORD_SHIFT)?;
    let word = fb.binary(BinOp::ShiftRightLogical, h, shift)?;
    let low = u32s(fb, 1, super::words::HANDLE_WORD)?;
    let word = fb.binary(BinOp::BitwiseAnd, word, low)?;
    let mask = u32s(
        fb,
        1,
        crate::metal::resource_word::TextureWord::BORDER_TEXELS,
    )?;
    let bits = fb.binary(BinOp::BitwiseAnd, word, mask)?;
    match buffer {
        true => super::words::slot_border_texels(fb, word, bits),
        false => Ok(bits),
    }
}

/// Whether heap handle flags `h` ([`HeapElement::flagged`]) have [`HANDLE_ALPHA_ONE`] set:
/// its texture's pixel format has no alpha, so Metal reads alpha 1 out of bounds.
fn heap_alpha_one(fb: &mut FunctionBuilder<'_>, h: HeapFlags) -> BResult<SValue> {
    let bit = u32s(fb, 1, HANDLE_ALPHA_ONE)?;
    let flag = fb.binary(BinOp::BitwiseAnd, h.0, bit)?;
    let zero = u32s(fb, 1, 0)?;
    fb.binary(BinOp::INotEqual, flag, zero)
}

/// The class and declaration of heap group `group`.
fn heap_declared(
    cx: &mut EmitCx<'_>,
    group: u32,
) -> BResult<(crate::pipeline::sym::ImageHandleClass, ImageDecl)> {
    let h = cx.plan.families.texture.heap.get(&group);
    match h.and_then(|h| h.class().zip(h.decl)) {
        Some(declared) => Ok(declared),
        None => Err(cx.fail(format!("heap group {group} is not declared"))),
    }
}

/// Element `handle` of heap group `group`'s array: its declaration, the image loaded through a
/// `NonUniform` access chain, and the handle
/// where it carries the out-of-bounds-alpha flag, in the group's own class.
pub(crate) fn heap_element(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    group: u32,
    handle: ValueId,
) -> BResult<HeapElement> {
    let declared = heap_declared(cx, group)?;
    heap_element_of(cx, fb, declared, handle)
}

/// [`heap_element`] of a texel access of a sampler's: where `padded`, the null element for a
/// handle that names a padded plane ([`padded_mark`]), whose unsigned image a `float` access may
/// not reach and whose value the site replaces with the plane's own.
pub(crate) fn sampled_heap_element(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (group, handle): (u32, ValueId),
    padded: bool,
) -> BResult<HeapElement> {
    if !padded {
        return heap_element(cx, fb, group, handle);
    }
    let declared = heap_declared(cx, group)?;
    let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
    let element = heap_element_index(cx, fb, h)?;
    let plane = padded_mark(fb, h)?;
    let null = u32s(fb, 1, 0)?;
    let element = fb.select(plane, null, element)?;
    heap_element_at(cx, fb, declared, (element, h))
}

/// Whether heap handle `h` (a `u32`) carries [`super::PADDED_MARK`]: its texture is a padded plane
/// (`LoweringInputs::padded_handles`), a `bool`.
pub(crate) fn padded_mark(fb: &mut FunctionBuilder<'_>, h: SValue) -> BResult<SValue> {
    let mask = u32s(fb, 1, super::PADDED_MASK)?;
    let mark = u32s(fb, 1, super::PADDED_MARK)?;
    let bits = fb.binary(BinOp::BitwiseAnd, h, mask)?;
    fb.binary(BinOp::IEqual, bits, mark)
}

/// [`padded_mark`] of access `image`'s handle, where its heap group may hold a padded plane;
/// `None` for any other image.
pub(crate) fn padded_test(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    image: ImageRef,
) -> BResult<Option<SValue>> {
    let ImageRef::Heap { group, handle } = image else {
        return Ok(None);
    };
    let heap = cx.plan.families.texture.heap.get(&group);
    if heap.and_then(|h| h.padded).is_none() {
        return Ok(None);
    }
    let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
    Ok(Some(padded_mark(fb, h)?))
}

/// The unsigned image of the padded plane heap handle `h` (a `u32`) of group `group` names, and its
/// declaration.
pub(crate) fn padded_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    group: u32,
    h: SValue,
) -> BResult<(ImageDecl, SValue)> {
    let declared = padded_declared(cx, group)?;
    let Loaded { decl, img, .. } = heap_loaded(cx, fb, declared, h, None)?;
    Ok((decl, img))
}

/// The unsigned class and declaration of the padded planes heap group `group` may hold.
fn padded_declared(
    cx: &mut EmitCx<'_>,
    group: u32,
) -> BResult<(crate::pipeline::sym::ImageHandleClass, ImageDecl)> {
    let heap = cx.plan.families.texture.heap.get(&group);
    match heap.and_then(|h| h.padded) {
        Some(declared) => Ok(declared),
        None => Err(cx.fail(format!("heap group {group} declares no unsigned planes"))),
    }
}

/// The image `declared` at the element heap handle `h` (a `u32`) names, or, for level `level` of a
/// storage texture other than the constant 0, at the element that holds it.
pub(super) fn heap_loaded(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    declared: (crate::pipeline::sym::ImageHandleClass, ImageDecl),
    h: SValue,
    level: Option<ValueId>,
) -> BResult<Loaded> {
    let element = heap_element_index(cx, fb, h)?;
    let level = match level {
        Some(level) => Some(cx.operand(fb, level)?),
        None => None,
    };
    let (element, within) = match (level, declared.1.whole_words()) {
        (level, true) => super::levels::words_element(cx, fb, element, level)?,
        (Some(level), false) => {
            let (element, within) = super::levels::element(cx, fb, element, level)?;
            (element, Some(within))
        }
        (None, false) => (element, None),
    };
    let e = heap_element_at(cx, fb, declared, (element, h))?;
    Ok(Loaded {
        decl: e.decl,
        img: e.img,
        within,
        flagged: e.flagged,
    })
}

/// The class and declaration heap group `group`'s texture atomics go through.
fn atomic_declared(
    cx: &mut EmitCx<'_>,
    group: u32,
) -> BResult<(crate::pipeline::sym::ImageHandleClass, ImageDecl)> {
    let heap = cx.plan.families.texture.heap.get(&group);
    match heap.and_then(|h| h.atomic) {
        Some(declared) => Ok(declared),
        None => Err(cx.fail(format!("heap group {group} has no atomic class"))),
    }
}

/// Whether the `ulong` texture of access `image`'s handle has 64-bit views, where its heap group's
/// atomics go through them; `None` for any other image. A group's reads and writes take the same
/// view its atomics do where the texture has one, as a barrier in a shader orders two accesses only
/// through one reference, and the texture's own element where it was made for no atomic.
fn words_test(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    image: ImageRef,
) -> BResult<Option<SValue>> {
    let ImageRef::Heap { group, handle } = image else {
        return Ok(None);
    };
    let heap = cx.plan.families.texture.heap.get(&group);
    if !(heap.and_then(|h| h.atomic)).is_some_and(|(_, d)| d.whole_words()) {
        return Ok(None);
    }
    let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
    let element = heap_element_index(cx, fb, h)?;
    let (first, _) = super::levels::words_element(cx, fb, element, None)?;
    let zero = u32s(fb, 1, 0)?;
    fb.binary(BinOp::INotEqual, first, zero).map(Some)
}

/// The pointer to the element of heap handle `handle` in the array of heap group `group`'s `R32`
/// class, or to the 64-bit view of its `ulong` texture, and that class's declaration: the pointer a
/// texture atomic's `OpImageTexelPointer` takes.
pub(crate) fn heap_element_pointer(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    group: u32,
    handle: ValueId,
) -> BResult<(ImageDecl, SValue)> {
    let (class, decl) = atomic_declared(cx, group)?;
    let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
    let element = heap_element_index(cx, fb, h)?;
    let element = match decl.whole_words() {
        true => super::levels::words_element(cx, fb, element, None)?.0,
        false => element,
    };
    Ok((decl, heap_pointer_of(cx, fb, class, element)?))
}

/// The pointer to element `element` of the array of heap class `class`.
fn heap_pointer_of(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    class: crate::pipeline::sym::ImageHandleClass,
    element: SValue,
) -> BResult<SValue> {
    let Some(g) = cx.decl.families.texture.heap.get(&class).copied() else {
        return Err(cx.fail(format!("heap class {class:?} is not declared")));
    };
    let base = fb.module().global_value(g)?;
    fb.access_chain_non_uniform(base, element)
}

/// The element of heap handle `handle` in the array of heap class `class`, declared `decl`.
fn heap_element_of(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    declared: (crate::pipeline::sym::ImageHandleClass, ImageDecl),
    handle: ValueId,
) -> BResult<HeapElement> {
    let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
    let element = heap_element_index(cx, fb, h)?;
    heap_element_at(cx, fb, declared, (element, h))
}

/// Element `element` of the array of heap class `class`, declared `decl`, for handle `h`.
fn heap_element_at(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (class, decl): (crate::pipeline::sym::ImageHandleClass, ImageDecl),
    (element, h): (SValue, SValue),
) -> BResult<HeapElement> {
    let p = heap_pointer_of(cx, fb, class, element)?;
    let flagged = match cx.plan.families.access.heap_alpha {
        true => Some(HeapFlags(h)),
        false => None,
    };
    let img = fb.load(p, MemAccess::default())?;
    Ok(HeapElement { decl, img, flagged })
}

/// The number of coordinate components of `decl`: its plane plus the array layer.
pub(super) fn coord_len(decl: &ImageDecl) -> u8 {
    let plane = match decl.dim {
        Dim::D1 | Dim::Buffer => 1,
        Dim::D2 | Dim::Cube | Dim::SubpassData | Dim::TileImageDataEXT => 2,
        Dim::D3 => 3,
    };
    plane + u8::from(decl.arrayed)
}

/// The greatest cube index whose layers `6 · cube + face` stay below 2^32.
const LAST_CUBE: u32 = (u32::MAX - 5) / 6;

/// The image coordinate of `c` (a `u32` or `uvecN`), with the array layer appended; a cube face
/// becomes the layer `face + 6 · cube` of the 2D-array view.
///
/// A cube's face at or past 6 is a layer at or past the cube view's 6. A cube array's face at or
/// past 6, or a cube index whose layer would pass 2^32, names no layer: Metal's access is out of
/// bounds there, so its layer is `u32::MAX`, past every view, which the bounds check or the
/// device's robustness takes as out of bounds, never as another cube's face.
pub(super) fn coordinate(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    decl: &ImageDecl,
    c: &Coord,
) -> BResult<SValue> {
    let plane = cx.operand(fb, c.plane)?;
    compose(cx, fb, decl, c, plane)
}

/// [`coordinate`] with the plane `plane`.
fn compose(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    decl: &ImageDecl,
    c: &Coord,
    plane: SValue,
) -> BResult<SValue> {
    let layer = match c.layer {
        Some(l) => Some(cx.operand(fb, l)?),
        None => None,
    };
    let face = match c.face {
        Some(f) => Some(cx.operand(fb, f)?),
        None => None,
    };
    let extra = match (face, layer) {
        (Some(f), Some(l)) => {
            let six = u32s(fb, 1, 6)?;
            let base = fb.binary(BinOp::IMul, l, six)?;
            let at = fb.binary(BinOp::IAdd, base, f)?;
            let face_ok = fb.binary(BinOp::ULessThan, f, six)?;
            let last = u32s(fb, 1, LAST_CUBE)?;
            let cube_ok = fb.binary(BinOp::ULessThanEqual, l, last)?;
            let ok = fb.binary(BinOp::LogicalAnd, face_ok, cube_ok)?;
            let none = u32s(fb, 1, u32::MAX)?;
            Some(fb.select(ok, at, none)?)
        }
        (Some(f), None) => Some(f),
        (None, l) => l,
    };
    let n = coord_len(decl);
    let coord = match extra {
        Some(e) => {
            let u = fb.uint_ty(32)?;
            let ty = fb.vec_of(u, n)?;
            fb.composite_construct(ty, &[plane, e])?
        }
        None => plane,
    };
    Ok(coord)
}

/// `min(x, bound - 1)` lane-wise, for unsigned `x` and a nonzero `bound` of the same shape.
fn clamp_below(fb: &mut FunctionBuilder<'_>, x: SValue, bound: SValue, n: u8) -> BResult<SValue> {
    let one = u32s(fb, n, 1)?;
    let top = fb.binary(BinOp::ISub, bound, one)?;
    fb.glsl(GlslOp::UMin, &[x, top])
}

/// Swap red and blue (`SwizzleBgra`).
fn swizzle_bgra(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    fb.vector_shuffle(x, x, &[2, 1, 0, 3])
}

/// Rotate `ARGB8Unorm`'s channels (`RotateArgb`): its bytes are alpha, red, green, and blue, which
/// an `R8G8B8A8_UNORM` image holds in its red, green, blue, and alpha. A read takes Metal's red,
/// green, blue, and alpha from the image's green, blue, alpha, and red; a write stores the inverse.
fn rotate_argb(fb: &mut FunctionBuilder<'_>, x: SValue, read: bool) -> BResult<SValue> {
    match read {
        true => fb.vector_shuffle(x, x, &[1, 2, 3, 0]),
        false => fb.vector_shuffle(x, x, &[3, 0, 1, 2]),
    }
}

/// `A8Unorm`'s byte held in an `R8_UNORM` image's red (`AlphaInRed`): a read (image texel `x`,
/// `(r, 0, 0, 1)`) is `(0, 0, 0, r)`, Metal's alpha-only texel; a write stores the texel's alpha
/// in red (the image's other lanes are none).
fn alpha_in_red(fb: &mut FunctionBuilder<'_>, x: SValue, read: bool) -> BResult<SValue> {
    match read {
        true => {
            let zero = f32s(fb, 4, 0.0)?;
            fb.vector_shuffle(zero, x, &[0, 1, 2, 4])
        }
        false => fb.vector_shuffle(x, x, &[3, 3, 3, 3]),
    }
}

/// The words [`srgb_codes`] emits, at most: `pack::pack`'s `unorm4x8_srgb` (the transfer's steps
/// and their constants, the 8-bit instruction) and the codes' extraction and scale.
pub(crate) const SRGB_WRITE_WORDS: u32 = 16 + 9 * 6 + 5 * 8 + 12 + 24 * 4 + 96;

/// The values an 8-bit sRGB format's UNORM alias (`SrgbEncode`) stores as the codes of held texel
/// `x` (four `f32` lanes, a `half` texel's widened exactly): `pack_float_to_srgb_unorm4x8` by the
/// device's conversion (`pack::pack`: each colour channel through the MSL transfer by the device's
/// `Pow`, then `PackUnorm4x8`; `PrecisionNote::DevicePackConversion`), which a kernel's write
/// takes too. Metal encodes each colour channel through its twelve-bit table. Each code `c` is
/// written as `c` times the `f32` nearest `1 / 255`, whose product with 255 lies within `2^-7` of
/// `c`, so every device's conversion stores `c`.
fn srgb_codes(fb: &mut FunctionBuilder<'_>, form: TexelForm, x: SValue) -> BResult<SValue> {
    use crate::air::intrinsics::PackFormat;
    use crate::lower::arith::legal::{FloatFmt, Form, Held};
    if form.lanes != 4 {
        return Err(crate::spirv::error::BuildError::Type(
            crate::spirv::error::TypeRule::FunctionSignature,
        ));
    }
    let f = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 4,
    };
    let word = crate::lower::arith::pack::pack(fb, PackFormat::Unorm4x8Srgb, f, x)?;
    let u = fb.uint_ty(32)?;
    let vu = fb.vec_of(u, 4)?;
    let spread = fb.composite_construct(vu, &[word; 4])?;
    let mut shifts = Vec::with_capacity(4);
    for lane in 0..4u32 {
        shifts.push(u32s(fb, 1, 8 * lane)?);
    }
    let shifts = fb.composite_construct(vu, &shifts)?;
    let codes = fb.binary(BinOp::ShiftRightLogical, spread, shifts)?;
    let byte = u32s(fb, 4, 0xff)?;
    let codes = fb.binary(BinOp::BitwiseAnd, codes, byte)?;
    let f32_ = fb.f32_ty()?;
    let vf = fb.vec_of(f32_, 4)?;
    let c = fb.convert(ConvOp::ConvertUToF, codes, vf)?;
    let scale = f32s(fb, 4, 1.0 / 255.0)?;
    fb.binary(BinOp::FMul, c, scale)
}

/// The words [`swizzled`] emits, at most: 0 and 1, a vector of them, and the shuffle, with their
/// types.
pub(crate) const SWIZZLE_WORDS: u32 = 4 + 4 + 7 + 9 + 3 + 4;

/// Texel `x` (a `vec4` of `texel`'s 32-bit lanes) as a texture of swizzle `by` reads it: each lane
/// the channel its source names, 0 or 1.
fn swizzled(
    fb: &mut FunctionBuilder<'_>,
    texel: TexelClass,
    by: crate::metal::TextureSwizzleChannels,
    x: SValue,
) -> BResult<SValue> {
    use crate::metal::TextureSwizzle;
    let (elem, one) = lane(fb, texel)?;
    let zero = splat(fb, elem, 1, 0)?;
    let one = splat(fb, elem, 1, one)?;
    let pair = fb.vec_of(elem, 2)?;
    let constants = fb.composite_construct(pair, &[zero, one])?;
    let mut lanes = [0; 4];
    for (at, source) in lanes.iter_mut().zip([by.red, by.green, by.blue, by.alpha]) {
        *at = match source {
            TextureSwizzle::Red => 0,
            TextureSwizzle::Green => 1,
            TextureSwizzle::Blue => 2,
            TextureSwizzle::Alpha => 3,
            TextureSwizzle::Zero => 4,
            TextureSwizzle::One => 5,
        };
    }
    fb.vector_shuffle(x, constants, &lanes)
}

/// The held AIR texel of image texel `x` (a `vec4` of the image's sampled type), read as one
/// texel ([`converted`]), through the swizzle of the slot's variant where it has one: a colour
/// texel's channels after the class's conversion and before a `half`'s rounding, an integer
/// one's before its lanes are held, a `ulong`'s words as a sampled image's component mapping
/// takes them, before they join.
pub(super) fn from_image(
    fb: &mut FunctionBuilder<'_>,
    decl: &ImageDecl,
    form: TexelForm,
    x: SValue,
) -> BResult<SValue> {
    let Some(by) = decl.swizzle else {
        return converted(fb, decl, form, x);
    };
    if form.lanes != 4 {
        return Err(crate::spirv::error::BuildError::Type(
            crate::spirv::error::TypeRule::FunctionSignature,
        ));
    }
    match form.conv {
        TexelConv::F32 | TexelConv::F16 => {
            let float = TexelForm {
                conv: TexelConv::F32,
                ..form
            };
            let x = converted(fb, decl, float, x)?;
            let x = swizzled(fb, TexelClass::Float, by, x)?;
            held_texel(fb, TexelClass::Float, form, x)
        }
        _ => {
            // No integer format's choice converts but an RGBX one's, whose alpha is 1.
            let x = match decl.x_channel {
                true => x_channel_read(fb, decl, x)?,
                false => x,
            };
            let x = swizzled(fb, decl.texel, by, x)?;
            held_texel(fb, decl.held_class(), form, x)
        }
    }
}

/// The held AIR texel of image texel `x` (a `vec4` of the image's sampled type), read as one
/// texel: a `half` one rounded to nearest even, a `float` one where the read takes `float`; an
/// 8-bit sRGB format's codes decoded by the device's transfer (`SrgbEncode`, [`srgb_texel`]).
fn converted(
    fb: &mut FunctionBuilder<'_>,
    decl: &ImageDecl,
    form: TexelForm,
    x: SValue,
) -> BResult<SValue> {
    let x = match decl.class {
        StorageImageClass::Identity => x,
        StorageImageClass::SwizzleBgra => swizzle_bgra(fb, x)?,
        // An 8-bit sRGB format's codes, through its UNORM alias: decoded by the MSL transfer
        // through the device's `Pow` (alpha 1 for an RGBX format's).
        StorageImageClass::SrgbEncode => {
            let x = match decl.x_channel {
                true => x_channel_read(fb, decl, x)?,
                false => x,
            };
            return srgb_texel(fb, form, x);
        }
        // `BGRA8Unorm_sRGB`'s codes through an rgba8 view: red and blue exchanged, then decoded.
        StorageImageClass::SrgbEncodeBgra => {
            let x = swizzle_bgra(fb, x)?;
            return srgb_texel(fb, form, x);
        }
        StorageImageClass::RotateArgb => rotate_argb(fb, x, true)?,
        StorageImageClass::AlphaInRed => alpha_in_red(fb, x, true)?,
        // An `RGB9E5Float` word, through its `R32_UINT` alias, decoded exactly.
        StorageImageClass::SharedExponentBits => return shared_exponent_texel(fb, form, x),
        // No slot reads one (`slot::storage_format`).
        StorageImageClass::Planes(_) => {
            return Err(crate::spirv::error::BuildError::Type(
                crate::spirv::error::TypeRule::FunctionSignature,
            ))
        }
    };
    let x = match decl.x_channel {
        true => x_channel_read(fb, decl, x)?,
        false => x,
    };
    let x = if form.lanes == 1 {
        fb.composite_extract(x, &[0])?
    } else {
        x
    };
    held_texel(fb, decl.held_class(), form, x)
}

/// The held texel (`form`, a `half` or `float` result) of texel `x` (a `vec4` of `f32`) of an
/// 8-bit sRGB texture that the device has no sRGB view of (a storage image's UNORM alias): each
/// lane an 8-bit code `c` as the UNORM view reads it, `c / 255`, or the
/// device's filter of such codes. A color lane is decoded by the MSL transfer through the device's
/// division and `Pow` (`pack::srgb_decode_texel`), an alpha lane kept, and a `half` result is the
/// `float` value rounded to nearest even. Metal decodes each code through its twelve-bit table
/// and filters the decoded values (`PrecisionNote::SrgbTexelDecode`). The
/// color lanes are red, green and blue. A format of fewer channels reads 0 for green and blue and 1 for alpha through its view,
/// which decode to the same.
pub(crate) fn srgb_texel(
    fb: &mut FunctionBuilder<'_>,
    form: TexelForm,
    x: SValue,
) -> BResult<SValue> {
    use crate::lower::arith::legal::{FloatFmt, Form, Held};
    let d = crate::lower::arith::pack::srgb_decode_texel(fb, x, [true, true, true, false])?;
    let d = match form.conv {
        TexelConv::F16 => {
            let half = Form {
                held: Held::Float(FloatFmt::Half),
                lanes: 4,
            };
            narrow::round(fb, half, d)?
        }
        _ => d,
    };
    if form.lanes == 1 {
        fb.composite_extract(d, &[0])
    } else {
        Ok(d)
    }
}

/// The words [`srgb_texel`] emits, at most: the transfer's steps, a `half` result's rounding, and
/// the lane's extraction.
pub(crate) const SRGB_DECODE_WORDS: u32 =
    crate::lower::arith::pack::SRGB_DECODE_TEXEL_WORDS + 64 + 4 * 4 + 8;

/// The held AIR texel of `x`, `form.lanes` components of an image of sampled type `texel`: a
/// `half` rounded exactly, half subnormals and the decoded NaN kept (`narrow::round_texel`), a
/// signed integer bitcast to its held `u32`s, a 16-bit integer masked, and a `ulong` joined from
/// its two words. Shared with sampling.
pub fn held_texel(
    fb: &mut FunctionBuilder<'_>,
    texel: TexelClass,
    form: TexelForm,
    x: SValue,
) -> BResult<SValue> {
    let n = form.lanes;
    let u = fb.uint_ty(32)?;
    let held = fb.vec_of(u, n)?;
    match form.conv {
        TexelConv::F32 => Ok(x),
        TexelConv::F16 => narrow::round_texel(fb, form.half(), x),
        TexelConv::I32 if texel == TexelClass::Sint => fb.convert(ConvOp::Bitcast, x, held),
        TexelConv::I32 => Ok(x),
        TexelConv::I16 { .. } => {
            let x = if texel == TexelClass::Sint {
                fb.convert(ConvOp::Bitcast, x, held)?
            } else {
                x
            };
            let mask = u32s(fb, n, 0xFFFF)?;
            fb.binary(BinOp::BitwiseAnd, x, mask)
        }
        TexelConv::U64Words => join_words(fb, x),
    }
}

/// Image texel `x` (`form`'s lanes, the image's signed or unsigned words after its class's
/// conversion) saturated to each channel's range under `range`, as plain Metal stores an integer
/// write: each lane clamped to `[-2^(bits-1), 2^(bits-1) - 1]` in a signed image and to
/// `[0, 2^bits - 1]` in an unsigned one. A slot's word holds `32 - bits` in each channel's byte,
/// so the bounds are a shift of the 32-bit ones.
pub(super) fn saturated(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    decl: &ImageDecl,
    (range, form): (super::IntRange, TexelForm),
    x: SValue,
) -> BResult<SValue> {
    use super::IntRange;
    let n = form.lanes;
    let malformed =
        || crate::spirv::error::BuildError::Type(crate::spirv::error::TypeRule::FunctionSignature);
    let signed = match decl.texel {
        TexelClass::Sint => true,
        TexelClass::Uint => false,
        _ => return Ok(x),
    };
    let i32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let u = fb.uint_ty(32)?;
    match range {
        IntRange::Full => Ok(x),
        IntRange::Widths(bits) => {
            let lanes = bits.get(..usize::from(n)).ok_or_else(malformed)?;
            if signed {
                let lo: Vec<u32> = lanes
                    .iter()
                    .map(|b| (-(1i64 << ((*b).clamp(1, 32) - 1))) as u32)
                    .collect();
                let hi: Vec<u32> = lanes
                    .iter()
                    .map(|b| ((1i64 << ((*b).clamp(1, 32) - 1)) - 1) as u32)
                    .collect();
                let lo = int_lanes(fb, i32_, &lo)?;
                let hi = int_lanes(fb, i32_, &hi)?;
                fb.glsl(GlslOp::SClamp, &[x, lo, hi])
            } else {
                let hi: Vec<u32> = lanes
                    .iter()
                    .map(|b| ((1u64 << (*b).clamp(1, 32)) - 1) as u32)
                    .collect();
                let hi = int_lanes(fb, u, &hi)?;
                fb.glsl(GlslOp::UMin, &[x, hi])
            }
        }
        IntRange::SlotWord(slot) => {
            let word = cx.push_field(
                fb,
                crate::pipeline::sym::PushField::TextureIntegerChannels(slot),
            )?;
            let at: [u32; 4] = [0, 8, 16, 24];
            let at = at.get(..usize::from(n)).ok_or_else(malformed)?;
            let words = match n {
                1 => word,
                _ => {
                    let t = fb.vec_of(u, n)?;
                    fb.composite_construct(t, &vec![word; usize::from(n)])?
                }
            };
            let at = int_lanes(fb, u, at)?;
            let shifts = fb.binary(BinOp::ShiftRightLogical, words, at)?;
            let mask = u32s(fb, n, 0xFF)?;
            let shifts = fb.binary(BinOp::BitwiseAnd, shifts, mask)?;
            if signed {
                let top = u32s(fb, n, 0x7FFF_FFFF)?;
                let hi = fb.binary(BinOp::ShiftRightLogical, top, shifts)?;
                let lo = fb.unary(UnOp::Not, hi)?;
                let ivec = fb.vec_of(i32_, n)?;
                let hi = fb.convert(ConvOp::Bitcast, hi, ivec)?;
                let lo = fb.convert(ConvOp::Bitcast, lo, ivec)?;
                fb.glsl(GlslOp::SClamp, &[x, lo, hi])
            } else {
                let all = u32s(fb, n, u32::MAX)?;
                let hi = fb.binary(BinOp::ShiftRightLogical, all, shifts)?;
                fb.glsl(GlslOp::UMin, &[x, hi])
            }
        }
    }
}

/// The integer constant of scalar type `elem` holding `lanes` (one lane: the scalar).
fn int_lanes(fb: &mut FunctionBuilder<'_>, elem: TypeId, lanes: &[u32]) -> BResult<SValue> {
    let parts = lanes
        .iter()
        .map(|b| fb.module().scalar_const(elem, u64::from(*b)))
        .collect::<BResult<Vec<ConstId>>>()?;
    if let [one] = parts.as_slice() {
        return fb.module().const_value(*one);
    }
    let n = u8::try_from(parts.len()).unwrap_or(4);
    let ty = fb.vec_of(elem, n)?;
    let c = fb.module().constant(Constant::Composite {
        ty,
        parts: parts.into(),
    })?;
    fb.module().const_value(c)
}

/// The image texel (a `vec4` of the image's sampled type) of held AIR texel `v`; an 8-bit sRGB
/// format's codes encoded by the device's conversion (`SrgbEncode`, [`srgb_codes`]); an
/// `RGB9E5Float` word's mantissas rounded half up where `half_up` ([`rgb9e5_word`]).
pub(crate) fn to_image(
    fb: &mut FunctionBuilder<'_>,
    decl: &ImageDecl,
    (form, half_up): (TexelForm, bool),
    v: SValue,
) -> BResult<SValue> {
    let signed = decl.texel == TexelClass::Sint;
    let i32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let ivec = fb.vec_of(i32_, form.lanes)?;
    let x = match form.conv {
        TexelConv::F32 | TexelConv::F16 => v,
        TexelConv::I32 if signed => fb.convert(ConvOp::Bitcast, v, ivec)?,
        TexelConv::I32 => v,
        TexelConv::I16 { .. } if signed => {
            // Sign-extend the held 16-bit value: an out-of-range integer texel is undefined.
            let sixteen = u32s(fb, form.lanes, 16)?;
            let up = fb.binary(BinOp::ShiftLeftLogical, v, sixteen)?;
            let s = fb.convert(ConvOp::Bitcast, up, ivec)?;
            fb.binary(BinOp::ShiftRightArithmetic, s, sixteen)?
        }
        TexelConv::I16 { .. } => v,
        TexelConv::U64Words => split_words(fb, v)?,
    };
    let x = match decl.class {
        // A texel of two planes, whose write makes each plane's of it ([`planes_write`]).
        StorageImageClass::Identity | StorageImageClass::Planes(_) => x,
        StorageImageClass::SwizzleBgra => swizzle_bgra(fb, x)?,
        StorageImageClass::SrgbEncode => srgb_codes(fb, form, x)?,
        StorageImageClass::SrgbEncodeBgra => {
            let codes = srgb_codes(fb, form, x)?;
            swizzle_bgra(fb, codes)?
        }
        StorageImageClass::RotateArgb => rotate_argb(fb, x, false)?,
        StorageImageClass::AlphaInRed if form.lanes == 4 => alpha_in_red(fb, x, false)?,
        StorageImageClass::AlphaInRed => {
            return Err(crate::spirv::error::BuildError::Type(
                crate::spirv::error::TypeRule::FunctionSignature,
            ))
        }
        StorageImageClass::SharedExponentBits => shared_exponent_word(fb, form, x, half_up)?,
    };
    // The words of a texel an image holds as one.
    let x = match decl.whole_words() {
        true => {
            let two = fb.vector_shuffle(x, x, &[0, 1])?;
            let u64_ = fb.uint_ty(64)?;
            let word = fb.convert(ConvOp::Bitcast, two, u64_)?;
            let zero = splat(fb, u64_, 1, 0)?;
            let ty = fb.vec_of(u64_, 4)?;
            fb.composite_construct(ty, &[word, zero, zero, zero])?
        }
        false => x,
    };
    match decl.x_channel && form.lanes == 4 {
        true => x_channel_write(fb, x),
        false => Ok(x),
    }
}

/// An RGBX texel as Metal reads it (`metal::format::x_channel`): image texel `x` (a `vec4` of
/// the image's sampled type, after the class's conversion) with alpha 1, `1.0` or the integer 1.
fn x_channel_read(fb: &mut FunctionBuilder<'_>, decl: &ImageDecl, x: SValue) -> BResult<SValue> {
    let one = match decl.texel {
        TexelClass::Float => f32s(fb, 1, 1.0)?,
        TexelClass::Sint => {
            let i32_ = fb.module().ty(SType::Int {
                width: 32,
                signed: true,
            })?;
            splat(fb, i32_, 1, 1)?
        }
        TexelClass::Uint | TexelClass::Uint64 => u32s(fb, 1, 1)?,
    };
    fb.composite_insert(one, x, &[3])
}

/// An RGBX texel as Metal's write stores it (`metal::format::x_channel`): image texel `x` (four
/// lanes, after the class's conversion, so a converted green's bits) with its green in the fourth
/// channel, Metal's X field.
fn x_channel_write(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    fb.vector_shuffle(x, x, &[0, 1, 2, 1])
}

/// The held texel (`form`, a `half` or `float` result) of a `SharedExponentBits` slot's image texel
/// `x` (a `uvec4`, the `RGB9E5Float` word in its first lane): each of red, green and blue its
/// mantissa `m` times `2^(e - 24)` for the word's exponent `e`, exact in `f32` and in `half` (nine
/// significant bits, from `2^-24` to 65408), and alpha 1, as Metal reads the texel.
pub(super) fn shared_exponent_texel(
    fb: &mut FunctionBuilder<'_>,
    form: TexelForm,
    x: SValue,
) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let word = fb.composite_extract(x, &[0])?;
    let twenty_seven = fb.u32_value(27)?;
    let e = fb.binary(BinOp::ShiftRightLogical, word, twenty_seven)?;
    // `2^(e - 24)`: the `f32` of biased exponent `e + 103`, a normal for every `e` in `[0, 31]`.
    let bias = fb.u32_value(103)?;
    let biased = fb.binary(BinOp::IAdd, e, bias)?;
    let twenty_three = fb.u32_value(23)?;
    let scale = fb.binary(BinOp::ShiftLeftLogical, biased, twenty_three)?;
    let scale = fb.convert(ConvOp::Bitcast, scale, f)?;
    let nine_bits = fb.u32_value(0x1ff)?;
    let mut lanes = Vec::with_capacity(4);
    for c in 0..3u32 {
        let shift = fb.u32_value(9 * c)?;
        let m = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
        let m = fb.binary(BinOp::BitwiseAnd, m, nine_bits)?;
        let m = fb.convert(ConvOp::ConvertUToF, m, f)?;
        lanes.push(fb.binary(BinOp::FMul, m, scale)?);
    }
    lanes.push(f32s(fb, 1, 1.0)?);
    let v4 = fb.vec_of(f, 4)?;
    let v = fb.composite_construct(v4, &lanes)?;
    match form.lanes {
        1 => fb.composite_extract(v, &[0]),
        _ => Ok(v),
    }
}

/// The `uvec4` a `SharedExponentBits` slot stores for held texel `x` (`f32` lanes of `form`, a
/// `half` texel's widened exactly): the `RGB9E5Float` word Metal stores in its first lane
/// (`StorageImageClass::SharedExponentBits`, [`rgb9e5_word`], its mantissas rounded half up where
/// `half_up`); alpha is not stored. An integer texel is not one the format takes.
fn shared_exponent_word(
    fb: &mut FunctionBuilder<'_>,
    form: TexelForm,
    x: SValue,
    half_up: bool,
) -> BResult<SValue> {
    if form.lanes != 4 || !matches!(form.conv, TexelConv::F32 | TexelConv::F16) {
        return Err(crate::spirv::error::BuildError::Type(
            crate::spirv::error::TypeRule::FunctionSignature,
        ));
    }
    let u = fb.uint_ty(32)?;
    let word = rgb9e5_word(fb, x, half_up)?;
    let zero = fb.u32_value(0)?;
    let v4 = fb.vec_of(u, 4)?;
    fb.composite_construct(v4, &[word, zero, zero, zero])
}

/// The `RGB9E5Float` word, a `u32`, Metal stores for the red, green and blue `f32` lanes of `x` (a
/// vector of at least three; a kernel's write, a `float` output's store into a word attachment,
/// `metal::format::WordAttachment::Rgb9e5`): each clamped to `[0, 65408]` on its bits (a NaN, a
/// negative value and `-0` 0; an infinity 65408), the exponent `e = max(⌊log2 m⌋, -16) + 16` from
/// the largest clamped channel `m`'s exponent field, and each mantissa the clamped channel times
/// `2^(24 - e)` (exact: a power of two, the product below 512) converted toward zero.
///
/// Where `half_up` (a fragment function's write in a pipeline of `textureWriteRoundingMode` 2,
/// `TextureWriteRoundingMode::NearestEven`), each mantissa is rounded half up instead, and where
/// the largest channel's rounds to 512 the exponent moves up by one and every mantissa is rounded
/// again under it: Metal's mode-2 word, Vulkan's own rule for the format (an Apple M3 Max under
/// macOS 27.0.1, the conformance crate's probe `texture_write_rounding_storage`: every word of
/// 65,536 texels of `float` and of `half` texels, `rgb9e5_words_are_metals_at_either_mode`). The
/// product times `2^(25 - e)` is exact and below 1024, so its conversion toward zero keeps the
/// half's bit, which one added and a shift right round in.
pub(crate) fn rgb9e5_word(
    fb: &mut FunctionBuilder<'_>,
    x: SValue,
    half_up: bool,
) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let f = fb.f32_ty()?;
    let constant = |fb: &mut FunctionBuilder<'_>, v: u32| -> BResult<SValue> { fb.u32_value(v) };
    let zero = constant(fb, 0)?;
    let top = constant(fb, 65408.0f32.to_bits())?;
    let magnitude = constant(fb, 0x7fff_ffff)?;
    let infinity = constant(fb, 0x7f80_0000)?;
    let mut clamped = [zero; 3];
    for (c, out) in (0u32..).zip(clamped.iter_mut()) {
        let v = fb.composite_extract(x, &[c])?;
        let bits = fb.convert(ConvOp::Bitcast, v, u)?;
        // A NaN, or any value with its sign bit set, is 0; a positive value's bits order as its
        // value does, so the clamp is an unsigned minimum.
        let mag = fb.binary(BinOp::BitwiseAnd, bits, magnitude)?;
        let nan = fb.binary(BinOp::UGreaterThan, mag, infinity)?;
        let negative = fb.binary(BinOp::UGreaterThan, bits, magnitude)?;
        let dropped = fb.binary(BinOp::LogicalOr, nan, negative)?;
        let below = fb.glsl(GlslOp::UMin, &[bits, top])?;
        *out = fb.select(dropped, zero, below)?;
    }
    let [red, green, blue] = clamped;
    let largest = fb.glsl(GlslOp::UMax, &[red, green])?;
    let largest = fb.glsl(GlslOp::UMax, &[largest, blue])?;
    // `max(⌊log2 m⌋, -16) + 16` is `max(field, 111) - 111` of the exponent field (a zero or a
    // denormal `m` taking 0).
    let twenty_three = constant(fb, 23)?;
    let field = fb.binary(BinOp::ShiftRightLogical, largest, twenty_three)?;
    let floor = constant(fb, 111)?;
    let field = fb.glsl(GlslOp::UMax, &[field, floor])?;
    let e = fb.binary(BinOp::ISub, field, floor)?;
    // `2^(24 - e)`, or `2^(25 - e)` where the mantissas round half up: the `f32` of biased
    // exponent `151 - e` (`152 - e`).
    let top_bias = constant(fb, if half_up { 152 } else { 151 })?;
    let scale_of = |fb: &mut FunctionBuilder<'_>, e: SValue| -> BResult<SValue> {
        let biased = fb.binary(BinOp::ISub, top_bias, e)?;
        let scale = fb.binary(BinOp::ShiftLeftLogical, biased, twenty_three)?;
        fb.convert(ConvOp::Bitcast, scale, f)
    };
    let one = constant(fb, 1)?;
    // A mantissa: the clamped channel `bits` times `scale`, toward zero, then where `half_up` its
    // half's bit added and shifted out.
    let mantissa = |fb: &mut FunctionBuilder<'_>, bits: SValue, scale: SValue| -> BResult<SValue> {
        let v = fb.convert(ConvOp::Bitcast, bits, f)?;
        let scaled = fb.binary(BinOp::FMul, v, scale)?;
        let m = fb.convert(ConvOp::ConvertFToU, scaled, u)?;
        match half_up {
            true => {
                let m = fb.binary(BinOp::IAdd, m, one)?;
                fb.binary(BinOp::ShiftRightLogical, m, one)
            }
            false => Ok(m),
        }
    };
    let mut scale = scale_of(fb, e)?;
    let e = match half_up {
        // The largest channel's mantissa rounded to 512 moves the exponent up (never past 31:
        // 65408 is 511 under it).
        true => {
            let m = mantissa(fb, largest, scale)?;
            let nine = constant(fb, 9)?;
            let carry = fb.binary(BinOp::ShiftRightLogical, m, nine)?;
            let e = fb.binary(BinOp::IAdd, e, carry)?;
            scale = scale_of(fb, e)?;
            e
        }
        false => e,
    };
    let most = constant(fb, 0x1ff)?;
    let exponent_at = constant(fb, 27)?;
    let mut word = fb.binary(BinOp::ShiftLeftLogical, e, exponent_at)?;
    for (c, bits) in clamped.into_iter().enumerate() {
        let m = mantissa(fb, bits, scale)?;
        let m = fb.glsl(GlslOp::UMin, &[m, most])?;
        let shift = constant(fb, 9 * c as u32)?;
        let m = fb.binary(BinOp::ShiftLeftLogical, m, shift)?;
        word = fb.binary(BinOp::BitwiseOr, word, m)?;
    }
    Ok(word)
}

/// The estimated words of a write's conversion by storage class `class` on four lanes: an 8-bit
/// sRGB format's codes ([`srgb_codes`]), an `RGB9E5Float` word ([`shared_exponent_word`]) or two
/// planes' codes and the second's write ([`planes_write`]), none for the other classes' swizzles,
/// which the write's base estimate covers.
pub(crate) fn class_write_words(class: StorageImageClass) -> u32 {
    match class {
        StorageImageClass::SrgbEncode | StorageImageClass::SrgbEncodeBgra => SRGB_WRITE_WORDS,
        StorageImageClass::SharedExponentBits => SHARED_EXPONENT_WORDS,
        StorageImageClass::Planes(PlaneStore::Codes) => PLANES_WORDS,
        StorageImageClass::Planes(PlaneStore::Converted(..)) => PLANES_WORDS + CONVERTED_WORDS,
        StorageImageClass::Planes(PlaneStore::Encoded(..)) => {
            PLANES_WORDS + CONVERTED_WORDS + ENCODED_WORDS
        }
        _ => 0,
    }
}

/// The words of [`planes_write`] beside its first write, at most: the chroma plane's element, its
/// load and its write, and the lanes' extracts and the two texels' composites.
const PLANES_WORDS: u32 = 32 + 3 * 5 + 2 * 7;

/// The words of a converted write's codes (`pipeline::plane_texels`), at most: the three steps
/// (six instructions each), the luma row split in two (sixteen), the two chroma rows (seven each),
/// the three codes over 255 (three each), and the constants.
const CONVERTED_WORDS: u32 = (3 * 6 + 16 + 2 * 7 + 3 * 3) * 6 + 30 * 4;

/// The words an encoded write's codes add, at most: each step's knots (nine halvings of six
/// instructions, and about forty for its two divisions), and the table of 513 knots.
const ENCODED_WORDS: u32 = 3 * (9 * 6 + 40) * 5 + 5 * 513;

/// Whether a slot declared `decl` writes the planes of an `_sRGB` texture, whose codes the sRGB
/// curve's knots encode.
pub(super) fn encodes_planes(decl: ImageDecl) -> bool {
    matches!(
        decl.class,
        StorageImageClass::Planes(PlaneStore::Encoded(..))
    )
}

/// The words of [`shared_exponent_word`], at most: three channels' extract, clamp and mantissa
/// (about twelve instructions each), the exponent's six, the word's placement, and the constants.
pub(crate) const SHARED_EXPONENT_WORDS: u32 = 3 * 12 * 6 + 8 * 6 + 3 * 6 + 12 * 4;

/// `a && b`, or `b` alone.
fn and(fb: &mut FunctionBuilder<'_>, a: Option<SValue>, b: SValue) -> BResult<SValue> {
    match a {
        Some(a) => fb.binary(BinOp::LogicalAnd, a, b),
        None => Ok(b),
    }
}

/// The type of a lane of a texel of class `texel`, and the bits of its 1.
fn lane(fb: &mut FunctionBuilder<'_>, texel: TexelClass) -> BResult<(TypeId, u64)> {
    Ok(match texel {
        TexelClass::Float => (fb.f32_ty()?, u64::from(1.0f32.to_bits())),
        TexelClass::Sint => (
            fb.module().ty(SType::Int {
                width: 32,
                signed: true,
            })?,
            1,
        ),
        // A `ulong` slot's image is `RG32` unsigned.
        TexelClass::Uint | TexelClass::Uint64 => (fb.uint_ty(32)?, 1),
    })
}

/// Metal's out-of-bounds texel of a read of `decl` through `image`, as the image's `vec4`: zero,
/// with an alpha of 1 where `alpha` asks for the bound format's and it has none, else 0: a slot's
/// `OutOfBoundsAlpha` specialization says so, and a heap element's handle-table flag, which its
/// `flagged` handle carries. A depth read takes its first component, 0.
pub(super) fn out_of_bounds_texel(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    decl: &ImageDecl,
    image: &ImageRef,
    alpha: bool,
    flagged: Option<HeapFlags>,
) -> BResult<SValue> {
    // An extended-range slot's out-of-bounds texel is Metal's value, selected after the decode.
    let (elem, one) = lane(fb, decl.held_class())?;
    let ty = fb.vec_of(elem, 4)?;
    if !alpha {
        let z = fb.module().constant(Constant::Null { ty })?;
        return fb.module().const_value(z);
    }
    let spec = match *image {
        // The format's missing alpha is the resource ID's word's.
        ImageRef::Slot(index) => {
            let (_, word) = identity_id(cx, fb, index)?;
            let bit = u32s(
                fb,
                1,
                crate::metal::resource_word::TextureWord::OUT_OF_BOUNDS_ALPHA_ONE,
            )?;
            let set = fb.binary(BinOp::BitwiseAnd, word, bit)?;
            let zero = u32s(fb, 1, 0)?;
            fb.binary(BinOp::INotEqual, set, zero)?
        }
        ImageRef::Heap { .. } => match flagged {
            Some(h) => heap_alpha_one(fb, h)?,
            None => {
                return Err(cx.fail("a heap read's alpha without the handle's flag"));
            }
        },
    };
    let zero = splat(fb, elem, 1, 0)?;
    let one = splat(fb, elem, 1, one)?;
    let alpha = fb.select(spec, one, zero)?;
    fb.composite_construct(ty, &[zero, zero, zero, alpha])
}

/// The `{T, i8}` value of `texel` with status word 0, Metal's for a resident access, or the texel
/// itself where `result` is no such struct.
pub(crate) fn with_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    result: &crate::spirv::ids::DemoteTy,
    texel: SValue,
) -> BResult<SValue> {
    let Some(ty) = crate::lower::arith::spirv_type(fb.module(), result)? else {
        return Err(cx.fail("a texel result without a lowered type"));
    };
    match fb.module().types().get(ty)? {
        SType::Struct { .. } => {
            let word = u32s(fb, 1, 0)?;
            fb.composite_construct(ty, &[texel, word])
        }
        _ => Ok(texel),
    }
}

fn read(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, r: &Read) -> BResult<SValue> {
    let texel = read_texel(cx, fb, r)?;
    with_word(cx, fb, &r.result, texel)
}

/// Under the identity domains, read `r` of a sampled cube or cube array slot or heap element, a
/// depth one's included, whose element `img` (declared `decl`) is the texture's cube view
/// (`slot::samples_cube_element`): the texel `(x, y)` of face `f` (of cube `c`) at level `l` is
/// the sample of that view, a depth one's depth its first component, through element 0 of its
/// numeric type's sampler array (`slot::face_sampler_use`), the default sampler (nearest, every
/// level: docs/RESOURCE-ID.md), at the direction of the texel's centre and at the explicit level
/// `l`. On face `f` the centre is `(sc, tc) = ((2x + 1 − w) / w, (2y + 1 − h) / h)`, inside
/// `(−1, 1)`, and the direction is Vulkan's cube map face selection read backwards, the table
/// Metal's faces share (`m` = 1 on an even face, −1 on an odd one): `(m, −tc, −m·sc)` on ±X,
/// `(sc, m, m·tc)` on ±Y and `(m·sc, −tc, m)` on ±Z. Its major axis is the face's, at magnitude
/// 1 with the others below it, so the sample's `(s, t)` on that face is the texel's centre, half
/// a texel inside its cell, and the nearest texel is the read's. The numerator is an exact
/// integer, so the centre rounds once. A sample clamps every operand, so the read tests each one:
/// `x` and `y` below the extent at `l`, `f` below 6, `c` below the cube count and `l` below the
/// level count. The sample's level is `l` clamped below the count, as its size query's is. With
/// whether the read is inside the texture.
fn cube_face_texel(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    r: &Read,
    decl: &ImageDecl,
    img: SValue,
) -> BResult<(SValue, SValue)> {
    let (Some(face), Some(level)) = (r.at.face, r.level) else {
        return Err(cx.fail("a cube element's read without its face or level"));
    };
    let plane = cx.operand(fb, r.at.plane)?;
    let face = cx.operand(fb, face)?;
    let level = cx.operand(fb, level)?;
    let cube = match r.at.layer {
        Some(c) => Some(cx.operand(fb, c)?),
        None => None,
    };
    // The operands' test, against the element's level count and its size at the level.
    let levels = fb.query(ImageQuery::Levels, img)?;
    let mut inb = fb.binary(BinOp::ULessThan, level, levels)?;
    let at = clamp_below(fb, level, levels, 1)?;
    let size = fb.query(ImageQuery::SizeLod(at), img)?;
    let extent = match decl.arrayed {
        true => fb.vector_shuffle(size, size, &[0, 1])?,
        false => size,
    };
    let lt = fb.binary(BinOp::ULessThan, plane, extent)?;
    let ok = fb.unary(UnOp::All, lt)?;
    inb = fb.binary(BinOp::LogicalAnd, inb, ok)?;
    let six = u32s(fb, 1, 6)?;
    let ok = fb.binary(BinOp::ULessThan, face, six)?;
    inb = fb.binary(BinOp::LogicalAnd, inb, ok)?;
    if let Some(c) = cube {
        let cubes = fb.composite_extract(size, &[2])?;
        let ok = fb.binary(BinOp::ULessThan, c, cubes)?;
        inb = fb.binary(BinOp::LogicalAnd, inb, ok)?;
    }
    // The texel's centre on the face: `2x + 1 − w` over `w` (a nil element's extent of 0 divides
    // by 1, its read out of bounds).
    let f = fb.f32_ty()?;
    let f2 = fb.vec_of(f, 2)?;
    let one = u32s(fb, 2, 1)?;
    let twice = fb.binary(BinOp::IAdd, plane, plane)?;
    let odd = fb.binary(BinOp::IAdd, twice, one)?;
    let numerator = fb.binary(BinOp::ISub, odd, extent)?;
    let numerator = fb.convert(ConvOp::ConvertSToF, numerator, f2)?;
    let width = fb.glsl(GlslOp::UMax, &[extent, one])?;
    let width = fb.convert(ConvOp::ConvertUToF, width, f2)?;
    let centre = fb.binary(BinOp::FDiv, numerator, width)?;
    let sc = fb.composite_extract(centre, &[0])?;
    let tc = fb.composite_extract(centre, &[1])?;
    // The direction on face `f`: its axis `f >> 1`, its sign `m` by `f & 1`.
    let one = u32s(fb, 1, 1)?;
    let zero = u32s(fb, 1, 0)?;
    let odd = fb.binary(BinOp::BitwiseAnd, face, one)?;
    let even = fb.binary(BinOp::IEqual, odd, zero)?;
    let (plus, minus) = (f32s(fb, 1, 1.0)?, f32s(fb, 1, -1.0)?);
    let m = fb.select(even, plus, minus)?;
    let msc = fb.binary(BinOp::FMul, m, sc)?;
    let mtc = fb.binary(BinOp::FMul, m, tc)?;
    let ntc = fb.unary(UnOp::FNegate, tc)?;
    let nmsc = fb.unary(UnOp::FNegate, msc)?;
    let f3 = fb.vec_of(f, 3)?;
    let x_face = fb.composite_construct(f3, &[m, ntc, nmsc])?;
    let y_face = fb.composite_construct(f3, &[sc, m, mtc])?;
    let z_face = fb.composite_construct(f3, &[msc, ntc, m])?;
    let axis = fb.binary(BinOp::ShiftRightLogical, face, one)?;
    let on_x = fb.binary(BinOp::IEqual, axis, zero)?;
    let on_y = fb.binary(BinOp::IEqual, axis, one)?;
    let yz = fb.select(on_y, y_face, z_face)?;
    let direction = fb.select(on_x, x_face, yz)?;
    let coord = match cube {
        Some(c) => {
            let c = fb.convert(ConvOp::ConvertUToF, c, f)?;
            let f4 = fb.vec_of(f, 4)?;
            fb.composite_construct(f4, &[direction, c])?
        }
        None => direction,
    };
    // Element 0 of the use's sampler array, the default sampler.
    let samplers = crate::lower::sampler::sampler_array(cx, super::slot::face_sampler_use(decl))?;
    let base = fb.module().global_value(samplers)?;
    let p = fb.access_chain(base, &[zero])?;
    let sampler = fb.load(p, MemAccess::default())?;
    let lod = fb.convert(ConvOp::ConvertUToF, at, f)?;
    let ops = ImageOperands {
        lod: Some(lod),
        ..ImageOperands::default()
    };
    let si = fb.sampled_image(img, sampler)?;
    let texel = fb.sample(si, coord, None, false, &ops)?;
    Ok((texel, inb))
}

/// The device's texel `texel` (a `vec4` of `f32`) of read `r` of an image of `decl`, a `float`
/// sampled colour one, as Metal reads it where the texture's word names an extended-range format
/// held as UNORM codes (`extended_unorm`): each channel by its code. A storage image's, a depth
/// texture's, a texture buffer's, another class's and a slot's held raw (`ImageDecl::extended`) are
/// `texel`.
fn extended_texel(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (r, decl): (&Read, &ImageDecl),
    texel: SValue,
    in_range: Option<super::extended_unorm::InRange<'_>>,
) -> BResult<SValue> {
    use super::extended_unorm::{self as xr, Lanes, Word};
    let held = decl.usage == ImageUsage::Sampled
        && decl.texel == TexelClass::Float
        && !r.depth
        && decl.dim != Dim::Buffer
        && decl.extended.is_none();
    if !held {
        return Ok(texel);
    }
    let word = match r.image {
        ImageRef::Slot(index) => Word::Slot(index),
        ImageRef::Heap { handle, .. } => {
            Word::Heap(crate::lower::access::handle::heap_value(cx, fb, handle)?)
        }
    };
    xr::decoded(
        cx,
        fb,
        word,
        texel.into(),
        (Lanes::Texel, xr::Source::Texel),
        r.texel.is_half(),
        in_range,
    )
}

/// Whether an image of `decl` may hold a 4:2:2 texture's bytes (`super::chroma`): a `float` 2D
/// sampled image, not an array, multisampled, or a slot's raw extended-range variant, that read `r`
/// reads as a colour texture.
fn chroma_image(decl: &ImageDecl, r: &Read) -> bool {
    decl.usage == ImageUsage::Sampled
        && decl.texel == TexelClass::Float
        && decl.dim == Dim::D2
        && !decl.arrayed
        && !decl.multisampled
        && !r.depth
        && decl.extended.is_none()
}

/// Whether a sampled read the device's robustness bounds is inside image `img`: its level below
/// the level count (where it has one), its coordinate `coord` (`n` lanes) below the size at that
/// level, and its sample below the sample count.
fn unchecked_in_range(
    fb: &mut FunctionBuilder<'_>,
    img: SValue,
    (coord, n): (SValue, u8),
    level: Option<SValue>,
    sample: Option<SValue>,
) -> BResult<SValue> {
    let mut ok = None;
    let size = match level {
        Some(l) => {
            let levels = fb.query(ImageQuery::Levels, img)?;
            ok = Some(fb.binary(BinOp::ULessThan, l, levels)?);
            // A size query's level must be the image's.
            let clamped = clamp_below(fb, l, levels, 1)?;
            fb.query(ImageQuery::SizeLod(clamped), img)?
        }
        None => fb.query(ImageQuery::Size, img)?,
    };
    let lt = fb.binary(BinOp::ULessThan, coord, size)?;
    let inside = if n == 1 { lt } else { fb.unary(UnOp::All, lt)? };
    let mut ok = and(fb, ok, inside)?;
    if let Some(s) = sample {
        let samples = fb.query(ImageQuery::Samples, img)?;
        let within = fb.binary(BinOp::ULessThan, s, samples)?;
        ok = fb.binary(BinOp::LogicalAnd, ok, within)?;
    }
    Ok(ok)
}

/// The texel of read `r`: where its handle may name a padded plane ([`padded_test`]), the plane's
/// codes through its unsigned image, decoded, in one arm and the read of any other texture in the
/// other.
fn read_texel<'c>(cx: &mut EmitCx<'c>, fb: &mut FunctionBuilder<'_>, r: &Read) -> BResult<SValue> {
    if let Some(words) = super::memory_words::of(cx, fb, &r.image)? {
        return words.read(cx, fb, &r.at);
    }
    if let Some(test) = words_test(cx, fb, r.image)? {
        let words: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
            let texel = read_as(cx, fb, r, View::Words)?;
            Ok(ArmEnd::FallThrough(vec![texel]))
        });
        let own: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
            let texel = read_as(cx, fb, r, View::Own)?;
            Ok(ArmEnd::FallThrough(vec![texel]))
        });
        let merged = fb.if_(cx, test, words, Some(own))?.0;
        return match merged[..] {
            [texel] => Ok(texel),
            _ => Err(cx.fail("missing `ulong` read")),
        };
    }
    let Some(test) = padded_test(cx, fb, r.image)? else {
        return read_as(cx, fb, r, View::of(r.extended.is_some()));
    };
    // The code an out-of-bounds fetch reads is not Metal's texel there, so the shader selects it.
    let mut raw = r.clone();
    raw.extended = Some(crate::metal::format::ExtendedRange::Rg10X12);
    raw.check = super::ReadCheck::Shader;
    let codes: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        Ok(ArmEnd::FallThrough(vec![read_as(
            cx,
            fb,
            &raw,
            View::Padded,
        )?]))
    });
    let plain: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        Ok(ArmEnd::FallThrough(vec![read_as(
            cx,
            fb,
            r,
            View::of(r.extended.is_some()),
        )?]))
    });
    let merged = fb.if_(cx, test, codes, Some(plain))?.0;
    match merged[..] {
        [texel] => Ok(texel),
        _ => Err(cx.fail("missing plane read")),
    }
}

/// The texel of read `r` through view `through` of the image it names.
fn read_as<'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    r: &Read,
    through: View,
) -> BResult<SValue> {
    // A two-plane 3D texture's read takes its first texel ([`planes_volume`]).
    let volume = decl_of(cx, &r.image).is_some_and(|d| planes_volume(&d));
    // A storage read's level is its level views'; a sampled read's, its `Lod`.
    let (view, lod) = if r.level_views {
        (r.level.filter(|_| !volume), None)
    } else {
        (None, r.level)
    };
    let Loaded {
        decl,
        img,
        within,
        flagged,
    } = image_as(cx, fb, &r.image, view, through)?;
    // A sampled cube's element is its cube view, whose read samples it ([`cube_face_texel`]),
    // checked in the shader; selection gives such a read no other form.
    if decl.dim == Dim::Cube {
        let other = !r.checked()
            || volume
            || r.through.is_some()
            || r.sample.is_some()
            || r.level_views
            || r.srgb_codes
            || r.extended.is_some();
        if other {
            return Err(cx.fail("a cube element's read of another form"));
        }
        let (texel, inb) = cube_face_texel(cx, fb, r, &decl, img)?;
        let texel = extended_texel(cx, fb, (r, &decl), texel, None)?;
        let oob = out_of_bounds_texel(cx, fb, &decl, &r.image, r.alpha, flagged)?;
        let texel = fb.select(inb, texel, oob)?;
        return from_image(fb, &decl, r.texel, texel);
    }
    let plain = match (volume, r.through) {
        (true, _) => Some(u32s(fb, coord_len(&decl), 0)?),
        (false, None) => Some(coordinate(cx, fb, &decl, &r.at)?),
        (false, Some(_)) => None,
    };
    let mut level = match (lod, volume) {
        (Some(_), true) => Some(u32s(fb, 1, 0)?),
        (Some(l), false) => Some(cx.operand(fb, l)?),
        (None, _) => None,
    };
    let mut sample = match r.sample {
        Some(s) => Some(cx.operand(fb, s)?),
        None => None,
    };
    let sampled = decl.usage == ImageUsage::Sampled;
    // A read through a sampler is addressed by the sampler's state (`through::address`): its level
    // and plane coordinate are the image's, so only its layer or sample index can be out of
    // bounds as a plain read's; past its level or layer it hands back zero, and outside on a
    // border axis the border texel.
    let (mut coord, through) = match (plain, r.through) {
        (Some(c), _) => (c, None),
        (None, Some(t)) => {
            let state = through::state(cx, fb, t.sampler)?;
            let a = through::address(cx, fb, (&decl, img), r, level, &state)?;
            level = a.level;
            (a.coord, Some((state, a)))
        }
        (None, None) => return Err(cx.fail("a read without its coordinate")),
    };
    // Whether every operand of the access is in range: under the shader's check, each operand is
    // then clamped into the image so the access stays inside it. A read through a sampler is
    // tested as it accesses, with its addressed coordinate against the size at its level, so only
    // its layer or sample index can fail.
    let mut in_range = None;
    if r.checked() && !volume {
        let size = match (&through, level) {
            // The size at the level the read through a sampler accesses, which is the image's.
            (Some((_, a)), _) => a.size,
            (None, Some(l)) if sampled => {
                let levels = fb.query(ImageQuery::Levels, img)?;
                let ok = fb.binary(BinOp::ULessThan, l, levels)?;
                in_range = Some(and(fb, in_range, ok)?);
                // A size query's level must be the image's, so it reads the clamped one.
                let clamped = clamp_below(fb, l, levels, 1)?;
                level = Some(clamped);
                fb.query(ImageQuery::SizeLod(clamped), img)?
            }
            (None, _) => fb.query(ImageQuery::Size, img)?,
        };
        let n = coord_len(&decl);
        let lt = fb.binary(BinOp::ULessThan, coord, size)?;
        let ok = if n == 1 { lt } else { fb.unary(UnOp::All, lt)? };
        in_range = Some(and(fb, in_range, ok)?);
        coord = clamp_below(fb, coord, size, n)?;
        if let Some(s) = sample {
            let samples = fb.query(ImageQuery::Samples, img)?;
            let ok = fb.binary(BinOp::ULessThan, s, samples)?;
            in_range = Some(and(fb, in_range, ok)?);
            sample = Some(clamp_below(fb, s, samples, 1)?);
        }
    }
    // A level the bound texture lacks is out of bounds whatever the device's robustness: the
    // element read is another level's view, or a neutral.
    let within = if r.level_views {
        let Some(within) = within else {
            return Err(cx.fail("a level-view read of a slot without level views"));
        };
        Some(within)
    } else {
        None
    };
    // Where the shader selects Metal's out-of-bounds texel: under its check, and past a level-view
    // read's level count.
    let inb = match (r.checked(), within) {
        (true, Some(w)) => Some(and(fb, in_range, w)?),
        (true, None) => in_range,
        (false, w) => w,
    };
    let ops = ImageOperands {
        lod: level,
        sample,
        ..ImageOperands::default()
    };
    // A storage read takes the function's coherence, or a device-coherent texture's; a sampled
    // image is read-only to the function, so a device-coherent texture's alone.
    let mem = if sampled {
        r.coherent.unwrap_or_default().fetched()
    } else {
        texel_memory(cx, fb, (&r.image, false), r.coherent)?
    };
    // An own-pixel slot's fetch reads the pass's input attachment where its word says so
    // (`fragment::input`), the element's texel elsewhere.
    let in_place = match r.image {
        ImageRef::Slot(index) if sampled => {
            (cx.plan.families.texture.in_place.get(&index)).map(|colors| (index, colors.clone()))
        }
        _ => None,
    };
    let texel = match (sampled, in_place) {
        (true, Some((index, colors))) => {
            let word = in_place_word(cx, fb, index)?;
            let fetch = move |fb: &mut FunctionBuilder<'_>| fb.fetch_ordered(img, coord, &ops, mem);
            crate::lower::fragment::input::slot_texel(cx, fb, (word, &colors), fetch)?
        }
        (true, None) => fb.fetch_ordered(img, coord, &ops, mem)?,
        (false, _) => fb.read(img, coord, &ops, mem)?,
    };
    // A texel held as one word, as the two words of `RG32` it is.
    let texel = match decl.whole_words() {
        true => word_texel(fb, texel)?,
        false => texel,
    };
    // A read the device's robustness bounds is answered zero out of bounds, which is Metal's texel
    // only where the texel is the image's own: a decode of it, or of texels beside it, tests the
    // read's operands itself, in its own arm.
    let bounds = (!r.checked() && through.is_none() && sampled && !volume).then(|| {
        let n = coord_len(&decl);
        move |fb: &mut FunctionBuilder<'_>| unchecked_in_range(fb, img, (coord, n), level, sample)
    });
    // A 4:2:2 texture's texel: its bytes decoded as Metal reads them, where the function decodes
    // its texture (`super::chroma`).
    let texel = match sampled && !volume && sample.is_none() && chroma_image(&decl, r) {
        true => {
            let bound = match r.image {
                ImageRef::Slot(index) => super::chroma::Bound::Slot(index),
                ImageRef::Heap { handle, .. } => super::chroma::Bound::Handle(handle),
            };
            let texel = super::chroma::read(cx, fb, (bound, img), (coord, &ops), texel, bounds)?;
            // A texture held as its planes: the texel converted from both, where the function
            // converts its texture (`super::planes`).
            super::planes::read(cx, fb, bound, (coord, &ops), texel, bounds)?
        }
        false => texel,
    };
    // An extended-range texel's value: a texture held as UNORM codes mapped where its word names
    // one, a slot's raw code decoded, before Metal's out-of-bounds texel is selected.
    let bounds = bounds.map(|f| Box::new(f) as super::extended_unorm::InRange<'_>);
    let texel = extended_texel(cx, fb, (r, &decl), texel, bounds)?;
    let texel = match r.extended {
        Some(form) => {
            let half = r.texel.conv == TexelConv::F16;
            crate::lower::arith::extended_range::decode(fb, form, texel, half)?
        }
        None => texel,
    };
    let texel = match inb {
        Some(inb) => {
            let oob = match (r.image, r.extended) {
                // Neither padded plane has an alpha, whatever the handle's flag.
                (ImageRef::Heap { .. }, Some(_)) => {
                    crate::lower::arith::extended_range::per_lane_f(fb, [0.0, 0.0, 0.0, 1.0])?
                }
                _ => out_of_bounds_texel(cx, fb, &decl, &r.image, r.alpha, flagged)?,
            };
            fb.select(inb, texel, oob)?
        }
        None => texel,
    };
    // A texture buffer's texel through its entry of the swizzle table, a `ulong`'s as its words.
    let texel = match r.by_entry {
        true => {
            let entry = super::swizzles::entry(cx, fb, r.image)?;
            super::swizzles::applied(fb, texel, entry)?
        }
        false => texel,
    };
    let texel = from_image(fb, &decl, r.texel, texel)?;
    // A read through a sampler's border texel, and its zero past its level or layer.
    match &through {
        Some((state, a)) => through::finish(cx, fb, r, (state, a), texel, None),
        None => Ok(texel),
    }
}

/// Write `w`: where its handle names a texture stored through a view of another format
/// (`super::alias`), the texel as that stores it, else as [`write_plain`] does.
fn write<'c>(cx: &mut EmitCx<'c>, fb: &mut FunctionBuilder<'_>, w: &Write) -> BResult<()> {
    if let Some(words) = super::memory_words::of(cx, fb, &w.image)? {
        let v = cx.operand(fb, w.value)?;
        return words.write(cx, fb, (&w.at, v));
    }
    if let Some(test) = words_test(cx, fb, w.image)? {
        let words: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
            write_as(cx, fb, w, View::Words)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        let own: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
            write_as(cx, fb, w, View::Own)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(cx, test, words, Some(own))?;
        return Ok(());
    }
    let Some((h, test)) = super::alias::test(cx, fb, w)? else {
        return write_plain(cx, fb, w);
    };
    let aliased: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        super::alias::write(cx, fb, w, h)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    let plain: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        write_plain(cx, fb, w)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(cx, test, aliased, Some(plain))?;
    Ok(())
}

/// Write `w`: a padded plane's codes through its unsigned image where its handle names one
/// ([`padded_test`]), else the texel as any other texture stores it.
fn write_plain<'c>(cx: &mut EmitCx<'c>, fb: &mut FunctionBuilder<'_>, w: &Write) -> BResult<()> {
    let Some(test) = padded_test(cx, fb, w.image)? else {
        return write_as(cx, fb, w, View::of(w.extended.is_some()));
    };
    let mut raw = w.clone();
    raw.extended = Some(crate::metal::format::ExtendedRange::Rg10X12);
    let codes: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        write_as(cx, fb, &raw, View::Padded)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    let plain: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        write_as(cx, fb, w, View::of(w.extended.is_some()))?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(cx, test, codes, Some(plain))?;
    Ok(())
}

/// Write `w` through view `view` of the image it names.
fn write_as(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    w: &Write,
    view: View,
) -> BResult<()> {
    let loaded = image_as(cx, fb, &w.image, w.level, view)?;
    write_texel(cx, fb, w, loaded)
}

/// Heap image `image` as its group declares it, at level `level`.
pub(super) fn image_loaded(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    image_ref: &ImageRef,
    level: Option<ValueId>,
) -> BResult<Loaded> {
    image(cx, fb, image_ref, level)
}

/// Write `w` through image `loaded`, whose declaration converts the texel.
pub(super) fn write_texel(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    w: &Write,
    loaded: Loaded,
) -> BResult<()> {
    let Loaded {
        decl, img, within, ..
    } = loaded;
    let coord = coordinate(cx, fb, &decl, &w.at)?;
    // A two-plane 3D texture's write stores level 0's texel `(x, y)` of its first slice, and
    // nothing past the level's width or height or at another level ([`planes_volume`]).
    let volume = match planes_volume(&decl) {
        true => Some(volume_write(cx, fb, img, coord, w.level)?),
        false => None,
    };
    let coord = volume.map_or(coord, |(at, _)| at);
    let v = cx.operand(fb, w.value)?;
    // An extended-range texel's raw code, encoded as Metal writes it.
    let texel = match w.extended {
        Some(form) => crate::lower::arith::extended_range::encode(fb, form, v)?,
        None => to_image(fb, &decl, (w.texel, w.half_up), v)?,
    };
    // An integer texel's lanes, saturated to the format's channels as Metal stores them.
    let texel = saturated(cx, fb, &decl, (w.saturate, w.texel), texel)?;
    let mem = texel_memory(cx, fb, (&w.image, true), w.coherent)?;
    if let StorageImageClass::Planes(store) = decl.class {
        return planes_write(cx, fb, w, store, (img, within), (coord, texel), mem);
    }
    if let Some((_, stored)) = volume {
        let mut cond = stored;
        if let Some(within) = within {
            cond = fb.binary(BinOp::LogicalAnd, cond, within)?;
        }
        let then: ArmFn<'_, ()> = Box::new(move |fb, _| {
            fb.write(img, coord, texel, &ImageOperands::default(), mem)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(&mut (), cond, then, None)?;
        return Ok(());
    }
    if !w.guard {
        // A write at a level the texture lacks is dropped.
        let Some(cond) = within else {
            return fb.write(img, coord, texel, &ImageOperands::default(), mem);
        };
        let then: ArmFn<'_, ()> = Box::new(move |fb, _| {
            fb.write(img, coord, texel, &ImageOperands::default(), mem)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(&mut (), cond, then, None)?;
        return Ok(());
    }
    let n = coord_len(&decl);
    let size = fb.query(ImageQuery::Size, img)?;
    let lt = fb.binary(BinOp::ULessThan, coord, size)?;
    let mut inb = if n == 1 { lt } else { fb.unary(UnOp::All, lt)? };
    if let Some(within) = within {
        inb = fb.binary(BinOp::LogicalAnd, inb, within)?;
    }
    let then: ArmFn<'_, ()> = Box::new(move |fb, _| {
        fb.write(img, coord, texel, &ImageOperands::default(), mem)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), inb, then, None)?;
    Ok(())
}

/// The write of `texel` at `coord` of a slot's texture held as its two planes
/// (`StorageImageClass::Planes`): its luma code through `luma`, the first of the run of level
/// elements the slot's `PushField::TextureLevelBase` names, and its chroma codes through the next.
/// Dropped at a level the texture lacks (`within` false, and so for nil), and outside it where the
/// shader checks (`Write::guard`).
fn planes_write(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    w: &Write,
    store: PlaneStore,
    (luma, within): (SValue, Option<SValue>),
    (coord, texel): (SValue, SValue),
    mem: TexelMemory,
) -> BResult<()> {
    let ImageRef::Slot(index) = w.image else {
        return Err(cx.fail("two planes written through a handle"));
    };
    let slot = cx.plan.families.texture.slots.get(&index).map(|s| s.slot);
    let global = cx.decl.families.texture.images.get(&index).copied();
    let (Some(slot), Some((array, _))) = (slot, global) else {
        return Err(cx.fail(format!("texture slot {index} is not declared")));
    };
    let array = fb.module().global_value(array)?;
    let first = cx.push_field(fb, crate::pipeline::sym::PushField::TextureLevelBase(slot))?;
    let one = u32s(fb, 1, 1)?;
    let next = fb.binary(BinOp::IAdd, first, one)?;
    let element = fb.access_chain(array, &[next])?;
    let chroma = fb.load(element, MemAccess::default())?;
    let knots = match (store, cx.decl.families.texture.knots) {
        (PlaneStore::Encoded(..), Some(knots)) => Some(fb.module().global_value(knots)?),
        (PlaneStore::Encoded(..), None) => {
            return Err(cx.fail("the sRGB curve's knots are not declared"))
        }
        _ => None,
    };
    let texels = crate::pipeline::plane_texels(fb, store, knots, texel)?;
    let mut cond = within;
    if w.guard {
        let size = fb.query(ImageQuery::Size, luma)?;
        let lt = fb.binary(BinOp::ULessThan, coord, size)?;
        let inside = fb.unary(UnOp::All, lt)?;
        cond = Some(and(fb, cond, inside)?);
    }
    let writes = move |fb: &mut FunctionBuilder<'_>| -> BResult<()> {
        for (plane, texel) in [luma, chroma].into_iter().zip(texels) {
            fb.write(plane, coord, texel, &ImageOperands::default(), mem)?;
        }
        Ok(())
    };
    let Some(cond) = cond else {
        return writes(fb);
    };
    let then: ArmFn<'_, ()> = Box::new(move |fb, _| {
        writes(fb)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), cond, then, None)?;
    Ok(())
}

/// A two-plane 3D texture's write at `coord` of level `level` ([`planes_volume`]): the coordinate
/// of texel `(x, y)` of its first slice, and whether Metal stores it there (`x` and `y` within the
/// level, which `img` is, and the level 0).
fn volume_write(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    img: SValue,
    coord: SValue,
    level: Option<ValueId>,
) -> BResult<(SValue, SValue)> {
    let size = fb.query(ImageQuery::Size, img)?;
    let lt = fb.binary(BinOp::ULessThan, coord, size)?;
    let in_x = fb.composite_extract(lt, &[0])?;
    let in_y = fb.composite_extract(lt, &[1])?;
    let mut stored = fb.binary(BinOp::LogicalAnd, in_x, in_y)?;
    if let Some(l) = level {
        let l = cx.operand(fb, l)?;
        let zero = u32s(fb, 1, 0)?;
        let first = fb.binary(BinOp::IEqual, l, zero)?;
        stored = fb.binary(BinOp::LogicalAnd, stored, first)?;
    }
    let zeros = u32s(fb, 3, 0)?;
    let at = fb.vector_shuffle(coord, zeros, &[0, 1, 5])?;
    Ok((at, stored))
}

/// The texel operands of a storage-image read or (`store`) a write of `image`: the access's own
/// coherence where it has one (`coherent`, a device-coherent texture's: [`super::Read::coherent`]),
/// else the function's (`sync::memory_model`), and, for a volatile image under the Vulkan model,
/// `VolatileTexel` ([`super::volatile_texel`]).
fn texel_memory(
    cx: &EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (image, store): (&ImageRef, bool),
    coherent: Option<Coherence>,
) -> BResult<TexelMemory> {
    let coherence =
        coherent.unwrap_or_else(|| crate::lower::sync::memory_model::coherence(cx.plan));
    coherence.texel(fb, store, super::volatile_texel(cx.plan, image))
}

/// `min(a, b)` of two `u32`s.
fn umin(fb: &mut FunctionBuilder<'_>, a: SValue, b: SValue) -> BResult<SValue> {
    let lt = fb.binary(BinOp::ULessThan, a, b)?;
    fb.select(lt, a, b)
}

/// The four-lane held texel of a slice element `v` of `lanes` lanes: the element's lanes, then 0
/// in every later lane, alpha included, whatever the texture's format: a 1-lane element is
/// `(v, 0, 0, 0)`, a 2-lane one `(x, y, 0, 0)`, a 4-lane one the texel. Metal leaves the channels
/// past the element undefined (`super::slice`).
fn slice_texel(fb: &mut FunctionBuilder<'_>, form: TexelForm, v: SValue) -> BResult<SValue> {
    let elem = match form.conv {
        TexelConv::F32 | TexelConv::F16 => fb.f32_ty()?,
        TexelConv::I32 | TexelConv::I16 { .. } => fb.uint_ty(32)?,
        TexelConv::U64Words => fb.uint_ty(64)?,
    };
    let ty = fb.vec_of(elem, 4)?;
    let zero = |fb: &mut FunctionBuilder<'_>| -> BResult<SValue> {
        let z = fb.module().constant(Constant::Null { ty: elem })?;
        fb.module().const_value(z)
    };
    match form.lanes {
        1 => {
            let z = zero(fb)?;
            fb.composite_construct(ty, &[v, z, z, z])
        }
        2 => {
            let x = fb.composite_extract(v, &[0])?;
            let y = fb.composite_extract(v, &[1])?;
            let z = zero(fb)?;
            fb.composite_construct(ty, &[x, y, z, z])
        }
        _ => Ok(v),
    }
}

/// Copy imageblock slice `s` to its texture: a counted loop over the block's cells, `k` the cell
/// `(k mod bw, k / bw)` of a `bw · bh` block clipped to the imageblock, whose element at the
/// field's offset is written at `coord + (x, y)`, discarded outside the texture. A cooperative
/// slice (`super::cooperative`) runs in every invocation: cells `k = lin, lin + n, ...`, `lin`
/// the invocation's index in the threadgroup and `n` the invocations that share it, then a
/// workgroup barrier over the arena, so that no invocation stores a cell before every share is
/// written. In a predicated walk it is a synchronization (`super::shared_slice`): only the
/// invocations live there take a share, Metal's threads (`n` the threads a partial threadgroup
/// runs, `EmitCx::entry_threads`, whose `lin` are the first), and every invocation reaches the
/// barrier. A cell none of Metal's threads stored is written as the workgroup's memory holds it,
/// zero from its start (`access::local`'s zeroed arena).
fn slice<'c>(cx: &mut EmitCx<'c>, fb: &mut FunctionBuilder<'_>, s: &Slice) -> BResult<()> {
    match cx.live.filter(|_| s.cooperative) {
        Some(live) => {
            let s = *s;
            let cells: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
                slice_cells(cx, fb, &s)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            fb.if_(cx, live, cells, None)?;
        }
        None => slice_cells(cx, fb, s)?,
    }
    if s.cooperative {
        let flags = crate::air::intrinsics::MemFlags {
            threadgroup_imageblock: true,
            ..Default::default()
        };
        let sem = crate::lower::sync::barrier::semantics(
            flags,
            MemoryOrder::AcquireRelease,
            memory_model(cx.plan),
        );
        fb.control_barrier(Scope::Workgroup, Scope::Workgroup, sem)?;
    }
    Ok(())
}

/// The cells of slice `s` this invocation writes ([`slice()`]): all of them, or a cooperative
/// slice's share.
fn slice_cells<'c>(cx: &mut EmitCx<'c>, fb: &mut FunctionBuilder<'_>, s: &Slice) -> BResult<()> {
    let Loaded {
        decl, img, within, ..
    } = image(cx, fb, &s.image, s.level)?;
    let origin = coordinate(cx, fb, &decl, &s.at)?;
    let (w, h) = imageblock::extent(fb)?;
    let (bw, bh) = match s.size {
        Some(v) => {
            let v = cx.operand(fb, v)?;
            let x = fb.composite_extract(v, &[0])?;
            let y = fb.composite_extract(v, &[1])?;
            (umin(fb, x, w)?, umin(fb, y, h)?)
        }
        None => (w, h),
    };
    let n = fb.binary(BinOp::IMul, bw, bh)?;
    let u = fb.uint_ty(32)?;
    let (first, step) = match s.cooperative {
        true => shares(cx, fb)?,
        false => (u32s(fb, 1, 0)?, u32s(fb, 1, 1)?),
    };
    let dims = coord_len(&decl);
    let s = *s;
    let mem = texel_memory(cx, fb, (&s.image, true), None)?;
    fb.strided(cx, (first, step), n, move |fb, cx, k| {
        let x = fb.binary(BinOp::UMod, k, bw)?;
        let y = fb.binary(BinOp::UDiv, k, bw)?;
        let cell = imageblock::cell_offset(cx, fb, x, y, s.cell_bytes)?;
        let field = u32s(fb, 1, s.field)?;
        let off = fb.binary(BinOp::IAdd, cell, field)?;
        let v = imageblock::load(cx, fb, s.leaf, off)?;
        let held = slice_texel(fb, s.texel, v)?;
        let form = TexelForm {
            conv: s.texel.conv,
            lanes: 4,
        };
        let texel = to_image(fb, &decl, (form, false), held)?;
        let texel = saturated(cx, fb, &decl, (s.saturate, form), texel)?;
        let ty = fb.vec_of(u, dims)?;
        let delta = if dims == 2 {
            fb.composite_construct(ty, &[x, y])?
        } else {
            let z = u32s(fb, 1, 0)?;
            fb.composite_construct(ty, &[x, y, z])?
        };
        let at = fb.binary(BinOp::IAdd, origin, delta)?;
        if !s.guard {
            // A level the texture lacks drops the slice.
            let Some(within) = within else {
                return fb.write(img, at, texel, &ImageOperands::default(), mem);
            };
            let then: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, _| {
                fb.write(img, at, texel, &ImageOperands::default(), mem)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            fb.if_(cx, within, then, None)?;
            return Ok(());
        }
        let size = fb.query(ImageQuery::Size, img)?;
        let lt = fb.binary(BinOp::ULessThan, at, size)?;
        let mut inb = fb.unary(UnOp::All, lt)?;
        if let Some(within) = within {
            inb = fb.binary(BinOp::LogicalAnd, inb, within)?;
        }
        let then: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, _| {
            fb.write(img, at, texel, &ImageOperands::default(), mem)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(cx, inb, then, None)?;
        Ok(())
    })
}

/// A cooperative slice's first cell and step: the invocation's index in the threadgroup and the
/// invocations that share the slice, the threads a partial threadgroup runs in a walk of partial
/// threadgroups (`EmitCx::entry_threads`), else the workgroup's.
fn shares(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<(SValue, SValue)> {
    use crate::lower::dispatch::KernelBuiltin;
    let decl: &crate::lower::emit::Declared = cx.decl;
    let Some(k) = decl.families.dispatch.kernel.as_ref() else {
        return Err(cx.fail("a cooperative slice write outside a kernel"));
    };
    let lin = k.value(fb, KernelBuiltin::ThreadIndexInThreadgroup, &mut |fb| {
        cx.push_field(fb, crate::pipeline::sym::PushField::DispatchRegion)
    })?;
    if let Some(n) = cx.entry_threads {
        return Ok((lin, n));
    }
    let threads = k.running_threads(fb)?;
    let tx = fb.composite_extract(threads, &[0])?;
    let ty_ = fb.composite_extract(threads, &[1])?;
    let tz = fb.composite_extract(threads, &[2])?;
    let txy = fb.binary(BinOp::IMul, tx, ty_)?;
    let n = fb.binary(BinOp::IMul, txy, tz)?;
    Ok((lin, n))
}

fn query(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, q: &QueryOp) -> BResult<SValue> {
    // A size query at a level answers from the image's first level ([`level_extent`]): a storage
    // slot's first level view, a sampled image's level 0.
    let storage = decl_of(cx, &q.image).is_some_and(|d| d.usage == ImageUsage::Storage);
    let Loaded { decl, img, .. } = image(cx, fb, &q.image, None)?;
    let own = query_value(cx, fb, q, (&decl, img, storage))?;
    match (q.either, &q.image) {
        (true, &ImageRef::Heap { group, handle }) => {
            let planned = cx.plan.families.texture.heap.get(&group);
            let Some(sampled) = planned.and_then(|h| h.levels) else {
                return Err(cx.fail("a heap texture's sampled view is unplanned"));
            };
            let element = heap_element_of(cx, fb, sampled, handle)?;
            let other = query_value(cx, fb, q, (&element.decl, element.img, false))?;
            fb.glsl(GlslOp::UMax, &[own, other])
        }
        _ => Ok(own),
    }
}

/// The value of query `q` of image `img` of `decl` (a storage image's where `storage`, its first
/// level's view).
fn query_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    q: &QueryOp,
    (decl, img, storage): (&ImageDecl, SValue, bool),
) -> BResult<SValue> {
    let sampled_mips =
        decl.usage == ImageUsage::Sampled && !decl.multisampled && decl.dim != Dim::Buffer;
    let n = coord_len(decl);
    // The size of the image's first level.
    let size = |fb: &mut FunctionBuilder<'_>| -> BResult<SValue> {
        match sampled_mips {
            true => {
                let zero = u32s(fb, 1, 0)?;
                fb.query(ImageQuery::SizeLod(zero), img)
            }
            false => fb.query(ImageQuery::Size, img),
        }
    };
    let level = match q.level {
        Some(l) => Some(cx.operand(fb, l)?),
        None => None,
    };
    let component = |fb: &mut FunctionBuilder<'_>, v: SValue, i: u8| -> BResult<SValue> {
        if n == 1 {
            Ok(v)
        } else {
            fb.composite_extract(v, &[u32::from(i)])
        }
    };
    let volume = q.volume && planes_volume(decl);
    Ok(match q.kind {
        // A two-plane 3D texture's depth: `⌈w / 4⌉` at its first level ([`planes_volume`]).
        QueryKind::Size { component: 2 } if volume => {
            let w = volume_width(cx, fb, q, decl, img)?;
            let three = u32s(fb, 1, 3)?;
            let w = fb.binary(BinOp::IAdd, w, three)?;
            let two = u32s(fb, 1, 2)?;
            let quarter = fb.binary(BinOp::ShiftRightLogical, w, two)?;
            match level {
                Some(l) => level_extent(fb, quarter, l)?,
                None => quarter,
            }
        }
        QueryKind::Size { component: c } => {
            let pushed = match q.image {
                ImageRef::Slot(index) => pushed_size(cx, fb, index)?,
                ImageRef::Heap { .. } => None,
            };
            let e = match (pushed, c) {
                (Some([width, _]), 0) => width,
                (Some([_, height]), 1) => height,
                _ => {
                    let s = size(fb)?;
                    component(fb, s, c)?
                }
            };
            match level {
                Some(l) => level_extent(fb, e, l)?,
                None => e,
            }
        }
        QueryKind::ArraySize => {
            let s = size(fb)?;
            let layers = component(fb, s, n.saturating_sub(1))?;
            if decl.cube_as_array {
                let six = u32s(fb, 1, 6)?;
                fb.binary(BinOp::UDiv, layers, six)?
            } else {
                layers
            }
        }
        QueryKind::Levels => {
            // A slot's storage image's level count is the consumer's; a heap element's is the
            // sampled view's at its element.
            let n = match storage {
                true => match q.image {
                    ImageRef::Slot(index) => {
                        let Some(slot) = cx.plan.families.texture.slots.get(&index).map(|s| s.slot)
                        else {
                            return Err(cx.fail(format!("texture slot {index} is not planned")));
                        };
                        cx.push_field(fb, crate::pipeline::sym::PushField::TextureLevels(slot))?
                    }
                    // A query of a storage image needs a sampled one (VUID-StandaloneSpirv-
                    // OpImageQuerySizeLod-04659): the count is that of the sampled view at the
                    // same element.
                    ImageRef::Heap { group, handle } => {
                        let planned = cx.plan.families.texture.heap.get(&group);
                        let Some(levels) = planned.and_then(|h| h.levels) else {
                            return Err(cx.fail("a heap storage image's level count is unplanned"));
                        };
                        let element = heap_element_of(cx, fb, levels, handle)?;
                        let n = fb.query(ImageQuery::Levels, element.img)?;
                        match q.written {
                            true => {
                                let s = size(fb)?;
                                let width = component(fb, s, 0)?;
                                let one = u32s(fb, 1, 1)?;
                                let own = umin(fb, width, one)?;
                                fb.glsl(GlslOp::UMax, &[n, own])?
                            }
                            false => n,
                        }
                    }
                },
                false => fb.query(ImageQuery::Levels, img)?,
            };
            match volume {
                // A two-plane 3D texture of one level: `1 - ⌊(w - 1) / 16⌋`
                // ([`planes_volume`]).
                true => {
                    let w = volume_width(cx, fb, q, decl, img)?;
                    let one = u32s(fb, 1, 1)?;
                    let below = fb.binary(BinOp::ISub, w, one)?;
                    let four = u32s(fb, 1, 4)?;
                    let sixteenths = fb.binary(BinOp::ShiftRightLogical, below, four)?;
                    let answer = fb.binary(BinOp::ISub, one, sixteenths)?;
                    let single = fb.binary(BinOp::IEqual, n, one)?;
                    fb.select(single, answer, n)?
                }
                false => n,
            }
        }
        // A 1D texture has no mipmaps in Metal: always 0.
        QueryKind::NoLevels => u32s(fb, 1, 0)?,
        QueryKind::Samples => fb.query(ImageQuery::Samples, img)?,
    })
}

/// The width and height of the first level of the texture at slot `index`, from the slot's pushed
/// word, where the function pushes it ([`super::push_sizes`]).
pub(crate) fn pushed_size(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: u32,
) -> BResult<Option<[SValue; 2]>> {
    let texture = &cx.plan.families.texture;
    let slot = match texture.sizes.contains(&index) {
        true => texture.slots.get(&index).map(|s| s.slot),
        false => None,
    };
    let Some(slot) = slot else { return Ok(None) };
    let word = cx.push_field(fb, crate::pipeline::sym::PushField::TextureSize(slot))?;
    let low = u32s(fb, 1, 0xffff)?;
    let width = fb.binary(BinOp::BitwiseAnd, word, low)?;
    let half = u32s(fb, 1, 16)?;
    let height = fb.binary(BinOp::ShiftRightLogical, word, half)?;
    Ok(Some([width, height]))
}

/// The extent Metal answers at level `l` of a texture whose first level's extent is `e`:
/// `max(1, e >> (l & 255))`, at every level, past the texture's level count too, a shift of 32 or
/// more answering 1. Measured on an Apple M3 Max under macOS 27.0.1: the width, height, and depth
/// of 2D, 3D, cube, cube array, 2D array, and depth textures, sampled and `read` and
/// `read_write`, of one level and of partial and full chains, at levels 0 to 1025 and up to
/// 2^32 - 1, and a two-plane 3D texture's (whose depth is `⌈w / 4⌉`, [`planes_volume`]).
pub(super) fn level_extent(fb: &mut FunctionBuilder<'_>, e: SValue, l: SValue) -> BResult<SValue> {
    let low = u32s(fb, 1, 255)?;
    let l = fb.binary(BinOp::BitwiseAnd, l, low)?;
    let last = u32s(fb, 1, 31)?;
    let l = umin(fb, l, last)?;
    let shifted = fb.binary(BinOp::ShiftRightLogical, e, l)?;
    let one = u32s(fb, 1, 1)?;
    fb.glsl(GlslOp::UMax, &[shifted, one])
}

/// The width of the first level of `q`'s two-plane 3D texture ([`planes_volume`]), a sampled
/// slot's image `img`: its level 0's size; a storage slot's, its first level view's.
fn volume_width(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    q: &QueryOp,
    decl: &ImageDecl,
    img: SValue,
) -> BResult<SValue> {
    let size = match (decl.usage, decl.level_views) {
        (ImageUsage::Sampled, _) => {
            let zero = u32s(fb, 1, 0)?;
            fb.query(ImageQuery::SizeLod(zero), img)?
        }
        (_, Some(_)) => {
            let Loaded { img, .. } = image(cx, fb, &q.image, None)?;
            fb.query(ImageQuery::Size, img)?
        }
        (_, None) => fb.query(ImageQuery::Size, img)?,
    };
    fb.composite_extract(size, &[0])
}

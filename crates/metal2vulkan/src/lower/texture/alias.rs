//! A write through a handle of a texture whose storage element is a view of another format, in a
//! function lowered under `LoweringInputs::alias_handles`: an 8-bit sRGB format's through its UNORM
//! twin, an extended-range one's codes, `RGB9E5Float`'s word, `A8Unorm`'s red byte, and each other
//! format whose storage choice converts (`metal::format::stored_forms`).
//!
//! A slot's texture is one of them for the whole variant (`LoweringInputs::storage_images`,
//! `LoweringInputs::extended_range`). A handle's is known as the function runs: the load of a storage
//! image's handle (`access::handle`) replaces the word's bits it carries by a mark and the form's
//! number ([`marked`]), where the word names such a format, and a `float` or `half` write tests them
//! and stores the texel as the form does, through the group's own image or, for a form that stores
//! words, the unsigned image at the same element.
//!
//! Metal reads and writes none of these formats through one texture (they are of no read-write
//! tier), so a read through the handle converts nothing.

use super::emit::{image_loaded, raw_heap_image, write_texel, Loaded};
use super::{HeapPlan, ImageRef, ImageShape, TexelClass, Write, HANDLE_WORD_SHIFT};
use crate::air::intrinsics::ImageDim;
use crate::lower::emit::EmitCx;
use crate::memory::handles::HANDLE_ALPHA_ONE;
use crate::metal::format::StoredForm;
use crate::metal::resource_word::TextureWord;
use crate::pipeline::link::IDENTITY_TEXTURES;
use crate::pipeline::sym::ImageAccess;
use crate::pipeline::LoweringInputs;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::BinOp;

/// The mark of a storage image's handle whose texture's word names a format stored through another
/// one's view. The bit is a 4:2:2 texture's in a sampled image's handle (`chroma::HANDLE_CHROMA`);
/// no function writes one of those, and a padded plane's mark leaves it clear
/// (`super::PADDED_MASK`).
const HANDLE_ALIAS: u32 = super::chroma::HANDLE_CHROMA;

/// The bits above the element that hold the form's number, its place in `TexturePlan::aliases`,
/// beside [`HANDLE_ALIAS`].
const FORMS: u32 = 0xf;

const _: () = assert!(HANDLE_ALIAS & (FORMS << HANDLE_WORD_SHIFT | HANDLE_ALPHA_ONE) == 0);

/// The estimated words of the forms' arms at one write: each stores the texel once, the longest
/// conversion an extended-range format's.
pub(super) const WRITE_WORDS: u32 = 12 * (160 + crate::lower::arith::extended_range::ENCODE_WORDS);

/// Whether a `float` or `half` write of shape `shape` through `image` tests the marks.
pub(super) fn reached(inputs: &LoweringInputs, image: ImageRef, shape: ImageShape) -> bool {
    inputs.alias_handles && image.heap() && shape.dim != ImageDim::Buffer
}

/// Whether group `h` of shape `shape` takes the unsigned image the forms of words store through.
pub(super) fn declares(inputs: &LoweringInputs, h: &HeapPlan, shape: ImageShape) -> bool {
    inputs.alias_handles
        && h.access == ImageAccess::Storage
        && h.uses.write
        && h.texel == Some(TexelClass::Float)
        && shape.dim != ImageDim::Buffer
}

/// Handle `h` of a storage image, made of resource ID `id`: where the ID's word names a format of
/// `TexturePlan::aliases`, its element and out-of-bounds alpha alone, with [`HANDLE_ALIAS`] and the
/// form's number; else `h`.
pub(crate) fn marked(
    cx: &EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    id: SValue,
    h: SValue,
) -> BResult<SValue> {
    let word = fb.composite_extract(id, &[1])?;
    let shift = fb.u32_value(TextureWord::PIXEL_FORMAT_SHIFT)?;
    let format = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
    let kept = fb.u32_value(HANDLE_ALPHA_ONE | (IDENTITY_TEXTURES - 1))?;
    let kept = fb.binary(BinOp::BitwiseAnd, h, kept)?;
    let mut handle = h;
    for (number, (_, formats)) in (0u32..).zip(&cx.plan.families.texture.aliases) {
        let mark = fb.u32_value(HANDLE_ALIAS | number << HANDLE_WORD_SHIFT)?;
        let of_form = fb.binary(BinOp::BitwiseOr, kept, mark)?;
        for format_of in formats {
            let named = fb.u32_value(format_of.as_raw())?;
            let is = fb.binary(BinOp::IEqual, format, named)?;
            handle = fb.select(is, of_form, handle)?;
        }
    }
    Ok(handle)
}

/// The handle of write `w`, a `u32`, and whether it carries [`HANDLE_ALIAS`]; `None` for a write
/// that reaches no such texture.
pub(super) fn test(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    w: &Write,
) -> BResult<Option<(SValue, SValue)>> {
    let ImageRef::Heap { handle, .. } = w.image else {
        return Ok(None);
    };
    if !w.aliased {
        return Ok(None);
    }
    let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
    let (mark, zero) = (fb.u32_value(HANDLE_ALIAS)?, fb.u32_value(0)?);
    let bits = fb.binary(BinOp::BitwiseAnd, h, mark)?;
    Ok(Some((h, fb.binary(BinOp::INotEqual, bits, zero)?)))
}

/// Write `w` through its handle `h`, which carries [`HANDLE_ALIAS`]: an arm for each form.
pub(super) fn write<'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    w: &Write,
    h: SValue,
) -> BResult<()> {
    let shift = fb.u32_value(HANDLE_WORD_SHIFT)?;
    let forms = fb.u32_value(FORMS)?;
    let number = fb.binary(BinOp::ShiftRightLogical, h, shift)?;
    let number = fb.binary(BinOp::BitwiseAnd, number, forms)?;
    let plan = cx.plan;
    let aliases = &plan.families.texture.aliases;
    for (at, &(form, _)) in (0u32..).zip(aliases) {
        let k = fb.u32_value(at)?;
        let is = fb.binary(BinOp::IEqual, number, k)?;
        let arm: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
            stored(cx, fb, (w, h), form)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(cx, is, arm, None)?;
    }
    Ok(())
}

/// Write `w` through its handle `h` as a texture of form `form` stores the texel.
fn stored(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (w, h): (&Write, SValue),
    form: StoredForm,
) -> BResult<()> {
    let ImageRef::Heap { group, .. } = w.image else {
        return Err(cx.fail("a slot's write through a handle's form"));
    };
    let mut loaded = match form.words() {
        true => {
            let heap = cx.plan.families.texture.heap.get(&group);
            let Some(declared) = heap.and_then(|heap| heap.aliased) else {
                return Err(cx.fail(format!("heap group {group} declares no image of words")));
            };
            let (decl, img) = raw_heap_image(cx, fb, declared, h)?;
            Loaded::plain(decl, img)
        }
        false => image_loaded(cx, fb, &w.image)?,
    };
    let mut w = w.clone();
    match form {
        StoredForm::Choice(class, x_channel) => {
            loaded.decl.class = class;
            loaded.decl.x_channel = x_channel;
            w.class = class;
        }
        StoredForm::Codes(codes) => {
            loaded.decl.extended = Some(codes);
            w.extended = Some(codes);
        }
    }
    write_texel(cx, fb, &w, loaded)
}

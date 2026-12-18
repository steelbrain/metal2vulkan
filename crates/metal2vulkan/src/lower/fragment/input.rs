//! In-place reads: a colour attachment read at the fragment's own pixel through the input
//! attachment of its colour (`LoweringInputs::input_attachments`).
//!
//! A render pipeline made under `VariantKey::input_attachments` is made against a render pass
//! object whose one subpass takes each colour attachment below `IN_PLACE_COLORS` as the input
//! attachment of its own index too, in the general layout, with a by-region dependency of the
//! subpass on itself. A fragment of such a subpass may read the attachment's texel at its own
//! pixel (and sample) through the input while the attachment is rendered: Vulkan's "Render Pass"
//! chapter allows an attachment both as a colour and an input attachment of one subpass in the
//! general layout, and orders an earlier draw's colour writes before a later draw's input reads by
//! a pipeline barrier of that self-dependency, which the consumer records between them. Where
//! the consumer enables rasterization-order colour attachment access on the subpass and pipeline,
//! input attachment reads also see writes from earlier primitives of the same draw. The pushed
//! element still lacks that ordering (`PrecisionNote::UnorderedFetchWithinDraw`).
//!
//! Which reads take it is the consumer's, per draw, through the word it pushes, so one pipeline
//! serves the draws whose texture is the pass's attachment and those whose is not:
//!
//! - **A `[[color(n)]]` read** (`color`) tests bit 31 of its pushed word
//!   (`PushField::FetchedColor`): set, it reads colour `n`'s input, at the invocation's
//!   `SampleId` in a multisampled pipeline; clear, the element as without it.
//! - **A texture slot read only at the fragment's own pixel** (`StageInterface::own_pixel_textures`)
//!   tests bit 31 of its resource ID's low word ([`IN_PLACE`]): set, its texel read reads the
//!   input of the colour bits 24-26 name ([`COLOR_SHIFT`]); set or clear, the slot's element is
//!   at the word's bits 0-23 ([`INDEX_MASK`]), so its size, level and sample-count queries read
//!   the texture's own element. The own-pixel proof makes every texel read of such a slot an
//!   `OpImageFetch` at level 0 of its pixel, which reads the texel the input reads where the
//!   consumer pushes the word: only for a texture whose image, first level and layer, format
//!   (held as itself), identity components and 2D type are the attachment's
//!   (`docs/RESOURCE-ID.md`).
//!
//! Each input is binding `c` of `pipeline::INPUT_ATTACHMENT_SET`, of input attachment index `c`
//! (`ResourceKind::InputAttachment`), an image of the attachment's numeric class read with
//! `OpImageRead` at the constant coordinate `(0, 0)`, as Vulkan's subpass inputs are.
//!
//! **Tile images.** Under `LoweringInputs::tile_image_attachments` (`VariantKey::
//! tile_image_attachments`, for dynamic rendering) each input is colour `c`'s tile image instead
//! (`SPV_EXT_shader_tile_image`): a `TileImageEXT` variable at `Location(c)`, which Vulkan matches
//! to the rendering's colour attachment `c`, of the attachment's numeric class, read with
//! `OpColorAttachmentReadEXT` (and its `Sample` operand in a per-sample function), with no
//! descriptor. The module declares no non-coherent execution mode, so the read is coherent: in
//! rasterization order against the colour writes of earlier fragments, those of the same draw
//! included, with no barrier (`PrecisionNote::UnorderedFetchWithinDraw` is not recorded), and
//! poison in a helper invocation on a device whose `shaderTileImageReadFromHelperInvocation` is
//! false (`PrecisionNote::UndefinedFetchInHelpers`). Only a `[[color(n)]]` read takes it: no
//! texture slot is read in place under tile images (`pipeline::compile`'s stage bound).

use std::collections::BTreeMap;

use crate::lower::emit::EmitCx;
use crate::pipeline::sym::{ResourceKind, ResourceSlot, SampledType, Stage};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, Value as SValue};
use crate::spirv::ir::{
    BinOp, Constant, ConvOp, Dim, ImageOperands, ImageType, ImageUsage, MemAccess, StorageClass,
    TexelMemory, Type as SType,
};

pub(crate) use crate::pipeline::{IN_PLACE, IN_PLACE_COLOR_SHIFT as COLOR_SHIFT};

/// The bits of a slot's low word that hold its element's index (bits 0-23): the whole word for a
/// plain ID, whose indices lie below `2^17` (`docs/RESOURCE-ID.md`).
pub(crate) const INDEX_MASK: u32 = (1 << COLOR_SHIFT) - 1;

/// Declare the input attachment of each colour of `inputs` (`FragmentPlan::inputs`), or where
/// `tile_image` its tile image (a `TileImageEXT` variable at `Location(c)`), of its numeric class,
/// multisampled where `multisampled`: the variable of each, by colour.
pub(crate) fn declare(
    mb: &mut ModuleBuilder,
    inputs: &BTreeMap<u32, SampledType>,
    multisampled: bool,
    tile_image: bool,
) -> BResult<BTreeMap<u32, GlobalId>> {
    let mut out = BTreeMap::new();
    for (&color, &class) in inputs {
        let sampled_type = match class {
            SampledType::Float => mb.ty(SType::Float { width: 32 })?,
            SampledType::Sint => mb.ty(SType::Int {
                width: 32,
                signed: true,
            })?,
            _ => mb.ty(SType::Int {
                width: 32,
                signed: false,
            })?,
        };
        let dim = if tile_image {
            Dim::TileImageDataEXT
        } else {
            Dim::SubpassData
        };
        let ty = mb.ty(SType::Image(ImageType {
            sampled_type,
            dim,
            depth: false,
            arrayed: false,
            multisampled,
            usage: ImageUsage::Storage,
            format: crate::spv::ImageFormat::Unknown,
        }))?;
        let id = if tile_image {
            mb.tile_image(color, ty)?
        } else {
            let slot = ResourceSlot {
                stage: Stage::Fragment,
                kind: ResourceKind::InputAttachment(color),
                index: color,
            };
            mb.resource(slot, StorageClass::UniformConstant, ty)?
        };
        out.insert(color, id);
    }
    Ok(out)
}

/// Whether `word`'s bit 31 is set ([`IN_PLACE`]): a `bool`.
pub(crate) fn in_place(fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<SValue> {
    let bit = fb.u32_const(IN_PLACE)?;
    let bit = fb.module().const_value(bit)?;
    let set = fb.binary(BinOp::BitwiseAnd, word, bit)?;
    let zero = fb.u32_const(0)?;
    let zero = fb.module().const_value(zero)?;
    fb.binary(BinOp::INotEqual, set, zero)
}

/// The texel of colour `color`'s input attachment, or its tile image (`OpColorAttachmentReadEXT`),
/// at the invocation's pixel, and at its `SampleId` in a per-sample function: a `vec4` of the
/// input's numeric class (`ivec4` for a signed one).
pub(crate) fn texel(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
) -> BResult<SValue> {
    let Some(g) = cx.decl.families.texture.inputs.get(&color).copied() else {
        return Err(cx.fail(format!("input attachment {color} is not declared")));
    };
    let p = fb.module().global_value(g)?;
    let img = fb.load(p, MemAccess::default())?;
    let sample = super::fetch::sample(cx, fb)?;
    if cx.plan.families.fragment.tile_image_inputs {
        return fb.color_attachment_read(img, sample);
    }
    let i32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let ivec2 = fb.module().ty(SType::Vector { elem: i32_, len: 2 })?;
    let origin = fb.module().constant(Constant::Null { ty: ivec2 })?;
    let origin = fb.module().const_value(origin)?;
    let ops = ImageOperands {
        sample,
        ..ImageOperands::default()
    };
    fb.read(img, origin, &ops, TexelMemory::PRIVATE)
}

/// A `[[color(color)]]` read's texel, in place where `word` (its pushed word) says so: color
/// `color`'s input attachment's texel ([`texel`]), where `alpha_in_red` as Metal's `(0, 0, 0, a)`
/// of an `A8Unorm` attachment whose image holds alpha in red, its signed texel's bits as `uint`s
/// where `signed`; else `pushed`'s texel, the element's read as without it.
pub(crate) fn color_texel<'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    (color, word): (u32, SValue),
    (alpha_in_red, signed): (bool, bool),
    pushed: ArmFn<'_, EmitCx<'c>>,
) -> BResult<SValue> {
    let set = in_place(fb, word)?;
    let read: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        let t = texel(cx, fb, color)?;
        // An input attachment or tile image is in Vulkan's component order.
        // The pushed sampled view already exchanges the two fields.
        let xr = cx
            .plan
            .families
            .stage_io
            .interface
            .extended_unorm_colors
            .get(&color);
        let t = if xr.is_some_and(|e| {
            crate::metal::format::ExtendedRange::of_codes(e.pixel_format).is_some()
        }) {
            fb.vector_shuffle(t, t, &[2, 1, 0, 3])?
        } else {
            t
        };
        let t = match signed {
            true => uint_bits(fb, t)?,
            false => t,
        };
        let t = match alpha_in_red {
            true => {
                let f32_ = fb.module().ty(SType::Float { width: 32 })?;
                let zero = fb.module().constant(Constant::Null { ty: f32_ })?;
                let zero = fb.module().const_value(zero)?;
                let a = fb.composite_extract(t, &[0])?;
                let vec4 = fb.module().ty(SType::Vector { elem: f32_, len: 4 })?;
                fb.composite_construct(vec4, &[zero, zero, zero, a])?
            }
            false => t,
        };
        Ok(ArmEnd::FallThrough(vec![t]))
    });
    let merged = fb.if_(cx, set, read, Some(pushed))?;
    one(cx, merged)
}

/// An in-place texture slot's texel read (`TexturePlan::in_place`): where bit 31 of the slot's
/// low word `word` is set, the input attachment's texel of the color its bits 24-26 name among
/// `colors` (the colors of the slot's class the pass may take as inputs); else, and for a color
/// not among them, `fetch`'s texel, the slot's element's read as without it.
pub(crate) fn slot_texel<'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    (word, colors): (SValue, &[u32]),
    fetch: impl Fn(&mut FunctionBuilder<'_>) -> BResult<SValue> + Copy + 'c,
) -> BResult<SValue> {
    let set = in_place(fb, word)?;
    let shift = fb.u32_const(COLOR_SHIFT)?;
    let shift = fb.module().const_value(shift)?;
    let seven = fb.u32_const(7)?;
    let seven = fb.module().const_value(seven)?;
    let color = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
    let color = fb.binary(BinOp::BitwiseAnd, color, seven)?;
    let colors = colors.to_vec();
    let read: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        let cases = (colors.iter())
            .map(|&c| {
                let arm: ArmFn<'_, EmitCx<'c>> =
                    Box::new(move |fb, cx| Ok(ArmEnd::FallThrough(vec![texel(cx, fb, c)?])));
                (vec![c], arm)
            })
            .collect();
        let other: ArmFn<'_, EmitCx<'c>> =
            Box::new(move |fb, _| Ok(ArmEnd::FallThrough(vec![fetch(fb)?])));
        let merged = fb.switch_at_use(cx, color, cases, other)?;
        Ok(ArmEnd::FallThrough(vec![one(cx, merged)?]))
    });
    let plain: ArmFn<'_, EmitCx<'c>> =
        Box::new(move |fb, _| Ok(ArmEnd::FallThrough(vec![fetch(fb)?])));
    let merged = fb.if_(cx, set, read, Some(plain))?;
    one(cx, merged)
}

/// `texel`'s bits as a `uvec4`, a signed texel's as the pushed element's read gives them.
fn uint_bits(fb: &mut FunctionBuilder<'_>, texel: SValue) -> BResult<SValue> {
    let u32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    let uvec4 = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
    fb.convert(ConvOp::Bitcast, texel, uvec4)
}

/// The one value a selection's arms merged.
fn one(cx: &mut EmitCx<'_>, merged: Merged) -> BResult<SValue> {
    match merged.0.first() {
        Some(&v) => Ok(v),
        None => Err(cx.fail("an in-place read merged no texel")),
    }
}

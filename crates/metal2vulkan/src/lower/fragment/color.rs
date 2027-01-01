//! Framebuffer fetch: `[[color(n)]]` fragment inputs read through pushed textures.
//!
//! No descriptor holds a color a function reads: the function reads it through the element of the
//! sampled-texture array the consumer pushes for it (`PushField::FetchedColor`), a view of the
//! attachment's own texels of the class [`texture_class`] names. A read is a fetch at level 0 of
//! the calling fragment's own pixel, taken to the parameter's lanes and brought to its lowered
//! representation like a stage input: the element's sampled type is `float` for float colors (a
//! `half` is rounded to its format) and the attachment's integer class for integer colors (masked
//! to the AIR width).
//!
//! **Ordering**: Metal orders a fetch after every earlier fragment of the pixel, of the draw and
//! of earlier draws. Vulkan orders an earlier draw's color write before
//! a later draw's read of the attachment by a barrier of the subpass's dependency on
//! itself, by region, which the consumer records between them, but nothing orders the overlapping
//! fragments of one draw. The function records `PrecisionNote::UnorderedFetchWithinDraw`
//! ([`note_reads`]), but for a color whose blend it computes over an ordered input attachment
//! (`FragmentPlan::ordered_colors`). A read
//! in place through the attachment's tile image (`LoweringInputs::tile_image_attachments`,
//! `fragment::input`) is coherent, ordered as Metal's, and records
//! `PrecisionNote::UndefinedFetchInHelpers` instead, where a color input reads it.
//!
//! **Conversion**. The device converts the texel's codes, as in a texture's read: a `float` color
//! input records `PrecisionNote::DeviceTexelConversion`, a `half` one
//! `PrecisionNote::HalfTexelConversion` and `PrecisionNote::DeviceNanEncoding`
//! ([`note_conversion`]), whatever the attachment's format, but one whose codes the read decodes
//! itself (below).
//!
//! **Per sample**. Metal runs a function that reads a color attachment of a multisampled pass once
//! per covered sample, reading its own sample (measured). Compiled for such a pipeline
//! (`LoweringInputs::multisampled`), each element is a multisampled image, read at the invocation's
//! `SampleId` (`fetch::plan_sample`), which runs the function once per covered sample under sample
//! shading; the function's color outputs then write only that sample, and a returned sample mask
//! and alpha to coverage stay the fixed function's, as at one sample. Link's sample
//! invocations read the function's pixel inputs where Metal does or refuse them, and refuse a stage
//! compiled for another sample count.
//!
//! **A `BGR10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR` or `RGB10A8_2P_XR10` attachment** is the UNORM image of its bits
//! (`ColorForm::Unorm`), whose element the read fetches as it does any other
//! and decodes: each lane's code, clamped as Metal's tile clamps it, its value rounded to `half`
//! (`texture::extended_unorm::fetched`). Metal's tile holds the attachment as the `half` each draw
//! or clear of the pass wrote and rounds it to a code only at the store, where the image holds the
//! code of each draw: the function records `PrecisionNote::ExtendedRangeFetch`. A read of an
//! `RGB10A8_2P_XR10` attachment whose function may use its alpha lane ([`reads_alpha_lane`])
//! reads that lane from the alpha plane, either its set-2 element in the feedback layout
//! (`PushField::FetchedPlane`) or its own input attachment when the subpass takes both planes.
//! Both read the byte at the fragment's pixel and round to `half` ([`plane_alpha`]). Metal's tile
//! holds the `half` the draw wrote there too, so the read is within half a byte step of it, under
//! the same note. With neither form the function needs `VkFeature::AttachmentFeedbackLoopLayout`.
//! A read of such an attachment
//! through a 2D array view is not implemented (`Feature::Format`, its cause
//! `FormatCause::TwoPlaneAlphaRead`, at the attachment). An integer read of one is Metal's
//! pipeline error.
//!
//! **A padded 10-bit attachment** (`metal::format::ExtendedRange::padded`: `R10Unorm_X6`,
//! `RG10Unorm_X12`, their `_sRGB` twins and `RGB10A2Unorm_sRGB`) holds Metal's raw texels in its raw
//! unsigned format. Its element is of `uint` texels, whose codes the read decodes to their values
//! rounded to `half`, a channel the format lacks `0` and its alpha `1` (`arith::extended_range::decode`),
//! as Metal's tile holds a loaded code. After a clear or a draw of the pass Metal's tile holds the
//! `half` it wrote, unclamped, where the image holds its code: the function records
//! `PrecisionNote::ExtendedRangeFetch`.
//!
//! **The other attachments held raw**, the bfloat forms and `RGB10A8_2P_XR10_sRGB`: a read of one is
//! not implemented, on every device (`Feature::Format`, its cause `FormatCause::ExtendedRangeRead`,
//! at the attachment).
//!
//! **An 8-bit sRGB attachment** (`RGBA8Unorm_sRGB`, `BGRA8Unorm_sRGB` and the rest) reads through
//! its element the device's decode of its bytes, Vulkan's sRGB EOTF within the device's
//! precision, where Metal decodes a color byte to its twelve-bit step over 4095. The interface
//! records each `float` color it reads so (`StageIo::decoded_fetches`), and a render pipeline whose
//! attachment there has such a format records `PrecisionNote::SrgbTexelDecode`
//! (`color_writes::pipeline_writes`).
//!
//! **An `A8Unorm` attachment whose image holds Metal's alpha in red** (`R8_UNORM` on a device
//! without `A8_UNORM`, `ColorForm::Rotated::alpha_in_red`) is read through its element, whose
//! view presents Metal's channels (its components `(0, 0, 0, R)`, which a fetch applies too,
//! Vulkan's Component Swizzle): the read is Metal's `(0, 0, 0, a)` already, converted by nothing
//! and recorded nowhere.
//!
//! **An attachment rendered as its word** (`ColorForm::Word`: `RGB9E5Float`, the packed 16-bit
//! formats and `R8Unorm_sRGB` where the device samples and does not render them) is read through
//! its element, whose view is of the attachment's own format: the device decodes the word there,
//! as it does for every sample of the texture. No read of one is in place, as its input attachment
//! or tile image holds the word (`color_writes::input_attachments`). The function records
//! `PrecisionNote::SrgbTexelDecode` for `R8Unorm_sRGB`, whose attachment names the word's format.
//!
//! **An RGBX attachment** (`ColorForm::XChannel`) holds the bits of green in its image's alpha
//! lane, where a read gives alpha 1: its element's view gives one there, and a read in place puts
//! one in its place ([`HeldAlpha::One`]).
//!
//! A color input in a raster order group is read like any other: the family runs the whole body
//! inside the interlock, and the read's ordering against other fragments' color writes is still the
//! ordering policy's (the interlock orders shader invocations, not the attachment writes that
//! blending performs after them).
//!
//! Refused: `bool`, 64-bit, and aggregate colors.

use crate::air::abi::{AbiInt, ParamBinding, ParamRole};

use crate::air::ir::{ArgIdx, TypeId as AirTypeId, Value};
use crate::device::requirements::VkFeature;
use crate::error::{
    Attachment, Capability, DescriptorError, Error, Feature, FormatCause, MetalAnswer, Unsupported,
};
use crate::lower::arith::legal::{form_on, refuse_int64_interface, FloatFmt};
use crate::lower::arith::{extended_range, narrow, ops, Form, Held};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::lower::stage_io;
use crate::lower::texture::extended_unorm::{self, Fields};
use crate::lower::texture::{ImageDecl, TexelClass};
use crate::metal::format::{ExtendedRange, WordAttachment};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::lower_inputs::{ColorForm, ExtendedUnormColor, StorageImageClass};
use crate::pipeline::sym::{
    ImageAccess, ImageDim, ImageHandleClass, PushField, SampledType, Stage, StorageFormatClass,
};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{
    BinOp, Constant, ConvOp, Dim, ImageOperands, ImageUsage, MemAccess, Type as SType,
};

use super::{not_lowered, HeldAlpha};

/// One used color input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorInput {
    /// The LLVM parameter index.
    pub param: u32,
    /// The color attachment index.
    pub color: u32,
    /// The parameter's form: a scalar or 2–4 lane vector of 32-bit held integers or floats.
    pub form: Form,
    /// The fields of an attachment held as the UNORM codes of its bits, whose texel the read
    /// decodes (`texture::extended_unorm::fetched`); `None` for one read as it is.
    pub codes: Option<Fields>,
    /// The padded form of an attachment held raw, whose texel the read decodes.
    padded: Option<ExtendedRange>,
    /// The read takes its alpha lane from the attachment's alpha plane (`RGB10A8_2P_XR10`,
    /// [`plane_alpha`]).
    plane: Option<AlphaPlane>,
}

/// The source of a fetched two-plane colour's alpha.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AlphaPlane {
    /// The element of set 2 held in the feedback layout.
    Element,
    /// The alpha plane's input attachment in the colour's subpass.
    Input(u32),
}

/// The form of a color value of AIR type `ty`, read or written: a scalar or 2 to 4 lanes of
/// 32-bit held integers or floats. A 64-bit one is not Metal's (`refuse_int64_interface`);
/// `bool`, other widths, and aggregates are not lowered.
pub(super) fn form(cx: &SelectCx<'_>, ty: AirTypeId) -> Result<Form, Error> {
    refuse_int64_interface(cx.entry, ty)?;
    let form = form_on(cx.entry, cx.profile, ty)?;
    let held32 = match form.held {
        Held::Int { container, .. } => container == 32,
        Held::Float(f) => f.container() == 32,
        Held::Bool => false,
    };
    if !held32 || !(1..=4).contains(&form.lanes) {
        return Err(not_lowered());
    }
    Ok(form)
}

/// The [`form`] of color input parameter `b`.
pub(super) fn param_form(cx: &SelectCx<'_>, b: &ParamBinding) -> Result<Form, Error> {
    let ty = cx
        .value_ty(Value::Arg(ArgIdx::new(b.param)))
        .ok_or_else(|| cx.invariant("a color input without a type"))?;
    form(cx, ty)
}

/// Plan color input `b` (a `ColorInput` role) of the entry.
pub(super) fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<ColorInput, Error> {
    let ParamRole::ColorInput { index, .. } = &b.role else {
        return Err(cx.invariant("a non-color parameter planned as a color input"));
    };
    if cx.stage != Stage::Fragment {
        return Err(cx.invariant("a color input outside a fragment function"));
    }
    let AbiInt::Const(color) = *index else {
        return Err(not_lowered());
    };
    let form = param_form(cx, b)?;
    let held = cx.inputs.held(color);
    let extended = held.raw();
    let (codes, plane) = match held.unorm() {
        Some(e) => {
            let (fields, plane) = extended_unorm_read(cx, b, (color, form), e)?;
            (Some(fields), plane)
        }
        None => (None, None),
    };
    // A fetch of a bfloat attachment is unmeasured (its draws are built; what a fetch reads of the
    // `half`s Metal's tile holds is not).
    if extended.is_some_and(|e| e.form.bfloat()) {
        return Err(Unsupported::format_use(FormatCause::ExtendedRangeRead).into());
    }
    // An integer read of any other attachment held raw is Metal's pipeline error.
    if !form.is_float() && extended.is_some() {
        return Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: color,
            metal: MetalAnswer::NilWithError,
        }));
    }
    let input = ColorInput {
        param: b.param,
        color,
        form,
        codes,
        padded: extended.map(|e| e.form).filter(|form| form.padded()),
        plane,
    };
    // No descriptor holds the attachment: the function reads it through the sampled-texture
    // array's element the consumer pushes for it (`PushField::FetchedColor`), a view of the
    // attachment's own texels: a padded format's raw words, which the read decodes, and an alpha
    // held in red as Metal's alpha through the view's components. A fetch of
    // `RGB10A8_2P_XR10_sRGB` would read the codes an earlier draw of the pass stored, where Metal's
    // tile holds that draw's `half` (`fetch`'s docs): not implemented.
    if let Some(e) = extended {
        if input.padded.is_none() {
            let refused = Unsupported::format_use(FormatCause::ExtendedRangeRead);
            return Err(refused.at_attachment(Attachment::Color(color)).into());
        }
        cx.precision.insert(PrecisionNote::ExtendedRangeFetch);
        cx.families.arith.converts(e.form);
        cx.families.stage_io.interface.hold(color).form = ColorForm::Raw(e);
    }
    // The element of an image holding Metal's channels rotated (`ARGB8Unorm` in
    // `R8G8B8A8_UNORM`) reads them in the image's order: a color input of one is not modelled.
    // One holding Metal's alpha in red is read as Metal's alpha through its view.
    if matches!(
        held.form,
        ColorForm::Rotated {
            alpha_in_red: false,
            ..
        }
    ) {
        let refused = Unsupported::format_use(FormatCause::RotatedRead);
        return Err(refused.at_attachment(Attachment::Color(color)).into());
    }
    // Two reads of one attachment must agree on its numeric class (one element class).
    let known = &cx.families.fragment.colors;
    if known
        .iter()
        .any(|c| c.color == color && c.form.is_float() != form.is_float())
    {
        return Err(not_lowered());
    }
    plan_fetch(cx, color, form, plane)?;
    // The device converts the texel's codes, but of a form whose codes the read decodes itself.
    if codes.is_none() && extended.is_none() {
        note_conversion(cx, form);
    }
    Ok(input)
}

/// Records what a color input of `form` is of its attachment's texel, as a texture's read does: a
/// `float` one the device's conversion of the texel's codes, a `half` one that `float` rounded to
/// nearest even, its NaN the device's. An integer one is exact.
fn note_conversion(cx: &mut SelectCx<'_>, form: Form) {
    match form.held {
        Held::Float(FloatFmt::F32) => {
            cx.precision.insert(PrecisionNote::DeviceTexelConversion);
        }
        Held::Float(_) => {
            cx.precision.insert(PrecisionNote::HalfTexelConversion);
            cx.precision.insert(PrecisionNote::DeviceNanEncoding);
        }
        Held::Int { .. } | Held::Bool => {}
    }
}

/// Plan the attachment read shared by a color input and a shader blend. Either can
/// be the first use of the attachment. Both take the same word and sample. `plane` is where a
/// two-plane colour's alpha comes from, `None` for a one-plane colour.
pub(crate) fn plan_fetch(
    cx: &mut SelectCx<'_>,
    color: u32,
    form: Form,
    plane: Option<AlphaPlane>,
) -> Result<(), Error> {
    if !cx.families.fragment.texture_fetches.contains_key(&color) {
        let class = texture_class(cx, color, form);
        cx.families.fragment.texture_fetches.insert(color, class);
        let texels = class.sampled_type;
        cx.push.insert(PushField::FetchedColor { color, texels });
        cx.families.fragment.fetch_coord = Some(stage_io::frag_coord(cx));
        if class.arrayed || class.dim == ImageDim::D3 {
            cx.families.fragment.fetch_layer = stage_io::layer(cx);
        }
    }
    // Read in place where the render pass takes the color as its input attachment: a 2D
    // element's read of the input's class (`fragment::input`). An alpha read through
    // set 2 keeps its colour in the feedback loop too.
    let class = cx.families.fragment.texture_fetches.get(&color).copied();
    if let (Some(class), Some(&input)) = (class, cx.inputs.input_attachments.get(&color)) {
        let flat = !class.arrayed && class.dim == ImageDim::D2;
        if flat && plane != Some(AlphaPlane::Element) && class.sampled_type == input {
            let alpha = match cx.inputs.held(color).form {
                ColorForm::Rotated {
                    alpha_in_red: true, ..
                } => HeldAlpha::Red,
                ColorForm::Rotated { .. } => HeldAlpha::Rotated,
                ColorForm::XChannel => HeldAlpha::One,
                _ => HeldAlpha::Own,
            };
            cx.families.fragment.in_place_colors.insert(color, alpha);
            cx.families.fragment.inputs.insert(color, input);
        }
    }
    match plane {
        Some(AlphaPlane::Input(slot)) => {
            cx.families.fragment.inputs.insert(slot, SampledType::Float);
        }
        Some(AlphaPlane::Element) => {
            cx.families.fragment.plane_fetches.insert(color);
            cx.push.insert(PushField::FetchedPlane { color });
        }
        None => {}
    }
    // A `float` color the device's view decodes, an 8-bit sRGB format's through its
    // sRGB EOTF: the interface records the color, whose pipeline notes the decode where the
    // attachment is such a format (`color_writes::pipeline_writes`).
    if form.is_float() && cx.inputs.held(color).raw().is_none() {
        cx.families.stage_io.interface.decoded_fetches.insert(color);
    }
    // An 8-bit sRGB format rendered as its word: the pipeline's attachment names the word's format,
    // so the function records the decode itself.
    if matches!(
        cx.inputs.held(color).word(),
        Some(WordAttachment::Srgb8 { .. })
    ) {
        cx.precision.insert(PrecisionNote::SrgbTexelDecode);
    }
    super::fetch::plan_sample(cx)?;
    Ok(())
}

/// Records the notes of the function's attachment reads, once every color input and blend is
/// planned. A read in place through the attachment's tile image (`VK_EXT_shader_tile_image`) is
/// coherent, in rasterization order, as Metal's is; so is one in place through the input attachment
/// of a color whose blend the module requires ordered (`FragmentPlan::ordered_colors`). Any other
/// is ordered between draws alone, by the consumer's barriers: overlapping fragments of one draw
/// are not. A tile image's read is undefined in a helper invocation on a device whose
/// `shaderTileImageReadFromHelperInvocation` is false, which a color input hands the function; a
/// blend's read reaches the color output alone, which a helper does not write to the framebuffer.
pub(super) fn note_reads(cx: &mut SelectCx<'_>) {
    let plan = &cx.families.fragment;
    for color in plan.texture_fetches.keys() {
        let in_place = plan.in_place_colors.contains_key(color);
        let note = if cx.inputs.tile_image_attachments && in_place {
            (plan.colors.iter().any(|c| c.color == *color))
                .then_some(PrecisionNote::UndefinedFetchInHelpers)
        } else {
            (!plan.ordered_colors.contains(color))
                .then_some(PrecisionNote::UnorderedFetchWithinDraw)
        };
        cx.precision.extend(note);
    }
}

/// Plan the read of color input `b` of `form` of attachment `color`, either `BGR10_XR` format, `BGRA10_XR` or
/// `RGB10A8_2P_XR10` attachment `e` held as the UNORM codes of its bits: the fields its texel's
/// decode reads (module docs). The function records `PrecisionNote::ExtendedRangeFetch` and,
/// for the signed sRGB transfer, `PrecisionNote::DevicePackConversion`. Its
/// interface names the attachment among its extended-range colors, which link holds to the
/// pipeline's (`color_writes::check`), and whether the read takes its alpha from the attachment's
/// alpha plane: a read of an `RGB10A8_2P_XR10` attachment that may use its alpha lane. An integer
/// read is Metal's pipeline error. An alpha read needs both inputs of the subpass or the
/// attachment feedback loop, and is not implemented
/// through a 2D array view or a 3D one (`LoweringInputs::arrayed_fetches`,
/// `LoweringInputs::volume_fetches`, naming `FormatCause::TwoPlaneAlphaRead`): the second-plane
/// array's elements are 2D views.
fn extended_unorm_read(
    cx: &mut SelectCx<'_>,
    b: &ParamBinding,
    (color, form): (u32, Form),
    e: ExtendedUnormColor,
) -> Result<(Fields, Option<AlphaPlane>), Error> {
    let Some(fields) = Fields::of(e.pixel_format) else {
        return Err(cx.invariant("an extended-range color whose fields are not known"));
    };
    if !form.is_float() {
        return Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: color,
            metal: MetalAnswer::NilWithError,
        }));
    }
    let planes = crate::metal::format::second_plane(e.pixel_format).is_some();
    let plane = match planes && form.lanes == 4 && reads_alpha_lane(cx, b.param) {
        true => Some(alpha_plane(cx, color, e)?),
        false => None,
    };
    if crate::metal::format::ExtendedRange::srgb_codes(e.pixel_format) {
        cx.precision.insert(PrecisionNote::DevicePackConversion);
    }
    cx.precision.insert(PrecisionNote::ExtendedRangeFetch);
    let io = &mut cx.families.stage_io.interface;
    io.hold(color).form = ColorForm::Unorm(e);
    Ok((fields, plane))
}

/// Where a read of the alpha of color `color`, the `RGB10A8_2P_XR10` attachment `e`, a color
/// input's or a blend's, takes it: the alpha plane's element of set 2 in the feedback layout, or
/// its own input attachment where the subpass takes both planes. Refused at the attachment with
/// neither (`FramebufferFetch`, needing the loop) and through a 2D array view or a 3D one
/// ([`extended_unorm_read`]).
pub(crate) fn alpha_plane(
    cx: &SelectCx<'_>,
    color: u32,
    e: ExtendedUnormColor,
) -> Result<AlphaPlane, Error> {
    let layered = [&cx.inputs.arrayed_fetches, &cx.inputs.volume_fetches];
    if layered.iter().any(|colors| colors.contains(&color)) {
        let refused = Unsupported::format_use(FormatCause::TwoPlaneAlphaRead);
        return Err(refused.at_attachment(Attachment::Color(color)).into());
    }
    let looped = VkFeature::AttachmentFeedbackLoopLayout;
    if cx.profile.fields().enabled.features.contains(&looped) {
        return Ok(AlphaPlane::Element);
    }
    let input = |slot| {
        slot < crate::pipeline::IN_PLACE_COLORS
            && cx.inputs.input_attachments.get(&slot) == Some(&SampledType::Float)
    };
    let both = |&slot: &u32| {
        !cx.inputs.tile_image_attachments && color < slot && input(color) && input(slot)
    };
    if let Some(slot) = e.plane.filter(both) {
        return Ok(AlphaPlane::Input(slot));
    }
    let refused = Unsupported::needs(Feature::FramebufferFetch, Capability::Feature(looped));
    Err(refused.at_attachment(Attachment::Color(color)).into())
}

/// Whether the entry may use lane 3 (alpha) of the four-lane color input parameter `param`: any
/// use but an extract of a constant lane 0, 1 or 2, a shuffle that takes none of lane 3, or an
/// insert of another value over lane 3, of the parameter or of a value that carries it whole (a
/// `phi` of it, a `select` of it, a `freeze` of it, or an insert over lane 0, 1 or 2 of it).
fn reads_alpha_lane(cx: &SelectCx<'_>, param: u32) -> bool {
    use crate::air::ir::InstKind;
    let lane = |idx: Value| u32::try_from(cx.entry.module.int(idx)?).ok();
    let mut carriers = vec![Value::Arg(ArgIdx::new(param))];
    let mut next = 0;
    while let Some(&v) = carriers.get(next) {
        next += 1;
        for (id, inst) in cx.body.insts.iter() {
            let taken = match &inst.kind {
                InstKind::ExtractElement { vec, idx } if *vec == v => {
                    match lane(*idx).is_some_and(|l| l < 3) {
                        true => Taken::Not,
                        false => Taken::Alpha,
                    }
                }
                InstKind::ShuffleVector { a, b, mask } if *a == v || *b == v => {
                    let of_v = |l: u32| match l < 4 {
                        true => *a == v,
                        false => *b == v,
                    };
                    match mask.iter().flatten().any(|&l| l % 4 == 3 && of_v(l)) {
                        true => Taken::Alpha,
                        false => Taken::Not,
                    }
                }
                InstKind::InsertElement { vec, elt, idx } if *vec == v && *elt != v => {
                    match lane(*idx) {
                        Some(3) => Taken::Not,
                        _ => Taken::Carried,
                    }
                }
                InstKind::Phi { incoming, .. } if incoming.iter().any(|&(x, _)| x == v) => {
                    Taken::Carried
                }
                InstKind::Select { c, t, f, .. } if *c != v && (*t == v || *f == v) => {
                    Taken::Carried
                }
                InstKind::Freeze(x) if *x == v => Taken::Carried,
                kind => {
                    let mut used = false;
                    kind.for_each_value(|x| used |= x == v);
                    match used {
                        true => Taken::Alpha,
                        false => Taken::Not,
                    }
                }
            };
            match taken {
                Taken::Alpha => return true,
                Taken::Carried if !carriers.contains(&Value::Inst(id)) => {
                    carriers.push(Value::Inst(id));
                }
                Taken::Carried | Taken::Not => {}
            }
        }
    }
    false
}

/// What one instruction does with a value that carries a color input parameter's lanes
/// ([`reads_alpha_lane`]).
enum Taken {
    /// It reads lane 3, or uses the value in a way the walk does not follow.
    Alpha,
    /// Its result carries the value's lanes, lane 3 among them.
    Carried,
    /// It reads none of lane 3, and its result holds none of it.
    Not,
}

/// The set-1 class of the element a color input of `form` reads attachment `color` through
/// (`PushField::FetchedColor`): a sampled 2D image, multisampled in a
/// multisampled pipeline, arrayed for a colour of `LoweringInputs::arrayed_fetches` (an element
/// holding a 2D array view, which Vulkan reads through an arrayed image alone), 3D for one of
/// `LoweringInputs::volume_fetches`, of `float` texels
/// for a float read, but `uint` ones of an attachment held raw, whose words the read decodes, and of
/// the attachment's own integer class for an integer one (`int` for a
/// signed-integer attachment, `LoweringInputs::signed_color_attachments`), which the element's
/// view of the attachment's format takes (`VUID-vkCmdDraw-format-07753`).
fn texture_class(cx: &SelectCx<'_>, color: u32, form: Form) -> ImageHandleClass {
    let sampled_type = match (
        form.is_float(),
        cx.inputs.signed_color_attachments.contains(&color),
    ) {
        (true, _) if cx.inputs.held(color).raw().is_some() => SampledType::Uint,
        (true, _) => SampledType::Float,
        (false, true) => SampledType::Sint,
        (false, false) => SampledType::Uint,
    };
    let multisampled = cx.inputs.multisampled;
    let volume = !multisampled && cx.inputs.volume_fetches.contains(&color);
    ImageHandleClass {
        dim: match volume {
            true => ImageDim::D3,
            false => ImageDim::D2,
        },
        arrayed: !volume && cx.inputs.arrayed_fetches.contains(&color),
        multisampled,
        sampled_type,
        depth_compare: false,
        access: ImageAccess::Sampled,
        format: StorageFormatClass::NotStorage,
    }
}

/// The image declaration of a fetched color's element of `class` ([`texture_class`]).
pub(crate) fn texture_decl(class: ImageHandleClass) -> ImageDecl {
    ImageDecl {
        dim: match class.dim {
            ImageDim::D3 => Dim::D3,
            _ => Dim::D2,
        },
        arrayed: class.arrayed,
        multisampled: class.multisampled,
        depth: false,
        usage: ImageUsage::Sampled,
        format: crate::spv::ImageFormat::Unknown,
        texel: match class.sampled_type {
            SampledType::Float => TexelClass::Float,
            SampledType::Sint => TexelClass::Sint,
            _ => TexelClass::Uint,
        },
        cube_as_array: false,
        class: StorageImageClass::Identity,
        level_views: None,
        extended: None,
        x_channel: false,
        swizzle: None,
    }
}

/// The value of color input `c` in its lowered representation, at the invocation's sample for a
/// per-sample function: a read at each use (the use may sit in a construct whose values do not
/// dominate the rest of the block).
pub(super) fn value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    c: ColorInput,
) -> BResult<SValue> {
    let texel = input_texel(cx, fb, c.color)?;
    let texel = match c.codes {
        Some(fields) => extended_unorm::fetched(fb, fields, texel)?,
        None => texel,
    };
    let texel = match c.padded {
        Some(form) => extended_range::decode(fb, form, texel, true)?,
        None => texel,
    };
    let texel = match c.plane {
        Some(plane) => plane_alpha(cx, fb, c.color, plane, texel)?,
        None => texel,
    };
    let x = match c.form.lanes {
        4 => texel,
        1 => fb.composite_extract(texel, &[0])?,
        n => {
            let lanes: Vec<u32> = (0..u32::from(n)).collect();
            fb.vector_shuffle(texel, texel, &lanes)?
        }
    };
    let x = ops::mask(fb, c.form, x)?;
    narrow::round(fb, c.form, x)
}

/// `texel` (a `vec4` of `f32`, color `color`'s decoded read) with its alpha the attachment's alpha
/// plane's red lane, rounded to `half` as the colour's decode rounds.
pub(crate) fn plane_alpha(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
    plane: AlphaPlane,
    texel: SValue,
) -> BResult<SValue> {
    let byte = match plane {
        AlphaPlane::Input(slot) => super::input::texel(cx, fb, slot)?,
        AlphaPlane::Element => pushed_alpha(cx, fb, color)?,
    };
    let half = Form {
        held: Held::Float(FloatFmt::Half),
        lanes: 4,
    };
    let byte = narrow::round(fb, half, byte)?;
    fb.vector_shuffle(texel, byte, &[0, 1, 2, 4])
}

/// The second-plane array's element the consumer pushes for the color
/// (`PushField::FetchedPlane`, an `R8Unorm` image read with its byte in every lane),
/// fetched at level 0 of the calling fragment's own pixel.
fn pushed_alpha(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, color: u32) -> BResult<SValue> {
    let Some(planes) = cx.decl.families.texture.planes else {
        return Err(cx.fail(format!(
            "the second-plane array of fetched color {color} is not declared"
        )));
    };
    let element = cx.push_field(fb, PushField::FetchedPlane { color })?;
    let base = fb.module().global_value(planes)?;
    let p = fb.access_chain(base, &[element])?;
    let img = fb.load(p, MemAccess::default())?;
    let coord = super::fetch::pixel(cx, fb, false)?;
    let u32_ = fb.uint_ty(32)?;
    let zero = fb.module().constant(Constant::Null { ty: u32_ })?;
    let ops = ImageOperands {
        lod: Some(fb.module().const_value(zero)?),
        ..ImageOperands::default()
    };
    fb.fetch(img, coord, &ops)
}

/// The texel of color `color`, as its element reads it: at the calling fragment's own texel, at
/// the invocation's sample for a per-sample function; for a color read in place
/// (`FragmentPlan::in_place_colors`), its input attachment's where its pushed word's bit 31 is set
/// (`fragment::input`).
pub(crate) fn input_texel<'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
) -> BResult<SValue> {
    let Some(class) = cx
        .plan
        .families
        .fragment
        .texture_fetches
        .get(&color)
        .copied()
    else {
        return Err(cx.fail(format!("fetched color {color} is not planned")));
    };
    let Some(&alpha) = cx.plan.families.fragment.in_place_colors.get(&color) else {
        return pushed_texel(cx, fb, color, class);
    };
    let texels = class.sampled_type;
    let word = cx.push_field(fb, PushField::FetchedColor { color, texels })?;
    let signed = texels == SampledType::Sint;
    let pushed: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        Ok(ArmEnd::FallThrough(vec![pushed_texel(
            cx, fb, color, class,
        )?]))
    });
    super::input::color_texel(cx, fb, (color, word), (alpha, signed), pushed)
}

/// Where a word of `PushField::FetchedColor` holds the first plane a pass renders of a 3D texture
/// (`LoweringInputs::volume_fetches`), above its element's bits.
const VOLUME_PLANE_SHIFT: u32 = 18;

/// The texel of color `color` read through the sampled-texture array's element the consumer pushes
/// for it (`PushField::FetchedColor`), an element of `class`: a fetch at level 0 of the integer
/// part of the invocation's `FragCoord`, its own pixel, at its own `Layer` of an arrayed element, at
/// the plane the word names past which its `Layer` counts of a 3D one, and
/// at its `SampleId` for a per-sample function, a signed-integer texel's bits as `uint`s. The
/// element is uniform over the draw.
fn pushed_texel(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
    class: ImageHandleClass,
) -> BResult<SValue> {
    let Some(g) = cx.decl.families.texture.heap.get(&class).copied() else {
        return Err(cx.fail(format!(
            "the array of fetched color {color} is not declared"
        )));
    };
    let texels = class.sampled_type;
    let word = cx.push_field(fb, PushField::FetchedColor { color, texels })?;
    let volume = class.dim == ImageDim::D3;
    let element = match volume {
        true => {
            let mask = fb.u32_value((1 << VOLUME_PLANE_SHIFT) - 1)?;
            fb.binary(BinOp::BitwiseAnd, word, mask)?
        }
        false => word,
    };
    let base = fb.module().global_value(g)?;
    let p = fb.access_chain(base, &[element])?;
    let img = fb.load(p, MemAccess::default())?;
    let coord = super::fetch::pixel(cx, fb, class.arrayed || volume)?;
    let coord = match volume {
        true => {
            let shift = fb.u32_value(VOLUME_PLANE_SHIFT)?;
            let first = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
            let layer = fb.composite_extract(coord, &[2])?;
            let plane = fb.binary(BinOp::IAdd, first, layer)?;
            fb.composite_insert(plane, coord, &[2])?
        }
        false => coord,
    };
    let ops = match super::fetch::sample(cx, fb)? {
        Some(sample) => ImageOperands {
            sample: Some(sample),
            ..ImageOperands::default()
        },
        None => {
            let u32_ = fb.uint_ty(32)?;
            let zero = fb.module().constant(Constant::Null { ty: u32_ })?;
            ImageOperands {
                lod: Some(fb.module().const_value(zero)?),
                ..ImageOperands::default()
            }
        }
    };
    let texel = fb.fetch(img, coord, &ops)?;
    if class.sampled_type != SampledType::Sint {
        return Ok(texel);
    }
    let u32_ = fb.uint_ty(32)?;
    let uvec4 = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
    fb.convert(ConvOp::Bitcast, texel, uvec4)
}

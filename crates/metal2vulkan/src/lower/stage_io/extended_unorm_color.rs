//! Fragment output to XR attachments (`ColorForm::Unorm`). Both
//! `BGR10_XR` formats use `A2B10G10R10_UNORM_PACK32`. Both `BGRA10_XR` formats use
//! `R16G16B16A16_UNORM`, each code in the top ten bits of its field. Both layouts put blue in Vulkan's red lane.
//!
//! `RGB10A8_2P_XR10` uses `A2R10G10B10_UNORM_PACK32` with RGB in order. Its two alpha
//! bits are zero. Its alpha lane holds the clamped source alpha where Vulkan
//! blends there, read by the blend's `SRC_ALPHA` factors (`pipeline::extended_blend`) with the
//! bits blended to zeros. Under the multiply ([`plane_multiply`]) the function writes the clamped
//! mask's complement in red, green and blue and XR black's code over the field's maximum in that
//! lane, which the blend's `SRC_ALPHA` reads.
//! Its alpha plane, a color attachment of its own
//! (`ExtendedUnormColor::plane`), takes an output of its own beside it ([`plane_value`]): the
//! alpha's byte (the output rounded to `half`, clamped to `[0, 1]`, a NaN 0, `RoundHalfEven(a *
//! 255)`) over 255, or under a blend of the alpha other than one and zero, added, the clamped
//! alpha, which Vulkan blends natively, in every lane.
//!
//! The function writes each such output through a `float` variable of four components ([`plan`],
//! [`encode`]). Unblended, each channel is the code Metal stores for the output (a `float` output
//! rounded to `half` first, nearest even, then encoded as a kernel write encodes it,
//! `arith::extended_range::write_codes`) as its field's value, over the field's maximum
//! (`metal::format::extended_unorm_field`: a little above the code, which a device's conversion
//! to the UNORM field stores as that code), `BGRA10_XR`'s low six bits zero; `BGR10_XR`'s alpha is
//! 1, its two alpha bits ones, as Metal writes them. The code is the device's arithmetic
//! (`PrecisionNote::DevicePackConversion`).
//!
//! `BGR10_XR_sRGB` and `BGRA10_XR_sRGB` blend in linear light ([`linear_blend`]). When needed the
//! destination is a decoded color fetch. `BGR10_XR_sRGB`'s source is clamped to the values codes 0
//! and 1022 have in a linear attachment ([`clamped`]), and the fetched destination to the same
//! (`lower::texture::extended_unorm::fetched`), each below code 947 after the sRGB encode;
//! `BGRA10_XR_sRGB`'s both to the values of its own codes 0 and 1022. The blend's result can reach
//! code 1023 at the signed sRGB store.
//!
//! A linear XR blend that needs a second output also blends in the function on a device without
//! `dualSrcBlend`, and on every device where the pipeline gives it none
//! (`ExtendedUnormBlend::without_second_output`). Both linear formats also blend here for equations
//! the device cannot express on the codes. The function writes the
//! result as whole codes, clamping the alpha code to `384..=894`. Where it needs a
//! destination it reads the attachment through the feedback loop or an ordered input
//! attachment ([`blend_read`]). It needs no extra image.
//!
//! The color plane of `RGB10A8_2P_XR10` blends here too under an equation Vulkan's blend of it does
//! not cover (`pipeline::extended_blend`): its destination color is read so, and its destination
//! alpha from the alpha plane beside it (`lower::fragment::alpha_plane`), the byte an earlier draw
//! left. The function writes the plane's two alpha bits as zeros. The alpha plane keeps Vulkan's
//! blend of Metal's alpha equation.
//!
//! Where the pipeline blends there, the output is first clamped as Metal's blend clamps its source
//! (measured, an Apple M3 Max under macOS 27.0.1): each color channel to the values of codes 0 and
//! 1022, a NaN to code 0's, and alpha to `[0, 1]`, a NaN to 0. Under a blend that stores the
//! source as it is (one and zero, added) the function writes the clamped output's codes as an
//! unblended one does, which Metal's store is. For a linear attachment blended by Vulkan,
//! it writes the value `X` that makes
//! Vulkan's blend of the codes, with a source factor of one, Metal's blend of the values
//! (`pipeline::extended_blend`): with `r = 510 / m` and `c = 384 / m`, `X = Fs v r + (1 - Fd) c`
//! under an addition, `Fs v r + (1 + Fd) c` under a subtraction, and `v r + c` under a minimum or a
//! maximum, `Fs` and `Fd` Metal's factors' values from the clamped output; `BGR10_XR`'s alpha is 1,
//! but where the blend's factors read the source's alpha from this output
//! (`pipeline::extended_blend::lane_alpha`), which holds the clamped output's alpha there, and the
//! blend's alpha factors of zero store its two alpha bits as zeros.
//!
//! A fade by the blend color that Vulkan's blend constants weigh takes the plain `v r + c` too
//! (`pipeline::extended_blend::by_constants`). A blend the function computes reads a factor of the
//! blend color from the encoder (`PushField::BlendColor`), clamped as the source is.

use crate::device::requirements::VkFeature;
use crate::error::{
    Attachment, Capability, Error, Feature, FormatCause, RuntimeInput, Unsupported,
};
use crate::lower::arith::extended_range::{per_lane_f, write_codes};
use crate::lower::arith::{FloatFmt, Form};
use crate::lower::fragment::alpha_plane;
use crate::lower::select::SelectCx;
use crate::metal::format::{extended_unorm_field, ExtendedRange};
use crate::metal::state::reads_second_output;
use crate::metal::{BlendFactor, BlendOperation};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::extended_blend::{
    by_constants, covered, lane_alpha, notes, plane_multiply, reads_alpha_plane, reads_blend_color,
    takes_shader_blend, ShaderBlend,
};
use crate::pipeline::lower_inputs::{ColorForm, ExtendedUnormColor};
use crate::pipeline::stage_io::{IoNumeric, IoType};
use crate::pipeline::sym::{PushField, SampledType, Stage};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{BinOp, ConvOp, GlslOp, Type};

/// The color plane of `RGB10A8_2P_XR10` uses linear `BGR10_XR` codes.
const PLANE_CODES: ExtendedRange = ExtendedRange::Bgr10 { srgb: false };

/// Plan output `f` (dual-source `index`) of a fragment function to color attachment `color`: where
/// the attachment holds UNORM codes (`ColorForm::Unorm`) and the output is a first output of
/// `float` or `half`, record the attachment on the interface (`StageIo::held_colors`) and the
/// encode each return stores, and give the type the output variable is declared with, four
/// `float`s. `None` where the output is stored as it is: another attachment's, a second output, or
/// an integer output (link refuses its pipeline).
pub(super) fn plan(
    cx: &mut SelectCx<'_>,
    color: u32,
    index: u32,
    f: Form,
) -> Result<Option<IoType>, Error> {
    if cx.stage != Stage::Fragment || index != 0 {
        return Ok(None);
    }
    let Some(e) = cx.inputs.held(color).unorm() else {
        return Ok(None);
    };
    let Some(fmt) = f.float_fmt() else {
        return Ok(None);
    };
    if !matches!(fmt, FloatFmt::F32 | FloatFmt::Half) {
        return Err(Unsupported::not_implemented(Feature::Format).into());
    }
    // The codes the function stores are the device's arithmetic (`write_codes` in [`encode`]). It
    // stores none where Vulkan blends the image's codes, whose note is `ExtendedRangeBlend`.
    let shader = e
        .blend
        .and_then(|b| takes_shader_blend(e.pixel_format, &b, cx.profile));
    let vulkan_blends =
        shader.is_none() && e.blend.is_some_and(|b| !b.stores_source(e.pixel_format));
    if !vulkan_blends {
        cx.precision.insert(PrecisionNote::DevicePackConversion);
    }
    if let Some(b) = e.blend {
        if let Some(blend) = shader {
            cx.families.stage_io.shader_blends.insert(color, blend);
            if blend == ShaderBlend::Fetch {
                if !ExtendedRange::srgb_codes(e.pixel_format) {
                    blend_read(cx, color)?;
                }
                let plane = match reads_alpha_plane(e.pixel_format, &b) {
                    true => Some(alpha_plane(cx, color, e)?),
                    false => None,
                };
                crate::lower::fragment::plan_fetch(cx, color, f, plane)?;
                if let Some(plane) = plane {
                    cx.families.stage_io.blended_planes.insert(color, plane);
                }
                cx.precision.insert(PrecisionNote::ExtendedRangeFetch);
            }
            if reads_blend_color(e.pixel_format, &b) {
                cx.push.insert(PushField::BlendColor);
            }
            cx.precision.insert(PrecisionNote::ExtendedRangeBlend);
        } else if covered(e.pixel_format, &b) {
            cx.precision.extend(notes(e.pixel_format, &b));
        } else {
            let cause = match e.plane {
                Some(_) => FormatCause::TwoPlaneBlend,
                None => FormatCause::ExtendedRangeBlend,
            };
            return Err(Unsupported::format_use(cause).into());
        }
    }
    let sp = &mut cx.families.stage_io;
    sp.interface.hold(color).form = ColorForm::Unorm(e);
    sp.extended_unorm.insert(color, e);
    Ok(Some(IoType {
        numeric: IoNumeric::Float,
        components: 4,
        source_bits: 32,
        bfloat: false,
    }))
}

/// Plan how a blend the function computes at attachment `color` reads its destination (the module
/// docs): through the attachment feedback loop where the profile
/// enables it, which needs nothing more; else in place through the colour's input attachment,
/// ordered within a draw, where the profile enables `rasterizationOrderColorAttachmentAccess`: the
/// colour joins `FragmentPlan::ordered_colors`, whose module requires that feature, so a consumer
/// renders it only in a subpass that orders its input reads. `NeedsInput(OrderedColorInput)` where
/// the inputs give the colour no input attachment of its numeric class to read in place (tile
/// images, which only the loop's devices take, and an arrayed fetch, whose element alone reads an
/// array, among them). Refused (`FramebufferFetch`, at the attachment) on a profile with neither,
/// naming the loop and the ordering.
pub(super) fn blend_read(cx: &mut SelectCx<'_>, color: u32) -> Result<(), Error> {
    let enabled = &cx.profile.fields().enabled.features;
    let looped = VkFeature::AttachmentFeedbackLoopLayout;
    if enabled.contains(&looped) {
        return Ok(());
    }
    if !enabled.contains(&VkFeature::RasterizationOrderColorAttachmentAccess) {
        let refused = Unsupported::needs_any_of(
            Feature::FramebufferFetch,
            vec![
                vec![Capability::Feature(VkFeature::AttachmentFeedbackLoopLayout)],
                vec![Capability::Feature(
                    VkFeature::RasterizationOrderColorAttachmentAccess,
                )],
            ],
        );
        return Err(refused.at_attachment(Attachment::Color(color)).into());
    }
    // A padded format's words are unsigned integers.
    let class = match cx.inputs.held(color).raw() {
        Some(_) => SampledType::Uint,
        None => SampledType::Float,
    };
    if cx.inputs.input_attachments.get(&color) != Some(&class)
        || cx.inputs.tile_image_attachments
        || cx.inputs.arrayed_fetches.contains(&color)
        || cx.inputs.volume_fetches.contains(&color)
    {
        return Err(Error::NeedsInput(RuntimeInput::OrderedColorInput));
    }
    cx.families.fragment.ordered_colors.insert(color);
    Ok(())
}

/// The four `float`s the function stores for output `x` (form `f`, `float` or `half` lanes) to
/// the attachment `e`, in its image's channels (the module docs), beside its second output there,
/// `second`, where the blend it computes weighs by it.
pub(super) fn encode(
    cx: &mut crate::lower::emit::EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (color, e): (u32, ExtendedUnormColor),
    (f, x): (Form, Value),
    second: Option<(Form, Value)>,
) -> BResult<Value> {
    let four = ExtendedRange::alpha_codes(e.pixel_format);
    let (scale, max, _) = extended_unorm_field(four);
    // The code's maximum: 1023, or a 16-bit field's 65535 over the 64 its six low bits count.
    let m = f64::from(max) / f64::from(scale);
    let codes_form = ExtendedRange::of_codes(e.pixel_format).unwrap_or(PLANE_CODES);
    let v = super::extended_color::held(fb, codes_form, f, x)?;
    let v = match e.blend {
        Some(_) => clamped(cx, fb, codes_form, v)?,
        None => v,
    };
    if e.blend.is_some_and(|b| plane_multiply(e.pixel_format, &b)) {
        let one = per_lane_f(fb, [1.0; 4])?;
        let inv = fb.binary(BinOp::FSub, one, v)?;
        let black = per_lane_f(fb, [(384.0 / m) as f32; 4])?;
        return fb.vector_shuffle(inv, black, &[0, 1, 2, 7]);
    }
    // The blend the function computes, where the plan took it (`StageIoPlan::shader_blends`).
    let sp = &cx.plan.families.stage_io;
    let shader = sp.shader_blends.get(&color).copied();
    let plane = sp.blended_planes.get(&color).copied();
    let v = match (e.blend, shader) {
        (Some(b), Some(blend)) => {
            let dst = match blend {
                ShaderBlend::Source => per_lane_f(fb, [0.0; 4])?,
                ShaderBlend::Fetch => {
                    use crate::lower::fragment::{input_texel, plane_alpha};
                    use crate::lower::texture::extended_unorm::{fetched, Fields};
                    let Some(fields) = Fields::of(e.pixel_format) else {
                        return Err(cx.fail("a shader blend of no extended UNORM fields"));
                    };
                    let texel = input_texel(cx, fb, color)?;
                    let texel = fetched(fb, fields, texel)?;
                    match plane {
                        Some(plane) => plane_alpha(cx, fb, color, plane, texel)?,
                        None => texel,
                    }
                }
            };
            let constant = match reads_blend_color(e.pixel_format, &b) {
                true => Some(blend_color(cx, fb, codes_form)?),
                false => None,
            };
            let second = match second {
                Some((f, x)) => {
                    let v = super::extended_color::held(fb, codes_form, f, x)?;
                    Some(clamped(cx, fb, codes_form, v)?)
                }
                None => None,
            };
            let terms = Terms {
                src: v,
                dst,
                constant,
                second,
                own_alpha: four || plane.is_some(),
            };
            // `write_codes` clamps the stored result to the full ten-bit range.
            let rgb = (b.source_rgb, b.destination_rgb, b.rgb_operation);
            let color = linear_blend(cx, fb, rgb, &terms)?;
            let alpha = (b.source_alpha, b.destination_alpha, b.alpha_operation);
            if four && alpha != rgb {
                let a = linear_blend(cx, fb, alpha, &terms)?;
                fb.vector_shuffle(color, a, &[0, 1, 2, 7])?
            } else {
                color
            }
        }
        _ => v,
    };
    let blended = shader.is_none() && e.blend.is_some_and(|b| !b.stores_source(e.pixel_format));
    let fractions = match e.blend {
        Some(b) if blended => {
            let color = corrected(
                fb,
                b.source_rgb,
                b.destination_rgb,
                b.rgb_operation,
                (false, by_constants(&b, false)),
                v,
                m,
            )?;
            let alpha = corrected(
                fb,
                b.source_alpha,
                b.destination_alpha,
                b.alpha_operation,
                (true, by_constants(&b, true)),
                v,
                m,
            )?;
            fb.vector_shuffle(color, alpha, &[0, 1, 2, 7])?
        }
        _ => fractions_of(fb, codes_form, v, four)?,
    };
    if four {
        return fb.vector_shuffle(fractions, fractions, &[2, 1, 0, 3]);
    }
    // `RGB10A8_2P_XR10`'s color plane: its alpha bits zeros, under the function's blend too, or
    // under Vulkan's blend the clamped
    // source alpha, which the blend's factors read and its alpha factors of zero store as zeros.
    if e.plane.is_some() {
        return match blended {
            true => fb.vector_shuffle(fractions, v, &[0, 1, 2, 7]),
            false => {
                let zero = per_lane_f(fb, [0.0; 4])?;
                fb.vector_shuffle(fractions, zero, &[0, 1, 2, 7])
            }
        };
    }
    // `BGR10_XR`, blue in the image's red lane: the clamped source alpha where the blend's factors
    // read it here, which its alpha factors of zero store as zeros; elsewhere 1, its two alpha bits
    // ones.
    if blended && e.blend.is_some_and(|b| lane_alpha(e.pixel_format, &b)) {
        return fb.vector_shuffle(fractions, v, &[2, 1, 0, 7]);
    }
    let one = per_lane_f(fb, [1.0; 4])?;
    fb.vector_shuffle(fractions, one, &[2, 1, 0, 7])
}

/// The normalized fields, red first, of the codes of `form` that the value `v` (a `vec4` of
/// `f32`, red first) stores, `four` where the form holds alpha's.
fn fractions_of(
    fb: &mut FunctionBuilder<'_>,
    form: ExtendedRange,
    v: Value,
    four: bool,
) -> BResult<Value> {
    let (scale, max, offset) = extended_unorm_field(four);
    let codes = write_codes(fb, form, v)?;
    let ft = vec4(fb)?;
    let codes = fb.convert(ConvOp::ConvertUToF, codes, ft)?;
    let scale = per_lane_f(fb, [scale; 4])?;
    let offset = per_lane_f(fb, [offset; 4])?;
    let fields = fb.binary(BinOp::FMul, codes, scale)?;
    let fields = fb.binary(BinOp::FAdd, fields, offset)?;
    let k = per_lane_f(fb, [1.0 / max; 4])?;
    fb.binary(BinOp::FMul, fields, k)
}

/// The four `float`s a store of `v` (a `vec4` of `f32`, red first) writes to an image of the codes
/// of `form`, a `BGR10_XR` or `BGRA10_XR` format's, in the image's channels, as an unblended output
/// of a fragment function does ([`encode`]).
pub(crate) fn stored(
    fb: &mut FunctionBuilder<'_>,
    form: ExtendedRange,
    v: Value,
) -> BResult<Value> {
    let four = matches!(form, ExtendedRange::Bgra10 { .. });
    let fractions = fractions_of(fb, form, v, four)?;
    if four {
        return fb.vector_shuffle(fractions, fractions, &[2, 1, 0, 3]);
    }
    let one = per_lane_f(fb, [1.0; 4])?;
    fb.vector_shuffle(fractions, one, &[2, 1, 0, 7])
}

/// The four `float`s the function stores for output `x` (form `f`, `float` or `half` lanes) to the
/// alpha plane of the `RGB10A8_2P_XR10` attachment `e` (the module docs): the alpha's byte over
/// 255 in every lane, or under a blend of the alpha other than one and zero, added, the alpha
/// clamped as Metal's blend clamps its source.
pub(super) fn plane_value(
    fb: &mut FunctionBuilder<'_>,
    e: ExtendedUnormColor,
    f: Form,
    x: Value,
) -> BResult<Value> {
    let v = super::extended_color::held(fb, PLANE_CODES, f, x)?;
    let a = fb.vector_shuffle(v, v, &[3, 3, 3, 3])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    let one = per_lane_f(fb, [1.0; 4])?;
    let a = fb.glsl(GlslOp::NClamp, &[a, zero, one])?;
    if e.blend.is_some_and(|b| !b.stores_alpha()) {
        return Ok(a);
    }
    let bytes = per_lane_f(fb, [255.0; 4])?;
    let a = fb.binary(BinOp::FMul, a, bytes)?;
    let a = fb.glsl(GlslOp::RoundEven, &[a])?;
    let k = per_lane_f(fb, [1.0 / 255.0; 4])?;
    fb.binary(BinOp::FMul, a, k)
}

/// `v` (a `vec4` of `f32`, red first), an output to an attachment that holds `form`'s codes,
/// clamped as Metal's blend clamps its source (the module docs): red, green and blue to the values
/// of codes 0 and 1022, alpha to `[0, 1]`, a NaN to the lower bound.
fn clamped(
    cx: &mut crate::lower::emit::EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    form: ExtendedRange,
    v: Value,
) -> BResult<Value> {
    // The values of codes 0 and 1022 as the linear codes read them, `(c - 384) / 510`, for
    // `BGR10_XR_sRGB` too: its source is a linear-light value, which Metal's blend clamps to these
    // before the sRGB encode (code 947 at the top), not to the decodes of its own codes 0 and 1022
    // (the Apple M3 Max's `xr-blend-bgr10xr-srgb-one-zero`: every channel past 1.2510 stores code
    // 947, and a NaN code 0). `BGRA10_XR_sRGB`'s is clamped to those decodes
    // (`xr-blend-bgra10xr-srgb-one-zero`: such a channel stores its own code, up to 1022).
    let bounds = match form {
        ExtendedRange::Bgra10 { srgb: true } => form,
        _ => PLANE_CODES,
    };
    let (Some(low), Some(high)) = (bounds.read_value(0, false), bounds.read_value(1022, false))
    else {
        return Err(cx.fail("an extended UNORM blend without XR color codes"));
    };
    let lo = per_lane_f(fb, [low, low, low, 0.0])?;
    let hi = per_lane_f(fb, [high, high, high, 1.0])?;
    fb.glsl(GlslOp::NClamp, &[v, lo, hi])
}

/// The encoder's blend color (`PushField::BlendColor`, red first) as a `vec4` of `f32`, clamped as
/// the source of a blend at an attachment that holds `form`'s codes ([`clamped`]).
fn blend_color(
    cx: &mut crate::lower::emit::EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    form: ExtendedRange,
) -> BResult<Value> {
    let color = encoder_blend_color(cx, fb)?;
    clamped(cx, fb, form, color)
}

/// The encoder's blend color (`PushField::BlendColor`, red first) as a `vec4` of `f32`.
pub(super) fn encoder_blend_color(
    cx: &mut crate::lower::emit::EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
) -> BResult<Value> {
    let field = cx.push_field(fb, PushField::BlendColor)?;
    let bits = fb.composite_extract(field, &[0])?;
    let ty = vec4(fb)?;
    fb.convert(ConvOp::Bitcast, bits, ty)
}

/// What the terms of a blend the function computes ([`linear_blend`]) are made of.
pub(super) struct Terms {
    /// The function's output, clamped, and the decoded attachment (zeros where no term reads it).
    pub src: Value,
    pub dst: Value,
    /// The encoder's blend color ([`blend_color`]), where a term reads it.
    pub constant: Option<Value>,
    /// The function's second output, where a term reads it.
    pub second: Option<Value>,
    /// Whether the decoded attachment holds an alpha of its own, which its fourth lane is.
    pub own_alpha: bool,
}

/// The `vec4` of `f32` type.
fn vec4(fb: &mut FunctionBuilder<'_>) -> BResult<crate::spirv::ids::TypeId> {
    let f32_ = fb.f32_ty()?;
    fb.module().ty(Type::Vector { elem: f32_, len: 4 })
}

/// One equation of the blend of the linear output with the decoded attachment.
/// In lane three a color factor reads alpha. On a `BGRA10_XR` format the destination
/// has its own alpha, as on `RGB10A8_2P_XR10`, whose alpha plane it is read from. On both BGR
/// formats `factor` uses one for it.
pub(super) fn linear_blend(
    cx: &mut crate::lower::emit::EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (source, destination, op): (BlendFactor, BlendFactor, BlendOperation),
    &Terms {
        src,
        dst,
        constant,
        second,
        own_alpha,
    }: &Terms,
) -> BResult<Value> {
    use BlendFactor as F;
    use BlendOperation as O;
    match op {
        O::Min => return fb.glsl(GlslOp::FMin, &[src, dst]),
        O::Max => return fb.glsl(GlslOp::FMax, &[src, dst]),
        _ => {}
    }
    let mut weight = |fb: &mut FunctionBuilder<'_>, f| match f {
        F::DestinationAlpha if own_alpha => fb.vector_shuffle(dst, dst, &[3; 4]),
        F::OneMinusDestinationAlpha | F::SourceAlphaSaturated if own_alpha => {
            let one = per_lane_f(fb, [1.0; 4])?;
            let da = fb.vector_shuffle(dst, dst, &[3; 4])?;
            let inv = fb.binary(BinOp::FSub, one, da)?;
            if f == F::OneMinusDestinationAlpha {
                return Ok(inv);
            }
            // Metal's saturated source alpha is min(As, 1 - Ad) in RGB and one in alpha.
            let a = fb.vector_shuffle(src, src, &[3; 4])?;
            let rgb = fb.glsl(GlslOp::FMin, &[a, inv])?;
            fb.vector_shuffle(rgb, one, &[0, 1, 2, 7])
        }
        F::DestinationColor => Ok(dst),
        F::OneMinusDestinationColor => {
            let one = per_lane_f(fb, [1.0; 4])?;
            fb.binary(BinOp::FSub, one, dst)
        }
        F::BlendColor
        | F::OneMinusBlendColor
        | F::BlendAlpha
        | F::OneMinusBlendAlpha
        | F::Source1Color
        | F::OneMinusSource1Color
        | F::Source1Alpha
        | F::OneMinusSource1Alpha => {
            let term = match reads_second_output(f) {
                true => second,
                false => constant,
            };
            let Some(color) = term else {
                return Err(cx.fail("a blend by an unplanned blend color or second output"));
            };
            let value = match f {
                F::BlendColor
                | F::OneMinusBlendColor
                | F::Source1Color
                | F::OneMinusSource1Color => color,
                _ => fb.vector_shuffle(color, color, &[3; 4])?,
            };
            if matches!(
                f,
                F::BlendColor | F::BlendAlpha | F::Source1Color | F::Source1Alpha
            ) {
                return Ok(value);
            }
            let one = per_lane_f(fb, [1.0; 4])?;
            fb.binary(BinOp::FSub, one, value)
        }
        _ => factor(fb, f, false, src),
    };
    let fs = weight(fb, source)?;
    let fd = weight(fb, destination)?;
    let s = fb.binary(BinOp::FMul, fs, src)?;
    let d = fb.binary(BinOp::FMul, fd, dst)?;
    match op {
        O::Add => fb.binary(BinOp::FAdd, s, d),
        O::Subtract => fb.binary(BinOp::FSub, s, d),
        O::ReverseSubtract => fb.binary(BinOp::FSub, d, s),
        _ => Err(cx.fail("unplanned XR blend operation")),
    }
}

/// `X` of the term of Metal's source factor `src`, destination factor `dst` and operation `op`
/// for the `half` output `v` (a `vec4` of `f32`), each lane's, a term of the alpha where `alpha`
/// (whose source color factors read the source's alpha), at codes of maximum `m`, the plain one
/// where Vulkan's blend constants fade it, `faded` (the module docs).
fn corrected(
    fb: &mut FunctionBuilder<'_>,
    src: BlendFactor,
    dst: BlendFactor,
    op: BlendOperation,
    (alpha, faded): (bool, bool),
    v: Value,
    m: f64,
) -> BResult<Value> {
    let r = per_lane_f(fb, [(510.0 / m) as f32; 4])?;
    let c = per_lane_f(fb, [(384.0 / m) as f32; 4])?;
    let one = per_lane_f(fb, [1.0; 4])?;
    let s = match op {
        _ if faded => v,
        BlendOperation::Min | BlendOperation::Max => v,
        _ => {
            let fs = factor(fb, src, alpha, v)?;
            fb.binary(BinOp::FMul, fs, v)?
        }
    };
    let scaled = fb.binary(BinOp::FMul, s, r)?;
    let weight = match op {
        _ if faded => one,
        BlendOperation::Min | BlendOperation::Max => one,
        BlendOperation::Subtract => {
            let fd = factor(fb, dst, alpha, v)?;
            fb.binary(BinOp::FAdd, one, fd)?
        }
        _ => {
            let fd = factor(fb, dst, alpha, v)?;
            fb.binary(BinOp::FSub, one, fd)?
        }
    };
    let offset = fb.binary(BinOp::FMul, weight, c)?;
    fb.binary(BinOp::FAdd, scaled, offset)
}

/// The value of Metal's factor `f` in each lane for the `half` output `v`, of a term of the
/// alpha where `alpha`: the factors `pipeline::extended_blend` covers, at a `BGR10_XR` attachment
/// whose destination alpha Metal reads as 1. A factor it does not cover is refused before
/// (`plan`), and reads 0 here.
fn factor(fb: &mut FunctionBuilder<'_>, f: BlendFactor, alpha: bool, v: Value) -> BResult<Value> {
    use BlendFactor as F;
    let a = fb.vector_shuffle(v, v, &[3, 3, 3, 3])?;
    let source = match alpha {
        true => a,
        false => v,
    };
    let one = per_lane_f(fb, [1.0; 4])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    Ok(match f {
        F::One | F::DestinationAlpha => one,
        F::SourceColor => source,
        F::OneMinusSourceColor => fb.binary(BinOp::FSub, one, source)?,
        F::SourceAlpha => a,
        F::OneMinusSourceAlpha => fb.binary(BinOp::FSub, one, a)?,
        // Metal's saturated source alpha is `min(a, 1 - 1)` in a color term, 1 in an alpha one.
        F::SourceAlphaSaturated if alpha => one,
        F::SourceAlphaSaturated => fb.glsl(GlslOp::FMin, &[a, zero])?,
        _ => zero,
    })
}

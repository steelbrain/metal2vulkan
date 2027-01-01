//! The blend a fragment function computes at an `ARGB8Unorm`, an RGBX or a padded 10-bit attachment
//! (`HeldColor::blend`).
//!
//! The image of an `ARGB8Unorm` or an RGBX attachment holds no alpha where Vulkan's blend looks for
//! the source's: an `ARGB8Unorm` one holds Metal's channels rotated, an RGBX one the bits of green.
//! Vulkan's blend of it then reads the source's alpha from a second output of the function
//! (`pipeline::rotated_blend`), which Vulkan allows at color 0 of a function that writes no other
//! attachment, by a `maxFragmentDualSrcAttachments` of 1. At any other attachment, and beside
//! another written one, the function computes Metal's equation itself, on every device
//! (`color_writes::Attachments::second_output`); and at every attachment one that no Vulkan state
//! gives over such an image: by the destination's alpha in a color factor, by the saturated source
//! alpha, by the blend color where the constants cannot hold it for the image, by another operation
//! of the alpha than of the color, and by the function's own second output beside a factor the image
//! does not answer (`color_writes::blends_in_function`).
//!
//! A padded format's attachment (`R10Unorm_X6`, `RG10Unorm_X12`, their `_sRGB` twins and
//! `RGB10A2Unorm_sRGB`) holds its words in an unsigned integer image, which no device blends: the
//! function computes every blend of it but one that stores its source as it is.
//!
//! It reads the destination as the extended-range blends do (`extended_unorm_color::blend_read`):
//! through the attachment feedback loop where the profile enables it, ordered between draws alone
//! (`PrecisionNote::UnorderedFetchWithinDraw`), else in place in rasterization order. A device with
//! neither refuses the state (`FramebufferFetch`). A blend that weighs the source alone reads
//! nothing. The texel is in Metal's channels: through the pushed element by its view's components,
//! in place by a shuffle (`HeldAlpha::Rotated`), an RGBX one's alpha one; a padded one's are the
//! `half`s of its words' codes, a missing color channel zero and a missing alpha one
//! (`arith::extended_range::decode`), where Metal's tile holds, after a draw or a clear of the same
//! pass, the `half` it wrote (`PrecisionNote::ExtendedRangeFetch`).
//!
//! A second output of the function's own is a value of the blend: it is stored nowhere, so it needs
//! no `dualSrcBlend`.
//!
//! [`blend`] works in Metal's channels, before the output is rotated or its green copied to X. At a
//! normalized attachment the source, the second source and the blend color are clamped to
//! `[0, 1]`, a NaN to 0, and the device's conversion clamps the result. Metal clamps none of a
//! padded one's: a `float` output is rounded to `half` as an unblended one is, and the result's
//! codes are stored (`arith::extended_range::encode`). The arithmetic is the device's `float`
//! (`PrecisionNote::DeviceArithmetic`), where Metal's blend fuses the destination's product, or
//! rounds each step of a padded one's to `half` (within two codes on 8,192 random texels of each
//! `padded-blend` case of the conformance suite, computed so and compared with Metal's records).

use crate::error::{Attachment, DescriptorError, Error, FormatCause, MetalAnswer, Unsupported};
use crate::lower::arith::extended_range::{decode, encode, per_lane_f};
use crate::lower::arith::Form;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::metal::format::ExtendedRange;
use crate::metal::state::reads_second_output;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::extended_blend::{needs, takes_shader_blend, weighs_blend_color, ShaderBlend};
use crate::pipeline::lower_inputs::{ColorForm, ExtendedUnormBlend, FunctionBlend};
use crate::pipeline::sym::PushField;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::GlslOp;

use super::extended_color::{four_lanes, held, raw_components};
use super::extended_unorm_color::{blend_read, encoder_blend_color, linear_blend, Terms};

/// A blend [`plan`] took: what it computes, and what it needs of the destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Planned {
    blend: FunctionBlend,
    needs: ShaderBlend,
    /// The attachment stores an alpha (`ColorForm::stores_alpha`).
    alpha: bool,
    /// The padded format whose words the image holds.
    padded: Option<ExtendedRange>,
}

impl Planned {
    /// Whether [`blend`] gives the words the attachment stores, a padded format's, rather than the
    /// blended output.
    pub(super) fn stores_words(&self) -> bool {
        self.padded.is_some()
    }
}

/// Whether a factor of `b` at an attachment that stores an alpha where `alpha` reads the function's
/// second output. A minimum and a maximum read no factor.
fn weighs_second(b: &ExtendedUnormBlend, alpha: bool) -> bool {
    use crate::metal::BlendOperation as O;
    let weighs = |op, factors: [_; 2]| {
        !matches!(op, O::Min | O::Max) && factors.into_iter().any(reads_second_output)
    };
    weighs(b.rgb_operation, [b.source_rgb, b.destination_rgb])
        || alpha && weighs(b.alpha_operation, [b.source_alpha, b.destination_alpha])
}

/// The blend the function computes at color attachment `color`, where it computes one, and whether
/// the attachment stores an alpha: this module's (`HeldColor::blend`), or that of an extended-range
/// attachment's codes (`stage_io::extended_unorm_color`).
pub(super) fn computed(cx: &SelectCx<'_>, color: u32) -> Option<(ExtendedUnormBlend, bool)> {
    let held = cx.inputs.held(color);
    if let Some(b) = held.blend {
        return Some((b.equation, held.form.stores_alpha()));
    }
    let e = held.unorm()?;
    let b = e.blend?;
    takes_shader_blend(e.pixel_format, &b, cx.profile)?;
    Some((b, ExtendedRange::alpha_codes(e.pixel_format)))
}

/// Plan the function's own second output to color attachment `color`, `second` (the returned field
/// and its form), as a value of the blend it computes there ([`computed`]), where a factor of that
/// reads it. A blend by a second output the function does not return is Metal's pipeline error.
pub(super) fn plan_second(
    cx: &mut SelectCx<'_>,
    color: u32,
    second: Option<(u32, Form)>,
) -> Result<(), Error> {
    if !computed(cx, color).is_some_and(|(b, alpha)| weighs_second(&b, alpha)) {
        return Ok(());
    }
    let Some(second) = second.filter(|(_, f)| f.float_fmt().is_some()) else {
        return Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: color,
            metal: MetalAnswer::NilWithError,
        }));
    };
    cx.families.stage_io.blend_seconds.insert(color, second);
    Ok(())
}

/// Plan the blend `blend` of a fragment function's first output of form `f`, float lanes, to color
/// attachment `color` (the module docs).
pub(super) fn plan(
    cx: &mut SelectCx<'_>,
    color: u32,
    f: Form,
    blend: FunctionBlend,
) -> Result<(), Error> {
    let form = cx.inputs.held(color).form;
    let alpha = form.stores_alpha();
    let b = &blend.equation;
    let Some(needs) = needs(&blend, alpha) else {
        let cause = match form {
            ColorForm::XChannel => FormatCause::XChannelBlend,
            ColorForm::Raw(_) => FormatCause::ExtendedRangeBlend,
            _ => FormatCause::RotatedBlend,
        };
        let refused = Unsupported::format_use(cause);
        return Err(refused.at_attachment(Attachment::Color(color)).into());
    };
    let padded = match form {
        ColorForm::Raw(e) => Some(e.form),
        _ => None,
    };
    if needs == ShaderBlend::Fetch {
        blend_read(cx, color)?;
        crate::lower::fragment::plan_fetch(cx, color, f, None)?;
        cx.precision.insert(match padded {
            Some(_) => PrecisionNote::ExtendedRangeFetch,
            None => PrecisionNote::DeviceTexelConversion,
        });
    }
    if weighs_blend_color(b, alpha) {
        cx.push.insert(PushField::BlendColor);
    }
    cx.precision.insert(PrecisionNote::DeviceArithmetic);
    let planned = Planned {
        blend,
        needs,
        alpha,
        padded,
    };
    let sp = &mut cx.families.stage_io;
    sp.interface.hold(color).blend = Some(blend);
    sp.function_blends.insert(color, planned);
    Ok(())
}

/// Output `x` of form `f` to color attachment `color`, beside its second output there, `second`,
/// where the blend weighs by it, blended by `planned` in Metal's channels (the module docs): four
/// lanes; or, at a padded format's attachment, the raw components of the words the blend
/// stores.
pub(super) fn blend(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (color, planned): (u32, Planned),
    (f, x): (Form, Value),
    second: Option<(Form, Value)>,
) -> BResult<Value> {
    let Planned {
        blend,
        needs,
        alpha,
        padded,
    } = planned;
    let zeros = per_lane_f(fb, [0.0; 4])?;
    let ones = per_lane_f(fb, [1.0; 4])?;
    let clamped = |fb: &mut FunctionBuilder<'_>, v| match blend.normalized {
        true => fb.glsl(GlslOp::NClamp, &[v, zeros, ones]),
        false => Ok(v),
    };
    // A second output of fewer lanes than four carries an alpha of one.
    let source = |fb: &mut FunctionBuilder<'_>, f: Form, v| match padded {
        Some(form) => held(fb, form, f, v),
        None => {
            let v = four_lanes(fb, f, v)?;
            clamped(fb, v)
        }
    };
    let src = source(fb, f, x)?;
    let second = match second {
        Some((f, x)) => Some(source(fb, f, x)?),
        None => None,
    };
    let dst = match needs {
        ShaderBlend::Source => zeros,
        ShaderBlend::Fetch => {
            let texel = crate::lower::fragment::input_texel(cx, fb, color)?;
            match padded {
                Some(form) => decode(fb, form, texel, true)?,
                None => texel,
            }
        }
    };
    let b = blend.equation;
    let constant = match weighs_blend_color(&b, alpha) {
        true => {
            let color = encoder_blend_color(cx, fb)?;
            Some(clamped(fb, color)?)
        }
        false => None,
    };
    let terms = Terms {
        src,
        dst,
        constant,
        second,
        own_alpha: alpha,
    };
    let rgb = (b.source_rgb, b.destination_rgb, b.rgb_operation);
    let of_alpha = (b.source_alpha, b.destination_alpha, b.alpha_operation);
    let out = linear_blend(cx, fb, rgb, &terms)?;
    let out = match alpha && of_alpha != rgb {
        true => {
            let a = linear_blend(cx, fb, of_alpha, &terms)?;
            fb.vector_shuffle(out, a, &[0, 1, 2, 7])?
        }
        false => out,
    };
    match padded {
        Some(form) => {
            let texel = encode(fb, form, out)?;
            raw_components(fb, form, texel)
        }
        None => Ok(out),
    }
}

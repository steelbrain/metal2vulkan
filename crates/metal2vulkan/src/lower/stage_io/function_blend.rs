//! The blend a fragment function computes at an `ARGB8Unorm` or an RGBX attachment
//! (`HeldColor::blend`).
//!
//! The image of such an attachment holds no alpha where Vulkan's blend looks for the source's: an
//! `ARGB8Unorm` one holds Metal's channels rotated, an RGBX one the bits of green. Vulkan's blend
//! of it then reads the source's alpha from a second output of the function
//! (`pipeline::rotated_blend`), which Vulkan allows at color 0 of a function that writes no other
//! attachment, by a `maxFragmentDualSrcAttachments` of 1. At any other attachment, and beside
//! another written one, the function computes Metal's equation itself, on every device
//! (`color_writes::Attachments::second_output`); and at every attachment one that no Vulkan state
//! gives over such an image: by the destination's alpha in a color factor, by the saturated source
//! alpha, by the blend color where the constants cannot hold it for the image, and by another
//! operation of the alpha than of the color (`color_writes::blends_in_function`).
//!
//! It reads the destination as the extended-range blends do (`extended_unorm_color::blend_read`):
//! through the attachment feedback loop where the profile enables it, ordered between draws alone
//! (`PrecisionNote::UnorderedFetchWithinDraw`), else in place in rasterization order. A device with
//! neither refuses the state (`FramebufferFetch`). A blend that weighs the source alone reads
//! nothing. The texel is in Metal's channels: through the pushed element by its view's components,
//! in place by a shuffle (`HeldAlpha::Rotated`), an RGBX one's alpha one.
//!
//! [`blend`] works in Metal's channels, before the output is rotated or its green copied to X. At a
//! normalized attachment the source and the blend color are clamped to `[0, 1]`, a NaN to 0, and
//! the device's conversion clamps the result. The arithmetic is the device's `float`
//! (`PrecisionNote::DeviceArithmetic`), where Metal's blend fuses the destination's product.

use crate::error::{Attachment, Error, FormatCause, Unsupported};
use crate::lower::arith::extended_range::per_lane_f;
use crate::lower::arith::Form;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::extended_blend::{needs, weighs_blend_color, ShaderBlend};
use crate::pipeline::lower_inputs::{ColorForm, FunctionBlend};
use crate::pipeline::sym::PushField;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::GlslOp;

use super::extended_unorm_color::{blend_read, encoder_blend_color, linear_blend, Terms};

/// A blend [`plan`] took: what it computes, and what it needs of the destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Planned {
    blend: FunctionBlend,
    needs: ShaderBlend,
    /// The image holds an alpha, rotated; an RGBX one holds none.
    alpha: bool,
}

/// Plan the blend `blend` of a fragment function's first output of form `f`, three or four float
/// lanes, to color attachment `color` (the module docs).
pub(super) fn plan(
    cx: &mut SelectCx<'_>,
    color: u32,
    f: Form,
    blend: FunctionBlend,
) -> Result<(), Error> {
    let alpha = !matches!(cx.inputs.held(color).form, ColorForm::XChannel);
    let b = &blend.equation;
    let Some(needs) = needs(&blend, !alpha) else {
        let cause = match alpha {
            true => FormatCause::RotatedBlend,
            false => FormatCause::XChannelBlend,
        };
        let refused = Unsupported::format_use(cause);
        return Err(refused.at_attachment(Attachment::Color(color)).into());
    };
    if needs == ShaderBlend::Fetch {
        blend_read(cx, color)?;
        crate::lower::fragment::plan_fetch(cx, color, f, None)?;
        cx.precision.insert(PrecisionNote::DeviceTexelConversion);
    }
    if weighs_blend_color(b, alpha) {
        cx.push.insert(PushField::BlendColor);
    }
    cx.precision.insert(PrecisionNote::DeviceArithmetic);
    let planned = Planned {
        blend,
        needs,
        alpha,
    };
    let sp = &mut cx.families.stage_io;
    sp.interface.hold(color).blend = Some(blend);
    sp.function_blends.insert(color, planned);
    Ok(())
}

/// Output `x`, four `float` or `half` lanes, to color attachment `color`, blended by `planned` in
/// Metal's channels (the module docs).
pub(super) fn blend(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
    planned: Planned,
    x: Value,
) -> BResult<Value> {
    let Planned {
        blend,
        needs,
        alpha,
    } = planned;
    let zeros = per_lane_f(fb, [0.0; 4])?;
    let ones = per_lane_f(fb, [1.0; 4])?;
    let held = |fb: &mut FunctionBuilder<'_>, v| match blend.normalized {
        true => fb.glsl(GlslOp::NClamp, &[v, zeros, ones]),
        false => Ok(v),
    };
    let src = held(fb, x)?;
    let dst = match needs {
        ShaderBlend::Source => zeros,
        ShaderBlend::Fetch => crate::lower::fragment::input_texel(cx, fb, color)?,
    };
    let b = blend.equation;
    let constant = match weighs_blend_color(&b, alpha) {
        true => {
            let color = encoder_blend_color(cx, fb)?;
            Some(held(fb, color)?)
        }
        false => None,
    };
    let terms = Terms {
        src,
        dst,
        constant,
        own_alpha: alpha,
    };
    let rgb = (b.source_rgb, b.destination_rgb, b.rgb_operation);
    let of_alpha = (b.source_alpha, b.destination_alpha, b.alpha_operation);
    let out = linear_blend(cx, fb, rgb, &terms)?;
    match alpha && of_alpha != rgb {
        true => {
            let a = linear_blend(cx, fb, of_alpha, &terms)?;
            fb.vector_shuffle(out, a, &[0, 1, 2, 7])
        }
        false => Ok(out),
    }
}

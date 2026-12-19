//! A fragment function's color outputs as the device converts them: which channels the function
//! rounds itself, from `LoweringInputs::color_writes`, under the rounding Metal's
//! `textureWriteRoundingMode` asks for (`arith::color_write`).
//!
//! The function records the map it compiled under for each attachment it writes
//! (`StageIo::color_writes`, which link checks against the pipeline's), and writes each lane as
//! computed, the device's conversion storing it, but for a half-float channel under
//! `TextureWriteRoundingMode::NearestEven` (`color_writes::HALF_NEAREST`), which no device's
//! conversion of Metal's default does, and a two-plane YCbCr attachment's red, green and blue,
//! whose image of `half`s Metal's tile rounds so at either mode (`metal::format::ycbcr_renders`):
//! the function rounds it to nearest even on every profile, and the device's conversion of the
//! rounded half is exact. A `half` output (held widened) to a half-float channel is already a
//! half, and rounds nowhere. A `bfloat` output never arrives: Metal's compiler rejects one, and
//! the stage's outputs refuse it before (`legal::refuse_bfloat_color`). An integer output to a
//! channel with a rule is Metal's pipeline error, which link refuses (`ColorAttachment`): nothing
//! converts it.
//!
//! The map names only what changes these words (`color_writes::words`): every channel the
//! function does not round is `ChannelWrite::Device`. So one module serves every format whose
//! writes lower alike. What a pipeline's own attachment makes of each output is the pipeline's,
//! and link notes it (`color_writes::conversion_notes`): the device's conversion
//! (`PrecisionNote::DeviceColorConversion`), the device's rounding of a blend Metal rounds to
//! nearest even (`PrecisionNote::BlendedWriteRounding`), and the NaN a half-float channel stores
//! as the device's conversion encodes it (`PrecisionNote::DeviceNanEncoding`: Metal stores a
//! `float` NaN as `0x7e00` and a `half` NaN's own bits, and a `half` output reaches the
//! attachment held widened by the device's conversion, whose NaN is the device's; measured:
//! NVIDIA's stores `0x7fff`, ANV and RADV store `0xfe00`, lavapipe quiets or canonicalizes a
//! `half` NaN, MoltenVK canonicalizes it). For that the function records each `float` and `half`
//! output to an attachment of the map (`StageIo::float_colors`): its lanes, whether it is a
//! `half`, and whether every return of it holds a constant none of whose lanes is a NaN
//! (`stage_io::returns_no_nan`), which stores none.
//!
//! An attachment no lane of which rounds is not listed as rounded: it keeps its Vulkan blend of
//! one and zero, through which the facts were measured too. An attachment a lane of
//! which rounds is listed as rounded (`rounded_colors`), and takes no Vulkan blend of one and zero.

use crate::lower::arith::color_write;
use crate::lower::arith::{FloatFmt, Form};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::pipeline::color_writes::{self, LaneWrite};
use crate::pipeline::lower_inputs::ChannelWrite;
use crate::pipeline::stage_io::FloatColor;
use crate::pipeline::sym::Stage;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;

/// Plan the write of a fragment function's output of form `f` to color attachment `color`
/// (dual-source index 0), through an output variable (see the module docs). `nan_free`: every
/// value the function returns there is a constant none of whose lanes is a NaN, which stores no
/// NaN.
pub(crate) fn plan(
    cx: &mut SelectCx<'_>,
    color: u32,
    f: Form,
    nan_free: bool,
) -> Result<(), crate::error::Error> {
    if cx.stage != Stage::Fragment {
        return Ok(());
    }
    let Some(rules) = cx.inputs.color_writes.get(&color).copied() else {
        return Ok(());
    };
    if rules[0] == Some(ChannelWrite::OrderedAdd) {
        use crate::pipeline::sym::{PushField, SampledType};
        if cx.inputs.input_attachments.get(&color) != Some(&SampledType::Float)
            || cx.inputs.tile_image_attachments
            || cx.inputs.arrayed_fetches.contains(&color)
        {
            return Err(crate::error::Error::NeedsInput(
                crate::error::RuntimeInput::OrderedColorInput,
            ));
        }
        if f.float_fmt() != Some(FloatFmt::F32) || cx.inputs.multisampled {
            return Err(crate::error::Unsupported::not_implemented(
                crate::error::Feature::FramebufferFetch,
            )
            .into());
        }
        cx.families
            .fragment
            .inputs
            .insert(color, SampledType::Float);
        cx.families.fragment.in_place_colors.insert(color, false);
        cx.push.insert(PushField::FetchedColor {
            color,
            texels: SampledType::Float,
        });
        cx.facts
            .insert(crate::pipeline::facts::RuntimeFact::FramebufferFetch { color });
    }
    let io = &mut cx.families.stage_io.interface;
    io.color_writes.insert(color, rules);
    let half = match f.float_fmt() {
        Some(FloatFmt::F32) => false,
        Some(FloatFmt::Half) => true,
        // No other output is converted: an integer's, or one the stage refused.
        _ => return Ok(()),
    };
    let lanes = f.lanes;
    let output = FloatColor {
        lanes,
        half,
        nan_free,
    };
    io.float_colors.insert(color, output);
    let mut rounded = [None; 4];
    for (slot, rule) in rounded.iter_mut().zip(rules).take(usize::from(lanes)) {
        *slot = rule.filter(|&rule| color_writes::lane_write(rule, half) == LaneWrite::Rounded);
    }
    if !rounded.iter().any(Option::is_some) {
        return Ok(());
    }
    let sp = &mut cx.families.stage_io;
    sp.rounded.insert(color, rounded);
    let listed = &mut sp.interface.rounded_colors;
    if let Err(at) = listed.binary_search(&color) {
        listed.insert(at, color);
    }
    Ok(())
}

/// Output `x` (form `f`) to color attachment `color`, each lane the plan rounds rounded to nearest
/// even (`color_writes::HALF_NEAREST`), or add the red output to its ordered
/// R32Float input. Other lanes keep the function's result.
pub(crate) fn round(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
    f: Form,
    x: Value,
) -> BResult<Value> {
    if cx
        .plan
        .families
        .stage_io
        .interface
        .color_writes
        .get(&color)
        .is_some_and(|rules| rules[0] == Some(ChannelWrite::OrderedAdd))
    {
        let previous = crate::lower::fragment::input::texel(cx, fb, color)?;
        let red = fb.composite_extract(previous, &[0])?;
        let source = if f.lanes == 1 {
            x
        } else {
            fb.composite_extract(x, &[0])?
        };
        let sum = fb.binary_no_contraction(crate::spirv::ir::BinOp::FAdd, source, red)?;
        return if f.lanes == 1 {
            Ok(sum)
        } else {
            fb.composite_insert(sum, x, &[0])
        };
    }
    let Some(rules) = cx.plan.families.stage_io.rounded.get(&color).copied() else {
        return Ok(x);
    };
    color_write::round(fb, f, x, &rules)
}

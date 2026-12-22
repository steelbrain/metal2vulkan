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
//! The map names only what changes these words (`color_writes::words`): every channel that
//! neither rounds in the shader nor runs a 32-bit float shader blend (`ChannelWrite::FloatBlend`)
//! is `ChannelWrite::Device`. So one module serves every format whose writes lower alike. What a
//! pipeline's own attachment makes of each output is the pipeline's,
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
use crate::pipeline::artifact::PrecisionNote;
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
    if rules.iter().flatten().any(|r| r.is_float_blend())
        && matches!(f.float_fmt(), Some(FloatFmt::F32 | FloatFmt::Half))
    {
        use crate::device::VkFeature as VF;
        use crate::error::{Attachment, Capability, Error, Feature, RuntimeInput, Unsupported};
        use crate::pipeline::sym::SampledType;

        if !rules.iter().flatten().all(|&r| computes(r)) {
            return Err(Unsupported::not_implemented(Feature::Format).into());
        }
        // The device orders the read within a draw through the attachment's coherent tile image, or
        // through its input attachment where the device has no feedback loop.
        let feats = &cx.profile.fields().enabled.features;
        let tile = feats.contains(&VF::ShaderTileImageColorReadAccess);
        let input = feats.contains(&VF::RasterizationOrderColorAttachmentAccess)
            && !feats.contains(&VF::AttachmentFeedbackLoopLayout);
        if !tile && !input {
            let refused = Unsupported::needs_any_of(
                Feature::FramebufferFetch,
                vec![
                    vec![Capability::Feature(VF::ShaderTileImageColorReadAccess)],
                    vec![Capability::Feature(
                        VF::RasterizationOrderColorAttachmentAccess,
                    )],
                ],
            );
            return Err(refused.at_attachment(Attachment::Color(color)).into());
        }
        // The inputs give the color no such read: the other kind of input, none of its numeric
        // class, or an arrayed fetch, whose element alone reads a layered target.
        let given = match cx.inputs.tile_image_attachments {
            true => tile,
            false => input,
        };
        if !given
            || cx.inputs.arrayed_fetches.contains(&color)
            || cx.inputs.input_attachments.get(&color) != Some(&SampledType::Float)
        {
            return Err(Error::NeedsInput(RuntimeInput::OrderedColorInput));
        }
        cx.families
            .fragment
            .inputs
            .insert(color, SampledType::Float);
        cx.families
            .fragment
            .in_place_colors
            .entry(color)
            .or_insert(false);
        cx.facts
            .insert(crate::pipeline::facts::RuntimeFact::FramebufferFetch { color });
        crate::lower::fragment::fetch::plan_sample(cx)?;
        // The attachment's texel is any `float`: without the mode a device may take no operand of
        // the blend as an infinity or a NaN, and drop a product with zero.
        cx.families.arith.preserve.insert(32);
        for rule in rules.iter().take(usize::from(f.lanes)).flatten() {
            cx.precision.extend(blend_notes(*rule));
        }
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
/// even (`color_writes::HALF_NEAREST`), or blended in 32-bit float over its ordered in-place
/// input. Other lanes keep the function's result.
pub(crate) fn round(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
    f: Form,
    x: Value,
) -> BResult<Value> {
    if matches!(f.float_fmt(), Some(FloatFmt::F32 | FloatFmt::Half)) {
        if let Some(rules) = cx
            .plan
            .families
            .stage_io
            .interface
            .color_writes
            .get(&color)
            .copied()
            .filter(|rs| {
                rs.iter()
                    .take(usize::from(f.lanes))
                    .flatten()
                    .any(|r| r.is_float_blend())
            })
        {
            return emit_float_blend(cx, fb, color, f, x, &rules);
        }
    }
    let Some(rules) = cx.plan.families.stage_io.rounded.get(&color).copied() else {
        return Ok(x);
    };
    color_write::round(fb, f, x, &rules)
}

/// Whether [`emit_float_blend`] computes `rule`: a [`ChannelWrite::FloatBlend`] of an operation it
/// has, whose factors, where the operation weighs its terms, read neither the blend color nor a
/// second output. Every other rule is not its own.
fn computes(rule: ChannelWrite) -> bool {
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    let ChannelWrite::FloatBlend {
        source,
        destination,
        operation,
        ..
    } = rule
    else {
        return true;
    };
    let reads = |f| {
        matches!(
            f,
            F::Zero
                | F::One
                | F::SourceColor
                | F::OneMinusSourceColor
                | F::SourceAlpha
                | F::OneMinusSourceAlpha
                | F::DestinationColor
                | F::OneMinusDestinationColor
                | F::DestinationAlpha
                | F::OneMinusDestinationAlpha
                | F::SourceAlphaSaturated
        )
    };
    match operation {
        O::Min | O::Max => true,
        O::Add | O::Subtract | O::ReverseSubtract => reads(source) && reads(destination),
        O::Unspecialized => false,
    }
}

/// The notes of [`emit_float_blend`]'s arithmetic for `rule`, where Metal's blend can answer
/// otherwise. A minimum or a maximum, and a saturated source alpha, is the device's `NMin` or
/// `NMax` ([`PrecisionNote::NativeMinMax`]: a NaN, two zeros, a denormal). A sum of weighted terms
/// is the device's additions and products, whose denormals and NaN bits are its own
/// ([`PrecisionNote::DeviceDenormals`], [`PrecisionNote::NativeNanEncoding`]), and where a factor
/// is neither zero nor one, each product is rounded before the sum, where Metal's blend fuses the
/// destination's ([`PrecisionNote::DeviceArithmetic`]).
fn blend_notes(rule: ChannelWrite) -> Vec<PrecisionNote> {
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    let ChannelWrite::FloatBlend {
        source,
        destination,
        operation,
        ..
    } = rule
    else {
        return Vec::new();
    };
    if matches!(operation, O::Min | O::Max) {
        return vec![PrecisionNote::NativeMinMax];
    }
    let mut notes = vec![
        PrecisionNote::DeviceDenormals,
        PrecisionNote::NativeNanEncoding,
    ];
    let factors = [source, destination];
    if factors.iter().any(|f| !matches!(f, F::Zero | F::One)) {
        notes.push(PrecisionNote::DeviceArithmetic);
    }
    if factors.contains(&F::SourceAlphaSaturated) {
        notes.push(PrecisionNote::NativeMinMax);
    }
    notes
}

/// Output `x` blended over the attachment's own texel, each channel by its rule in `rules`, all of
/// which [`computes`] takes (the plan refuses any other).
fn emit_float_blend(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
    f: Form,
    x: Value,
    rules: &[Option<ChannelWrite>; 4],
) -> BResult<Value> {
    use crate::lower::arith::{ops, Held};
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    use crate::spirv::ir::{BinOp, GlslOp};

    let dst = crate::lower::fragment::input::texel(cx, fb, color)?;
    let scalar = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 1,
    };
    let (zero, one) = (ops::fsplat(fb, scalar, 0.0)?, ops::fsplat(fb, scalar, 1.0)?);
    let lanes = usize::from(f.lanes).min(4);
    let mut written = [zero; 4];
    for (i, slot) in written.iter_mut().enumerate().take(lanes) {
        *slot = if f.lanes == 1 {
            x
        } else {
            fb.composite_extract(x, &[i as u32])?
        };
    }
    let src_a = if f.lanes == 4 { written[3] } else { one };
    let need_da = rules.iter().flatten().any(|r| {
        matches!(
            r,
            ChannelWrite::FloatBlend {
                has_alpha: true,
                ..
            }
        )
    });
    let dst_a = if need_da {
        fb.composite_extract(dst, &[3])?
    } else {
        one
    };
    let sub1 = |fb: &mut FunctionBuilder<'_>, v| fb.binary_no_contraction(BinOp::FSub, one, v);
    let term = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, val, fac, (s_i, d_i)| {
        if fac == F::One {
            return Ok(val);
        }
        let k = match fac {
            F::Zero => zero,
            F::SourceColor => s_i,
            F::OneMinusSourceColor => sub1(fb, s_i)?,
            F::SourceAlpha => src_a,
            F::OneMinusSourceAlpha => sub1(fb, src_a)?,
            F::DestinationColor => d_i,
            F::OneMinusDestinationColor => sub1(fb, d_i)?,
            F::DestinationAlpha => dst_a,
            F::OneMinusDestinationAlpha => sub1(fb, dst_a)?,
            F::SourceAlphaSaturated => {
                let inv = sub1(fb, dst_a)?;
                fb.glsl(GlslOp::NMin, &[src_a, inv])?
            }
            _ => return Err(cx.fail("a shader blend of an unplanned factor")),
        };
        fb.binary_no_contraction(BinOp::FMul, val, k)
    };
    for (i, (slot, rule)) in written
        .iter_mut()
        .zip(rules.iter().copied())
        .enumerate()
        .take(lanes)
    {
        let Some(ChannelWrite::FloatBlend {
            source,
            destination,
            operation,
            ..
        }) = rule
        else {
            continue;
        };
        let (s_i, d_i) = (*slot, fb.composite_extract(dst, &[i as u32])?);
        *slot = match operation {
            O::Min => fb.glsl(GlslOp::NMin, &[s_i, d_i])?,
            O::Max => fb.glsl(GlslOp::NMax, &[s_i, d_i])?,
            O::Add | O::Subtract | O::ReverseSubtract => {
                let st = term(cx, fb, s_i, source, (s_i, d_i))?;
                let dt = term(cx, fb, d_i, destination, (s_i, d_i))?;
                let (op, a, b) = match operation {
                    O::Add => (BinOp::FAdd, st, dt),
                    O::Subtract => (BinOp::FSub, st, dt),
                    _ => (BinOp::FSub, dt, st),
                };
                fb.binary_no_contraction(op, a, b)?
            }
            _ => return Err(cx.fail("a shader blend of an unplanned operation")),
        };
    }
    let ty = ops::ty(fb, f.with(Held::Float(FloatFmt::F32)))?;
    match f.lanes {
        1 => Ok(written[0]),
        2 => fb.composite_construct(ty, &[written[0], written[1]]),
        3 => fb.composite_construct(ty, &[written[0], written[1], written[2]]),
        _ => fb.composite_construct(ty, &written),
    }
}

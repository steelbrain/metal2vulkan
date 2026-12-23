//! How a fragment function's float color outputs reach the attachments whose formats convert
//! them (`LoweringInputs::color_writes`).
//!
//! The device converts each output it is handed: its conversion is the contract. Metal stores a
//! float written to a normalized attachment as the exact product with the format's maximum code
//! rounded to nearest, to an 8-bit sRGB one through its twelve-bit encode, and to a half-float one
//! rounded toward zero (`metal::format::write_conversion`, probes on an Apple M3 Max and an M4).
//! ANV, RADV and lavapipe round the `f32` product with ties to even, NVIDIA's 615.71.09 on the RTX
//! 5080 Laptop GPU stores an 8-bit channel's lower code on a tie and up to two `f32` steps above
//! one (0.5 as `0x7f`, where Metal stores `0x80`), and each encodes sRGB by its own approximation,
//! so near a tie they may store another code (measured). The map names each channel's rule so the
//! fragment function can record where the device's conversion is not measured to be Metal's
//! (`PrecisionNote::DeviceColorConversion`); it rounds none of them.
//!
//! The map names each rule as far as it changes the function's words ([`words`]): a channel the
//! function rounds itself keeps its rule ([`ChannelWrite::FloatNearestEven`]), a 32-bit float
//! channel blended in the shader keeps its blend rule ([`ChannelWrite::FloatBlend`]), and every
//! other channel is [`ChannelWrite::Device`], whose conversion the device makes, whatever the
//! format, the blend or the device. So a fragment function linked into pipelines that differ only
//! there compiles under one map, once: a sweep of blend states (one of them of factors one and
//! zero) does, and so do formats whose writes lower to the same words, such as `BGRA8Unorm` and
//! `RGBA16Float` at Metal's default rounding. What each pipeline's own attachments make of the
//! outputs is the pipeline's, outside the shared module. Link notes it
//! ([`conversion_notes`]): the device's conversion, the device's rounding of a blend, and the
//! device's NaN in a half-float channel. It reads the function's float outputs
//! (`StageIo::float_colors`) and its integer ones ([`past_channel_range`]). Whether a pipeline's attachment takes a rule of Metal's at all,
//! which decides its blend of one and zero (`link::graphics`), is the pipeline's own
//! ([`takes_metal_rule`]).
//!
//! Under `TextureWriteRoundingMode::NearestEven` (Apple's `textureWriteRoundingMode` 2) Metal
//! rounds a render state's half-float channels to nearest even ([`HALF_NEAREST`]), the mode the
//! pipeline asks for, which MoltenVK's conversion (toward zero, Metal's default) does not give: the
//! function rounds each such channel itself on every profile, where the channel stores the output
//! as written. So it does at either mode for the red, green and blue of a two-plane YCbCr
//! attachment a pass renders through its image of `half`s, which Metal's tile holds rounded to
//! nearest even (`metal::format::write_conversion`): after a blend of other factors the device's
//! blending rounds the blend's result into the `half` ([`ChannelWrite::Device`]).
//!
//! An attachment that blends with factors other than one and zero keeps the device's conversion
//! of the blend's result ([`ChannelWrite::Device`]), and so does the alpha of attachment 0 under
//! alpha-to-coverage at the default rounding mode, which the coverage reads as computed. Under
//! `NearestEven` that alpha rounds as the other channels do where the attachment stores it: Metal
//! stores the nearest-even half and reads the coverage from the alpha before rounding (probe
//! `a2c` on an Apple M3 Max, macOS 27.0.1: the coverage of 16,384 alphas is the same under either
//! mode), which no device separates, so the coverage reads the rounded alpha
//! (`PrecisionNote::CoverageReadsRoundedAlpha`, [`pipeline_writes`]). An alpha its write mask does
//! not store keeps the device's conversion, which stores nothing, so the coverage reads it as
//! computed, as Metal's does. A format whose conversion Metal was not measured with keeps the
//! device's conversion too, and so does a natively blended 32-bit float attachment, whose stored
//! value is the device's blend arithmetic (where the device lacks native 32-bit float blending
//! and orders in-place reads, supported blend equations run in the fragment shader as
//! [`ChannelWrite::FloatBlend`]).
//!
//! `Device::compile_render_pipeline` derives the map for a `Function` fragment stage from every
//! color attachment of the pipeline's descriptor ([`color_writes`]); the fragment function
//! records the entries of the attachments it writes (`StageIo::color_writes`), and link derives
//! them again from the pipeline it links into ([`check`]): a fragment compiled for another map,
//! a standalone one compiled without the descriptor included, is `NeedsInput(ColorWrites)`. The
//! notes link adds ([`conversion_notes`]) are the linked fragment stage's
//! (`StageModule::precision_notes`), not the function's own.

use std::collections::{BTreeMap, BTreeSet};

use crate::device::{DeviceProfile, FormatUsage, VkFeature};
use crate::error::{Error, RuntimeInput};
use crate::library::FunctionArtifact;
use crate::metal;
use crate::metal::format::{color_output_components, write_conversion, WriteConversion};
use crate::metal::TextureWriteRoundingMode;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::graphics::ColorAttachmentState;
use crate::pipeline::lower_inputs::{
    ChannelWrite, ExtendedRangeColor, ExtendedUnormBlend, ExtendedUnormColor, FactorLane,
};
use crate::pipeline::rotated_blend::{inexact, rotated_blend, RotatedBlend};
use crate::pipeline::stage_io::{IoNumeric, IoRole, StageIo};
use crate::pipeline::sym::PushField;

/// The color writes of a fragment function writing the attachments `written` (dual-source index
/// 0) of a pipeline whose color attachments are `colors` (`rounding` holds alpha-to-coverage,
/// alpha-to-one and the half-float rounding mode) on profile `p` (the module docs): each
/// channel's rule as far as it changes the function's words ([`words`]), so pipelines whose rules
/// differ only where the words do not compile the function under one map.
pub(crate) fn color_writes(
    written: impl IntoIterator<Item = u32>,
    colors: &[Option<ColorAttachmentDescriptor>],
    rounding: (bool, bool, TextureWriteRoundingMode),
    p: &DeviceProfile,
) -> BTreeMap<u32, [Option<ChannelWrite>; 4]> {
    written
        .into_iter()
        .filter_map(|attachment| {
            let rules = metal_rules(attachment, colors, rounding, p)?;
            Some((attachment, rules.map(|rule| rule.map(words))))
        })
        .collect()
}

/// Whether attachment `attachment` of a pipeline whose color attachments are `colors`
/// (alpha-to-coverage on where `alpha_to_coverage`, rounding by `rounding`) on `p` takes a rule of
/// Metal's for some channel of the fragment function's output ([`metal_rules`]): its format
/// converts the output and the pipeline stores the output as written there (no blend, or one of
/// factors one and zero), or the profile keeps a half-float channel's rule. Link then gives a
/// blend of one and zero no Vulkan blend (`link::graphics`), whatever the function's map holds
/// once projected to its words ([`words`]).
pub(crate) fn takes_metal_rule(
    attachment: u32,
    colors: &[Option<ColorAttachmentDescriptor>],
    rounding: (bool, bool, TextureWriteRoundingMode),
    p: &DeviceProfile,
) -> bool {
    metal_rules(attachment, colors, rounding, p).is_some_and(|rules| {
        rules
            .iter()
            .flatten()
            .any(|r| *r != ChannelWrite::Device && !r.is_float_blend())
    })
}

/// Whether attachment `attachment` uses a fragment-shader 32-bit float blend on `p`.
pub(crate) fn float_blends(
    attachment: u32,
    colors: &[Option<ColorAttachmentDescriptor>],
    modes: (bool, bool),
    p: &DeviceProfile,
) -> bool {
    colors
        .get(attachment as usize)
        .copied()
        .flatten()
        .is_some_and(|c| float_shader_blend(attachment, &c, modes, p).is_some())
}

/// Each channel's rule of Metal's for a fragment function's output to attachment `attachment`
/// of a pipeline whose color attachments are `colors` (alpha-to-coverage on where
/// `alpha_to_coverage`, alpha-to-one on where `alpha_to_one`, rounding by `rounding`) on `p`,
/// before [`words`]: `None` where the attachment is absent, a word attachment (whose output is
/// the word the function encodes, `word_colors`), or takes no rule.
fn metal_rules(
    attachment: u32,
    colors: &[Option<ColorAttachmentDescriptor>],
    (alpha_to_coverage, alpha_to_one, rounding): (bool, bool, TextureWriteRoundingMode),
    p: &DeviceProfile,
) -> Option<[Option<ChannelWrite>; 4]> {
    let c = colors.get(attachment as usize).copied().flatten()?;
    if let Some(rules) = float_shader_blend(attachment, &c, (alpha_to_coverage, alpha_to_one), p) {
        return Some(rules);
    }
    if word_color(attachment, &c, alpha_to_coverage, p).is_some() {
        return None;
    }
    let coverage_alpha = attachment == 0 && alpha_to_coverage;
    let write = attachment_write(&c, coverage_alpha);
    match rounding {
        TextureWriteRoundingMode::NearestEven => write.map(|w| nearest_even(w, &c, coverage_alpha)),
        _ => write,
    }
}

/// Shader-emulated per-channel rules for `R32Float`, `RG32Float`, and `RGBA32Float` when blending
/// is enabled without `COLOR_ATTACHMENT_BLEND` and in-place color reads are primitive-ordered.
fn float_shader_blend(
    attachment: u32,
    c: &ColorAttachmentDescriptor,
    (alpha_to_coverage, alpha_to_one): (bool, bool),
    p: &DeviceProfile,
) -> Option<[Option<ChannelWrite>; 4]> {
    use metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M, PixelFormat as P};

    if !c.blending_enabled || attachment >= crate::pipeline::IN_PLACE_COLORS {
        return None;
    }
    let (vk_fmt, format_mask, has_alpha) = match c.pixel_format {
        P::R32Float => (crate::vk::Format::R32_SFLOAT, M::RED, false),
        P::RG32Float => (crate::vk::Format::R32G32_SFLOAT, M::RED | M::GREEN, false),
        P::RGBA32Float => (crate::vk::Format::R32G32B32A32_SFLOAT, M::ALL, true),
        _ => return None,
    };
    let feats = &p.fields().enabled.features;
    let ordered = feats.contains(&VkFeature::ShaderTileImageColorReadAccess)
        || (feats.contains(&VkFeature::RasterizationOrderColorAttachmentAccess)
            && !feats.contains(&VkFeature::AttachmentFeedbackLoopLayout));
    let unspec = c.write_mask.contains(M::UNSPECIALIZED);
    let mask = (if unspec { M::ALL } else { c.write_mask }) & format_mask;
    // Alpha-to-coverage samples attachment 0's alpha before blending, and alpha-to-one replaces
    // source alpha with 1 before blending (and overwrites a shader-blended alpha output).
    if !ordered
        || mask.is_empty()
        || !p.supports_format(vk_fmt, FormatUsage::ColorAttachment)
        || p.supports_format(vk_fmt, FormatUsage::ColorAttachmentBlend)
        || (mask.contains(M::ALPHA) && (alpha_to_one || (attachment == 0 && alpha_to_coverage)))
    {
        return None;
    }
    let c = c.specialized();
    let alpha_f = |f: F| match f {
        F::Zero => Some(F::Zero),
        F::One | F::SourceAlphaSaturated => Some(F::One),
        F::SourceColor | F::SourceAlpha => Some(F::SourceAlpha),
        F::OneMinusSourceColor | F::OneMinusSourceAlpha => Some(F::OneMinusSourceAlpha),
        F::DestinationColor | F::DestinationAlpha => Some(F::DestinationAlpha),
        F::OneMinusDestinationColor | F::OneMinusDestinationAlpha => {
            Some(F::OneMinusDestinationAlpha)
        }
        _ => None,
    };
    let valid_f = |f: F| {
        alpha_f(f).is_some()
            || matches!(
                f,
                F::BlendColor | F::OneMinusBlendColor | F::BlendAlpha | F::OneMinusBlendAlpha
            )
    };
    let valid_op = |op: O| {
        matches!(
            op,
            O::Add | O::Subtract | O::ReverseSubtract | O::Min | O::Max
        )
    };
    let facs = [
        c.source_rgb_blend_factor,
        c.destination_rgb_blend_factor,
        c.source_alpha_blend_factor,
        c.destination_alpha_blend_factor,
    ];
    let ops = [c.rgb_blend_operation, c.alpha_blend_operation];
    if !ops.into_iter().all(valid_op) || !facs.into_iter().all(valid_f) {
        return None;
    }
    let src_a = [
        F::SourceAlpha,
        F::OneMinusSourceAlpha,
        F::SourceAlphaSaturated,
    ];
    let rule = |source, destination, operation| {
        Some(ChannelWrite::FloatBlend {
            source,
            destination,
            operation,
            has_alpha,
        })
    };
    let rgb = if mask.intersects(M::RED | M::GREEN | M::BLUE) {
        let (sr, dr, op) = (
            c.source_rgb_blend_factor,
            c.destination_rgb_blend_factor,
            c.rgb_blend_operation,
        );
        match op {
            O::Min | O::Max => rule(F::One, F::One, op),
            _ if alpha_to_one && (src_a.contains(&sr) || src_a.contains(&dr)) => return None,
            _ if alpha_f(sr).is_some() && alpha_f(dr).is_some() => rule(sr, dr, op),
            _ => return None,
        }
    } else {
        None
    };
    let alpha = if mask.contains(M::ALPHA) {
        let (sa, da, op) = (
            c.source_alpha_blend_factor,
            c.destination_alpha_blend_factor,
            c.alpha_blend_operation,
        );
        match op {
            O::Min | O::Max => rule(F::One, F::One, op),
            _ => rule(alpha_f(sa)?, alpha_f(da)?, op),
        }
    } else {
        None
    };
    Some([
        mask.contains(M::RED).then_some(rgb).flatten(),
        mask.contains(M::GREEN).then_some(rgb).flatten(),
        mask.contains(M::BLUE).then_some(rgb).flatten(),
        alpha,
    ])
}

/// `rule` as far as it changes the fragment function's words (`lower::stage_io::color_write`):
/// the rule itself for a channel the function rounds to nearest even
/// ([`ChannelWrite::FloatNearestEven`]) or blends in the shader ([`ChannelWrite::FloatBlend`]),
/// and [`ChannelWrite::Device`] for every other rule. The device's conversion stores such a
/// channel, and the function writes it as computed. A unorm, snorm or sRGB channel's rule, a
/// small float's, a half-float channel's at Metal's default rounding, and one rounded after a
/// blend of other factors all give the same words.
fn words(rule: ChannelWrite) -> ChannelWrite {
    match rule {
        ChannelWrite::FloatNearestEven { .. } | ChannelWrite::FloatBlend { .. } => rule,
        _ => ChannelWrite::Device,
    }
}

/// How a lane of a fragment function's float output (a `half` where `half`, else a `float`)
/// reaches a channel of rule `rule`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LaneWrite {
    /// Stored exactly: a `half` into a half-float channel, which holds it already.
    Exact,
    /// Rounded by the function to the pipeline's mode ([`ChannelWrite::FloatNearestEven`]),
    /// which the device's conversion then stores exactly.
    Rounded,
    /// Rounded by the device's blend after a blend Metal rounds to nearest even
    /// ([`ChannelWrite::BlendedNearestEven`]): `PrecisionNote::BlendedWriteRounding`.
    Blended,
    /// Converted by the device: `PrecisionNote::DeviceColorConversion`.
    Device,
}

/// How a lane of a float output reaches a channel of rule `rule` ([`LaneWrite`]); `half` where the
/// output is a `half`. The lowering rounds the [`LaneWrite::Rounded`] lanes, and link notes the
/// others ([`conversion_notes`]).
pub(crate) fn lane_write(rule: ChannelWrite, half: bool) -> LaneWrite {
    match rule {
        ChannelWrite::FloatTowardZero {
            mantissa: 10..,
            signed: true,
        }
        | ChannelWrite::FloatNearestEven {
            mantissa: 10..,
            signed: true,
        } if half => LaneWrite::Exact,
        ChannelWrite::FloatBlend { .. } => LaneWrite::Exact,
        ChannelWrite::FloatNearestEven { .. } => LaneWrite::Rounded,
        ChannelWrite::BlendedNearestEven { .. } => LaneWrite::Blended,
        _ => LaneWrite::Device,
    }
}

/// The precision notes of the device's conversions of fragment stage `fragment`'s float outputs
/// (`StageIo::float_colors`) in a render pipeline whose color attachments are `colors`
/// (alpha-to-coverage on where `alpha_to_coverage`, rounding by `rounding`) on `p`, sorted.
/// Each lane takes its channel's rule of Metal's ([`metal_rules`], [`lane_write`]):
///
/// - `PrecisionNote::DeviceColorConversion` where the device converts a lane;
/// - `PrecisionNote::BlendedWriteRounding` where the device's blend rounds a lane Metal's blend
///   rounds to nearest even;
/// - `PrecisionNote::DeviceNanEncoding` where a half-float channel stores the NaN an output may
///   hold, which the device's conversion encodes. An output every return of which holds a
///   constant none of whose lanes is a NaN stores none.
///
/// An integer output wider than a channel of its attachment is the device's conversion too
/// ([`past_channel_range`]).
///
/// These are the pipeline's, not the function's: the function's module is the same for every
/// format whose writes lower to the same words ([`words`]).
pub(crate) fn conversion_notes(
    fragment: Option<&FunctionArtifact>,
    colors: &[Option<ColorAttachmentDescriptor>],
    rounding: (bool, bool, TextureWriteRoundingMode),
    p: &DeviceProfile,
) -> Vec<PrecisionNote> {
    let mut notes = BTreeSet::new();
    if fragment.is_some_and(|f| past_channel_range(&f.interface.io, colors)) {
        notes.insert(PrecisionNote::DeviceColorConversion);
    }
    let outputs = fragment.map(|f| &f.interface.io.float_colors);
    for (&color, output) in outputs.into_iter().flatten() {
        let Some(rules) = metal_rules(color, colors, rounding, p) else {
            continue;
        };
        for rule in rules.into_iter().take(usize::from(output.lanes)).flatten() {
            let note = match lane_write(rule, output.half) {
                LaneWrite::Device => Some(PrecisionNote::DeviceColorConversion),
                LaneWrite::Blended => Some(PrecisionNote::BlendedWriteRounding),
                LaneWrite::Exact | LaneWrite::Rounded => None,
            };
            notes.extend(note);
            if !output.nan_free && half_float(rule) {
                notes.insert(PrecisionNote::DeviceNanEncoding);
            }
        }
    }
    notes.into_iter().collect()
}

/// Whether an integer output of `io` to one of the color attachments `colors` may hold a value a
/// channel there does not: the output's integers are wider than the channel. Metal stores the
/// channel's nearest value (an M3 Max: the conformance case `integer-color-outputs-wide`), as
/// every driver measured does; Vulkan leaves the stored value undefined.
fn past_channel_range(io: &StageIo, colors: &[Option<ColorAttachmentDescriptor>]) -> bool {
    io.outputs.iter().any(|output| {
        let IoRole::Color {
            attachment,
            index: 0,
        } = output.role
        else {
            return false;
        };
        let color = colors.get(attachment as usize).copied().flatten();
        output.ty.numeric != IoNumeric::Float
            && color.is_some_and(|color| {
                // Each byte: how much narrower than 32 bits that channel is.
                let narrower = metal::format::integer_channels_word(color.pixel_format);
                (narrower.to_le_bytes().into_iter())
                    .take(usize::from(output.ty.components))
                    .any(|by| 32 - by < output.ty.source_bits)
            })
    })
}

/// The precision notes and the attachments it rounds in the shader of fragment function `a` in
/// a render pipeline whose color attachments are `colors` (`GraphicsState::color_attachments`):
/// the function's own (`FunctionArtifact::precision`, `StageIo::rounded_colors`),
/// `PrecisionNote::HalfOutputPrecision` where an attachment of `StageIo::half_blend_colors`
/// blends ([`blends_output`]), and `PrecisionNote::HalfOutputFastMathBlend` where one of
/// `StageIo::half_fast_colors` stores some channel ([`stores_output`]), and
/// `PrecisionNote::CoverageReadsRoundedAlpha` where the pipeline covers by alpha
/// (`alpha_to_coverage`, `GraphicsState::alpha_to_coverage`) and the function rounds that alpha to
/// nearest even ([`rounds_coverage_alpha`]), and `PrecisionNote::SrgbTexelDecode` where an
/// attachment of `StageIo::decoded_fetches` has an sRGB format: the device's sRGB decode of the
/// input attachment, where Metal decodes the bytes through its twelve-bit table. Each sorted, each
/// entry once.
pub(crate) fn pipeline_writes(
    a: &FunctionArtifact,
    colors: &[Option<ColorAttachmentState>],
    alpha_to_coverage: bool,
) -> (Vec<PrecisionNote>, Vec<u32>) {
    let mut notes = a.precision.clone();
    let rounded = a.interface.io.rounded_colors.clone();
    fn insert<T: Ord>(v: &mut Vec<T>, x: T) {
        if let Err(at) = v.binary_search(&x) {
            v.insert(at, x);
        }
    }
    if alpha_to_coverage && rounds_coverage_alpha(a) {
        insert(&mut notes, PrecisionNote::CoverageReadsRoundedAlpha);
    }
    let attachment = |c: &u32| {
        usize::try_from(*c)
            .ok()
            .and_then(|i| colors.get(i))
            .and_then(Option::as_ref)
    };
    let float_blended = |c: &u32| {
        a.interface
            .io
            .color_writes
            .get(c)
            .is_some_and(|rs| rs.iter().flatten().any(|r| r.is_float_blend()))
    };
    let blended = |c: &u32| {
        attachment(c).is_some_and(|s| blends_output(s) || (stores_output(s) && float_blended(c)))
    };
    if a.interface.io.half_blend_colors.iter().any(blended) {
        insert(&mut notes, PrecisionNote::HalfOutputPrecision);
    }
    // A `float` output of a module without fast math into a 16-bit float attachment's blend of one
    // and zero, which the pipeline blends ([`keeps_zero`]); its other blends record the device's
    // conversion already.
    let one_zero = |c: &u32| attachment(c).is_some_and(|s| blends_output(s) && one_zero_half(s));
    if a.interface.io.float_blend_colors.iter().any(one_zero) {
        insert(&mut notes, PrecisionNote::HalfOutputPrecision);
    }
    let stored = |c: &u32| attachment(c).is_some_and(stores_output);
    if a.interface.io.half_fast_colors.iter().any(stored) {
        insert(&mut notes, PrecisionNote::HalfOutputFastMathBlend);
    }
    let srgb = |c: &u32| {
        attachment(c).is_some_and(|s| {
            s.format
                .block()
                .is_some_and(|b| b.color == Some(crate::vk::NumericFormat::Srgb))
        })
    };
    if a.interface.io.decoded_fetches.iter().any(srgb) {
        insert(&mut notes, PrecisionNote::SrgbTexelDecode);
    }
    (notes, rounded)
}

/// Whether fragment function `a` rounds the alpha of its output to attachment 0 to nearest even in
/// the shader ([`HALF_NEAREST`], the attachment listed in `StageIo::rounded_colors`), which
/// alpha-to-coverage then reads where Metal's reads the alpha before rounding (the module docs).
fn rounds_coverage_alpha(a: &FunctionArtifact) -> bool {
    let io = &a.interface.io;
    io.rounded_colors.contains(&0)
        && io
            .color_writes
            .get(&0)
            .is_some_and(|rules| rules[3] == Some(HALF_NEAREST))
}

/// A half-float channel's rule ([`ChannelWrite::FloatTowardZero`] of ten fraction bits, signed).
pub(crate) const HALF: ChannelWrite = ChannelWrite::FloatTowardZero {
    mantissa: 10,
    signed: true,
};

/// A half-float channel's rule under `TextureWriteRoundingMode::NearestEven`
/// ([`ChannelWrite::FloatNearestEven`] of ten fraction bits, signed).
pub(crate) const HALF_NEAREST: ChannelWrite = ChannelWrite::FloatNearestEven {
    mantissa: 10,
    signed: true,
};

/// Whether `rule` is a half-float channel's ([`HALF`] or [`HALF_NEAREST`]).
pub(crate) fn half_float(rule: ChannelWrite) -> bool {
    rule == HALF || rule == HALF_NEAREST
}

/// A half-float channel's rule under `TextureWriteRoundingMode::NearestEven` after a blend of
/// factors other than one and zero ([`ChannelWrite::BlendedNearestEven`]).
pub(crate) const HALF_BLENDED: ChannelWrite = ChannelWrite::BlendedNearestEven {
    mantissa: 10,
    signed: true,
};

/// The channels `rules` of attachment `c` (alpha-to-coverage reading its alpha where
/// `coverage_alpha`) under `TextureWriteRoundingMode::NearestEven`: each channel the format rounds
/// as a half ([`HALF`], whatever the default map made of it) rounded to nearest even
/// ([`HALF_NEAREST`]) where it stores the output as written (no blend, or one of factors one and
/// zero), the alpha alpha-to-coverage reads included where the write mask stores it (the module
/// docs), and Metal's rounding of the blend's result ([`HALF_BLENDED`], which the device's blend
/// makes) after a blend of other factors. An alpha the coverage reads and the mask does not store
/// keeps its rule, the coverage reading it as computed.
fn nearest_even(
    mut rules: [Option<ChannelWrite>; 4],
    c: &ColorAttachmentDescriptor,
    coverage_alpha: bool,
) -> [Option<ChannelWrite>; 4] {
    let Some(WriteConversion::Rules(format)) = write_conversion(c.pixel_format) else {
        return rules;
    };
    let rounded = match !c.blending_enabled || replaces(c) {
        true => HALF_NEAREST,
        false => HALF_BLENDED,
    };
    let unstored_coverage = coverage_alpha && !c.write_mask.contains(metal::ColorWriteMask::ALPHA);
    for (i, (rule, own)) in rules.iter_mut().zip(format).enumerate() {
        if own == Some(HALF) && rule.is_some() && !(unstored_coverage && i == 3) {
            *rule = Some(rounded);
        }
    }
    rules
}

/// Check the fragment stage `fragment` of render pipeline `r` on `p`: the
/// color writes it compiled under are the pipeline's for the attachments it writes
/// ([`writes_hold`]), and so are its extended-range attachments' writes
/// ([`wanted_extended_range`], [`wanted_extended_unorm`]), and every color it stores nowhere (`StageIo::unattached_colors`)
/// has no attachment and is not color 0 under alpha to coverage, and the second outputs it writes
/// for rotated attachments are the pipeline's ([`wanted_rotated_factors`]), and so are those of
/// their blends not exact by construction ([`wanted_rotated_blends`]), and the attachments holding
/// Metal's alpha in red it
/// writes or reads are the pipeline's ([`wanted_alpha_in_red`]), and it writes color 0's alpha as
/// one where `opaque` ([`opaque_color`]) and only there, and its texture writes
/// that Metal's mode 2 stores otherwise compiled under the pipeline's `textureWriteRoundingMode`
/// (`StageIo::texture_write_rounding`), else `NeedsInput(ColorWrites)`.
pub(crate) fn check(
    fragment: Option<&FunctionArtifact>,
    r: &crate::pipeline::link::RenderLinkInputs,
    opaque: bool,
    p: &DeviceProfile,
) -> Result<(), Error> {
    let Some(fragment) = fragment else {
        return Ok(());
    };
    let colors = &r.color_attachments;
    let alpha_to_coverage = r.alpha_to_coverage;
    let rounding = r.texture_write_rounding_mode;
    let io = &fragment.interface.io;
    let unattached = io.unattached_colors.iter().all(|&c| {
        colors.get(c as usize).copied().flatten().is_none() && !(alpha_to_coverage && c == 0)
    });
    if writes_hold(
        fragment,
        colors,
        (alpha_to_coverage, r.alpha_to_one, rounding),
        p,
    ) && wanted_extended_range(fragment, colors, rounding) == io.extended_range_colors
        && wanted_extended_unorm(fragment, colors, p) == io.extended_unorm_colors
        && (opaque && written(fragment).any(|c| c == 0)) == io.opaque_color
        && wanted_word_colors(fragment, colors, alpha_to_coverage, p) == io.word_colors
        && wanted_rotated(fragment, colors, p) == io.rotated_colors
        && wanted_alpha_in_red(fragment, colors, p) == io.alpha_in_red_colors
        && wanted_rotated_factors(fragment, colors, p) == io.rotated_factors
        && wanted_rotated_blends(fragment, colors, p) == io.rotated_blends
        && io.texture_write_rounding.is_none_or(|m| m == rounding)
        && unattached
    {
        Ok(())
    } else {
        Err(Error::NeedsInput(RuntimeInput::ColorWrites))
    }
}

/// The color attachments the function and link go by where a render pipeline of `alphaToOneEnabled`
/// whose color attachments are `colors` (covering by alpha where `alpha_to_coverage`) has the
/// fragment function write color 0's alpha as one itself (`LoweringInputs::opaque_color`); `None`
/// where Vulkan's `alphaToOneEnable` is Metal's.
///
/// Vulkan replaces the alpha lane of the output at location 0, after the function
/// ("Multisample Coverage"). That is Metal's alpha one where the image holds Metal's alpha as its
/// alpha and the function computed nothing with it. It is not where the function stores codes or a
/// word (the extended-range formats, a word attachment with an alpha field), nor where another lane
/// of the image holds Metal's alpha (`ARGB8Unorm`, `A8Unorm` in red). There the function's alpha is
/// one before any of its arithmetic, and color 0 blends by the factors a source alpha of one gives.
pub(crate) fn opaque_color(
    colors: &[Option<ColorAttachmentDescriptor>; 8],
    alpha_to_coverage: bool,
    p: &DeviceProfile,
) -> Option<[Option<ColorAttachmentDescriptor>; 8]> {
    use metal::BlendFactor as F;
    let mut c = colors[0]?;
    let one = |f| match f {
        F::SourceAlpha => F::One,
        F::OneMinusSourceAlpha => F::Zero,
        _ => f,
    };
    // An alpha term's source color is the source's alpha.
    let alpha = |f| match f {
        F::SourceColor => F::One,
        F::OneMinusSourceColor => F::Zero,
        _ => one(f),
    };
    c.source_rgb_blend_factor = one(c.source_rgb_blend_factor);
    c.destination_rgb_blend_factor = one(c.destination_rgb_blend_factor);
    c.source_alpha_blend_factor = alpha(c.source_alpha_blend_factor);
    c.destination_alpha_blend_factor = alpha(c.destination_alpha_blend_factor);
    let pf = c.pixel_format;
    let held = metal::format::extended_unorm(pf)
        || metal::format::ExtendedRange::of(pf).is_some()
        || metal::format::rotated_channels(pf)
        || metal::format::alpha_in_red(pf, p)
        || word_color(0, &c, alpha_to_coverage, p).is_some_and(|w| w.fields()[3].is_some());
    held.then(|| {
        let mut out = *colors;
        out[0] = Some(c);
        out
    })
}

/// The extended-range color attachments of a render pipeline whose color attachments are
/// `colors` and whose `textureWriteRoundingMode` is `rounding`, by color index
/// (`LoweringInputs::extended_range_colors`): every attachment of one of Apple's extended-range
/// formats, blended where the pipeline enables blending there, a bfloat one rounding by the mode
/// (`ExtendedRangeColor::nearest_even`).
pub(crate) fn extended_range_colors(
    colors: &[Option<ColorAttachmentDescriptor>],
    rounding: TextureWriteRoundingMode,
) -> BTreeMap<u32, ExtendedRangeColor> {
    colors
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let c = c.as_ref()?;
            let form = metal::format::ExtendedRange::of(c.pixel_format)?;
            let write = ExtendedRangeColor::new(form, c.blending_enabled).with_rounding(rounding);
            Some((i as u32, write))
        })
        .collect()
}

/// Whether the fragment function handles the blend `b` on `p`. This includes all blends
/// on `BGR10_XR_sRGB` and the linear XR blends selected by `takes_shader_blend`.
fn blends_in_function(pf: metal::PixelFormat, b: &ExtendedUnormBlend, p: &DeviceProfile) -> bool {
    pf == metal::PixelFormat::BGR10XRSRGB
        || crate::pipeline::extended_blend::takes_shader_blend(pf, b, p).is_some()
}

/// The blend of extended UNORM attachment `c` on `p`. A blend the function computes
/// ([`blends_in_function`]) must not add an attachment read for a masked-out write: neither
/// `BGR10_XR` format has alpha to write. A specialization bit keeps every channel, as in
/// `metal::state::color_write_mask`.
fn extended_unorm_blend(
    c: &ColorAttachmentDescriptor,
    p: &DeviceProfile,
) -> Option<ExtendedUnormBlend> {
    use metal::ColorWriteMask as M;
    let rgb = M::RED
        .union(M::GREEN)
        .union(M::BLUE)
        .union(M::UNSPECIALIZED);
    let blend = c.blending_enabled.then(|| ExtendedUnormBlend::of(c))?;
    let channels = if c.pixel_format == metal::PixelFormat::BGRA10XR {
        rgb.union(M::ALPHA)
    } else {
        rgb
    };
    let masked = (c.write_mask & channels).is_empty();
    (!masked || !blends_in_function(c.pixel_format, &blend, p)).then_some(blend)
}

/// Whether this attachment blends by more than storing its source as it is, on `p`.
pub(crate) fn extended_unorm_blended(c: &ColorAttachmentDescriptor, p: &DeviceProfile) -> bool {
    extended_unorm_blend(c, p).is_some_and(|b| !b.stores_source(c.pixel_format))
}

/// The extended UNORM color attachments of a render pipeline
/// whose color attachments are `colors`, by color index (`LoweringInputs::extended_unorm_colors`):
/// each with Metal's blend where the pipeline blends there, and an `RGB10A8_2P_XR10` attachment
/// with its alpha plane's Vulkan color attachment (`metal::format::second_plane_attachments`).
pub(crate) fn extended_unorm_colors(
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeMap<u32, ExtendedUnormColor> {
    let formats: Vec<Option<metal::PixelFormat>> =
        colors.iter().map(|c| c.map(|c| c.pixel_format)).collect();
    let planes: BTreeMap<u32, u32> = metal::format::second_plane_attachments(&formats)
        .into_iter()
        .collect();
    colors
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let c = c.as_ref()?;
            if !metal::format::extended_unorm(c.pixel_format) {
                return None;
            }
            let write = ExtendedUnormColor::new(c.pixel_format);
            let write = match extended_unorm_blend(c, p) {
                Some(blend) => write.with_blend(blend),
                None => write,
            };
            let write = match planes.get(&(i as u32)) {
                Some(&plane) => write.with_plane(plane),
                None => write,
            };
            Some((i as u32, write))
        })
        .collect()
}

/// The extended UNORM writes and reads the fragment stage
/// `fragment` compiles under in a render pipeline whose color attachments are `colors`:
/// [`extended_unorm_colors`]'s, for the attachments it writes through output variables of
/// dual-source index 0 or reads through the element pushed for them (`PushField::FetchedColor`),
/// whose texel the read decodes (`lower::fragment::color`).
pub(crate) fn wanted_extended_unorm(
    fragment: &FunctionArtifact,
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeMap<u32, ExtendedUnormColor> {
    let used: BTreeSet<u32> = written(fragment).chain(fetched(fragment)).collect();
    let mut out = extended_unorm_colors(colors, p);
    out.retain(|a, _| used.contains(a));
    out
}

/// The color attachments the fragment stage `fragment` reads through the element pushed for them
/// (`PushField::FetchedColor`).
fn fetched(fragment: &FunctionArtifact) -> impl Iterator<Item = u32> + '_ {
    (fragment.interface.push.fields.iter()).filter_map(|placed| match placed.field {
        PushField::FetchedColor { color, .. } => Some(color),
        _ => None,
    })
}

/// Whether color attachment `c`, of an extended-range form that holds its three color codes in
/// one raw component (`BGR10_XR`, the two-plane forms' color word, and their `_sRGB` twins), is
/// written unblended under a mask of some of those codes ([`merges_extended`]): no mask of the
/// raw components keeps one code of a word and writes another, and the fragment function's merge
/// of its codes into the word over an ordered read of the attachment is not built, so link refuses
/// it (`lower::fragment::fetch::computed_write_refused`).
pub(crate) fn merged_extended(c: &ColorAttachmentDescriptor) -> bool {
    merges_extended(c.pixel_format, c.write_mask, c.blending_enabled)
}

/// [`merged_extended`] of an attachment of `pf` written under `mask`, blended where `blended`.
pub(crate) fn merges_extended(
    pf: metal::PixelFormat,
    mask: metal::ColorWriteMask,
    blended: bool,
) -> bool {
    use metal::format::ExtendedRange as X;
    use metal::ColorWriteMask as M;
    let word = matches!(X::of(pf), Some(X::Bgr10 { .. } | X::Planes { .. }));
    let rgb = M::RED.union(M::GREEN).union(M::BLUE);
    let color = mask & rgb;
    word && !blended && !color.is_empty() && color != rgb
}

/// The word view through which profile `p`'s device renders color attachment `index` of a
/// render pipeline, described by `c`, that covers by alpha where `alpha_to_coverage`
/// (`LoweringInputs::word_colors`): `metal::format::WordAttachment::of` the attachment's format,
/// where the pipeline writes it unblended (or blended with factors one and zero, added, which
/// Metal stores alike), under a write mask of all of the format's channels or none, and it is not
/// attachment 0 under alpha-to-coverage (whose coverage reads the output's alpha as computed).
/// `None` for every other attachment: one that takes its format's own attachment, as the device
/// has it or not.
pub(crate) fn word_color(
    index: u32,
    c: &ColorAttachmentDescriptor,
    alpha_to_coverage: bool,
    p: &DeviceProfile,
) -> Option<metal::format::WordAttachment> {
    let word = metal::format::WordAttachment::of(c.pixel_format, p)?;
    let kept = c.write_mask & word_channels(word);
    let whole = kept.is_empty() || kept == word_channels(word);
    let unblended = !c.blending_enabled || replaces(c);
    (unblended && whole && !(index == 0 && alpha_to_coverage)).then_some(word)
}

/// The channels of `word`'s fields: Metal's red, green, blue and alpha, in its field order.
fn word_channels(word: metal::format::WordAttachment) -> metal::ColorWriteMask {
    use metal::ColorWriteMask as M;
    [M::RED, M::GREEN, M::BLUE, M::ALPHA]
        .into_iter()
        .zip(word.fields())
        .filter(|(_, f)| f.is_some())
        .fold(M::NONE, |m, (bit, _)| m | bit)
}

/// The word attachments of a render pipeline whose color attachments are `colors` (covering by
/// alpha where `alpha_to_coverage`) on `p`, by color index ([`word_color`]).
pub(crate) fn word_colors(
    colors: &[Option<ColorAttachmentDescriptor>],
    alpha_to_coverage: bool,
    p: &DeviceProfile,
) -> BTreeMap<u32, metal::format::WordAttachment> {
    colors
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let word = word_color(i as u32, c.as_ref()?, alpha_to_coverage, p)?;
            Some((i as u32, word))
        })
        .collect()
}

/// The colour attachments of a render pipeline whose color attachments are `colors` (covering by
/// alpha where `alpha_to_coverage`) on `p` that its render pass object takes as input attachments
/// of their own index, with the numeric class each one's image reads as
/// (`LoweringInputs::input_attachments`): those below `IN_PLACE_COLORS` whose image is of its
/// pixel format's own class, so no word attachment ([`word_colors`]), no extended-range or bfloat
/// format (held raw in an integer format), and no format of two planes or of YCbCr codes.
pub(crate) fn input_attachments(
    colors: &[Option<ColorAttachmentDescriptor>],
    alpha_to_coverage: bool,
    p: &DeviceProfile,
) -> BTreeMap<u32, crate::pipeline::sym::SampledType> {
    let words = word_colors(colors, alpha_to_coverage, p);
    let bound = crate::pipeline::IN_PLACE_COLORS as usize;
    (colors.iter().enumerate().take(bound))
        .filter_map(|(i, c)| {
            let pf = c.as_ref()?.pixel_format;
            let held_otherwise = words.contains_key(&(i as u32))
                || metal::format::ExtendedRange::of(pf).is_some()
                || metal::format::second_plane(pf).is_some()
                || metal::format::ycbcr_format(pf).is_some();
            match held_otherwise {
                true => None,
                false => Some((i as u32, metal::format::sampled_type(pf)?)),
            }
        })
        .collect()
}

/// The extra inputs of a subpass that takes both planes of a two-plane colour.
/// Both must fit the descriptor set. They are never tile-image inputs.
pub(crate) fn add_plane_inputs(inputs: &mut crate::pipeline::LoweringInputs) {
    use crate::pipeline::sym::SampledType;
    for (&color, e) in &inputs.extended_unorm_colors {
        if let Some(plane) = e.plane.filter(|&i| i < crate::pipeline::IN_PLACE_COLORS) {
            inputs.input_attachments.insert(color, SampledType::Float);
            inputs.input_attachments.insert(plane, SampledType::Float);
        }
    }
}

/// The word attachments the fragment stage `fragment` writes through output variables of
/// dual-source index 0 in a render pipeline whose color attachments are `colors` (covering by
/// alpha where `alpha_to_coverage`) on `p`: [`word_colors`]'s, for those attachments.
pub(crate) fn wanted_word_colors(
    fragment: &FunctionArtifact,
    colors: &[Option<ColorAttachmentDescriptor>],
    alpha_to_coverage: bool,
    p: &DeviceProfile,
) -> BTreeMap<u32, metal::format::WordAttachment> {
    let written: BTreeSet<u32> = written(fragment).collect();
    let mut out = word_colors(colors, alpha_to_coverage, p);
    out.retain(|a, _| written.contains(a));
    out
}

/// The color attachments of a render pipeline whose color attachments are `colors` held with
/// their channels rotated on `p`, by color index (`LoweringInputs::rotated_colors`): every
/// attachment of a format `metal::format::rotated_channels` names (`ARGB8Unorm`), and every one
/// whose image holds Metal's alpha in red (`metal::format::alpha_in_red`: `A8Unorm` without
/// `A8_UNORM`), which the rotation's red is.
pub(crate) fn rotated_colors(
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeSet<u32> {
    colors
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.is_some_and(|c| {
                metal::format::rotated_channels(c.pixel_format)
                    || metal::format::alpha_in_red(c.pixel_format, p)
            })
        })
        .map(|(i, _)| i as u32)
        .collect()
}

/// The rotated attachments the fragment stage `fragment` writes in a render pipeline whose
/// color attachments are `colors`: [`rotated_colors`]'s, for the attachments it writes through
/// output variables of either dual-source index.
pub(crate) fn wanted_rotated(
    fragment: &FunctionArtifact,
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeSet<u32> {
    let written = written_at_either_index(fragment);
    let mut out = rotated_colors(colors, p);
    out.retain(|a| written.contains(a));
    out
}

/// The color attachments of a render pipeline whose color attachments are `colors` whose image
/// holds Metal's alpha in red on `p` (`metal::format::alpha_in_red`: `A8Unorm` without
/// `A8_UNORM`), by color index (`LoweringInputs::alpha_in_red_colors`).
pub(crate) fn alpha_in_red_colors(
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeSet<u32> {
    colors
        .iter()
        .enumerate()
        .filter(|(_, c)| c.is_some_and(|c| metal::format::alpha_in_red(c.pixel_format, p)))
        .map(|(i, _)| i as u32)
        .collect()
}

/// The attachments holding Metal's alpha in red that the fragment stage `fragment` writes or reads
/// in a render pipeline whose color attachments are `colors` on `p`: [`alpha_in_red_colors`]'s,
/// for the attachments it writes through output variables of either dual-source index, the set it
/// must have compiled under (`StageIo::alpha_in_red_colors`). A read through the element pushed
/// for the attachment (`PushField::FetchedColor`) is none of them: the element's view presents
/// Metal's alpha, which the function reads with no conversion and records nowhere.
pub(crate) fn wanted_alpha_in_red(
    fragment: &FunctionArtifact,
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeSet<u32> {
    let written = written_at_either_index(fragment);
    let mut out = alpha_in_red_colors(colors, p);
    out.retain(|a| written.contains(a));
    out
}

/// Whether the blend into color attachment `c` of a render pipeline on `p` is one the fragment
/// function would compute itself over an ordered read of the attachment, which is not built (link
/// refuses it, `lower::fragment::fetch::computed_write_refused`): an attachment held with its
/// channels rotated (`ARGB8Unorm` in `R8G8B8A8_UNORM`, `metal::format::rotated_channels`) whose
/// blend no Vulkan state on the rotated image gives (`rotated_blend` refuses it
/// `NotImplemented(Format)`: Metal's destination alpha in a color factor, the saturated source
/// alpha, the blend color's red, green or blue, different color and alpha operations), whose
/// factors read no second source. One whose factors read a second source stays
/// `NotImplemented(Format)`.
pub(crate) fn rotated_blend_in_shader(c: &ColorAttachmentDescriptor, p: &DeviceProfile) -> bool {
    use metal::BlendFactor as F;
    if !metal::format::rotated_channels(c.pixel_format) || !c.blending_enabled {
        return false;
    }
    let refused = Error::from(crate::error::Unsupported::not_implemented(
        crate::error::Feature::Format,
    ));
    if rotated_blend(c, p).err() != Some(refused) {
        return false;
    }
    let c = c.specialized();
    let second = [
        c.source_rgb_blend_factor,
        c.destination_rgb_blend_factor,
        c.source_alpha_blend_factor,
        c.destination_alpha_blend_factor,
    ]
    .iter()
    .any(|f| {
        matches!(
            f,
            F::Source1Color | F::OneMinusSource1Color | F::Source1Alpha | F::OneMinusSource1Alpha
        )
    });
    !second
}

/// The second outputs of the attachments of `colors` held with their channels rotated, or of
/// `BGR10_XR` or `BGRA10_XR`, on `p` (`LoweringInputs::rotated_factors`): every such attachment
/// whose blend Vulkan's factors read from a second output the rotation or the codes need
/// (`rotated_blend::RotatedBlend::Synthesized`, `extended_blend::ExtendedBlend::lanes`). An
/// attachment whose blend no Vulkan state gives has none; link refuses its pipeline.
pub(crate) fn rotated_factors(
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeMap<u32, [FactorLane; 4]> {
    colors
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let c = c.as_ref()?;
            if metal::format::extended_unorm(c.pixel_format) {
                if !extended_unorm_blended(c, p) {
                    return None;
                }
                let blend = crate::pipeline::extended_blend::extended_blend(c, p).ok()??;
                return blend.lanes.map(|lanes| (i as u32, lanes));
            }
            if !metal::format::rotated_channels(c.pixel_format) {
                return None;
            }
            match rotated_blend(c, p) {
                Ok(Some(RotatedBlend::Synthesized(_, lanes))) => Some((i as u32, lanes)),
                _ => None,
            }
        })
        .collect()
}

/// The second outputs the fragment stage `fragment` writes for rotated attachments in a render
/// pipeline whose color attachments are `colors` on `p`: [`rotated_factors`]'s, for the
/// attachments it writes through a first (dual-source index 0) output.
pub(crate) fn wanted_rotated_factors(
    fragment: &FunctionArtifact,
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeMap<u32, [FactorLane; 4]> {
    let written: BTreeSet<u32> = written(fragment).collect();
    let mut out = rotated_factors(colors, p);
    out.retain(|a, _| written.contains(a));
    out
}

/// The attachments of `colors` held with their channels rotated whose blend is not exact by
/// construction on `p` (`LoweringInputs::rotated_blends`, `rotated_blend::inexact`).
pub(crate) fn rotated_blends(
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeSet<u32> {
    colors
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let c = c.as_ref()?;
            let rotated = metal::format::rotated_channels(c.pixel_format);
            (rotated && inexact(c, p)).then_some(i as u32)
        })
        .collect()
}

/// The attachments held with their channels rotated whose blends not exact by construction the
/// fragment stage `fragment` compiles under in a render pipeline whose color attachments are
/// `colors` on `p`: [`rotated_blends`]'s, for the attachments it writes through a first
/// (dual-source index 0) output.
pub(crate) fn wanted_rotated_blends(
    fragment: &FunctionArtifact,
    colors: &[Option<ColorAttachmentDescriptor>],
    p: &DeviceProfile,
) -> BTreeSet<u32> {
    let written: BTreeSet<u32> = written(fragment).collect();
    let mut out = rotated_blends(colors, p);
    out.retain(|a| written.contains(a));
    out
}

/// The extended-range writes and reads the fragment stage `fragment` compiles under in a render
/// pipeline whose color attachments are `colors` and whose `textureWriteRoundingMode` is
/// `rounding`: [`extended_range_colors`]'s, for the attachments it writes through output
/// variables of dual-source index 0. A read through the element pushed for the attachment
/// (`PushField::FetchedColor`) is none of them: such a read of an extended-range attachment is
/// refused, by the lowering (`lower::fragment::color`) and by link.
pub(crate) fn wanted_extended_range(
    fragment: &FunctionArtifact,
    colors: &[Option<ColorAttachmentDescriptor>],
    rounding: TextureWriteRoundingMode,
) -> BTreeMap<u32, ExtendedRangeColor> {
    let written: BTreeSet<u32> = written(fragment).collect();
    let mut out = extended_range_colors(colors, rounding);
    out.retain(|a, _| written.contains(a));
    out
}

/// The color writes the fragment stage `fragment` compiles under in a render pipeline whose
/// color attachments are `colors` (alpha-to-coverage on where `alpha_to_coverage`, rounding by
/// `rounding`) on `p`: the pipeline's, for the attachments it writes through output variables of
/// dual-source index 0 ([`written`]).
pub(crate) fn wanted(
    fragment: &FunctionArtifact,
    colors: &[Option<ColorAttachmentDescriptor>],
    rounding: (bool, bool, TextureWriteRoundingMode),
    p: &DeviceProfile,
) -> BTreeMap<u32, [Option<ChannelWrite>; 4]> {
    color_writes(written(fragment), colors, rounding, p)
}

/// The color attachments the fragment stage `fragment` writes through output variables of
/// dual-source index 0.
fn written(fragment: &FunctionArtifact) -> impl Iterator<Item = u32> + '_ {
    let outputs = fragment.interface.io.outputs.iter();
    outputs.filter_map(|v| match v.role {
        IoRole::Color {
            attachment,
            index: 0,
        } => Some(attachment),
        _ => None,
    })
}

/// The color attachments the fragment stage `fragment` writes through output variables of either
/// dual-source index.
fn written_at_either_index(fragment: &FunctionArtifact) -> BTreeSet<u32> {
    fragment
        .interface
        .io
        .outputs
        .iter()
        .filter_map(|v| match v.role {
            IoRole::Color { attachment, .. } => Some(attachment),
            _ => None,
        })
        .collect()
}

/// Whether the color writes the fragment stage `fragment` compiled under
/// (`StageIo::color_writes`) are the pipeline's ([`wanted`]): the same entry for each attachment,
/// and none for another.
fn writes_hold(
    fragment: &FunctionArtifact,
    colors: &[Option<ColorAttachmentDescriptor>],
    rounding: (bool, bool, TextureWriteRoundingMode),
    p: &DeviceProfile,
) -> bool {
    wanted(fragment, colors, rounding, p) == fragment.interface.io.color_writes
}

/// How attachment `c` takes each channel of a float output; `coverage_alpha` where
/// alpha-to-coverage reads its alpha. `None` where it stores the value as written or nothing at
/// all.
fn attachment_write(
    c: &ColorAttachmentDescriptor,
    coverage_alpha: bool,
) -> Option<[Option<ChannelWrite>; 4]> {
    if c.write_mask.is_empty() {
        return None;
    }
    let device = |channels: u8| {
        let mut out = [None; 4];
        for channel in out.iter_mut().take(usize::from(channels)) {
            *channel = Some(ChannelWrite::Device);
        }
        out
    };
    let replaced = !c.blending_enabled || replaces(c);
    let mut rules = match write_conversion(c.pixel_format)? {
        // An extended-range attachment's texels are the function's own encoding.
        WriteConversion::Exact | WriteConversion::Encoded => return None,
        // A 32-bit float channel stores the output as written; a blend of it is the device's.
        WriteConversion::Float if replaced => return None,
        WriteConversion::Float | WriteConversion::Unmeasured => {
            return color_output_components(c.pixel_format).map(device);
        }
        WriteConversion::Rules(rules) => rules,
    };
    for rule in rules.iter_mut().flatten() {
        match rule {
            _ if !replaced => *rule = ChannelWrite::Device,
            ChannelWrite::Snorm { blended, .. } => *blended = c.blending_enabled,
            _ => {}
        }
    }
    if coverage_alpha && rules[3].is_some() {
        rules[3] = Some(ChannelWrite::Device);
    }
    Some(rules)
}

/// Whether the pipeline's attachment `c` blends the fragment function's output: its blend is
/// enabled and it writes some channel. Where it does not, a `half` output of a module without
/// fast math stores Metal's value (`StageIo::half_blend_colors`). Factors one and zero, added,
/// blend too: lavapipe (Mesa 26.2.4) stores the source through the destination there, one
/// `float` unit in the last place at the destination's magnitude off it in up to 11% of a
/// 32-bit float attachment's channels.
pub(crate) fn blends_output(c: &ColorAttachmentState) -> bool {
    c.blend.is_some() && !c.write_mask.is_empty()
}

/// Whether the pipeline's attachment `c` stores some channel of the fragment function's output,
/// blended or not: its write mask names one of its format's color components (a mask of blue
/// alone stores nothing into a one-channel format). Where it stores none, a `half` output of a
/// module with fast math leaves nothing Metal's compiler could fold otherwise
/// (`StageIo::half_fast_colors`).
pub(crate) fn stores_output(c: &ColorAttachmentState) -> bool {
    let components = c
        .format
        .block()
        .map_or(crate::vk::ColorComponentFlags::known_bits(), |b| {
            b.color_components
        });
    c.write_mask.intersects(components)
}

/// Whether a 16-bit float attachment `c` at `color` blends the output of the fragment stage of
/// interface `io` by one and zero though [`replaces`] holds of it: an output of a module without
/// fast math (`StageIo::half_blend_colors`, `StageIo::float_blend_colors`), whose blend there
/// Metal computes keeping the destination's product by zero (a NaN of an infinite or NaN texel,
/// `+0` of a `-0` output over a texel of `+0` or above), which no write of the
/// output alone stores. The pipeline blends it and announces `PrecisionNote::HalfOutputPrecision`.
pub(crate) fn keeps_zero(
    io: &crate::pipeline::stage_io::StageIo,
    color: u32,
    c: &ColorAttachmentDescriptor,
) -> bool {
    crate::lower::fragment::half_float_format(c.pixel_format)
        && (io.half_blend_colors.contains(&color) || io.float_blend_colors.contains(&color))
}

/// Whether the linked attachment `s` is a 16-bit float one blended by one and zero, added, for
/// color and alpha ([`keeps_zero`]'s).
fn one_zero_half(s: &ColorAttachmentState) -> bool {
    use crate::vk::{BlendFactor as F, BlendOp as O, Format};
    let half = matches!(
        s.format,
        Format::R16_SFLOAT | Format::R16G16_SFLOAT | Format::R16G16B16A16_SFLOAT
    );
    half && s.blend.as_ref().is_some_and(|b| {
        (b.src_color, b.dst_color, b.color_op) == (F::ONE, F::ZERO, O::ADD)
            && (b.src_alpha, b.dst_alpha, b.alpha_op) == (F::ONE, F::ZERO, O::ADD)
    })
}

/// Whether `c`'s blend stores the source as it is: factors one and zero, added, for color and
/// alpha.
pub(crate) fn replaces(c: &ColorAttachmentDescriptor) -> bool {
    use metal::{BlendFactor as F, BlendOperation as O};
    (
        c.source_rgb_blend_factor,
        c.destination_rgb_blend_factor,
        c.rgb_blend_operation,
    ) == (F::One, F::Zero, O::Add)
        && (
            c.source_alpha_blend_factor,
            c.destination_alpha_blend_factor,
            c.alpha_blend_operation,
        ) == (F::One, F::Zero, O::Add)
}

#[cfg(test)]
mod tests;

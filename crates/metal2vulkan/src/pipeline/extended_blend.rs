//! Blending into a color attachment of `BGR10_XR`, `BGRA10_XR` or `RGB10A8_2P_XR10`, whose image
//! (`RGB10A8_2P_XR10`'s color plane) holds the UNORM codes of the format's bits
//! (`metal::format::FormatEmulation::ExtendedRangeUnorm`).
//!
//! `BGR10_XR_sRGB` blends linear values in the fragment function ([`shader_blend`]).
//! A destination term uses the ordinary color fetch and its ordering and precision notes.
//! The function decodes the stored codes, blends, then encodes the result at each draw
//! (`PrecisionNote::ExtendedRangeBlend`). Vulkan's blend is off.
//!
//! On `BGR10_XR` and `BGRA10_XR` the function takes over a blend of the codes that would
//! need a second output on a device without `dualSrcBlend` ([`takes_shader_blend`]). On
//! `BGRA10_XR` it also computes equations that no blend of the codes can express, including
//! destination alpha and color factors, saturated source alpha and reverse subtraction.
//! It evaluates the color and alpha equations on decoded values and stores all four codes.
//!
//! A destination read for either linear format goes through the attachment feedback loop
//! where enabled, ordered between draws (`PrecisionNote::UnorderedFetchWithinDraw`). Without
//! the loop it goes through an input attachment ordered within the draw. The module requires
//! `VK_EXT_rasterization_order_attachment_access` for the latter. A device with neither
//! refuses the read, naming both. A source-only equation and a fully masked write need no read.
//!
//! **Linear attachments.**
//!
//! A code `c` is the value `v = (c - 384) / 510`; the image holds `u = c / m` (`m` 1023 in
//! `BGR10_XR`'s `A2B10G10R10_UNORM_PACK32`, 65535 over 64 in `BGRA10_XR`'s
//! `R16G16B16A16_UNORM`), so `v = A u + B` with `A = m / 510` and `B = -384 / 510`. Metal blends
//! the values; Vulkan blends the codes. With Vulkan's source factor one and the destination
//! factor `Fd` Metal's, an added blend stores `X + Fd u_d`, which is Metal's `Fs v_s + Fd v_d`
//! where the fragment function writes `X = (Fs v_s + (Fd - 1) B) / A`; a subtraction needs
//! `X = (Fs v_s - (Fd + 1) B) / A`, and a minimum or a maximum, which takes no factor, the plain
//! `X = (v_s - B) / A` (`lower::stage_io::extended_color`). So [`extended_blend`] gives Vulkan's
//! state for a blend whose source factors the function computes and whose destination factors
//! Vulkan reads as Metal's:
//!
//! - **Source factors**, which the function folds into `X`: zero, one, the source's color or
//!   alpha and one minus either; on `BGR10_XR`, whose destination alpha Metal reads as 1, the
//!   destination alpha, one minus it, and the saturated source alpha.
//! - **Destination factors** Vulkan reads as Metal's: zero and one; on `BGR10_XR`, the source's
//!   alpha and one minus it from the first output's alpha lane, where the function writes Metal's
//!   clamped source alpha (`SRC_ALPHA`, [`lane_alpha`]); the source's color and one minus it, and
//!   on `BGRA10_XR` the source's alpha and one minus it, from a second output the function writes,
//!   Metal's color and alpha in the image's channels (`LoweringInputs::rotated_factors`'s lanes,
//!   Vulkan's `SRC1` factors, which need `dualSrcBlend` and an attachment below
//!   `maxFragmentDualSrcAttachments`). On `BGR10_XR` the destination alpha is one and its
//!   complement zero.
//! - **Outside the blend of codes** are reverse subtraction and any other factors. The shader
//!   covers the `BGRA10_XR` cases above. A blend requiring a blend constant or a factor of
//!   Metal's own second output stays unsupported.
//!
//! `BGR10_XR`'s two alpha bits are padding whose value is 0, as Apple's documentation of the format
//! (`MTLPixelFormat.bgr10_xr`) gives them; Metal's store on the measured device (below) writes them
//! as ones. A blend that reads the source's alpha from the first output ([`lane_alpha`]) writes
//! them as zeros, its alpha factors zero, and carries
//! `PrecisionNote::ExtendedRangeDocumentedPadding`; every other store writes them as ones, its
//! output's alpha 1 under alpha factors of one and zero.
//!
//! `RGB10A8_2P_XR10` blends as `BGR10_XR` does in its color plane, but for its alpha, which its
//! alpha plane holds, a color attachment of its own (`metal::format::second_plane_attachments`).
//! Vulkan takes no `SRC1` factor once an output lies past color attachment 0, so the color plane's
//! destination factors that read the source's alpha read the first output's alpha lane, where the
//! function writes Metal's clamped source alpha (`SRC_ALPHA`), and its alpha bits blend to zeros
//! (factors zero), as Metal writes them. A destination alpha (the alpha plane's, a source or
//! destination factor, or the saturated source alpha) and the source's color as a destination
//! factor are refused there too, naming `FormatCause::TwoPlaneBlend`. The alpha plane blends
//! Metal's alpha equation natively ([`plane_blend`]): an `R8_UNORM` image whose red is Metal's
//! alpha, the function writing the source's alpha in every lane, so Vulkan's color factors read
//! Metal's alpha factors (the destination alpha as `DST_COLOR`, the blend color's alpha as
//! `CONSTANT_ALPHA`). It is a blend of 8-bit UNORM codes, as any `RGBA8Unorm` attachment's, so it
//! carries no note of its own. The color plane's multiply (`DestinationColor` and `Zero`, added)
//! is covered too, in a form of its own ([`plane_multiply`]); Vulkan clamps its mask to `[0, 1]`
//! where Metal clamps it to the values of codes 0 and 1022, so it carries
//! `PrecisionNote::ExtendedRangeBlendWindow`.
//!
//! Metal's blend (measured on an Apple M3 Max under macOS 27.0.1) clamps its source and
//! destination, each color channel to the values of codes 0 and 1022 and alpha to `[0, 1]`, blends
//! in `half` with a fused multiply-add, clamps the result to codes 0 to 1023, and rounds it to
//! nearest even; the function clamps the source alike (`lower::stage_io::extended_unorm_color`).
//! A blend that stores the source as it is (one and zero, added) is then Metal's exactly, and takes
//! no Vulkan blend. For other blends the shader paths above carry `ExtendedRangeBlend` and
//! the notes of any destination read. A Vulkan blend takes its notes from the factors
//! and operations alone ([`notes`]).
//!
//! - `PrecisionNote::ExtendedRangeBlend`, on each: Vulkan blends the codes in its own precision and
//!   rounds the result to the field at every draw, where Metal blends `half` values and its tile
//!   keeps them through the pass: within one code a draw while the source term lies in the code
//!   range, `BGRA10_XR`'s six low bits holding the fraction.
//! - `PrecisionNote::ExtendedRangeBlendWindow`, where the corrected source term `X` can leave
//!   `[0, 1]`, which Vulkan clamps it to, for a source in Metal's range, or Vulkan's `SRC1` factor,
//!   which it clamps to `[0, 1]`, can differ from Metal's ([`window_holds`], at the corners of the
//!   source's range): an addition with a negative source, or premultiplied source-over with a source
//!   below `-0.7529` times its alpha, stores a code up to 386 from Metal's. Straight alpha-over, a
//!   source factor of zero, a minimum and a maximum hold by construction.
//! - `PrecisionNote::ExtendedRangeDocumentedPadding`, where `BGR10_XR`'s blend reads the source's
//!   alpha from the first output ([`lane_alpha`]): its two alpha bits are written as zeros, the
//!   documented padding, where Metal's measured store writes ones.

use crate::device::DeviceProfile;
use crate::error::{Error, Feature, FormatCause, Unsupported};
use crate::metal::state::blend_factors;
use crate::metal::{BlendFactor, BlendOperation, PixelFormat};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::graphics::BlendState;
use crate::pipeline::lower_inputs::{ExtendedUnormBlend, FactorLane};
use crate::vk;

/// Vulkan's blend of an attachment of `BGR10_XR` or `BGRA10_XR` (the module docs), which link
/// takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExtendedBlend {
    /// The blend state: a source factor of one and Metal's destination factors, or the
    /// multiply's (`SRC_ALPHA` and `ONE_MINUS_SRC_COLOR`, [`plane_multiply`]).
    pub(crate) state: BlendState,
    /// The second output the function writes for the blend, per channel of the image, where its
    /// factors read one that is not Metal's own (`LoweringInputs::rotated_factors`).
    pub(crate) lanes: Option<[FactorLane; 4]>,
}

/// Where Vulkan reads a destination factor of Metal's from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    /// A constant: Vulkan's factor.
    Constant(vk::BlendFactor),
    /// The second output the blend needs: a color (false) or alpha (true) factor of it, one minus
    /// it where the second is true.
    Synthesized(bool, bool),
    /// The first output's alpha lane, Metal's clamped source alpha (`BGR10_XR`'s, and
    /// `RGB10A8_2P_XR10`'s color plane's): one minus it where true.
    Alpha(bool),
}

/// Whether `pf` is `BGRA10_XR`, whose image exchanges red and blue and holds an alpha code.
fn four(pf: PixelFormat) -> bool {
    pf == PixelFormat::BGRA10XR
}

/// Whether `pf` holds its alpha in a second plane (`RGB10A8_2P_XR10`), which its color plane's
/// blend cannot read.
fn planes(pf: PixelFormat) -> bool {
    crate::metal::format::second_plane(pf).is_some()
}

/// The value of Metal's factor `f` in a term of the color (`alpha` false) or the alpha at an
/// attachment of `pf`, for the clamped source whose own channel in the term is `s` (a color
/// channel, or the alpha) and whose alpha is `a`: `None` for a factor the function does not fold
/// (the module docs). The emitted factors are this function's (`lower::stage_io::extended_unorm_color`).
pub(crate) fn factor_value(
    pf: PixelFormat,
    f: BlendFactor,
    alpha: bool,
    s: f64,
    a: f64,
) -> Option<f64> {
    use BlendFactor as F;
    Some(match f {
        F::Zero => 0.0,
        F::One => 1.0,
        F::SourceColor => s,
        F::OneMinusSourceColor => 1.0 - s,
        F::SourceAlpha => a,
        F::OneMinusSourceAlpha => 1.0 - a,
        // `BGR10_XR`'s destination alpha is 1, and its saturated source alpha
        // `min(a, 1 - 1)` in a color term, 1 in an alpha one.
        F::DestinationAlpha if !four(pf) && !planes(pf) => 1.0,
        F::OneMinusDestinationAlpha if !four(pf) && !planes(pf) => 0.0,
        F::SourceAlphaSaturated if !four(pf) && !planes(pf) => match alpha {
            true => 1.0,
            false => a.min(0.0),
        },
        F::DestinationAlpha
        | F::OneMinusDestinationAlpha
        | F::SourceAlphaSaturated
        | F::DestinationColor
        | F::OneMinusDestinationColor
        | F::BlendColor
        | F::OneMinusBlendColor
        | F::BlendAlpha
        | F::OneMinusBlendAlpha
        | F::Source1Color
        | F::OneMinusSource1Color
        | F::Source1Alpha
        | F::OneMinusSource1Alpha
        | F::Unspecialized => return None,
    })
}

/// Whether the function folds Metal's source factor `f` into its output, at an attachment of
/// `pf` (the module docs).
pub(crate) fn folds(pf: PixelFormat, f: BlendFactor) -> bool {
    factor_value(pf, f, false, 0.0, 0.0).is_some()
}

/// Where Vulkan reads Metal's destination factor `f` of the color (`alpha` false) or alpha
/// terms at an attachment of `pf`; `None` where it does not.
fn read(pf: PixelFormat, f: BlendFactor, alpha: bool) -> Option<Read> {
    use vk::BlendFactor as V;
    use BlendFactor as F;
    // The color plane reads the source's alpha from the first output's alpha lane, and no
    // second output.
    if planes(pf) {
        return match f {
            F::Zero => Some(Read::Constant(V::ZERO)),
            F::One => Some(Read::Constant(V::ONE)),
            F::SourceAlpha => Some(Read::Alpha(false)),
            F::OneMinusSourceAlpha => Some(Read::Alpha(true)),
            _ => None,
        };
    }
    // `BGR10_XR` reads the source's alpha from the first output's alpha lane too, whose two alpha
    // bits its alpha factors of zero then write as zeros ([`lane_alpha`]).
    if !four(pf) {
        match f {
            F::SourceAlpha => return Some(Read::Alpha(false)),
            F::OneMinusSourceAlpha => return Some(Read::Alpha(true)),
            _ => {}
        }
    }
    Some(match f {
        F::Zero => Read::Constant(V::ZERO),
        F::One => Read::Constant(V::ONE),
        F::SourceAlpha => Read::Synthesized(true, false),
        F::OneMinusSourceAlpha => Read::Synthesized(true, true),
        // An alpha term's source color factor is the source's alpha.
        F::SourceColor => Read::Synthesized(alpha, false),
        F::OneMinusSourceColor => Read::Synthesized(alpha, true),
        F::DestinationAlpha if !four(pf) => Read::Constant(V::ONE),
        F::OneMinusDestinationAlpha if !four(pf) => Read::Constant(V::ZERO),
        F::DestinationAlpha
        | F::OneMinusDestinationAlpha
        | F::SourceAlphaSaturated
        | F::DestinationColor
        | F::OneMinusDestinationColor
        | F::BlendColor
        | F::OneMinusBlendColor
        | F::BlendAlpha
        | F::OneMinusBlendAlpha
        | F::Source1Color
        | F::OneMinusSource1Color
        | F::Source1Alpha
        | F::OneMinusSource1Alpha
        | F::Unspecialized => return None,
    })
}

/// Vulkan's operation of Metal's `op` (the module docs): `None` for a reverse subtraction.
fn operation(op: BlendOperation) -> Option<vk::BlendOp> {
    Some(match op {
        BlendOperation::Add => vk::BlendOp::ADD,
        BlendOperation::Subtract => vk::BlendOp::SUBTRACT,
        BlendOperation::Min => vk::BlendOp::MIN,
        BlendOperation::Max => vk::BlendOp::MAX,
        BlendOperation::ReverseSubtract | BlendOperation::Unspecialized => return None,
    })
}

/// Whether Metal's operation `op` takes factors: not a minimum or a maximum.
fn weighs(op: BlendOperation) -> bool {
    !matches!(op, BlendOperation::Min | BlendOperation::Max)
}

/// Where Vulkan reads the destination factors of Metal's blend `b` at an attachment of `pf`,
/// the color term's and `BGRA10_XR`'s alpha term's (a term whose operation takes no factor reads
/// none: one), and Vulkan's operations; `None` where the blend is not covered (the module docs).
fn reads(pf: PixelFormat, b: &ExtendedUnormBlend) -> Option<([Read; 2], [vk::BlendOp; 2])> {
    if pf == PixelFormat::BGR10XRSRGB && !b.stores_source(pf) {
        return None;
    }
    let rgb_op = operation(b.rgb_operation)?;
    // `BGR10_XR` stores no alpha: its alpha terms are not Metal's to blend.
    let alpha_op = match four(pf) {
        true => operation(b.alpha_operation)?,
        false => vk::BlendOp::ADD,
    };
    let term = |src, dst, op, alpha| {
        if !weighs(op) {
            Some(Read::Constant(vk::BlendFactor::ONE))
        } else if folds(pf, src) {
            read(pf, dst, alpha)
        } else {
            None
        }
    };
    let rgb = term(b.source_rgb, b.destination_rgb, b.rgb_operation, false)?;
    let alpha = if four(pf) {
        term(b.source_alpha, b.destination_alpha, b.alpha_operation, true)?
    } else {
        Read::Constant(vk::BlendFactor::ONE)
    };
    Some(([rgb, alpha], [rgb_op, alpha_op]))
}

/// Whether Vulkan can blend the codes, assuming dual-source blending is available.
pub(crate) fn covered(pf: PixelFormat, b: &ExtendedUnormBlend) -> bool {
    plane_multiply(pf, b) || reads(pf, b).is_some()
}

/// What a shader blend needs in addition to its fragment output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShaderBlend {
    /// The source alone suffices. No attachment read or sample shading is needed.
    Source,
    /// Read the destination at this pixel and sample.
    Fetch,
}

/// Whether a shader equation reads the destination. Min and max ignore both factors.
/// The other operations take any factor built from these two colors. On a target
/// without alpha, destination alpha is one and the saturated source alpha is zero.
/// A blend constant or a second source is unavailable.
fn equation(
    (src, dst, op): (BlendFactor, BlendFactor, BlendOperation),
    four: bool,
    alpha: bool,
) -> Option<bool> {
    use BlendFactor as F;
    match op {
        BlendOperation::Min | BlendOperation::Max => return Some(true),
        BlendOperation::Unspecialized => return None,
        BlendOperation::Add | BlendOperation::Subtract | BlendOperation::ReverseSubtract => {}
    }
    let reads = |factor| match factor {
        F::Zero
        | F::One
        | F::SourceColor
        | F::OneMinusSourceColor
        | F::SourceAlpha
        | F::OneMinusSourceAlpha => Some(false),
        F::DestinationColor | F::OneMinusDestinationColor => Some(true),
        F::DestinationAlpha | F::OneMinusDestinationAlpha => Some(four),
        F::SourceAlphaSaturated => Some(four && !alpha),
        _ => None,
    };
    let source_reads = reads(src)?;
    reads(dst)?;
    let zero = dst == F::Zero
        || (!four && matches!(dst, F::OneMinusDestinationAlpha | F::SourceAlphaSaturated));
    Some(source_reads || !zero)
}

/// The shader blend of `b`. Keep the linear formats' Vulkan blend wherever
/// possible. Both can require a second output for a destination factor, including
/// the alpha equation on `BGRA10_XR`. With no such output the function fetches
/// the destination. A `BGRA10_XR` blend outside the code-space equations and a
/// nonlinear blend always run in the function, reading only what they need.
fn shader_blend(pf: PixelFormat, b: &ExtendedUnormBlend, dual: bool) -> Option<ShaderBlend> {
    if matches!(pf, PixelFormat::BGR10XR | PixelFormat::BGRA10XR) {
        if let Some((terms, _)) = reads(pf, b) {
            let second = terms.iter().any(|r| matches!(r, Read::Synthesized(..)));
            return (!dual && second).then_some(ShaderBlend::Fetch);
        }
    }
    if !four(pf) && (pf != PixelFormat::BGR10XRSRGB || b.stores_source(pf)) {
        return None;
    }
    let rgb = equation(
        (b.source_rgb, b.destination_rgb, b.rgb_operation),
        four(pf),
        false,
    )?;
    let alpha = four(pf)
        && equation(
            (b.source_alpha, b.destination_alpha, b.alpha_operation),
            true,
            true,
        )?;
    Some(if rgb || alpha {
        ShaderBlend::Fetch
    } else {
        ShaderBlend::Source
    })
}

/// The shader blend the function takes on this device. Only dual-source blending
/// can provide the second output for a Vulkan blend of the codes.
pub(crate) fn takes_shader_blend(
    pf: PixelFormat,
    b: &ExtendedUnormBlend,
    p: &DeviceProfile,
) -> Option<ShaderBlend> {
    shader_blend(pf, b, p.fields().fragment.dual_src_blend)
}

/// Whether Metal's blend `b` at an attachment of `pf` is the two-plane multiply:
/// `RGB10A8_2P_XR10`'s color under `DestinationColor` and `Zero`, added. Vulkan blends it as
/// `SRC_ALPHA * src + ONE_MINUS_SRC_COLOR * dst` over a color output of the mask's complement
/// `1 - s` in RGB and XR black's code over 1023 in alpha: for a mask `s` in `[0, 1]` and a
/// destination code `d` over 1023, `(1 - s) 384/1023 + s d`, the code of Metal's product. Metal's
/// alpha equation runs on the alpha plane ([`plane_blend`]).
pub(crate) fn plane_multiply(pf: PixelFormat, b: &ExtendedUnormBlend) -> bool {
    pf == PixelFormat::RGB10A82PXR10
        && b.rgb_operation == BlendOperation::Add
        && b.source_rgb == BlendFactor::DestinationColor
        && b.destination_rgb == BlendFactor::Zero
}

/// Whether Vulkan's blend of Metal's blend `b` at a `BGR10_XR` attachment (`pf`) reads the source's
/// alpha from the first output's alpha lane (the module docs): its color term weighs, its source
/// factor folds, and its destination factor is the source's alpha or one minus it. The function
/// then writes Metal's clamped source alpha in that lane (`lower::stage_io::extended_unorm_color`),
/// and Vulkan's alpha factors of zero write the two alpha bits as zeros.
pub(crate) fn lane_alpha(pf: PixelFormat, b: &ExtendedUnormBlend) -> bool {
    !four(pf)
        && !planes(pf)
        && reads(pf, b).is_some_and(|(from, _)| matches!(from[0], Read::Alpha(_)))
}

/// The value of `X`, the source term the function writes ([`window_holds`]), of Metal's source
/// factor `src`, destination factor `dst` and operation `op` in a term of the color (`alpha`
/// false) or the alpha at an attachment of `pf`, for the clamped source `(s, a)` ([`factor_value`])
/// at codes of maximum `m`; and whether Vulkan's reading of `dst` is Metal's factor there (a factor
/// Vulkan reads from the second output, which it clamps to `[0, 1]`). `None` for a factor not
/// covered.
fn term(
    pf: PixelFormat,
    (src, dst, op): (BlendFactor, BlendFactor, BlendOperation),
    alpha: bool,
    (s, a): (f64, f64),
    m: f64,
) -> Option<(f64, bool)> {
    let (r, c) = (510.0 / m, 384.0 / m);
    if !weighs(op) {
        return Some((s * r + c, true));
    }
    let fs = factor_value(pf, src, alpha, s, a)?;
    let fd = factor_value(pf, dst, alpha, s, a)?;
    let read = (0.0..=1.0).contains(&fd);
    let weight = match op {
        BlendOperation::Subtract => 1.0 + fd,
        _ => 1.0 - fd,
    };
    Some((fs * s * r + weight * c, read))
}

/// Whether Vulkan's blend of Metal's blend `b` at an attachment of `pf` (covered: [`covered`])
/// stays within one code of Metal's for every source in Metal's clamped range: at every corner of
/// that range, and at the vertices of the products of the source with itself (0 and 0.5), the
/// corrected source term of the color, and of `BGRA10_XR`'s alpha, lies in `[0, 1]`, and Vulkan's
/// reading of each destination factor is Metal's. The term is at most quadratic in the source's
/// channel and affine in its alpha, so these points bound it.
pub(crate) fn window_holds(pf: PixelFormat, b: &ExtendedUnormBlend) -> bool {
    // The mask's complement leaves the UNORM range for a source below zero or above one.
    if plane_multiply(pf, b) {
        return false;
    }
    let m = match four(pf) {
        true => 65535.0 / 64.0,
        false => 1023.0,
    };
    let (low, high) = (-384.0 / 510.0, 638.0 / 510.0);
    let mut terms = vec![(
        (b.source_rgb, b.destination_rgb, b.rgb_operation),
        false,
        vec![low, 0.0, 0.5, high],
    )];
    if four(pf) {
        terms.push((
            (b.source_alpha, b.destination_alpha, b.alpha_operation),
            true,
            vec![0.0, 0.5, 1.0],
        ));
    }
    terms.into_iter().all(|(factors, alpha, sources)| {
        sources.iter().all(|&s| {
            let alphas = match alpha {
                true => vec![s],
                false => vec![0.0, 1.0],
            };
            alphas.into_iter().all(|a| {
                term(pf, factors, alpha, (s, a), m)
                    .is_some_and(|(x, read)| read && (-1e-9..=1.0 + 1e-9).contains(&x))
            })
        })
    })
}

/// The precision notes of Metal's blend `b` at an attachment of `pf` (covered: [`covered`]), from
/// its factors and operations alone (the module docs): none where it stores the source as it is,
/// `ExtendedRangeBlend` elsewhere, `ExtendedRangeBlendWindow` beside it where [`window_holds`]
/// does not, and `ExtendedRangeDocumentedPadding` where `BGR10_XR`'s blend reads the source's
/// alpha from the first output ([`lane_alpha`]).
pub(crate) fn notes(pf: PixelFormat, b: &ExtendedUnormBlend) -> Vec<PrecisionNote> {
    // `RGB10A8_2P_XR10`'s alpha plane blends too, its byte rounded at every draw.
    if b.stores_source(pf) && (!planes(pf) || b.stores_alpha()) {
        return Vec::new();
    }
    let mut notes = vec![PrecisionNote::ExtendedRangeBlend];
    if !window_holds(pf, b) {
        notes.push(PrecisionNote::ExtendedRangeBlendWindow);
    }
    if lane_alpha(pf, b) {
        notes.push(PrecisionNote::ExtendedRangeDocumentedPadding);
    }
    notes
}

/// Vulkan's blend of attachment `a`, of `BGR10_XR` or `BGRA10_XR`, or of `RGB10A8_2P_XR10`'s color
/// plane, on `p` (the module docs): `None` without blending or for a shader blend,
/// `NotImplemented(Format)` where neither covers the blend (naming `FormatCause::TwoPlaneBlend`
/// for `RGB10A8_2P_XR10`), and the descriptor's own errors. A blend of Metal's own second
/// output still goes through the dual-source feature check.
pub(crate) fn extended_blend(
    a: &ColorAttachmentDescriptor,
    p: &DeviceProfile,
) -> Result<Option<ExtendedBlend>, Error> {
    use vk::BlendFactor as V;
    // Metal 4's placeholders resolve to their slot's own default first.
    let a = &a.specialized();
    let pf = a.pixel_format;
    let b = ExtendedUnormBlend::of(a);
    // The fragment stage is checked against this same blend by `color_writes::check`.
    // Its output already contains the encoded result, even on devices without dual source.
    if pf == PixelFormat::BGR10XRSRGB && takes_shader_blend(pf, &b, p).is_some() {
        return Ok(None);
    }
    let Some(plain) = blend_factors(a, p)? else {
        return Ok(None);
    };
    let refused = || match planes(pf) {
        true => Error::from(Unsupported::format_use(FormatCause::TwoPlaneBlend)),
        false => Error::from(Unsupported::not_implemented(Feature::Format)),
    };
    // A factor of Metal's own second output, folded or read, is not covered.
    if plain.reads_second_output() {
        return Err(refused());
    }
    // A shader blend already includes both terms in the encoded output.
    if takes_shader_blend(pf, &b, p).is_some() {
        return Ok(None);
    }
    if plane_multiply(pf, &b) {
        return Ok(Some(ExtendedBlend {
            state: BlendState {
                src_color: V::SRC_ALPHA,
                dst_color: V::ONE_MINUS_SRC_COLOR,
                color_op: vk::BlendOp::ADD,
                src_alpha: V::ZERO,
                dst_alpha: V::ZERO,
                alpha_op: vk::BlendOp::ADD,
            },
            lanes: None,
        }));
    }
    let (reads, [rgb_op, alpha_op]) = reads(pf, &b).ok_or_else(refused)?;
    let synthesized = reads.iter().any(|r| matches!(r, Read::Synthesized(..)));
    let factor = |r: Read| match r {
        Read::Constant(v) => v,
        Read::Synthesized(false, false) => V::SRC1_COLOR,
        Read::Synthesized(false, true) => V::ONE_MINUS_SRC1_COLOR,
        Read::Synthesized(true, false) => V::SRC1_ALPHA,
        Read::Synthesized(true, true) => V::ONE_MINUS_SRC1_ALPHA,
        Read::Alpha(false) => V::SRC_ALPHA,
        Read::Alpha(true) => V::ONE_MINUS_SRC_ALPHA,
    };
    // The color plane's two alpha bits blend to zeros, as Metal writes them, whatever the first
    // output's alpha lane holds; `BGR10_XR`'s blend to zeros where its factors read that lane, the
    // documented padding, and to ones elsewhere, its output's alpha 1, as Metal's store writes them.
    let lane = reads.iter().any(|r| matches!(r, Read::Alpha(_)));
    let src_alpha = match planes(pf) || lane {
        true => V::ZERO,
        false => V::ONE,
    };
    let state = BlendState {
        src_color: V::ONE,
        dst_color: factor(reads[0]),
        color_op: rgb_op,
        src_alpha,
        dst_alpha: match four(pf) {
            true => factor(reads[1]),
            false => V::ZERO,
        },
        alpha_op,
    };
    // Without dual-source blending, a synthesized factor already took the shader blend.
    debug_assert!(!state.reads_second_output() || p.fields().fragment.dual_src_blend);
    // The second output holds Metal's color and alpha in the image's channels.
    let lanes = synthesized.then(|| [2, 1, 0, 3].map(FactorLane::Output));
    Ok(Some(ExtendedBlend { state, lanes }))
}

/// Vulkan's blend of the alpha plane of attachment `a`, of `RGB10A8_2P_XR10`
/// (`metal::format::second_plane`), on `p` (the module docs): Metal's alpha equation, whose
/// factors Vulkan reads in the plane's red, where the function writes the source's alpha in every
/// lane. `None` without blending or where the alpha's blend stores the source as it is (one and
/// zero, added); `NotImplemented(Format)` naming `FormatCause::TwoPlaneBlend` for a factor of
/// Metal's second output; the descriptor's own errors.
pub(crate) fn plane_blend(
    a: &ColorAttachmentDescriptor,
    p: &DeviceProfile,
) -> Result<Option<BlendState>, Error> {
    use vk::BlendFactor as V;
    use BlendFactor as F;
    let a = &a.specialized();
    if blend_factors(a, p)?.is_none() {
        return Ok(None);
    }
    let b = ExtendedUnormBlend::of(a);
    if b.stores_alpha() {
        return Ok(None);
    }
    let refused = || Error::from(Unsupported::format_use(FormatCause::TwoPlaneBlend));
    // An alpha term's factors, in the plane's red: a color factor of the source or the
    // destination is its alpha there.
    let factor = |f: BlendFactor| -> Result<V, Error> {
        Ok(match f {
            F::Zero => V::ZERO,
            F::One | F::SourceAlphaSaturated => V::ONE,
            F::SourceColor | F::SourceAlpha => V::SRC_COLOR,
            F::OneMinusSourceColor | F::OneMinusSourceAlpha => V::ONE_MINUS_SRC_COLOR,
            F::DestinationColor | F::DestinationAlpha => V::DST_COLOR,
            F::OneMinusDestinationColor | F::OneMinusDestinationAlpha => V::ONE_MINUS_DST_COLOR,
            F::BlendColor | F::BlendAlpha => V::CONSTANT_ALPHA,
            F::OneMinusBlendColor | F::OneMinusBlendAlpha => V::ONE_MINUS_CONSTANT_ALPHA,
            F::Source1Color
            | F::OneMinusSource1Color
            | F::Source1Alpha
            | F::OneMinusSource1Alpha
            | F::Unspecialized => return Err(refused()),
        })
    };
    let op = match b.alpha_operation {
        BlendOperation::Add => vk::BlendOp::ADD,
        BlendOperation::Subtract => vk::BlendOp::SUBTRACT,
        BlendOperation::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOperation::Min => vk::BlendOp::MIN,
        BlendOperation::Max => vk::BlendOp::MAX,
        BlendOperation::Unspecialized => return Err(refused()),
    };
    let (src, dst) = (factor(b.source_alpha)?, factor(b.destination_alpha)?);
    Ok(Some(BlendState {
        src_color: src,
        dst_color: dst,
        color_op: op,
        src_alpha: src,
        dst_alpha: dst,
        alpha_op: op,
    }))
}

#[cfg(test)]
mod tests;

//! [`window_holds`] and [`notes`] against a dense numeric model of the source term: every factor
//! pair and operation Metal names, at the three formats, so a factor or an operation that is added
//! later is classified here before it reaches a pipeline; the figure `ExtendedRangeBlendWindow`
//! states, against a model of both blends' stores over the same grid; and `RGB10A8_2P_XR10`'s two
//! planes' blends ([`extended_blend`], [`plane_blend`]).

use super::*;

/// [`extended_blend`] of `c` as the pipeline's only attachment.
fn alone(c: &ColorAttachmentDescriptor, p: &DeviceProfile) -> Result<Option<ExtendedBlend>, Error> {
    extended_blend((0, c), Attachments::written(&[Some(*c)]), p)
}

/// Metal's factor `f` in a term of the color (`alpha` false) or the alpha at an attachment of
/// `pf`, for the clamped source whose channel in the term is `s` and alpha `a`, as Metal's
/// documentation states each factor, with `BGR10_XR`'s destination alpha 1; `None` for a factor
/// that reads the destination's color, `BGRA10_XR`'s or `RGB10A8_2P_XR10`'s destination alpha, the
/// blend color or a second output.
fn metal_factor(pf: PixelFormat, f: BlendFactor, alpha: bool, s: f64, a: f64) -> Option<f64> {
    use BlendFactor as F;
    let opaque = pf == PixelFormat::BGR10XR;
    match f {
        F::Zero => Some(0.0),
        F::One => Some(1.0),
        F::SourceColor => Some(s),
        F::OneMinusSourceColor => Some(1.0 - s),
        F::SourceAlpha => Some(a),
        F::OneMinusSourceAlpha => Some(1.0 - a),
        F::DestinationAlpha if opaque => Some(1.0),
        F::OneMinusDestinationAlpha if opaque => Some(0.0),
        F::SourceAlphaSaturated if opaque && alpha => Some(1.0),
        // `min(a, 1 - Ad)` with the destination alpha 1.
        F::SourceAlphaSaturated if opaque => Some(a.min(0.0)),
        _ => None,
    }
}

/// Whether the source term of `(src, dst, op)` lies in `[0, 1]`, and Metal's destination factor in
/// `[0, 1]` where Vulkan reads it from the second output, at every point of a dense grid over the
/// clamped source's range; `None` where a factor is not modelled.
fn dense_holds(pf: PixelFormat, b: &ExtendedUnormBlend) -> Option<bool> {
    let wide = pf == PixelFormat::BGRA10XR;
    let m = match wide {
        true => 65535.0 / 64.0,
        false => 1023.0,
    };
    let (low, high) = (-384.0 / 510.0, 638.0 / 510.0);
    let mut terms = vec![(b.source_rgb, b.destination_rgb, b.rgb_operation, false)];
    if wide {
        terms.push((b.source_alpha, b.destination_alpha, b.alpha_operation, true));
    }
    let mut holds = true;
    for (src, dst, op, alpha) in terms {
        // An alpha term's own channel is the alpha.
        let channels = if alpha { 0 } else { 200 };
        for i in 0..=channels {
            for j in 0..=20 {
                let a = f64::from(j) / 20.0;
                let s = match alpha {
                    true => a,
                    false => low + (high - low) * f64::from(i) / 200.0,
                };
                let x = match op {
                    BlendOperation::Add
                        if pf == PixelFormat::RGB10A82PXR10
                            && src == BlendFactor::DestinationColor
                            && dst == BlendFactor::Zero =>
                    {
                        1.0 - s
                    }
                    BlendOperation::Min | BlendOperation::Max => (s * 510.0 + 384.0) / m,
                    // Vulkan's constants fade the codes, and clamp the blend color to `[0, 1]`,
                    // as Metal clamps its alpha alone.
                    _ if b.by_constants && fading(src, dst, op, alpha) => {
                        let of_alpha = matches!(
                            src,
                            BlendFactor::BlendAlpha | BlendFactor::OneMinusBlendAlpha
                        );
                        holds &= alpha || of_alpha;
                        (s * 510.0 + 384.0) / m
                    }
                    _ => {
                        let fs = metal_factor(pf, src, alpha, s, a)?;
                        let fd = metal_factor(pf, dst, alpha, s, a)?;
                        if !(0.0..=1.0).contains(&fd) {
                            holds = false;
                        }
                        let weight = match op {
                            BlendOperation::Subtract => 1.0 + fd,
                            _ => 1.0 - fd,
                        };
                        (fs * s * 510.0 + weight * 384.0) / m
                    }
                };
                if !(-1e-9..=1.0 + 1e-9).contains(&x) {
                    holds = false;
                }
            }
        }
    }
    Some(holds)
}

/// Whether `(src, dst, op)` of the color (`alpha` false) or the alpha is a fade by the blend color
/// or its alpha: a factor and its complement, added.
fn fading(src: BlendFactor, dst: BlendFactor, op: BlendOperation, alpha: bool) -> bool {
    use BlendFactor as F;
    let pair = |f: BlendFactor| match f {
        F::BlendColor => Some((alpha, 0)),
        F::OneMinusBlendColor => Some((alpha, 1)),
        F::BlendAlpha => Some((true, 0)),
        F::OneMinusBlendAlpha => Some((true, 1)),
        _ => None,
    };
    let sum = pair(src)
        .zip(pair(dst))
        .map(|(s, d)| (s.0 == d.0, s.1 + d.1));
    op == BlendOperation::Add && sum == Some((true, 1))
}

/// Whether `f` is the blend color, its alpha, or one minus either.
fn constant(f: BlendFactor) -> bool {
    use BlendFactor as F;
    matches!(
        f,
        F::BlendColor | F::OneMinusBlendColor | F::BlendAlpha | F::OneMinusBlendAlpha
    )
}

/// A blend of `(src, dst, op)` for the color and the alpha alike, at a `BGRA10_XR` attachment.
fn blend(src: BlendFactor, dst: BlendFactor, op: BlendOperation) -> ExtendedUnormBlend {
    blend_at(PixelFormat::BGRA10XR, src, dst, op)
}

/// [`blend`] at an attachment of `pf`.
fn blend_at(
    pf: PixelFormat,
    src: BlendFactor,
    dst: BlendFactor,
    op: BlendOperation,
) -> ExtendedUnormBlend {
    let mut c = ColorAttachmentDescriptor::new(pf);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = src;
    c.destination_rgb_blend_factor = dst;
    c.rgb_blend_operation = op;
    c.source_alpha_blend_factor = src;
    c.destination_alpha_blend_factor = dst;
    c.alpha_blend_operation = op;
    ExtendedUnormBlend::of(&c)
}

/// For every factor pair and operation Metal names, at the three formats: a covered blend's corner
/// evaluation is the dense model's, and its notes are none where it stores its source as it is,
/// `ExtendedRangeBlend` elsewhere, with `ExtendedRangeBlendWindow` where the window does not hold
/// and `ExtendedRangeDocumentedPadding` where a `BGR10_XR` blend's destination factor is the
/// source's alpha or one minus it, added or subtracted; an uncovered one is a factor or an
/// operation the module refuses.
#[test]
fn every_factor_pair_and_operation_is_classified_at_the_corners() {
    let factors: Vec<BlendFactor> = BlendFactor::ALL
        .iter()
        .copied()
        .filter(|f| *f != BlendFactor::Unspecialized)
        .collect();
    let operations: Vec<BlendOperation> = BlendOperation::ALL
        .iter()
        .copied()
        .filter(|o| *o != BlendOperation::Unspecialized)
        .collect();
    let mut counted = [0usize; 4];
    for pf in [
        PixelFormat::BGR10XR,
        PixelFormat::BGRA10XR,
        PixelFormat::RGB10A82PXR10,
    ] {
        for &src in &factors {
            for &dst in &factors {
                for &op in &operations {
                    let b = blend_at(pf, src, dst, op);
                    let what = format!("{pf:?} {src:?} {dst:?} {op:?}");
                    if !covered(pf, &b) {
                        let refused = op == BlendOperation::ReverseSubtract
                            || (op != BlendOperation::Min
                                && op != BlendOperation::Max
                                && (!folds(pf, src) || read(pf, dst, false).is_none()));
                        assert!(refused, "{what}: uncovered");
                        counted[0] += 1;
                        continue;
                    }
                    let dense = dense_holds(pf, &b).unwrap_or_else(|| panic!("{what}: modelled"));
                    assert_eq!(window_holds(pf, &b), dense, "{what}");
                    let mut n = notes(pf, &b);
                    // `BGR10_XR`'s blends that read the source's alpha from the first output.
                    let padded = pf == PixelFormat::BGR10XR
                        && matches!(op, BlendOperation::Add | BlendOperation::Subtract)
                        && matches!(
                            dst,
                            BlendFactor::SourceAlpha | BlendFactor::OneMinusSourceAlpha
                        );
                    assert_eq!(lane_alpha(pf, &b), padded, "{what}");
                    if padded {
                        assert_eq!(
                            n.pop(),
                            Some(PrecisionNote::ExtendedRangeDocumentedPadding),
                            "{what}"
                        );
                    }
                    match (b.stores_source(pf), dense) {
                        (true, _) => {
                            assert!(n.is_empty(), "{what}: {n:?}");
                            counted[1] += 1;
                        }
                        (false, true) => {
                            assert_eq!(n, vec![PrecisionNote::ExtendedRangeBlend], "{what}");
                            counted[2] += 1;
                        }
                        (false, false) => {
                            assert_eq!(
                                n,
                                vec![
                                    PrecisionNote::ExtendedRangeBlend,
                                    PrecisionNote::ExtendedRangeBlendWindow
                                ],
                                "{what}"
                            );
                            counted[3] += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(counted.iter().all(|&c| c > 0), "{counted:?}");
}

/// Every specialized RGB equation of the nonlinear twin has exactly one outcome.
/// In particular, a source factor can need a fetch even with a zero destination term.
/// BGR10 has no alpha channel. Its alpha equation cannot add a read or refusal.
#[test]
fn srgb_blends_only_fetch_when_the_rgb_equation_reads_the_destination() {
    use BlendFactor as F;
    use BlendOperation as O;
    let pf = PixelFormat::BGR10XRSRGB;
    let available = |f| {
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
        ) || constant(f)
            || reads_second_output(f)
    };
    for &src in F::ALL {
        for &dst in F::ALL {
            for &op in O::ALL {
                let mut b = blend_at(pf, src, dst, op);
                b.source_alpha = F::BlendAlpha;
                b.destination_alpha = F::Source1Alpha;
                let (src, dst, op) = (b.source_rgb, b.destination_rgb, b.rgb_operation);
                let replace = (src, dst, op) == (F::One, F::Zero, O::Add);
                let extrema = matches!(op, O::Min | O::Max);
                let supported = extrema || (available(src) && available(dst));
                let needs_dst = extrema
                    || matches!(src, F::DestinationColor | F::OneMinusDestinationColor)
                    || !matches!(
                        dst,
                        F::Zero | F::OneMinusDestinationAlpha | F::SourceAlphaSaturated
                    );
                let want = match (replace || !supported, needs_dst) {
                    (true, _) => None,
                    (false, true) => Some(ShaderBlend::Fetch),
                    (false, false) => Some(ShaderBlend::Source),
                };
                assert_eq!(shader_blend(pf, &b, false), want, "{b:?}");
                assert_eq!(covered(pf, &b), replace, "{b:?}");
                // The alpha's equation, by the second output, is the function's too, but for a
                // minimum and a maximum, which Vulkan blends.
                let linear = PixelFormat::BGRA10XR;
                let want = (supported && !extrema).then_some(ShaderBlend::Fetch);
                assert_eq!(shader_blend(linear, &b, false), want, "{linear:?} {b:?}");
            }
        }
    }
}

/// Every factor pair and operation of the color at an `RGB10A8_2P_XR10` attachment: Vulkan blends
/// its color plane by the factors it reads from one output and by the multiply, the function every
/// other equation but one of Metal's second output, whatever the device's dual-source blending and
/// the alpha's equation, and it reads the alpha plane where a term it weighs reads that alpha.
#[test]
fn two_plane_blends_run_in_the_function_only_where_vulkan_has_none() {
    use BlendFactor as F;
    use BlendOperation as O;
    let pf = PixelFormat::RGB10A82PXR10;
    let alpha = |f| {
        matches!(
            f,
            F::DestinationAlpha | F::OneMinusDestinationAlpha | F::SourceAlphaSaturated
        )
    };
    let color = |f| matches!(f, F::DestinationColor | F::OneMinusDestinationColor);
    let read = |f| {
        matches!(
            f,
            F::Zero | F::One | F::SourceAlpha | F::OneMinusSourceAlpha
        )
    };
    let folded = |f| read(f) || matches!(f, F::SourceColor | F::OneMinusSourceColor);
    let available = |f| folded(f) || alpha(f) || color(f) || constant(f);
    let mut counted = [0; 4];
    for &src in F::ALL {
        for &dst in F::ALL {
            for &op in O::ALL {
                let mut b = blend_at(pf, src, dst, op);
                b.source_alpha = F::Source1Alpha;
                b.alpha_operation = O::ReverseSubtract;
                let (src, dst, op) = (b.source_rgb, b.destination_rgb, b.rgb_operation);
                let extrema = matches!(op, O::Min | O::Max);
                let vulkans = extrema
                    || op != O::ReverseSubtract && folded(src) && read(dst)
                    || (src, dst, op) == (F::DestinationColor, F::Zero, O::Add);
                assert_eq!(covered(pf, &b), vulkans, "{b:?}");
                let want = if vulkans || !available(src) || !available(dst) {
                    None
                } else if alpha(src) || color(src) || dst != F::Zero {
                    Some(ShaderBlend::Fetch)
                } else {
                    Some(ShaderBlend::Source)
                };
                for dual in [false, true] {
                    assert_eq!(shader_blend(pf, &b, dual), want, "{b:?} dual {dual}");
                }
                let plane = !extrema && (alpha(src) || alpha(dst));
                assert_eq!(reads_alpha_plane(pf, &b), plane, "{b:?}");
                assert!(!reads_alpha_plane(PixelFormat::BGRA10XR, &b));
                counted[match (vulkans, want) {
                    (true, _) => 0,
                    (_, Some(ShaderBlend::Fetch)) => 1,
                    (_, Some(ShaderBlend::Source)) => 2,
                    (_, None) => 3,
                }] += 1;
            }
        }
    }
    assert!(counted.iter().all(|&c| c > 0), "{counted:?}");
}

/// Every factor pair and operation in each BGRA equation. Compare the shader
/// choice with the independent code-space model and which factors need the destination.
#[test]
fn bgra10_xr_blends_in_the_function_only_when_the_codes_cannot() {
    use BlendFactor as F;
    use BlendOperation as O;
    let pf = PixelFormat::BGRA10XR;
    let source = |f| {
        matches!(
            f,
            F::Zero
                | F::One
                | F::SourceColor
                | F::OneMinusSourceColor
                | F::SourceAlpha
                | F::OneMinusSourceAlpha
        )
    };
    let destination = |f| {
        matches!(
            f,
            F::DestinationColor
                | F::OneMinusDestinationColor
                | F::DestinationAlpha
                | F::OneMinusDestinationAlpha
        )
    };
    let available = |f| {
        source(f)
            || destination(f)
            || constant(f)
            || reads_second_output(f)
            || f == F::SourceAlphaSaturated
    };
    let identity = blend(F::One, F::Zero, O::Add);
    for &s in F::ALL {
        for &d in F::ALL {
            for &op in O::ALL {
                let both = blend(s, d, op);
                let (src, dst, op) = (both.source_rgb, both.destination_rgb, both.rgb_operation);
                for alpha in [false, true] {
                    let mut b = identity;
                    if alpha {
                        b.source_alpha = src;
                        b.destination_alpha = dst;
                        b.alpha_operation = op;
                    } else {
                        b.source_rgb = src;
                        b.destination_rgb = dst;
                        b.rgb_operation = op;
                    }
                    let extrema = matches!(op, O::Min | O::Max);
                    let codes = extrema || (op != O::ReverseSubtract && source(src) && source(dst));
                    assert_eq!(covered(pf, &b), codes, "{b:?}");
                    for dual in [false, true] {
                        let fixed = codes && (extrema || dual || matches!(dst, F::One | F::Zero));
                        let want = if fixed || !available(src) || !available(dst) {
                            None
                        } else if dst != F::Zero
                            || destination(src)
                            || (src == F::SourceAlphaSaturated && !alpha)
                        {
                            Some(ShaderBlend::Fetch)
                        } else {
                            Some(ShaderBlend::Source)
                        };
                        assert_eq!(shader_blend(pf, &b, dual), want, "{b:?} dual {dual}");
                    }
                }
            }
        }
    }
}

/// `BGR10_XR`'s blends whose color's destination factor is the source's color or one minus it,
/// added or subtracted under a source factor the function folds, take one of two forms by the
/// device's `dualSrcBlend` alone, whatever their alpha
/// factors: with it, Vulkan's blend of the codes, which covers each of them and reads the
/// destination factor from a second output (`SRC1_COLOR` or its complement, with the second
/// output's lanes); without it, the function's ([`shader_blend`]: a fetch of the destination),
/// with no Vulkan blend. Each other blend is the same on both devices, including equations
/// that need decoded channels, reverse subtraction or a factor of the blend color, but a fade by
/// it, which both blend by Vulkan's constants. A second Metal source stays outside the function's
/// blend.
#[test]
fn bgr10_xr_blends_of_the_source_color_are_dual_source_or_the_functions() {
    use vk::BlendFactor as V;
    use BlendFactor as F;
    use BlendOperation as O;
    let pf = PixelFormat::BGR10XR;
    let dual = crate::pipeline::testing::profile("lavapipe").expect("profile");
    let single = crate::pipeline::testing::profile_without(
        "lavapipe",
        &[crate::device::VkFeature::DualSrcBlend],
    )
    .expect("profile");
    assert!(dual.fields().fragment.dual_src_blend);
    assert!(!single.fields().fragment.dual_src_blend);
    let mut candidates = 0;
    for &src in F::ALL {
        for &dst in F::ALL {
            for &op in O::ALL {
                let mut b = blend_at(pf, src, dst, op);
                b.source_alpha = F::BlendAlpha;
                b.destination_alpha = F::OneMinusSourceColor;
                // Metal's placeholders resolved to their defaults: one, zero, added.
                let (src, dst, op) = (b.source_rgb, b.destination_rgb, b.rgb_operation);
                let what = format!("{src:?} {dst:?} {op:?}");
                let want = matches!(op, O::Add | O::Subtract)
                    && matches!(dst, F::SourceColor | F::OneMinusSourceColor)
                    && folds(pf, src);
                let color = |f| matches!(f, F::DestinationColor | F::OneMinusDestinationColor);
                let own = |f| constant(f) || reads_second_output(f);
                let available = |f| folds(pf, f) || color(f) || own(f);
                let needs_function = op == O::ReverseSubtract
                    || color(src)
                    || color(dst)
                    || own(src)
                    || own(dst)
                    || dst == F::SourceAlphaSaturated;
                let regular = if needs_function
                    && !fading(src, dst, op, false)
                    && !matches!(op, O::Min | O::Max)
                    && available(src)
                    && available(dst)
                {
                    let read = color(src)
                        || !matches!(
                            dst,
                            F::Zero | F::OneMinusDestinationAlpha | F::SourceAlphaSaturated
                        );
                    Some(if read {
                        ShaderBlend::Fetch
                    } else {
                        ShaderBlend::Source
                    })
                } else {
                    None
                };
                assert_eq!(shader_blend(pf, &b, true), regular, "{what}");
                assert_eq!(
                    shader_blend(pf, &b, false),
                    if want {
                        Some(ShaderBlend::Fetch)
                    } else {
                        regular
                    },
                    "{what}"
                );
                let mut c = ColorAttachmentDescriptor::new(pf);
                c.blending_enabled = true;
                c.source_rgb_blend_factor = src;
                c.destination_rgb_blend_factor = dst;
                c.rgb_blend_operation = op;
                let (on_dual, on_single) = (alone(&c, &dual), alone(&c, &single));
                if regular.is_some() {
                    assert!(matches!(on_dual, Ok(None)), "{what}: a Vulkan blend");
                    assert!(matches!(on_single, Ok(None)), "{what}: a Vulkan blend");
                    continue;
                }
                // A minimum and a maximum weigh by no factor, but Vulkan takes its `SRC1` factors on
                // a device with dual-source blending alone.
                if matches!(op, O::Min | O::Max)
                    && (reads_second_output(src) || reads_second_output(dst))
                {
                    assert!(on_dual.is_ok() && on_single.is_err(), "{what}");
                    continue;
                }
                if !want {
                    assert_eq!(on_dual.is_ok(), on_single.is_ok(), "{what}");
                    assert_eq!(
                        on_dual.ok().flatten().map(|x| x.state),
                        on_single.ok().flatten().map(|x| x.state),
                        "{what}"
                    );
                    continue;
                }
                candidates += 1;
                assert!(covered(pf, &b), "{what}: covered");
                let (from, _) = reads(pf, &b).expect("Vulkan's reads");
                assert!(
                    matches!(from[0], Read::Synthesized(false, _)),
                    "{what}: a second output"
                );
                let x = (on_dual.unwrap_or_else(|e| panic!("{what}: {e}")))
                    .unwrap_or_else(|| panic!("{what}: Vulkan's blend"));
                let factor = match dst {
                    F::SourceColor => V::SRC1_COLOR,
                    _ => V::ONE_MINUS_SRC1_COLOR,
                };
                assert_eq!(
                    (x.state.src_color, x.state.dst_color),
                    (V::ONE, factor),
                    "{what}"
                );
                assert!(x.lanes.is_some(), "{what}: the second output's lanes");
                assert!(
                    matches!(on_single, Ok(None)),
                    "{what}: the function's blend"
                );
            }
        }
    }
    // Ten source factors (the nine the function folds, and the placeholder's one), two destination
    // factors, three operations (added, subtracted, and the placeholder's added).
    assert_eq!(candidates, 10 * 2 * 3);
}

/// The pipeline decides whether a blend of the codes reads its destination factor from a second
/// output, the same on a device with dual-source blending and on one without that a fetch serves:
/// at color 0 of a function that writes no other attachment, however many the pipeline has, and
/// nowhere else, where the function computes the blend. A blend that reads no second output is
/// Vulkan's at every attachment.
#[test]
fn a_second_output_is_of_color_0_written_alone() {
    use BlendFactor as F;
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    let at = |pf, destination| {
        let mut c = ColorAttachmentDescriptor::new(pf);
        c.blending_enabled = true;
        c.destination_rgb_blend_factor = destination;
        c.destination_alpha_blend_factor = destination;
        c
    };
    for pf in [PixelFormat::BGR10XR, PixelFormat::BGRA10XR] {
        let screen = at(pf, F::OneMinusSourceColor);
        let over = at(pf, F::OneMinusSourceAlpha);
        let plain = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        for (colors, color, written, second) in [
            (vec![Some(screen)], 0, vec![0], true),
            (vec![Some(screen), Some(plain)], 0, vec![0], true),
            // A color the function writes that the pipeline does not attach goes nowhere.
            (vec![Some(screen), None], 0, vec![0, 1, 7], true),
            (vec![Some(screen), Some(plain)], 0, vec![0, 1], false),
            (vec![Some(plain), Some(screen)], 1, vec![0, 1], false),
            (vec![Some(plain), Some(screen)], 1, vec![1], false),
            (vec![None, Some(screen)], 1, vec![1], false),
        ] {
            let what = format!("{pf:?} at {color}, of {written:?}");
            let attachments = Attachments::of(&colors, written.iter().copied());
            let b = extended_unorm_blend_of((color, &screen), attachments, &p);
            assert_eq!(b.without_second_output, !second, "{what}");
            let function = takes_shader_blend(pf, &b, &p);
            assert_eq!(function.is_none(), second, "{what}: {function:?}");
            let made = extended_blend((color, &screen), attachments, &p).expect("a blend");
            assert_eq!(made.is_some_and(|m| m.lanes.is_some()), second, "{what}");
            let mut others = colors.clone();
            others[color as usize] = Some(over);
            let attachments = Attachments::of(&others, written.iter().copied());
            let b = extended_unorm_blend_of((color, &over), attachments, &p);
            // `BGRA10_XR`'s source alpha weighs its codes from a second output too.
            let synthesized = reads_second(pf, &b);
            assert_eq!(synthesized, pf == PixelFormat::BGRA10XR, "{what}");
            assert_eq!(b.without_second_output, synthesized && !second, "{what}");
        }
    }
}

/// A fade by the blend color or its alpha is Vulkan's, by its blend constants, over the plain
/// source term, whatever the device's dual-source blending: the source's factor the destination's
/// complement, the alpha equation's its own. Beside an attachment that takes the constants in
/// another order the function computes it: beside a blend by the blend color's own channels for a
/// fade by them, and beside a rotated attachment that reads them for either.
#[test]
fn a_fade_by_the_blend_color_is_vulkans_where_the_constants_are_its_own() {
    use vk::BlendFactor as V;
    use BlendFactor as F;
    use BlendOperation as O;
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    let at = |pf, src, dst| {
        let mut c = ColorAttachmentDescriptor::new(pf);
        c.blending_enabled = true;
        (c.source_rgb_blend_factor, c.source_alpha_blend_factor) = (src, src);
        (
            c.destination_rgb_blend_factor,
            c.destination_alpha_blend_factor,
        ) = (dst, dst);
        c
    };
    let color = (V::CONSTANT_COLOR, V::ONE_MINUS_CONSTANT_COLOR);
    let alpha = (V::CONSTANT_ALPHA, V::ONE_MINUS_CONSTANT_ALPHA);
    for pf in [PixelFormat::BGR10XR, PixelFormat::BGRA10XR] {
        for (src, dst, (one, other)) in [
            (F::BlendColor, F::OneMinusBlendColor, color),
            (F::OneMinusBlendColor, F::BlendColor, (color.1, color.0)),
            (F::BlendAlpha, F::OneMinusBlendAlpha, alpha),
            (F::OneMinusBlendAlpha, F::BlendAlpha, (alpha.1, alpha.0)),
        ] {
            let c = at(pf, src, dst);
            let what = format!("{pf:?} {src:?}");
            let b = ExtendedUnormBlend::of(&c);
            assert!(b.by_constants && covered(pf, &b), "{what}");
            assert_eq!(shader_blend(pf, &b, false), None, "{what}");
            let made = |beside: &[Option<ColorAttachmentDescriptor>]| {
                let made = extended_blend(
                    (beside.len() as u32 - 1, &c),
                    Attachments::written(beside),
                    &p,
                )
                .expect("a blend");
                assert!(made.is_none_or(|made| made.lanes.is_none()), "{what}");
                made.map(|made| made.state)
            };
            let state = made(&[Some(c)]).expect("Vulkan's");
            assert_eq!((state.src_color, state.dst_color), (one, other), "{what}");
            let of_alpha = |f| match f {
                V::CONSTANT_COLOR => V::CONSTANT_ALPHA,
                V::ONE_MINUS_CONSTANT_COLOR => V::ONE_MINUS_CONSTANT_ALPHA,
                f => f,
            };
            let alphas = match four(pf) {
                true => (of_alpha(one), of_alpha(other)),
                false => (V::ONE, V::ZERO),
            };
            assert_eq!((state.src_alpha, state.dst_alpha), alphas, "{what}");
            let own = (one, other) == color || (other, one) == color;
            let plain = at(PixelFormat::RGBA8Unorm, F::BlendColor, F::One);
            let mean = at(PixelFormat::RGBA8Unorm, F::BlendAlpha, F::One);
            let rotated = at(PixelFormat::ARGB8Unorm, F::BlendColor, F::Zero);
            let twin = at(PixelFormat::BGRA10XR, F::BlendColor, F::OneMinusBlendColor);
            for (beside, vulkans) in [(plain, !own), (mean, true), (rotated, false), (twin, true)] {
                assert_eq!(
                    made(&[Some(beside), Some(c)]),
                    vulkans.then_some(state),
                    "{what} beside {beside:?}"
                );
            }
        }
        // Not a factor and its complement, or not added.
        for (src, dst, op) in [
            (F::BlendColor, F::OneMinusBlendAlpha, O::Add),
            (F::BlendColor, F::BlendColor, O::Add),
            (F::BlendColor, F::OneMinusBlendColor, O::Subtract),
        ] {
            let b = blend_at(PixelFormat::BGR10XR, src, dst, op);
            assert!(!b.by_constants, "{src:?} {dst:?} {op:?}");
        }
    }
}

/// The blends the notes name: straight alpha-over, a source factor of zero, a minimum and a maximum
/// hold the window; an addition of one and one, premultiplied source-over and a destination factor
/// of the source's color do not; one and zero, added, carries no note.
#[test]
fn the_named_blends_hold_the_window_or_not() {
    use BlendFactor as F;
    use BlendOperation as O;
    for pf in [PixelFormat::BGR10XR, PixelFormat::BGRA10XR] {
        let mut straight = blend(F::SourceAlpha, F::OneMinusSourceAlpha, O::Add);
        straight.source_alpha = F::One;
        for (name, b, holds) in [
            ("straight-over", straight, true),
            (
                "destination-in",
                blend(F::Zero, F::SourceAlpha, O::Add),
                true,
            ),
            (
                "destination-out",
                blend(F::Zero, F::OneMinusSourceAlpha, O::Add),
                true,
            ),
            ("clear", blend(F::Zero, F::Zero, O::Add), true),
            ("minimum", blend(F::One, F::One, O::Min), true),
            ("maximum", blend(F::One, F::One, O::Max), true),
            ("plus", blend(F::One, F::One, O::Add), false),
            (
                "source-over",
                blend(F::One, F::OneMinusSourceAlpha, O::Add),
                false,
            ),
            ("modulate", blend(F::Zero, F::SourceColor, O::Add), false),
        ] {
            assert!(covered(pf, &b), "{pf:?} {name}");
            assert_eq!(window_holds(pf, &b), holds, "{pf:?} {name}");
            assert_eq!(
                notes(pf, &b).contains(&PrecisionNote::ExtendedRangeBlendWindow),
                !holds,
                "{pf:?} {name}"
            );
        }
        let identity = blend(F::One, F::Zero, O::Add);
        assert!(identity.stores_source(pf), "{pf:?}");
        assert!(notes(pf, &identity).is_empty(), "{pf:?}");
    }
}

/// The figure `PrecisionNote::ExtendedRangeBlendWindow` states for a blend outside the window: the
/// most codes a channel Vulkan's blend stores lies from Metal's, the worst blend's
/// ([`the_window_note_bounds_every_blend_it_covers`]). The note's doc (`pipeline::artifact`) and
/// docs/API.md's catalogue entry `metal2vulkan-degrade-extended-range-blend-window` state it.
const WINDOW_WORST: u32 = 770;

/// The figure the note states for `RGB10A8_2P_XR10`'s multiply ([`plane_multiply`]).
const MULTIPLY_WORST: u32 = 384;

/// The figures the note states for a fade by the blend color ([`fade_line`]): of a color inside
/// `[0, 1]`, as of its alpha everywhere, and of one outside it.
const FADE_WORST: [u32; 2] = [1, 439];

/// One term of a blend at one source point as linear functions of the destination's code `d`
/// before either blend clamps its result ([`term_line`]): Metal's result in codes,
/// `metal.0 + metal.1 d`, and Vulkan's in the field's fraction, `vulkan.0 + vulkan.1 d`.
#[derive(Clone, Copy, Debug)]
struct Line {
    metal: (f64, f64),
    vulkan: (f64, f64),
}

impl Line {
    /// The codes Metal's blend and Vulkan's store at the destination code `d` of an attachment of
    /// `pf`: Metal's result rounded to nearest even and clamped to codes 0 to 1023; Vulkan's
    /// clamped to `[0, 1]` and rounded to the field, the code its field's top ten bits hold.
    fn codes(self, pf: PixelFormat, d: u32) -> (f64, f64) {
        let d = f64::from(d);
        let metal = (self.metal.0 + self.metal.1 * d)
            .round_ties_even()
            .clamp(0.0, 1023.0);
        let fraction = (self.vulkan.0 + self.vulkan.1 * d).clamp(0.0, 1.0);
        let vulkan = match pf == PixelFormat::BGRA10XR {
            true => ((fraction * 65535.0).round() / 64.0).floor(),
            false => (fraction * 1023.0).round(),
        };
        (metal, vulkan)
    }

    /// The destination codes, as reals, where Metal's or Vulkan's clamp of the result engages.
    fn kinks(self) -> Vec<f64> {
        let mut out = Vec::new();
        if self.metal.1.abs() > 0.0 {
            out.extend([0.0, 1023.0].map(|t| (t - self.metal.0) / self.metal.1));
        }
        if self.vulkan.1.abs() > 0.0 {
            out.extend([0.0, 1.0].map(|t| (t - self.vulkan.0) / self.vulkan.1));
        }
        out
    }
}

/// [`Line`] of the term of Metal's `(src, dst, op)` of the color (`alpha` false) or the alpha at an
/// attachment of `pf` for the clamped source `(s, a)`, or of `RGB10A8_2P_XR10`'s multiply where
/// `product` ([`plane_multiply`]). Metal (the module docs): `Fs s + Fd v_d` (`Fs s - Fd v_d` under a
/// subtraction), `v_d = (d - 384) / 510` the destination's value. Vulkan: the function's `X`
/// (`lower::stage_io::extended_unorm_color`), clamped to `[0, 1]` as the device clamps its source,
/// plus (minus) Metal's destination factor clamped to `[0, 1]` as the device clamps a factor (a
/// constant zero or one, or the value a second output or the first output's alpha lane holds)
/// times the destination field's fraction. The multiply: Metal's `s v_d`; Vulkan's `c o + (1 - o)
/// u` over the complement `o = 1 - s` clamped to `[0, 1]` and `c = 384 / 1023` in the alpha lane.
/// `None` for a factor or an operation not modelled.
fn term_line(
    pf: PixelFormat,
    (src, dst, op): (BlendFactor, BlendFactor, BlendOperation),
    alpha: bool,
    (s, a): (f64, f64),
    product: bool,
) -> Option<Line> {
    // The destination field's fraction per code: a code over 1023, or `BGRA10_XR`'s field of the
    // code times 64 over 65535.
    let (m, per_code) = match pf == PixelFormat::BGRA10XR {
        true => (65535.0 / 64.0, 64.0 / 65535.0),
        false => (1023.0, 1.0 / 1023.0),
    };
    let unit = |x: f64| x.clamp(0.0, 1.0);
    if product {
        let o = unit(1.0 - s);
        return Some(Line {
            metal: (384.0 - 384.0 * s, s),
            vulkan: (384.0 / 1023.0 * o, (1.0 - o) * per_code),
        });
    }
    let fs = metal_factor(pf, src, alpha, s, a)?;
    let fd = metal_factor(pf, dst, alpha, s, a)?;
    let (sign, weight) = match op {
        BlendOperation::Add => (1.0, 1.0 - fd),
        BlendOperation::Subtract => (-1.0, 1.0 + fd),
        _ => return None,
    };
    let x = (fs * s * 510.0 + weight * 384.0) / m;
    Some(Line {
        metal: (510.0 * fs * s + 384.0 - sign * 384.0 * fd, sign * fd),
        vulkan: (unit(x), sign * unit(fd) * per_code),
    })
}

/// [`Line`] of a fade by the blend color or its alpha ([`by_constants`]) at an attachment of `pf`:
/// `src` its source factor, for the clamped source `s` and the constant `c`, a color channel as
/// Metal clamps it, to the values of codes 0 and 1022, or the alpha, to `[0, 1]`. Metal: `f s + (1
/// - f) v_d`, `f` the constant or one minus it. Vulkan: the function's plain `X`, the source's
/// code, and the destination's field under the same factors of the constant clamped to `[0, 1]`.
fn fade_line(pf: PixelFormat, src: BlendFactor, s: f64, c: f64) -> Line {
    let (m, per_code) = match pf == PixelFormat::BGRA10XR {
        true => (65535.0 / 64.0, 64.0 / 65535.0),
        false => (1023.0, 1.0 / 1023.0),
    };
    let factor = |c: f64| match src {
        BlendFactor::BlendColor | BlendFactor::BlendAlpha => c,
        _ => 1.0 - c,
    };
    let code = 510.0 * s + 384.0;
    let (metal, vulkan) = (factor(c), factor(c.clamp(0.0, 1.0)));
    Line {
        metal: (metal * code, 1.0 - metal),
        vulkan: (
            vulkan * (code / m).clamp(0.0, 1.0),
            (1.0 - vulkan) * per_code,
        ),
    }
}

/// The destination codes the sweep reads for `line` in `lo..=hi`: both ends, every 64th code
/// between, and the codes within two of each point where Metal's or Vulkan's clamp of the result
/// engages ([`Line::kinks`]), between which both stores are linear in the code but for their
/// rounding.
fn destinations(line: Line, (lo, hi): (u32, u32)) -> Vec<u32> {
    let mut out: Vec<u32> = (lo..=hi).step_by(64).chain([hi]).collect();
    for k in line.kinks() {
        if !(f64::from(lo) - 2.0..=f64::from(hi) + 2.0).contains(&k) {
            continue;
        }
        let k = k.round() as i64;
        out.extend(
            ((k - 2)..=(k + 2))
                .filter_map(|d| u32::try_from(d).ok())
                .filter(|d| (lo..=hi).contains(d)),
        );
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Where one blend's channel lies furthest from Metal's: the codes, the source and alpha, the
/// destination code, and whether in the alpha term. For a fade by the blend color, `alpha` is the
/// constant's channel.
#[derive(Clone, Copy, Debug, Default)]
struct Worst {
    codes: u32,
    source: f64,
    alpha: f64,
    destination: u32,
    alpha_term: bool,
}

/// `ExtendedRangeBlendWindow`'s figure against a model of both blends ([`term_line`]): for every
/// factor pair and operation Metal names that the module covers outside the window
/// ([`window_holds`] false), at the three formats, the most codes the channel Vulkan's blend
/// stores lies from the one Metal's stores, over [`dense_holds`]' grid of sources (201 color
/// values across Metal's clamped range by 21 alphas; an alpha term's channel its alpha) and the
/// destination codes Metal's blend reads as they are (color codes 0 to 1022, `BGRA10_XR`'s alpha
/// codes 384 to 894; a code Metal reads clamped is `ExtendedRangeBlend`'s), read at
/// [`destinations`]. Every blend's figure is printed, worst first; the worst of them is the
/// figure the note states ([`WINDOW_WORST`]), which so bounds every one, and the multiply's lies
/// within the figure its own sentence states ([`MULTIPLY_WORST`]). A fade by the blend color or its
/// alpha, which lies in the window, is read over 41 constants across the range Metal clamps them
/// to, and the worst of a constant inside `[0, 1]` and of one outside it are the figures its
/// sentence states ([`FADE_WORST`]).
#[test]
fn the_window_note_bounds_every_blend_it_covers() {
    let factors: Vec<BlendFactor> = BlendFactor::ALL
        .iter()
        .copied()
        .filter(|f| *f != BlendFactor::Unspecialized)
        .collect();
    let operations: Vec<BlendOperation> = BlendOperation::ALL
        .iter()
        .copied()
        .filter(|o| *o != BlendOperation::Unspecialized)
        .collect();
    let (low, high) = (-384.0 / 510.0, 638.0 / 510.0);
    let mut figures: Vec<(u32, String)> = Vec::new();
    let mut multiply = 0;
    let mut fades = [0; 2];
    for pf in [
        PixelFormat::BGR10XR,
        PixelFormat::BGRA10XR,
        PixelFormat::RGB10A82PXR10,
    ] {
        let before = figures.len();
        for &src in &factors {
            for &dst in &factors {
                for &op in &operations {
                    let b = blend(src, dst, op);
                    if !covered(pf, &b) || (window_holds(pf, &b) && !b.by_constants) {
                        continue;
                    }
                    let what = format!("{pf:?} {src:?} {dst:?} {op:?}");
                    let product = plane_multiply(pf, &b);
                    let steps = match b.by_constants {
                        true => 40u32,
                        false => 20,
                    };
                    let mut terms = vec![(false, 200u32, (0u32, 1022u32))];
                    if pf == PixelFormat::BGRA10XR {
                        // A fade's alpha is a source of its own beside the constant.
                        let sources = match b.by_constants {
                            true => 20,
                            false => 0,
                        };
                        terms.push((true, sources, (384, 894)));
                    }
                    let mut worst = Worst::default();
                    for (alpha, channels, range) in terms {
                        for i in 0..=channels {
                            for j in 0..=steps {
                                let step = f64::from(j) / f64::from(steps);
                                let color = low + (high - low) * f64::from(i) / 200.0;
                                // The source, its alpha or the constant, and the blend's line.
                                let (s, a, line) = if b.by_constants {
                                    let s = match alpha {
                                        true => f64::from(i) / 20.0,
                                        false => color,
                                    };
                                    let of_alpha = matches!(
                                        src,
                                        BlendFactor::BlendAlpha | BlendFactor::OneMinusBlendAlpha
                                    );
                                    let c = match alpha || of_alpha {
                                        true => step,
                                        false => low + (high - low) * step,
                                    };
                                    (s, c, fade_line(pf, src, s, c))
                                } else {
                                    let s = match alpha {
                                        true => step,
                                        false => color,
                                    };
                                    let line =
                                        term_line(pf, (src, dst, op), alpha, (s, step), product)
                                            .unwrap_or_else(|| panic!("{what}: modelled"));
                                    (s, step, line)
                                };
                                for d in destinations(line, range) {
                                    let (metal, vulkan) = line.codes(pf, d);
                                    let codes = (vulkan - metal).abs() as u32;
                                    if b.by_constants {
                                        let outside = !(0.0..=1.0).contains(&a);
                                        let fade: &mut u32 = &mut fades[usize::from(outside)];
                                        *fade = codes.max(*fade);
                                    }
                                    if codes > worst.codes {
                                        worst = Worst {
                                            codes,
                                            source: s,
                                            alpha: a,
                                            destination: d,
                                            alpha_term: alpha,
                                        };
                                    }
                                }
                            }
                        }
                    }
                    if product {
                        multiply = multiply.max(worst.codes);
                    }
                    let weight = match b.by_constants {
                        true => "constant",
                        false => "alpha",
                    };
                    let term = match worst.alpha_term {
                        true => ", the alpha term",
                        false => "",
                    };
                    figures.push((
                        worst.codes,
                        format!(
                            "{what}: {} codes (source {:.4}, {weight} {:.2}, destination code {}{term})",
                            worst.codes, worst.source, worst.alpha, worst.destination
                        ),
                    ));
                }
            }
        }
        assert!(
            figures.len() > before,
            "{pf:?}: no blend outside the window"
        );
    }
    figures.sort_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
    for (_, text) in &figures {
        println!("WINDOW {text}");
    }
    let (most, which) = &figures[0];
    println!(
        "WINDOW worst of {} blends outside the window and fades: {which}",
        figures.len()
    );
    println!("WINDOW multiply worst: {multiply} codes");
    println!(
        "WINDOW fades worst: {} codes, {} by a constant outside 0 to 1",
        fades[0], fades[1]
    );
    assert_eq!(
        *most, WINDOW_WORST,
        "the worst blend outside the window ({which}) against the figure the note states"
    );
    assert!(
        multiply <= MULTIPLY_WORST,
        "the multiply: {multiply} codes, where the note states {MULTIPLY_WORST}"
    );
    assert_eq!(
        fades, FADE_WORST,
        "the fades by a constant inside 0 to 1 and outside it, against the note's figures"
    );
}

/// An `RGB10A8_2P_XR10` attachment of `(src, dst, op)` for the color and the alpha alike.
fn two_plane(src: BlendFactor, dst: BlendFactor, op: BlendOperation) -> ColorAttachmentDescriptor {
    let mut c = ColorAttachmentDescriptor::new(PixelFormat::RGB10A82PXR10);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = src;
    c.destination_rgb_blend_factor = dst;
    c.rgb_blend_operation = op;
    c.source_alpha_blend_factor = src;
    c.destination_alpha_blend_factor = dst;
    c.alpha_blend_operation = op;
    c
}

/// `RGB10A8_2P_XR10`'s color plane blends as `BGR10_XR`'s where its destination factors read the
/// source's alpha (`SRC_ALPHA` from the first output, no second output), one or zero, its alpha
/// bits blended to zeros; under a destination alpha, the source color as a destination factor, the
/// destination color outside the multiply, the blend color and a reverse subtraction it takes no
/// Vulkan blend, the function's own. Its alpha plane blends Metal's alpha equation in red, every
/// operation natively, a color factor of the source or the destination its alpha there; one and
/// zero added is no blend, and a second output's factor is refused in either plane naming
/// `FormatCause::TwoPlaneBlend`.
#[test]
fn two_plane_blends_split_between_the_planes() {
    use crate::error::{Cause, FormatCause};
    use vk::BlendFactor as V;
    use BlendFactor as F;
    use BlendOperation as O;
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    let two_plane_refusal = |e: &Error| {
        matches!(e, Error::Unsupported(u)
            if u.cause == Some(Cause::Format(FormatCause::TwoPlaneBlend)))
    };
    // The color plane.
    for (name, factors, dst) in [
        (
            "source-over",
            [F::One, F::OneMinusSourceAlpha],
            V::ONE_MINUS_SRC_ALPHA,
        ),
        (
            "straight-over",
            [F::SourceAlpha, F::OneMinusSourceAlpha],
            V::ONE_MINUS_SRC_ALPHA,
        ),
        ("destination-in", [F::Zero, F::SourceAlpha], V::SRC_ALPHA),
        ("plus", [F::One, F::One], V::ONE),
    ] {
        let c = two_plane(factors[0], factors[1], O::Add);
        let b = alone(&c, &p)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .unwrap_or_else(|| panic!("{name}: a blend"));
        assert_eq!(
            (
                b.state.src_color,
                b.state.dst_color,
                b.state.src_alpha,
                b.state.dst_alpha
            ),
            (V::ONE, dst, V::ZERO, V::ZERO),
            "{name}"
        );
        assert!(!b.state.reads_second_output(), "{name}");
        assert_eq!(b.lanes, None, "{name}");
    }
    for (name, c) in [
        (
            "destination-over",
            two_plane(F::OneMinusDestinationAlpha, F::One, O::Add),
        ),
        (
            "source-atop",
            two_plane(F::DestinationAlpha, F::OneMinusSourceAlpha, O::Add),
        ),
        ("modulate", two_plane(F::Zero, F::SourceColor, O::Add)),
        (
            "saturated",
            two_plane(F::SourceAlphaSaturated, F::One, O::Add),
        ),
        (
            "multiply-add",
            two_plane(F::DestinationColor, F::One, O::Add),
        ),
        (
            "multiply-subtract",
            two_plane(F::DestinationColor, F::Zero, O::Subtract),
        ),
        ("constant", two_plane(F::BlendColor, F::One, O::Add)),
        ("reverse", two_plane(F::One, F::One, O::ReverseSubtract)),
    ] {
        let made = alone(&c, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(made, None, "{name}: a Vulkan blend");
        let b = ExtendedUnormBlend::of(&c);
        assert!(
            takes_shader_blend(c.pixel_format, &b, &p).is_some(),
            "{name}"
        );
    }
    let second = two_plane(F::One, F::OneMinusSource1Alpha, O::Add);
    let e = alone(&second, &p).expect_err("second");
    assert!(two_plane_refusal(&e), "{e}");
    // The mask uses the color output's alpha lane independently of the alpha equation.
    let mut mask = two_plane(F::DestinationColor, F::Zero, O::Add);
    mask.source_alpha_blend_factor = F::Zero;
    mask.destination_alpha_blend_factor = F::One;
    let b = alone(&mask, &p).expect("multiply").expect("blend");
    assert_eq!(
        (
            b.state.src_color,
            b.state.dst_color,
            b.state.src_alpha,
            b.state.dst_alpha
        ),
        (V::SRC_ALPHA, V::ONE_MINUS_SRC_COLOR, V::ZERO, V::ZERO)
    );
    assert_eq!(b.state.color_op, vk::BlendOp::ADD);
    assert_eq!(b.lanes, None);
    let alpha = plane_blend(&mask, &p).expect("keep alpha").expect("blend");
    assert_eq!((alpha.src_color, alpha.dst_color), (V::ZERO, V::ONE));
    // The alpha plane.
    for (name, c, want) in [
        (
            "source-over",
            two_plane(F::One, F::OneMinusSourceAlpha, O::Add),
            Some((V::ONE, V::ONE_MINUS_SRC_COLOR, vk::BlendOp::ADD)),
        ),
        (
            "destination-over",
            two_plane(F::OneMinusDestinationAlpha, F::One, O::Add),
            Some((V::ONE_MINUS_DST_COLOR, V::ONE, vk::BlendOp::ADD)),
        ),
        (
            "multiply",
            two_plane(F::DestinationColor, F::Zero, O::Add),
            Some((V::DST_COLOR, V::ZERO, vk::BlendOp::ADD)),
        ),
        (
            "constant",
            two_plane(F::BlendAlpha, F::OneMinusBlendColor, O::Subtract),
            Some((
                V::CONSTANT_ALPHA,
                V::ONE_MINUS_CONSTANT_ALPHA,
                vk::BlendOp::SUBTRACT,
            )),
        ),
        (
            "reverse",
            two_plane(F::SourceAlphaSaturated, F::One, O::ReverseSubtract),
            Some((V::ONE, V::ONE, vk::BlendOp::REVERSE_SUBTRACT)),
        ),
        (
            "maximum",
            two_plane(F::One, F::One, O::Max),
            Some((V::ONE, V::ONE, vk::BlendOp::MAX)),
        ),
        ("replace", two_plane(F::One, F::Zero, O::Add), None),
    ] {
        let b = plane_blend(&c, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            b.map(|b| (b.src_color, b.dst_color, b.color_op)),
            want,
            "{name}"
        );
        assert_eq!(
            b.map(|b| (b.src_alpha, b.dst_alpha, b.alpha_op)),
            want,
            "{name}: alpha"
        );
    }
    let e = plane_blend(&two_plane(F::One, F::Source1Alpha, O::Add), &p).expect_err("second");
    assert!(two_plane_refusal(&e), "{e}");
}

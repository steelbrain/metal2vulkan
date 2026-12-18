//! [`window_holds`] and [`notes`] against a dense numeric model of the source term: every factor
//! pair and operation Metal names, at the three formats, so a factor or an operation that is added
//! later is classified here before it reaches a pipeline; and `RGB10A8_2P_XR10`'s two planes'
//! blends ([`extended_blend`], [`plane_blend`]).

use super::*;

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

/// A blend of `(src, dst, op)` for the color and the alpha alike.
fn blend(src: BlendFactor, dst: BlendFactor, op: BlendOperation) -> ExtendedUnormBlend {
    let mut c = ColorAttachmentDescriptor::new(PixelFormat::BGRA10XR);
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
/// `ExtendedRangeBlend` elsewhere, with `ExtendedRangeBlendWindow` where the window does not hold;
/// an uncovered one is a factor or an operation the module refuses.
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
                    let b = blend(src, dst, op);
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
                    let n = notes(pf, &b);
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
        )
    };
    for &src in F::ALL {
        for &dst in F::ALL {
            for &op in O::ALL {
                let mut b = blend(src, dst, op);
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
                assert_eq!(shader_blend(pf, &b), want, "{b:?}");
                assert_eq!(covered(pf, &b), replace, "{b:?}");
                for linear in [
                    PixelFormat::BGR10XR,
                    PixelFormat::BGRA10XR,
                    PixelFormat::RGB10A82PXR10,
                ] {
                    assert_eq!(shader_blend(linear, &b), None, "{linear:?} {b:?}");
                }
            }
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
/// bits blended to zeros; a destination alpha, the source color as a destination factor and a
/// reverse subtraction are refused naming `FormatCause::TwoPlaneBlend`. Its alpha plane blends
/// Metal's alpha equation in red, every operation natively, a color factor of the source or the
/// destination its alpha there; one and zero added is no blend, and a second output's factor is
/// refused naming the same cause.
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
        let b = extended_blend(&c, &p)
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
        ("second", two_plane(F::One, F::OneMinusSource1Alpha, O::Add)),
        ("reverse", two_plane(F::One, F::One, O::ReverseSubtract)),
    ] {
        let e = extended_blend(&c, &p).expect_err(name);
        assert!(two_plane_refusal(&e), "{name}: {e}");
    }
    // The mask uses the color output's alpha lane independently of the alpha equation.
    let mut mask = two_plane(F::DestinationColor, F::Zero, O::Add);
    mask.source_alpha_blend_factor = F::Zero;
    mask.destination_alpha_blend_factor = F::One;
    let b = extended_blend(&mask, &p).expect("multiply").expect("blend");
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

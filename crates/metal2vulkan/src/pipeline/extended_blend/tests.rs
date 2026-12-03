//! [`window_holds`] and [`notes`] against a dense numeric model of the source term: every factor
//! pair and operation Metal names, at both formats, so a factor or an operation that is added later
//! is classified here before it reaches a pipeline.

use super::*;

/// Metal's factor `f` in a term of the color (`alpha` false) or the alpha at an attachment of
/// `pf`, for the clamped source whose channel in the term is `s` and alpha `a`, as Metal's
/// documentation states each factor, with `BGR10_XR`'s destination alpha 1; `None` for a factor
/// that reads the destination's color, `BGRA10_XR`'s destination alpha, the blend color or a
/// second output.
fn metal_factor(pf: PixelFormat, f: BlendFactor, alpha: bool, s: f64, a: f64) -> Option<f64> {
    use BlendFactor as F;
    let wide = pf == PixelFormat::BGRA10XR;
    match f {
        F::Zero => Some(0.0),
        F::One => Some(1.0),
        F::SourceColor => Some(s),
        F::OneMinusSourceColor => Some(1.0 - s),
        F::SourceAlpha => Some(a),
        F::OneMinusSourceAlpha => Some(1.0 - a),
        F::DestinationAlpha if !wide => Some(1.0),
        F::OneMinusDestinationAlpha if !wide => Some(0.0),
        F::SourceAlphaSaturated if !wide && alpha => Some(1.0),
        // `min(a, 1 - Ad)` with the destination alpha 1.
        F::SourceAlphaSaturated if !wide => Some(a.min(0.0)),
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

/// For every factor pair and operation Metal names, at both formats: a covered blend's corner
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
    for pf in [PixelFormat::BGR10XR, PixelFormat::BGRA10XR] {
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

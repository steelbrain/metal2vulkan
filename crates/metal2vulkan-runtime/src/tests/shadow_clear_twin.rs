//! Whether clearing an attachment's shadow with `vkCmdClearColorImage` writes the bytes the
//! attachment's own clear does (`crate::render_encoder`): always for one format; for 8-bit sRGB
//! and UNORM twins, only where every sRGB-encoded channel is at most 0 or at least 1 and, with
//! four channels, alpha is not NaN; never for any other pair.

use crate::render_encoder::shadow_clear_equivalent;
use ash::vk;

fn rgba(v: [f32; 4]) -> vk::ClearColorValue {
    vk::ClearColorValue { float32: v }
}

#[test]
fn same_format_always_equivalent() {
    let mid = rgba([0.25, 0.5, 0.75, 0.5]);
    assert!(shadow_clear_equivalent(
        vk::Format::B8G8R8A8_SRGB,
        vk::Format::B8G8R8A8_SRGB,
        &mid,
    ));
    assert!(shadow_clear_equivalent(
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::R8G8B8A8_UNORM,
        &mid,
    ));
}

#[test]
fn srgb_unorm_twins_accept_endpoints_with_any_valid_linear_alpha() {
    let rgba_pairs = [
        (vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB),
        (vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM),
        (vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB),
        (vk::Format::B8G8R8A8_SRGB, vk::Format::B8G8R8A8_UNORM),
        (
            vk::Format::A8B8G8R8_UNORM_PACK32,
            vk::Format::A8B8G8R8_SRGB_PACK32,
        ),
        (
            vk::Format::A8B8G8R8_SRGB_PACK32,
            vk::Format::A8B8G8R8_UNORM_PACK32,
        ),
    ];
    for (a, b) in rgba_pairs {
        for clear in [
            [0.0, 0.0, 0.0, 0.0],
            [-0.0, 0.0, 0.0, -0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 0.37],
            [-0.5, 1.5, 0.0, 0.5],
            [0.0, 1.0, 0.0, -0.25],
            [1.0, 1.0, 0.0, 1.75],
            [f32::NEG_INFINITY, f32::INFINITY, 0.0, 1.0],
            [0.0, 1.0, 0.0, f32::INFINITY],
            [0.0, 1.0, 0.0, f32::NEG_INFINITY],
        ] {
            assert!(
                shadow_clear_equivalent(a, b, &rgba(clear)),
                "expected equivalent for {}/{} clear={clear:?}",
                a.as_raw(),
                b.as_raw(),
            );
        }
    }

    for (a, b) in [
        (vk::Format::R8G8_UNORM, vk::Format::R8G8_SRGB),
        (vk::Format::R8G8_SRGB, vk::Format::R8G8_UNORM),
    ] {
        for clear in [
            [0.0, 0.0, 0.5, 0.5],
            [1.0, 0.0, 0.25, f32::NAN],
            [-0.0, 1.5, 0.0, 0.0],
        ] {
            assert!(
                shadow_clear_equivalent(a, b, &rgba(clear)),
                "expected R8G8 equivalent for {}/{} clear={clear:?}",
                a.as_raw(),
                b.as_raw(),
            );
        }
    }

    for (a, b) in [
        (vk::Format::R8_UNORM, vk::Format::R8_SRGB),
        (vk::Format::R8_SRGB, vk::Format::R8_UNORM),
    ] {
        for clear in [
            [0.0, 0.5, 0.5, 0.5],
            [1.0, 0.25, 0.75, f32::NAN],
            [-0.25, 0.0, 0.0, 0.0],
        ] {
            assert!(
                shadow_clear_equivalent(a, b, &rgba(clear)),
                "expected R8 equivalent for {}/{} clear={clear:?}",
                a.as_raw(),
                b.as_raw(),
            );
        }
    }
}

#[test]
fn srgb_unorm_twins_reject_intermediate_rgb_and_nan() {
    for clear in [
        [0.5, 0.0, 0.0, 1.0],
        [0.0, 0.003_130_8, 0.0, 1.0],
        [0.0, 0.0, 0.214_041_14, 1.0],
        [f32::NAN, 0.0, 0.0, 1.0],
        [0.0, f32::NAN, 0.0, 1.0],
        [0.0, 0.0, f32::NAN, 1.0],
        [0.0, 0.0, 0.0, f32::NAN],
    ] {
        assert!(!shadow_clear_equivalent(
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::B8G8R8A8_SRGB,
            &rgba(clear),
        ));
        assert!(!shadow_clear_equivalent(
            vk::Format::B8G8R8A8_SRGB,
            vk::Format::B8G8R8A8_UNORM,
            &rgba(clear),
        ));
    }

    for clear in [
        [0.5, 0.0, 0.0, 1.0],
        [0.0, 0.5, 0.0, 1.0],
        [0.0, f32::NAN, 0.0, 1.0],
    ] {
        assert!(!shadow_clear_equivalent(
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8_SRGB,
            &rgba(clear),
        ));
    }
    for clear in [[0.5, 0.0, 0.0, 1.0], [f32::NAN, 0.0, 0.0, 1.0]] {
        assert!(!shadow_clear_equivalent(
            vk::Format::R8_UNORM,
            vk::Format::R8_SRGB,
            &rgba(clear),
        ));
    }
}

#[test]
fn non_twin_formats_rejected() {
    let zero = rgba([0.0, 0.0, 0.0, 0.0]);
    for (a, b) in [
        (vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_SRGB),
        (vk::Format::R8G8_UNORM, vk::Format::R8G8B8A8_SRGB),
        (vk::Format::R8_UNORM, vk::Format::R8G8_SRGB),
        (vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SNORM),
        (vk::Format::B8G8R8A8_SRGB, vk::Format::R32_UINT),
    ] {
        assert!(!shadow_clear_equivalent(a, b, &zero));
    }
}

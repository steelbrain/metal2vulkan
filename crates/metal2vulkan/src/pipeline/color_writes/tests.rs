//! [`HeldColor::rules`]: a rule for each channel the fragment function rounds or blends itself,
//! and none where the device converts or blends what the function writes.

use super::*;
use crate::metal::{BlendFactor, PixelFormat};

/// Attachment 0 of `pf`, blended source-over where `blend` is `Some(true)`, with factors one and
/// zero where `Some(false)`, not blended where `None`.
fn attachment(pf: PixelFormat, blend: Option<bool>) -> ColorAttachmentDescriptor {
    let mut c = ColorAttachmentDescriptor::new(pf);
    if let Some(over) = blend {
        c.blending_enabled = true;
        if over {
            c.source_rgb_blend_factor = BlendFactor::SourceAlpha;
            c.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
            c.source_alpha_blend_factor = BlendFactor::SourceAlpha;
            c.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
        }
    }
    c
}

/// No committed profile's map has an entry for a 32-bit float format, unblended, under factors one
/// and zero or under a source-over blend, which each blends itself, nor for an integer format.
#[test]
fn a_32_bit_float_attachment_the_device_blends_takes_no_rule() {
    let mut devices = 0;
    for (stem, dev) in crate::metal::format::tests::committed_devices() {
        let p = dev.profile();
        for pf in [
            PixelFormat::R32Float,
            PixelFormat::RG32Float,
            PixelFormat::RGBA32Float,
        ] {
            let map = |blend| {
                let colors = [Some(attachment(pf, blend))];
                held_colors(
                    Attachments::written(&colors),
                    (false, false, TextureWriteRoundingMode::TowardZero),
                    p,
                )
            };
            assert!(map(Some(true)).is_empty(), "{stem} {pf:?} source-over");
            assert!(map(None).is_empty(), "{stem} {pf:?} unblended");
            assert!(map(Some(false)).is_empty(), "{stem} {pf:?} one and zero");
        }
        let colors = [Some(attachment(PixelFormat::RGBA32Uint, None))];
        let integer = held_colors(
            Attachments::written(&colors),
            (false, false, TextureWriteRoundingMode::TowardZero),
            p,
        );
        assert!(integer.is_empty(), "{stem} RGBA32Uint");
        devices += 1;
    }
    assert!(devices > 0, "no committed profile");
}

/// A fragment function's map is the same over a sweep of blend states of an `RGBA8Unorm`
/// attachment -- no blend, one and zero, source-over -- on every committed profile: Metal's unorm
/// rule, which the attachment takes where it stores the output as written, writes the device's
/// words (the function rounds no unorm channel), so the map does not name it ([`words`]) and the
/// sweep compiles the function once. Whether the attachment takes Metal's rule still follows its blend
/// ([`takes_metal_rule`]), which link reads for the blend of one and zero.
#[test]
fn a_blend_sweep_of_a_rule_the_device_converts_compiles_under_one_map() {
    let mut converted = 0;
    for (stem, dev) in crate::metal::format::tests::committed_devices() {
        let p = dev.profile();
        let rounding = (false, false, TextureWriteRoundingMode::TowardZero);
        let sweep = |pf| {
            [None, Some(false), Some(true)].map(|blend| {
                let colors = [Some(attachment(pf, blend))];
                (
                    held_colors(Attachments::written(&colors), rounding, p),
                    takes_metal_rule(0, &colors, rounding, p),
                )
            })
        };
        let [unblended, one_zero, over] = sweep(PixelFormat::RGBA8Unorm);
        assert_eq!(unblended.0, over.0, "{stem}: unblended and source-over");
        assert_eq!(one_zero.0, over.0, "{stem}: one and zero and source-over");
        assert!(over.0.is_empty(), "{stem}: a rule");
        converted += 1;
        assert_eq!(
            [unblended.1, one_zero.1, over.1],
            [true, true, false],
            "{stem}: the attachment takes Metal's rule where it stores the output as written"
        );
    }
    assert!(converted > 0, "no committed profile converts on the device");
}

#[test]
fn float_32_bit_attachments_use_shader_blend_without_native_blend_support() {
    use crate::device::{
        Device,
        VkExtension::{ExtRasterizationOrderAttachmentAccess as ERo, ExtShaderTileImage as ETi},
        VkFeature as VF,
    };
    use crate::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
    use crate::pipeline::testing::description;
    use crate::vk::{Format as VkF, FormatFeatureFlags2 as FF};
    use PixelFormat::{R32Float as R32, RG32Float as RG32, RGBA32Float as RGBA32};

    let (ro, ti, fl) = (
        VF::RasterizationOrderColorAttachmentAccess,
        VF::ShaderTileImageColorReadAccess,
        VF::AttachmentFeedbackLoopLayout,
    );
    let mut base = description("lavapipe").unwrap();
    base.extensions.extend([ERo, ETi]);
    let (v1, v2) = (VkF::R32_SFLOAT, VkF::R32G32_SFLOAT);
    let dev = |native: bool, add: &[VF]| {
        let mut d = base.clone();
        for f in [fl, ro, ti] {
            d.features.remove(&f);
        }
        d.features.extend(add.iter().copied());
        let bit = FF::COLOR_ATTACHMENT_BLEND.as_raw();
        for fmt in [v1, v2, VkF::R32G32B32A32_SFLOAT] {
            let f = &mut d.formats.formats.get_mut(&fmt).unwrap().optimal_tiling;
            *f = FF::from_raw((f.as_raw() & !bit) | (bit * u64::from(native)));
        }
        Device::from_queries(d).unwrap()
    };
    let (mali, tile, native) = (dev(false, &[ro]), dev(false, &[ti]), dev(true, &[ro]));
    let (no_ord, fb_loop) = (dev(false, &[]), dev(false, &[ro, fl]));
    let tz = TextureWriteRoundingMode::TowardZero;
    let cw = |c: ColorAttachmentDescriptor, (a2c, a2o): (bool, bool), d: &Device| {
        let held = held_colors(
            Attachments::written(&[Some(c)]),
            (a2c, a2o, tz),
            d.profile(),
        );
        held.get(&0).copied().unwrap_or_default().rules
    };
    let unruled = [None; 4];
    let fb = |source, destination, operation, has_alpha| {
        Some(ChannelWrite::FloatBlend {
            source,
            destination,
            operation,
            has_alpha,
        })
    };
    let att = |pf, mask, sr, dr, op| {
        let mut c = ColorAttachmentDescriptor::new(pf);
        (c.blending_enabled, c.write_mask) = (true, mask);
        (c.source_rgb_blend_factor, c.destination_rgb_blend_factor) = (sr, dr);
        c.rgb_blend_operation = op;
        c
    };
    let (one, sa, omsa) = (F::One, F::SourceAlpha, F::OneMinusSourceAlpha);
    let (u0, u1) = (M::UNSPECIALIZED, M::UNSPECIALIZED | M::RED);
    let rgb = M::RED | M::GREEN | M::BLUE;
    let (ff, ft, tf) = ((false, false), (false, true), (true, false));
    let (r1, r2) = (|x| [x, None, None, None], |x| [x, x, None, None]);
    let r3 = |x| [x, x, x, None];
    let rg = att(RG32, M::ALL, one, omsa, O::Add);
    let (rg_w, rg_d) = (fb(one, omsa, O::Add, false), unruled);
    let (add_w, add_a) = (fb(one, one, O::Add, false), fb(one, one, O::Add, true));
    let mut rgba = att(RGBA32, M::ALL, sa, F::DestinationAlpha, O::ReverseSubtract);
    rgba.source_alpha_blend_factor = F::SourceColor;
    rgba.destination_alpha_blend_factor = F::SourceAlphaSaturated;
    let rgb_w = fb(sa, F::DestinationAlpha, O::ReverseSubtract, true);
    let a_w = fb(sa, one, O::Add, true);
    let (mut rgba_u0, mut rgba_u1, mut rgba_rgb) = (rgba, rgba, rgba);
    (rgba_u0.write_mask, rgba_u1.write_mask, rgba_rgb.write_mask) = (u0, u1, rgb);
    let chk = |c, m, w| assert_eq!(cw(c, m, &mali), w);
    let (rg_fb, g_fb) = (r2(rg_w), [None, rg_w, None, None]);
    let rgba_fb = [rgb_w, rgb_w, rgb_w, a_w];
    chk(rg, ff, rg_fb);
    assert_eq!(cw(rg, ff, &tile), rg_fb);
    chk(rg, tf, rg_fb);
    for d in [&native, &no_ord, &fb_loop] {
        assert_eq!(cw(rg, ff, d), rg_d);
    }
    chk(rg, ft, rg_d);
    chk(att(R32, M::RED, one, one, O::Add), ft, r1(add_w));
    chk(att(RG32, M::ALL, one, one, O::Add), ft, r2(add_w));
    chk(att(RG32, u0, one, omsa, O::Add), ff, rg_fb);
    chk(att(RG32, u1, one, omsa, O::Add), ff, rg_fb);
    let rg_un = att(RG32, M::ALL, F::Unspecialized, omsa, O::Unspecialized);
    chk(rg_un, ff, rg_fb);
    chk(att(RG32, M::GREEN, one, omsa, O::Add), ff, g_fb);
    chk(att(R32, M::ALL, one, omsa, O::Add), ff, r1(rg_w));
    chk(att(R32, M::ALL, one, omsa, O::Add), ft, unruled);
    chk(rgba, ff, rgba_fb);
    assert_eq!(cw(rgba, ff, &native), unruled);
    chk(rgba, tf, unruled);
    chk(rgba, ft, unruled);
    chk(rgba_u0, ff, rgba_fb);
    chk(rgba_u1, ff, rgba_fb);
    chk(rgba_rgb, tf, r3(rgb_w));
    chk(att(RGBA32, M::ALL, one, one, O::Add), ft, unruled);
    chk(att(RGBA32, rgb, one, one, O::Add), ft, r3(add_a));
    chk(att(RG32, M::ALL, F::BlendColor, omsa, O::Add), ff, rg_d);
    let s1c = F::OneMinusSource1Color;
    chk(att(RG32, M::ALL, s1c, omsa, O::Add), ff, rg_d);
    let mut last = [None; 8];
    last[7] = Some(rg);
    let held = held_colors(
        Attachments::written(&last),
        (false, false, tz),
        mali.profile(),
    );
    assert_eq!(held.get(&7).map(|h| h.rules), Some(rg_fb), "the last color");
}

/// The function computes the blend of an `ARGB8Unorm` attachment by the blend color's own channels,
/// which its image has the constants rotated for, where another attachment it writes blends by the
/// blend color or its alpha as the encoder was given it; and an RGBX one's by the blend color
/// wherever it lies, but by a factor of its own second output neither.
#[test]
fn a_blend_by_the_blend_color_gives_way_to_another_order() {
    use crate::metal::{BlendFactor as F, ColorWriteMask};
    let dev = crate::pipeline::testing::profile("lavapipe").expect("profile");
    let by = |pf, factor, mask| {
        let mut c = ColorAttachmentDescriptor::new(pf);
        c.blending_enabled = true;
        (c.source_rgb_blend_factor, c.source_alpha_blend_factor) = (factor, factor);
        c.write_mask = mask;
        Some(c)
    };
    let (all, none) = (ColorWriteMask::ALL, ColorWriteMask::NONE);
    let turned = by(PixelFormat::ARGB8Unorm, F::BlendColor, all);
    let computed = |colors: [Option<ColorAttachmentDescriptor>; 2], written: &[u32]| {
        let attachments = Attachments::of(&colors, written.iter().copied());
        let first = colors[0].as_ref().expect("color 0");
        blends_in_function((0, first), attachments, &dev)
    };
    for (beside, written, wanted) in [
        (None, vec![0], false),
        (
            by(PixelFormat::RGBA8Unorm, F::BlendColor, all),
            vec![0, 1],
            true,
        ),
        (
            by(PixelFormat::RGBA8Unorm, F::BlendAlpha, all),
            vec![0, 1],
            true,
        ),
        (
            by(PixelFormat::ARGB8Unorm, F::BlendAlpha, all),
            vec![0, 1],
            true,
        ),
        (turned, vec![0, 1], false),
        (
            by(PixelFormat::RGBA8Unorm, F::SourceColor, all),
            vec![0, 1],
            false,
        ),
        (
            by(PixelFormat::RGBA8Unorm, F::BlendColor, none),
            vec![0, 1],
            false,
        ),
        (
            by(PixelFormat::RGBA8Unorm, F::BlendColor, all),
            vec![0],
            false,
        ),
    ] {
        let what = format!("{beside:?}, written {written:?}");
        assert_eq!(computed([turned, beside], &written), wanted, "{what}");
    }
    for pf in [PixelFormat::RGBX8Unorm, PixelFormat::RGBX16Float] {
        assert!(computed([by(pf, F::BlendColor, all), None], &[0]), "{pf:?}");
        let own = by(pf, F::Source1Color, all);
        assert!(!computed([own, None], &[0]), "{pf:?} by its own second");
    }
}

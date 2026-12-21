//! [`color_writes`] of the 32-bit float attachments: a blend of factors other than one and zero
//! is the device's arithmetic (`ChannelWrite::Device`, which a pipeline records as
//! `PrecisionNote::DeviceColorConversion`) where the device does not store Metal's color writes,
//! and nothing otherwise.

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

/// Every committed profile's map for the 32-bit float formats: each channel the device's under a
/// source-over blend, and no entry without a blend or under factors one and zero; an integer format takes none either way.
#[test]
fn a_blended_32_bit_float_channel_is_the_devices() {
    let mut device_blends = 0;
    for (stem, dev) in crate::metal::format::tests::committed_devices() {
        let p = dev.profile();
        for (pf, channels) in [
            (PixelFormat::R32Float, 1),
            (PixelFormat::RG32Float, 2),
            (PixelFormat::RGBA32Float, 4),
        ] {
            let map = |blend| {
                let colors = [Some(attachment(pf, blend))];
                color_writes(
                    [0],
                    &colors,
                    (false, false, TextureWriteRoundingMode::TowardZero),
                    p,
                )
            };
            let blended = map(Some(true));
            let mut want = [None; 4];
            for channel in want.iter_mut().take(channels) {
                *channel = Some(ChannelWrite::Device);
            }
            assert_eq!(blended.get(&0), Some(&want), "{stem} {pf:?}");
            device_blends += 1;
            assert!(map(None).is_empty(), "{stem} {pf:?} unblended");
            assert!(map(Some(false)).is_empty(), "{stem} {pf:?} one and zero");
        }
        let colors = [Some(attachment(PixelFormat::RGBA32Uint, None))];
        let integer = color_writes(
            [0],
            &colors,
            (false, false, TextureWriteRoundingMode::TowardZero),
            p,
        );
        assert!(integer.is_empty(), "{stem} RGBA32Uint");
    }
    assert!(
        device_blends > 0,
        "no committed profile blends on the device"
    );
}

/// A fragment function's map is the same over a sweep of blend states of an `RGBA8Unorm`
/// attachment -- no blend, one and zero, source-over -- on every committed profile: Metal's unorm
/// rule, which the attachment takes where it stores the output as written, writes the device's
/// words (the function rounds no unorm channel), so it is named the device's ([`words`]) and the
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
                    color_writes([0], &colors, rounding, p),
                    takes_metal_rule(0, &colors, rounding, p),
                )
            })
        };
        let [unblended, one_zero, over] = sweep(PixelFormat::RGBA8Unorm);
        assert_eq!(unblended.0, over.0, "{stem}: unblended and source-over");
        assert_eq!(one_zero.0, over.0, "{stem}: one and zero and source-over");
        assert_eq!(
            over.0.get(&0),
            Some(&[Some(ChannelWrite::Device); 4]),
            "{stem}"
        );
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
    use crate::vk::{Format as VkF, FormatFeatureFlags2 as FF};
    use PixelFormat::{R32Float as R32, RG32Float as RG32, RGBA32Float as RGBA32};

    let (ro, ti, fl) = (
        VF::RasterizationOrderColorAttachmentAccess,
        VF::ShaderTileImageColorReadAccess,
        VF::AttachmentFeedbackLoopLayout,
    );
    let mut base = crate::pipeline::testing::description("lavapipe").unwrap();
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
        color_writes([0], &[Some(c)], (a2c, a2o, tz), d.profile())[&0]
    };
    let dw = Some(ChannelWrite::Device);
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
    let (rg_w, rg_d) = (fb(one, omsa, O::Add, false), r2(dw));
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
    chk(att(R32, M::ALL, one, omsa, O::Add), ft, r1(dw));
    chk(rgba, ff, rgba_fb);
    assert_eq!(cw(rgba, ff, &native), [dw; 4]);
    chk(rgba, tf, [dw; 4]);
    chk(rgba, ft, [dw; 4]);
    chk(rgba_u0, ff, rgba_fb);
    chk(rgba_u1, ff, rgba_fb);
    chk(rgba_rgb, tf, r3(rgb_w));
    chk(att(RGBA32, M::ALL, one, one, O::Add), ft, [dw; 4]);
    chk(att(RGBA32, rgb, one, one, O::Add), ft, r3(add_a));
    chk(att(RG32, M::ALL, F::BlendColor, omsa, O::Add), ff, rg_d);
    let s1c = F::OneMinusSource1Color;
    chk(att(RG32, M::ALL, s1c, omsa, O::Add), ff, rg_d);
    let mut s4 = [None; 8];
    s4[4] = Some(rg);
    let w4 = color_writes([4], &s4, (false, false, tz), mali.profile())[&4];
    assert_eq!(w4, rg_d);
}

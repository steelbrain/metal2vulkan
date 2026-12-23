//! `alphaToOneEnabled` at color attachment 0, over the formats whose image does not hold Metal's
//! alpha as its own alpha, under a device cfg on every device of the cfg's kind.
//!
//! Metal replaces the alpha a fragment function returns to color 0 by one before the blend reads it
//! and before the store (the conformance suite's `alpha_to_one_formats` records Metal's texels).
//! Vulkan's `alphaToOneEnable` replaces the alpha lane of the function's output after the function
//! has run, so for these formats the function does it itself (`StageIo::opaque_color`).
//!
//! A triangle covers a cleared target with a color of alpha 0.4, at one sample, and at four
//! resolved, for each of `BGRA10_XR`, `BGR10_XR`, `ARGB8Unorm` and `A8Unorm`, and `BGRA8Unorm`,
//! whose image does hold Metal's alpha (on a device with `alphaToOne`: it has no other form):
//!
//! - unblended, and under premultiplied source-over: every texel is the drawn color with an alpha
//!   of one, and the target's own color adds nothing;
//! - under one minus the source's alpha, and the source's alpha: every texel is the target's.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, pass, read, run, state, target, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::{
        ClearColor, PixelFormat, PrimitiveType, StorageMode, StoreAction, TextureDescriptor,
        TextureType, TextureUsage,
    };
    use metal2vulkan::device::VkFeature;
    use metal2vulkan::metal::BlendFactor as F;

    /// The drawn color, and the color the target is cleared to: multiples of 1/255, each a code of
    /// every format here.
    const DRAWN: [f32; 4] = [0.2, 0.4, 0.8, 0.4];
    const CLEARED: [f32; 4] = [0.6, 0.8, 0.4, 0.6];

    /// The bytes a texel of `format` holds of `color`.
    fn stored(format: PixelFormat, [r, g, b, a]: [f32; 4]) -> Vec<u8> {
        let byte = |v: f32| (v * 255.0).round() as u8;
        let code = |v: f32| (v * 510.0).round() as u32 + 384;
        match format {
            PixelFormat::BGRA8Unorm => [b, g, r, a].map(byte).to_vec(),
            PixelFormat::ARGB8Unorm => [a, r, g, b].map(byte).to_vec(),
            PixelFormat::A8Unorm => vec![byte(a)],
            PixelFormat::BGRA10XR => ([b, g, r, a].into_iter())
                .flat_map(|v| ((code(v) as u16) << 6).to_le_bytes())
                .collect(),
            PixelFormat::BGR10XR => (3 << 30 | code(r) << 20 | code(g) << 10 | code(b))
                .to_le_bytes()
                .to_vec(),
            other => panic!("no texel of {other:?}"),
        }
    }

    #[test]
    fn every_device_draws_alpha_to_one_where_the_image_does_not_hold_metal_s_alpha() {
        let Some(library) = examples() else {
            return;
        };
        let opaque = |[r, g, b, _]: [f32; 4]| [r, g, b, 1.0];
        let draws = [
            ("unblended", None, opaque(DRAWN)),
            (
                "source-over",
                Some((F::One, F::OneMinusSourceAlpha)),
                opaque(DRAWN),
            ),
            (
                "the target's own",
                Some((F::OneMinusSourceAlpha, F::SourceAlpha)),
                CLEARED,
            ),
        ];
        each_device(Label::AlphaToOne, |name, _, device| {
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&DRAWN.repeat(3)));
            let queue = device.new_command_queue(1).expect("a queue");
            let feature = (device.core().translator.profile().enabled().features)
                .contains(&VkFeature::AlphaToOne);
            for format in [
                PixelFormat::BGRA8Unorm,
                PixelFormat::ARGB8Unorm,
                PixelFormat::A8Unorm,
                PixelFormat::BGRA10XR,
                PixelFormat::BGR10XR,
            ] {
                if format == PixelFormat::BGRA8Unorm && !feature {
                    println!("{name}: no alphaToOne: BGRA8Unorm is not drawn");
                    continue;
                }
                for (samples, (blend, factors, want)) in
                    [1, 4].into_iter().flat_map(|n| draws.map(|d| (n, d)))
                {
                    let what = format!("{name}: {format:?}, {samples} sample(s), {blend}");
                    let mut d = descriptor(&library, "colored_fragment", format);
                    d.alpha_to_one = true;
                    d.raster_sample_count = samples;
                    if let (Some((source, destination)), Some(c)) =
                        (factors, d.color_attachments[0].as_mut())
                    {
                        c.blending_enabled = true;
                        c.source_rgb_blend_factor = source;
                        c.destination_rgb_blend_factor = destination;
                        c.source_alpha_blend_factor = source;
                        c.destination_alpha_blend_factor = destination;
                    }
                    let state = state(name, &device, &d);
                    let resolved = target(&device, format, TextureUsage::RENDER_TARGET);
                    let mut p = pass(&resolved, None);
                    let c = &mut p.color_attachments[0];
                    let [r, g, b, a] = CLEARED.map(f64::from);
                    c.clear_color = ClearColor::new(r, g, b, a);
                    if samples > 1 {
                        let ty = TextureType::Type2DMultisample;
                        let mut t = TextureDescriptor::new(ty, format, SIDE, SIDE);
                        t.sample_count = samples;
                        t.usage = TextureUsage::RENDER_TARGET;
                        t.storage_mode = StorageMode::Private;
                        let made = device.new_texture_for_views(&t);
                        c.texture = Some(made.unwrap_or_else(|e| panic!("{what}: {e}")));
                        c.store_action = StoreAction::MultisampleResolve;
                        c.resolve_texture = Some(resolved.clone());
                    }
                    let cb = queue.command_buffer().expect("a command buffer");
                    let encoder = cb.render_command_encoder(&p);
                    let mut encoder = encoder.unwrap_or_else(|e| panic!("{what}: {e}"));
                    let ok = |r: Result<(), crate::Error>| {
                        r.unwrap_or_else(|e| panic!("{what}: {e}"));
                    };
                    ok(encoder.set_render_pipeline_state(&state));
                    ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    run(name, &cb);
                    let want = stored(format, want);
                    for (i, texel) in read(&resolved, want.len()).chunks(want.len()).enumerate() {
                        assert_eq!(texel, want, "{what}: texel {i}");
                    }
                }
                println!("{name}: {format:?}: alpha to one, at one and four samples");
            }
        });
    }
}

//! `BGR10_XR` blends whose color's destination factor is the source's color or one minus it, in
//! the form the translator's profile of the device takes by its `dualSrcBlend` alone, under a
//! device cfg on every device of the cfg's kind. A 128 by 64 shared
//! `BGR10_XR` target made with an index, of render target usage, holding random words (every
//! code, and every value of the two top bits), takes one full-screen draw of `rt6_samples`' `half4`
//! fill over 8,192 outputs across and past the codes' range under each of the six blends of
//! `BLENDS` (screen, modulate, and their subtracted and source-alpha forms):
//!
//! - Each device as it is: the runtime's floor requires `dualSrcBlend`, so the state is Vulkan's
//!   blend of the codes reading the source's color from a second output, as before: it reads no
//!   destination (`Metrics::attachment_loop_reads` and `Metrics::attachment_in_place_reads` hold),
//!   and its two top bits are ones. Its codes are printed, not checked: outside
//!   `ExtendedRangeBlendWindow`'s window they lie far from Metal's, as that note states.
//! - Each device as its translator would read it without `dualSrcBlend` (`DeviceOptions::described`,
//!   the Vulkan device the same): the fragment function's blend over its own read of the
//!   destination. Each code stored lies within one of Metal's blend (`metal_word`: each color
//!   channel of the output clamped to the values of codes 0 and 1022, the destination's code
//!   clamped to 1022 and its value rounded to `half`, as Metal's tile holds it, the two blended
//!   exactly, the result rounded to nearest even and clamped to codes 0 to 1023), and the two top
//!   bits are ones, as Metal's store writes them. Each draw reads the destination once: through the
//!   attachment feedback loop on a device with it, else in place.
//! - The same again through each device's view without `dualSrcBlend` and without the
//!   attachment-read extensions (`floor::ATTACHMENT_READ_EXTENSIONS`): a device that orders input
//!   reads within a draw (`Core::raster_order`) reads every destination in place through the
//!   colour's input attachment; one that does not refuses the state, the translator's
//!   `FramebufferFetch`.
//!
//! Each run prints, per blend, how many texels equal the model and how many lie one or more codes
//! from it, before the checks.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, each_device_with};
    use crate::tests::draw::on_device::{library, run, Buffers};
    use crate::tests::labels::Label;
    use crate::{
        ColorAttachmentDescriptor, Device, FunctionDescriptor, HostBytes, IndexClass, Library,
        LoadAction, PixelFormat, PrimitiveType, Region, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, StageSource, StorageMode, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::device::{DeviceDescription, VkFeature};
    use metal2vulkan::metal::format::ExtendedRange;
    use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O};
    use metal2vulkan_devtools::engine_dir;

    /// The target's width and height: one texel an output.
    const W: u32 = 128;
    const H: u32 = 64;

    /// The blends: a name, the color's source factor, its destination factor and its operation.
    const BLENDS: [(&str, F, F, O); 6] = [
        ("screen", F::One, F::OneMinusSourceColor, O::Add),
        ("modulate", F::Zero, F::SourceColor, O::Add),
        (
            "alpha-screen",
            F::SourceAlpha,
            F::OneMinusSourceColor,
            O::Add,
        ),
        ("source-modulate", F::SourceColor, F::SourceColor, O::Add),
        (
            "screen-subtracted",
            F::One,
            F::OneMinusSourceColor,
            O::Subtract,
        ),
        (
            "over-subtracted",
            F::OneMinusSourceAlpha,
            F::SourceColor,
            O::Subtract,
        ),
    ];

    /// A splitmix64 stream.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// A value in `[lo, hi)`.
        fn within(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
        }
    }

    /// The `half` bits nearest the finite `v`, ties to even.
    fn half_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let a = v.abs();
        if a < 6.103_515_6e-5 {
            return sign | (a / 5.960_464_5e-8).round_ties_even() as u16;
        }
        let e = (a.to_bits() >> 23) as i32 - 127;
        let m = a / 2f32.powi(e) - 1.0;
        let q = (m * 1024.0).round_ties_even() as u32;
        let (e, q) = if q == 1024 { (e + 1, 0) } else { (e, q) };
        sign | (((e + 15) as u16) << 10) | q as u16
    }

    /// The value of the finite `half` bits `h`.
    fn half_value(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let e = i32::from((h >> 10) & 0x1f);
        let m = f32::from(h & 0x3ff);
        match e {
            0 => sign * m * 5.960_464_5e-8,
            _ => sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
        }
    }

    /// The fill's 8,192 `half4` outputs, red first: color channels across and past the codes'
    /// range, alpha past `[0, 1]` either side.
    fn outputs() -> Vec<[u16; 4]> {
        let mut rng = Rng(0x5c01_0b1e);
        (0..W * H)
            .map(|_| {
                let c = |rng: &mut Rng| half_bits(rng.within(-1.0, 1.5));
                [c(&mut rng), c(&mut rng), c(&mut rng), {
                    half_bits(rng.within(-0.25, 1.25))
                }]
            })
            .collect()
    }

    /// The target's words before each draw: random, every code and both top bits.
    fn destination() -> Vec<u32> {
        let mut rng = Rng(0xd0_5eed);
        (0..W * H).map(|_| rng.next() as u32).collect()
    }

    /// Metal's factor `f` of a color term for the clamped source channel `s` and alpha `a`, with
    /// `BGR10_XR`'s destination alpha 1.
    fn factor(f: F, s: f64, a: f64) -> f64 {
        match f {
            F::Zero | F::OneMinusDestinationAlpha => 0.0,
            F::One | F::DestinationAlpha => 1.0,
            F::SourceColor => s,
            F::OneMinusSourceColor => 1.0 - s,
            F::SourceAlpha => a,
            F::OneMinusSourceAlpha => 1.0 - a,
            F::SourceAlphaSaturated => a.min(0.0),
            other => panic!("{other:?}: not a factor of these blends"),
        }
    }

    /// The word Metal's blend `(src, dst, op)` stores for the `half` output `o` over the word `d`
    /// (the module docs): blue in bits 0 to 9, green, red, the two top bits ones.
    fn metal_word((src, dst, op): (F, F, O), o: [u16; 4], d: u32) -> u32 {
        let x = ExtendedRange::of_codes(PixelFormat::BGR10XR).expect("XR codes");
        let low = x.read_value(0, false).expect("code 0");
        let high = x.read_value(1022, false).expect("code 1022");
        let a = f64::from(half_value(o[3]).clamp(0.0, 1.0));
        let code = |channel: usize, shift: u32| {
            let s = f64::from(half_value(o[channel]).clamp(low, high));
            let stored = ((d >> shift) & 1023).min(1022);
            let v = f64::from(half_value(half_bits(
                x.read_value(stored, false).expect("a code"),
            )));
            let (fs, fd) = (factor(src, s, a), factor(dst, s, a));
            let blended = match op {
                O::Add => fs * s + fd * v,
                O::Subtract => fs * s - fd * v,
                other => panic!("{other:?}: not an operation of these blends"),
            };
            (blended * 510.0 + 384.0)
                .round_ties_even()
                .clamp(0.0, 1023.0) as u32
        };
        code(2, 0) | code(1, 10) << 10 | code(0, 20) << 20 | 3 << 30
    }

    /// The three codes of `word`, red first.
    fn codes(word: u32) -> [u32; 3] {
        [(word >> 20) & 1023, (word >> 10) & 1023, word & 1023]
    }

    /// The fixture's library; `None` (skipped) without `llvm-as`.
    fn fills() -> Option<Library> {
        library(&engine_dir().join("rt6_samples.ll"))
    }

    /// The pipeline state of `vertex` and `fragment` of `library` into one `BGR10_XR` attachment
    /// under the blend `(src, dst, op)` of the color, and Metal's default alpha blend.
    fn blended(
        device: &Device,
        library: &Library,
        (vertex, fragment): (&str, &str),
        (src, dst, op): (F, F, O),
    ) -> Result<RenderPipelineState, crate::Error> {
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(vertex));
        d.fragment = Some(function(fragment));
        let mut a = ColorAttachmentDescriptor::new(PixelFormat::BGR10XR);
        a.blending_enabled = true;
        a.source_rgb_blend_factor = src;
        a.destination_rgb_blend_factor = dst;
        a.rgb_blend_operation = op;
        d.color_attachments[0] = Some(a);
        let state = device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers)?;
        state.finish_pipeline()?;
        Ok(state)
    }

    /// A shared `BGR10_XR` target of `w` by `h` of render target usage, made with index 1, which
    /// the caller's grant holds.
    fn target(name: &str, device: &Device, (w, h): (u32, u32)) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::BGR10XR, w, h);
        d.storage_mode = StorageMode::Shared;
        d.usage = TextureUsage::RENDER_TARGET;
        (device.new_texture(&d, Some(1))).unwrap_or_else(|e| panic!("{name}: the target: {e}"))
    }

    /// Whether `e` is the translator's refusal of the blend's ordered read: `FramebufferFetch`.
    fn refused_read(e: &crate::Error) -> bool {
        matches!(e, crate::Error::Translation {
            error: metal2vulkan::error::Error::Unsupported(u),
            ..
        } if u.feature == metal2vulkan::error::Feature::FramebufferFetch)
    }

    /// The form of [`blend_all`]'s blends on its device (the module docs).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Form {
        /// Vulkan's blend of the codes, reading the source's color from a second output.
        DualSource,
        /// The fragment function's blend over its own read of the destination.
        Function,
    }

    /// The device's description without `dualSrcBlend`, as the translator is to read it.
    fn without_dual_source(mut d: DeviceDescription) -> DeviceDescription {
        assert!(
            d.features.remove(&VkFeature::DualSrcBlend),
            "the device's dualSrcBlend"
        );
        d
    }

    /// The draws of [`BLENDS`] on `device` in `form` (the module docs), printed, then checked.
    fn blend_all(name: &str, device: &Device, library: &Library, form: Form) {
        let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let core = device.core();
        let ordered = form == Form::DualSource || core.feedback_loop || core.raster_order;
        let target = target(name, device, (W, H));
        let outputs = outputs();
        let words = destination();
        let mut buffers = Buffers::sized(device, 1 << 20);
        let values: Vec<u8> = (outputs.iter())
            .flat_map(|o| o.iter().flat_map(|h| h.to_le_bytes()))
            .collect();
        let values = buffers.of(device, &values);
        let shape = buffers.of(device, &[W.to_le_bytes(), 1u32.to_le_bytes()].concat());
        let queue = device.new_command_queue(1).expect("a queue");
        let region = Region {
            origin: [0; 3],
            size: [W, H, 1],
        };
        let row = u64::from(W) * 4;
        let mut p = RenderPassDescriptor::default();
        p.color_attachments[0].texture = Some(target.clone());
        p.color_attachments[0].load_action = LoadAction::Load;
        let mut failures = Vec::new();
        for (blend, src, dst, op) in BLENDS {
            let what = format!("{name}: {blend}");
            let state = match blended(
                device,
                library,
                ("rt6_fill_vertex", "rt6_fill_rgba16float"),
                (src, dst, op),
            ) {
                Ok(state) => state,
                Err(e) if !ordered && refused_read(&e) => {
                    println!("XRSC {what}: refused, no ordered read of the destination: {e}");
                    continue;
                }
                Err(e) => panic!("{what}: {e}"),
            };
            if !ordered {
                failures.push(format!("{what}: made without an ordered read"));
            }
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            (target.replace_region(region, 0, 0, HostBytes::from(&bytes[..]), row, 0))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&p))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let draw = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_fragment_buffer(Some(&values), 0, 0));
            draw(encoder.set_fragment_buffer(Some(&shape), 0, 1));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = device.counters().metrics();
            let mut got = vec![0u8; (row * u64::from(H)) as usize];
            (target.get_bytes(&mut got, row, row * u64::from(H), region, 0, 0))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let (mut equal, mut one, mut more, mut largest, mut tops) = (0, 0, 0, 0, 0);
            for (word, (&o, &d)) in (got.as_chunks::<4>().0.iter())
                .map(|&b| u32::from_le_bytes(b))
                .zip(outputs.iter().zip(&words))
            {
                let want = metal_word((src, dst, op), o, d);
                if word >> 30 != 3 {
                    tops += 1;
                }
                let off = (codes(word).iter().zip(codes(want)))
                    .map(|(&g, w)| g.abs_diff(w))
                    .max()
                    .unwrap_or(0);
                largest = largest.max(off);
                match off {
                    0 => equal += 1,
                    1 => one += 1,
                    _ => more += 1,
                }
            }
            let reads = (
                after.attachment_loop_reads - before.attachment_loop_reads,
                after.attachment_in_place_reads - before.attachment_in_place_reads,
            );
            println!(
                "XRSC {what}: {equal} texels equal Metal's blend, {one} one code from it, {more} \
                 more (largest {largest} codes); top bits not ones {tops}; reads through the loop \
                 {}, in place {}",
                reads.0, reads.1
            );
            if (form == Form::Function && more > 0) || tops > 0 {
                failures.push(format!(
                    "{what}: {more} texels more than one code from Metal's blend (largest \
                     {largest}), {tops} with other top bits"
                ));
            }
            let want_reads = match (form, core.feedback_loop && !core.tile_image_color_read) {
                (Form::DualSource, _) => (0, 0),
                (Form::Function, true) => (1, 0),
                (Form::Function, false) => (0, 1),
            };
            if reads != want_reads {
                failures.push(format!(
                    "{what}: reads (loop, in place) {reads:?}, where the form reads {want_reads:?}"
                ));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
        println!(
            "{name}: BGR10_XR blends of the source color, feedback loop {}, ordered input {}",
            core.feedback_loop, core.raster_order
        );
    }

    #[test]
    fn every_device_blends_bgr10_xr_by_the_source_color_through_a_second_output() {
        let Some(library) = fills() else {
            return;
        };
        each_device(Label::ExtendedRangeSourceColorBlend, |name, _, device| {
            assert!(
                device.translator().profile().fragment().dual_src_blend,
                "{name}: the floor's dualSrcBlend"
            );
            blend_all(name, &device, &library, Form::DualSource);
        });
    }

    #[test]
    fn bgr10_xr_source_color_blends_without_dual_source_blending_are_the_functions() {
        let Some(library) = fills() else {
            return;
        };
        let options = || crate::DeviceOptions {
            described: Some(without_dual_source),
            ..crate::DeviceOptions::default()
        };
        each_device_with(
            Label::ExtendedRangeSourceColorFunction,
            options,
            |name, _, device| {
                blend_all(name, &device, &library, Form::Function);
            },
        );
    }

    #[test]
    fn bgr10_xr_source_color_blends_read_in_order_without_the_feedback_loop() {
        use crate::floor::ATTACHMENT_READ_EXTENSIONS;
        let Some(library) = fills() else {
            return;
        };
        let options = || crate::DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            described: Some(without_dual_source),
            ..crate::DeviceOptions::default()
        };
        each_device_with(
            Label::ExtendedRangeSourceColorInput,
            options,
            |name, _, device| {
                assert!(!device.core().feedback_loop, "{name}: the loop");
                blend_all(name, &device, &library, Form::Function);
            },
        );
    }
}

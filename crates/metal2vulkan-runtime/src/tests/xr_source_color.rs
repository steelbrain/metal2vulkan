//! `BGR10_XR` blends whose color's destination factor is the source's color or one minus it, in
//! the form the translator's profile of the device takes by its `dualSrcBlend` alone, under a
//! device cfg on every device of the cfg's kind. A 128 by 64 shared
//! `BGR10_XR` target made with an index, of render target usage, holding random words (every
//! code, and every value of the two top bits), takes one full-screen draw of `rt6_samples`' `half4`
//! fill over 8,192 outputs across and past the codes' range under each of the six blends of
//! `BLENDS` (screen, modulate, and their subtracted and source-alpha forms):
//!
//! - Each device that reports `dualSrcBlend`, as it is: the state is Vulkan's blend of the codes
//!   reading the source's color from a second output: it reads no destination
//!   (`Metrics::attachment_loop_reads` and `Metrics::attachment_in_place_reads` hold), and its two
//!   top bits are ones. Its codes are printed, not checked: outside
//!   `ExtendedRangeBlendWindow`'s window they lie far from Metal's, as that note states.
//! - Each device opened as one that does not report `dualSrcBlend` (`DeviceOptions::reported`: the
//!   `VkDevice` is made without the feature): the fragment function's blend over its own read of the
//!   destination. Each code stored lies within one of Metal's blend (`metal_word`: each color
//!   channel of the output clamped to the values of codes 0 and 1022, the destination's code
//!   clamped to 1022 and its value rounded to `half`, as Metal's tile holds it, the two blended
//!   exactly, the result rounded to nearest even and clamped to codes 0 to 1023), and the two top
//!   bits are ones, as Metal's store writes them. Each draw reads the destination once: through the
//!   attachment feedback loop on a device with it, else in place.
//! - The same again on each device opened without `dualSrcBlend` and without the
//!   attachment-read extensions (`floor::ATTACHMENT_READ_EXTENSIONS`): a device that orders input
//!   reads within a draw (`floor::Capabilities::raster_order`) reads every destination in place through the
//!   colour's input attachment; one that does not refuses the state, the translator's
//!   `FramebufferFetch`.
//!
//! Each run prints, per blend, how many texels equal the model and how many lie one or more codes
//! from it, before the checks.
//!
//! `BGR10_XR` also has equations that need decoded values with or without a second
//! output (`DECODED`). The four source-only cases can run without an attachment read.
//!
//! `BGRA10_XR` stores alpha in a fourth field. Without dual-source blending, check the
//! function's separate color and alpha equations over random 16-bit fields, through both
//! forms of attachment read, including a device where neither is available. Test
//! equations that need the decoded destination even on devices with dual-source blending. At
//! four samples the function reads and blends each sample of its own (`bgra_samples`).
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, each_device_with};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, run, without_dual_source, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::{
        ClearColor, ColorAttachmentDescriptor, Device, FunctionDescriptor, HostBytes, IndexClass,
        Library, LoadAction, PixelFormat, PrimitiveType, Region, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, StageSource, StorageMode, StoreAction,
        Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::format::ExtendedRange;
    use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
    use metal2vulkan_devtools::engine_dir;

    /// The target's width and height: one texel an output.
    const W: u32 = 128;
    const H: u32 = 64;

    /// The blends: a name, the color's source factor, its destination factor and its operation.
    type Blend = (&'static str, F, F, O);
    const BLENDS: [Blend; 6] = [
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

    /// A destination colour factor, a saturated alpha factor or a reverse subtraction.
    const DECODED: [Blend; 10] = {
        use F::{
            DestinationColor as D, One, OneMinusDestinationColor as Inverse, SourceAlpha,
            SourceAlphaSaturated as Sat, SourceColor, Zero,
        };
        use O::{Add, ReverseSubtract as Rev, Subtract};
        [
            ("multiply", D, Zero, Add),
            ("screen-source", Inverse, One, Add),
            ("dst-factor", One, D, Add),
            ("dst-inverse", SourceAlpha, Inverse, Add),
            ("minus", D, One, Subtract),
            ("minus-dst", Inverse, D, Subtract),
            ("reverse", One, One, Rev),
            ("reverse-dst", SourceAlpha, Inverse, Rev),
            ("dest-source", D, SourceColor, Add),
            ("saturate", Sat, D, Add),
        ]
    };

    /// On this target destination alpha is one and saturated source alpha is zero.
    const SOURCE_ONLY: [Blend; 4] = {
        use F::{
            One, OneMinusDestinationAlpha, OneMinusSourceAlpha, OneMinusSourceColor,
            SourceAlphaSaturated as Sat, Zero,
        };
        use O::{ReverseSubtract as Rev, Subtract};
        [
            ("reverse-source", One, Zero, Rev),
            (
                "reverse-opaque",
                OneMinusSourceAlpha,
                OneMinusDestinationAlpha,
                Rev,
            ),
            ("saturate-dst", One, Sat, Subtract),
            ("sat-quiet", OneMinusSourceColor, Sat, Rev),
        ]
    };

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
    fn factor(f: F, s: f64, a: f64, d: f64) -> f64 {
        match f {
            F::Zero | F::OneMinusDestinationAlpha => 0.0,
            F::One | F::DestinationAlpha => 1.0,
            F::SourceColor => s,
            F::DestinationColor => d,
            F::OneMinusDestinationColor => 1.0 - d,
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
            let (fs, fd) = (factor(src, s, a, v), factor(dst, s, a, v));
            let blended = match op {
                O::Add => fs * s + fd * v,
                O::Subtract => fs * s - fd * v,
                O::ReverseSubtract => fd * v - fs * s,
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

    /// The pipeline state of `vertex` and `fragment` of `library` into one blended attachment.
    fn blended(
        device: &Device,
        library: &Library,
        (vertex, fragment): (&str, &str),
        attachment: ColorAttachmentDescriptor,
    ) -> Result<RenderPipelineState, crate::Error> {
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(vertex));
        d.fragment = Some(function(fragment));
        d.color_attachments[0] = Some(attachment);
        let state = device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers)?;
        state.finish_pipeline()?;
        Ok(state)
    }

    /// A shared XR target of `w` by `h` of render target usage, made with index 1, which
    /// the caller's grant holds.
    fn target(name: &str, device: &Device, format: PixelFormat, (w, h): (u32, u32)) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, w, h);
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
        /// The fragment function computes the result from the source alone.
        Source,
    }

    /// Whether `device` was made with `dualSrcBlend`, as its translator's profile states.
    fn dual_source(device: &Device) -> bool {
        device.translator().profile().fragment().dual_src_blend
    }

    /// Draw each blend and check its codes and reads against the expected form.
    fn blend_all(
        name: &str,
        device: &Device,
        library: &Library,
        blends: impl IntoIterator<Item = (Blend, Form)>,
    ) {
        let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let core = device.core();
        let target = target(name, device, PixelFormat::BGR10XR, (W, H));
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
        for ((blend, src, dst, op), form) in blends {
            let ordered = form != Form::Function
                || core.capabilities.feedback_loop
                || core.capabilities.raster_order;
            let what = format!("{name}: {blend}");
            let mut a = ColorAttachmentDescriptor::new(PixelFormat::BGR10XR);
            a.blending_enabled = true;
            a.source_rgb_blend_factor = src;
            a.destination_rgb_blend_factor = dst;
            a.rgb_blend_operation = op;
            let state = match blended(
                device,
                library,
                ("rt6_fill_vertex", "rt6_fill_rgba16float"),
                a,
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
            if (form != Form::DualSource && more > 0) || tops > 0 {
                failures.push(format!(
                    "{what}: {more} texels more than one code from Metal's blend (largest \
                     {largest}), {tops} with other top bits"
                ));
            }
            let want_reads = match (
                form,
                core.capabilities.feedback_loop && !core.capabilities.tile_image_color_read,
            ) {
                (Form::DualSource | Form::Source, _) => (0, 0),
                (Form::Function, true) => (1, 0),
                (Form::Function, false) => (0, 1),
            };
            assert_eq!(
                after.attachment_read_copies, before.attachment_read_copies,
                "{what}: a copy"
            );
            if reads != want_reads {
                failures.push(format!(
                    "{what}: reads (loop, in place) {reads:?}, where the form reads {want_reads:?}"
                ));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
        println!(
            "{name}: BGR10_XR blends, feedback loop {}, ordered input {}",
            core.capabilities.feedback_loop, core.capabilities.raster_order
        );
    }

    #[test]
    fn every_device_blends_bgr10_xr_by_the_source_color_through_a_second_output() {
        let Some(library) = fills() else {
            return;
        };
        each_device(Label::ExtendedRangeSourceColorBlend, |name, _, device| {
            let form = match dual_source(&device) {
                true => Form::DualSource,
                false => Form::Function,
            };
            blend_all(name, &device, &library, BLENDS.map(|b| (b, form)));
        });
    }

    #[test]
    fn bgr10_xr_source_color_blends_without_dual_source_blending_are_the_functions() {
        let Some(library) = fills() else {
            return;
        };
        let options = || crate::DeviceOptions {
            reported: Some(without_dual_source),
            ..crate::DeviceOptions::default()
        };
        each_device_with(
            Label::ExtendedRangeSourceColorFunction,
            options,
            |name, _, device| {
                assert!(!dual_source(&device), "{name}: dualSrcBlend");
                blend_all(name, &device, &library, BLENDS.map(|b| (b, Form::Function)));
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
            reported: Some(without_dual_source),
            ..crate::DeviceOptions::default()
        };
        each_device_with(
            Label::ExtendedRangeSourceColorInput,
            options,
            |name, _, device| {
                assert!(
                    !device.core().capabilities.feedback_loop,
                    "{name}: the loop"
                );
                assert!(!dual_source(&device), "{name}: dualSrcBlend");
                blend_all(name, &device, &library, BLENDS.map(|b| (b, Form::Function)));
            },
        );
    }

    #[test]
    fn bgr10_xr_blends_with_destination_color_and_reverse_subtraction() {
        use crate::tests::command::on_device::{each_device_and_without, Without};
        let Some(library) = fills() else {
            return;
        };
        each_device_and_without(
            Label::ExtendedRangeBgrDestination,
            Without::FeedbackLoop,
            |name, _, device| {
                let blends = DECODED
                    .into_iter()
                    .map(|b| (b, Form::Function))
                    .chain(SOURCE_ONLY.map(|b| (b, Form::Source)));
                blend_all(name, &device, &library, blends);
            },
        );
    }

    type Equation = (F, F, O);
    /// Name, color and alpha equations, write mask and whether the draw reads the target.
    type Case = (&'static str, Equation, Equation, M, bool);

    /// Blends Vulkan reads from a second output, in the color term, the alpha term or both.
    const OVER: Equation = (F::One, F::OneMinusSourceAlpha, O::Add);
    const REPLACE: Equation = (F::One, F::Zero, O::Add);
    const SECOND: &[Case] = {
        use F::{
            One, OneMinusSourceAlpha as Inv, OneMinusSourceColor as Screen, SourceAlpha as A,
            SourceColor as C, Zero,
        };
        use O::{Add, Max, Min, Subtract};
        let straight = (A, Inv, Add);
        &[
            ("over", OVER, OVER, M::ALL, true),
            ("straight", straight, OVER, M::ALL, true),
            ("straight-both", straight, straight, M::ALL, true),
            ("modulate", (Zero, C, Add), (Zero, C, Add), M::ALL, true),
            (
                "screen",
                (One, Screen, Add),
                (One, Screen, Add),
                M::ALL,
                true,
            ),
            ("alpha-only", REPLACE, (C, Screen, Subtract), M::ALL, true),
            ("rgb-only", (Inv, C, Subtract), REPLACE, M::ALL, true),
            (
                "min-alpha",
                (Screen, A, Add),
                (One, Zero, Min),
                M::ALL,
                true,
            ),
            ("max-rgb", (One, Zero, Max), (One, A, Add), M::ALL, true),
            ("alpha-mask", OVER, OVER, M::ALPHA, true),
            ("red-mask", OVER, OVER, M::RED, true),
            ("no-mask", OVER, OVER, M::NONE, false),
        ]
    };

    /// Blends the UNORM codes cannot express even with a second output.
    const DESTINATION: &[Case] = {
        use F::{
            DestinationAlpha as Da, DestinationColor as D, One, OneMinusDestinationAlpha as Inv,
            SourceAlphaSaturated as Sat, Zero,
        };
        use O::{Add, ReverseSubtract as Rev};
        &[
            ("dest-over", (Inv, One, Add), (Inv, One, Add), M::ALL, true),
            ("src-in", (Da, Zero, Add), (Da, Zero, Add), M::ALL, true),
            ("saturate", (Sat, One, Add), (Sat, Zero, Add), M::ALL, true),
            ("reverse", (One, D, Rev), (One, D, Rev), M::ALL, true),
            ("dst-color", (D, Zero, Add), (D, Zero, Add), M::ALL, true),
            ("dst-alpha", OVER, (One, Da, Add), M::ALL, true),
            ("reverse-source", (One, Zero, Rev), REPLACE, M::ALL, false),
        ]
    };

    /// A BGRA field's ten-bit code after blending, channel `j` in Metal order.
    /// On load the high ten bits are clamped and their value rounded to half.
    fn bgra_code(
        j: usize,
        output: [u16; 4],
        field: u16,
        alpha: u16,
        (src, dst, op): Equation,
    ) -> u16 {
        let (lo, hi) = if j == 3 { (384, 894) } else { (0, 1022) };
        let value = |code| (f64::from(code) - 384.0) / 510.0;
        let s = f64::from(half_value(output[j])).clamp(value(lo), value(hi));
        let a = f64::from(half_value(output[3])).clamp(0.0, 1.0);
        let loaded = |c| f64::from(half_value(half_bits(value(c) as f32)));
        let d = loaded((field >> 6).clamp(lo, hi));
        let da = loaded((alpha >> 6).clamp(384, 894));
        let weight = |f| match f {
            F::DestinationAlpha => da,
            F::OneMinusDestinationAlpha => 1.0 - da,
            F::SourceAlphaSaturated if j == 3 => 1.0,
            F::SourceAlphaSaturated => a.min(1.0 - da),
            _ => factor(f, s, a, d),
        };
        let v = match op {
            O::Add => s * weight(src) + d * weight(dst),
            O::Subtract => s * weight(src) - d * weight(dst),
            O::ReverseSubtract => d * weight(dst) - s * weight(src),
            O::Min => s.min(d),
            O::Max => s.max(d),
            _ => panic!("unexpected blend {op:?}"),
        };
        let last = if j == 3 { 894.0 } else { 1023.0 };
        (v * 510.0 + 384.0)
            .round_ties_even()
            .clamp(f64::from(lo), last) as u16
    }

    /// With a partial mask start from encodings a store can produce. A Metal
    /// tile can discard padding and clamp the loaded alpha even on a masked lane.
    /// With a full mask, any 16-bit pattern may be the destination.
    fn initial_fields(mask: M) -> Vec<u8> {
        let mut rng = Rng(0xd0_5eed);
        let mut out = Vec::with_capacity((W * H * 8) as usize);
        for _ in 0..W * H {
            let texel = rng.next();
            for i in 0..4 {
                let field = (texel >> (16 * i)) as u16;
                let stored = if mask == M::ALL {
                    field
                } else if i == 3 {
                    (field >> 6).clamp(384, 894) << 6
                } else {
                    (field >> 6).min(1022) << 6
                };
                out.extend(stored.to_le_bytes());
            }
        }
        out
    }

    /// Check every field in the image's order, including all six padding bits.
    fn bgra_blends(
        name: &str,
        device: &Device,
        library: &Library,
        cases: impl IntoIterator<Item = &'static Case>,
    ) {
        let core = device.core();
        let can_read = core.capabilities.feedback_loop || core.capabilities.raster_order;
        let format = PixelFormat::BGRA10XR;
        let _grant = device
            .grant_indices(IndexClass::Texture, 1, 1)
            .expect("texture grant");
        let target = target(name, device, format, (W, H));
        let outputs = outputs();
        let mut buffers = Buffers::sized(device, 1 << 20);
        let values: Vec<u8> = outputs
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let values = buffers.of(device, &values);
        let shape = buffers.of(device, &[W.to_le_bytes(), 1u32.to_le_bytes()].concat());
        let queue = device.new_command_queue(1).expect("queue");
        let region = Region {
            origin: [0; 3],
            size: [W, H, 1],
        };
        let row = u64::from(W) * 8;
        let mut pass = RenderPassDescriptor::default();
        pass.color_attachments[0].texture = Some(target.clone());
        pass.color_attachments[0].load_action = LoadAction::Load;
        for &(blend, rgb, alpha, mask, read) in cases {
            let mut c = ColorAttachmentDescriptor::new(format);
            c.blending_enabled = true;
            c.write_mask = mask;
            (
                c.source_rgb_blend_factor,
                c.destination_rgb_blend_factor,
                c.rgb_blend_operation,
            ) = rgb;
            (
                c.source_alpha_blend_factor,
                c.destination_alpha_blend_factor,
                c.alpha_blend_operation,
            ) = alpha;
            let functions = ("rt6_fill_vertex", "rt6_fill_rgba16float");
            let state = match blended(device, library, functions, c) {
                Err(e) if read && !can_read && refused_read(&e) => {
                    println!("{name}: BGRA10_XR {blend}: no ordered input or feedback loop");
                    continue;
                }
                Err(e) => panic!("{name}: {blend}: {e}"),
                Ok(state) => state,
            };
            assert!(
                !read || can_read,
                "{name}: {blend} made without a destination read"
            );
            let bytes = initial_fields(mask);
            target
                .replace_region(region, 0, 0, HostBytes::from(&bytes[..]), row, 0)
                .expect("initial fields");
            let before = device.counters().metrics();
            let cb = queue.command_buffer().expect("a command buffer");
            let mut e = cb.render_command_encoder(&pass).expect("a pass");
            e.set_render_pipeline_state(&state).expect("pipeline");
            e.set_fragment_buffer(Some(&values), 0, 0).expect("values");
            e.set_fragment_buffer(Some(&shape), 0, 1).expect("shape");
            e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                .expect("a draw");
            e.end_encoding();
            run(name, &cb);
            let after = device.counters().metrics();
            let reads = (
                after.attachment_loop_reads - before.attachment_loop_reads,
                after.attachment_in_place_reads - before.attachment_in_place_reads,
                after.attachment_read_copies - before.attachment_read_copies,
            );
            let looped =
                core.capabilities.feedback_loop && !core.capabilities.tile_image_color_read;
            assert_eq!(
                reads,
                if !read {
                    (0, 0, 0)
                } else if looped {
                    (1, 0, 0)
                } else {
                    (0, 1, 0)
                },
                "{name}: {blend}"
            );
            let mut got = vec![0u8; bytes.len()];
            target
                .get_bytes(&mut got, row, 0, region, 0, 0)
                .expect("the fields");
            let mut largest = 0;
            for (i, (&pixel, &old)) in got
                .as_chunks::<8>()
                .0
                .iter()
                .zip(bytes.as_chunks::<8>().0)
                .enumerate()
            {
                let field = |v: [u8; 8], k: usize| u16::from_le_bytes([v[2 * k], v[2 * k + 1]]);
                for (k, channel) in [M::BLUE, M::GREEN, M::RED, M::ALPHA]
                    .into_iter()
                    .enumerate()
                {
                    let actual = field(pixel, k);
                    let initial = field(old, k);
                    if !mask.contains(channel) {
                        assert_eq!(actual, initial, "{name}: {blend}: masked {i} {channel:?}");
                        continue;
                    }
                    let j = [2, 1, 0, 3][k];
                    let want = bgra_code(
                        j,
                        outputs[i],
                        initial,
                        field(old, 3),
                        if j == 3 { alpha } else { rgb },
                    );
                    assert_eq!(actual & 63, 0, "{name}: {blend}: padding at {i}");
                    largest = largest.max((actual >> 6).abs_diff(want));
                }
            }
            println!(
                "{name}: BGRA10_XR {blend}: reads {reads:?}, largest difference {largest} codes"
            );
            assert!(largest <= 1, "{name}: {blend}: {largest} codes");
        }
    }

    #[test]
    fn bgra10_xr_blends_both_terms_without_dual_source_blending() {
        let Some(library) = fills() else {
            return;
        };
        let options = || crate::DeviceOptions {
            reported: Some(without_dual_source),
            ..Default::default()
        };
        each_device_with(Label::ExtendedRangeBgraBlend, options, |name, _, device| {
            assert!(!dual_source(&device));
            bgra_blends(name, &device, &library, SECOND.iter().chain(DESTINATION));
        });
    }

    #[test]
    fn bgra10_xr_blends_both_terms_without_the_feedback_loop() {
        let Some(library) = fills() else {
            return;
        };
        let options = || crate::DeviceOptions {
            without: crate::floor::ATTACHMENT_READ_EXTENSIONS,
            reported: Some(without_dual_source),
            ..Default::default()
        };
        each_device_with(Label::ExtendedRangeBgraInput, options, |name, _, device| {
            assert!(!device.core().capabilities.feedback_loop);
            assert!(!dual_source(&device));
            bgra_blends(name, &device, &library, SECOND.iter().chain(DESTINATION));
        });
    }

    #[test]
    fn bgra10_xr_blends_with_destination_factors() {
        let Some(library) = fills() else {
            return;
        };
        each_device(Label::ExtendedRangeBgraDestination, |name, _, device| {
            bgra_blends(name, &device, &library, DESTINATION);
        });
    }

    /// The codes, in the image's order, of `v` (red, green, blue, alpha).
    fn image_codes([r, g, b, a]: [f64; 4]) -> [f64; 4] {
        [b, g, r, a].map(|v| v * 510.0 + 384.0)
    }

    /// Four samples a pixel, resolved. A first draw replaces the clear left of the centre of the
    /// third column of pixels, so that column holds the draw in two of its samples (Vulkan's
    /// standard positions) and the clear in the other two. A second draw over the whole target adds
    /// its color times one minus the destination's alpha, which the function computes. Each sample
    /// blends over its own destination: the third column resolves to the mean of the two results,
    /// where one read a pixel would store either result alone.
    fn bgra_samples(name: &str, device: &Device, library: &Library) {
        const EDGE: u32 = 2;
        let core = device.core();
        let can_read = core.capabilities.feedback_loop || core.capabilities.raster_order;
        let format = PixelFormat::BGRA10XR;
        let (clear, first, second) = (
            [0.6, 0.2, 0.4, 0.8],
            [0.2, 0.4, 0.8, 0.4],
            [0.4, 0.8, -0.2, 0.2],
        );
        let over =
            |d: [f64; 4]| -> [f64; 4] { std::array::from_fn(|i| second[i] * (1.0 - d[3]) + d[i]) };
        let mut d = descriptor(library, "colored_fragment", format);
        d.raster_sample_count = 4;
        let replace = device
            .new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let c = d.color_attachments[0].as_mut().expect("a color");
        c.blending_enabled = true;
        c.source_rgb_blend_factor = F::OneMinusDestinationAlpha;
        c.source_alpha_blend_factor = F::OneMinusDestinationAlpha;
        c.destination_rgb_blend_factor = F::One;
        c.destination_alpha_blend_factor = F::One;
        let state = device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers);
        let under = match state {
            Err(e) if !can_read && refused_read(&e) => {
                println!("{name}: BGRA10_XR at four samples: no ordered input or feedback loop");
                return;
            }
            made => made.unwrap_or_else(|e| panic!("{name}: {e}")),
        };
        let _grant = device
            .grant_indices(IndexClass::Texture, 1, 2)
            .expect("texture grant");
        let mut t = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
        t.sample_count = 4;
        t.usage = TextureUsage::RENDER_TARGET;
        t.storage_mode = StorageMode::Private;
        let samples = (device.new_texture(&t, Some(2)))
            .unwrap_or_else(|e| panic!("{name}: four samples: {e}"));
        let resolved = target(name, device, format, (SIDE, SIDE));
        let mut buffers = Buffers::new(device);
        let edge = (EDGE as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0;
        let left = [-1.0, -1.0, edge, -1.0, -1.0, 1.0, edge, 1.0];
        let left = buffers.of(device, &floats(&left));
        let whole = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        let whole = buffers.of(device, &floats(&whole));
        let color = |v: [f64; 4]| floats(&v.map(|v| v as f32).repeat(4));
        let (one, two) = (
            buffers.of(device, &color(first)),
            buffers.of(device, &color(second)),
        );
        let mut p = pass(&samples, None);
        let a = &mut p.color_attachments[0];
        let [r, g, b, alpha] = clear;
        a.clear_color = ClearColor::new(r, g, b, alpha);
        a.store_action = StoreAction::MultisampleResolve;
        a.resolve_texture = Some(resolved.clone());
        let queue = device.new_command_queue(1).expect("queue");
        let cb = queue.command_buffer().expect("a command buffer");
        let mut e = cb.render_command_encoder(&p).expect("a pass");
        for (state, positions, colors) in [(&replace, &left, &one), (&under, &whole, &two)] {
            e.set_render_pipeline_state(state).expect("pipeline");
            (e.set_vertex_buffer(Some(positions), 0, 0)).expect("positions");
            e.set_vertex_buffer(Some(colors), 0, 1).expect("colors");
            e.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, 0)
                .expect("a draw");
        }
        e.end_encoding();
        run(name, &cb);
        let (drawn, cleared) = (image_codes(over(first)), image_codes(over(clear)));
        let mean = std::array::from_fn(|i| (drawn[i] + cleared[i]) / 2.0);
        for (i, texel) in read(&resolved, 8).as_chunks::<8>().0.iter().enumerate() {
            let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
            let want = match x.cmp(&EDGE) {
                std::cmp::Ordering::Less => drawn,
                std::cmp::Ordering::Equal => mean,
                std::cmp::Ordering::Greater => cleared,
            };
            for (k, want) in want.into_iter().enumerate() {
                let field = u16::from_le_bytes([texel[2 * k], texel[2 * k + 1]]);
                let got = f64::from(field) / 64.0;
                assert!(
                    (got - want).abs() <= 1.5,
                    "{name}: ({x}, {y}) channel {k}: code {got}, expected {want}"
                );
            }
        }
        println!("{name}: BGRA10_XR at four samples: each sample blends over its own");
    }

    #[test]
    fn bgra10_xr_blends_each_sample_over_its_own() {
        let Some(library) = examples() else {
            return;
        };
        each_device(Label::ExtendedRangeBgraSamples, |name, _, device| {
            bgra_samples(name, &device, &library);
        });
    }

    #[test]
    fn bgra10_xr_blends_each_sample_without_the_feedback_loop() {
        let Some(library) = examples() else {
            return;
        };
        let options = || crate::DeviceOptions {
            without: crate::floor::ATTACHMENT_READ_EXTENSIONS,
            ..Default::default()
        };
        each_device_with(
            Label::ExtendedRangeBgraSamplesInput,
            options,
            |name, _, device| {
                assert!(!device.core().capabilities.feedback_loop);
                bgra_samples(name, &device, &library);
            },
        );
    }
}

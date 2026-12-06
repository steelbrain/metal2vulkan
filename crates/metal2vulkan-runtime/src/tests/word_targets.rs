//! Render targets of a format the device samples but does not render, rendered through a view of
//! their word (`metal::format::WordAttachment`, the runtime's image plan), under a device cfg on
//! every device of the cfg's kind, for each format a word can render: `RGB9E5Float`, the packed
//! 16-bit `A1BGR5Unorm`, `ABGR4Unorm`, `BGRA4Unorm`, `B5G6R5Unorm` and `BGR5A1Unorm`, and the 8-bit
//! sRGB `R8Unorm_sRGB` and `RG8Unorm_sRGB`. Each device prints, for each, the form its 8 by 8
//! render target of shader-read usage takes: the word's view (`word` and its format), the
//! format's own attachment (`own`), or the format's gap (`Gap::TextureFormat`), which is the form
//! the device's format query gives (`WordAttachment::of`); and for a word target:
//!
//! - a pass that clears it stores the word of Metal's clear in every texel: a packed format's and
//!   `RGB9E5Float`'s of the colour through `float` (`WordAttachment::output_word`), an 8-bit sRGB
//!   format's of the sRGB transfer's codes (`crate::pass::srgb_code`), whose pass carries
//!   `PrecisionNote::DeviceColorConversion` and whose texture no note;
//! - a draw of `rt6_samples`' `float4` fill, and of its `half4` fill but into `RGB9E5Float` (whose
//!   `half` outputs the conformance cases `shared-exponent-draw-*` compare with Metal's words),
//!   stores each output's word, an 8-bit sRGB format's codes within one of the transfer's;
//! - a kernel's read of each texel through the texture (`fpv_swizzled_reads`' `fpv_swz_read`)
//!   answers the stored word's value in the format's own: each field's code the one whose value
//!   lies nearest, within the device's texel conversion (`DeviceTexelConversion`), `RGB9E5Float`'s
//!   channels exactly;
//! - a draw that reads the target at its own pixel (`examples/runtime_examples`'
//!   `own_pixel_fragment`) plus blue stores the word of that sum, reading it through the
//!   attachment feedback loop or through the image's shadow (`Metrics::attachment_loop_reads`,
//!   `attachment_read_copies`), as the device has the loop or not; each device prints which;
//! - a pipeline that blends into it, or writes some of its channels, is the translator's typed
//!   refusal of the device's lack of the format (`Error::Translation`), and a multisampled texture
//!   of the format is `Gap::TextureFormat`.
//!
//! In a heap of a Private block, a word target in a heap range exactly its heap answer
//! (`Device::heap_texture_size_and_align`, of the image plan the texture is made by, its create
//! flags and format list included), and an `RGBA8Unorm` neighbour in the range after it at the
//! neighbour's alignment, are cleared in one pass, and each keeps its own clear.
//!
//! The 8-bit codes of a clear's sRGB transfer are checked on the host against codes computed
//! apart. `llvm-as` assembles the fixtures; without it the device tests skip visibly.

use crate::pass::{srgb_code, word_clear};
use crate::ClearColor;
use metal2vulkan::metal::format::WordAttachment;
use metal2vulkan::metal::PixelFormat;

/// The 8-bit sRGB code of a clear's channel: the transfer in `f64`, each code's unrounded value
/// beside it (computed apart, in Python's `float`), NaN 0, clamped to `[0, 1]`.
#[test]
fn a_word_clear_s_srgb_codes_are_the_transfer_s() {
    for (x, code) in [
        (0.5, 188),       // 187.516
        (0.2, 124),       // 123.555
        (1.0 / 3.0, 156), // 156.188
        (0.75, 225),      // 224.610
        (0.04, 56),       // 56.334
        (0.9, 243),       // 243.445
        (0.0021, 7),      // 6.919, on the linear segment
        (-0.5, 0),
        (1.5, 255),
        (f32::NAN, 0),
    ] {
        assert_eq!(srgb_code(x), code, "{x}");
    }
}

/// A word clear's value is the word alone, in the first of the integer view's components:
/// `RGB9E5Float`'s of (0.25, 0, 1.125) Metal's probe's `0x84800040`, `A1BGR5Unorm`'s of
/// (1, 0, 1, 0.5) `0xf83e` (alpha's tie at one half to the even code 0), `R8Unorm_sRGB`'s of 0.5
/// the code 188.
#[test]
fn a_word_clear_is_the_word_of_metals_clear() {
    let value = |pf, [r, g, b, a]: [f64; 4]| {
        let word = WordAttachment::layout(pf).expect("a word format");
        // SAFETY: `word_clear` writes the value's `uint32` member.
        unsafe { word_clear(word, ClearColor::new(r, g, b, a)).uint32 }
    };
    let rgb9e5 = value(PixelFormat::RGB9E5Float, [0.25, 0.0, 1.125, 0.0]);
    assert_eq!(rgb9e5, [0x8480_0040, 0, 0, 0]);
    let a1bgr5 = value(PixelFormat::A1BGR5Unorm, [1.0, 0.0, 1.0, 0.5]);
    assert_eq!(a1bgr5, [0xf83e, 0, 0, 0]);
    let r8 = value(PixelFormat::R8UnormSRGB, [0.5, 0.25, 0.75, 1.0]);
    assert_eq!(r8, [188, 0, 0, 0]);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::pass::srgb_code;
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, read, run, state, Buffers, BLUE, SIDE,
    };
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, ClearColor, ColorAttachmentDescriptor, CommandQueue,
        ComputePipelineDescriptor, Device, DispatchType, Error, FunctionDescriptor, Gap, HeapRange,
        IndexClass, Library, LoadAction, MemoryClass, PixelFormat, PrimitiveType,
        RenderPassDescriptor, RenderPipelineDescriptor, StageSource, StorageMode, Texture,
        TextureDescriptor, TextureFormatCause, TexturePlace, TextureType, TextureUsage,
    };
    use metal2vulkan::error::Feature;
    use metal2vulkan::metal::format::{direct_format, WordAttachment};
    use metal2vulkan::metal::{BlendFactor, ColorWriteMask};
    use metal2vulkan::pipeline::PrecisionNote;
    use metal2vulkan_devtools::engine_dir;

    /// The formats a word can render, each with its texel's bytes.
    const FORMATS: [(PixelFormat, usize); 8] = [
        (PixelFormat::RGB9E5Float, 4),
        (PixelFormat::A1BGR5Unorm, 2),
        (PixelFormat::ABGR4Unorm, 2),
        (PixelFormat::BGRA4Unorm, 2),
        (PixelFormat::B5G6R5Unorm, 2),
        (PixelFormat::BGR5A1Unorm, 2),
        (PixelFormat::R8UnormSRGB, 1),
        (PixelFormat::RG8UnormSRGB, 2),
    ];

    /// The usage of the targets: rendered, and read through the texture by kernels and draws.
    const TARGET: TextureUsage = TextureUsage::RENDER_TARGET.union(TextureUsage::SHADER_READ);

    /// The clears: colours across and past each format's range, a NaN among them.
    const CLEARS: [[f64; 4]; 5] = [
        [0.25, 0.5, 0.75, 1.0],
        [1.0 / 3.0, 2.0 / 3.0, 0.1, 0.9],
        [-1.0, 2.0, f64::NAN, 0.5],
        [0.25, 0.0, 1.125, 0.0],
        [2.5, 0.375, -0.75, 0.04],
    ];

    /// The refusals of targets the word's form serves, which a test reports at its end
    /// ([`served`]), so one run prints every format's line.
    static REFUSED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

    /// Records and prints the refusal, of `cause`, of a target of `pf` that `word` serves on
    /// `device`, with the device's answers to the queries its making asks: the own format's
    /// optimal features and the word format's, and the image format query of the own format's
    /// optimal 2D image of the transfer and sampled usages, plain, with mutable format and
    /// extended usage and the two formats listed, and so with the colour attachment usage too.
    fn refused(
        name: &str,
        device: &Device,
        pf: PixelFormat,
        word: WordAttachment,
        cause: TextureFormatCause,
    ) {
        use ash::vk;
        let core = device.core();
        let own: vk::Format = direct_format(pf)
            .expect("a word format's own Vulkan format")
            .into();
        let word_format: vk::Format = word.word_format().into();
        let base = vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED;
        let flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        let formats = [own, word_format];
        let ask = |format: vk::Format,
                   usage: vk::ImageUsageFlags,
                   flags: vk::ImageCreateFlags,
                   listed: bool| {
            let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
            let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(format)
                .ty(vk::ImageType::TYPE_2D)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .flags(flags);
            if listed {
                info = info.push_next(&mut list);
            }
            match core.image_format_properties(&info) {
                Some(p) => format!("yes (samples {:#x})", p.sample_counts.as_raw()),
                None => "no".to_string(),
            }
        };
        let attachment = base | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let line = format!(
            "word targets: {name}: {pf:?}: REFUSED Gap::TextureFormat({cause:?}) though {word:?} serves it; \
             own optimal features {:#x}, word's {:#x}; image query: plain {}, flags and list {}, \
             flags, list and attachment {}, flags and attachment without the list {}; the word \
             format's attachment image {}",
            core.format_features(own).1.as_raw(),
            core.format_features(word_format).1.as_raw(),
            ask(own, base, vk::ImageCreateFlags::empty(), false),
            ask(own, base, flags, true),
            ask(own, attachment, flags, true),
            ask(own, attachment, flags, false),
            ask(word_format, attachment, vk::ImageCreateFlags::empty(), false),
        );
        println!("{line}");
        REFUSED.lock().unwrap_or_else(|e| e.into_inner()).push(line);
    }

    /// Fails `name`'s test where a target the word's form serves was refused ([`refused`]).
    fn served(name: &str) {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        assert!(
            refused.is_empty(),
            "{name}: targets the word's form serves are refused:\n{}",
            refused.join("\n")
        );
    }

    /// A 2D target of `pf`, `SIDE` a side, of `TARGET` usage and Shared storage, at texture index
    /// `index`, as `device` makes it, with the word its attachment views are of, its form
    /// printed. `None` for the format's gap, which only a device that does not sample the format's
    /// own Vulkan format, or does not render it and has no word of it, gives. The form is the
    /// device's format query's (`WordAttachment::of`), and a word view is of the word's format.
    fn target(
        name: &str,
        device: &Device,
        pf: PixelFormat,
        index: u32,
    ) -> Option<(Texture, Option<WordAttachment>)> {
        let profile = device.core().translator.profile();
        let queried = WordAttachment::of(pf, profile);
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
        d.usage = TARGET;
        d.storage_mode = StorageMode::Shared;
        let texture = match device.new_texture(&d, Some(index)) {
            Ok(texture) => texture,
            Err(Error::Unsupported(Gap::TextureFormat {
                pixel_format,
                cause,
            })) if pixel_format == pf => {
                match queried {
                    Some(word) => refused(name, device, pf, word, cause),
                    None => println!("word targets: {name}: {pf:?}: Gap::TextureFormat({cause:?})"),
                }
                return None;
            }
            Err(e) => panic!("{name}: {pf:?}: {e}"),
        };
        let attachment = (texture.attachment(0, 0, None, 1))
            .unwrap_or_else(|e| panic!("{name}: {pf:?}: the attachment: {e}"));
        assert_eq!(
            attachment.word, queried,
            "{name}: {pf:?}: the attachment's word"
        );
        let form = match attachment.word {
            Some(word) => {
                let format: ash::vk::Format = word.word_format().into();
                assert!(
                    attachment.format == format,
                    "{name}: {pf:?}: the view's format {}",
                    attachment.format.as_raw()
                );
                format!("word {:?}", word.word_format())
            }
            None => "own".to_string(),
        };
        println!("word targets: {name}: {pf:?}: {form}");
        Some((texture, attachment.word))
    }

    /// The words of `bytes`, `unit` bytes each, little-endian.
    fn words(bytes: &[u8], unit: usize) -> Vec<u32> {
        (bytes.chunks(unit))
            .map(|w| w.iter().rev().fold(0, |a, &b| a << 8 | u32::from(b)))
            .collect()
    }

    /// The code of `word`'s field `f` in the word `w`.
    fn code(w: u32, f: metal2vulkan::metal::format::WordField) -> u32 {
        (w >> f.shift) & ((1 << f.bits) - 1)
    }

    /// The linear value of the 8-bit sRGB code `c` (the sRGB EOTF), in `f64`.
    fn srgb_value(c: u32) -> f64 {
        let s = f64::from(c) / 255.0;
        match s <= 0.04045 {
            true => s / 12.92,
            false => ((s + 0.055) / 1.055).powf(2.4),
        }
    }

    /// The value of each channel the word `w` of `word` holds in its format, red first, as a
    /// `float`: a field's code over its maximum, an 8-bit sRGB code's linear value,
    /// `RGB9E5Float`'s mantissa under its exponent; a channel the format lacks 0, alpha 1.
    fn decoded(word: WordAttachment, w: u32) -> [f32; 4] {
        let fields = word.fields();
        std::array::from_fn(|c| match (word, fields[c]) {
            (_, None) => f32::from(u8::from(c == 3)),
            (WordAttachment::Rgb9e5, Some(f)) => {
                (f64::from(code(w, f)) * 2f64.powi((w >> 27) as i32 - 24)) as f32
            }
            (WordAttachment::Srgb8 { .. }, Some(f)) => srgb_value(code(w, f)) as f32,
            (_, Some(f)) => code(w, f) as f32 / ((1u32 << f.bits) - 1) as f32,
        })
    }

    /// Whether a read `got` of a texel through the texture answers the word `w` of `word`: each
    /// field's code is the one whose value lies nearest the read, a UNORM field's within 0.18 of
    /// its code, the bound `PrecisionNote::DeviceTexelConversion` records for a device that widens
    /// a 5- or 6-bit channel by replicating its bits (NVIDIA's reads code 1 of 31 as `8 / 255`);
    /// `RGB9E5Float`'s channels its value exactly; a channel the format lacks 0, alpha 1.
    fn reads_as(word: WordAttachment, w: u32, got: [f32; 4]) -> bool {
        let fields = word.fields();
        let want = decoded(word, w);
        (0..4).all(|c| {
            let g = f64::from(got[c]);
            match (word, fields[c]) {
                (WordAttachment::Srgb8 { .. }, Some(f)) => {
                    let nearest = (0..=255u32)
                        .min_by(|&a, &b| {
                            (srgb_value(a) - g)
                                .abs()
                                .total_cmp(&(srgb_value(b) - g).abs())
                        })
                        .expect("a code");
                    nearest == code(w, f)
                }
                (WordAttachment::Rgb9e5, _) | (_, None) => got[c] == want[c],
                (_, Some(f)) => {
                    let max = f64::from((1u32 << f.bits) - 1);
                    (g * max - f64::from(code(w, f))).abs() <= 0.18
                }
            }
        })
    }

    /// Whether the word `w` stored for the output `o` is Metal's: `word`'s word of it, or an 8-bit
    /// sRGB format's codes each within one of the transfer's (the device encodes them).
    fn stores(word: WordAttachment, o: [f32; 4], w: u32) -> bool {
        match word.output_word(o) {
            Some(want) => w == want,
            None => (word.fields().into_iter().zip(o))
                .all(|(f, x)| f.is_none_or(|f| code(w, f).abs_diff(srgb_code(x)) <= 1)),
        }
    }

    /// The draws' outputs, a texel's `float4` each, row by row: texel 0 a NaN, the infinities and
    /// `-0`; elsewhere, for `RGB9E5Float`, values across its exponents and past its largest, and
    /// for any other format multiples of `1/128` across `[-0.25, 1.75)`, `half` values all, one
    /// half (a 1-bit field's tie) among them.
    fn outputs(word: WordAttachment) -> Vec<[f32; 4]> {
        (0..SIDE * SIDE)
            .map(|i| match i {
                0 => [f32::NAN, f32::INFINITY, -0.0, f32::NEG_INFINITY],
                _ => std::array::from_fn(|c| {
                    let k = i * 4 + c as u32;
                    match word {
                        WordAttachment::Rgb9e5 => {
                            let e = (k * 7 % 40) as i32 - 20;
                            (1.0 + (k % 13) as f32 / 13.0) * 2f32.powi(e)
                        }
                        _ => k as f32 / 128.0 - 0.25,
                    }
                }),
            })
            .collect()
    }

    /// The `half` bits of `v`: a NaN, an infinity, a zero or a normal `half` value exactly.
    fn half_bits(v: f32) -> u16 {
        if v.is_nan() {
            return 0x7e00;
        }
        let sign = if v.is_sign_negative() { 0x8000 } else { 0 };
        let b = v.abs().to_bits();
        if v.is_infinite() {
            return sign | 0x7c00;
        }
        if b == 0 {
            return sign;
        }
        let e = (b >> 23) as i32 - 127;
        assert!(
            b & 0x1fff == 0 && (-14..=15).contains(&e),
            "{v} is no normal half"
        );
        sign | (((e + 15) as u16) << 10) | ((b >> 13) & 0x3ff) as u16
    }

    /// A pass over `target` alone, cleared to `clear` where given, else loaded.
    fn pass(target: &Texture, clear: Option<[f64; 4]>) -> RenderPassDescriptor {
        let mut p = RenderPassDescriptor::default();
        let c = &mut p.color_attachments[0];
        c.texture = Some(target.clone());
        match clear {
            Some([r, g, b, a]) => {
                c.load_action = LoadAction::Clear;
                c.clear_color = ClearColor::new(r, g, b, a);
            }
            None => c.load_action = LoadAction::Load,
        }
        p
    }

    /// Each texel's `float4` as a kernel reads it through `texture` (`reads`' `fpv_swz_read`).
    fn kernel_reads(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        reads: &Library,
        texture: &Texture,
    ) -> Vec<[f32; 4]> {
        let function = reads.function("fpv_swz_read").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let kernel = (device
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()])))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let texels = (SIDE * SIDE) as usize;
        let at: Vec<u8> = (0..SIDE)
            .flat_map(|y| (0..SIDE).flat_map(move |x| [x, y]))
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut buffers = Buffers::new(device);
        let at = buffers.of(device, &at);
        let out = buffers.of(device, &vec![0; 16 * texels]);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        let step = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
        step(encoder.set_compute_pipeline_state(&kernel));
        step(encoder.set_texture(Some(texture), 0));
        step(encoder.set_buffer(Some(&out), 0, 0));
        step(encoder.set_buffer(Some(&at), 0, 1));
        step(encoder.dispatch_threads([texels as u32, 1, 1], [SIDE, 1, 1]));
        encoder.end_encoding();
        run(name, &command_buffer);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds a `float4` for each texel, which the completed dispatch wrote.
        let floats =
            unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 4 * texels) };
        floats.as_chunks::<4>().0.to_vec()
    }

    /// Every device renders each format through its word where its format query takes the word,
    /// and a word target stores Metal's words of clears and draws, which a kernel's read through
    /// the texture answers (the module docs).
    #[test]
    fn every_device_renders_word_targets_as_metal_stores_them() {
        let Some(fills) = library(&engine_dir().join("rt6_samples.ll")) else {
            return;
        };
        let Some(reads) = library(&engine_dir().join("fpv_swizzled_reads.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                fills.function(name).expect("the function"),
            ))
        };
        each_device("word targets", |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut words_rendered = 0;
            for (pf, unit) in FORMATS {
                let Some((target, Some(word))) = target(name, &device, pf, 1) else {
                    continue;
                };
                let what = format!("{name}: {pf:?}");
                // The clear's note is its pass's, as for every unorm or sRGB target; the
                // texture carries none of it.
                if matches!(word, WordAttachment::Srgb8 { .. }) {
                    assert_eq!(
                        pass(&target, Some(CLEARS[0])).precision_notes(),
                        [PrecisionNote::DeviceColorConversion],
                        "{what}: the clear's note"
                    );
                    assert_eq!(target.precision_note(), None, "{what}: the texture's note");
                }
                for clear in CLEARS {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let encoder = (command_buffer
                        .render_command_encoder(&pass(&target, Some(clear))))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                    encoder.end_encoding();
                    run(name, &command_buffer);
                    let color = clear.map(|c| c as f32);
                    let want = (word.output_word(color))
                        .unwrap_or_else(|| word.pack(color.map(srgb_code)));
                    let got = words(&read(&target, unit), unit);
                    assert!(
                        got.iter().all(|&w| w == want),
                        "{what}: the clear of {clear:?}: {got:x?}, Metal's {want:#x}"
                    );
                }
                let outputs = outputs(word);
                let mut buffers = Buffers::new(&device);
                let shape = buffers.of(&device, &[SIDE.to_le_bytes(), 1u32.to_le_bytes()].concat());
                let float4s: Vec<f32> = outputs.iter().flatten().copied().collect();
                let mut draws = vec![("rt6_fill_rgba32float", floats(&float4s))];
                // `RGB9E5Float`'s `half` outputs are the conformance cases'.
                if word != WordAttachment::Rgb9e5 {
                    let half4s: Vec<u8> = (outputs.iter().flatten())
                        .flat_map(|&v| half_bits(v).to_le_bytes())
                        .collect();
                    draws.push(("rt6_fill_rgba16float", half4s));
                }
                let mut stored = Vec::new();
                for (fill, values) in draws {
                    let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
                    d.fragment = Some(function(fill));
                    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(pf));
                    let state = state(name, &device, &d);
                    let values = buffers.of(&device, &values);
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&pass(&target, None)))
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let draw = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                    draw(encoder.set_render_pipeline_state(&state));
                    draw(encoder.set_fragment_buffer(Some(&values), 0, 0));
                    draw(encoder.set_fragment_buffer(Some(&shape), 0, 1));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    run(name, &command_buffer);
                    stored = words(&read(&target, unit), unit);
                    for (i, (&o, &w)) in outputs.iter().zip(&stored).enumerate() {
                        assert!(
                            stores(word, o, w),
                            "{what}: {fill}: texel {i} of {o:?}: {w:#x}, Metal's {:x?}",
                            word.output_word(o)
                        );
                    }
                }
                let got = kernel_reads(name, &device, &queue, &reads, &target);
                for (i, (&w, &g)) in stored.iter().zip(&got).enumerate() {
                    assert!(
                        reads_as(word, w, g),
                        "{what}: the read of texel {i}, {w:#x}: {g:?}, its value {:?}",
                        decoded(word, w)
                    );
                }
                words_rendered += 1;
                println!(
                    "word targets: {what}: clears, draws and reads through the texture are \
                     Metal's"
                );
            }
            println!("word targets: {name}: {words_rendered} formats through their words");
        });
        served("word targets");
    }

    /// A draw reads its word target at its own pixel through the attachment feedback loop, or
    /// through the image's shadow on a device without the loop, and stores the word of the read
    /// plus blue (the module docs).
    #[test]
    fn a_draw_reads_its_word_target_through_the_loop_or_its_shadow() {
        let Some(library) = examples() else {
            return;
        };
        const CLEAR: [f64; 4] = [0.25, 0.5, 0.125, 0.5];
        each_device("word target reads", |name, _, device| {
            let looped = device.core().feedback_loop;
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&whole));
            let colors = buffers.of(&device, &floats(&[BLUE; 3].concat()));
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            for (pf, unit) in FORMATS {
                let Some((target, Some(word))) = target(name, &device, pf, 1) else {
                    continue;
                };
                let what = format!("{name}: {pf:?}");
                let reading = state(
                    name,
                    &device,
                    &descriptor(&library, "own_pixel_fragment", pf),
                );
                settled(&device);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer
                    .render_command_encoder(&pass(&target, Some(CLEAR))))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
                let draw = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.set_fragment_texture(Some(&target), 0));
                draw(encoder.set_render_pipeline_state(&reading));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let after = counters.metrics();
                let loop_reads = after.attachment_loop_reads - before.attachment_loop_reads;
                let copies = after.attachment_read_copies - before.attachment_read_copies;
                let form = match (loop_reads, copies) {
                    (1, 0) => "the feedback loop",
                    (0, 1) => "its shadow",
                    counts => panic!("{what}: loop reads and copies {counts:?}"),
                };
                assert!(
                    looped || copies == 1,
                    "{what}: a device without the loop reads through the shadow"
                );
                let color = CLEAR.map(|c| c as f32);
                let cleared =
                    (word.output_word(color)).unwrap_or_else(|| word.pack(color.map(srgb_code)));
                let read_back = decoded(word, cleared);
                let sum: [f32; 4] = std::array::from_fn(|c| read_back[c] + BLUE[c]);
                let got = words(&read(&target, unit), unit);
                for (i, &w) in got.iter().enumerate() {
                    assert!(
                        stores(word, sum, w),
                        "{what}: texel {i}: {w:#x}, Metal's {:x?} of {sum:?}",
                        word.output_word(sum)
                    );
                }
                println!("word target reads: {what}: read at its own pixel through {form}");
            }
        });
        served("word target reads");
    }

    /// A pipeline that blends into a word attachment, or writes some of its channels, is the
    /// translator's refusal of the device's lack of the format, and a multisampled texture of the
    /// format is its gap.
    #[test]
    fn word_targets_refuse_blends_partial_masks_and_samples() {
        let Some(fills) = library(&engine_dir().join("rt6_samples.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                fills.function(name).expect("the function"),
            ))
        };
        each_device("word target refusals", |name, _, device| {
            let profile = device.core().translator.profile();
            for (pf, _) in FORMATS {
                let Some(word) = WordAttachment::of(pf, profile) else {
                    continue;
                };
                let what = format!("{name}: {pf:?}");
                let channels = word.fields().iter().flatten().count();
                let mut cases = vec![("blended", true, ColorWriteMask::ALL)];
                if channels > 1 {
                    cases.push(("red alone", false, ColorWriteMask::RED));
                }
                for (case, blended, mask) in cases {
                    let mut a = ColorAttachmentDescriptor::new(pf);
                    // Adding the destination to the source.
                    a.blending_enabled = blended;
                    a.destination_rgb_blend_factor = BlendFactor::One;
                    a.destination_alpha_blend_factor = BlendFactor::One;
                    a.write_mask = mask;
                    let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
                    d.fragment = Some(function("rt6_fill_rgba32float"));
                    d.color_attachments[0] = Some(a);
                    match device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers)
                    {
                        Err(Error::Translation {
                            error: metal2vulkan::error::Error::Unsupported(u),
                            ..
                        }) => assert_eq!(u.feature, Feature::Format, "{what}: {case}: {u:?}"),
                        Err(e) => panic!("{what}: {case}: {e}"),
                        Ok(_) => panic!("{what}: {case}: a pipeline"),
                    }
                }
                let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, pf, SIDE, SIDE);
                d.sample_count = 4;
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = StorageMode::Private;
                let made = device.new_texture_for_views(&d).map(|_| ());
                assert!(
                    matches!(made, Err(Error::Unsupported(Gap::TextureFormat { .. }))),
                    "{what}: a multisampled target: {made:?}"
                );
                println!(
                    "word target refusals: {what}: a blend, a partial mask and samples are refused"
                );
            }
        });
    }

    /// The bytes of a Private `texture`, `unit` a texel, by a blit into a Shared buffer.
    fn blit_read(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        texture: &Texture,
        unit: usize,
    ) -> Vec<u8> {
        let mut buffers = Buffers::new(device);
        let row = SIDE as usize * unit;
        let out = buffers.of(device, &vec![0; row * SIDE as usize]);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: row as u64,
            bytes_per_image: 0,
        };
        (blit.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [SIDE, SIDE, 1],
            &out,
            layout,
        ))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        blit.end_encoding();
        run(name, &command_buffer);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds the bytes, and its command buffer completed.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), row * SIDE as usize) }.to_vec()
    }

    /// A word target lies in a heap range exactly its heap answer, and it and a neighbour after it
    /// each keep their own clear (the module docs).
    #[test]
    fn every_device_places_a_word_target_by_its_heap_answer() {
        const CLEAR: [f64; 4] = [0.25, 0.5, 0.75, 1.0];
        each_device("word heap targets", |name, _, device| {
            let profile = device.core().translator.profile();
            let queue = device.new_command_queue(4).expect("a queue");
            for (pf, unit) in FORMATS {
                let Some(word) = WordAttachment::of(pf, profile) else {
                    continue;
                };
                let what = format!("{name}: {pf:?}");
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = StorageMode::Private;
                let fit = match device.heap_texture_size_and_align(&d) {
                    Ok(fit) => fit,
                    // The word serves the target: its refusal is a fault, named by its cause.
                    Err(Error::Unsupported(Gap::TextureFormat { cause, .. })) => {
                        refused(name, &device, pf, word, cause);
                        continue;
                    }
                    Err(e) => panic!("{what}: {e}"),
                };
                let mut n = d;
                n.pixel_format = PixelFormat::RGBA8Unorm;
                let next = (device.heap_texture_size_and_align(&n))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let at = fit.size.next_multiple_of(next.align);
                let len = MemoryClass::Private.block_len();
                let block = (device.take_block(MemoryClass::Private, len))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let own = HeapRange {
                    block: block.id,
                    offset: 0,
                    len: fit.size,
                };
                let after = HeapRange {
                    block: block.id,
                    offset: at,
                    len: next.size,
                };
                let target = (device.new_heap_texture_for_views(&d, own, 0))
                    .unwrap_or_else(|e| panic!("{what}: placed by its answer: {e}"));
                let neighbour = (device.new_heap_texture_for_views(&n, after, 0))
                    .unwrap_or_else(|e| panic!("{what}: the neighbour: {e}"));
                let attachment = (target.attachment(0, 0, None, 1))
                    .unwrap_or_else(|e| panic!("{what}: the attachment: {e}"));
                assert_eq!(
                    attachment.word,
                    Some(word),
                    "{what}: the heap target's word"
                );
                let mut p = pass(&target, Some(CLEAR));
                let c = &mut p.color_attachments[1];
                c.texture = Some(neighbour.clone());
                c.load_action = LoadAction::Clear;
                c.clear_color = ClearColor::new(1.0, 0.0, 1.0, 1.0);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encoder = (command_buffer.render_command_encoder(&p))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                encoder.end_encoding();
                run(name, &command_buffer);
                let color = CLEAR.map(|c| c as f32);
                let want =
                    (word.output_word(color)).unwrap_or_else(|| word.pack(color.map(srgb_code)));
                let got = words(&blit_read(name, &device, &queue, &target, unit), unit);
                assert!(
                    got.iter().all(|&w| w == want),
                    "{what}: the heap target's clear: {got:x?}, Metal's {want:#x}"
                );
                let bytes = blit_read(name, &device, &queue, &neighbour, 4);
                assert!(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|t| *t == [255, 0, 255, 255]),
                    "{what}: the neighbour's clear"
                );
                println!(
                    "word heap targets: {what}: {} bytes at an alignment of {}, rendered through \
                     its word and placed by its answer; its neighbour keeps its clear",
                    fit.size, fit.align
                );
                drop((target, neighbour, command_buffer));
                (device.release_block(block)).unwrap_or_else(|e| panic!("{what}: {e}"));
            }
        });
        served("word heap targets");
    }

    /// The word-format image, asked and made on each device for each word format: an optimal 2D
    /// image of the word's own unsigned integer format (`R32_UINT`, `R16_UINT` or `R8_UINT`),
    /// made mutable, listing the word's format and the texture's, of the transfer, sampled and
    /// colour attachment usages, and without extended usage, which the word's format holds (the
    /// specification's Image Creation Limits: without `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`, a usage
    /// bit is valid where the image's own format supports it). On it, a view of the word's format,
    /// and a view of the texture's format whose usage `VkImageViewUsageCreateInfo` restricts to
    /// the sampled one (`VUID-VkImageViewCreateInfo-usage-02274`: a sampled view's format
    /// features hold `SAMPLED_IMAGE`, asked only where the texture's format has it;
    /// `VUID-VkImageViewCreateInfo-image-01761`: the view's format is compatible with the
    /// image's; `VUID-VkImageViewCreateInfo-pNext-01585`: it is listed;
    /// `VUID-VkImageViewCreateInfo-pNext-02662`: its usage is the image's or less). A diagnostic:
    /// each step's answer is the driver's own, printed, and nothing is asserted.
    #[test]
    fn every_device_answers_the_word_format_image() {
        use ash::vk;
        each_device("word images", |name, _, device| {
            let core = device.core();
            for (pf, _) in FORMATS {
                let word = WordAttachment::layout(pf).expect("a word format's word");
                let (own_named, word_named) = (
                    direct_format(pf).expect("a word format's own Vulkan format"),
                    word.word_format(),
                );
                let (own, word_format): (vk::Format, vk::Format) =
                    (own_named.into(), word_named.into());
                let formats = [word_format, own];
                let usage = vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::COLOR_ATTACHMENT;
                let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
                let info = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(word_format)
                    .ty(vk::ImageType::TYPE_2D)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
                    .push_next(&mut list);
                let queried = core.image_format_properties(&info);
                let sampled =
                    (core.format_features(own).1).contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE);
                let made = match queried {
                    Some(_) => word_image(&device, word_format, own, usage, sampled),
                    None => "not made, as the query says no".to_string(),
                };
                let query = match queried {
                    Some(p) => format!("yes (samples {:#x})", p.sample_counts.as_raw()),
                    None => "no".to_string(),
                };
                println!(
                    "word images: {name}: {pf:?}: {word_named:?} image listing {own_named:?}: query \
                     {query}; own format sampled {}; {made}",
                    match sampled {
                        true => "yes",
                        false => "no",
                    }
                );
            }
        });
    }

    /// Makes [`every_device_answers_the_word_format_image`]'s image of `word` (listing `own`) of
    /// `usage` on `device`, its memory, a view of `word`, and, where `sampled`, a view of `own`
    /// restricted to the sampled usage, then destroys them: each step's answer, `yes` or the
    /// driver's error.
    fn word_image(
        device: &Device,
        word: ash::vk::Format,
        own: ash::vk::Format,
        usage: ash::vk::ImageUsageFlags,
        sampled: bool,
    ) -> String {
        use ash::vk;
        let core = device.core();
        let vk_device = &core.device;
        let answer = |r: Result<(), vk::Result>| match r {
            Ok(()) => "yes".to_string(),
            Err(e) => format!("no ({e:?})"),
        };
        let formats = [word, own];
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
        let info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(word)
            .extent(vk::Extent3D {
                width: SIDE,
                height: SIDE,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut list);
        // SAFETY: the create info is valid: the image format query made the image of the format,
        // type, tiling, usage, flags and list, and its extent is within the device's limits.
        let image = match unsafe { vk_device.create_image(&info, None) } {
            Ok(image) => image,
            Err(e) => return format!("image {}", answer(Err(e))),
        };
        // SAFETY: the image is the device's, and live.
        let needs = unsafe { vk_device.get_image_memory_requirements(image) };
        let types = match core.device_local & needs.memory_type_bits {
            0 => needs.memory_type_bits,
            local => local,
        };
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(types.trailing_zeros());
        // SAFETY: the memory type is one the image's requirements allow.
        let memory = match unsafe { vk_device.allocate_memory(&allocate, None) } {
            Ok(memory) => memory,
            Err(e) => {
                // SAFETY: the image is unused.
                unsafe { vk_device.destroy_image(image, None) };
                return format!("image yes, memory {}", answer(Err(e)));
            }
        };
        // SAFETY: the memory is of the image's size and type, and neither is bound.
        let bound = unsafe { vk_device.bind_image_memory(image, memory, 0) };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let view = |format: vk::Format, restricted: Option<vk::ImageUsageFlags>| {
            let mut usage = vk::ImageViewUsageCreateInfo::default();
            let mut info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(range);
            if let Some(restricted) = restricted {
                usage = usage.usage(restricted);
                info = info.push_next(&mut usage);
            }
            // SAFETY: the image is bound to its memory, the view's format is one its list holds,
            // and the view's usage is the image's or, restricted, the sampled usage alone, which
            // the caller asks only where the format's features hold it.
            match unsafe { vk_device.create_image_view(&info, None) } {
                Ok(view) => {
                    // SAFETY: the view is unused.
                    unsafe { vk_device.destroy_image_view(view, None) };
                    answer(Ok(()))
                }
                Err(e) => answer(Err(e)),
            }
        };
        let steps = match bound {
            Ok(()) => {
                let own_view = match sampled {
                    true => view(own, Some(vk::ImageUsageFlags::SAMPLED)),
                    false => "not asked, the format not sampled".to_string(),
                };
                format!(
                    "image yes, memory yes, word view {}, own sampled view {own_view}",
                    view(word, None)
                )
            }
            Err(e) => format!("image yes, memory yes, bind {}", answer(Err(e))),
        };
        // SAFETY: the image and its memory are unused: every view of it is destroyed.
        unsafe {
            vk_device.destroy_image(image, None);
            vk_device.free_memory(memory, None);
        }
        steps
    }
}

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
//! - a fragment function's read of the target as its colour input (`pfx_fetch`'s
//!   `pfx_fetch_read`, `[[color(0)]]`) answers the value of the word the texel holds, as the
//!   kernel's read does, of the pass's clear, of a draw before it in the pass and of a loaded
//!   target, through the attachment feedback loop or through the image's shadow, a device with the
//!   loop once more without it;
//! - a pipeline that blends into it, or writes some of its channels, is the translator's typed
//!   refusal of the device's lack of the format (`Error::Translation`), and a multisampled texture
//!   of the format is `Gap::TextureFormat`.
//!
//! `generate_mipmaps` of one draws each level below its first from the one above, every field's code
//! within one of the mean's. So it does of a texture of such a format made without `RenderTarget`
//! usage, whose image is one of the word's format too, and into which a pass renders as into a
//! target, as plain Metal does; one over a buffer keeps an image of its own format, and no pass
//! renders into it.
//!
//! In a heap of a Private block, a word target in a heap range exactly its heap answer
//! (`Device::heap_texture_size_and_align`, of the image plan the texture is made by, its create
//! flags and format list included), and an `RGBA8Unorm` neighbour in the range after it at the
//! neighbour's alignment, are cleared in one pass, and each keeps its own clear.
//!
//! A word target over a buffer (`Buffer::new_texture`, `RenderTarget` usage alone), its rows at
//! the device's linear alignment with room past them for a linear image's padding, is colour 0
//! of passes whose colour 1 is an optimal `RGBA8Unorm` target of the device's own. Its image
//! lists its word's format for its attachment views, and a view of a linear image has its own
//! format's linear tiling's features (Vulkan's "Image View Format Features"), so it lies in place
//! only where the linear tiling of its word's format holds the colour attachment that format's
//! optimal tiling has; else it is the counted copy for `LinearFeatures`
//! (`OverCause::LinearFeatures`), which `Buffer::texture_copy_cause` answers before
//! the make. It runs once in the device's own form and once under the device tests' stand-in for
//! a device whose linear tiling renders no format (`Stands::linear_attachments_dropped`), where
//! it is the copy. A pass clears both colours, and a second loads both and draws `rt6_samples`'
//! `float4` fill into colour 0 alone (colour 1's write mask none): the buffer holds the word of
//! Metal's clear, then each output's word, and colour 1 keeps its clear. Each device prints the
//! form and the copies counted.
//!
//! Each test runs every format the device's queries hold as a word, and is a skip on a device that
//! holds none; which formats each committed profile holds is the translator's test
//! (`tests::engine_word_attachments`).
//!
//! The 8-bit codes of a clear's sRGB transfer are checked on the host against codes computed apart.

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
    use crate::counters::OverCause;
    use crate::pass::srgb_code;
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{each_device, each_device_and_without, Without};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, put, read, readable, state, texels_of, Buffers,
        BLUE, SIDE,
    };
    use crate::tests::linear_view_atomics::on_device::lacks;
    use crate::tests::skips::skipped;
    use crate::texture::{linear_losses, TextureObject};
    use crate::{
        AttachmentUsageCause, BufferLayout, ClearColor, ColorAttachmentDescriptor, CommandQueue,
        ComputePipelineDescriptor, Device, DispatchType, Error, FunctionDescriptor, Gap, HeapRange,
        IndexClass, Library, LoadAction, MemoryClass, PixelFormat, PrimitiveType, Refusal,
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
    /// optimal features and the word format's, and the image format query of the image the form
    /// makes, an optimal 2D image of the word's format, mutable, listing the word's format and
    /// the own, of the transfer, sampled and colour attachment usages.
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
        let formats = [word_format, own];
        let info = crate::facts::ImageQuery {
            format: word_format,
            ty: vk::ImageType::TYPE_2D,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            flags: vk::ImageCreateFlags::MUTABLE_FORMAT,
            view_formats: formats.to_vec(),
        };
        let made = match core.image_format_properties(&info) {
            Some(p) => format!("yes (samples {:#x})", p.sample_counts.as_raw()),
            None => "no".to_string(),
        };
        let line = format!(
            "word targets: {name}: {pf:?}: REFUSED Gap::TextureFormat({cause:?}) though {word:?} \
             serves it; own optimal features {:#x}, word's {:#x}; the word's image query {made}",
            core.format_features(own).1.as_raw(),
            core.format_features(word_format).1.as_raw(),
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

    /// The rows of [`FORMATS`] `device`'s format queries hold as words, each with its word: every one
    /// a row a test here runs, or reports refused ([`refused`]). None of them is the test's skip.
    fn held_as_words(name: &str, device: &Device) -> Vec<(PixelFormat, usize, WordAttachment)> {
        let profile = device.core().translator.profile();
        let rows: Vec<_> = (FORMATS.into_iter())
            .filter_map(|(pf, unit)| Some((pf, unit, WordAttachment::of(pf, profile)?)))
            .collect();
        if rows.is_empty() {
            skipped(name, "holds no format as a word");
        }
        rows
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
        ran(name, &command_buffer);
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
        let fills = library(&engine_dir().join("rt6_samples.ll"));
        let reads = library(&engine_dir().join("fpv_swizzled_reads.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                fills.function(name).expect("the function"),
            ))
        };
        each_device(|name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let held = held_as_words(name, &device);
            for (pf, _) in FORMATS {
                // Its own form or its gap, which `target` holds to the format query and prints.
                if !held.iter().any(|row| row.0 == pf) {
                    target(name, &device, pf, 1);
                }
            }
            for (pf, unit, word) in held {
                let Some((target, _)) = target(name, &device, pf, 1) else {
                    continue;
                };
                let what = format!("{name}: {pf:?}");
                // The clear's note is its pass's, as for every unorm or sRGB target; the
                // texture carries none of it.
                if matches!(word, WordAttachment::Srgb8 { .. }) {
                    assert_eq!(
                        (pass(&target, Some(CLEARS[0])).precision_notes())
                            .into_iter()
                            .collect::<Vec<_>>(),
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
                    ran(name, &command_buffer);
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
                    ran(name, &command_buffer);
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
                println!(
                    "word targets: {what}: clears, draws and reads through the texture are \
                     Metal's"
                );
            }
        });
        served("word targets");
    }

    /// The levels of the textures whose levels are drawn.
    const LEVELS: u32 = 4;

    /// The types of texture that have levels, each at a size of [`LEVELS`] of them, with its slices.
    const SHAPES: [(TextureType, [u32; 3], u32); 5] = [
        (TextureType::Type2D, [2 * SIDE, SIDE, 1], 1),
        (TextureType::Type2DArray, [2 * SIDE, SIDE, 1], 3),
        (TextureType::Cube, [SIDE, SIDE, 1], 6),
        (TextureType::CubeArray, [SIDE, SIDE, 1], 12),
        (TextureType::Type3D, [2 * SIDE, SIDE, SIDE / 2], 1),
    ];

    /// A texture of `pf` of `usage` and a shape of [`SHAPES`].
    fn levelled(
        pf: PixelFormat,
        usage: TextureUsage,
        (kind, large, slices): (TextureType, [u32; 3], u32),
    ) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(kind, pf, large[0], large[1]);
        d.depth = large[2];
        d.array_length = match kind {
            TextureType::Type2DArray => slices,
            TextureType::CubeArray => slices / 6,
            _ => 1,
        };
        d.mipmap_level_count = LEVELS;
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        d
    }

    /// Each level below the first of a word target of each type that has levels, drawn from the one
    /// above it ([`draws_levels`]).
    #[test]
    fn every_device_draws_the_levels_of_a_word_target() {
        each_device(|name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1)).expect("a grant");
            for held in held_as_words(name, &device) {
                for shape in SHAPES {
                    let name = &format!("{name}: {:?}, {:?}", held.0, shape.0);
                    let texture = (device.new_texture(&levelled(held.0, TARGET, shape), Some(1)))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                    draws_levels(name, &device, held, shape, [&texture; 2]);
                }
            }
        });
    }

    /// A texture made without `RenderTarget` usage, of a format the device renders through its word:
    /// its image is one of the word's format, but a 3D one's of one level, and its levels are drawn
    /// as a word target's ([`draws_levels`]), through the texture itself, through a view of it, and
    /// through a view in the format of a texture of another. A pass renders into it, of several
    /// levels or of one, and into a view of one level, as into a target. A heap's answer for the
    /// texture is the one it is placed by.
    #[test]
    fn every_device_renders_a_word_texture_made_without_the_usage() {
        const READ: TextureUsage = TextureUsage::SHADER_READ;
        each_device(|name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 3)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            for held in held_as_words(name, &device) {
                let (pf, _, word) = held;
                let word_format: ash::vk::Format = word.word_format().into();
                let own: ash::vk::Format = direct_format(pf).expect("its own format").into();
                for usage in [READ, READ | TextureUsage::SHADER_WRITE] {
                    for shape in SHAPES {
                        let name = &format!("{name}: {pf:?}, {:?}, {usage:?}", shape.0);
                        let d = levelled(pf, usage, shape);
                        let texture = (device.new_texture(&d, Some(1)))
                            .unwrap_or_else(|e| panic!("{name}: {e}"));
                        assert!(
                            texture.image_format() == word_format,
                            "{name}: the image's format"
                        );
                        draws_levels(name, &device, held, shape, [&texture; 2]);
                        let view =
                            (texture.new_texture_view(pf, shape.0, 0..LEVELS, 0..shape.2, Some(2)))
                                .unwrap_or_else(|e| panic!("{name}: a view: {e}"));
                        draws_levels(name, &device, held, shape, [&texture, &view]);
                        let mut one = d;
                        one.mipmap_level_count = 1;
                        let one = (device.new_texture(&one, Some(3)))
                            .unwrap_or_else(|e| panic!("{name}: of one level: {e}"));
                        let volume = shape.0 == TextureType::Type3D;
                        let image = if volume { own } else { word_format };
                        assert!(one.image_format() == image, "{name}: of one level");
                        // A pass renders into each through its word, as plain Metal renders into a
                        // texture of any usage.
                        if shape.0 == TextureType::Type2D {
                            let texels = 2 * SIDE * SIDE;
                            let level =
                                (texture.new_texture_view(pf, shape.0, 1..2, 0..1, Some(2)))
                                    .unwrap_or_else(|e| panic!("{name}: a view of a level: {e}"));
                            for (what, target, texels) in [
                                ("several levels", &texture, texels),
                                ("one level", &one, texels),
                                ("a view of one level", &level, texels / 4),
                            ] {
                                let name = &format!("{name}: {what}");
                                clears_as_a_target(name, &queue, target, (texels, held));
                            }
                        }
                    }
                }
                // Of a format of the same bits that the device renders, viewed as this one.
                let other = match word {
                    WordAttachment::Rgb9e5 => PixelFormat::R32Uint,
                    WordAttachment::Srgb8 { fields } if fields[1].is_none() => PixelFormat::R8Uint,
                    _ => PixelFormat::R16Uint,
                };
                let shape = SHAPES[0];
                let name = &format!("{name}: {pf:?} over {other:?}");
                let d = levelled(other, READ | TextureUsage::PIXEL_FORMAT_VIEW, shape);
                let texture =
                    (device.new_texture(&d, Some(1))).unwrap_or_else(|e| panic!("{name}: {e}"));
                let view = texture.new_texture_view(pf, shape.0, 0..LEVELS, 0..1, Some(2));
                match view {
                    Ok(view) => draws_levels(name, &device, held, shape, [&texture, &view]),
                    Err(Error::Refused(why)) => println!("word textures: {name}: {why:?}"),
                    Err(e) => panic!("{name}: {e}"),
                }
                let mut d = levelled(pf, READ, SHAPES[1]);
                d.storage_mode = StorageMode::Private;
                let fit = (device.heap_texture_size_and_align(&d))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let len = MemoryClass::Private.block_len();
                let block = (device.take_block(MemoryClass::Private, len)).expect("a block");
                let mut range = HeapRange {
                    block: block.id,
                    offset: 0,
                    len: fit.size - 1,
                };
                // The answer is what the image takes: a byte less holds it no more.
                let short = device.new_heap_texture_for_views(&d, range, 0);
                assert!(
                    matches!(short, Err(Error::Refused(Refusal::HeapTexturePlace { .. }))),
                    "{name}: placed a byte short: {:?}",
                    short.err()
                );
                range.len = fit.size;
                let placed = (device.new_heap_texture_for_views(&d, range, 0))
                    .unwrap_or_else(|e| panic!("{name}: placed by its answer: {e}"));
                assert!(placed.image_format() == word_format, "{name}: in a heap");
                drop(placed);
                (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
        });
    }

    /// A texture of a word's format over a buffer, made without `RenderTarget` usage, keeps an image
    /// of its own format, in place where the device's linear image of that format lies as its rows
    /// do, and no pass renders into it.
    #[test]
    fn a_word_texture_over_a_buffer_keeps_its_own_format() {
        each_device(|name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1)).expect("a grant");
            let queue = device.new_command_queue(1).expect("a queue");
            for (pf, unit, _) in held_as_words(name, &device) {
                let name = &format!("{name}: {pf:?}");
                let own: ash::vk::Format = direct_format(pf).expect("its own format").into();
                let pitch = (device.minimum_linear_texture_alignment(pf))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let pitch = (u64::from(SIDE) * unit as u64).next_multiple_of(pitch.max(1));
                let len = u64::from(SIDE) * pitch;
                let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
                let buffer = (device.new_buffer(block.id, 0, len, None))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
                d.usage = TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Shared;
                let cause = (buffer.texture_copy_cause(&d, 0, pitch))
                    .unwrap_or_else(|e| panic!("{name}: the cause: {e}"));
                let over = (buffer.new_texture(&d, Some(1), 0, pitch))
                    .unwrap_or_else(|e| panic!("{name}: over a buffer: {e}"));
                assert!(over.image_format() == own, "{name}: over a buffer");
                assert_eq!(over.copied_over().is_some(), cause.is_some(), "{name}");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let passed = command_buffer.render_command_encoder(&pass(&over, Some([1.0; 4])));
                assert!(
                    matches!(
                        passed,
                        Err(Error::Refused(Refusal::AttachmentUsage {
                            cause: AttachmentUsageCause::Image,
                            ..
                        }))
                    ),
                    "{name}: a pass over a buffer's: {:?}",
                    passed.err()
                );
                println!("word textures: {name}: over a buffer, copied for {cause:?}");
                drop((over, buffer, passed, command_buffer));
                (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
        });
    }

    /// A pass that clears level 0 of `target`, of so many texels, leaves the word of Metal's clear in
    /// each.
    fn clears_as_a_target(
        name: &str,
        queue: &CommandQueue,
        target: &Texture,
        (texels, (_, unit, word)): (u32, (PixelFormat, usize, WordAttachment)),
    ) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let encoder = (command_buffer.render_command_encoder(&pass(target, Some(CLEARS[0]))))
            .unwrap_or_else(|e| panic!("{name}: a pass: {e}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
        let color = CLEARS[0].map(|c| c as f32);
        let want = (word.output_word(color)).unwrap_or_else(|| word.pack(color.map(srgb_code)));
        let got = words(&texels_of(target, 0, 0, texels as usize * unit), unit);
        assert!(
            got.iter().all(|&w| w == want),
            "{name}: a pass's clear: {got:x?}, Metal's {want:#x}"
        );
    }

    /// `generate_mipmaps` of `through`, `texture` or a view of it as `pf`, whose level 0 holds words
    /// of the runtime's own: each level below it the word of each mean of the texels it halves, each
    /// field's code within one of the mean's.
    fn draws_levels(
        name: &str,
        device: &Device,
        (_, unit, word): (PixelFormat, usize, WordAttachment),
        (_, large, slices): (TextureType, [u32; 3], u32),
        [texture, through]: [&Texture; 2],
    ) {
        let size = |level: u32| large.map(|side| (side >> level).max(1));
        let texels = |level: u32| size(level).iter().product::<u32>();
        // Codes from across each field; an `RGB9E5Float`'s exponents lie side by side.
        let first = |slice: u32| -> Vec<u8> {
            (0..texels(0))
                .flat_map(|at| {
                    let codes = [37, 59, 83, 29].map(|by| (at + slice) * by + by);
                    let exponent = match word {
                        WordAttachment::Rgb9e5 => (14 + (at + slice) % 3) << 27,
                        _ => 0,
                    };
                    (word.pack(codes) | exponent).to_le_bytes()[..unit].to_vec()
                })
                .collect()
        };
        for slice in 0..slices {
            put(texture, 0, slice, &first(slice));
        }
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        (encoder.generate_mipmaps(through)).unwrap_or_else(|e| panic!("{name}: {e}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
        for slice in 0..slices {
            let read = |level: u32| {
                let bytes = texels(level) as usize * unit;
                words(&texels_of(texture, level, slice, bytes), unit)
            };
            assert!(
                read(0) == words(&first(slice), unit),
                "{name}: level 0 of slice {slice} kept"
            );
            for level in 1..LEVELS {
                let (above, got) = (read(level - 1), read(level));
                let (from, [width, height, _]) = (size(level - 1), size(level));
                for (at, &texel) in (0u32..).zip(&got) {
                    let place = [at % width, at / width % height, at / width / height];
                    let halved: [_; 8] = std::array::from_fn(|corner| {
                        let [x, y, z]: [u32; 3] = std::array::from_fn(|axis| {
                            let beside = corner as u32 >> axis & 1;
                            (2 * place[axis] + beside).min(from[axis] - 1)
                        });
                        let at = (z * from[1] + y) * from[0] + x;
                        decoded(word, above[at as usize])
                    });
                    for (c, field) in word.fields().into_iter().enumerate() {
                        let Some(field) = field else { continue };
                        let mean = halved.iter().map(|t| f64::from(t[c])).sum::<f64>() / 8.0;
                        // The values of the codes beside the one stored, which hold the mean.
                        let (code, most) = (code(texel, field), (1u32 << field.bits) - 1);
                        let value = |code: u32| match word {
                            WordAttachment::Rgb9e5 => {
                                f64::from(code) * 2f64.powi((texel >> 27) as i32 - 24)
                            }
                            WordAttachment::Srgb8 { .. } => srgb_value(code),
                            _ => f64::from(code) / f64::from(most),
                        };
                        let near = value(code.saturating_sub(1))..=value(code + 1);
                        assert!(
                            near.contains(&mean),
                            "{name}: slice {slice}, level {level}, texel {place:?}, channel \
                             {c}: {} against the mean {mean}",
                            value(code)
                        );
                    }
                }
            }
        }
        println!("word targets: {name}: {} levels drawn", LEVELS - 1);
    }

    /// A draw reads its word target at its own pixel through the attachment feedback loop, or
    /// through the image's shadow on a device without the loop, and stores the word of the read
    /// plus blue (the module docs).
    #[test]
    fn a_draw_reads_its_word_target_through_the_loop_or_its_shadow() {
        let library = examples();
        const CLEAR: [f64; 4] = [0.25, 0.5, 0.125, 0.5];
        each_device(|name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&whole));
            let colors = buffers.of(&device, &floats(&[BLUE; 3].concat()));
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            for (pf, unit, word) in held_as_words(name, &device) {
                let Some((target, _)) = target(name, &device, pf, 1) else {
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
                ran(name, &command_buffer);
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

    /// A fragment function's colour input (`[[color(0)]]`) of a word target answers the value of
    /// the word each texel holds: of the clear at a pass's first draw, and of the draw before it in
    /// a pass that loads the target (the module docs).
    #[test]
    fn a_colour_input_of_a_word_target_reads_the_value_of_its_word() {
        const CLEAR: [f64; 4] = [0.25, 0.5, 0.125, 0.5];
        const SEEN: PixelFormat = PixelFormat::RGBA32Float;
        let fetches = library(&engine_dir().join("pfx_fetch.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                fetches.function(name).expect("the function"),
            ))
        };
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            for (pf, unit, word) in held_as_words(name, &device) {
                let Some((target, _)) = target(name, &device, pf, 1) else {
                    continue;
                };
                let what = format!("{name}: {pf:?}");
                let pipeline = |fragment| {
                    let mut d = RenderPipelineDescriptor::new(function("pfx_fetch_vertex"));
                    d.fragment = Some(function(fragment));
                    for (at, format) in [pf, SEEN].into_iter().enumerate() {
                        d.color_attachments[at] = Some(ColorAttachmentDescriptor::new(format));
                    }
                    state(name, &device, &d)
                };
                let (fill, reading) = (pipeline("pfx_fetch_fill"), pipeline("pfx_fetch_read"));
                let mut buffers = Buffers::new(&device);
                let outputs: Vec<f32> = outputs(word).into_iter().flatten().collect();
                let values = buffers.of(&device, &floats(&outputs));
                let width = buffers.of(&device, &SIDE.to_le_bytes());
                for filled in [false, true] {
                    let seen = readable(&device, SEEN, 1, 2);
                    let mut d = pass(&target, (!filled).then_some(CLEAR));
                    d.color_attachments[1].texture = Some(seen.clone());
                    d.color_attachments[1].load_action = LoadAction::Clear;
                    settled(&device);
                    let before = counters.metrics();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&d))
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let draw = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                    if filled {
                        draw(encoder.set_render_pipeline_state(&fill));
                        draw(encoder.set_fragment_buffer(Some(&values), 0, 0));
                        draw(encoder.set_fragment_buffer(Some(&width), 0, 1));
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    }
                    draw(encoder.set_render_pipeline_state(&reading));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    let after = counters.metrics();
                    let form = [
                        after.attachment_loop_reads - before.attachment_loop_reads,
                        after.attachment_read_copies - before.attachment_read_copies,
                    ];
                    assert_eq!(
                        form,
                        [u64::from(looped), u64::from(!looped)],
                        "{what}: loop reads and copies"
                    );
                    let stored = words(&read(&target, unit), unit);
                    let bytes = read(&seen, 16);
                    let lanes: Vec<f32> = (bytes.as_chunks::<4>().0.iter())
                        .map(|b| f32::from_le_bytes(*b))
                        .collect();
                    for (i, (&w, &got)) in stored.iter().zip(lanes.as_chunks::<4>().0).enumerate() {
                        let wrote: [f32; 4] = match filled {
                            true => std::array::from_fn(|c| outputs[4 * i + c]),
                            false => CLEAR.map(|c| c as f32),
                        };
                        assert!(
                            stores(word, wrote, w) && reads_as(word, w, got),
                            "{what}: filled {filled}: texel {i} of {wrote:?} holds {w:#x}, of \
                             value {:?}, and read {got:?}",
                            decoded(word, w)
                        );
                    }
                }
                println!(
                    "word target colour inputs: {what}: each word's value, through {}",
                    match looped {
                        true => "the feedback loop",
                        false => "its shadow",
                    }
                );
            }
        });
        served("word target colour inputs");
    }

    /// A pipeline that blends into a word attachment, or writes some of its channels, is the
    /// translator's refusal of the device's lack of the format, and a multisampled texture of the
    /// format is its gap.
    #[test]
    fn word_targets_refuse_blends_partial_masks_and_samples() {
        let fills = library(&engine_dir().join("rt6_samples.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                fills.function(name).expect("the function"),
            ))
        };
        each_device(|name, _, device| {
            for (pf, _, word) in held_as_words(name, &device) {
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
        ran(name, &command_buffer);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds the bytes, and its command buffer completed.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), row * SIDE as usize) }.to_vec()
    }

    /// A word target lies in a heap range exactly its heap answer, and it and a neighbour after it
    /// each keep their own clear (the module docs).
    #[test]
    fn every_device_places_a_word_target_by_its_heap_answer() {
        const CLEAR: [f64; 4] = [0.25, 0.5, 0.75, 1.0];
        each_device(|name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            for (pf, unit, word) in held_as_words(name, &device) {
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
                ran(name, &command_buffer);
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

    /// A word target is made, and a pass clears it to the word of Metal's clear, where the
    /// device's image format query refuses an image of extended usage with the colour attachment
    /// usage its own format lacks (the device tests' stand-in,
    /// `Stands::extended_attachment_refused`): its image is of the word's format, which holds that usage.
    #[test]
    fn every_device_makes_a_word_target_where_the_extended_attachment_image_is_refused() {
        const CLEAR: [f64; 4] = [0.25, 0.5, 0.75, 1.0];
        each_device(|name, _, device| {
            (device.core().stands.extended_attachment_refused)
                .store(true, std::sync::atomic::Ordering::Relaxed);
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(4).expect("a queue");
            for (pf, unit, word) in held_as_words(name, &device) {
                let what = format!("{name}: {pf:?}");
                let Some((texture, made)) = target(name, &device, pf, 1) else {
                    continue;
                };
                assert_eq!(made, Some(word), "{what}: the target's word");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encoder = (command_buffer.render_command_encoder(&pass(&texture, Some(CLEAR))))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
                let color = CLEAR.map(|c| c as f32);
                let want =
                    (word.output_word(color)).unwrap_or_else(|| word.pack(color.map(srgb_code)));
                let got = words(&blit_read(name, &device, &queue, &texture, unit), unit);
                assert!(
                    got.iter().all(|&w| w == want),
                    "{what}: the clear: {got:x?}, Metal's {want:#x}"
                );
                println!("{what}: made through {word:?}, cleared to Metal's word");
            }
        });
        served("word_targets_without_the_extended_image");
    }

    /// The bytes of the `SIDE` by `SIDE` texture of `unit` bytes a texel that `buffer` holds from
    /// its start, rows `pitch` apart, which no work in flight reaches.
    fn held(buffer: &crate::Buffer, unit: usize, pitch: u64) -> Vec<u8> {
        let contents = buffer.contents().expect("a Shared buffer");
        let row = SIDE as usize * unit;
        (0..SIDE as usize)
            .flat_map(|y| {
                let at = y * pitch as usize;
                // SAFETY: the row lies inside the buffer, and the work that wrote it completed.
                unsafe { std::slice::from_raw_parts(contents.as_ptr().add(at), row) }.to_vec()
            })
            .collect()
    }

    /// A word target over a buffer in passes beside an optimal colour, in place or the counted
    /// copy for `LinearFeatures` as its word's format's linear tiling renders or not, once more
    /// under the stand-in whose linear tiling renders no format (the module docs).
    #[test]
    fn every_device_renders_a_word_target_over_a_buffer_beside_an_optimal_colour() {
        use ash::vk::FormatFeatureFlags2 as F2;
        use std::sync::atomic::Ordering::Relaxed;
        const CLEAR: [f64; 4] = [0.25, 0.5, 0.75, 1.0];
        const MAGENTA: [u8; 4] = [255, 0, 255, 255];
        // The buffer's offset in its block, a multiple of every linear image's memory alignment,
        // and the room past its rows for a linear image's own padding.
        const AT: u64 = 65_536;
        let fills = library(&engine_dir().join("rt6_samples.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                fills.function(name).expect("the function"),
            ))
        };
        each_device(|name, _, device| {
            let core = device.core();
            let rows = held_as_words(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            // The target's index, and the optimal colour's.
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut n =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            n.usage = TextureUsage::RENDER_TARGET;
            n.storage_mode = StorageMode::Private;
            for dropped in [false, true] {
                (core.stands.linear_attachments_dropped).store(dropped, Relaxed);
                let tiling = match dropped {
                    true => "the stand-in's linear tiling",
                    false => "its own linear tiling",
                };
                for &(pf, unit, word) in &rows {
                    let what = format!("{name}: {pf:?}, {tiling}");
                    let word_format: ash::vk::Format = word.word_format().into();
                    let (linear, optimal) = core.format_features(word_format);
                    let unrendered = optimal.contains(F2::COLOR_ATTACHMENT)
                        && !linear.contains(F2::COLOR_ATTACHMENT);
                    assert!(
                        unrendered || !dropped,
                        "{what}: the stand-in leaves the word's linear colour attachment"
                    );
                    let answer = (device.minimum_linear_texture_alignment(pf))
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let pitch = (u64::from(SIDE) * unit as u64).next_multiple_of(answer.max(1));
                    let len = u64::from(SIDE) * pitch + AT;
                    let block = (device.take_block(MemoryClass::Shared, AT + len))
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let buffer = (device.new_buffer(block.id, AT, len, None))
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
                    d.usage = TextureUsage::RENDER_TARGET;
                    d.storage_mode = StorageMode::Shared;
                    let cause = match buffer.texture_copy_cause(&d, 0, pitch) {
                        Ok(cause) => cause,
                        // The word serves the target: its refusal is a fault, named by its cause.
                        Err(Error::Unsupported(Gap::TextureFormat {
                            pixel_format,
                            cause,
                        })) if pixel_format == pf => {
                            refused(name, &device, pf, word, cause);
                            continue;
                        }
                        Err(e) => panic!("{what}: the cause: {e}"),
                    };
                    let target = (buffer.new_texture(&d, Some(1), 0, pitch))
                        .unwrap_or_else(|e| panic!("{what}: the target: {e}"));
                    assert_eq!(
                        target.copied_over().is_some(),
                        cause.is_some(),
                        "{what}: made as answered ({cause:?})"
                    );
                    let attachment = (target.attachment(0, 0, None, 1))
                        .unwrap_or_else(|e| panic!("{what}: the attachment: {e}"));
                    assert_eq!(attachment.word, Some(word), "{what}: the attachment's word");
                    let losses: Vec<_> = (linear_losses(&target).into_iter())
                        .filter(|(_, lost)| !lost.is_empty())
                        .collect();
                    assert!(
                        cause.is_some() || losses.is_empty(),
                        "{what}: in place, its linear tiling lacks {:?}",
                        lacks(&losses)
                    );
                    if unrendered {
                        assert_eq!(
                            cause,
                            Some(OverCause::LinearFeatures),
                            "{what}: its word's linear tiling renders not, {:?}",
                            lacks(&losses)
                        );
                        assert!(
                            (losses.iter()).any(|&(format, lost)| format == word_format
                                && lost.contains(F2::COLOR_ATTACHMENT)),
                            "{what}: the losses {:?}",
                            lacks(&losses)
                        );
                    }
                    let neighbour = (device.new_texture(&n, Some(2)))
                        .unwrap_or_else(|e| panic!("{what}: the optimal colour: {e}"));
                    let before = counters.metrics().over(OverCause::LinearFeatures).copies;
                    // The clears.
                    let mut p = pass(&target, Some(CLEAR));
                    let c = &mut p.color_attachments[1];
                    c.texture = Some(neighbour.clone());
                    c.load_action = LoadAction::Clear;
                    c.clear_color = ClearColor::new(1.0, 0.0, 1.0, 1.0);
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let encoder = (command_buffer.render_command_encoder(&p))
                        .unwrap_or_else(|e| panic!("{what}: the clears: {e}"));
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    let color = CLEAR.map(|c| c as f32);
                    let want = (word.output_word(color))
                        .unwrap_or_else(|| word.pack(color.map(srgb_code)));
                    let got = words(&held(&buffer, unit, pitch), unit);
                    assert!(
                        got.iter().all(|&w| w == want),
                        "{what}: the clear: {got:x?}, Metal's {want:#x}"
                    );
                    // The draw into colour 0, colour 1 loaded and written by none.
                    let outputs = outputs(word);
                    let mut buffers = Buffers::new(&device);
                    let shape =
                        buffers.of(&device, &[SIDE.to_le_bytes(), 1u32.to_le_bytes()].concat());
                    let float4s: Vec<f32> = outputs.iter().flatten().copied().collect();
                    let values = buffers.of(&device, &floats(&float4s));
                    let mut s = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
                    s.fragment = Some(function("rt6_fill_rgba32float"));
                    s.color_attachments[0] = Some(ColorAttachmentDescriptor::new(pf));
                    let mut other = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
                    other.write_mask = ColorWriteMask::NONE;
                    s.color_attachments[1] = Some(other);
                    let fill = state(name, &device, &s);
                    let mut p = pass(&target, None);
                    let c = &mut p.color_attachments[1];
                    c.texture = Some(neighbour.clone());
                    c.load_action = LoadAction::Load;
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&p))
                        .unwrap_or_else(|e| panic!("{what}: the draw: {e}"));
                    let draw = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                    draw(encoder.set_render_pipeline_state(&fill));
                    draw(encoder.set_fragment_buffer(Some(&values), 0, 0));
                    draw(encoder.set_fragment_buffer(Some(&shape), 0, 1));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    let stored = words(&held(&buffer, unit, pitch), unit);
                    for (i, (&o, &w)) in outputs.iter().zip(&stored).enumerate() {
                        assert!(
                            stores(word, o, w),
                            "{what}: texel {i} of {o:?}: {w:#x}, Metal's {:x?}",
                            word.output_word(o)
                        );
                    }
                    let bytes = blit_read(name, &device, &queue, &neighbour, 4);
                    assert!(
                        bytes.as_chunks::<4>().0.iter().all(|t| *t == MAGENTA),
                        "{what}: the optimal colour's clear"
                    );
                    let copies = counters.metrics().over(OverCause::LinearFeatures).copies - before;
                    let form = match cause {
                        None => "in place".to_string(),
                        Some(cause) => format!("copied for {cause:?}, {copies} copies counted"),
                    };
                    if cause == Some(OverCause::LinearFeatures) {
                        assert!(
                            copies > 0,
                            "{what}: the passes' copies count for LinearFeatures"
                        );
                    }
                    println!(
                        "{what}: word {:?}, {form}; cleared and drawn as Metal stores \
                         them beside an optimal colour, which keeps its clear",
                        word.word_format()
                    );
                    drop((target, neighbour, buffer, command_buffer));
                    (device.release_block(block)).unwrap_or_else(|e| panic!("{what}: {e}"));
                }
            }
            (core.stands.linear_attachments_dropped).store(false, Relaxed);
        });
        served("word_targets_over_a_buffer");
    }
}

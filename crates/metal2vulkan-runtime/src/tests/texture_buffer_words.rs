//! Texture buffers of formats a device may hold as words, under a device cfg on every device of
//! the cfg's kind: `A8Unorm`, the four 8-bit sRGB formats, `RGB9E5Float`, the four packed 16-bit
//! formats, `BGR10A2Unorm` and the four extended-range formats. Metal makes a texture buffer of
//! each, for reading, writing and both (an Apple M3 Max under macOS 27.0.1, jobs m3-max-79872 and
//! m3-max-79879). Each device holds each as words or as its own view
//! (`metal::format::texel_buffer_form`), which each format's line names.
//!
//! The owned fixture `tb_word_formats` reads, writes, and reads then writes (`access::read_write`)
//! texture buffers of five texels, one format at a time, with eight threads: thread `t` reads
//! texel `t`, writes the value whose code is texel `t`'s, and asks the widths. Each answer is
//! checked against the CPU's decode of the texels' bytes, and each written texture buffer's bytes
//! against the codes:
//!
//! - in bounds, a read is the texel's value: exact where the format's decode is exact in `f32`,
//!   within one `f32` ulp for an extended-range format's (`PrecisionNote::DevicePackConversion`),
//!   within the stated tolerance for the sRGB transfer, a normalized format held as its own view
//!   within `PrecisionNote::DeviceTexelConversion`'s recorded bound (the device's conversion:
//!   ANV widens a 5- or 6-bit field by replicating its bits), and a write stores the code whose
//!   value it was given; neighbouring threads write neighbouring texels, which share a word where a
//!   texel is smaller than one, and every one keeps its code;
//! - past the width (threads 5 to 7), a read is Metal's out-of-bounds texel (zero, with alpha 1
//!   where the format has none) and a write changes nothing: the bytes after the fifth texel, the
//!   rest of its word among them, keep theirs;
//! - each texture buffer's width is five.
//!
//! Its `tb_word_formats_args` then reads the read one and writes the written one again, through an
//! argument buffer's handles, under the same checks. The dispatch through slots runs the kernel's
//! words twin (`pipeline::Twins`) exactly where the device holds the format as words; the one
//! through handles runs it there too. A kernel that reaches no texture buffer makes no twin and
//! runs none, while a texture buffer held as words lives on the device.
//!
//! Texture buffers made both to be read and to be written run at each of those slots on every
//! device, held as words wherever their format's own view reads none without a format; ones made
//! to be read alone or written alone over the same bytes agree with them.
//!
//! A draw whose fragment function `tb_word_fragment` reads a texture buffer, of `R8Unorm` and of
//! `B5G6R5Unorm`, colours each pixel with the texel the CPU decodes, and runs the render content's
//! words twin exactly where the device holds the format as words. On a device with indirect
//! command buffers, that content's plain pipeline and its twin each size an execution's shape of
//! their own, and so do those of a content of patch draws (`icb_merged_patch_vertex` with
//! `tb_word_fragment`) where the device's executions run tessellation stages.
//!
//! `llvm-as` assembles the fixture; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::{
        Block, Buffer, CommandBuffer, ComputeCommandEncoder, ComputePipelineDescriptor,
        ComputePipelineState, Device, DispatchType, FunctionDescriptor, IndexClass, IndexGrant,
        Library, MemoryClass, PixelFormat, SamplerAddressMode, SamplerBorderColor,
        SamplerDescriptor, SamplerState, StageSource, Texture, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use metal2vulkan::device::FormatUsage;
    use metal2vulkan::metal::format as formats;
    use metal2vulkan_devtools::{engine_dir, llvm_assemble, llvm_assemble_text, AssembleError};

    /// The texels of each texture buffer.
    const WIDTH: usize = 5;
    /// The threads of the dispatch: the texels and three past them.
    const THREADS: usize = 8;
    /// What every byte outside the texture buffers' texels holds, before and after.
    const SENTINEL: u8 = 0x5a;
    /// Where the read, the written and the read-written texture buffers lie in the data buffer.
    const PLACES: [u64; 3] = [1024, 2048, 3072];
    /// The data buffer's bytes.
    const DATA: u64 = 4096;

    /// How a format's channels decode.
    #[derive(Clone, Copy, Debug)]
    enum Decode {
        /// Exact in `f32`: the CPU's value is the device's, bit for bit.
        Exact,
        /// An extended-range code's value by the device's arithmetic
        /// (`PrecisionNote::DevicePackConversion`): within one `f32` ulp of the CPU's.
        Ulp,
        /// Through the sRGB transfer: within `SRGB_TOLERANCE` of the CPU's value.
        Srgb,
        /// The device's own conversion of each normalized code, where it holds the format as its
        /// own view (`PrecisionNote::DeviceTexelConversion`), of the red, green, blue and alpha
        /// fields of these widths in bits: within that note's recorded bound of the CPU's value
        /// (docs/API.md, the precision-note catalogue): one `f32` ulp, or, where the device widens
        /// a field by replicating its bits, 0.18 of a code of a 5- or 6-bit field and 0.015 of a
        /// code of a 10-bit one.
        Device([u8; 4]),
    }

    /// The largest difference taken from the CPU's decode of an sRGB transfer.
    const SRGB_TOLERANCE: f32 = 1.0 / 4096.0;

    /// One format under test: its texel's bytes, its five texels' bytes, whether it has alpha
    /// (else alpha reads 1 out of bounds), and its CPU decode.
    struct Case {
        format: PixelFormat,
        bytes: usize,
        texels: Vec<u8>,
        alpha: bool,
        decode: Decode,
        value: fn(&[u8]) -> [f64; 4],
    }

    /// The sRGB transfer's decode of `c` in `[0, 1]`, extended past 1 and mirrored below 0.
    fn srgb(c: f64) -> f64 {
        let m = c.abs();
        let linear = if m <= 0.04045 {
            m / 12.92
        } else {
            ((m + 0.055) / 1.055).powf(2.4)
        };
        linear.copysign(c)
    }

    /// The sRGB decode of byte `i` of `b`.
    fn srgb8(b: &[u8], i: usize) -> f64 {
        srgb(f64::from(b[i]) / 255.0)
    }

    /// The unsigned normalized value of the `bits`-bit field at bit `at` of `word`.
    fn unorm(word: u64, at: u32, bits: u32) -> f64 {
        let max = (1u64 << bits) - 1;
        ((word >> at) & max) as f64 / max as f64
    }

    /// The extended-range value of the 10-bit code at bit `at` of `word`.
    fn xr(word: u64, at: u32) -> f64 {
        (((word >> at) & 0x3ff) as f64 - 384.0) / 510.0
    }

    /// The little-endian integer of `bytes`.
    fn le(bytes: &[u8]) -> u64 {
        bytes
            .iter()
            .rev()
            .fold(0u64, |word, &b| (word << 8) | u64::from(b))
    }

    /// `bytes` of each little-endian word in `words`.
    fn words_le(words: &[u64], bytes: usize) -> Vec<u8> {
        words
            .iter()
            .flat_map(|w| w.to_le_bytes()[..bytes].to_vec())
            .collect()
    }

    fn cases() -> Vec<Case> {
        let rgb9e5 = |r: u64, g: u64, b: u64, e: u64| r | (g << 9) | (b << 18) | (e << 27);
        let b5g6r5 = |r: u64, g: u64, b: u64| b | (g << 5) | (r << 11);
        let a1bgr5 = |r: u64, g: u64, b: u64, a: u64| a | (b << 1) | (g << 6) | (r << 11);
        let abgr4 = |r: u64, g: u64, b: u64, a: u64| a | (b << 4) | (g << 8) | (r << 12);
        let bgr5a1 = |r: u64, g: u64, b: u64, a: u64| b | (g << 5) | (r << 10) | (a << 15);
        let bgr10a2 = |r: u64, g: u64, b: u64, a: u64| b | (g << 10) | (r << 20) | (a << 30);
        // Bits 30 and 31 are written as ones.
        let bgr10xr = |r: u64, g: u64, b: u64| b | (g << 10) | (r << 20) | (3 << 30);
        // Each code in its 16-bit field's top 10 bits; the low 6 are written as zeros.
        let bgra10xr =
            |r: u64, g: u64, b: u64, a: u64| (b << 6) | (g << 22) | (r << 38) | (a << 54);
        let rgba8 = [
            [0u8, 255, 51, 128],
            [200, 7, 99, 180],
            [255, 255, 255, 255],
            [1, 2, 3, 4],
            [128, 64, 32, 16],
        ];
        let xr_codes = [
            (384, 894, 0),
            (1023, 511, 640),
            (100, 384, 894),
            (700, 300, 450),
            (894, 0, 1023),
        ];
        vec![
            Case {
                format: PixelFormat::A8Unorm,
                bytes: 1,
                texels: vec![0, 255, 51, 128, 7],
                alpha: true,
                decode: Decode::Exact,
                value: |b| [0.0, 0.0, 0.0, f64::from(b[0]) / 255.0],
            },
            Case {
                format: PixelFormat::R8UnormSRGB,
                bytes: 1,
                texels: vec![0, 255, 51, 128, 200],
                alpha: false,
                decode: Decode::Srgb,
                value: |b| [srgb(f64::from(b[0]) / 255.0), 0.0, 0.0, 1.0],
            },
            Case {
                format: PixelFormat::RG8UnormSRGB,
                bytes: 2,
                texels: vec![0, 255, 51, 128, 200, 7, 255, 0, 99, 180],
                alpha: false,
                decode: Decode::Srgb,
                value: |b| {
                    [
                        srgb(f64::from(b[0]) / 255.0),
                        srgb(f64::from(b[1]) / 255.0),
                        0.0,
                        1.0,
                    ]
                },
            },
            Case {
                format: PixelFormat::RGBA8UnormSRGB,
                bytes: 4,
                texels: rgba8.concat(),
                alpha: true,
                decode: Decode::Srgb,
                value: |b| {
                    [
                        srgb8(b, 0),
                        srgb8(b, 1),
                        srgb8(b, 2),
                        f64::from(b[3]) / 255.0,
                    ]
                },
            },
            Case {
                format: PixelFormat::BGRA8UnormSRGB,
                bytes: 4,
                texels: rgba8.concat(),
                alpha: true,
                decode: Decode::Srgb,
                value: |b| {
                    [
                        srgb8(b, 2),
                        srgb8(b, 1),
                        srgb8(b, 0),
                        f64::from(b[3]) / 255.0,
                    ]
                },
            },
            // Each texel's shared exponent is the one Metal's encode derives: its largest
            // mantissa is 256 or more.
            Case {
                format: PixelFormat::RGB9E5Float,
                bytes: 4,
                texels: words_le(
                    &[
                        rgb9e5(300, 17, 511, 15),
                        rgb9e5(256, 0, 0, 1),
                        rgb9e5(0, 511, 128, 30),
                        rgb9e5(400, 400, 400, 20),
                        rgb9e5(511, 1, 2, 5),
                    ],
                    4,
                ),
                alpha: false,
                decode: Decode::Exact,
                value: |b| {
                    let w = le(b);
                    let scale = 2f64.powi(((w >> 27) & 31) as i32 - 24);
                    let m = |at: u32| ((w >> at) & 511) as f64 * scale;
                    [m(0), m(9), m(18), 1.0]
                },
            },
            Case {
                format: PixelFormat::B5G6R5Unorm,
                bytes: 2,
                texels: words_le(
                    &[
                        b5g6r5(31, 63, 31),
                        b5g6r5(0, 0, 0),
                        b5g6r5(16, 32, 8),
                        b5g6r5(1, 62, 30),
                        b5g6r5(10, 20, 5),
                    ],
                    2,
                ),
                alpha: false,
                decode: Decode::Exact,
                value: |b| {
                    let w = le(b);
                    [unorm(w, 11, 5), unorm(w, 5, 6), unorm(w, 0, 5), 1.0]
                },
            },
            Case {
                format: PixelFormat::A1BGR5Unorm,
                bytes: 2,
                texels: words_le(
                    &[
                        a1bgr5(31, 0, 15, 1),
                        a1bgr5(0, 31, 0, 0),
                        a1bgr5(16, 8, 4, 1),
                        a1bgr5(5, 10, 20, 0),
                        a1bgr5(1, 2, 3, 1),
                    ],
                    2,
                ),
                alpha: true,
                decode: Decode::Exact,
                value: |b| {
                    let w = le(b);
                    [
                        unorm(w, 11, 5),
                        unorm(w, 6, 5),
                        unorm(w, 1, 5),
                        unorm(w, 0, 1),
                    ]
                },
            },
            Case {
                format: PixelFormat::ABGR4Unorm,
                bytes: 2,
                texels: words_le(
                    &[
                        abgr4(15, 0, 7, 3),
                        abgr4(0, 15, 8, 12),
                        abgr4(1, 2, 3, 4),
                        abgr4(9, 10, 11, 12),
                        abgr4(15, 15, 15, 15),
                    ],
                    2,
                ),
                alpha: true,
                decode: Decode::Exact,
                value: |b| {
                    let w = le(b);
                    [
                        unorm(w, 12, 4),
                        unorm(w, 8, 4),
                        unorm(w, 4, 4),
                        unorm(w, 0, 4),
                    ]
                },
            },
            Case {
                format: PixelFormat::BGR5A1Unorm,
                bytes: 2,
                texels: words_le(
                    &[
                        bgr5a1(31, 0, 15, 1),
                        bgr5a1(0, 31, 0, 0),
                        bgr5a1(16, 8, 4, 1),
                        bgr5a1(5, 10, 20, 0),
                        bgr5a1(1, 2, 3, 1),
                    ],
                    2,
                ),
                alpha: true,
                decode: Decode::Exact,
                value: |b| {
                    let w = le(b);
                    [
                        unorm(w, 10, 5),
                        unorm(w, 5, 5),
                        unorm(w, 0, 5),
                        unorm(w, 15, 1),
                    ]
                },
            },
            Case {
                format: PixelFormat::BGR10A2Unorm,
                bytes: 4,
                texels: words_le(
                    &[
                        bgr10a2(1023, 0, 511, 3),
                        bgr10a2(0, 1023, 1, 0),
                        bgr10a2(300, 600, 900, 1),
                        bgr10a2(5, 10, 20, 2),
                        bgr10a2(512, 256, 128, 3),
                    ],
                    4,
                ),
                alpha: true,
                decode: Decode::Exact,
                value: |b| {
                    let w = le(b);
                    [
                        unorm(w, 20, 10),
                        unorm(w, 10, 10),
                        unorm(w, 0, 10),
                        unorm(w, 30, 2),
                    ]
                },
            },
            Case {
                format: PixelFormat::BGR10XR,
                bytes: 4,
                texels: words_le(&xr_codes.map(|(r, g, b)| bgr10xr(r, g, b)), 4),
                alpha: false,
                decode: Decode::Ulp,
                value: |b| {
                    let w = le(b);
                    [xr(w, 20), xr(w, 10), xr(w, 0), 1.0]
                },
            },
            Case {
                format: PixelFormat::BGR10XRSRGB,
                bytes: 4,
                texels: words_le(&xr_codes.map(|(r, g, b)| bgr10xr(r, g, b)), 4),
                alpha: false,
                decode: Decode::Srgb,
                value: |b| {
                    let w = le(b);
                    [srgb(xr(w, 20)), srgb(xr(w, 10)), srgb(xr(w, 0)), 1.0]
                },
            },
            // Alpha codes within [384, 894], whose values Metal reads unclamped.
            Case {
                format: PixelFormat::BGRA10XR,
                bytes: 8,
                texels: words_le(
                    &xr_codes.map(|(r, g, b)| bgra10xr(r, g, b, 384 + (r % 511))),
                    8,
                ),
                alpha: true,
                decode: Decode::Ulp,
                value: |b| {
                    let w = le(b);
                    [xr(w, 38), xr(w, 22), xr(w, 6), xr(w, 54)]
                },
            },
            Case {
                format: PixelFormat::BGRA10XRSRGB,
                bytes: 8,
                texels: words_le(
                    &xr_codes.map(|(r, g, b)| bgra10xr(r, g, b, 384 + (g % 511))),
                    8,
                ),
                alpha: true,
                decode: Decode::Srgb,
                value: |b| {
                    let w = le(b);
                    [srgb(xr(w, 38)), srgb(xr(w, 22)), srgb(xr(w, 6)), xr(w, 54)]
                },
            },
        ]
    }

    /// The bytes of a Shared buffer, as the host reads them.
    fn bytes(buffer: &Buffer) -> Vec<u8> {
        let contents = buffer.contents().expect("a Shared buffer");
        let len = usize::try_from(buffer.length()).expect("a length");
        // SAFETY: the buffer is alive, Shared, of `len` bytes, and no work in flight writes it.
        unsafe { std::slice::from_raw_parts(contents.cast::<u8>().as_ptr(), len) }.to_vec()
    }

    /// Writes `values` to a Shared buffer's bytes from byte `first`.
    fn set_bytes(buffer: &Buffer, first: usize, values: &[u8]) {
        let contents = buffer.contents().expect("a Shared buffer");
        let len = usize::try_from(buffer.length()).expect("a length");
        assert!(first + values.len() <= len, "bytes past the buffer");
        // SAFETY: the buffer is alive, Shared, and holds the bytes; no work in flight reaches it.
        let all = unsafe { std::slice::from_raw_parts_mut(contents.cast::<u8>().as_ptr(), len) };
        all[first..first + values.len()].copy_from_slice(values);
    }

    /// The `f32` lanes of a Shared buffer, as the host reads them.
    fn floats(buffer: &Buffer) -> Vec<f32> {
        (bytes(buffer).as_chunks::<4>().0.iter())
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    /// One dispatch of `state` over `THREADS` threads in one threadgroup, with `textures` and
    /// `buffers` at their slots, committed and finished.
    fn dispatch(
        device: &Device,
        state: &ComputePipelineState,
        textures: &[&Texture],
        buffers: &[&Buffer],
        sampler: Option<&SamplerState>,
    ) -> Result<(), crate::Error> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder
            .set_compute_pipeline_state(state)
            .expect("the state");
        for (slot, texture) in (0..).zip(textures) {
            encoder.set_texture(Some(texture), slot).expect("a texture");
        }
        for (slot, buffer) in (0..).zip(buffers) {
            encoder.set_buffer(Some(buffer), 0, slot).expect("a buffer");
        }
        if let Some(sampler) = sampler {
            encoder
                .set_sampler_state(Some(sampler), 0)
                .expect("a sampler");
        }
        let threads = u32::try_from(THREADS).expect("threads");
        let dispatched = encoder.dispatch_threadgroups([1, 1, 1], [threads, 1, 1]);
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("texture buffer words", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        dispatched
    }

    /// The lanes `got` read against the CPU's `want`, by `decode`: None where they agree.
    fn differs(got: &[f32], want: [f64; 4], decode: Decode) -> Option<String> {
        let ulp = |g: f32, w: f64| (g.to_bits() as i64 - (w as f32).to_bits() as i64).abs() <= 1;
        let agree = got
            .iter()
            .zip(want)
            .enumerate()
            .all(|(c, (&g, w))| match decode {
                Decode::Exact => g.to_bits() == (w as f32).to_bits(),
                Decode::Ulp => ulp(g, w),
                Decode::Srgb => (g - w as f32).abs() <= SRGB_TOLERANCE,
                Decode::Device(bits) => {
                    let codes = match bits[c] {
                        5 | 6 => 0.18,
                        10 => 0.015,
                        _ => 0.0,
                    };
                    let code = 1.0 / ((1u32 << bits[c]).max(2) - 1) as f32;
                    ulp(g, w) || (g - w as f32).abs() <= codes * code
                }
            });
        (!agree).then(|| format!("read {got:?}, the CPU's {want:?}"))
    }

    /// How `case`'s texels decode on `device` through a texture buffer made with `usage`: where
    /// it holds such a texture buffer as the format's own view, a normalized format's fields are
    /// the device's conversion ([`Decode::Device`]); else, words decoding as the CPU does, the
    /// case's own.
    fn decode_on(device: &Device, case: &Case, usage: TextureUsage) -> Decode {
        let own = matches!(
            formats::texel_buffer_form(case.format, usage, device.translator().profile()),
            Some(formats::TexelBufferForm::View(_))
        );
        let layout = formats::texel_words(case.format).map(|w| w.layout);
        match (own, case.decode, layout) {
            (
                true,
                Decode::Exact,
                Some(formats::WordLayout::Fields {
                    fields,
                    kind: formats::FieldKind::Unorm,
                }),
            ) => Decode::Device(fields.map(|f| f.map_or(0, |f| f.bits))),
            _ => case.decode,
        }
    }

    /// The usage of a texture buffer made both to be read and to be written.
    const BOTH: TextureUsage = TextureUsage::SHADER_READ.union(TextureUsage::SHADER_WRITE);

    /// Whether `device` holds a texture buffer of `format` made with `usage` as words.
    fn held_as_words(device: &Device, format: PixelFormat, usage: TextureUsage) -> bool {
        let profile = device.translator().profile();
        matches!(
            formats::texel_buffer_form(format, usage, profile),
            Some(formats::TexelBufferForm::Words(_))
        )
    }

    /// Whether `device` holds `format`'s texture buffers made both to be read and to be written as
    /// the format's own view and that view's format lacks a storage texel buffer read without a
    /// format (`VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT`), which a read-written texture
    /// buffer (`access::read_write`) reads through: the runtime refuses that access
    /// ([`read_write_gap`]), the runtime README's known gap. Never for a format with a word
    /// layout, which such a device holds as words for that usage.
    fn reads_none_without_format(device: &Device, format: PixelFormat) -> bool {
        let profile = device.translator().profile();
        match formats::texel_buffer_form(format, BOTH, profile) {
            Some(formats::TexelBufferForm::View(view)) => {
                !profile.supports_format(view, FormatUsage::StorageTexelBufferReadWithoutFormat)
            }
            _ => false,
        }
    }

    /// Whether `error` is the refusal of a read-written texture buffer of `format` at slot 2
    /// whose own view reads none without a format.
    fn read_write_gap(error: &crate::Error, format: PixelFormat) -> bool {
        matches!(
            error,
            crate::Error::Unsupported(crate::Gap::StorageElement {
                slot: Some(2),
                pixel_format,
                case: crate::StorageElementCase::ReadWithoutFormat,
                ..
            }) if *pixel_format == format
        )
    }

    /// Runs one format's case on `device`: what differs from the CPU's answers, or why the
    /// runtime did not run it.
    fn run(device: &Device, library: &Library, case: &Case) -> Vec<String> {
        let mut wrong = Vec::new();
        let block = (device.take_block(MemoryClass::Shared, 16 << 10)).expect("a block");
        let place = |(at, len)| (device.new_buffer(block.id, at, len, Some(0))).expect("a buffer");
        let data = place((0, DATA));
        let values = place((4096, 256));
        let reads = place((8192, 256));
        let rw_reads = place((12288, 256));
        let widths = place((12288 + 256, 16));
        let len = WIDTH * case.bytes;
        let texel = |texels: &[u8], t: usize| texels[t * case.bytes..(t + 1) * case.bytes].to_vec();
        // The read-written texture buffer starts with the texels in reverse.
        let reversed: Vec<u8> = (0..WIDTH)
            .rev()
            .flat_map(|t| texel(&case.texels, t))
            .collect();
        set_bytes(&data, 0, &[SENTINEL; DATA as usize]);
        let [src_at, dst_at, rw_at] = PLACES.map(|at| usize::try_from(at).expect("a place"));
        set_bytes(&data, src_at, &case.texels);
        set_bytes(&data, rw_at, &reversed);
        set_bytes(&values, 0, &thread_values(case));
        set_bytes(&reads, 0, &[0; 256]);
        set_bytes(&rw_reads, 0, &[0; 256]);
        set_bytes(&widths, 0, &[0; 16]);
        let make = |at: u64, usage| {
            let mut d = TextureDescriptor::new(TextureType::TextureBuffer, case.format, 5, 1);
            d.usage = usage;
            let index = 1 + u32::try_from(at / 1024 - 1).expect("an index");
            data.new_texture(&d, Some(index), at, 256)
        };
        let made = (
            make(PLACES[0], TextureUsage::SHADER_READ),
            make(PLACES[1], TextureUsage::SHADER_WRITE),
            make(
                PLACES[2],
                TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
            ),
        );
        let (src, dst, rw) = match made {
            (Ok(src), Ok(dst), Ok(rw)) => (src, dst, rw),
            (src, dst, rw) => {
                let why = [src.err(), dst.err(), rw.err()];
                return vec![format!("not made: {why:?}")];
            }
        };
        let function = library.function("tb_word_formats").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = match device.new_compute_pipeline_state(&descriptor, |s| Ok(vec![0; s.len()])) {
            Ok(state) => state,
            Err(error) => return vec![format!("no state: {error}")],
        };
        let counters = &device.core().counters;
        let twins = counters.twin_runs();
        // Read alone at slot 0, written alone at slot 1, read and written at slot 2.
        let held = held_as_words(device, case.format, TextureUsage::SHADER_READ)
            || held_as_words(device, case.format, TextureUsage::SHADER_WRITE)
            || held_as_words(device, case.format, BOTH);
        let out_of_bounds = [0.0, 0.0, 0.0, if case.alpha { 0.0 } else { 1.0 }];
        // The read-written one (slot 2) is refused where the device's own view of the format reads
        // none without a format (the runtime README's known gap); the handles' kernel below reads
        // and writes the format all the same.
        let refused = reads_none_without_format(device, case.format);
        match dispatch(
            device,
            &state,
            &[&src, &dst, &rw],
            &[&values, &reads, &rw_reads, &widths],
            None,
        ) {
            Err(error) if refused && read_write_gap(&error, case.format) => {}
            Err(error) => return vec![format!("not dispatched: {error}")],
            Ok(()) if refused => wrong.push(
                "the read-written one dispatched where its own view reads none without a format"
                    .to_owned(),
            ),
            Ok(()) => {}
        }
        if !refused {
            // The words twin runs where the device holds a bound texture buffer as words, the
            // plain pipeline elsewhere.
            let ran = counters.twin_runs() - twins;
            if ran != u64::from(held) {
                wrong.push(format!(
                    "{ran} dispatches ran the words twin, held as words: {held}"
                ));
            }
            let (reads, rw_reads) = (floats(&reads), floats(&rw_reads));
            for t in 0..THREADS {
                let (want, rw_want) = match t < WIDTH {
                    true => (
                        (case.value)(&texel(&case.texels, t)),
                        (case.value)(&texel(&reversed, t)),
                    ),
                    false => (out_of_bounds, out_of_bounds),
                };
                let decode = |usage| match t < WIDTH {
                    true => decode_on(device, case, usage),
                    false => Decode::Exact,
                };
                let read = decode(TextureUsage::SHADER_READ);
                if let Some(d) = differs(&reads[4 * t..4 * t + 4], want, read) {
                    wrong.push(format!("texel {t} of the read one: {d}"));
                }
                if let Some(d) = differs(&rw_reads[4 * t..4 * t + 4], rw_want, decode(BOTH)) {
                    wrong.push(format!("texel {t} of the read-written one: {d}"));
                }
            }
            let all = bytes(&data);
            for (what, at, before) in [
                ("read", src_at, &case.texels),
                ("written", dst_at, &case.texels),
                ("read-written", rw_at, &case.texels),
            ] {
                if all[at..at + len] != before[..] {
                    let got = &all[at..at + len];
                    wrong.push(format!(
                        "the {what} one's bytes {got:02x?}, the codes {before:02x?}"
                    ));
                }
                // The rest of the last texel's word and what follows keep theirs.
                if all[at + len..at + len + 64].iter().any(|&b| b != SENTINEL) {
                    let got = &all[at + len..at + len + 16];
                    wrong.push(format!("past the {what} one's texels: {got:02x?}"));
                }
            }
            let widths = bytes(&widths);
            let widths: Vec<u32> = (widths.as_chunks::<4>().0.iter().take(3))
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            if widths != [5, 5, 5] {
                wrong.push(format!("widths {widths:?}"));
            }
        }
        // Through an argument buffer's handles: the written one cleared first.
        let args_reads = place((13312, 256));
        let args_widths = place((13568, 16));
        let ids: Vec<u8> = [&src, &dst]
            .iter()
            .flat_map(|t| t.gpu_resource_id().to_bits().to_le_bytes())
            .collect();
        let args = place((13824, 16));
        set_bytes(&args, 0, &ids);
        set_bytes(&args_reads, 0, &[0; 256]);
        set_bytes(&args_widths, 0, &[0; 16]);
        set_bytes(&data, dst_at, &vec![SENTINEL; len]);
        let function = library
            .function("tb_word_formats_args")
            .expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = match device.new_compute_pipeline_state(&descriptor, |s| Ok(vec![0; s.len()])) {
            Ok(state) => state,
            Err(error) => {
                wrong.push(format!("no state of the handles' kernel: {error}"));
                return wrong;
            }
        };
        let twins = counters.twin_runs();
        if let Err(error) = dispatch(
            device,
            &state,
            &[],
            // Slot 2 is unused by the kernel.
            &[&values, &args_reads, &values, &args_widths, &args],
            None,
        ) {
            wrong.push(format!("not dispatched through handles: {error}"));
            return wrong;
        }
        // A texture buffer held as words lives while this one dispatches, so it runs the twin.
        let ran = counters.twin_runs() - twins;
        if held && ran != 1 {
            wrong.push(format!(
                "{ran} dispatches through handles ran the words twin"
            ));
        }
        let args_reads = floats(&args_reads);
        for t in 0..THREADS {
            let (want, decode) = match t < WIDTH {
                true => (
                    (case.value)(&texel(&case.texels, t)),
                    decode_on(device, case, TextureUsage::SHADER_READ),
                ),
                false => (out_of_bounds, Decode::Exact),
            };
            if let Some(d) = differs(&args_reads[4 * t..4 * t + 4], want, decode) {
                wrong.push(format!("texel {t} read through a handle: {d}"));
            }
        }
        let all = bytes(&data);
        if all[dst_at..dst_at + len] != case.texels[..] {
            let got = &all[dst_at..dst_at + len];
            wrong.push(format!("written through a handle: {got:02x?}"));
        }
        if all[dst_at + len..dst_at + len + 64]
            .iter()
            .any(|&b| b != SENTINEL)
        {
            wrong.push("past the texels written through a handle".to_owned());
        }
        let args_widths = bytes(&args_widths);
        let args_widths: Vec<u32> = (args_widths.as_chunks::<4>().0.iter().take(2))
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        if args_widths != [5, 5] {
            wrong.push(format!("widths through handles {args_widths:?}"));
        }
        wrong
    }

    /// Every format a device may hold as words, read, written, and read then written as a
    /// texture buffer, answers what the CPU decodes of its bytes, in the form the device holds it.
    #[test]
    fn every_device_reads_and_writes_texture_buffers_of_formats_held_as_words() {
        let name = "tb_word_formats.ll";
        let library = match llvm_assemble(&engine_dir().join(name)) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("{name}: {error:?}"),
        };
        each_device(Label::TextureBufferWords, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut failed = Vec::new();
            let profile = device.translator().profile();
            for case in cases() {
                let form_of = |usage| match formats::texel_buffer_form(case.format, usage, profile)
                {
                    Some(formats::TexelBufferForm::Words(_)) => "words",
                    Some(formats::TexelBufferForm::View(_)) => "own view",
                    None => "refused",
                };
                let (alone, both) = (form_of(TextureUsage::SHADER_READ), form_of(BOTH));
                let form = match alone == both {
                    true => alone.to_owned(),
                    false => format!("{alone}; made to be read and written, {both}"),
                };
                let wrong = run(&device, &library, &case);
                let refused = reads_none_without_format(&device, case.format);
                match wrong.is_empty() {
                    true if refused => println!(
                        "{name}: {:?} ({form}): every answer the CPU's; read_write refused \
                         (Gap::StorageElement, ReadWithoutFormat), its own view reads none \
                         without a format",
                        case.format
                    ),
                    true => println!("{name}: {:?} ({form}): every answer the CPU's", case.format),
                    false => {
                        for w in &wrong {
                            println!("{name}: {:?} ({form}): {w}", case.format);
                        }
                        failed.push(case.format);
                    }
                }
            }
            assert!(failed.is_empty(), "{name}: formats that differ: {failed:?}");
        });
    }

    /// With the stage bound below every kernel's weight, each of `tb_word_formats`' two kernels has
    /// its pipeline and its words twin past it, made in one make: the make asks for one fill, whose
    /// entry gives both, and is then made, and a texture buffer held as words is read and written
    /// through the twin as the CPU says. On a device that keeps no stage entries the make is refused
    /// ([`Gap::StageSize`](crate::Gap::StageSize)), and one whose driver keeps nothing of a compile
    /// makes no pipeline from a fill: neither runs the check, and each is printed.
    #[test]
    fn a_words_twin_past_the_stage_bound_is_filled_with_its_pipeline() {
        use crate::tests::stage::on_device::{fill, on};
        use crate::tests::stage::Scratch;
        use crate::tests::{devices_of_the_cfgs_kind, keeps_a_blob, keeps_creations};
        use crate::{Dispatch, Error, Gap};

        let file = "tb_word_formats.ll";
        let library = match llvm_assemble(&engine_dir().join(file)) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("{file}: {error:?}"),
        };
        let threads = u32::try_from(THREADS).expect("threads");
        // The state of a kernel and the pipelines its dispatches run.
        let make = |device: &Device, entry: &str| -> Result<ComputePipelineState, Error> {
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(library.function(entry).expect("the kernel")),
            ));
            let state = device.new_compute_pipeline_state(&descriptor, |s| Ok(vec![0; s.len()]))?;
            let one = Dispatch::Threadgroups([1; 3]);
            state.prepare_dispatch(one, [threads, 1, 1], &[], [1, 1])?;
            Ok(state)
        };
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let entries = ["tb_word_formats", "tb_word_formats_args"];
        // Asked while the kernels are within the bound and compile in this process.
        let keeps = (devices.iter())
            .map(|(name, physical)| {
                keeps_creations(name, physical, |device| {
                    make(device, entries[0]).unwrap_or_else(|error| panic!("{name}: {error}"));
                })
            })
            .collect::<Vec<_>>();
        crate::stage::TEST_BOUND.store(1, std::sync::atomic::Ordering::Relaxed);
        for ((name, physical), keeps) in devices.iter().zip(keeps) {
            let scratch = Scratch::new("stage-twin");
            let device = on(name, physical, Some(&scratch.0), 0);
            if !keeps_a_blob(name, &device) || !keeps {
                let refused = make(&device, entries[0]).err();
                assert!(
                    matches!(
                        refused,
                        Some(Error::StageUnfilled(_) | Error::Unsupported(Gap::StageSize { .. }))
                    ),
                    "{name}: {refused:?}"
                );
                println!("{name}: no fill makes a pipeline here");
                continue;
            }
            let mut states = Vec::new();
            for entry in entries {
                let request = match make(&device, entry) {
                    Err(Error::StageUnfilled(request)) => request,
                    other => panic!("{name}: {entry}: {:?}", other.err()),
                };
                fill(name, &instance, &device, &request);
                let state = make(&device, entry)
                    .unwrap_or_else(|error| panic!("{name}: {entry}: filled once: {error:?}"));
                let twin = state.inner.compiled.whole.interface.words.is_some();
                assert!(twin, "{name}: {entry}: no words twin");
                states.push(state);
            }
            let metrics = device.counters().metrics();
            assert_eq!(
                (
                    metrics.stage_fills,
                    metrics.pipelines_from_stage_fills,
                    metrics.word_pipelines_created,
                ),
                (2, 4, 2),
                "{name}: the fills, the pipelines made from them and the twins among those"
            );
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let case = (cases().into_iter())
                .find(|case| {
                    held_as_words(&device, case.format, TextureUsage::SHADER_READ)
                        && !reads_none_without_format(&device, case.format)
                })
                .expect("a format held as words, as the kernels have twins");
            let wrong = run(&device, &library, &case);
            assert!(wrong.is_empty(), "{name}: {:?}: {wrong:?}", case.format);
            println!(
                "{name}: two kernels and their words twins made from two fills, {:?} through them",
                case.format
            );
        }
    }

    /// A format no device holds as words: Vulkan requires it as a uniform and a storage texel
    /// buffer.
    fn own_view() -> Case {
        let texel = |t: usize| [t as f32, -0.5 * t as f32, 1.0 / (1 + t) as f32, 2.0];
        Case {
            format: PixelFormat::RGBA32Float,
            bytes: 16,
            texels: (0..WIDTH)
                .flat_map(texel)
                .flat_map(f32::to_le_bytes)
                .collect(),
            alpha: true,
            decode: Decode::Exact,
            value: |b| [0, 4, 8, 12].map(|at| f32::from_bits(le(&b[at..at + 4]) as u32).into()),
        }
    }

    /// A dispatch of `tb_word_formats_args`, whose argument buffer takes the resource IDs of its two
    /// texture buffers after it is encoded, in an encoder that declared the heap of their bytes.
    struct Later {
        name: String,
        device: Device,
        block: Block,
        state: ComputePipelineState,
        data: Buffer,
        values: Buffer,
        reads: Buffer,
        widths: Buffer,
        args: Buffer,
        /// The first of its two texture buffers' indices.
        first: u32,
        _grant: IndexGrant,
    }

    impl Later {
        /// The kernel's library, or None where no assembler is there.
        fn library() -> Option<Library> {
            let name = "tb_word_formats.ll";
            match llvm_assemble(&engine_dir().join(name)) {
                Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
                Err(AssembleError::Missing(why)) => {
                    eprintln!("SKIPPED: {why}");
                    None
                }
                Err(error) => panic!("{name}: {error:?}"),
            }
        }

        fn new(name: &str, device: &Device, library: &Library, first: u32) -> Later {
            let grant = (device.grant_indices(IndexClass::Texture, first, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let function = library
                .function("tb_word_formats_args")
                .expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (device.new_compute_pipeline_state(&descriptor, |s| Ok(vec![0; s.len()])))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, 16 << 10)).expect("a block");
            let place =
                |at, len| (device.new_buffer(block.id, at, len, Some(0))).expect("a buffer");
            Later {
                name: name.to_owned(),
                device: device.clone(),
                state,
                data: place(0, DATA),
                values: place(4096, 256),
                reads: place(8192, 256),
                widths: place(8448, 16),
                args: place(8704, 16),
                block,
                first,
                _grant: grant,
            }
        }

        fn ok<T>(&self, result: Result<T, crate::Error>) -> T {
            result.unwrap_or_else(|error| panic!("{}: {error}", self.name))
        }

        /// The buffers' bytes before a dispatch of `case`.
        fn reset(&self, case: &Case) {
            let gauge = self.device.counters().gauges().word_texture_buffers;
            assert_eq!(gauge, 0, "{}: {:?}", self.name, case.format);
            let src_at = usize::try_from(PLACES[0]).expect("a place");
            set_bytes(&self.data, 0, &[SENTINEL; DATA as usize]);
            set_bytes(&self.data, src_at, &case.texels);
            set_bytes(&self.values, 0, &thread_values(case));
            set_bytes(&self.reads, 0, &[0; 256]);
            set_bytes(&self.args, 0, &[0; 16]);
        }

        fn encode(&self, command_buffer: &CommandBuffer) {
            let mut encoder = self.encoder(command_buffer);
            self.ok(encoder.use_heap(self.block.id));
            self.dispatch(&mut encoder);
            encoder.end_encoding();
        }

        fn dispatch(&self, encoder: &mut ComputeCommandEncoder) {
            let threads = u32::try_from(THREADS).expect("threads");
            self.ok(encoder.dispatch_threadgroups([1, 1, 1], [threads, 1, 1]));
        }

        /// An encoder with the kernel and its buffers set.
        fn encoder(&self, command_buffer: &CommandBuffer) -> ComputeCommandEncoder {
            let mut encoder = self.ok(command_buffer.compute_command_encoder(DispatchType::Serial));
            self.ok(encoder.set_compute_pipeline_state(&self.state));
            let buffers = [
                (0, &self.values),
                (1, &self.reads),
                (3, &self.widths),
                (4, &self.args),
            ];
            for (slot, buffer) in buffers {
                self.ok(encoder.set_buffer(Some(buffer), 0, slot));
            }
            encoder
        }

        /// The two texture buffers of `case`, their IDs in the argument buffer.
        fn make(&self, case: &Case) -> [Texture; 2] {
            let make = |index, at, usage| {
                let mut d = TextureDescriptor::new(TextureType::TextureBuffer, case.format, 5, 1);
                d.usage = usage;
                self.ok(self.data.new_texture(&d, Some(index), at, 256))
            };
            let made = [
                make(self.first, PLACES[0], TextureUsage::SHADER_READ),
                make(self.first + 1, PLACES[1], TextureUsage::SHADER_WRITE),
            ];
            let ids: Vec<u8> = (made.iter())
                .flat_map(|t| t.gpu_resource_id().to_bits().to_le_bytes())
                .collect();
            set_bytes(&self.args, 0, &ids);
            made
        }

        fn finished(&self, command_buffer: &CommandBuffer) {
            finished(&self.name, command_buffer);
            assert_eq!(command_buffer.error(), None, "{}", self.name);
        }

        /// What of the texels read and written differs from Metal's.
        fn wrong(&self, case: &Case) -> Vec<String> {
            let mut wrong = Vec::new();
            let format = case.format;
            let decode = decode_on(&self.device, case, TextureUsage::SHADER_READ);
            let read = floats(&self.reads);
            for t in 0..WIDTH {
                let want = (case.value)(&case.texels[t * case.bytes..(t + 1) * case.bytes]);
                if let Some(d) = differs(&read[4 * t..4 * t + 4], want, decode) {
                    wrong.push(format!("{format:?}: texel {t}: {d}"));
                }
            }
            let all = bytes(&self.data);
            let dst_at = usize::try_from(PLACES[1]).expect("a place");
            let len = WIDTH * case.bytes;
            if all[dst_at..dst_at + len] != case.texels[..]
                || all[dst_at + len..dst_at + len + 64]
                    .iter()
                    .any(|&b| b != SENTINEL)
            {
                let got = &all[dst_at..dst_at + len + 8];
                wrong.push(format!("{format:?}: written {got:02x?}"));
            }
            wrong
        }

        fn release(self) {
            let Later {
                name,
                device,
                block,
                state,
                data,
                values,
                reads,
                widths,
                args,
                ..
            } = self;
            drop((state, data, values, reads, widths, args));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    }

    /// Metal's order of a dispatch's encoding and of the making of what it reads through an
    /// argument buffer is free: the resource ID is read as the dispatch runs. So a dispatch of
    /// `tb_word_formats_args` encoded while no texture buffer held as words lives, whose argument
    /// buffer then takes the IDs of two made after it, before the commit, reads and writes their
    /// texels as Metal does, in the bytes of a heap the encoder declared: for each format, and for
    /// `RGBA32Float`, which every device holds as its own view. On a device that holds some format
    /// as words each dispatch is recorded with both pipelines, and the kernel's words twin runs
    /// where one of the two is held as words, as its submission finds, and the plain one where both
    /// are the format's own views (`crate::either`).
    #[test]
    fn a_dispatch_reads_texture_buffers_made_after_it_through_an_argument_buffer() {
        let Some(library) = Later::library() else {
            return;
        };
        each_device(Label::TextureBufferWordsLater, |name, _, device| {
            let later = Later::new(name, &device, &library, 1);
            let counters = device.counters();
            let queue = device.new_command_queue(1).expect("a queue");
            let mut wrong = Vec::new();
            let (mut ran, mut tested) = (0, 0);
            let twins = device.core().counters.twin_runs();
            // Its kernel has a twin on a device that holds some format as words for some usage.
            let has_twin = counters.metrics().word_contents > 0;
            for case in cases().into_iter().chain([own_view()]) {
                later.reset(&case);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                later.encode(&command_buffer);
                let _made = later.make(&case);
                later.ok(command_buffer.commit());
                later.finished(&command_buffer);
                wrong.extend(later.wrong(&case));
                ran += 1;
                let held = [TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE]
                    .map(|usage| held_as_words(&device, case.format, usage));
                tested += u64::from(held.contains(&true));
            }
            let twins = device.core().counters.twin_runs() - twins;
            println!(
                "{name}: {ran} formats, {tested} of them held as words, made after the dispatch: {} \
                 answers differ, {twins} dispatches ran the words twin",
                wrong.len()
            );
            assert!(wrong.is_empty(), "{name}: {wrong:#?}");
            assert_eq!(twins, tested, "{name}: dispatches that ran the words twin");
            let metrics = counters.metrics();
            let both = if has_twin { ran } else { 0 };
            assert_eq!(
                (metrics.heap_word_runs, metrics.tested_word_runs),
                (both, tested),
                "{name}: those recorded with both pipelines, and those that ran the twin"
            );
            later.release();
        });
    }

    /// Each command buffer's dispatches take their pipeline as they are submitted: of two enqueued
    /// and recorded while no texture buffer held as words lives, committed in the other order after
    /// two are made, each dispatch reads and writes their texels as Metal does, by the words twin;
    /// and so does a third's, committed before they are made and held behind a shared event until
    /// they are.
    #[test]
    fn dispatches_reach_texture_buffers_made_while_their_command_buffers_wait() {
        let Some(library) = Later::library() else {
            return;
        };
        each_device(Label::TextureBufferWordsEnqueued, |name, _, device| {
            let held = |case: &Case| {
                [TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE]
                    .iter()
                    .all(|&usage| held_as_words(&device, case.format, usage))
            };
            let Some(case) = cases().into_iter().find(held) else {
                println!("{name}: no format held as words");
                return;
            };
            let later = Later::new(name, &device, &library, 1);
            let runs = || {
                let metrics = device.counters().metrics();
                (metrics.heap_word_runs, metrics.tested_word_runs)
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let [first, second] = [(); 2].map(|()| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                later.ok(command_buffer.enqueue());
                command_buffer
            });
            later.reset(&case);
            later.encode(&first);
            later.encode(&second);
            let made = later.make(&case);
            later.ok(second.commit());
            later.ok(first.commit());
            later.finished(&first);
            // The second runs after the first, over what it wrote.
            later.finished(&second);
            assert_eq!(later.wrong(&case), Vec::<String>::new(), "{name}");
            assert_eq!(runs(), (2, 2), "{name}: made before the commits");
            drop((made, first, second));

            later.reset(&case);
            let event = device.new_shared_event().expect("an event");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            later.ok(command_buffer.encode_wait_for_event(event.as_event(), 1));
            later.encode(&command_buffer);
            later.ok(command_buffer.commit());
            let made = later.make(&case);
            event.set_signaled_value(1);
            later.finished(&command_buffer);
            assert_eq!(later.wrong(&case), Vec::<String>::new(), "{name}");
            assert_eq!(runs(), (3, 3), "{name}: made after the commit");
            println!("{name}: {:?} read by 3 words twins", case.format);
            drop((made, command_buffer));
            later.release();
        });
    }

    /// The counts a dispatch is left are its own, whatever an earlier one left in the memory they
    /// lie in: over 48 frames of two command buffers each, more than the 32 parts of the memory the
    /// command buffers take them from, two in flight at once, the first over texture buffers of the
    /// format's own view, the second over two held as words made once both are recorded and the
    /// first is committed, each dispatch runs, and each reads and writes its texels as Metal does.
    /// Every other frame's second makes none held as words, so its memory holds in turn the counts
    /// of each pipeline.
    #[test]
    fn dispatches_in_reused_memory_run_by_their_own_counts() {
        const FRAMES: usize = 48;
        const _: () = assert!(2 * FRAMES as u64 > crate::ring::BLOCK / crate::ring::CHUNK);
        let Some(library) = Later::library() else {
            return;
        };
        each_device(Label::TextureBufferWordsReused, |name, _, device| {
            let usage = [TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE];
            let held =
                |case: &Case| (usage.iter()).all(|&u| held_as_words(&device, case.format, u));
            let Some(words) = cases().into_iter().find(held) else {
                println!("{name}: no format held as words");
                return;
            };
            let (own, first) = (own_view(), Later::new(name, &device, &library, 1));
            let second = Later::new(name, &device, &library, 3);
            let queue = device.new_command_queue(2).expect("a queue");
            let mut tested = 0;
            for frame in 0..FRAMES {
                let case = if frame % 2 == 0 { &words } else { &own };
                first.reset(&own);
                second.reset(case);
                let kept = first.make(&own);
                let buffers = [&first, &second].map(|later| {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    later.encode(&command_buffer);
                    command_buffer
                });
                first.ok(buffers[0].commit());
                let made = second.make(case);
                second.ok(buffers[1].commit());
                first.finished(&buffers[0]);
                second.finished(&buffers[1]);
                let wrong = [first.wrong(&own), second.wrong(case)];
                assert_eq!(
                    wrong,
                    [(); 2].map(|()| Vec::<String>::new()),
                    "{name}: frame {frame}"
                );
                tested += u64::from(frame % 2 == 0);
                drop((kept, made, buffers));
            }
            let metrics = device.counters().metrics();
            assert_eq!(metrics.heap_word_runs, 2 * FRAMES as u64, "{name}");
            // The first of a frame ran its twin too where it was submitted once the second's
            // texture buffers lived.
            let ran = metrics.tested_word_runs;
            assert!(ran >= tested && ran <= 2 * tested, "{name}: {ran}");
            println!("{name}: {FRAMES} frames of two command buffers, {ran} words twins ran");
            first.release();
            second.release();
        });
    }

    /// The user-space instructions the encoding thread retires for a dispatch and for a draw of a
    /// function that reaches a texture buffer through an argument buffer, in an encoder that
    /// declared the heap of its bytes, whose every such call is recorded with both pipelines, and in
    /// one that declared none, which records the plain one: the first at most [`TWICE_BARS`] where
    /// the device's type is a CPU's (lavapipe's). As
    /// [`every_device_draws_small_draws_within_the_instruction_budget`](crate::tests::small_draws)
    /// measures.
    #[test]
    fn every_device_records_a_call_with_two_pipelines_within_the_instruction_budget() {
        use crate::tests::command::on_device::open_each_device;
        use crate::tests::draw::on_device::{library, pass, run, state, target};
        use crate::{ColorAttachmentDescriptor, PrimitiveType, RenderPipelineDescriptor};
        const CALLS: u64 = 4096;
        let test = Label::TextureBufferWordsInstructions;
        let sets = library(&engine_dir().join("abt_descriptor_sets.ll"));
        let (Some(kernels), Some(sets)) = (Later::library(), sets) else {
            return;
        };
        let stage = |name| {
            StageSource::Function(FunctionDescriptor::new(
                sets.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(stage("abt_vert_plain"));
        d.fragment = Some(stage("abt_frag_texel_buffer"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        let instance = crate::tests::validation::unlayered(test.name());
        open_each_device(test, &instance, Default::default, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let later = Later::new(name, &device, &kernels, 1);
            if device.counters().metrics().word_contents == 0 {
                crate::tests::budget::not_offered(test.name(), name, "a format held as words");
                later.release();
                return;
            }
            let own = own_view();
            later.reset(&own);
            let made = later.make(&own);
            let table = later.ok(device.new_buffer(later.block.id, 12 << 10, 40, Some(0)));
            set_bytes(&table, 0, &[0; 40]);
            // The argument buffer's fourth member, at byte 24.
            let id = made[0].gpu_resource_id().to_bits().to_le_bytes();
            set_bytes(&table, 24, &id);
            let state = state(name, &device, &d);
            let usage = TextureUsage::RENDER_TARGET;
            let color = target(&device, PixelFormat::RGBA32Float, usage);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut counts = [[0; 2]; 2];
            // As many are recorded and run first, so the counted ones find their pools grown.
            for heap in [0, 1, 0, 1] {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = later.encoder(&command_buffer);
                if heap == 1 {
                    later.ok(encoder.use_heap(later.block.id));
                }
                later.dispatch(&mut encoder);
                let ((), counted) = (counter.measure(|| {
                    for _ in 0..CALLS {
                        later.dispatch(&mut encoder);
                    }
                }))
                .expect("a count");
                counts[0][heap] = counted / CALLS;
                encoder.end_encoding();
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                if heap == 1 {
                    later.ok(encoder.use_heap(later.block.id));
                }
                later.ok(encoder.set_render_pipeline_state(&state));
                later.ok(encoder.set_fragment_buffer(Some(&table), 0, 0));
                let mut draw =
                    || later.ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                draw();
                let ((), counted) =
                    (counter.measure(|| (0..CALLS).for_each(|_| draw()))).expect("a count");
                counts[1][heap] = counted / CALLS;
                encoder.end_encoding();
                run(name, &command_buffer);
            }
            let recorded = device.counters().metrics().heap_word_runs;
            assert_eq!(recorded, 4 * (CALLS + 1), "{name}: calls recorded twice");
            let [dispatch, draw] = counts;
            println!(
                "{name}: user-space instructions a dispatch: {} with one pipeline, {} with two (the \
                 bar {}); a draw: {} with one, {} with two (the bar {})",
                dispatch[0], dispatch[1], TWICE_BARS[0], draw[0], draw[1], TWICE_BARS[1]
            );
            crate::tests::budget::measured(test.name(), name);
            let (_, vk_instance) = instance.raw();
            // SAFETY: the device's physical device is one of the instance's.
            let properties =
                unsafe { vk_instance.get_physical_device_properties(device.core().physical) };
            if properties.device_type == ash::vk::PhysicalDeviceType::CPU {
                let within = dispatch[1] <= TWICE_BARS[0] && draw[1] <= TWICE_BARS[1];
                assert!(within, "{name}: {counts:?} past {TWICE_BARS:?}");
            }
            drop((made, table, state, color));
            later.release();
        });
    }

    /// The bars of
    /// [`every_device_records_a_call_with_two_pipelines_within_the_instruction_budget`], for a
    /// dispatch and for a draw: a tenth past the 2,027 and the 1,852 each retired on lavapipe.
    const TWICE_BARS: [u64; 2] = [2_230, 2_037];

    /// [`a_dispatch_reads_texture_buffers_made_after_it_through_an_argument_buffer`] for a draw:
    /// `abt_frag_texel_buffer` writes texel 0 of the texture buffer its argument buffer holds, in
    /// the first format the device holds as words, made after the draw is encoded.
    #[test]
    fn a_draw_reads_a_texture_buffer_made_after_it_through_an_argument_buffer() {
        use crate::tests::draw::on_device::{
            examples, library, pass, read, run, state, target, SIDE,
        };
        use crate::{ColorAttachmentDescriptor, PrimitiveType, RenderPipelineDescriptor};
        let (Some(_), Some(sets)) = (
            examples(),
            library(&engine_dir().join("abt_descriptor_sets.ll")),
        ) else {
            return;
        };
        let stage = |name| {
            StageSource::Function(FunctionDescriptor::new(
                sets.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(stage("abt_vert_plain"));
        d.fragment = Some(stage("abt_frag_texel_buffer"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        each_device(Label::TextureBufferWordsLaterDraw, |name, _, device| {
            let usage = TextureUsage::SHADER_READ;
            let Some(case) =
                (cases().into_iter()).find(|case| held_as_words(&device, case.format, usage))
            else {
                println!("{name}: no format held as words");
                return;
            };
            let format = case.format;
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let block = (device.take_block(MemoryClass::Shared, 4 << 10)).expect("a block");
            let place =
                |at, len| (device.new_buffer(block.id, at, len, Some(0))).expect("a buffer");
            let (data, args) = (place(0, 256), place(1024, 40));
            set_bytes(&data, 0, &case.texels);
            set_bytes(&args, 0, &[0; 40]);
            let color = target(
                &device,
                PixelFormat::RGBA32Float,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let ok = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
            };
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.use_heap(block.id));
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_fragment_buffer(Some(&args), 0, 0));
            let before = device.core().counters.twin_runs();
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let mut td = TextureDescriptor::new(TextureType::TextureBuffer, format, 5, 1);
            td.usage = usage;
            let texture = (data.new_texture(&td, Some(1), 0, 256))
                .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
            // The argument buffer's fourth member, at byte 24.
            set_bytes(
                &args,
                24,
                &texture.gpu_resource_id().to_bits().to_le_bytes(),
            );
            run(name, &command_buffer);
            let twins = device.core().counters.twin_runs() - before;
            let pixels: Vec<f32> = (read(&color, 16).as_chunks::<4>().0.iter())
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            let want = (case.value)(&case.texels[..case.bytes]);
            let centre = (SIDE * SIDE / 2 + SIDE / 2) as usize * 4;
            let differ = differs(&pixels[centre..centre + 4], want, case.decode);
            println!("{name}: {format:?} made after the draw: {differ:?}, {twins} twin runs");
            assert_eq!(differ, None, "{name}: {format:?}");
            assert_eq!(twins, 1, "{name}: draws that ran the words twin");
            let by_heap = || device.counters().metrics().heap_word_runs;
            assert_eq!(by_heap(), 1, "{name}: the heap alone asked for it");
            let with_tests = device.counters().metrics().tested_word_runs;
            assert_eq!(with_tests, 1, "{name}: its submission left the twin to run");
            // The same draw while the texture buffer lives: the twin runs for that.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.use_heap(block.id));
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_fragment_buffer(Some(&args), 0, 0));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let twins = device.core().counters.twin_runs() - before;
            assert_eq!(
                (twins, by_heap()),
                (2, 1),
                "{name}: the live texture asked for it"
            );
        });
    }

    /// A fragment function that writes texel `iid`, `tess_primitive_ids`'s instance, of the texture
    /// buffer its argument buffer 0 holds.
    const INSTANCE_TEXEL: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::texture_buffer" = type { ptr addrspace(1) }
%struct.Held = type { %"struct.metal::texture_buffer" }

define <4 x float> @instance_texel(i32 %0, ptr addrspace(1) noundef readonly align 8 captures(none) dereferenceable(8) "air-buffer-no-alias" %1) local_unnamed_addr #0 {
  %3 = getelementptr inbounds %struct.Held, ptr addrspace(1) %1, i64 0, i32 0, i32 0
  %4 = load ptr addrspace(1), ptr addrspace(1) %3, align 8
  %5 = tail call ptr addrspace(2) @air.get_read_sampler()
  %6 = tail call { <4 x float>, i8 } @air.read_texture_buffer_1d.v4f32(ptr addrspace(1) readonly captures(none) %4, ptr addrspace(2) %5, i32 %0, i32 1)
  %7 = extractvalue { <4 x float>, i8 } %6, 0
  ret <4 x float> %7
}

declare ptr addrspace(2) @air.get_read_sampler() local_unnamed_addr

declare { <4 x float>, i8 } @air.read_texture_buffer_1d.v4f32(ptr addrspace(1) readonly captures(none), ptr addrspace(2), i32, i32) local_unnamed_addr

attributes #0 = { mustprogress nofree nounwind willreturn memory(read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.fragment = !{!9}
!air.compile_options = !{!17, !18}
!air.version = !{!19}
!air.language_version = !{!20}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{ptr @instance_texel, !10, !12}
!10 = !{!11}
!11 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!12 = !{!13, !14}
!13 = !{i32 0, !"air.fragment_input", !"generated(3iidj)", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"iid"}
!14 = !{i32 1, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !15, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Held", !"air.arg_name", !"held"}
!15 = !{i32 0, i32 8, i32 0, !"texture_buffer<float, read>", !"texels", !"air.indirect_argument", !16}
!16 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture_buffer<float, read>", !"air.arg_name", !"texels"}
!17 = !{!"air.compile.denorms_disable"}
!18 = !{!"air.compile.fast_math_enable"}
!19 = !{i32 2, i32 8, i32 0}
!20 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// [`a_draw_reads_a_texture_buffer_made_after_it_through_an_argument_buffer`] for a draw of three
    /// patches from patch 1 in each of 8 to 1 instances: patch `pid` of instance `iid` covers part
    /// of the tile at column `pid`, two pixels wide, and row `iid % 2`, four high
    /// (`tess_primitive_ids`), in texel `iid` of the texture buffer, over the instances before it,
    /// and nothing else is drawn. The same draw again, encoded while the texture buffer lives, draws
    /// the same. Of more than one instance each is recorded as one direct draw, of the words twin
    /// alone: KosmicKrisp runs patches of an indirect draw's later instances on an earlier one's
    /// control points (`Call::stated` in `crate::render_encoder`).
    #[test]
    fn a_draw_of_patches_in_instances_reads_a_texture_buffer_made_after_it() {
        use crate::tests::draw::on_device::{library, pass, read, run, state, target, SIDE};
        use crate::{ClearColor, ColorAttachmentDescriptor, RenderPipelineDescriptor};
        use metal2vulkan::metal::{TessellationFactorStepFunction, TessellationPartitionMode};
        use metal2vulkan::pipeline::TessellationDescriptor;
        const ROUNDS: u32 = 2 * INSTANCES;
        const START: u32 = 1;
        const PATCHES: u32 = 3;
        const INSTANCES: u32 = 8;
        let Some(vertex) = library(&engine_dir().join("tess_primitive_ids.ll")) else {
            return;
        };
        let bitcode = llvm_assemble_text(INSTANCE_TEXEL).expect("the fragment function");
        let fragment = Library::from_air(&bitcode).expect("the fragment library");
        let stage = |library: &Library, name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(stage(&vertex, "tess_primitive_ids"));
        d.fragment = Some(stage(&fragment, "instance_texel"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        let mut t = TessellationDescriptor::default();
        t.factor_step_function = TessellationFactorStepFunction::PerPatch;
        t.partition_mode = TessellationPartitionMode::Integer;
        t.max_tessellation_factor = 16;
        d.tessellation = Some(t);
        each_device(Label::TextureBufferWordsLaterPatches, |name, _, device| {
            let usage = TextureUsage::SHADER_READ;
            let Some(case) =
                (cases().into_iter()).find(|case| held_as_words(&device, case.format, usage))
            else {
                println!("{name}: no format held as words");
                return;
            };
            let format = case.format;
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let block = (device.take_block(MemoryClass::Shared, 4 << 10)).expect("a block");
            let place =
                |at, len| (device.new_buffer(block.id, at, len, Some(0))).expect("a buffer");
            let (data, args, factors) = (place(0, 256), place(1024, 8), place(2048, 32));
            // A texel an instance: the case's five, then its first three again.
            let len = INSTANCES as usize * case.bytes;
            let texels: Vec<u8> = case.texels.iter().copied().cycle().take(len).collect();
            set_bytes(&data, 0, &texels);
            // Every factor 1, a `half`, four to a triangle patch.
            set_bytes(
                &factors,
                0,
                &[0x00, 0x3c].repeat(4 * (START + PATCHES) as usize),
            );
            let color = target(
                &device,
                PixelFormat::RGBA32Float,
                TextureUsage::RENDER_TARGET,
            );
            let mut cleared = pass(&color, None);
            cleared.color_attachments[0].clear_color = ClearColor::new(-7.0, -7.0, -7.0, -7.0);
            let queue = device.new_command_queue(1).expect("a queue");
            let ok = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
            };
            let draw = |instances: u32, declares: bool| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&cleared))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                if declares {
                    ok(encoder.use_heap(block.id));
                }
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_tessellation_factor_buffer(Some(&factors), 0, 0));
                ok(encoder.set_fragment_buffer(Some(&args), 0, 0));
                ok(encoder.draw_patches(3, START, PATCHES, None, instances, 0));
                encoder.end_encoding();
                command_buffer
            };
            // What of the drawn picture differs from Metal's.
            let wrong = |instances: u32| {
                let pixels: Vec<f32> = (read(&color, 16).as_chunks::<4>().0.iter())
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
                let mut wrong = Vec::new();
                for (row, column) in (0..2).flat_map(|row| (0..SIDE / 2).map(move |c| (row, c))) {
                    // The row's last instance, whose texel its patches leave.
                    let last = (0..instances).rfind(|iid| iid % 2 == row);
                    let drawn = last.is_some() && (START..START + PATCHES).contains(&column);
                    let texel = last.unwrap_or(0) as usize * case.bytes;
                    let want = (case.value)(&texels[texel..texel + case.bytes]);
                    let mut covered = 0;
                    for at in 0..8 {
                        let (x, y) = (column * 2 + at % 2, row * 4 + at / 2);
                        let at = 4 * (y * SIDE + x) as usize;
                        let got = &pixels[at..at + 4];
                        if got == [-7.0; 4] {
                            continue;
                        }
                        covered += 1;
                        if let Some(d) = differs(got, want, case.decode) {
                            wrong.push(format!("{instances} instances: ({x}, {y}): {d}"));
                        }
                    }
                    if (covered > 0) != drawn {
                        let tile = format!("patch {column} in row {row}: {covered} pixels");
                        wrong.push(format!("{instances} instances: {tile}"));
                    }
                }
                wrong
            };
            let (mut before, mut after) = (Vec::new(), Vec::new());
            for round in 0..ROUNDS {
                let instances = INSTANCES - round % INSTANCES;
                set_bytes(&args, 0, &[0; 8]);
                let command_buffer = draw(instances, true);
                let mut td =
                    TextureDescriptor::new(TextureType::TextureBuffer, format, INSTANCES, 1);
                td.usage = usage;
                let texture = (data.new_texture(&td, Some(1), 0, 256))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                set_bytes(&args, 0, &texture.gpu_resource_id().to_bits().to_le_bytes());
                run(name, &command_buffer);
                before.extend(wrong(instances));
                run(name, &draw(instances, false));
                after.extend(wrong(instances));
            }
            println!(
                "{name}: {format:?}: patches in instances, drawn before the texture buffer was \
                 made and after: {} and {} wrong",
                before.len(),
                after.len()
            );
            let none: [Vec<String>; 2] = Default::default();
            assert_eq!([before, after], none, "{name}: {format:?}");
            let metrics = device.counters().metrics();
            assert_eq!(
                (metrics.heap_word_runs, metrics.tested_word_runs),
                (u64::from(ROUNDS), u64::from(ROUNDS)),
                "{name}: the heap alone asked for the twin, which ran"
            );
        });
    }

    /// A kernel that reaches no texture buffer (`vwp_words`, over two buffers) declares no words
    /// constant, so its state and its dispatch make its plain `VkPipeline`s and no words twin, and
    /// its dispatch runs no twin, though a texture buffer held as words lives on the device, where
    /// the device holds some format so: a twin is the cost of a stage that reaches a texture
    /// buffer alone.
    #[test]
    fn every_device_makes_and_runs_no_twin_for_a_kernel_that_reaches_no_texture_buffer() {
        use metal2vulkan_devtools::vector_word_phases::{FIXTURE, WORDS};
        let library = match llvm_assemble(&engine_dir().join(format!("{FIXTURE}.ll"))) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("{FIXTURE}: {error:?}"),
        };
        each_device(Label::TextureBufferWordsNoTwin, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, 24 << 10)).expect("a block");
            let place = |at| (device.new_buffer(block.id, at, 8192, Some(0))).expect("a buffer");
            let (src, dst, data) = (place(0), place(8192), place(16384));
            let read = TextureUsage::SHADER_READ;
            let format = (formats::WORD_FORMATS.iter().copied())
                .find(|&format| held_as_words(&device, format, read));
            let held = format.map(|format| {
                let mut d = TextureDescriptor::new(TextureType::TextureBuffer, format, 4, 1);
                d.usage = read;
                (data.new_texture(&d, Some(1), 0, 256))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
            });
            let counters = device.counters();
            let words = counters.gauges().word_texture_buffers;
            assert_eq!(words > 0, held.is_some(), "{name}: {words} held as words");
            let (before, twins) = (counters.metrics(), device.core().counters.twin_runs());
            let function = library.function(WORDS).expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (device.new_compute_pipeline_state(&descriptor, |s| Ok(vec![0; s.len()])))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (dispatch(&device, &state, &[], &[&src, &dst], None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let after = counters.metrics();
            let made = after.pipelines_created - before.pipelines_created;
            assert!(
                made > 0,
                "{name}: the kernel's pipeline made before its dispatch"
            );
            assert_eq!(
                (
                    after.word_pipelines_created - before.word_pipelines_created,
                    device.core().counters.twin_runs() - twins,
                ),
                (0, 0),
                "{name}: words twins made beside {made} pipelines, and dispatches that ran a \
                 twin, with {format:?} held as words"
            );
            println!("{name}: {made} pipelines and no twin, with {format:?} held as words");
            drop((state, held, src, dst, data));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// The thread values of `case` (`tb_word_formats`' `values`): thread `t` writes the value of
    /// texel `t`'s code; past the width, an arbitrary one.
    fn thread_values(case: &Case) -> Vec<u8> {
        let mut lanes = Vec::new();
        for t in 0..THREADS {
            let value = match t < WIDTH {
                true => (case.value)(&case.texels[t * case.bytes..(t + 1) * case.bytes]),
                false => [0.25, 0.5, 0.75, 1.0],
            };
            lanes.extend(value.map(|v| (v as f32).to_le_bytes()).concat());
        }
        lanes
    }

    /// Where a texture buffer made to be written alone lies in the data buffer, past the three of
    /// [`PLACES`].
    const WRITTEN_ALONE: u64 = 3584;

    /// Runs `case` through texture buffers made both to be read and to be written, then through
    /// ones made to be read alone and written alone over the same bytes (the test below): what
    /// differs from the CPU's answers, or why the runtime did not run it.
    fn run_read_write(device: &Device, library: &Library, case: &Case) -> Vec<String> {
        let mut wrong = Vec::new();
        let block = (device.take_block(MemoryClass::Shared, 16 << 10)).expect("a block");
        let place = |(at, len)| (device.new_buffer(block.id, at, len, Some(0))).expect("a buffer");
        let data = place((0, DATA));
        let values = place((4096, 256));
        let reads = place((8192, 256));
        let rw_reads = place((12288, 256));
        let widths = place((12288 + 256, 16));
        let len = WIDTH * case.bytes;
        let texel = |texels: &[u8], t: usize| texels[t * case.bytes..(t + 1) * case.bytes].to_vec();
        let reversed: Vec<u8> = (0..WIDTH)
            .rev()
            .flat_map(|t| texel(&case.texels, t))
            .collect();
        set_bytes(&data, 0, &[SENTINEL; DATA as usize]);
        let [src_at, dst_at, rw_at] = PLACES.map(|at| usize::try_from(at).expect("a place"));
        set_bytes(&data, src_at, &case.texels);
        set_bytes(&data, rw_at, &reversed);
        set_bytes(&values, 0, &thread_values(case));
        let counters = &device.core().counters;
        // A texture buffer of `usage` at `at`, and whether it is held as words: the live texture
        // buffers held so rose at its making.
        let make = |at: u64, index: u32, usage| {
            let mut d = TextureDescriptor::new(TextureType::TextureBuffer, case.format, 5, 1);
            d.usage = usage;
            let before = counters.gauges().word_texture_buffers;
            let made = data.new_texture(&d, Some(index), at, 256);
            made.map(|t| (t, counters.gauges().word_texture_buffers > before))
        };
        let made = (
            make(PLACES[0], 1, BOTH),
            make(PLACES[1], 2, BOTH),
            make(PLACES[2], 3, BOTH),
        );
        let ((src, src_words), (dst, dst_words), (rw, rw_words)) = match made {
            (Ok(src), Ok(dst), Ok(rw)) => (src, dst, rw),
            (src, dst, rw) => {
                let why = [src.err(), dst.err(), rw.err()];
                return vec![format!("not made: {why:?}")];
            }
        };
        // Each is held as the form the device answers for its format and usage.
        let held = held_as_words(device, case.format, BOTH);
        if [src_words, dst_words, rw_words] != [held; 3] {
            let made = [src_words, dst_words, rw_words];
            wrong.push(format!("held as words {made:?}, the form's answer {held}"));
        }
        let function = library.function("tb_word_formats").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = match device.new_compute_pipeline_state(&descriptor, |s| Ok(vec![0; s.len()])) {
            Ok(state) => state,
            Err(error) => return vec![format!("no state: {error}")],
        };
        let out_of_bounds = [0.0, 0.0, 0.0, if case.alpha { 0.0 } else { 1.0 }];
        let decode = |t: usize, usage| match t < WIDTH {
            true => decode_on(device, case, usage),
            false => Decode::Exact,
        };
        // Read at slot 0, written at slot 1, read and written at slot 2, each made to be both.
        let twins = counters.twin_runs();
        let both_buffers = [&values, &reads, &rw_reads, &widths];
        if let Err(error) = dispatch(device, &state, &[&src, &dst, &rw], &both_buffers, None) {
            return vec![format!("not dispatched: {error}")];
        }
        let held = src_words || dst_words || rw_words;
        let ran = counters.twin_runs() - twins;
        if ran != u64::from(held) {
            wrong.push(format!(
                "{ran} dispatches ran the words twin, held as words: {held}"
            ));
        }
        let (got, rw_got) = (floats(&reads), floats(&rw_reads));
        for t in 0..THREADS {
            let (want, rw_want) = match t < WIDTH {
                true => (
                    (case.value)(&texel(&case.texels, t)),
                    (case.value)(&texel(&reversed, t)),
                ),
                false => (out_of_bounds, out_of_bounds),
            };
            if let Some(d) = differs(&got[4 * t..4 * t + 4], want, decode(t, BOTH)) {
                wrong.push(format!("texel {t} read at slot 0: {d}"));
            }
            if let Some(d) = differs(&rw_got[4 * t..4 * t + 4], rw_want, decode(t, BOTH)) {
                wrong.push(format!("texel {t} read at slot 2: {d}"));
            }
        }
        let all = bytes(&data);
        for (what, at) in [("written at slot 1", dst_at), ("read and written", rw_at)] {
            if all[at..at + len] != case.texels[..] {
                let got = &all[at..at + len];
                wrong.push(format!(
                    "{what}: {got:02x?}, the codes {:02x?}",
                    case.texels
                ));
            }
            if all[at + len..at + len + 64].iter().any(|&b| b != SENTINEL) {
                wrong.push(format!("past the texels {what}"));
            }
        }
        // Over the bytes slot 1 wrote, one made to be read alone; over fresh bytes, one made to be
        // written alone; at slot 2 the same read-written one, which now holds the codes.
        let alone = (
            make(PLACES[1], 4, TextureUsage::SHADER_READ),
            make(WRITTEN_ALONE, 5, TextureUsage::SHADER_WRITE),
        );
        let ((read_alone, read_words), (write_alone, write_words)) = match alone {
            (Ok(read), Ok(write)) => (read, write),
            (read, write) => {
                wrong.push(format!("not made alone: {:?}", [read.err(), write.err()]));
                return wrong;
            }
        };
        let answers = [
            held_as_words(device, case.format, TextureUsage::SHADER_READ),
            held_as_words(device, case.format, TextureUsage::SHADER_WRITE),
        ];
        if [read_words, write_words] != answers {
            let made = [read_words, write_words];
            wrong.push(format!(
                "alone held as words {made:?}, the form's answers {answers:?}"
            ));
        }
        set_bytes(&reads, 0, &[0; 256]);
        set_bytes(&rw_reads, 0, &[0; 256]);
        let twins = counters.twin_runs();
        let textures = [&read_alone, &write_alone, &rw];
        if let Err(error) = dispatch(device, &state, &textures, &both_buffers, None) {
            wrong.push(format!("not dispatched alone: {error}"));
            return wrong;
        }
        let held = read_words || write_words || rw_words;
        let ran = counters.twin_runs() - twins;
        if ran != u64::from(held) {
            wrong.push(format!(
                "{ran} dispatches alone ran the words twin, held as words: {held}"
            ));
        }
        let (got, rw_got) = (floats(&reads), floats(&rw_reads));
        for t in 0..THREADS {
            let want = match t < WIDTH {
                true => (case.value)(&texel(&case.texels, t)),
                false => out_of_bounds,
            };
            let read = decode(t, TextureUsage::SHADER_READ);
            if let Some(d) = differs(&got[4 * t..4 * t + 4], want, read) {
                wrong.push(format!("texel {t} read by one made to be read alone: {d}"));
            }
            if let Some(d) = differs(&rw_got[4 * t..4 * t + 4], want, decode(t, BOTH)) {
                wrong.push(format!("texel {t} read again at slot 2: {d}"));
            }
        }
        let alone_at = usize::try_from(WRITTEN_ALONE).expect("a place");
        let all = bytes(&data);
        if all[alone_at..alone_at + len] != case.texels[..] {
            let got = &all[alone_at..alone_at + len];
            wrong.push(format!(
                "written by one made to be written alone: {got:02x?}, the codes {:02x?}",
                case.texels
            ));
        }
        if all[alone_at + len..alone_at + len + 64]
            .iter()
            .any(|&b| b != SENTINEL)
        {
            wrong.push("past the texels written by one made to be written alone".to_owned());
        }
        wrong
    }

    /// Texture buffers made both to be read and to be written (`ShaderRead | ShaderWrite`), of
    /// every format a device may hold as words, at each of `tb_word_formats`' slots (read at slot
    /// 0, written at slot 1, read and written at slot 2): the dispatch runs on every device,
    /// since such a texture buffer is held as words wherever its format's own view reads none
    /// without a format, and every answer is the CPU's, as in
    /// [`every_device_reads_and_writes_texture_buffers_of_formats_held_as_words`]; the words twin
    /// runs exactly where a bound texture buffer is held as words (`Gauges::word_texture_buffers`
    /// rose at its making). Then one made to be read alone over the bytes slot 1 wrote reads
    /// them as the CPU decodes them, one made to be written alone writes the codes, and the
    /// read-written one reads the codes it wrote: the forms each usage takes over the same bytes
    /// agree.
    #[test]
    fn every_device_runs_texture_buffers_made_to_be_read_and_written_at_every_slot() {
        let name = "tb_word_formats.ll";
        let library = match llvm_assemble(&engine_dir().join(name)) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("{name}: {error:?}"),
        };
        each_device(Label::TextureBuffersReadAndWritten, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 5))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut failed = Vec::new();
            for case in cases() {
                let wrong = run_read_write(&device, &library, &case);
                match wrong.is_empty() {
                    true => println!("{name}: {:?}: every answer the CPU's", case.format),
                    false => {
                        for w in &wrong {
                            println!("{name}: {:?}: {w}", case.format);
                        }
                        failed.push(case.format);
                    }
                }
            }
            assert!(failed.is_empty(), "{name}: formats that differ: {failed:?}");
        });
    }

    /// The bytes of a texel of `format` whose channels (red, green, blue, alpha) are each 0 or
    /// 1, for the formats [`a_read_through_a_sampler_refuses_a_texture_buffer_held_as_words`]
    /// reads; the alpha of `B5G6R5Unorm`, which has none, reads 1.
    fn ones_texel(format: PixelFormat, c: [bool; 4]) -> Vec<u8> {
        let [r, g, b, a] = c;
        let n = |on: bool, max: u32| if on { max } else { 0 };
        match format {
            PixelFormat::RGBA32Float => (c.iter())
                .flat_map(|&on| (if on { 1.0f32 } else { 0.0 }).to_le_bytes())
                .collect(),
            PixelFormat::RGBA16Float => (c.iter())
                .flat_map(|&on| n(on, 0x3c00).to_le_bytes()[..2].to_vec())
                .collect(),
            PixelFormat::RGBA16Unorm => (c.iter())
                .flat_map(|&on| n(on, 0xffff).to_le_bytes()[..2].to_vec())
                .collect(),
            PixelFormat::RGBA8Unorm => c.iter().map(|&on| n(on, 255) as u8).collect(),
            PixelFormat::BGRA8Unorm => [b, g, r, a].iter().map(|&on| n(on, 255) as u8).collect(),
            PixelFormat::B5G6R5Unorm => {
                let t = n(r, 31) << 11 | n(g, 63) << 5 | n(b, 31);
                t.to_le_bytes()[..2].to_vec()
            }
            other => panic!("no texel of {other:?}"),
        }
    }

    /// What a read through a sampler of a texture buffer reads at an index outside it (MSL 4.1;
    /// the `read-through-buffer` conformance case's Metal answers): the first texel, the nearest
    /// texel (a runtime sampler whose `s` address mode is `clamp_to_edge`), or the border texel of
    /// a border color (the `t` axis's mode `clamp_to_zero` or `clamp_to_border`), each lane `[r,
    /// g, b, a]`, the alpha 1 of a format without alpha.
    #[derive(Clone, Copy)]
    enum Outside {
        First,
        Nearest,
        Border([bool; 4]),
    }

    /// `kernel_read_through`'s texture buffer reads through a sampler: `rt_buffer`
    /// (`mirrored_repeat`), `rt_buffer_ow` (`clamp_to_border`, opaque white) and `rt_arg_buffer`
    /// through the runtime sampler at `[[sampler(0)]]`: `clamp_to_edge` on every axis, `repeat`
    /// on `s` with `clamp_to_zero` on `t`, and with `clamp_to_border` (opaque black) on `t`. Over
    /// each of six formats of four channels or none missing but alpha, in whichever form the
    /// device holds it, a dispatch reads each texel in bounds and Metal's texel past the width
    /// ([`Outside`]): of formats without a word layout (`RGBA32Float`, `RGBA16Float`,
    /// `RGBA8Unorm`), whose word holds their border texels, and of formats with one (`BGRA8Unorm`,
    /// `RGBA16Unorm`, `B5G6R5Unorm`), whose word holds the layout's fields in their place and whose
    /// border texels the function takes from the format's code; held as words, through the words,
    /// addressed by the sampler's state against their width. Each line names the read and the
    /// form; a device that holds none of the six as words prints that the words were not reached.
    #[test]
    fn a_read_through_a_sampler_reads_a_texture_buffer_as_metal_in_either_form() {
        let name = "kernel_read_through.ll";
        let library = match llvm_assemble(&engine_dir().join(name)) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("{name}: {error:?}"),
        };
        const FORMATS: [PixelFormat; 6] = [
            PixelFormat::RGBA32Float,
            PixelFormat::RGBA16Float,
            PixelFormat::RGBA8Unorm,
            PixelFormat::BGRA8Unorm,
            PixelFormat::RGBA16Unorm,
            PixelFormat::B5G6R5Unorm,
        ];
        use SamplerAddressMode as M;
        let sampler = |s, t, border| {
            let mut d = SamplerDescriptor::new();
            (d.s_address_mode, d.t_address_mode, d.border_color) = (s, t, border);
            Some(d)
        };
        let reads: [(&str, &str, Option<SamplerDescriptor>, Outside); 5] = [
            ("rt_buffer", "mirrored_repeat", None, Outside::First),
            (
                "rt_buffer_ow",
                "clamp_to_border opaque white",
                None,
                Outside::Border([true; 4]),
            ),
            (
                "rt_arg_buffer",
                "clamp_to_edge",
                sampler(
                    M::ClampToEdge,
                    M::ClampToEdge,
                    SamplerBorderColor::TransparentBlack,
                ),
                Outside::Nearest,
            ),
            (
                "rt_arg_buffer",
                "repeat, t clamp_to_zero",
                sampler(
                    M::Repeat,
                    M::ClampToZero,
                    SamplerBorderColor::TransparentBlack,
                ),
                Outside::Border([false; 4]),
            ),
            (
                "rt_arg_buffer",
                "repeat, t clamp_to_border opaque black",
                sampler(
                    M::Repeat,
                    M::ClampToBorderColor,
                    SamplerBorderColor::OpaqueBlack,
                ),
                Outside::Border([false, false, false, true]),
            ),
        ];
        // Thread `t` reads index `AT[t]` of a texture buffer of 4 texels: texel `t` is channel
        // `c` 1 where bit `c` of `t + 1` is set, never all four; past the width, `Outside`'s.
        const AT: [i32; THREADS] = [0, 1, 2, 3, 4, -1, 7, 1000];
        let texel_of = |t: usize| -> [bool; 4] { std::array::from_fn(|c| (t + 1) >> c & 1 == 1) };
        each_device(
            Label::TextureBufferReadThroughASampler,
            |name, _, device| {
                let _grants = [
                    (IndexClass::Texture, FORMATS.len() as u32),
                    (IndexClass::Sampler, reads.len() as u32),
                ]
                .map(|(class, n)| {
                    (device.grant_indices(class, 1, n))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                });
                let block = (device.take_block(MemoryClass::Shared, 16 << 10)).expect("a block");
                let place =
                    |(at, len)| (device.new_buffer(block.id, at, len, Some(0))).expect("a buffer");
                let data = place((0, 4096));
                let at = place((4096, 256));
                let out = place((8192, 256));
                let ats: Vec<u8> = (AT.iter())
                    .flat_map(|&x| [x, 0, 0, 0].map(i32::to_le_bytes).concat())
                    .collect();
                set_bytes(&at, 0, &ats);
                let profile = device.translator().profile();
                let textures: Vec<(PixelFormat, &str, Texture)> = (FORMATS.into_iter())
                    .enumerate()
                    .map(|(k, format)| {
                        let words = matches!(
                            formats::texel_buffer_form(format, TextureUsage::SHADER_READ, profile),
                            Some(formats::TexelBufferForm::Words(_))
                        );
                        let form = if words { "words" } else { "own view" };
                        let texels: Vec<u8> = (0..4)
                            .flat_map(|t| ones_texel(format, texel_of(t)))
                            .collect();
                        let offset = 512 * k;
                        set_bytes(&data, offset, &texels);
                        let mut d =
                            TextureDescriptor::new(TextureType::TextureBuffer, format, 4, 1);
                        d.usage = TextureUsage::SHADER_READ;
                        let index = 1 + u32::try_from(k).expect("an index");
                        let texture = (data.new_texture(&d, Some(index), offset as u64, 256))
                            .unwrap_or_else(|error| {
                                panic!("{name}: {format:?} ({form}) not made: {error}")
                            });
                        (format, form, texture)
                    })
                    .collect();
                let mut failed = Vec::new();
                for (r, (entry, mode, descriptor, outside)) in (1..).zip(&reads) {
                    let (entry, mode, outside) = (*entry, *mode, *outside);
                    let function = library.function(entry).expect("the kernel");
                    let pipeline = ComputePipelineDescriptor::new(StageSource::Function(
                        FunctionDescriptor::new(function),
                    ));
                    let state = (device
                        .new_compute_pipeline_state(&pipeline, |s| Ok(vec![0; s.len()])))
                    .unwrap_or_else(|error| panic!("{name}: {entry}: no state: {error}"));
                    let sampler = descriptor.as_ref().map(|d| {
                        (device.new_sampler_state(d, r))
                            .unwrap_or_else(|error| panic!("{name}: {mode}: {error}"))
                    });
                    for (format, form, texture) in &textures {
                        let read = format!("{entry} ({mode}), {format:?} ({form})");
                        set_bytes(&out, 0, &[0; 256]);
                        let buffers = [&at, &out];
                        if let Err(error) =
                            dispatch(&device, &state, &[texture], &buffers, sampler.as_ref())
                        {
                            println!("{name}: {read}: {error}");
                            failed.push(read);
                            continue;
                        }
                        let alpha = *format == PixelFormat::B5G6R5Unorm;
                        let texel = |i: usize| {
                            let mut c = texel_of(i);
                            c[3] |= alpha;
                            c
                        };
                        let got = floats(&out);
                        let mut wrong = Vec::new();
                        for (t, &x) in AT.iter().enumerate() {
                            let want: [bool; 4] = match (usize::try_from(x), outside) {
                                (Ok(i), _) if i < 4 => texel(i),
                                (_, Outside::First) => texel(0),
                                (Ok(_), Outside::Nearest) => texel(3),
                                (Err(_), Outside::Nearest) => texel(0),
                                (_, Outside::Border(mut b)) => {
                                    b[3] |= alpha;
                                    b
                                }
                            };
                            let want = want.map(|on| if on { 1.0f32 } else { 0.0 });
                            if got[4 * t..4 * t + 4] != want {
                                wrong.push(format!(
                                    "index {x}: {:?}, Metal {want:?}",
                                    &got[4 * t..4 * t + 4]
                                ));
                            }
                        }
                        match wrong.is_empty() {
                            true => println!("{name}: {read}: every texel and outside Metal's"),
                            false => {
                                println!("{name}: {read}: {wrong:?}");
                                failed.push(read);
                            }
                        }
                    }
                }
                if textures.iter().all(|(_, form, _)| *form != "words") {
                    println!(
                        "{name}: none of the formats is held as words: the words are not reached"
                    );
                }
                assert!(failed.is_empty(), "{name}: reads that differ: {failed:?}");
            },
        );
    }

    /// The colour a fragment reads of `texel`, of `R8Unorm` or of `B5G6R5Unorm` (red in bits 11
    /// to 15, green in 5 to 10, blue in 0 to 4).
    fn draw_colour(format: PixelFormat, texel: &[u8]) -> [f64; 4] {
        match format {
            PixelFormat::R8Unorm => [f64::from(texel[0]) / 255.0, 0.0, 0.0, 1.0],
            _ => {
                let t = u32::from(u16::from_le_bytes([texel[0], texel[1]]));
                let field = |shift: u32, bits: u32| {
                    let max = (1u32 << bits) - 1;
                    f64::from(t >> shift & max) / f64::from(max)
                };
                [field(11, 5), field(5, 6), field(0, 5), 1.0]
            }
        }
    }

    /// A draw whose fragment function reads a texture buffer colours each pixel with the texel
    /// the CPU decodes, and runs the content's words twin exactly where the device holds the
    /// format as words.
    #[test]
    fn draws_read_texture_buffers_through_the_twin_where_held_as_words() {
        use crate::tests::draw::on_device::{
            descriptor, examples, floats, library, pass, read, run, state, target, Buffers, SIDE,
        };
        use crate::PrimitiveType;
        let (Some(examples), Some(words)) = (
            examples(),
            library(&engine_dir().join("tb_word_formats.ll")),
        ) else {
            return;
        };
        let mut d = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            words.function("tb_word_fragment").expect("the function"),
        )));
        let b5g6r5: Vec<u8> = [0x0000u16, 0xf800, 0x07e0, 0x001f, 0xffff]
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        let cases = [
            (PixelFormat::R8Unorm, vec![0u8, 51, 102, 204, 255]),
            (PixelFormat::B5G6R5Unorm, b5g6r5),
        ];
        each_device(Label::TextureBufferWordsDraw, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(name, &device, &d);
            let counters = &device.core().counters;
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            for (index, (format, texels)) in (1..).zip(&cases) {
                let held = held_as_words(&device, *format, TextureUsage::SHADER_READ);
                let data = buffers.of(&device, texels);
                let mut td = TextureDescriptor::new(TextureType::TextureBuffer, *format, 5, 1);
                td.usage = TextureUsage::SHADER_READ;
                let texture = (data.new_texture(&td, Some(index), 0, 256))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let queue = device.new_command_queue(4).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let ok = |result: Result<(), crate::Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
                };
                let twins = counters.twin_runs();
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.set_fragment_texture(Some(&texture), 0));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let ran = counters.twin_runs() - twins;
                assert_eq!(
                    ran,
                    u64::from(held),
                    "{name}: {format:?}: draws that ran the words twin, held as words: {held}"
                );
                let pixels = read(&color, 4);
                for (at, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
                    let x = at % SIDE as usize % 5;
                    let want = draw_colour(
                        *format,
                        &texels[x * (texels.len() / 5)..][..texels.len() / 5],
                    );
                    let near = (pixel.iter().zip(want))
                        .all(|(&got, w)| (f64::from(got) - w * 255.0).abs() <= 1.0);
                    assert!(
                        near,
                        "{name}: {format:?}: pixel {at}: {pixel:?}, the CPU's {want:?}"
                    );
                }
                let form = if held { "words" } else { "own view" };
                println!(
                    "texture buffer words draw: {name}: {format:?} ({form}): every pixel the CPU's"
                );
            }
        });
    }

    /// An indirect command buffer's execution that runs a content's words twin sizes a shape of
    /// its own: an execution's preprocess requirements are queried with the pipeline it binds
    /// (`VUID-VkGeneratedCommandsInfoEXT-preprocessSize-11071`), and the twin is another pipeline
    /// than the plain one under the same raster state. So for a content of plain draws, and, on a
    /// device whose executions run tessellation stages, for one of patch draws
    /// (`icb_merged_patch_vertex`, a post-tessellation vertex function), each under its layout.
    #[test]
    fn an_execution_through_the_twin_sizes_its_own_shape() {
        use crate::indirect::{CommandDraw, Commands};
        use crate::render::Raster;
        use crate::tests::draw::on_device::{descriptor, examples, library, state};
        use crate::{ColorAttachmentDescriptor, RenderPipelineDescriptor};
        use ash::vk;
        use metal2vulkan::pipeline::IndirectDrawLayout;
        let (Some(examples), Some(words), Some(patches)) = (
            examples(),
            library(&engine_dir().join("tb_word_formats.ll")),
            library(&engine_dir().join("icb_merged_patches.ll")),
        ) else {
            return;
        };
        let function = |library: &Library, name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut plain = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        plain.fragment = Some(function(&words, "tb_word_fragment"));
        plain.support_indirect_command_buffers = true;
        let mut patch =
            RenderPipelineDescriptor::new(function(&patches, "icb_merged_patch_vertex"));
        patch.fragment = Some(function(&words, "tb_word_fragment"));
        patch.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        patch.support_indirect_command_buffers = true;
        let contents = [
            (
                "plain draws",
                &plain,
                vk::PrimitiveTopology::TRIANGLE_LIST,
                CommandDraw::Plain,
            ),
            (
                "patch draws",
                &patch,
                vk::PrimitiveTopology::PATCH_LIST,
                CommandDraw::Patches,
            ),
        ];
        each_device(Label::TextureBufferWordsShapes, |name, _, device| {
            let core = device.core();
            let Some(indirect) = core.indirect.as_ref() else {
                println!("texture buffer words shapes: {name}: no indirect command buffers");
                return;
            };
            if indirect.reads_records() {
                println!("texture buffer words shapes: {name}: no generated commands");
                return;
            }
            for (what, d, class, draw) in contents {
                if draw == CommandDraw::Patches && !indirect.limits.tessellation_stages {
                    println!("texture buffer words shapes: {name}: {what}: no tessellation stages");
                    continue;
                }
                let state = state(name, &device, d);
                let compiled = &state.inner.compiled;
                // A content has a words twin where the device holds some format as words.
                if !compiled.binds_words(false, |_, _| true).twin(false) {
                    println!("texture buffer words shapes: {name}: {what}: no words twin");
                    continue;
                }
                let made = |words| {
                    (compiled.pipeline(class, Raster::default(), words, true))
                        .unwrap_or_else(|error| panic!("{name}: {what}: {error}"))
                };
                let (plain, twin) = (made(false), made(true));
                assert_ne!(
                    plain, twin,
                    "{name}: {what}: the twin is a pipeline of its own"
                );
                let commands = Commands {
                    layout: IndirectDrawLayout::new(0, 0).expect("a layout"),
                    inherits_buffers: false,
                };
                let before = indirect.held().1;
                for pipeline in [plain, twin] {
                    (indirect.shape(core, (compiled, pipeline), (commands, draw), 1))
                        .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                }
                let shapes = indirect.held().1 - before;
                println!(
                    "texture buffer words shapes: {name}: {what}: plain and twin sized {shapes} shapes"
                );
                assert_eq!(
                    shapes, 2,
                    "{name}: {what}: a shape for the plain pipeline and one for the twin"
                );
            }
        });
    }
}

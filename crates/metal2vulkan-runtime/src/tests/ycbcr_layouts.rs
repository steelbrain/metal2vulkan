//! The two-plane formats whose kernel writes are not built: the 4:2:2 ones and the 10-bit 4:4:4 one
//! that Metal reads converted (`YCBCR8_422_2P`,
//! `YCBCR10_422_2P`, `YCBCR10_444_2P`) and their `_sRGB` twins, over buffers laid out as their
//! surfaces, under a device cfg on every device of the cfg's kind:
//!
//! - a kernel's read of every texel, its nearest sample at the texel's centre and its gather at
//!   the corner of four texels are Metal's texels exactly, of an even and an odd size, under each
//!   range and matrix; a linear sample at a texel's centre is that texel within what the device's
//!   filter of the planes leaves, of the 4:2:0 formats of an odd size too, under every kind of
//!   address mode;
//! - a twin's texels are those of the 4:2:0 twin of its depth over the same luma codes and a
//!   chroma plane of one pair throughout, which no subsampling tells apart;
//! - a kernel's write at a slot is refused by name and changes no byte;
//! - a 4:2:2 texture of an odd size is made for rendering, and a pass into one of an odd width, and
//!   into one of an `_sRGB` twin of any, is refused by name (what the other passes store is
//!   `tests::ycbcr_converted`'s).
//!
//! Metal's texel is `bind::ycbcr_convert`'s in `metal2vulkan`, measured over these formats' own
//! surfaces.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::chroma_pairs::on_device::{
        bits, buffer_of, byte, library, library_of, point, run, texel_at,
    };
    use crate::tests::command::on_device::{dispatched, each_device};
    use crate::tests::draw::on_device::kernel_state;
    use crate::tests::skips::skipped;
    use crate::tests::ycbcr_render::on_device::cleared;
    use crate::{
        Buffer, Device, Error, Gap, IndexClass, MemoryClass, PixelFormat, SamplerAddressMode,
        SamplerDescriptor, SamplerMinMagFilter, StorageElementCase, Texture, TextureBacking,
        TextureDescriptor, TextureType, TextureUsage, YCbCrMatrix, YCbCrPlanesGap, YCbCrRange,
    };

    /// The bytes between rows of either plane, and the most rows a plane has.
    const PITCH: u64 = 64;
    const ROWS: u64 = 16;
    /// The chroma plane's first byte.
    const CHROMA: u64 = PITCH * ROWS;

    /// The formats read converted, each with its `_sRGB` twin and the 4:2:0 twin of its depth.
    const FORMATS: [[PixelFormat; 3]; 3] = [
        [
            PixelFormat::YCBCR84222P,
            PixelFormat::YCBCR84222PSRGB,
            PixelFormat::YCBCR84202PSRGB,
        ],
        [
            PixelFormat::YCBCR104222P,
            PixelFormat::YCBCR104222PSRGB,
            PixelFormat::YCBCR104202PSRGB,
        ],
        [
            PixelFormat::YCBCR104442P,
            PixelFormat::YCBCR104442PSRGB,
            PixelFormat::YCBCR104202PSRGB,
        ],
    ];

    /// Each range and matrix, with the `(kb, kr)` of red, green and blue.
    const CONVERSIONS: [(YCbCrRange, YCbCrMatrix, [[i32; 2]; 3]); 6] = [
        (
            YCbCrRange::Video,
            YCbCrMatrix::Bt601,
            [[-9, 13123], [-3218, -6686], [16591, 9]],
        ),
        (
            YCbCrRange::Video,
            YCbCrMatrix::Bt709,
            [[-1, 14743], [-1753, -4383], [17373, 1]],
        ),
        (
            YCbCrRange::Video,
            YCbCrMatrix::Bt2020,
            [[0, 13806], [-1540, -5349], [17614, -1]],
        ),
        (
            YCbCrRange::Full,
            YCbCrMatrix::Bt601,
            [[-8, 11483], [-2816, -5850], [14518, 8]],
        ),
        (
            YCbCrRange::Full,
            YCbCrMatrix::Bt709,
            [[-1, 12900], [-1534, -3835], [15201, 1]],
        ),
        (
            YCbCrRange::Full,
            YCbCrMatrix::Bt2020,
            [[0, 12080], [-1348, -4680], [15412, -1]],
        ),
    ];

    /// Whether `pf`'s codes are bytes, else the high ten bits of 16-bit words.
    fn bytes_of(pf: PixelFormat) -> bool {
        matches!(
            pf,
            PixelFormat::YCBCR84222P
                | PixelFormat::YCBCR84222PSRGB
                | PixelFormat::YCBCR84202P
                | PixelFormat::YCBCR84202PSRGB
                | PixelFormat::RGB84202P
        )
    }

    /// Code `k` of the surface, 8 or 10 bits of noise.
    fn code(pf: PixelFormat, k: u32) -> u32 {
        let high = u32::from(byte(2 * k));
        match bytes_of(pf) {
            true => high,
            false => high << 2 | u32::from(byte(2 * k + 1)) >> 6,
        }
    }

    /// Luma code `(x, y)`, and code `c` (0 Cb, 1 Cr) of chroma pair `(x, y)`.
    fn luma(pf: PixelFormat, x: u32, y: u32) -> u32 {
        code(pf, y * 64 + x)
    }
    fn chroma(pf: PixelFormat, x: u32, y: u32, c: u32) -> u32 {
        code(pf, 4096 + y * 64 + 2 * x + c)
    }

    /// A surface's bytes, each luma code [`luma`]'s and each chroma code `pair`'s, a pair of codes
    /// at every place the pitch holds.
    fn surface(pf: PixelFormat, pair: impl Fn(u32, u32, u32) -> u32) -> Vec<u8> {
        let mut bytes = vec![0xee; (CHROMA + PITCH * ROWS) as usize];
        let width = if bytes_of(pf) { 1 } else { 2 };
        let mut put = |at: u64, code: u32| {
            let at = at as usize;
            match width {
                1 => bytes[at] = code as u8,
                _ => bytes[at..at + 2].copy_from_slice(&((code as u16) << 6).to_le_bytes()),
            }
        };
        for y in 0..ROWS as u32 {
            for x in 0..PITCH as u32 / width {
                let at = u64::from(y) * PITCH + u64::from(x * width);
                put(at, luma(pf, x, y));
                put(CHROMA + at, pair(x / 2, y, x % 2));
            }
        }
        bytes
    }

    /// A texture of `pf` and `usage` over `buffer` at index 1.
    fn planes(
        buffer: &Buffer,
        pf: PixelFormat,
        [width, height]: [u32; 2],
        usage: TextureUsage,
        conversion: (YCbCrRange, YCbCrMatrix),
    ) -> Result<Texture, Error> {
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, width, height);
        d.usage = usage;
        buffer.new_ycbcr_texture(&d, Some(1), [(0, PITCH), (CHROMA, PITCH)], conversion)
    }

    /// Metal's codes of texel `(x, y)` of a texture `width` texels wide: `Y`, and `Cb` and `Cr`
    /// of a 4:2:2 format `(3 a + b + 2) >> 2` of the row's nearer pair `a` and the farther `b`, the
    /// one after it for an odd `x` and before it for an even one, clamped to the plane, and of a
    /// 4:4:4 one the texel's own.
    fn codes(pf: PixelFormat, width: u32, x: u32, y: u32) -> [u32; 3] {
        let filtered = |c| {
            if matches!(pf, PixelFormat::YCBCR104442P) {
                return chroma(pf, x, y, c);
            }
            let near = x / 2;
            let far = match x % 2 {
                1 => (near + 1).min(width.div_ceil(2) - 1),
                _ => near.saturating_sub(1),
            };
            (3 * chroma(pf, near, y, c) + chroma(pf, far, y, c) + 2) >> 2
        };
        [luma(pf, x, y), filtered(0), filtered(1)]
    }

    /// Metal's texel of codes `[y, cb, cr]` of `pf` under one of [`CONVERSIONS`]: the codes
    /// counted as 10-bit, the luma term `9576 (Y - 64)` of video range or `256 floor((32768 Y +
    /// m / 2) / m)` of full range for codes up to `m`, and each channel `clamp((L + kb (Cb - 512)
    /// + kr (Cr - 512) + 2048) >> 12, 0, 2048) / 2048`; alpha 1.
    fn converted(
        pf: PixelFormat,
        (range, rows): (YCbCrRange, [[i32; 2]; 3]),
        [y, cb, cr]: [u32; 3],
    ) -> [f32; 4] {
        let (up, most) = if bytes_of(pf) { (2, 255) } else { (0, 1023) };
        let l = match range {
            YCbCrRange::Video => 9576 * ((y << up) as i32 - 64),
            _ => 256 * ((32768 * y + most / 2) / most) as i32,
        };
        let (cb, cr) = ((cb << up) as i32 - 512, (cr << up) as i32 - 512);
        let [r, g, b] = rows
            .map(|[kb, kr]| ((l + kb * cb + kr * cr + 2048) >> 12).clamp(0, 2048) as f32 / 2048.0);
        [r, g, b, 1.0]
    }

    /// Whether `device` holds a texture as its planes; a skip is said.
    fn holds(name: &str, device: &Device) -> bool {
        let holds = device.core().translator.profile().second_planes();
        if !holds {
            skipped(name, "no second-plane array");
        }
        holds
    }

    /// A linear sample at a texel's centre filters each plane there: the luma plane to the texel's
    /// own code and the chroma to its filtered pair, each within the device's filter fraction, a
    /// 256th of the codes' span, and the pair before Metal's rounding.
    const LINEAR: f32 = 0.02;

    /// Reads, nearest samples and gathers of every texel are Metal's exactly, whichever axis of the
    /// chroma plane is halved, under every range and matrix, of an even and an odd size.
    #[test]
    fn every_device_reads_the_planes_of_each_subsampling_as_metal_does() {
        let swizzled = library();
        each_device(|name, _, device| {
            if !holds(name, &device) {
                return;
            }
            let _textures =
                (device.grant_indices(IndexClass::Texture, 1, 1)).expect("a texture's index");
            let _samplers =
                (device.grant_indices(IndexClass::Sampler, 1, 2)).expect("two samplers' indices");
            let nearest = device
                .new_sampler_state(&SamplerDescriptor::new(), 1)
                .expect("a nearest sampler");
            let mut d = SamplerDescriptor::new();
            d.min_filter = SamplerMinMagFilter::Linear;
            d.mag_filter = SamplerMinMagFilter::Linear;
            let linear = device.new_sampler_state(&d, 2).expect("a linear sampler");
            let [read, sample, gather] = ["fpv_swz_read", "fpv_swz_sample", "fpv_swz_gather_y"]
                .map(|entry| kernel_state(&device, &swizzled, entry));
            for [pf, ..] in FORMATS {
                let bytes = surface(pf, |x, y, c| chroma(pf, x, y, c));
                let buffer = buffer_of(name, &device, MemoryClass::Shared, &bytes);
                let mut worst = 0.0f32;
                for (range, matrix, rows) in CONVERSIONS {
                    for [width, height] in [[12, 6], [13, 5]] {
                        let label = format!("{name}: {pf:?} {width}x{height} {range:?} {matrix:?}");
                        let usage = TextureUsage::SHADER_READ;
                        let texture = planes(&buffer, pf, [width, height], usage, (range, matrix))
                            .unwrap_or_else(|error| panic!("{label}: {error}"));
                        let texel = |x, y| converted(pf, (range, rows), codes(pf, width, x, y));
                        let at: Vec<(u32, u32)> = (0..height)
                            .flat_map(|y| (0..width).map(move |x| (x, y)))
                            .collect();
                        let place = |x: f32, y: f32| point(x / width as f32, y / height as f32);
                        let texels: Vec<_> = at.iter().map(|&(x, y)| texel_at(x, y)).collect();
                        let centres: Vec<_> = (at.iter())
                            .map(|&(x, y)| place(x as f32 + 0.5, y as f32 + 0.5))
                            .collect();
                        let got = run(&label, &device, (&read, &texture, &nearest), &texels);
                        let near = run(&label, &device, (&sample, &texture, &nearest), &centres);
                        let mixed = run(&label, &device, (&sample, &texture, &linear), &centres);
                        for (i, &(x, y)) in at.iter().enumerate() {
                            let want = texel(x, y);
                            assert_eq!(bits(got[i]), bits(want), "{label}: read ({x}, {y})");
                            assert_eq!(bits(near[i]), bits(want), "{label}: nearest ({x}, {y})");
                            for (got, want) in mixed[i].iter().zip(want) {
                                worst = worst.max((got - want).abs());
                            }
                        }
                        let corners: Vec<(u32, u32)> = (at.iter().copied())
                            .filter(|&(x, y)| x + 1 < width && y + 1 < height)
                            .collect();
                        let points: Vec<_> = (corners.iter())
                            .map(|&(x, y)| place((x + 1) as f32, (y + 1) as f32))
                            .collect();
                        let got = run(&label, &device, (&gather, &texture, &linear), &points);
                        for (got, &(x, y)) in got.iter().zip(&corners) {
                            let green = |x, y| texel(x, y)[1];
                            let want = [
                                green(x, y + 1),
                                green(x + 1, y + 1),
                                green(x + 1, y),
                                green(x, y),
                            ];
                            assert_eq!(bits(*got), bits(want), "{label}: gather ({x}, {y})");
                        }
                    }
                }
                println!("PROBE {name}: {pf:?}: a linear sample at a centre within {worst}");
                assert!(worst <= LINEAR, "{name}: {pf:?}: {worst}");
            }
        });
    }

    /// The most a linear sample at a texel's centre may be off Metal's texel where both axes of the
    /// chroma plane are halved: the filter's fractions, a 256th off on each of them.
    const ODD_LINEAR: f32 = 0.03;

    /// A linear sample at each texel's centre of a texture of an odd size whose chroma plane is
    /// halved is Metal's texel there, its chroma that texel's own, to the last column and row,
    /// under a clamp to the edge, a repeat, which these formats clamp, and a border mode: the
    /// chroma plane reaches past an odd size, and its coordinate is not the luma's.
    #[test]
    fn every_device_samples_a_halved_chroma_plane_of_an_odd_size_at_its_own_texels() {
        // Each format, and whether its chroma plane's rows are halved too.
        const HALVED: [(PixelFormat, bool); 6] = [
            (PixelFormat::YCBCR84202P, true),
            (PixelFormat::YCBCR104202P, true),
            (PixelFormat::RGB84202P, true),
            (PixelFormat::RGB104202P, true),
            (PixelFormat::YCBCR84222P, false),
            (PixelFormat::YCBCR104222P, false),
        ];
        let swizzled = library();
        each_device(|name, _, device| {
            if !holds(name, &device) {
                return;
            }
            let _textures =
                (device.grant_indices(IndexClass::Texture, 1, 1)).expect("a texture's index");
            let _samplers =
                (device.grant_indices(IndexClass::Sampler, 1, 3)).expect("three samplers' indices");
            let samplers = [
                SamplerAddressMode::ClampToEdge,
                SamplerAddressMode::Repeat,
                SamplerAddressMode::ClampToZero,
            ]
            .into_iter()
            .zip(1..)
            .map(|(mode, index)| {
                let mut d = SamplerDescriptor::new();
                d.min_filter = SamplerMinMagFilter::Linear;
                d.mag_filter = SamplerMinMagFilter::Linear;
                (d.s_address_mode, d.t_address_mode) = (mode, mode);
                let sampler = device
                    .new_sampler_state(&d, index)
                    .expect("a linear sampler");
                (mode, sampler)
            })
            .collect::<Vec<_>>();
            let sample = kernel_state(&device, &swizzled, "fpv_swz_sample");
            let (range, matrix, rows) = CONVERSIONS[0];
            for (pf, rows_halved) in HALVED {
                let bytes = surface(pf, |x, y, c| chroma(pf, x, y, c));
                let buffer = buffer_of(name, &device, MemoryClass::Shared, &bytes);
                for [width, height] in [[13, 5], [7, 6], [6, 7], [3, 3], [1, 1]] {
                    let label = format!("{name}: {pf:?} {width}x{height}");
                    let usage = TextureUsage::SHADER_READ;
                    let texture = planes(&buffer, pf, [width, height], usage, (range, matrix))
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    // The nearer pair of an axis and the farther one, clamped to `n` texels'.
                    let pair = |t: u32, n: u32| match t % 2 {
                        1 => [t / 2, (t / 2 + 1).min(n.div_ceil(2) - 1)],
                        _ => [t / 2, (t / 2).saturating_sub(1)],
                    };
                    let filtered = |x: u32, y: u32, c: u32| {
                        let [near, far] = pair(x, width);
                        let row = |y| 3 * chroma(pf, near, y, c) + chroma(pf, far, y, c);
                        match rows_halved {
                            true => {
                                let [close, off] = pair(y, height);
                                (3 * row(close) + row(off) + 8) >> 4
                            }
                            false => (row(y) + 2) >> 2,
                        }
                    };
                    let texel = |x, y| {
                        let codes = [luma(pf, x, y), filtered(x, y, 0), filtered(x, y, 1)];
                        match pf {
                            PixelFormat::RGB84202P | PixelFormat::RGB104202P => {
                                let most = if bytes_of(pf) { 255.0 } else { 1023.0 };
                                let [y, cb, cr] = codes.map(|code| code as f32 / most);
                                [cr, y, cb, 1.0]
                            }
                            _ => converted(pf, (range, rows), codes),
                        }
                    };
                    let at: Vec<(u32, u32)> = (0..height)
                        .flat_map(|y| (0..width).map(move |x| (x, y)))
                        .collect();
                    let centres: Vec<_> = (at.iter())
                        .map(|&(x, y)| {
                            let of = |t: u32, n: u32| (t as f32 + 0.5) / n as f32;
                            point(of(x, width), of(y, height))
                        })
                        .collect();
                    for (mode, sampler) in &samplers {
                        let got = run(&label, &device, (&sample, &texture, sampler), &centres);
                        for (got, &(x, y)) in got.iter().zip(&at) {
                            let want = texel(x, y);
                            let off = (got.iter().zip(want))
                                .map(|(got, want)| (got - want).abs())
                                .fold(0.0, f32::max);
                            assert!(
                                off <= ODD_LINEAR,
                                "{label} {mode:?} ({x}, {y}): {got:?} against {want:?}"
                            );
                        }
                    }
                }
            }
        });
    }

    /// A twin's texels go through the sRGB curve: over one chroma pair throughout, which every
    /// subsampling reads alike, they are the 4:2:0 twin's of the same depth, and not the base
    /// format's.
    #[test]
    fn every_device_reads_a_twin_of_each_subsampling_through_the_curve() {
        let swizzled = library();
        let (width, height) = (12, 6);
        let conversion = (YCbCrRange::Video, YCbCrMatrix::Bt709);
        each_device(|name, _, device| {
            if !holds(name, &device) {
                return;
            }
            let _textures =
                (device.grant_indices(IndexClass::Texture, 1, 1)).expect("a texture's index");
            let _samplers =
                (device.grant_indices(IndexClass::Sampler, 1, 1)).expect("a sampler's index");
            let nearest = device
                .new_sampler_state(&SamplerDescriptor::new(), 1)
                .expect("a nearest sampler");
            let read = kernel_state(&device, &swizzled, "fpv_swz_read");
            let at: Vec<_> = (0..height)
                .flat_map(|y| (0..width).map(move |x| texel_at(x, y)))
                .collect();
            for [base, twin, whole] in FORMATS {
                let bytes = surface(base, |_, _, c| match bytes_of(base) {
                    true => [100, 150][c as usize],
                    false => [402, 601][c as usize],
                });
                let buffer = buffer_of(name, &device, MemoryClass::Shared, &bytes);
                let read_of = |pf: PixelFormat| {
                    let usage = TextureUsage::SHADER_READ;
                    let texture = planes(&buffer, pf, [width, height], usage, conversion)
                        .unwrap_or_else(|error| panic!("{name}: {pf:?}: {error}"));
                    let got = run(name, &device, (&read, &texture, &nearest), &at);
                    got.into_iter().map(bits).collect::<Vec<_>>()
                };
                let (plain, encoded, want) = (read_of(base), read_of(twin), read_of(whole));
                assert_eq!(encoded, want, "{name}: {twin:?} against {whole:?}");
                assert_ne!(encoded, plain, "{name}: {twin:?} against {base:?}");
            }
        });
    }

    /// A kernel's write at a slot into any of them is refused by name, in place of being left out
    /// as a 4:2:0 texture's is on Metal, and no byte of the surface changes.
    #[test]
    fn every_device_refuses_a_kernels_write_into_the_planes_of_each_subsampling() {
        let storage = library_of("rrp_swizzled_storage");
        let conversion = (YCbCrRange::Video, YCbCrMatrix::Bt709);
        each_device(|name, _, device| {
            if !holds(name, &device) {
                return;
            }
            let _textures =
                (device.grant_indices(IndexClass::Texture, 1, 1)).expect("a texture's index");
            let write = kernel_state(&device, &storage, "rrp_sw_write_f");
            let out = buffer_of(name, &device, MemoryClass::Shared, &[0; 256]);
            for pf in FORMATS.into_iter().flat_map(|[base, twin, _]| [base, twin]) {
                let bytes = surface(pf, |x, y, c| chroma(pf, x, y, c));
                let buffer = buffer_of(name, &device, MemoryClass::Shared, &bytes);
                for usage in [
                    TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
                    TextureUsage::empty(),
                ] {
                    let texture = planes(&buffer, pf, [2, 2], usage, conversion)
                        .unwrap_or_else(|error| panic!("{name}: {pf:?} of {usage:?}: {error}"));
                    let mut answer = Ok(());
                    dispatched("a write into planes", &device, &write, |encoder| {
                        encoder.set_texture(Some(&texture), 0)?;
                        for index in [0, 1] {
                            encoder.set_buffer(Some(&out), 0, index)?;
                        }
                        answer = encoder.dispatch_threadgroups([1, 1, 1], [2, 2, 1]);
                        Ok(())
                    });
                    let refused = matches!(
                        &answer,
                        Err(Error::Unsupported(Gap::StorageElement {
                            slot: Some(0),
                            pixel_format,
                            case: StorageElementCase::Absent,
                            backing: TextureBacking::Buffer,
                        })) if *pixel_format == pf
                    );
                    assert!(refused, "{name}: {pf:?} of {usage:?}: {answer:?}");
                }
                let held = buffer.contents().expect("a Shared buffer");
                // SAFETY: the Shared buffer holds as many bytes and every dispatch finished.
                let held =
                    unsafe { std::slice::from_raw_parts(held.as_ptr().cast::<u8>(), bytes.len()) };
                assert_eq!(held, bytes, "{name}: {pf:?}");
            }
        });
    }

    /// Each 4:2:2 one is made for rendering, an odd size included, as Metal makes a converted 4:2:0
    /// one, and a pass into one of an odd width, or into an `_sRGB` twin of any size, is refused by
    /// name at its start.
    #[test]
    fn every_device_refuses_a_pass_into_a_422_texture_of_an_odd_width_and_a_twin() {
        let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt709);
        each_device(|name, _, device| {
            if !holds(name, &device) {
                return;
            }
            let _textures =
                (device.grant_indices(IndexClass::Texture, 1, 1)).expect("a texture's index");
            let queue = device.new_command_queue(1).expect("a queue");
            for (pf, twin) in [
                (PixelFormat::YCBCR84222P, false),
                (PixelFormat::YCBCR84222PSRGB, true),
                (PixelFormat::YCBCR104222P, false),
                (PixelFormat::YCBCR104222PSRGB, true),
            ] {
                let bytes = surface(pf, |x, y, c| chroma(pf, x, y, c));
                let buffer = buffer_of(name, &device, MemoryClass::Shared, &bytes);
                for size in [[8, 4], [7, 5], [7, 4], [8, 5]] {
                    for usage in [
                        TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET,
                        TextureUsage::empty(),
                    ] {
                        let texture =
                            planes(&buffer, pf, size, usage, conversion).unwrap_or_else(|error| {
                                panic!("{name}: {pf:?} {size:?} of {usage:?}: {error}")
                            });
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let answer = command_buffer
                            .render_command_encoder(&cleared(&texture))
                            .map(|encoder| encoder.end_encoding());
                        let gap = Gap::YCbCrPlanes {
                            pixel_format: pf,
                            cause: YCbCrPlanesGap::RenderTarget,
                        };
                        let refused = matches!(&answer, Err(Error::Unsupported(g)) if *g == gap);
                        // A device whose planes' linear tiling takes no store refuses that.
                        let unstored = Gap::YCbCrPlanes {
                            pixel_format: pf,
                            cause: YCbCrPlanesGap::LinearStorage,
                        };
                        let begun = answer.is_ok()
                            || matches!(&answer, Err(Error::Unsupported(g)) if *g == unstored);
                        assert_eq!(
                            (refused, begun),
                            (twin || size[0] % 2 == 1, !twin && size[0] % 2 == 0),
                            "{name}: {pf:?} {size:?} of {usage:?}: {answer:?}"
                        );
                    }
                }
            }
        });
    }
}

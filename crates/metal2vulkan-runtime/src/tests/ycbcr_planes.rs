//! The two planes a two-plane texture held as its planes reads, under a device cfg, on every
//! device of the cfg's kind: its luma plane as an `R16Unorm` or `R8Unorm` texture and its chroma
//! plane as an `RG16Unorm` or `RG8Unorm` one, both over one Shared buffer, each the device's linear image in the buffer's bytes where
//! the device takes it in place.
//!
//! The probe, at two layouts of 10-bit codes: a 4K `x420` surface's (3840 x 2160 luma codes, rows
//! 7680 bytes apart, and 1920 x 1080 chroma pairs at the same pitch directly below them), and a
//! small one at the device's pitch for each plane, the chroma plane at its linear image's memory
//! alignment, each code a 10-bit code in the high bits of its 16-bit word, as `x420` holds it; and
//! at three of byte codes, `R8Unorm` and `RG8Unorm` planes at the offsets and pitches of the
//! surfaces a consumer's textures were met over (`byte_surfaces`). Each plane
//! is asked whether it lies in place (`Buffer::texture_copy_cause`), made in place alone where it
//! does (no copy counted, then or at its sampling) and otherwise in the form `Buffer::new_texture`
//! makes (its counted copy, of the cause it answered), and sampled through a linear filter
//! clamping to the edge by the harness's `sample_up`: the surfaces' planes at the centres of 8 x 8
//! texels, between four codes each, the small ones at twice their size, a quarter of a texel off
//! each code's centre. Each lane is compared with the bilinear filter of the codes' values, within
//! 1/256 or one and a half of the plane's codes, and the lanes the plane lacks with 0 and 1. A `PROBE` line prints each plane's form and its largest
//! difference, in the plane's codes.
//!
//! Such a texture over a Managed buffer with a device copy, its chroma plane at a pitch no linear
//! image takes: each of Metal's Managed events reaches both planes, the texture's making, the GPU's
//! write of the buffer, `didModifyData` and a synchronize of the texture.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::chroma_pairs::on_device::byte;
    use crate::tests::command::on_device::{
        dispatched, dispatched_on, each_device, each_device_in_both_forms, ran,
    };
    use crate::tests::draw::on_device::{kernel_state, put, texels_of};
    use crate::tests::skips::{other_form, skipped};
    use crate::texture::TextureObject;
    use crate::{
        Buffer, CommandQueue, ComputePipelineDescriptor, ComputePipelineState, Device,
        FunctionDescriptor, HostBytes, IndexClass, Library, MemoryClass, NumberedSampler,
        PixelFormat, Region, SamplerState, StageSource, Texture, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

    /// The index `sample_up`'s constexpr sampler takes.
    const CONSTEXPR: u32 = 2;

    /// The buffers' offset in their blocks: a multiple of every linear image's memory alignment.
    const AT: u64 = 65_536;

    /// The harness's library.
    fn library() -> Library {
        Library::from_air(&llvm_assemble(&fixtures_dir().join("harness/workloads.ll")))
            .expect("the library")
    }

    /// The state of the harness's `sample_up`: its constexpr sampler at [`CONSTEXPR`], its
    /// texture write's sampler at 0.
    fn up_state(name: &str, device: &Device, library: &Library) -> ComputePipelineState {
        let function = library.function("sample_up").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = device
            .new_compute_pipeline_state(&descriptor, |samplers| {
                let up = matches!(
                    samplers,
                    [NumberedSampler::Constexpr(_), NumberedSampler::Write]
                );
                assert!(up, "{name}: {samplers:?}");
                Ok(vec![CONSTEXPR, 0])
            })
            .unwrap_or_else(|error| panic!("{name}: sample_up: {error}"));
        (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: sample_up: {error}"));
        state
    }

    /// One plane of a surface: its format, its texels across and down, and where its rows lie in
    /// the surface's buffer.
    struct Plane {
        what: &'static str,
        format: PixelFormat,
        size: (u32, u32),
        offset: u64,
        bytes_per_row: u64,
    }

    impl Plane {
        /// The codes a texel holds: one luma code, or a Cb and a Cr code.
        fn channels(&self) -> u32 {
            match self.format {
                PixelFormat::R16Unorm | PixelFormat::R8Unorm => 1,
                _ => 2,
            }
        }

        /// Whether a code is a byte (`420f`, `444f`), else the high 10 bits of a 16-bit word
        /// (`x420`).
        fn bytes(&self) -> bool {
            matches!(self.format, PixelFormat::R8Unorm | PixelFormat::RG8Unorm)
        }

        /// The largest code: 255 of a byte, 1023 of 10 bits.
        fn top(&self) -> u16 {
            match self.bytes() {
                true => 255,
                false => 1023,
            }
        }

        /// The byte past its last texel.
        fn end(&self) -> u64 {
            let (width, height) = self.size;
            let word = 2 - u32::from(self.bytes());
            self.offset
                + u64::from(height - 1) * self.bytes_per_row
                + u64::from(width * word * self.channels())
        }

        fn descriptor(&self) -> TextureDescriptor {
            let (width, height) = self.size;
            let mut d = TextureDescriptor::new(TextureType::Type2D, self.format, width, height);
            d.usage = TextureUsage::SHADER_READ;
            d
        }

        /// Channel `c`'s code at texel `(x, y)`: a hash of them and the plane's format.
        fn code(&self, x: u32, y: u32, c: u32) -> u16 {
            let plane = self.channels() * 2 + c;
            let mut h = x.wrapping_mul(0x9e37_79b1)
                ^ y.wrapping_mul(0x85eb_ca77)
                ^ plane.wrapping_mul(0xc2b2_ae3d);
            h ^= h >> 15;
            h = h.wrapping_mul(0x2c1b_3c6d);
            h ^= h >> 12;
            (h as u16) & self.top()
        }

        /// The value a device reads of channel `c` at texel `(x, y)`: its byte as unorm, or its
        /// code in the high bits of a 16-bit unorm word.
        fn value(&self, x: u32, y: u32, c: u32) -> f64 {
            match self.bytes() {
                true => f64::from(self.code(x, y, c)) / 255.0,
                false => f64::from(self.code(x, y, c) << 6) / 65535.0,
            }
        }

        /// The value of one code's step.
        fn step(&self) -> f64 {
            match self.bytes() {
                true => 1.0 / 255.0,
                false => 64.0 / 65535.0,
            }
        }

        /// Writes every code into `buffer`'s bytes.
        fn fill(&self, buffer: &Buffer) {
            let base = buffer.contents().expect("a Shared buffer").as_ptr();
            let (width, height) = self.size;
            let channels = self.channels();
            for y in 0..height {
                let row: Vec<u8> = (0..width)
                    .flat_map(|x| (0..channels).map(move |c| (x, c)))
                    .flat_map(|(x, c)| {
                        let code = self.code(x, y, c);
                        match self.bytes() {
                            true => vec![code as u8],
                            false => (code << 6).to_le_bytes().to_vec(),
                        }
                    })
                    .collect();
                let at = self.offset + u64::from(y) * self.bytes_per_row;
                // SAFETY: the buffer is Shared and mapped, at least `self.end()` bytes long, and
                // no command reaches it yet.
                unsafe {
                    std::ptr::copy_nonoverlapping(row.as_ptr(), base.add(at as usize), row.len());
                }
            }
        }

        /// The bilinear filter of channel `c` at the normalized point `(u, v)`, clamping to the
        /// edge.
        fn filtered(&self, u: f64, v: f64, c: u32) -> f64 {
            let (width, height) = self.size;
            let taps = |t: f64, n: u32| {
                let s = t * f64::from(n) - 0.5;
                let i = s.floor();
                let clamp = |k: f64| k.clamp(0.0, f64::from(n - 1)) as u32;
                (clamp(i), clamp(i + 1.0), s - i)
            };
            let ((x0, x1, fx), (y0, y1, fy)) = (taps(u, width), taps(v, height));
            let row = |y| self.value(x0, y, c) * (1.0 - fx) + self.value(x1, y, c) * fx;
            row(y0) * (1.0 - fy) + row(y1) * fy
        }
    }

    /// An `RGBA32Float` texture `sample_up` writes, at `index`.
    fn output(name: &str, device: &Device, (width, height): (u32, u32), index: u32) -> Texture {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Float, width, height);
        d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        (device.new_texture(&d, Some(index))).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// `sample_up` of `plane` into `out`, `size` texels, in a command buffer of its own: `out`'s
    /// texels, four `f32`s each.
    fn sampled(
        name: &str,
        (queue, up): (&CommandQueue, &ComputePipelineState),
        plane: &Texture,
        out: &Texture,
        (width, height): (u32, u32),
    ) -> Vec<f32> {
        dispatched_on(name, queue, up, |encoder| {
            encoder.set_texture(Some(plane), 0)?;
            encoder.set_texture(Some(out), 1)?;
            encoder.dispatch_threads([width, height, 1], [4, 4, 1])
        });
        texels_of(out, 0, 0, (width * height * 16) as usize)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }

    /// Makes `plane` over `buffer` in the form the device answers, samples it into `size` texels
    /// and compares each lane: the form (`None` in place, else the copy's cause) and the largest
    /// difference in the plane's codes.
    fn probe(
        name: &str,
        (device, queue, up): (&Device, &CommandQueue, &ComputePipelineState),
        (buffer, plane): (&Buffer, &Plane),
        size: (u32, u32),
        index: u32,
    ) -> (Option<crate::counters::OverCause>, f64) {
        let label = format!("{name}: {}", plane.what);
        let d = plane.descriptor();
        let answer = (buffer.texture_copy_cause(&d, plane.offset, plane.bytes_per_row))
            .unwrap_or_else(|error| panic!("{label}: the answer: {error}"));
        let copies = || device.counters().metrics().over_copies;
        let before = copies();
        let texture = match answer {
            None => buffer.new_texture_in_place(&d, Some(index), plane.offset, plane.bytes_per_row),
            Some(_) => buffer.new_texture(&d, Some(index), plane.offset, plane.bytes_per_row),
        }
        .unwrap_or_else(|error| panic!("{label}: the texture: {error}"));
        let made = texture.copied_over().map(|(_, copy)| copy.kind.cause);
        assert_eq!(made, answer, "{label}: the form made against the answer");
        let out = output(&label, device, size, index + 1);
        let got = sampled(&label, (queue, up), &texture, &out, size);
        if answer.is_none() {
            assert_eq!(copies(), before, "{label}: in place, nothing is copied");
        }
        let (width, height) = size;
        // A device's filter of byte codes may round to the code beside the exact mean.
        let tolerance = (1.0f64 / 256.0).max(1.5 * plane.step());
        let mut worst = 0.0f64;
        for y in 0..height {
            for x in 0..width {
                let u = (f64::from(x) + 0.5) / f64::from(width);
                let v = (f64::from(y) + 0.5) / f64::from(height);
                let lanes = &got[(4 * (y * width + x)) as usize..][..4];
                for c in 0..4 {
                    let want = match c {
                        c if c < plane.channels() => plane.filtered(u, v, c),
                        3 => 1.0,
                        _ => 0.0,
                    };
                    let off = (f64::from(lanes[c as usize]) - want).abs();
                    assert!(
                        off <= tolerance,
                        "{label}: texel ({x}, {y}) lane {c}: {} against {want}",
                        lanes[c as usize]
                    );
                    worst = worst.max(off);
                }
            }
        }
        (answer, worst / plane.step())
    }

    /// A Shared buffer of `len` bytes at [`AT`] in a block of its own.
    fn buffer(name: &str, device: &Device, len: u64) -> Buffer {
        let block = (device.take_block(MemoryClass::Shared, AT + len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (device.new_buffer(block.id, AT, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The byte-code surfaces a consumer's textures were met over, each plane at its offset and
    /// pitch: a 1024 x 1024 `420f` surface's (`RGB8_420_2P`), a 512 x 512 `444f` one's
    /// (`RGB8_444_2P`) and a 3840 x 2160 `444f` one's (`YCBCR8_444_2P`), luma and then chroma.
    fn byte_surfaces() -> [[Plane; 2]; 3] {
        let plane = |what, format, size, offset, bytes_per_row| Plane {
            what,
            format,
            size,
            offset,
            bytes_per_row,
        };
        let (luma, chroma) = (PixelFormat::R8Unorm, PixelFormat::RG8Unorm);
        [
            [
                plane("1024 420f luma", luma, (1024, 1024), 0, 1024),
                plane("1024 420f chroma", chroma, (512, 512), 1_048_576, 1024),
            ],
            [
                plane("512 444f luma", luma, (512, 512), 0, 512),
                plane("512 444f chroma", chroma, (512, 512), 262_144, 1024),
            ],
            [
                plane("4K 444f luma", luma, (3840, 2160), 0, 4096),
                plane("4K 444f chroma", chroma, (3840, 2160), 10_485_760, 8192),
            ],
        ]
    }

    #[test]
    fn every_device_samples_a_two_plane_surface_s_planes_through_a_linear_filter() {
        let library = library();
        each_device(|name, _, device| {
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 32)).expect("a grant");
            let _sampler =
                (device.grant_indices(IndexClass::Sampler, CONSTEXPR, 1)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let up = up_state(name, &device, &library);
            let run = (&device, &queue, &up);
            let align = |format| {
                (device.minimum_linear_texture_alignment(format))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
            };

            // A 4K `x420` surface: both planes at 7680 bytes a row, the chroma rows directly
            // below the luma's.
            let luma = Plane {
                what: "4K x420 luma",
                format: PixelFormat::R16Unorm,
                size: (3840, 2160),
                offset: 0,
                bytes_per_row: 7680,
            };
            let chroma = Plane {
                what: "4K x420 chroma",
                format: PixelFormat::RG16Unorm,
                size: (1920, 1080),
                offset: luma.end(),
                bytes_per_row: 7680,
            };
            // A small surface at the device's pitch for each plane, the chroma plane at its
            // linear image's memory alignment.
            let small_luma = Plane {
                what: "small luma",
                format: PixelFormat::R16Unorm,
                size: (16, 8),
                offset: 0,
                bytes_per_row: 32u64.next_multiple_of(align(PixelFormat::R16Unorm)),
            };
            let mut small_chroma = Plane {
                what: "small chroma",
                format: PixelFormat::RG16Unorm,
                size: (8, 4),
                offset: 0,
                bytes_per_row: 32u64.next_multiple_of(align(PixelFormat::RG16Unorm)),
            };
            let memory = (device.linear_memory_alignment(&small_chroma.descriptor()))
                .expect("a linear image");
            small_chroma.offset = small_luma.end().next_multiple_of(memory);
            let [nv12, yuv444, yuv444_4k] = byte_surfaces();

            let mut index = first;
            for (luma, chroma, out) in [
                (&luma, &chroma, [(8, 8), (8, 8)]),
                (&small_luma, &small_chroma, [(32, 16), (16, 8)]),
                (&nv12[0], &nv12[1], [(8, 8), (8, 8)]),
                (&yuv444[0], &yuv444[1], [(8, 8), (8, 8)]),
                (&yuv444_4k[0], &yuv444_4k[1], [(8, 8), (8, 8)]),
            ] {
                let surface = buffer(name, &device, chroma.end());
                luma.fill(&surface);
                chroma.fill(&surface);
                for (plane, size) in [(luma, out[0]), (chroma, out[1])] {
                    let (form, worst) = probe(name, run, (&surface, plane), size, index);
                    index += 2;
                    println!(
                        "PROBE ycbcr-planes {name}: {} {:?} {}x{} at {}, rows {} apart: {}, \
                         linear samples within {worst:.4} of a code",
                        plane.what,
                        plane.format,
                        plane.size.0,
                        plane.size.1,
                        plane.offset,
                        plane.bytes_per_row,
                        match form {
                            None => "in place".to_string(),
                            Some(cause) => format!("copied for {cause:?}"),
                        }
                    );
                }
            }
        });
    }

    /// Make `YCBCR10_420_2P` and `RGB10_420_2P` textures over a 4K `x420` surface,
    /// `RGB8_420_2P` and `YCBCR8_420_2P` over a 1024 x 1024 `420f` surface, `RGB8_444_2P` over
    /// a 512 x 512 `444f` surface and `YCBCR8_444_2P` over a 3840 x 2160 `444f` surface.
    /// Each plane stays in place where the plane's own format does, with nothing copied at
    /// creation. The texture answers its format and its word carries the surface's range
    /// and matrix, as a view's in its own format and in its sRGB twin does,
    /// over the same planes. The host's copies move the luma plane's codes, in the surface's bytes.
    /// A view in any other format or of another type is refused, as is creation on a device
    /// whose limits hold no second-plane array.
    #[test]
    fn a_two_plane_surface_s_texture_lies_in_its_planes_and_answers_its_format() {
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        each_device(|name, _, device| {
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 12)).expect("a grant");
            let luma = Plane {
                what: "4K x420 luma",
                format: PixelFormat::R16Unorm,
                size: (3840, 2160),
                offset: 0,
                bytes_per_row: 7680,
            };
            let chroma = Plane {
                what: "4K x420 chroma",
                format: PixelFormat::RG16Unorm,
                size: (1920, 1080),
                offset: luma.end(),
                bytes_per_row: 7680,
            };
            let [nv12, yuv444, yuv444_4k] = byte_surfaces();
            let full_601 = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let cases = [
                (
                    PixelFormat::YCBCR104202P,
                    [&luma, &chroma],
                    (YCbCrRange::Video, YCbCrMatrix::Bt709),
                ),
                (
                    PixelFormat::RGB104202P,
                    [&luma, &chroma],
                    (YCbCrRange::Video, YCbCrMatrix::Bt2020),
                ),
                (PixelFormat::RGB84202P, [&nv12[0], &nv12[1]], full_601),
                (PixelFormat::YCBCR84202P, [&nv12[0], &nv12[1]], full_601),
                (PixelFormat::RGB84442P, [&yuv444[0], &yuv444[1]], full_601),
                (
                    PixelFormat::YCBCR84442P,
                    [&yuv444_4k[0], &yuv444_4k[1]],
                    full_601,
                ),
            ];
            for (at, (pf, [luma, chroma], conversion)) in (first..).zip(cases) {
                made(name, &device, at, pf, [luma, chroma], conversion);
            }
        });
    }

    /// A texture of `pf` made at index `at` over a surface of planes `luma` and `chroma` and of
    /// `conversion`, checked as [`a_two_plane_surface_s_texture_lies_in_its_planes_and_answers_its_format`]
    /// states.
    fn made(
        name: &str,
        device: &Device,
        at: u32,
        pf: PixelFormat,
        [luma, chroma]: [&Plane; 2],
        conversion: (
            metal2vulkan::metal::format::YCbCrRange,
            metal2vulkan::metal::format::YCbCrMatrix,
        ),
    ) {
        use crate::error::{Error, Gap, Refusal, YCbCrPlanesGap};
        use metal2vulkan::metal::resource_word::TextureWord;
        let surface = buffer(name, device, chroma.end());
        let (width, height) = luma.size;
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, width, height);
        d.usage = TextureUsage::SHADER_READ;
        let planes = [
            (luma.offset, luma.bytes_per_row),
            (chroma.offset, chroma.bytes_per_row),
        ];
        let copies = || device.counters().metrics().over_copies;
        let before = copies();
        let make = surface.new_ycbcr_texture(&d, Some(at), planes, conversion);
        if !device.core().translator.profile().second_planes() {
            let refused = matches!(
                make,
                Err(Error::Unsupported(Gap::YCbCrPlanes {
                    cause: YCbCrPlanesGap::SecondPlaneArray,
                    ..
                }))
            );
            assert!(refused, "{name}: no second-plane array: {:?}", make.err());
            println!("PROBE ycbcr-make {name} {pf:?}: refused, no second-plane array");
            return;
        }
        let texture = make.unwrap_or_else(|error| panic!("{name}: the make: {error}"));
        assert_eq!(texture.descriptor().pixel_format, pf, "{name}: its format");
        assert_eq!(texture.descriptor().width, width, "{name}: its width");
        let chroma_size = chroma_texture_size(&texture);
        assert_eq!(chroma_size, chroma.size, "{name}: {pf:?}: its chroma plane");
        let word = TextureWord(texture.gpu_resource_id().word);
        assert_eq!(
            word.ycbcr_conversion(),
            Ok(Some(conversion)),
            "{name}: its word"
        );
        let chroma_texture = (texture.object().plane_texture()).expect("its chroma plane");
        let mut in_place = true;
        for (plane, texture) in [(luma, texture.object()), (chroma, chroma_texture)] {
            let answer = (surface.texture_copy_cause(
                &plane.descriptor(),
                plane.offset,
                plane.bytes_per_row,
            ))
            .unwrap_or_else(|error| panic!("{name}: {}: the answer: {error}", plane.what));
            let form = texture.copied_over().map(|(_, copy)| copy.kind.cause);
            assert_eq!(form, answer, "{name}: {}: its form", plane.what);
            in_place &= form.is_none();
        }
        if in_place {
            assert_eq!(copies(), before, "{name}: in place, nothing is copied");
        }
        // The host's copies move the luma plane's codes, in the surface's bytes.
        let codes = [[1u8, 64, 3, 128], [5, 192, 7, 224]];
        let texel = match luma.format {
            PixelFormat::R16Unorm => 2,
            _ => 1,
        };
        let region = Region {
            origin: [4, 1, 0],
            size: [4 / texel, 2, 1],
        };
        let from = HostBytes::from(codes.as_flattened());
        (texture.replace_region(region, 0, 0, from, 4, 8))
            .unwrap_or_else(|error| panic!("{name}: {pf:?}: its bytes written: {error}"));
        let mut bytes = [0u8; 8];
        (texture.get_bytes(&mut bytes, 4, 8, region, 0, 0))
            .unwrap_or_else(|error| panic!("{name}: {pf:?}: its bytes: {error}"));
        assert_eq!(&bytes, codes.as_flattened(), "{name}: {pf:?}: its bytes");
        let contents = surface.contents().expect("the surface's bytes").as_ptr();
        for (row, codes) in (1..).zip(&codes) {
            let at = luma.offset + row * luma.bytes_per_row + 4 * u64::from(texel);
            // SAFETY: a texel and its next four bytes of the luma plane, which the surface's buffer
            // holds and no command writes.
            let held = unsafe { std::slice::from_raw_parts(contents.add(at as usize), 4) };
            assert_eq!(held, codes, "{name}: {pf:?}: row {row} of the luma plane");
        }
        let view = |ty| texture.new_texture_view(pf, ty, 0..1, 0..1, Some(at + 6));
        let own = view(TextureType::Type2D);
        let own = own.unwrap_or_else(|error| panic!("{name}: {pf:?}: its view: {error}"));
        assert_eq!(
            own.descriptor().pixel_format,
            pf,
            "{name}: its view's format"
        );
        let ids = [&texture, &own].map(|texture| texture.gpu_resource_id());
        assert_eq!(ids[0].word, ids[1].word, "{name}: {pf:?}: its view's word");
        assert_eq!(ids[0].index + 6, ids[1].index, "{name}: its view's index");
        let same = (own.object().plane_texture())
            .is_some_and(|plane| std::sync::Arc::ptr_eq(plane, chroma_texture));
        assert!(same, "{name}: {pf:?}: its view's chroma plane");
        drop(own);
        // A view in the sRGB twin, or in the format it is the twin of, answers that format's word.
        const TWINS: [[PixelFormat; 2]; 3] = [
            [PixelFormat::YCBCR84202P, PixelFormat::YCBCR84202PSRGB],
            [PixelFormat::YCBCR104202P, PixelFormat::YCBCR104202PSRGB],
            [PixelFormat::YCBCR84442P, PixelFormat::YCBCR84442PSRGB],
        ];
        let same =
            |other| (TWINS.iter()).any(|twins| twins.contains(&pf) && twins.contains(&other));
        let formats = [
            PixelFormat::YCBCR84202P,
            PixelFormat::YCBCR84202PSRGB,
            PixelFormat::RGB84202P,
            PixelFormat::YCBCR104202P,
            PixelFormat::YCBCR104202PSRGB,
            PixelFormat::RGB104202P,
            PixelFormat::YCBCR84442P,
            PixelFormat::YCBCR84442PSRGB,
            PixelFormat::RGB84442P,
        ];
        let others = formats.into_iter().filter(|&other| other != pf);
        for other in others {
            let ty = TextureType::Type2D;
            let made = texture.new_texture_view(other, ty, 0..1, 0..1, Some(at + 6));
            if !same(other) {
                let refused =
                    matches!(made, Err(Error::Refused(Refusal::TextureViewFormat { .. })));
                assert!(refused, "{name}: {pf:?} as {other:?}: {:?}", made.err());
                continue;
            }
            let made = made.unwrap_or_else(|error| panic!("{name}: {pf:?} as {other:?}: {error}"));
            assert_eq!(made.descriptor().pixel_format, other, "{name}: {pf:?}");
            let (range, matrix) = conversion;
            let word = TextureWord::of_ycbcr(other, made.descriptor().swizzle, range, matrix);
            let held = TextureWord(made.gpu_resource_id().word);
            assert_eq!(Some(held), word, "{name}: {pf:?} as {other:?}: its word");
            let shared = (made.object().plane_texture())
                .is_some_and(|plane| std::sync::Arc::ptr_eq(plane, chroma_texture));
            assert!(shared, "{name}: {pf:?} as {other:?}: its chroma plane");
        }
        // A 2D array of the slice answers the texture's format and reads its luma plane alone, of
        // 8-bit codes; one of 10-bit codes is refused, as is a view of any other type.
        let mut refused = vec![TextureType::Type2DMultisample];
        if metal2vulkan::metal::format::plane_formats(pf)
            .is_some_and(|[luma, _]| luma == PixelFormat::R8Unorm)
        {
            let array = view(TextureType::Type2DArray)
                .unwrap_or_else(|error| panic!("{name}: {pf:?}: as an array: {error}"));
            assert_eq!(array.descriptor().pixel_format, pf, "{name}: its array");
            assert!(array.object().plane_texture().is_none(), "{name}: {pf:?}");
            let word = TextureWord(array.gpu_resource_id().word);
            let conversion = word.ycbcr_conversion().ok().flatten();
            assert_eq!(conversion, None, "{name}: {pf:?}");
        } else {
            refused.push(TextureType::Type2DArray);
        }
        for ty in refused {
            let view = view(ty);
            let refused = matches!(
                view,
                Err(Error::Unsupported(Gap::YCbCrPlanes {
                    cause: YCbCrPlanesGap::View,
                    ..
                }))
            );
            assert!(refused, "{name}: {pf:?} as {ty:?}: {:?}", view.err());
        }
        println!(
            "PROBE ycbcr-make {name} {pf:?}: {}",
            match in_place {
                true => "both planes in place, nothing copied",
                false => "a plane copied",
            }
        );
    }

    /// A surface of byte codes, each a hash of its place: its luma plane `size` at offset 0, rows
    /// `pitch` bytes apart, and its chroma plane (a Cb and then a Cr byte a pair, a pair for each 2
    /// x 2 luma texels where `halved`, else for each texel) from `chroma`, rows `chroma_pitch`
    /// apart.
    struct Bytes {
        size: (u32, u32),
        pitch: u64,
        chroma: u64,
        chroma_pitch: u64,
        halved: bool,
    }

    impl Bytes {
        fn pairs(&self) -> (u32, u32) {
            match self.halved {
                true => (self.size.0.div_ceil(2), self.size.1.div_ceil(2)),
                false => self.size,
            }
        }

        /// Luma code `(x, y)`.
        fn luma(&self, x: u32, y: u32) -> u32 {
            u32::from(byte(y * self.size.0 + x))
        }

        /// Chroma code `k` (0 Cb, 1 Cr) of pair `(x, y)`.
        fn chroma(&self, x: u32, y: u32, k: u32) -> u32 {
            u32::from(byte(0x0100_0000 + (y * self.pairs().0 + x) * 2 + k))
        }

        /// The surface's bytes, padding 0xee.
        fn bytes(&self) -> Vec<u8> {
            let ((width, height), (cw, ch)) = (self.size, self.pairs());
            let end = self.chroma + u64::from(ch - 1) * self.chroma_pitch + u64::from(2 * cw);
            let mut bytes = vec![0xee; end as usize];
            for y in 0..height {
                for x in 0..width {
                    bytes[(u64::from(y) * self.pitch + u64::from(x)) as usize] =
                        self.luma(x, y) as u8;
                }
            }
            for y in 0..ch {
                for x in 0..cw {
                    for k in 0..2 {
                        let at =
                            self.chroma + u64::from(y) * self.chroma_pitch + u64::from(2 * x + k);
                        bytes[at as usize] = self.chroma(x, y, k) as u8;
                    }
                }
            }
            bytes
        }

        /// Metal's codes of texel `(x, y)` (`bind::ycbcr_convert`): `Y`, and `Cb` and `Cr` the
        /// `9 / 3 / 3 / 1` filter of the four nearest pairs, `(S + 8) >> 4`, of a 4:2:0 surface,
        /// the texel's own pair of a 4:4:4 one.
        fn codes(&self, x: u32, y: u32) -> [u32; 3] {
            if !self.halved {
                return [self.luma(x, y), self.chroma(x, y, 0), self.chroma(x, y, 1)];
            }
            let (cw, ch) = self.pairs();
            let axis = |t: u32, n: u32| {
                let c = t / 2;
                let other = match t % 2 {
                    1 => (c + 1).min(n - 1),
                    _ => c.saturating_sub(1),
                };
                (c, other)
            };
            let ((x0, x1), (y0, y1)) = (axis(x, cw), axis(y, ch));
            let filtered = |k| {
                let s = 9 * self.chroma(x0, y0, k)
                    + 3 * self.chroma(x1, y0, k)
                    + 3 * self.chroma(x0, y1, k)
                    + self.chroma(x1, y1, k);
                (s + 8) >> 4
            };
            [self.luma(x, y), filtered(0), filtered(1)]
        }
    }

    /// Metal's texel of 8-bit codes `[y, cb, cr]` of a texture of `pf` over a full-range BT.601
    /// surface (`bind::ycbcr_convert`): for `RGB8_*` red `Cr`, green `Y` and blue `Cb`, each code
    /// over 255 correctly rounded; for `YCBCR8_*` the codes counted as 10-bit, the luma term
    /// `256 floor((32768 Y + 127) / 255)`, the sums `T = L + kb Cb' + kr Cr'` with `Cb' = 4 Cb - 512`
    /// and full range BT.601's `(kb, kr)`, each channel `clamp((T + 2048) >> 12, 0, 2048) / 2048`;
    /// alpha 1.
    fn byte_texel(pf: PixelFormat, [y, cb, cr]: [u32; 3]) -> [f32; 4] {
        if !matches!(pf, PixelFormat::YCBCR84202P | PixelFormat::YCBCR84442P) {
            return [cr, y, cb, 255].map(|c| (f64::from(c) / 255.0) as f32);
        }
        // `bind::ycbcr_convert::coefficients(Full, Bt601)`: red, green, blue.
        const FULL_601: [(i32, i32); 3] = [(-8, 11483), (-2816, -5850), (14518, 8)];
        let l = 256 * ((32768 * y + 127) / 255) as i32;
        let (cb, cr) = ((4 * cb) as i32 - 512, (4 * cr) as i32 - 512);
        let [r, g, b] = FULL_601
            .map(|(kb, kr)| ((l + kb * cb + kr * cr + 2048) >> 12).clamp(0, 2048) as f32 / 2048.0);
        [r, g, b, 1.0]
    }

    /// An `RGB8_444_2P` texture over both planes of a Managed buffer with a device copy, the chroma
    /// plane's rows one alignment past the device's own pitch, so in an image of its own. A read of
    /// every texel answers both planes' codes: after the buffer's bytes went to the device copy
    /// ahead of the texture's making; after a GPU fill of the chroma rows; and after the CPU wrote
    /// both planes and called `did_modify_data`. A pass clears it, and a synchronize of the texture
    /// puts both planes' codes in the consumer's bytes.
    #[test]
    fn every_device_keeps_both_planes_of_a_texture_over_a_managed_buffer() {
        use crate::tests::chroma_pairs::on_device::{
            bits, buffer_of, library as swizzled, run, texel_at,
        };
        use crate::{BlitCommandEncoder, StoreAction};
        use crate::{ClearColor, LoadAction, RenderPassDescriptor, Resource, SamplerDescriptor};
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        let library = swizzled();
        each_device_in_both_forms(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "refused, no second-plane array");
                return;
            }
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let read = kernel_state(&device, &library, "fpv_swz_read");
            let align =
                |format| (device.minimum_linear_texture_alignment(format)).expect("an alignment");
            let (r8, rg8) = (align(PixelFormat::R8Unorm), align(PixelFormat::RG8Unorm));
            let surface = Bytes {
                size: (64, 16),
                pitch: 64_u64.next_multiple_of(r8),
                chroma: 16_384,
                chroma_pitch: 128_u64.next_multiple_of(rg8) + rg8,
                halved: false,
            };
            let (width, height) = surface.size;
            let mut bytes = surface.bytes();
            let len = bytes.len().next_multiple_of(256) as u64;
            bytes.resize(len as usize, 0xee);
            let cpu = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, len, 0))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            let contents = buffer.contents().expect("the consumer's bytes").as_ptr();
            let put = |bytes: &[u8]| {
                // SAFETY: the buffer's bytes, `len` of them, which no command reaches now.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents, bytes.len());
                }
            };
            let queue = device.new_command_queue(1).expect("a queue");
            let blit = |record: &dyn Fn(&mut BlitCommandEncoder)| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                record(&mut encoder);
                encoder.end_encoding();
                ran(name, &command_buffer);
            };
            put(&bytes);
            (buffer.did_modify_range(0, len)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = buffer_of(name, &device, MemoryClass::Shared, &vec![0; len as usize]);
            blit(&|encoder| {
                (encoder.copy_from_buffer_to_buffer(&buffer, 0, &out, 0, len)).expect("a copy");
            });
            let pf = PixelFormat::RGB84442P;
            let mut d = TextureDescriptor::new(TextureType::Type2D, pf, width, height);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let planes = [(0, surface.pitch), (surface.chroma, surface.chroma_pitch)];
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let texture = (buffer.new_ycbcr_texture(&d, Some(1), planes, conversion))
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let chroma = (texture.object().plane_texture()).expect("its chroma plane");
            assert!(
                chroma.managed_over().is_some(),
                "{name}: the chroma plane in an image of its own"
            );
            let at: Vec<(u32, u32)> = (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .collect();
            let reads: Vec<[u8; 8]> = at.iter().map(|&(x, y)| texel_at(x, y)).collect();
            let mut wrong = Vec::new();
            let mut check = |what: &str, codes: &dyn Fn(u32, u32) -> [u32; 3]| {
                let got = run(name, &device, (&read, &texture, &nearest), &reads);
                let differ = (got.iter().zip(&at))
                    .filter(|&(got, &(x, y))| bits(*got) != bits(byte_texel(pf, codes(x, y))))
                    .count();
                println!("managed planes: {name}: {what}: {differ} texels differ");
                if differ > 0 {
                    wrong.push((what.to_owned(), differ));
                }
            };
            check("made after its bytes went", &|x, y| surface.codes(x, y));

            let rows = surface.chroma..surface.chroma + 16 * surface.chroma_pitch;
            let rows = rows.start..rows.end.min(len);
            blit(&|encoder| {
                (encoder.fill_buffer(&buffer, rows.clone(), 0x40)).expect("a fill");
            });
            check("after a fill of the chroma rows", &|x, y| {
                [surface.luma(x, y), 0x40, 0x40]
            });

            let mut bytes = vec![0x20; len as usize];
            bytes[surface.chroma as usize..].fill(0x90);
            put(&bytes);
            (texture.did_modify_data()).unwrap_or_else(|error| panic!("{name}: {error}"));
            check("after didModifyData", &|_, _| [0x20, 0x90, 0x90]);

            let mut pass = RenderPassDescriptor::default();
            let color = &mut pass.color_attachments[0];
            color.texture = Some(texture.clone());
            color.load_action = LoadAction::Clear;
            color.store_action = StoreAction::Store;
            let value = |code: u8| f64::from(code) / 255.0;
            color.clear_color = ClearColor::new(value(0x30), value(0x50), value(0x70), 1.0);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            ran(&format!("{name}: the pass"), &command_buffer);
            check("after a pass", &|_, _| [0x50, 0x70, 0x30]);
            blit(&|encoder| {
                (encoder.synchronize_resource(Resource::Texture(&texture))).expect("a synchronize");
            });
            // SAFETY: the buffer's bytes, `len` of them, which no command reaches now.
            let held = unsafe { std::slice::from_raw_parts(contents, len as usize) };
            let differ = (at.iter())
                .filter(|&&(x, y)| {
                    let (x, y) = (x as usize, u64::from(y));
                    let luma = (y * surface.pitch) as usize + x;
                    let pair = (surface.chroma + y * surface.chroma_pitch) as usize + 2 * x;
                    (held[luma], held[pair], held[pair + 1]) != (0x50, 0x70, 0x30)
                })
                .count();
            println!("managed planes: {name}: a synchronize after a pass: {differ} texels differ");
            assert_eq!(
                differ, 0,
                "{name}: the consumer's bytes after a synchronize"
            );
            assert!(wrong.is_empty(), "{name}: (step, texels): {wrong:?}");
            drop((texture, buffer, out, nearest, read, queue));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A `64 x 16` picture with all 1024 luma codes. On an M4 Pro, `RGB10_420_2P` over
    /// `x420` and `xf20` reads Cr, Y and Cb over 1023 and alpha one, whatever the matrix.
    /// Read every texel, sample at its centre and gather at its lower right corner.
    #[test]
    fn every_device_reads_ten_bit_codes_from_both_planes_without_converting_them() {
        use crate::error::{Error, Gap, YCbCrPlanesGap};
        use crate::tests::chroma_pairs::on_device::{
            bits, buffer_of, library as swizzled, point, run, texel_at,
        };
        use crate::{RenderPassDescriptor, SamplerDescriptor, SamplerMinMagFilter};
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        let library = swizzled();
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array");
                return;
            }
            let _textures = device
                .grant_indices(IndexClass::Texture, 1, 2)
                .expect("textures");
            let _samplers = device
                .grant_indices(IndexClass::Sampler, 1, 2)
                .expect("samplers");
            let nearest = device
                .new_sampler_state(&SamplerDescriptor::new(), 1)
                .expect("nearest");
            let mut linear = SamplerDescriptor::new();
            linear.min_filter = SamplerMinMagFilter::Linear;
            linear.mag_filter = SamplerMinMagFilter::Linear;
            let linear = device.new_sampler_state(&linear, 2).expect("linear");
            let read = kernel_state(&device, &library, "fpv_swz_read");
            let sample = kernel_state(&device, &library, "fpv_swz_sample");
            let gathers = [(0, "fpv_swz_gather_x"), (2, "fpv_swz_gather_z")]
                .map(|(lane, entry)| (lane, kernel_state(&device, &library, entry)));
            let luma = |x: u32, y: u32| y * 64 + x;
            let pair = |x: u32, y: u32| {
                let i = 2 * x;
                [
                    (73 * i + 617 * y + 13) % 1024,
                    (217 * (i + 1) + 47 * y + 71) % 1024,
                ]
            };
            let mut bytes = vec![0xee; 6144];
            let mut put = |at: u32, v: u32| {
                let at = at as usize;
                bytes[at..at + 2].copy_from_slice(&((v as u16) << 6).to_le_bytes());
            };
            let at = (0..16).flat_map(|y| (0..64).map(move |x| (x, y)));
            for (x, y) in at.clone() {
                put(256 * y + 2 * x, luma(x, y));
                if x < 32 && y < 8 {
                    let [cb, cr] = pair(x, y);
                    put(4096 + 256 * y + 4 * x, cb);
                    put(4096 + 256 * y + 4 * x + 2, cr);
                }
            }
            let buffer = buffer_of(name, &device, MemoryClass::Shared, &bytes);
            let texel = |x: u32, y: u32| {
                // The adjacent pair lies towards the nearer edge of this chroma texel.
                let axis = |t: u32, last: u32| {
                    let a = t / 2;
                    (
                        a,
                        if t % 2 == 0 {
                            a.saturating_sub(1)
                        } else {
                            (a + 1).min(last)
                        },
                    )
                };
                let (a, b) = axis(x, 31);
                let (c, d) = axis(y, 7);
                let chroma = |k: usize| {
                    (9 * pair(a, c)[k] + 3 * pair(b, c)[k] + 3 * pair(a, d)[k] + pair(b, d)[k] + 8)
                        / 16
                };
                [chroma(1), luma(x, y), chroma(0), 1023].map(|v| (f64::from(v) / 1023.0) as f32)
            };
            let reads: Vec<_> = at.clone().map(|(x, y)| texel_at(x, y)).collect();
            let points = |offset: f32| {
                at.clone()
                    .map(|(x, y)| point((x as f32 + offset) / 64.0, (y as f32 + offset) / 16.0))
                    .collect::<Vec<_>>()
            };
            let centres = points(0.5);
            let corners = points(1.0);
            let pf = PixelFormat::RGB104202P;
            let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 64, 16);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            for (index, conversion) in [
                (1, (YCbCrRange::Video, YCbCrMatrix::Bt2020)),
                (2, (YCbCrRange::Full, YCbCrMatrix::Bt601)),
            ] {
                let texture = buffer
                    .new_ycbcr_texture(&d, Some(index), [(0, 256), (4096, 256)], conversion)
                    .unwrap_or_else(|error| panic!("{name}: {conversion:?}: {error}"));
                let got = run(name, &device, (&read, &texture, &nearest), &reads);
                let sampled = run(name, &device, (&sample, &texture, &nearest), &centres);
                let filtered = run(name, &device, (&sample, &texture, &linear), &centres);
                let mut worst = 0.0f32;
                for (i, (x, y)) in at.clone().enumerate() {
                    let want = texel(x, y);
                    assert_eq!(bits(got[i]), bits(want), "{name}: read ({x}, {y})");
                    assert_eq!(bits(sampled[i]), bits(want), "{name}: nearest ({x}, {y})");
                    assert_eq!(filtered[i][3], 1.0, "{name}: alpha");
                    for (&v, expected) in filtered[i][..3].iter().zip(want) {
                        let error = (v - expected).abs();
                        assert!(
                            error <= 1.0 / 1023.0,
                            "{name}: linear ({x}, {y}): {v} for {expected}"
                        );
                        worst = worst.max(error);
                    }
                }
                for (lane, gather) in &gathers {
                    let got = run(name, &device, (gather, &texture, &nearest), &corners);
                    for (i, (x, y)) in at.clone().enumerate() {
                        let t = |a: u32, b: u32| texel(a.min(63), b.min(15))[*lane];
                        let want = [t(x, y + 1), t(x + 1, y + 1), t(x + 1, y), t(x, y)];
                        assert_eq!(
                            bits(got[i]),
                            bits(want),
                            "{name}: gather of {lane} at ({x}, {y})"
                        );
                    }
                }
                let queue = device.new_command_queue(1).expect("queue");
                let cb = queue.command_buffer().expect("command buffer");
                let mut pass = RenderPassDescriptor::default();
                pass.color_attachments[0].texture = Some(texture);
                let result = cb.render_command_encoder(&pass).map(|e| e.end_encoding());
                let gap = Gap::YCbCrPlanes {
                    pixel_format: pf,
                    cause: YCbCrPlanesGap::RenderTarget,
                };
                assert!(
                    matches!(result, Err(Error::Unsupported(g)) if g == gap),
                    "{name}: {result:?}"
                );
                println!("PROBE {name} ten-bit codes {conversion:?}: 1024 texels, largest linear error {worst}");
            }
        });
    }

    /// Both green coefficients are negative. Read the converted codes, sample with nearest
    /// filtering and gather green independently of the device's linear filter. Exercise both
    /// signs of each chroma offset and compare all four lanes exactly.
    #[test]
    fn every_device_converts_the_green_of_integer_ycbcr_reads_samples_and_gathers() {
        use crate::tests::chroma_pairs::on_device::{
            bits, buffer_of, library as swizzled, point, run, texel_at,
        };
        use crate::SamplerDescriptor;
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        let library = swizzled();
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array");
                return;
            }
            let _textures = device
                .grant_indices(IndexClass::Texture, 1, 2)
                .expect("textures");
            let _samplers = device
                .grant_indices(IndexClass::Sampler, 1, 1)
                .expect("sampler");
            let nearest = device
                .new_sampler_state(&SamplerDescriptor::new(), 1)
                .expect("nearest");
            let surface = Bytes {
                size: (64, 16),
                pitch: 64,
                chroma: 1024,
                chroma_pitch: 128,
                halved: false,
            };
            let buffer = buffer_of(name, &device, MemoryClass::Shared, &surface.bytes());
            let pf = PixelFormat::YCBCR84442P;
            let (width, height) = surface.size;
            let mut d = TextureDescriptor::new(TextureType::Type2D, pf, width, height);
            d.usage = TextureUsage::SHADER_READ;
            let planes = [(0, surface.pitch), (surface.chroma, surface.chroma_pitch)];
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let texture = buffer
                .new_ycbcr_texture(&d, Some(1), planes, conversion)
                .expect("texture");
            let texel = |x, y| byte_texel(pf, surface.codes(x, y));
            let positions = |w, h| (0..h).flat_map(move |y| (0..w).map(move |x| (x, y)));
            let at = |x, y| point(x / width as f32, y / height as f32);
            let dispatch = |entry: &str, points: Vec<[u8; 8]>| {
                let pipeline = kernel_state(&device, &library, entry);
                run(name, &device, (&pipeline, &texture, &nearest), &points)
            };
            let all = positions(width, height);
            let reads = dispatch(
                "fpv_swz_read",
                all.clone().map(|(x, y)| texel_at(x, y)).collect(),
            );
            let samples = dispatch(
                "fpv_swz_sample",
                all.clone()
                    .map(|(x, y)| at(x as f32 + 0.5, y as f32 + 0.5))
                    .collect(),
            );
            for (i, (x, y)) in all.enumerate() {
                let want = bits(texel(x, y));
                assert_eq!(bits(reads[i]), want, "{name}: read ({x}, {y})");
                assert_eq!(bits(samples[i]), want, "{name}: nearest ({x}, {y})");
            }
            let corners = positions(width - 1, height - 1);
            let green = dispatch(
                "fpv_swz_gather_y",
                corners
                    .clone()
                    .map(|(x, y)| at((x + 1) as f32, (y + 1) as f32))
                    .collect(),
            );
            for (i, (x, y)) in corners.enumerate() {
                let g = |x, y| texel(x, y)[1];
                let want = [g(x, y + 1), g(x + 1, y + 1), g(x + 1, y), g(x, y)];
                assert_eq!(
                    bits(green[i]),
                    bits(want),
                    "{name}: green gather ({x}, {y})"
                );
            }
        });
    }

    /// Textures of the 8-bit formats held as their planes over byte surfaces: `RGB8_420_2P` over a
    /// 64 x 16 one (rows 64 bytes apart, the chroma plane from byte 1024) and over the 1024 x 1024
    /// `420f` one, `RGB8_444_2P` over the 512 x 512 `444f` one and `YCBCR8_444_2P` over the 3840 x
    /// 2160 `444f` one, at the offsets and pitches of the consumer's surfaces: a read of each texel
    /// reached answers Metal's texel exactly. The 64 x 16 surface is also read as `YCBCR8_420_2P`,
    /// with nearest samples at texel centres checked exactly. For the other formats a linear
    /// sample at the texel centre (which filters a
    /// 4:2:0 chroma axis 3 to 1, as Metal's chroma filter does) answers it within one and a half of
    /// the format's steps, a code or `1 / 2048` (`PrecisionNote::PlaneSampleConversion`), alpha
    /// exactly 1; a gather of red and of blue at a texel corner answers the four Metal texels
    /// around it exactly, in Metal's order. Where both planes lie in place, the make and the
    /// dispatches count no copy.
    #[test]
    fn every_device_reads_and_samples_byte_two_plane_texels_as_metal_reads_them() {
        use crate::tests::chroma_pairs::on_device::{
            bits, buffer_of, library as swizzled, point, run, texel_at,
        };
        use crate::{SamplerDescriptor, SamplerMinMagFilter};
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        let library = swizzled();
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array");
                return;
            }
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = SamplerDescriptor::new();
            d.min_filter = SamplerMinMagFilter::Linear;
            d.mag_filter = SamplerMinMagFilter::Linear;
            let linear =
                (device.new_sampler_state(&d, 2)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let read = kernel_state(&device, &library, "fpv_swz_read");
            let sample = kernel_state(&device, &library, "fpv_swz_sample");
            let gathers = [(0, "fpv_swz_gather_x"), (2, "fpv_swz_gather_z")]
                .map(|(lane, entry)| (lane, kernel_state(&device, &library, entry)));
            let surface = |size, pitch, chroma, chroma_pitch, halved| Bytes {
                size,
                pitch,
                chroma,
                chroma_pitch,
                halved,
            };
            let cases = [
                (
                    PixelFormat::YCBCR84202P,
                    surface((64, 16), 64, 1024, 64, true),
                ),
                (
                    PixelFormat::RGB84202P,
                    surface((64, 16), 64, 1024, 64, true),
                ),
                (
                    PixelFormat::RGB84202P,
                    surface((1024, 1024), 1024, 1_048_576, 1024, true),
                ),
                (
                    PixelFormat::RGB84442P,
                    surface((512, 512), 512, 262_144, 1024, false),
                ),
                (
                    PixelFormat::YCBCR84442P,
                    surface((3840, 2160), 4096, 10_485_760, 8192, false),
                ),
            ];
            for (pf, surface) in &cases {
                let (pf, (width, height)) = (*pf, surface.size);
                let label = format!("{name}: {pf:?} {width}x{height}");
                let buffer = buffer_of(&label, &device, MemoryClass::Shared, &surface.bytes());
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, width, height);
                d.usage = TextureUsage::SHADER_READ;
                let planes = [(0, surface.pitch), (surface.chroma, surface.chroma_pitch)];
                let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
                let copies = || device.counters().metrics().over_copies;
                let copies_before = copies();
                let texture = (buffer.new_ycbcr_texture(&d, Some(1), planes, conversion))
                    .unwrap_or_else(|error| panic!("{label}: the texture: {error}"));
                let live = device.counters().gauges().two_plane_textures;
                assert_eq!(live, 1, "{label}: the texture counted live");
                let launches = || device.counters().metrics().two_plane_launches;
                let before = launches();
                // Every texel of the small one; the first 64 x 8 of a larger one, and its last
                // row's last 64.
                let mut at: Vec<(u32, u32)> = (0..height.min(8))
                    .flat_map(|y| (0..64).map(move |x| (x, y)))
                    .collect();
                match (width, height) {
                    (64, 16) => at.extend((8..16).flat_map(|y| (0..64).map(move |x| (x, y)))),
                    _ => at.extend((width - 64..width).map(|x| (x, height - 1))),
                }
                let want: Vec<[f32; 4]> = (at.iter())
                    .map(|&(x, y)| byte_texel(pf, surface.codes(x, y)))
                    .collect();
                let reads: Vec<[u8; 8]> = at.iter().map(|&(x, y)| texel_at(x, y)).collect();
                let (w, h) = (width as f32, height as f32);
                let centres: Vec<[u8; 8]> = (at.iter())
                    .map(|&(x, y)| point((x as f32 + 0.5) / w, (y as f32 + 0.5) / h))
                    .collect();
                let got = run(&label, &device, (&read, &texture, &nearest), &reads);
                let exact = pf == PixelFormat::YCBCR84202P;
                let sampler = if exact { &nearest } else { &linear };
                let sampled = run(&label, &device, (&sample, &texture, sampler), &centres);
                assert_eq!(
                    launches() - before,
                    2,
                    "{label}: each dispatch ran the content lowered for the texture"
                );
                // A gather at the corner below and right of each texel reached that has one.
                let corners: Vec<(u32, u32)> = (at.iter().copied())
                    .filter(|&(x, y)| x + 1 < width && y + 1 < height)
                    .collect();
                let at_corners: Vec<[u8; 8]> = (corners.iter())
                    .map(|&(x, y)| point((x + 1) as f32 / w, (y + 1) as f32 / h))
                    .collect();
                for (lane, gather) in &gathers {
                    let got = run(&label, &device, (gather, &texture, &linear), &at_corners);
                    for (got, &(x, y)) in got.iter().zip(&corners) {
                        let t = |i, j| byte_texel(pf, surface.codes(i, j))[*lane];
                        let want = [t(x, y + 1), t(x + 1, y + 1), t(x + 1, y), t(x, y)];
                        assert_eq!(
                            bits(*got),
                            bits(want),
                            "{label}: gather of lane {lane} at the corner of ({x}, {y})"
                        );
                    }
                }
                let chroma = (texture.object().plane_texture()).expect("its chroma plane");
                let forms = [texture.object(), chroma].map(|plane| {
                    match plane.copied_over().map(|(_, copy)| copy.kind.cause) {
                        None => "in place".to_string(),
                        Some(cause) => format!("copied for {cause:?}"),
                    }
                });
                let copied = copies() - copies_before;
                if forms.iter().all(|form| form == "in place") {
                    assert_eq!(copied, 0, "{label}: in place, nothing is copied");
                }
                let steps = match pf {
                    PixelFormat::YCBCR84202P | PixelFormat::YCBCR84442P => 2048.0,
                    _ => 255.0,
                };
                let mut worst = 0.0f64;
                for (i, (want, &(x, y))) in want.iter().zip(&at).enumerate() {
                    assert_eq!(bits(got[i]), bits(*want), "{label}: read ({x}, {y})");
                    if exact {
                        assert_eq!(bits(sampled[i]), bits(*want), "{label}: nearest ({x}, {y})");
                        continue;
                    }
                    assert_eq!(sampled[i][3], 1.0, "{label}: sample ({x}, {y}) alpha");
                    for c in 0..3 {
                        let off = (f64::from(sampled[i][c]) - f64::from(want[c])).abs() * steps;
                        assert!(
                            off <= 1.5,
                            "{label}: linear sample ({x}, {y}) lane {c}: {} against {}",
                            sampled[i][c],
                            want[c]
                        );
                        worst = worst.max(off);
                    }
                }
                println!(
                    "PROBE byte-planes {label}: luma {}, chroma {}, {copied} copies counted; {} \
                     reads exact, {} samples at texel centres within {worst:.3} of a step \
                     (1/{steps}), {} gathers exact",
                    forms[0],
                    forms[1],
                    at.len(),
                    if exact { "nearest" } else { "linear" },
                    2 * corners.len()
                );
            }
        });
    }

    /// A read outside a texture held as its planes, whose texel is converted from both, is Metal's
    /// zero texel of a format without alpha, `(0, 0, 0, 1)`: past each edge at each parity, far past
    /// both, and at a level the texture has not; the last texel is Metal's own.
    #[test]
    fn every_device_reads_zero_outside_a_two_plane_texture() {
        use crate::tests::chroma_pairs::on_device::{bits, buffer_of, not_zero, reads_outside};
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array");
                return;
            }
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut wrong = Vec::new();
            for (pf, halved) in [
                (PixelFormat::YCBCR84202P, true),
                (PixelFormat::YCBCR84442P, false),
                (PixelFormat::RGB84202P, true),
                (PixelFormat::RGB84442P, false),
            ] {
                let label = format!("{name}: {pf:?}");
                let surface = Bytes {
                    size: (64, 16),
                    pitch: 64,
                    chroma: 1024,
                    chroma_pitch: 128,
                    halved,
                };
                let (width, height) = surface.size;
                let buffer = buffer_of(&label, &device, MemoryClass::Shared, &surface.bytes());
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, width, height);
                d.usage = TextureUsage::SHADER_READ;
                let planes = [(0, surface.pitch), (surface.chroma, surface.chroma_pitch)];
                let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
                let texture = (buffer.new_ycbcr_texture(&d, Some(1), planes, conversion))
                    .unwrap_or_else(|error| panic!("{label}: the texture: {error}"));
                let Some(got) = reads_outside(&label, &device, &texture, surface.size) else {
                    return;
                };
                let last = byte_texel(pf, surface.codes(width - 1, height - 1));
                assert_eq!(bits(got[0]), bits(last), "{label}: the last texel");
                let off = not_zero(surface.size, &got);
                println!("{label}: {} of 10 reads outside are zero", 10 - off.len());
                wrong.extend(off.into_iter().map(|off| format!("{pf:?} {off}")));
            }
            assert!(wrong.is_empty(), "{name}: {wrong:#?}");
        });
    }

    /// `px_edges`' `pe_argument_gather` at each of `positions` (`float2`s): each thread's gather of
    /// red of `texture`, which an argument buffer holds beside `sampler`, by the content lowered for
    /// two-plane textures reached through handles, which a texture held as its planes has the
    /// device run while it lives.
    fn gather_through_handle(
        name: &str,
        device: &Device,
        library: &Library,
        (texture, sampler): (&Texture, &SamplerState),
        positions: &[[u8; 8]],
    ) -> Vec<[f32; 4]> {
        use crate::tests::chroma_pairs::on_device::buffer_of;
        use crate::{Resource, ResourceUsage};
        let function = library.function("pe_argument_gather").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = (device.new_compute_pipeline_state(&descriptor, |samplers| {
            assert!(samplers.is_empty(), "{name}: {samplers:?}");
            Ok(Vec::new())
        }))
        .unwrap_or_else(|error| panic!("{name}: pe_argument_gather: {error}"));
        let mut arguments = texture.gpu_resource_id().to_bits().to_le_bytes().to_vec();
        arguments.extend(sampler.gpu_resource_id().to_bits().to_le_bytes());
        let arguments = buffer_of(name, device, MemoryClass::Shared, &arguments);
        let n = positions.len();
        let at = buffer_of(name, device, MemoryClass::Shared, &positions.concat());
        let out = buffer_of(name, device, MemoryClass::Shared, &vec![0xab; 16 * n]);
        let launches = || device.counters().metrics().two_plane_launches;
        let before = launches();
        dispatched(name, device, &state, |encoder| {
            encoder.use_resource(Resource::Texture(texture), ResourceUsage::READ)?;
            encoder.set_buffer(Some(&at), 0, 0)?;
            encoder.set_buffer(Some(&out), 0, 1)?;
            encoder.set_buffer(Some(&arguments), 0, 3)?;
            encoder.dispatch_threads([n as u32, 1, 1], [n as u32, 1, 1])
        });
        assert_eq!(
            launches() - before,
            1,
            "{name}: the dispatch ran the content lowered for two-plane handles"
        );
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the host;
        // the buffer holds `16 n` bytes.
        let got = unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 4 * n) };
        (got.chunks(4))
            .map(|c| std::array::from_fn(|k| c[k]))
            .collect()
    }

    /// An `RGB10_420_2P` texture over a 64 x 16 `x420` surface of one luma code, one Cb and one Cr,
    /// each word's low six bits set, as a surface may hold them: Metal reads the high ten alone (the
    /// conformance cases `ycbcr-ten-bit-codes-*`). A gather of red through an argument buffer's
    /// handle is Cr's value at each of the four texels, as one through a slot is; a read outside
    /// the texture is `(0, 0, 0, 1)`; and a linear sample of the largest code, whose words are the
    /// planes' largest, is 1 within a code and never past it, as no code's value is.
    #[test]
    fn every_device_reads_ten_bit_codes_whose_words_low_bits_are_set() {
        use crate::tests::chroma_pairs::on_device::{
            bits, buffer_of, library as swizzled, library_of, not_zero, point, reads_outside, run,
        };
        use crate::{SamplerDescriptor, SamplerMinMagFilter};
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        const W: u32 = 64;
        const H: u32 = 16;
        const ROW: u64 = 256;
        let (slots, handles) = (swizzled(), library_of("px_edges"));
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array");
                return;
            }
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2)).expect("textures");
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 1)).expect("a sampler");
            let mut linear = SamplerDescriptor::new();
            linear.min_filter = SamplerMinMagFilter::Linear;
            linear.mag_filter = SamplerMinMagFilter::Linear;
            let linear = (device.new_sampler_state(&linear, 1)).expect("the sampler");
            let [sample, gather] = ["fpv_swz_sample", "fpv_swz_gather_x"]
                .map(|entry| kernel_state(&device, &slots, entry));
            let texture = |index: u32, [y, cb, cr]: [u16; 3]| {
                let word = |code: u16| (code << 6 | 0x3f).to_le_bytes();
                let luma = word(y).repeat((ROW * u64::from(H) / 2) as usize);
                let chroma = [word(cb), word(cr)].concat();
                let chroma = chroma.repeat((ROW * u64::from(H / 2) / 4) as usize);
                let bytes = [luma, chroma].concat();
                let buffer = buffer_of(name, &device, MemoryClass::Shared, &bytes);
                let mut d =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGB104202P, W, H);
                d.usage = TextureUsage::SHADER_READ;
                let planes = [(0, ROW), (ROW * u64::from(H), ROW)];
                let conversion = (YCbCrRange::Video, YCbCrMatrix::Bt2020);
                (buffer.new_ycbcr_texture(&d, Some(index), planes, conversion))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            // Texel corners, texel centres and points between, the texture's edges among them.
            let at: Vec<[u8; 8]> = (0..4 * W)
                .map(|k| point(k as f32 / (4 * W) as f32, (k % 33) as f32 / 32.0))
                .collect();
            let codes = [200, 300, 700];
            let value = |code: u16| (f64::from(code) / 1023.0) as f32;
            let mixed = texture(1, codes);
            let through = gather_through_handle(name, &device, &handles, (&mixed, &linear), &at);
            let slot = run(name, &device, (&gather, &mixed, &linear), &at);
            for (k, (through, slot)) in through.into_iter().zip(slot).enumerate() {
                let want = [value(codes[2]); 4];
                assert_eq!(bits(slot), bits(want), "{name}: gather {k} through a slot");
                assert_eq!(
                    bits(through),
                    bits(want),
                    "{name}: gather {k} through a handle"
                );
            }
            let Some(outside) = reads_outside(name, &device, &mixed, (W, H)) else {
                return;
            };
            let last = [codes[2], codes[0], codes[1], 1023].map(value);
            assert_eq!(bits(outside[0]), bits(last), "{name}: the last texel");
            let off = not_zero((W, H), &outside);
            assert!(off.is_empty(), "{name}: {off:#?}");
            let white = texture(2, [1023; 3]);
            let sampled = run(name, &device, (&sample, &white, &linear), &at);
            for (k, sampled) in sampled.iter().enumerate() {
                let near = |v: &f32| (1.0 - 1.0 / 1023.0..=1.0).contains(v);
                assert!(sampled.iter().all(near), "{name}: sample {k}: {sampled:?}");
            }
            println!(
                "PROBE ten-bit low bits {name}: {} gathers through a handle and a slot, 10 reads \
                 outside and {} linear samples",
                at.len(),
                sampled.len()
            );
        });
    }

    /// `px_edges`' `pe_argument_gather` gathers red of an `RGBA8Unorm` texture an argument buffer
    /// holds beside a linear sampler state, while an `RGB8_420_2P` texture held as its planes
    /// lives, so the state runs the content lowered for textures reached through handles
    /// (`LoweringInputs::two_plane_handles`, counted in `Metrics::two_plane_launches`): the content
    /// is made, and each gather at a texel corner answers the four texels' red codes around it in
    /// Metal's order (`(i, j + 1)`, `(i + 1, j + 1)`, `(i + 1, j)`, `(i, j)`), each the device's
    /// value of its code (llvmpipe's is a bit from `k / 255` for some codes).
    #[test]
    fn every_device_gathers_an_ordinary_texture_through_a_handle_while_a_plane_texture_lives() {
        use crate::tests::chroma_pairs::on_device::{buffer_of, library_of, point};
        use crate::{SamplerDescriptor, SamplerMinMagFilter};
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        const W: u32 = 4;
        const H: u32 = 3;
        let library = library_of("px_edges");
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array");
                return;
            }
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // A 64 x 16 `420f` surface, rows 64 bytes apart, its chroma plane from byte 1024,
            // alive through the dispatch and read by nothing.
            let surface = buffer_of(name, &device, MemoryClass::Shared, &[0x80; 1536]);
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGB84202P, 64, 16);
            d.usage = TextureUsage::SHADER_READ;
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let _planes =
                (surface.new_ycbcr_texture(&d, Some(1), [(0, 64), (1024, 64)], conversion))
                    .unwrap_or_else(|error| panic!("{name}: the plane texture: {error}"));
            let red = |i: u32, j: u32| (10 * (j * W + i) + 5) as u8;
            let bytes: Vec<u8> = (0..H)
                .flat_map(|j| (0..W).flat_map(move |i| [red(i, j), 0x40, 0x80, 0xff]))
                .collect();
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, W, H);
            d.usage = TextureUsage::SHADER_READ;
            let texture =
                (device.new_texture(&d, Some(2))).unwrap_or_else(|error| panic!("{name}: {error}"));
            put(&texture, 0, 0, &bytes);
            let mut linear = SamplerDescriptor::new();
            linear.min_filter = SamplerMinMagFilter::Linear;
            linear.mag_filter = SamplerMinMagFilter::Linear;
            let sampler = (device.new_sampler_state(&linear, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let corners: Vec<(u32, u32)> = (0..H - 1)
                .flat_map(|j| (0..W - 1).map(move |i| (i, j)))
                .collect();
            let positions: Vec<[u8; 8]> = (corners.iter())
                .map(|&(i, j)| point((i + 1) as f32 / W as f32, (j + 1) as f32 / H as f32))
                .collect();
            let n = corners.len();
            let got =
                gather_through_handle(name, &device, &library, (&texture, &sampler), &positions);
            // Each lane's code, its value within a hundredth of a step of `k / 255`.
            let code = |v: f32| {
                let k = (f64::from(v) * 255.0).round();
                assert!((f64::from(v) * 255.0 - k).abs() < 0.01, "{name}: {v}");
                k as u8
            };
            for (k, &(i, j)) in corners.iter().enumerate() {
                let want = [red(i, j + 1), red(i + 1, j + 1), red(i + 1, j), red(i, j)];
                assert_eq!(
                    got[k].map(code),
                    want,
                    "{name}: the gather at corner ({i}, {j})"
                );
            }
            println!(
                "PROBE plane-handle-gather {name}: {n} gathers through a handle of the right \
                 texels, the content lowered for two-plane handles"
            );
        });
    }

    /// A `YCBCR10_420_2P` texture held as its planes over a uniform 10-bit surface (8 x 4 luma
    /// codes 600 and 4 x 2 chroma pairs 300 and 700, each code in the high 10 bits of its 16-bit
    /// word, rows 256 bytes apart, the chroma plane from byte 4096) samples linearly under each
    /// border mode as Metal samples it (the conformance cases `ycbcr-plane-samples-xf20-*`): Metal
    /// honours both border modes on this format, its texels past the edge the border colour itself,
    /// alpha 1, filtered on the luma grid. More than a texel past an edge, every tap of both planes
    /// past it, the sample is the colour exactly: (0, 0, 0, 1) under clamp to zero and the
    /// opaque-black border, (1, 1, 1, 1) under the opaque-white one. A quarter of a luma texel
    /// inside an edge, where a quarter of the luma taps' weight lies past it and three eighths of
    /// the chroma taps', and at a corner so on both axes, the sample is the blend of the texel's own
    /// value (its read, Metal's texel exactly) and the colour by the luma taps' weight within the
    /// texture, within `1 / 1024` (the texel's value converted with nothing rounded, where Metal's
    /// lies on the grid of `1 / 2048`), alpha exactly 1.
    #[test]
    fn every_device_samples_a_ten_bit_four_two_zero_texture_past_a_border_edge_as_metal_does() {
        use crate::tests::chroma_pairs::on_device::{
            bits, buffer_of, library as swizzled, point, run, texel_at,
        };
        use crate::{
            SamplerAddressMode, SamplerBorderColor, SamplerDescriptor, SamplerMinMagFilter,
        };
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        let library = swizzled();
        each_device(|name, _, device| {
            if !device.core().translator.profile().second_planes() {
                skipped(name, "no second-plane array");
                return;
            }
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let read = kernel_state(&device, &library, "fpv_swz_read");
            let sample = kernel_state(&device, &library, "fpv_swz_sample");
            let (pitch, chroma) = (256u64, 4096u64);
            let mut bytes = vec![0u8; (chroma + pitch * 2) as usize];
            let mut put = |at: u64, code: u16| {
                let at = at as usize;
                bytes[at..at + 2].copy_from_slice(&(code << 6).to_le_bytes());
            };
            for y in 0..4u64 {
                for x in 0..8u64 {
                    put(y * pitch + 2 * x, 600);
                }
            }
            for y in 0..2u64 {
                for x in 0..4u64 {
                    put(chroma + y * pitch + 4 * x, 300);
                    put(chroma + y * pitch + 4 * x + 2, 700);
                }
            }
            let buffer = buffer_of(name, &device, MemoryClass::Shared, &bytes);
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::YCBCR104202P, 8, 4);
            d.usage = TextureUsage::SHADER_READ;
            let planes = [(0, pitch), (chroma, pitch)];
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let texture = (buffer.new_ycbcr_texture(&d, Some(1), planes, conversion))
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let own = run(
                name,
                &device,
                (&read, &texture, &nearest),
                &[texel_at(0, 0)],
            )[0];
            // More than a texel past each edge.
            let past = [(-0.25, 0.375), (1.25, 0.375), (0.5625, -0.5), (0.5625, 1.5)];
            // A quarter of a luma texel inside each edge, and at a corner, with the weight of the
            // luma taps within the texture.
            let near = [
                (0.03125, 0.375, 0.75),
                (0.96875, 0.375, 0.75),
                (0.5625, 0.0625, 0.75),
                (0.5625, 0.9375, 0.75),
                (0.03125, 0.0625, 0.5625),
            ];
            let modes = [
                (
                    "clamp to zero",
                    SamplerAddressMode::ClampToZero,
                    SamplerBorderColor::OpaqueBlack,
                    0.0,
                ),
                (
                    "opaque black",
                    SamplerAddressMode::ClampToBorderColor,
                    SamplerBorderColor::OpaqueBlack,
                    0.0,
                ),
                (
                    "opaque white",
                    SamplerAddressMode::ClampToBorderColor,
                    SamplerBorderColor::OpaqueWhite,
                    1.0,
                ),
            ];
            for (i, (what, mode, color, k)) in modes.into_iter().enumerate() {
                let label = format!("{name}: {what}");
                let mut s = SamplerDescriptor::new();
                s.min_filter = SamplerMinMagFilter::Linear;
                s.mag_filter = SamplerMinMagFilter::Linear;
                (s.s_address_mode, s.t_address_mode, s.r_address_mode) = (mode, mode, mode);
                s.border_color = color;
                let sampler = (device.new_sampler_state(&s, 2 + i as u32))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let at: Vec<[u8; 8]> = (past.iter().map(|&(u, v)| point(u, v)))
                    .chain(near.iter().map(|&(u, v, _)| point(u, v)))
                    .collect();
                let got = run(&label, &device, (&sample, &texture, &sampler), &at);
                for (got, &(u, v)) in got.iter().zip(&past) {
                    assert_eq!(
                        bits(*got),
                        bits([k, k, k, 1.0]),
                        "{label}: the sample at ({u}, {v}), past the edge: {got:?}"
                    );
                }
                let mut worst = 0.0f32;
                for (got, &(u, v, w)) in got[past.len()..].iter().zip(&near) {
                    assert_eq!(got[3], 1.0, "{label}: the sample at ({u}, {v}): alpha");
                    for c in 0..3 {
                        let want = w * own[c] + (1.0 - w) * k;
                        let off = (got[c] - want).abs();
                        assert!(
                            off <= 1.0 / 1024.0,
                            "{label}: the sample at ({u}, {v}) lane {c}: {} against {want} (the \
                             texel {}, the colour's share {})",
                            got[c],
                            own[c],
                            1.0 - w
                        );
                        worst = worst.max(off);
                    }
                }
                println!(
                    "PROBE ten-bit-border {label}: {} samples past the edge the colour exactly, {} \
                     near it the blend within {worst:.6}",
                    past.len(),
                    near.len()
                );
            }
        });
    }

    /// The width and height of the chroma plane of `texture`, held as its planes.
    fn chroma_texture_size(texture: &Texture) -> (u32, u32) {
        let chroma = (texture.object().plane_texture()).expect("its chroma plane");
        let d = chroma.descriptor();
        (d.width, d.height)
    }
}

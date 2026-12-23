//! Metal's 4:2:2 chroma-pair textures (`GBGR422`, `BGRG422`) made over a buffer laid out as a
//! CoreVideo surface of the matching FourCC lays it out ('yuvs': Y0 Cb Y1 Cr; '2vuy': Cb Y0 Cr
//! Y1), as the consumer makes one for `newTextureWithDescriptor:iosurface:plane:`, under a device
//! cfg on every device of the cfg's kind, through the owned fixture `fpv_swizzled_reads`:
//!
//! - over a Shared and a Private buffer, a 64 by 8 texture of shader-read usage at rows 128 bytes
//!   apart (the surface's own pitch for that width) and at 192, and a 640 by 480 one at 1280 over a
//!   Private buffer (the consumer's camera frames: 'yuvs', 1280 bytes a row): each is made, in the
//!   form `Buffer::texture_copy_cause` answers for it, which for the 640 by 480 one is in place;
//! - a read of each texel, and a nearest sample at its centre, answer Metal's decode exactly
//!   (an Apple M3 Max under macOS 27.0.1): green the texel's own
//!   luma, red and blue `(3c + n + 2) >> 2` of its pair's chroma `c` and the chroma `n` of the pair
//!   on its side (left for an even texel, right for an odd one, the pair itself at the edges), each
//!   code `c / 255` correctly rounded, alpha 1;
//! - a gather of each component at the corner of each 2 by 2 footprint answers those four texels'
//!   values in Metal's order, `(i0, j1)`, `(i1, j1)`, `(i1, j0)`, `(i0, j0)`;
//! - a linear sample a quarter of the way between two texels, and at the corner of a footprint,
//!   answers the weighted mean of the decoded texels (weights 3/4 and 1/4, or 1/4 each), within
//!   `f32` rounding;
//! - each kernel state's dispatches run its content lowered for the texture: one content a state
//!   (`Metrics::chroma_contents`), every dispatch counted (`Metrics::chroma_launches`), and the
//!   texture counted live while it lives (`Gauges::chroma_textures`).
//!
//! On every device too, what Metal refuses of the formats is refused (`Refusal::ChromaPairs`: a
//! 2D array, an odd width, two levels, a view), and the uses the runtime does not build are gaps
//! (`Gap::ChromaPairsUse`: shader-write and render-target usage, a swizzle).
//!
//! The bytes are a hash of their place, so neighbouring pairs' chroma do not all differ by
//! multiples of 4 and the decode's rounding shows. `llvm-as` assembles the kernels; without it the
//! test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, ChromaPairsGap, ChromaPairsRule, ComputePipelineDescriptor, ComputePipelineState,
        Device, DispatchType, Error, FunctionDescriptor, Gap, IndexClass, Library, MemoryClass,
        PixelFormat, Refusal, SamplerDescriptor, SamplerMinMagFilter, SamplerState, StageSource,
        Texture, TextureDescriptor, TextureSwizzle, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{engine_dir, llvm_assemble, AssembleError};

    /// The two formats, each with the FourCC whose surface lays its bytes out.
    const FORMATS: [(PixelFormat, &str); 2] = [
        (PixelFormat::GBGR422, "yuvs"),
        (PixelFormat::BGRG422, "2vuy"),
    ];

    /// The threads of a threadgroup of every dispatch.
    pub(crate) const GROUP: u32 = 64;

    /// The fixture's library, or None where `llvm-as` is missing.
    pub(crate) fn library() -> Option<Library> {
        library_of("fpv_swizzled_reads")
    }

    /// The owned fixture `stem`'s library, or None where `llvm-as` is missing.
    pub(crate) fn library_of(stem: &str) -> Option<Library> {
        let path = engine_dir().join(format!("{stem}.ll"));
        match llvm_assemble(&path) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{}: {error:?}", path.display()),
        }
    }

    /// The kernel `name`'s state.
    pub(crate) fn state(device: &Device, library: &Library, name: &str) -> ComputePipelineState {
        let function = library.function(name).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// Byte `k` of a texture's rows, counted along the rows without their padding: a hash of `k`.
    pub(crate) fn byte(k: u32) -> u8 {
        let mut h = k.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9);
        h ^= h >> 15;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
        h as u8
    }

    /// The bytes of a `width` by `height` texture at rows `pitch` bytes apart, each row's padding
    /// 0xee.
    fn rows(width: u32, height: u32, pitch: u64) -> Vec<u8> {
        let row = 2 * width;
        let mut bytes = vec![0xee; (pitch * u64::from(height)) as usize];
        for y in 0..height {
            for b in 0..row {
                bytes[(u64::from(y) * pitch + u64::from(b)) as usize] = byte(y * row + b);
            }
        }
        bytes
    }

    /// Metal's codes of texel `(x, y)` of a `width`-wide texture of `format` over [`rows`]' bytes:
    /// red, green, blue, and alpha 255.
    fn codes(format: PixelFormat, width: u32, x: u32, y: u32) -> [u32; 4] {
        let row = 2 * width;
        let at = |b: u32| u32::from(byte(y * row + b));
        let pairs = width / 2;
        let pair = x / 2;
        let side = match x % 2 {
            0 => pair.saturating_sub(1),
            _ => (pair + 1).min(pairs - 1),
        };
        // The bytes of a pair: GBGR422's Y0 Cb Y1 Cr, BGRG422's Cb Y0 Cr Y1.
        let (luma, cb, cr) = match format {
            PixelFormat::GBGR422 => (if x % 2 == 0 { 0 } else { 2 }, 1, 3),
            _ => (if x % 2 == 0 { 1 } else { 3 }, 0, 2),
        };
        let chroma = |byte: u32| (3 * at(pair * 4 + byte) + at(side * 4 + byte) + 2) >> 2;
        [chroma(cr), at(pair * 4 + luma), chroma(cb), 255]
    }

    /// Metal's value of texel `(x, y)`: each code over 255, correctly rounded.
    fn texel(format: PixelFormat, width: u32, x: u32, y: u32) -> [f32; 4] {
        codes(format, width, x, y).map(|c| (f64::from(c) / 255.0) as f32)
    }

    /// A buffer of `class` holding `bytes` at its start, in a block of its own: a Private one
    /// written by a blit from a Shared one.
    pub(crate) fn buffer_of(
        name: &str,
        device: &Device,
        class: MemoryClass,
        bytes: &[u8],
    ) -> Buffer {
        let len = bytes.len() as u64;
        let shared = |len: u64| {
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (device.new_buffer(block.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let staged = shared(len);
        let contents = staged.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds `len` bytes, all written, and no work is pending on it.
        unsafe { (bytes.as_ptr()).copy_to_nonoverlapping(contents.as_ptr(), bytes.len()) };
        if class == MemoryClass::Shared {
            return staged;
        }
        let block =
            (device.take_block(class, len)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let private = (device.new_buffer(block.id, 0, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        (blit.copy_from_buffer_to_buffer(&staged, 0, &private, 0, len))
            .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
        blit.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}: the fill");
        private
    }

    /// One thread of `kernel` at each of `positions` (8 bytes each) over `texture` through
    /// `sampler`: each thread's `float4`.
    pub(crate) fn run(
        name: &str,
        device: &Device,
        (state, texture, sampler): (&ComputePipelineState, &Texture, &SamplerState),
        positions: &[[u8; 8]],
    ) -> Vec<[f32; 4]> {
        let n = positions.len() as u32;
        let bytes: Vec<u8> = positions.iter().flatten().copied().collect();
        let at = buffer_of(name, device, MemoryClass::Shared, &bytes);
        let out = buffer_of(
            name,
            device,
            MemoryClass::Shared,
            &vec![0xab; 16 * n as usize],
        );
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder
            .set_compute_pipeline_state(state)
            .expect("the state");
        encoder.set_texture(Some(texture), 0).expect("the texture");
        (encoder.set_sampler_state(Some(sampler), 0)).expect("the sampler");
        encoder.set_buffer(Some(&out), 0, 0).expect("the output");
        encoder.set_buffer(Some(&at), 0, 1).expect("the positions");
        (encoder.dispatch_threads([n, 1, 1], [GROUP.min(n), 1, 1])).expect("the dispatch");
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the host; the
        // buffer holds `16 n` bytes.
        let floats =
            unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 4 * n as usize) };
        (floats.chunks(4))
            .map(|c| std::array::from_fn(|k| c[k]))
            .collect()
    }

    /// The coordinate and level of each read [`reads_outside`] makes of a `width` by `height`
    /// texture of one level: its last texel, then ten outside, past each edge at each parity, far
    /// past both, and inside at level 1.
    pub(crate) fn outside(width: u32, height: u32) -> [[u32; 4]; 11] {
        [
            [width - 1, height - 1, 0, 0],
            [width, 0, 0, 0],
            [width + 1, 0, 0, 0],
            [width + 1, height - 1, 0, 0],
            [0, height, 0, 0],
            [1, height + 1, 0, 0],
            [width + 64, height + 64, 0, 0],
            [width + 65, height + 65, 0, 0],
            [u32::MAX, 0, 0, 0],
            [0, 0, 1, 0],
            [3, 3, 1, 0],
        ]
    }

    /// The reads [`outside`] names of `texture`, of `width` by `height` texels, by one thread of the
    /// owned fixture `oor_texture_reads`; `None` where `llvm-as` is missing.
    pub(crate) fn reads_outside(
        name: &str,
        device: &Device,
        texture: &Texture,
        (width, height): (u32, u32),
    ) -> Option<Vec<[f32; 4]>> {
        let library = library_of("oor_texture_reads")?;
        let state = state(device, &library, "oor_texture_reads");
        let at = outside(width, height);
        let bytes: Vec<u8> = (at.iter().flatten())
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let at = buffer_of(name, device, MemoryClass::Shared, &bytes);
        let out = buffer_of(name, device, MemoryClass::Shared, &[0xab; 16 * 11]);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        (encoder.set_compute_pipeline_state(&state)).expect("the state");
        for slot in 0..3 {
            (encoder.set_texture(Some(texture), slot)).expect("the texture");
        }
        encoder.set_buffer(Some(&at), 0, 0).expect("the positions");
        encoder.set_buffer(Some(&out), 0, 1).expect("the output");
        (encoder.dispatch_threads([1, 1, 1], [1, 1, 1])).expect("the dispatch");
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the host; the
        // buffer holds eleven `float4`s.
        let floats = unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 44) };
        let reads = (floats.chunks(4)).map(|c| std::array::from_fn(|k| c[k]));
        Some(reads.collect())
    }

    /// The reads of `got` ([`reads_outside`]) that are not Metal's `(0, 0, 0, 1)`, each with its
    /// coordinate and level.
    pub(crate) fn not_zero((width, height): (u32, u32), got: &[[f32; 4]]) -> Vec<String> {
        (outside(width, height).iter().zip(got).skip(1))
            .filter(|(_, got)| bits(**got) != bits([0.0, 0.0, 0.0, 1.0]))
            .map(|([x, y, level, _], got)| format!("({x}, {y}) level {level}: {got:?}"))
            .collect()
    }

    /// A texel coordinate's position.
    pub(crate) fn texel_at(x: u32, y: u32) -> [u8; 8] {
        let mut p = [0u8; 8];
        p[..4].copy_from_slice(&x.to_le_bytes());
        p[4..].copy_from_slice(&y.to_le_bytes());
        p
    }

    /// A normalized coordinate's position.
    pub(crate) fn point(u: f32, v: f32) -> [u8; 8] {
        let mut p = [0u8; 8];
        p[..4].copy_from_slice(&u.to_le_bytes());
        p[4..].copy_from_slice(&v.to_le_bytes());
        p
    }

    pub(crate) fn bits(x: [f32; 4]) -> [u32; 4] {
        x.map(f32::to_bits)
    }

    /// One texture to make and read: its size, the buffer's memory and the rows' pitch.
    struct Case {
        size: (u32, u32),
        class: MemoryClass,
        pitch: u64,
        /// The consumer's camera frame, which must lie in place.
        in_place: bool,
    }

    const CASES: [Case; 5] = [
        Case {
            size: (64, 8),
            class: MemoryClass::Shared,
            pitch: 128,
            in_place: false,
        },
        Case {
            size: (64, 8),
            class: MemoryClass::Shared,
            pitch: 192,
            in_place: false,
        },
        Case {
            size: (64, 8),
            class: MemoryClass::Private,
            pitch: 128,
            in_place: false,
        },
        Case {
            size: (64, 8),
            class: MemoryClass::Private,
            pitch: 192,
            in_place: false,
        },
        Case {
            size: (640, 480),
            class: MemoryClass::Private,
            pitch: 1280,
            in_place: true,
        },
    ];

    /// A read outside a 4:2:2 texture, whose texel is decoded from its pair and the pair beside it,
    /// is Metal's zero texel of a format without alpha, `(0, 0, 0, 1)`: past each edge at each
    /// parity, far past both, and at a level the texture has not; the last texel is Metal's decode.
    #[test]
    fn every_device_reads_zero_outside_a_four_two_two_texture() {
        each_device(Label::Chroma422ReadsOutside, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (width, height) = (64, 8);
            let mut wrong = Vec::new();
            for (format, _) in FORMATS {
                let label = format!("{name}: {format:?}");
                let bytes = rows(width, height, 128);
                let buffer = buffer_of(&label, &device, MemoryClass::Shared, &bytes);
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, height);
                d.usage = TextureUsage::SHADER_READ;
                let texture = (buffer.new_texture(&d, Some(1), 0, 128))
                    .unwrap_or_else(|error| panic!("{label}: the texture: {error}"));
                let Some(got) = reads_outside(&label, &device, &texture, (width, height)) else {
                    return;
                };
                let last = texel(format, width, width - 1, height - 1);
                assert_eq!(bits(got[0]), bits(last), "{label}: the last texel");
                let off = not_zero((width, height), &got);
                println!("{label}: {} of 10 reads outside are zero", 10 - off.len());
                wrong.extend(off.into_iter().map(|off| format!("{format:?} {off}")));
            }
            assert!(wrong.is_empty(), "{name}: {wrong:#?}");
        });
    }

    /// The texels a case reads and samples: every texel of a 64 by 8 texture; the first 64 by 8 of
    /// a larger one, and its last row's last 64 texels.
    fn reached(width: u32, height: u32) -> Vec<(u32, u32)> {
        let mut at: Vec<(u32, u32)> = (0..8).flat_map(|y| (0..64).map(move |x| (x, y))).collect();
        if (width, height) != (64, 8) {
            at.extend((width - 64..width).map(|x| (x, height - 1)));
        }
        at
    }

    #[test]
    fn every_device_reads_samples_and_gathers_four_two_two_textures_over_a_surface_buffer() {
        let Some(library) = library() else {
            return;
        };
        each_device(
            Label::Chroma422TexturesOverASurfaceBuffer,
            |name, _, device| {
                let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 2))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut d = SamplerDescriptor::new();
                d.min_filter = SamplerMinMagFilter::Linear;
                d.mag_filter = SamplerMinMagFilter::Linear;
                let linear = (device.new_sampler_state(&d, 2))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let read = state(&device, &library, "fpv_swz_read");
                let sample = state(&device, &library, "fpv_swz_sample");
                let gathers = ["x", "y", "z", "w"]
                    .map(|c| state(&device, &library, &format!("fpv_swz_gather_{c}")));
                let before = device.counters().metrics();
                for (format, fourcc) in FORMATS {
                    for case in &CASES {
                        let (width, height) = case.size;
                        let label = format!(
                        "{name}: {format:?} over a {:?} '{fourcc}' buffer, {width}x{height} at \
                         {}",
                        case.class, case.pitch
                    );
                        let buffer = buffer_of(
                            &label,
                            &device,
                            case.class,
                            &rows(width, height, case.pitch),
                        );
                        let mut d =
                            TextureDescriptor::new(TextureType::Type2D, format, width, height);
                        d.usage = TextureUsage::SHADER_READ;
                        let answer = (buffer.texture_copy_cause(&d, 0, case.pitch))
                            .unwrap_or_else(|error| panic!("{label}: the answer: {error}"));
                        let texture = (buffer.new_texture(&d, Some(1), 0, case.pitch))
                            .unwrap_or_else(|error| panic!("{label}: the texture: {error}"));
                        let made = texture.copied_over().map(|(_, copy)| copy.kind.cause);
                        assert_eq!(made, answer, "{label}: the form made against the answer");
                        let live = device.counters().gauges().chroma_textures;
                        assert_eq!(live, 1, "{label}: the texture counted live");
                        if case.in_place {
                            assert_eq!(made, None, "{label}: in place");
                        }

                        let at = reached(width, height);
                        let want: Vec<[f32; 4]> = (at.iter())
                            .map(|&(x, y)| texel(format, width, x, y))
                            .collect();
                        let (w, h) = (width as f32, height as f32);
                        let centre =
                            |x: u32, y: u32| point((x as f32 + 0.5) / w, (y as f32 + 0.5) / h);
                        let reads: Vec<[u8; 8]> = at.iter().map(|&(x, y)| texel_at(x, y)).collect();
                        let centres: Vec<[u8; 8]> = at.iter().map(|&(x, y)| centre(x, y)).collect();
                        let got = run(&label, &device, (&read, &texture, &nearest), &reads);
                        let got_nearest =
                            run(&label, &device, (&sample, &texture, &nearest), &centres);
                        for (i, (want, &(x, y))) in want.iter().zip(&at).enumerate() {
                            assert_eq!(bits(got[i]), bits(*want), "{label}: read ({x}, {y})");
                            assert_eq!(
                                bits(got_nearest[i]),
                                bits(*want),
                                "{label}: nearest sample ({x}, {y})"
                            );
                        }

                        // The footprints whose top-left texel is in the first 63 by 7: a gather of
                        // each component at the footprint's corner, and a linear sample there and a
                        // quarter of the way from its top-left texel toward its top-right one.
                        let corners: Vec<(u32, u32)> =
                            (0..7).flat_map(|y| (0..63).map(move |x| (x, y))).collect();
                        let corner_points: Vec<[u8; 8]> = (corners.iter())
                            .map(|&(x, y)| point((x as f32 + 1.0) / w, (y as f32 + 1.0) / h))
                            .collect();
                        let quarter_points: Vec<[u8; 8]> = (corners.iter())
                            .map(|&(x, y)| point((x as f32 + 0.75) / w, (y as f32 + 0.5) / h))
                            .collect();
                        let value = |x: u32, y: u32| texel(format, width, x, y);
                        for (c, gather) in gathers.iter().enumerate() {
                            let got = run(
                                &label,
                                &device,
                                (gather, &texture, &nearest),
                                &corner_points,
                            );
                            for (i, &(x, y)) in corners.iter().enumerate() {
                                let quad = [
                                    value(x, y + 1),
                                    value(x + 1, y + 1),
                                    value(x + 1, y),
                                    value(x, y),
                                ];
                                let want: [f32; 4] = std::array::from_fn(|k| quad[k][c]);
                                assert_eq!(
                                    bits(got[i]),
                                    bits(want),
                                    "{label}: gather {c} at ({x}, {y})"
                                );
                            }
                        }
                        let got_corners = run(
                            &label,
                            &device,
                            (&sample, &texture, &linear),
                            &corner_points,
                        );
                        let got_quarters = run(
                            &label,
                            &device,
                            (&sample, &texture, &linear),
                            &quarter_points,
                        );
                        for (i, &(x, y)) in corners.iter().enumerate() {
                            let mean = |weights: [((u32, u32), f64); 4]| -> [f64; 4] {
                                std::array::from_fn(|c| {
                                    (weights.iter())
                                        .map(|&((x, y), weight)| f64::from(value(x, y)[c]) * weight)
                                        .sum()
                                })
                            };
                            let corner = mean([
                                ((x, y), 0.25),
                                ((x + 1, y), 0.25),
                                ((x, y + 1), 0.25),
                                ((x + 1, y + 1), 0.25),
                            ]);
                            let quarter = mean([
                                ((x, y), 0.75),
                                ((x + 1, y), 0.25),
                                ((x, y), 0.0),
                                ((x + 1, y), 0.0),
                            ]);
                            for (got, want, what) in [
                                (got_corners[i], corner, "corner"),
                                (got_quarters[i], quarter, "quarter"),
                            ] {
                                for c in 0..4 {
                                    assert!(
                                    (f64::from(got[c]) - want[c]).abs() <= 1e-6,
                                    "{label}: linear {what} at ({x}, {y}): {got:?} for {want:?}"
                                );
                                }
                            }
                        }
                        println!(
                            "{label}: made {}, every texel read, sampled and gathered as Metal's \
                         decode",
                            match made {
                                None => "in place".to_owned(),
                                Some(cause) => format!("copied for {cause:?}"),
                            }
                        );
                        drop((texture, buffer));
                        let live = device.counters().gauges().chroma_textures;
                        assert_eq!(live, 0, "{label}: the texture no longer counted");
                    }
                }
                // Six kernel states, each with one content lowered for its texture slot 0 bound to a
                // 4:2:2 texture, which every one of a case's eight dispatches runs.
                let after = device.counters().metrics();
                let contents = after.chroma_contents - before.chroma_contents;
                let launches = after.chroma_launches - before.chroma_launches;
                assert_eq!(
                    contents, 6,
                    "{name}: the contents lowered for 4:2:2 textures"
                );
                let dispatches = (8 * FORMATS.len() * CASES.len()) as u64;
                assert_eq!(launches, dispatches, "{name}: the dispatches that ran them");
                let bound = after.bound_dispatches - before.bound_dispatches;
                let address = after.address_dispatches - before.address_dispatches;
                println!(
                    "{name}: chroma_contents +{contents}, chroma_launches +{launches}, \
                 bound_dispatches +{bound}, address_dispatches +{address}"
                );
            },
        );
    }

    #[test]
    fn every_device_refuses_what_metal_refuses_of_four_two_two_textures() {
        each_device(Label::Chroma422Refusals, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 2, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for (format, _) in FORMATS {
                let plain = || {
                    let mut d = TextureDescriptor::new(TextureType::Type2D, format, 64, 8);
                    d.usage = TextureUsage::SHADER_READ;
                    d
                };
                // A refusal as `Ok`, a gap as `Err`.
                let refused = |rule| -> Result<Refusal, Gap> {
                    Ok(Refusal::ChromaPairs {
                        pixel_format: format,
                        rule,
                    })
                };
                let gap = |cause| -> Result<Refusal, Gap> { Err(Gap::ChromaPairsUse { cause }) };
                let answered = |error: Error, what: &str| match error {
                    Error::Refused(refusal) => Ok(refusal),
                    Error::Unsupported(gap) => Err(gap),
                    other => panic!("{name}: {format:?}, {what}: {other}"),
                };
                let mut array = plain();
                array.texture_type = TextureType::Type2DArray;
                let mut odd = plain();
                odd.width = 63;
                let mut levels = plain();
                levels.mipmap_level_count = 2;
                let mut written = plain();
                written.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                let mut rendered = plain();
                rendered.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
                let mut swizzled = plain();
                swizzled.swizzle.red = TextureSwizzle::Green;
                for (d, want, what) in [
                    (array, refused(ChromaPairsRule::TextureType), "a 2D array"),
                    (odd, refused(ChromaPairsRule::OddWidth), "an odd width"),
                    (levels, refused(ChromaPairsRule::Levels), "two levels"),
                    (
                        written,
                        gap(ChromaPairsGap::ShaderWrite),
                        "shader-write usage",
                    ),
                    (
                        rendered,
                        gap(ChromaPairsGap::RenderTarget),
                        "render-target usage",
                    ),
                    (swizzled, gap(ChromaPairsGap::Swizzle), "a swizzle"),
                ] {
                    match device.new_texture(&d, None) {
                        Err(error) => {
                            assert_eq!(answered(error, what), want, "{name}: {format:?}, {what}");
                        }
                        Ok(_) => panic!("{name}: {format:?}, {what}: made"),
                    }
                }
                let texture = (device.new_texture(&plain(), Some(2)))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let view = texture.new_texture_view(format, TextureType::Type2D, 0..1, 0..1, None);
                match view {
                    Err(error) => {
                        let want = refused(ChromaPairsRule::View);
                        assert_eq!(answered(error, "a view"), want, "{name}: {format:?}");
                    }
                    Ok(_) => panic!("{name}: {format:?}: a view made"),
                }
            }
            println!("{name}: every 4:2:2 refusal and gap answered");
        });
    }
}

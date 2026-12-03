//! `BGR10_XR` and `BGRA10_XR` textures read, sampled and gathered in kernels, under a device cfg on
//! every device of the cfg's kind, through the owned fixture `fpv_swizzled_reads` over a 4 by 2
//! texture of shader-read usage whose texels hold the codes [`CODES`] and a view of it made with a
//! swizzle:
//!
//! - the texture is made, and its bytes come back from `getBytes` as `replaceRegion` wrote them;
//! - a read of each texel answers Metal's value of each code, `(c - 384) / 510` correctly rounded,
//!   alpha's clamped to `[0, 1]` and `BGR10_XR`'s alpha 1, whatever bits Metal does not read hold
//!   (`BGR10_XR`'s top two, a `BGRA10_XR` field's low six); a nearest sample at its centre answers
//!   it too, on lavapipe the map of lavapipe's own conversion of the field ([`lavapipe_sample`]),
//!   and a sample of a `BGRA10_XR` texel whose low bits hold ones within `63/64` of a code step
//!   (the runtime's known gaps);
//! - a gather of each component answers its four texels' values, and through the swizzled view
//!   the component the swizzle names, a `Zero` or `One` lane its constant;
//! - a linear sample between four texels answers the value of their codes' mean, within the
//!   device's filter;
//! - through an argument buffer (`examples/heap_samples`' `hs_sample`, a 2 by 2 `BGRA10_XR` texture
//!   at its `half` member and a `BGR10_XR` one at its `float` member), a nearest sample at each
//!   texel's centre through a constexpr sampler and through the sampler at slot 0 answers the
//!   texel's value, a `half` one within a `half` step.
//!
//! `llvm-as` assembles the kernels; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished, Arena};
    use crate::{
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, FunctionDescriptor,
        HostBytes, IndexClass, Library, PixelFormat, Region, Resource, ResourceUsage,
        SamplerDescriptor, SamplerMinMagFilter, SamplerState, StageSource, StorageMode, Texture,
        TextureDescriptor, TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble, AssembleError};

    /// The texture's width and height.
    const W: u32 = 4;
    const H: u32 = 2;

    /// Each texel's red, green, blue and alpha codes, row by row: the codes' ends, the value 0
    /// (384) and 1 (894), and alphas below and above `[384, 894]`.
    const CODES: [[u32; 4]; 8] = [
        [0, 384, 1023, 0],
        [894, 510, 383, 384],
        [1, 2, 3, 894],
        [1000, 700, 385, 1023],
        [100, 101, 102, 600],
        [300, 301, 302, 383],
        [600, 601, 602, 895],
        [900, 901, 902, 500],
    ];

    /// The most a `BGRA10_XR` sample reads past Metal's value where its fields' low 6 bits hold
    /// ones: `63/64` of a code step, and an `f32` step.
    const LOW_BITS: f32 = 63.0 / 64.0 / 510.0 + 1e-6;

    /// Lavapipe's nearest sample of a texel of `codes` (red first): lavapipe converts a field to
    /// its fraction by the reciprocal, `c · fl(1 / (2^b - 1))`, as
    /// `PrecisionNote::DeviceTexelConversion` records, one `f32` step low at some codes, which the
    /// arm (`lower::texture::extended_unorm`) maps as it maps any device's fraction: `BGRA10_XR`'s
    /// code 602 four steps of its value from Metal's. That is lavapipe's answer, not the arm's: on
    /// the RX 7900 XTX every nearest sample of both formats is Metal's value exactly
    /// (m3-max-85664), which the test holds on every real card.
    fn lavapipe_sample(format: PixelFormat, codes: [u32; 4]) -> [f32; 4] {
        let (shift, max, m) = match format {
            PixelFormat::BGRA10XR => (6, 65535.0f32, 65535.0f32 / 64.0),
            _ => (0, 1023.0, 1023.0),
        };
        // The arm's split of `1 / 510`.
        let (kh, kl) = (f32::from_bits(0x3b00_8000), f32::from_bits(0x3300_8081));
        std::array::from_fn(|j| {
            if j == 3 && format == PixelFormat::BGR10XR {
                return 1.0;
            }
            let u = (codes[j] << shift) as f32 * (1.0 / max);
            let w = match j {
                3 => (u * m).clamp(384.0, 894.0),
                _ => u * m,
            };
            let d = w - 384.0;
            d * kh + d * kl
        })
    }

    /// Metal's value of code `c`, `(c - 384) / 510` correctly rounded: the `f64` quotient of two
    /// small integers is within half an `f64` step of it and never an `f32` tie.
    fn value(c: u32) -> f32 {
        ((f64::from(c) - 384.0) / 510.0) as f32
    }

    /// Metal's texel of `codes` in `format`: alpha clamped to `[0, 1]`, `BGR10_XR`'s 1.
    fn texel(format: PixelFormat, codes: [u32; 4]) -> [f32; 4] {
        let alpha = match format {
            PixelFormat::BGR10XR => 1.0,
            _ => value(codes[3]).clamp(0.0, 1.0),
        };
        [value(codes[0]), value(codes[1]), value(codes[2]), alpha]
    }

    /// The texels' bytes in `format`, with bits Metal does not read set in every other texel:
    /// `BGR10_XR`'s word (blue in bits 0-9, green 10-19, red 20-29) with bits 30-31, and
    /// `BGRA10_XR`'s four 16-bit fields (blue, green, red, alpha from the lowest, each code in the
    /// top 10 bits) with low bits.
    fn bytes(format: PixelFormat) -> Vec<u8> {
        bytes_of(format, &CODES)
    }

    /// [`bytes`] of the texels `codes`.
    fn bytes_of(format: PixelFormat, codes: &[[u32; 4]]) -> Vec<u8> {
        (codes.iter().enumerate())
            .flat_map(|(i, &[r, g, b, a])| {
                let odd = i % 2 == 1;
                match format {
                    PixelFormat::BGR10XR => {
                        let top = if odd { 3 << 30 } else { 0 };
                        (b | g << 10 | r << 20 | top).to_le_bytes().to_vec()
                    }
                    _ => [b, g, r, a]
                        .iter()
                        .enumerate()
                        .flat_map(|(k, &c)| {
                            let low = if odd { 1 + 31 * k as u32 % 63 } else { 0 };
                            ((c << 6 | low) as u16).to_le_bytes()
                        })
                        .collect(),
                }
            })
            .collect()
    }

    /// The fixture's library, or None where `llvm-as` is missing.
    fn library() -> Option<Library> {
        library_at(&engine_dir().join("fpv_swizzled_reads.ll"))
    }

    /// The library of the fixture at `path`, or None where `llvm-as` is missing.
    fn library_at(path: &std::path::Path) -> Option<Library> {
        match llvm_assemble(path) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{}: {error:?}", path.display()),
        }
    }

    /// The kernel `name`'s state.
    fn state(device: &Device, library: &Library, name: &str) -> ComputePipelineState {
        let function = library.function(name).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// One thread of `kernel` at each of `positions` (8 bytes each) over `texture` through
    /// `sampler`: each thread's `float4`.
    fn run(
        device: &Device,
        (state, texture, sampler): (&ComputePipelineState, &Texture, &SamplerState),
        positions: &[[u8; 8]],
    ) -> Vec<[f32; 4]> {
        let mut arena = Arena::new(device);
        let at = arena.buffer();
        let out = arena.buffer();
        let bytes: Vec<u8> = positions.iter().flatten().copied().collect();
        let contents = at.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds 256 bytes, at least the 64 written, and no work is pending.
        unsafe { (bytes.as_ptr()).copy_to_nonoverlapping(contents.as_ptr(), bytes.len()) };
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
        let n = positions.len() as u32;
        (encoder.dispatch_threads([n, 1, 1], [n, 1, 1])).expect("the dispatch");
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("extended-range kernels", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the host; the
        // buffer holds 256 bytes, at most 8 threads write 128.
        let floats =
            unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 4 * n as usize) };
        (floats.chunks(4))
            .map(|c| std::array::from_fn(|k| c[k]))
            .collect()
    }

    /// A texel coordinate's position.
    fn texel_at(x: u32, y: u32) -> [u8; 8] {
        let mut p = [0u8; 8];
        p[..4].copy_from_slice(&x.to_le_bytes());
        p[4..].copy_from_slice(&y.to_le_bytes());
        p
    }

    /// A normalized coordinate's position.
    fn point(u: f32, v: f32) -> [u8; 8] {
        let mut p = [0u8; 8];
        p[..4].copy_from_slice(&u.to_le_bytes());
        p[4..].copy_from_slice(&v.to_le_bytes());
        p
    }

    /// `texel` through `swizzle`.
    fn swizzled(texel: [f32; 4], swizzle: TextureSwizzleChannels) -> [f32; 4] {
        let pick = |s: TextureSwizzle| match s {
            TextureSwizzle::Zero => 0.0,
            TextureSwizzle::One => 1.0,
            TextureSwizzle::Red => texel[0],
            TextureSwizzle::Green => texel[1],
            TextureSwizzle::Blue => texel[2],
            _ => texel[3],
        };
        [
            pick(swizzle.red),
            pick(swizzle.green),
            pick(swizzle.blue),
            pick(swizzle.alpha),
        ]
    }

    fn bits(x: [f32; 4]) -> [u32; 4] {
        x.map(f32::to_bits)
    }

    #[test]
    fn every_device_reads_samples_and_gathers_extended_range_values() {
        let Some(library) = library() else {
            return;
        };
        each_device("extended-range kernels", |name, _, device| {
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
            let read = state(&device, &library, "fpv_swz_read");
            let sample = state(&device, &library, "fpv_swz_sample");
            // Lavapipe's conversion of a field (`lavapipe_sample`), the copy_cause tests' cfg.
            let lavapipe = cfg!(m2v_cpu_icd);
            let gathers = ["x", "y", "z", "w"]
                .map(|c| state(&device, &library, &format!("fpv_swz_gather_{c}")));
            use TextureSwizzle::{Alpha, Blue, Red, Zero};
            for format in [PixelFormat::BGR10XR, PixelFormat::BGRA10XR] {
                let texel_bytes = if format == PixelFormat::BGR10XR { 4 } else { 8 };
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, W, H);
                d.usage = TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Shared;
                let texture = (device.new_texture(&d, Some(1)))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let whole = Region {
                    origin: [0; 3],
                    size: [W, H, 1],
                };
                let written = bytes(format);
                let row = u64::from(W) * texel_bytes;
                (texture.replace_region(
                    whole,
                    0,
                    0,
                    HostBytes::from(&written[..]),
                    row,
                    row * u64::from(H),
                ))
                .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let mut back = vec![0u8; written.len()];
                (texture.get_bytes(&mut back, row, row * u64::from(H), whole, 0, 0))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                assert_eq!(back, written, "{name}: {format:?}: the bytes come back");

                let want: Vec<[f32; 4]> = CODES.iter().map(|&c| texel(format, c)).collect();
                let texels: Vec<[u8; 8]> = (0..H)
                    .flat_map(|y| (0..W).map(move |x| texel_at(x, y)))
                    .collect();
                let centres: Vec<[u8; 8]> = (0..H)
                    .flat_map(|y| {
                        (0..W).map(move |x| {
                            point((x as f32 + 0.5) / W as f32, (y as f32 + 0.5) / H as f32)
                        })
                    })
                    .collect();
                let got = run(&device, (&read, &texture, &nearest), &texels);
                let got_nearest = run(&device, (&sample, &texture, &nearest), &centres);
                for (i, w) in want.iter().enumerate() {
                    assert_eq!(bits(got[i]), bits(*w), "{name}: {format:?}: read {i}");
                    let n = got_nearest[i];
                    // A `BGRA10_XR` texel whose fields' low 6 bits hold ones samples them in,
                    // within `63/64` of a code step (the runtime's known gaps).
                    match format == PixelFormat::BGRA10XR && i % 2 == 1 {
                        false => {
                            let w = match lavapipe {
                                true => lavapipe_sample(format, CODES[i]),
                                false => *w,
                            };
                            assert_eq!(bits(n), bits(w), "{name}: {format:?}: sample {i}");
                        }
                        true => assert!(
                            (0..4).all(|j| (n[j] - w[j]).abs() <= LOW_BITS),
                            "{name}: {format:?}: sample {i}: {n:?} for {w:?}"
                        ),
                    }
                }

                // Between texels (1, 0), (2, 0), (1, 1) and (2, 1): a gather's texels in Metal's
                // order, `(i0, j1)`, `(i1, j1)`, `(i1, j0)`, `(i0, j0)`, and a linear sample's mean.
                let between = [point(2.0 / W as f32, 1.0 / H as f32)];
                let at = |x: usize, y: usize| want[y * W as usize + x];
                let quad = [at(1, 1), at(2, 1), at(2, 0), at(1, 0)];
                for (c, gather) in gathers.iter().enumerate() {
                    let got = run(&device, (gather, &texture, &nearest), &between)[0];
                    let w: [f32; 4] = std::array::from_fn(|k| quad[k][c]);
                    assert_eq!(bits(got), bits(w), "{name}: {format:?}: gather {c}");
                }
                let got = run(&device, (&sample, &texture, &linear), &between)[0];
                let codes = |x: usize, y: usize| CODES[y * W as usize + x];
                for c in 0..3 {
                    let mean = [(1, 0), (2, 0), (1, 1), (2, 1)]
                        .iter()
                        .map(|&(x, y)| f64::from(codes(x, y)[c]))
                        .sum::<f64>()
                        / 4.0;
                    let w = (mean - 384.0) / 510.0;
                    let diff = (f64::from(got[c]) - w).abs();
                    // The device's filter, and the low bits of two `BGRA10_XR` texels.
                    assert!(
                        diff < 1e-3 + f64::from(LOW_BITS) / 2.0,
                        "{name}: {format:?}: linear {c}: {got:?} for {w}"
                    );
                }

                // Through a view of the swizzle alpha, blue, zero, red: each lane its source
                // (`BGR10_XR`'s alpha 1), a gather of a component the source's.
                let swizzle = TextureSwizzleChannels {
                    red: Alpha,
                    green: Blue,
                    blue: Zero,
                    alpha: Red,
                };
                let view = (texture.new_texture_view_with_swizzle(
                    format,
                    TextureType::Type2D,
                    0..1,
                    0..1,
                    swizzle,
                    Some(2),
                ))
                .unwrap_or_else(|error| panic!("{name}: {format:?}: the view: {error}"));
                let got = run(&device, (&read, &view, &nearest), &texels);
                for (i, w) in want.iter().enumerate() {
                    let w = swizzled(*w, swizzle);
                    assert_eq!(bits(got[i]), bits(w), "{name}: {format:?}: view read {i}");
                }
                for (c, gather) in gathers.iter().enumerate() {
                    let got = run(&device, (gather, &view, &nearest), &between)[0];
                    let w: [f32; 4] = std::array::from_fn(|k| swizzled(quad[k], swizzle)[c]);
                    assert_eq!(bits(got), bits(w), "{name}: {format:?}: view gather {c}");
                }
                drop((view, texture));
            }
            println!(
                "{name}: extended-range textures read, sampled and gathered as Metal's values"
            );
        });
    }

    /// `hs_sample` over a `BGRA10_XR` texture at its argument buffer's `half` member and a
    /// `BGR10_XR` one at its `float` member, each 2 by 2 of [`CODES`]' first four texels: each
    /// thread samples its texel's centre through the constexpr nearest sampler and through the
    /// nearest sampler at slot 0. A `float` answer is the texel's value (lavapipe's
    /// [`lavapipe_sample`]), a `half` one within a `half` step of it (the member's handle names the
    /// format, `lower::texture::extended_unorm`).
    #[test]
    fn every_device_samples_extended_range_textures_through_an_argument_buffer() {
        let Some(library) = library_at(&fixtures_dir().join("examples/heap_samples.ll")) else {
            return;
        };
        each_device("extended-range argument buffer", |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let function = library.function("hs_sample").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            // The constexpr sampler at index 2, beside the slot's sampler at 1.
            let state = (device
                .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![2; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: hs_sample: {error}"));
            let codes = &CODES[..4];
            let made = |format: PixelFormat, index: u32| {
                let texel_bytes = if format == PixelFormat::BGR10XR { 4 } else { 8 };
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, 2, 2);
                d.usage = TextureUsage::SHADER_READ;
                let texture = (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let whole = Region {
                    origin: [0; 3],
                    size: [2, 2, 1],
                };
                let written = bytes_of(format, codes);
                let row = 2 * texel_bytes;
                (texture.replace_region(whole, 0, 0, HostBytes::from(&written[..]), row, row * 2))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                texture
            };
            let h = made(PixelFormat::BGRA10XR, 1);
            let f = made(PixelFormat::BGR10XR, 2);
            let mut arena = Arena::new(&device);
            let held = arena.buffer();
            let out = arena.buffer();
            let ids: Vec<u8> = [&h, &f]
                .iter()
                .flat_map(|t| t.gpu_resource_id().to_bits().to_le_bytes())
                .collect();
            let contents = held.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds 256 bytes, at least the 16 written, and no work is pending.
            unsafe { (ids.as_ptr()).copy_to_nonoverlapping(contents.as_ptr(), ids.len()) };
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder
                .set_compute_pipeline_state(&state)
                .expect("the state");
            encoder
                .set_buffer(Some(&held), 0, 0)
                .expect("the argument buffer");
            encoder.set_buffer(Some(&out), 0, 1).expect("the output");
            (encoder.set_sampler_state(Some(&nearest), 0)).expect("the sampler");
            for texture in [&h, &f] {
                (encoder.use_resource(Resource::Texture(texture), ResourceUsage::READ))
                    .expect("a texture");
            }
            (encoder.dispatch_threadgroups([1, 1, 1], [2, 2, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the host;
            // the buffer holds 256 bytes, the 16 float4s written.
            let floats = unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 64) };
            for (i, &c) in codes.iter().enumerate() {
                let half = texel(PixelFormat::BGRA10XR, c);
                let float = texel(PixelFormat::BGR10XR, c);
                let at =
                    |k: usize| -> [f32; 4] { std::array::from_fn(|j| floats[16 * i + 4 * k + j]) };
                for (k, through) in [(0, "constexpr"), (2, "slot")] {
                    let got = at(k);
                    // A `half` step, and an odd texel's low bits (`bytes_of`).
                    let low = if i % 2 == 1 { LOW_BITS } else { 0.0 };
                    let near = (0..4).all(|j| (got[j] - half[j]).abs() <= 1.0 / 1024.0 + low);
                    assert!(
                        near,
                        "{name}: BGRA10_XR half {through} {i}: {got:?} for {half:?}"
                    );
                    // Lavapipe's conversion of the field (`lavapipe_sample`).
                    let float = match cfg!(m2v_cpu_icd) {
                        true => lavapipe_sample(PixelFormat::BGR10XR, c),
                        false => float,
                    };
                    let got = at(k + 1);
                    assert_eq!(bits(got), bits(float), "{name}: BGR10_XR {through} {i}");
                }
            }
            drop((command_buffer, queue, state, nearest, h, f));
            println!("{name}: extended-range textures sampled through an argument buffer");
        });
    }
}

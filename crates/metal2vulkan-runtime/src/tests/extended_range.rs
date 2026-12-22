//! Both `BGR10_XR` formats and `BGRA10_XR` read, sampled and gathered in kernels, under a device cfg on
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
//! - `BGR10_XR_sRGB` decodes RGB with the signed sRGB transfer, within one step of Metal's
//!   decode table, and leaves alpha at one. A slot's linear sample filters the decoded
//!   values, by Metal's arithmetic to the bit of the device's own texels, through a swizzled view,
//!   at an opaque white border and rounded to `half` too, and at a mip chain's second level.
//! - a gather of each component answers its four texels' values, and through the swizzled view
//!   the component the swizzle names, a `Zero` or `One` lane its constant;
//! - the linear formats sample four texels at the value of their codes' mean, within the
//!   device's filter;
//! - through an argument buffer (`examples/heap_samples`' `hs_sample`, a 2 by 2 `BGRA10_XR` texture
//!   at its `half` member and a `BGR10_XR` one at its `float` member), a nearest sample at each
//!   texel's centre through a constexpr sampler and through the sampler at slot 0 answers the
//!   texel's value, a `half` one within a `half` step.
//! - as an 8 by 8 render target of each format, of shared storage read by `getBytes` and of private
//!   storage read by a blit into a buffer: a pass that clears it to a color, and one that loads it
//!   and draws `rt6_samples`' `half4` fill over 64 values across and past the codes' range (a NaN,
//!   the infinities and both zeros among them), store the codes Metal stores, bit for bit: the
//!   clear through `half`, each output's kernel-write code, `BGRA10_XR`'s six low bits zero and
//!   `BGR10_XR`'s two top bits ones; and a draw through a pipeline that blends there with one and
//!   zero, added, stores the codes Metal's blend stores of the output it clamps (each color channel
//!   to codes 0 to 1022, a NaN to code 0; alpha to `[0, 1]`); over a shared `BGR10_XR` target whose
//!   words' two top bits are ones, a draw under straight alpha-over, whose factors read the
//!   source's alpha, writes those bits as zeros, the padding's value Apple's documentation of the
//!   format gives, where Metal's store on the measured device writes ones
//!   (`PrecisionNote::ExtendedRangeDocumentedPadding`).
//! - an `RGB10A8_2P_XR10` texture of the same codes' color words: `getBytes` and a blit into
//!   another such texture move the words alone, and a read, a nearest sample, a gather of each
//!   component and a linear sample answer `BGR10_XR`'s values with alpha 0, its alpha plane's byte,
//!   which no function wrote (`Device::new_texture` zeroes it); a sample past its edge through a
//!   border of opaque white reads alpha 1, the plane's border; through an argument buffer's `float`
//!   member, a nearest sample answers the same.
//!
//! `llvm-as` assembles the kernels; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::counters::Gauge;
    use crate::tests::command::on_device::{each_device, finished, Arena};
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, FunctionDescriptor,
        HeapRange, HostBytes, IndexClass, Library, MemoryClass, PixelFormat, Region, Resource,
        ResourceUsage, SamplerAddressMode, SamplerBorderColor, SamplerDescriptor,
        SamplerMinMagFilter, SamplerState, StageSource, StorageMode, Texture, TextureDescriptor,
        TexturePlace, TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage,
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

    const SRGB: PixelFormat = PixelFormat::BGR10XRSRGB;

    // Metal's table rounds to steps of 1/8192. Allow one step for this and the
    // device's division and Pow. The original linear formats still compare bitwise.
    fn agrees(format: PixelFormat, got: [f32; 4], want: [f32; 4]) -> bool {
        if format == SRGB {
            return (0..4).all(|j| (got[j] - want[j]).abs() <= 1.0 / 8192.0);
        }
        bits(got) == bits(want)
    }

    /// Metal's texel of `codes` in `format`: alpha clamped to `[0, 1]`, `BGR10_XR`'s 1.
    fn texel(format: PixelFormat, codes: [u32; 4]) -> [f32; 4] {
        if format == SRGB {
            let form = metal2vulkan::metal::format::ExtendedRange::Bgr10 { srgb: true };
            let [r, g, b, _] = codes.map(|c| form.read_value(c, false).expect("valid code"));
            return [r, g, b, 1.0];
        }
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
                    PixelFormat::BGR10XR | SRGB => {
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
        bindings: (&ComputePipelineState, &Texture, &SamplerState),
        positions: &[[u8; 8]],
    ) -> Vec<[f32; 4]> {
        run_as(device, bindings, positions, false)
    }

    /// The swizzle kernels write float4s to buffer 0. xr_sample_runtime_half
    /// writes half4s to buffer 1, taking its positions from buffer 0.
    fn run_as(
        device: &Device,
        (state, texture, sampler): (&ComputePipelineState, &Texture, &SamplerState),
        positions: &[[u8; 8]],
        half: bool,
    ) -> Vec<[f32; 4]> {
        assert!((1..=16).contains(&positions.len()));
        let mut arena = Arena::new(device);
        let at = arena.buffer();
        let out = arena.buffer();
        let bytes: Vec<u8> = positions.iter().flatten().copied().collect();
        let contents = at.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds 256 bytes, at most 16 positions take 128, and no work is pending.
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
        let result = u32::from(half);
        encoder
            .set_buffer(Some(&out), 0, result)
            .expect("the output");
        encoder
            .set_buffer(Some(&at), 0, 1 - result)
            .expect("the positions");
        let n = positions.len() as u32;
        (encoder.dispatch_threads([n, 1, 1], [n, 1, 1])).expect("the dispatch");
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("extended-range kernels", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the host; the
        // buffer holds 256 bytes, at most 16 threads write 256.
        if half {
            let words = unsafe {
                std::slice::from_raw_parts(contents.as_ptr().cast::<u16>(), 4 * n as usize)
            };
            return words
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| c.map(half_value))
                .collect();
        }
        // SAFETY: as above, one float4 per thread.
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

    /// A `BGR10_XR_sRGB` texture, and a `BGR10_XR_sRGB` view of a `BGR10_XR` texture, are made of each
    /// usage and storage mode `BGR10_XR`'s is.
    #[test]
    fn bgr10_xr_srgb_textures_and_views_are_supported() {
        each_device(Label::ExtendedRangePrivate, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 3).unwrap();
            for usage in [
                TextureUsage::UNKNOWN,
                TextureUsage::SHADER_READ,
                TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET,
            ] {
                for storage_mode in [StorageMode::Private, StorageMode::Shared] {
                    let mut d =
                        TextureDescriptor::new(TextureType::Type2D, PixelFormat::BGR10XR, 367, 367);
                    d.storage_mode = storage_mode;
                    d.usage = usage;
                    let linear = device
                        .new_texture(&d, Some(1))
                        .unwrap_or_else(|error| panic!("{name}: {usage:?}: {error}"));
                    let view = linear
                        .new_texture_view(SRGB, TextureType::Type2D, 0..1, 0..1, Some(2))
                        .unwrap_or_else(|error| panic!("{name}: a view of {usage:?}: {error}"));
                    drop(view);
                    d.pixel_format = SRGB;
                    device
                        .new_texture(&d, Some(3))
                        .unwrap_or_else(|error| panic!("{name}: {usage:?}: {error}"));
                }
            }
            println!("{name}: BGR10_XR_sRGB texture and view supported");
        });
    }

    /// Four pipelines that read one texture: a kernel at a slot and one through an argument buffer,
    /// then a fragment function at a slot and one through an argument buffer.
    struct Readers {
        kernels: [ComputePipelineState; 2],
        draws: [crate::RenderPipelineState; 2],
        nearest: SamplerState,
        /// Each draw's target.
        colors: [Texture; 2],
    }

    /// What [`Readers::encode`] encoded: each reader's dispatch or draw, its answer, and what the
    /// kernels write.
    struct Encoded {
        answers: [Result<(), crate::Error>; 4],
        command_buffer: crate::CommandBuffer,
        written: [crate::Buffer; 2],
    }

    impl Readers {
        /// The fixtures' libraries: the slot kernel's, the argument buffer kernel's, the slot
        /// draw's, the argument buffer draw's. None where `llvm-as` is missing.
        fn libraries() -> Option<[Library; 4]> {
            Some([
                library()?,
                library_at(&fixtures_dir().join("examples/heap_samples.ll"))?,
                crate::tests::draw::on_device::examples()?,
                library_at(&engine_dir().join("resident_draws.ll"))?,
            ])
        }

        /// The pipelines, their functions lowered by the runtime, or, where `compiled`, given to it
        /// as the consumer compiled them. Sampler indices 1 and 2 are granted.
        fn new(name: &str, device: &Device, of: &[Library; 4], compiled: bool) -> Readers {
            use crate::tests::draw::on_device::{descriptor, state, target};
            const FLOAT: PixelFormat = PixelFormat::RGBA32Float;
            let function = |library: &Library, entry: &str| {
                FunctionDescriptor::new(library.function(entry).expect("the function"))
            };
            // As the consumer compiles `entry`, its push fields from `push_base`.
            let compile = |library: &Library, entry: &str, push_base: u32| {
                let mut inputs = metal2vulkan::pipeline::LoweringInputs::new();
                inputs.push_base = push_base;
                let budget = metal2vulkan::Budget::standard();
                (device.translator())
                    .compile_function(&function(library, entry), &inputs, &budget)
                    .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"))
            };
            let kernel = |library: &Library, entry: &str| {
                let d = ComputePipelineDescriptor::new(match compiled {
                    true => StageSource::Compiled(compile(library, entry, 0)),
                    false => StageSource::Function(function(library, entry)),
                });
                (device.new_compute_pipeline_state(&d, |samplers| Ok(vec![2; samplers.len()])))
                    .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"))
            };
            let draw = |library: &Library, vertex: &str, fragment: &str| {
                let mut d = descriptor(&of[2], "colored_fragment", FLOAT);
                (d.vertex, d.fragment) = if compiled {
                    let vertex = compile(library, vertex, 0);
                    let fragment = compile(library, fragment, vertex.fragment_push_base());
                    (
                        StageSource::Compiled(vertex),
                        Some(StageSource::Compiled(fragment)),
                    )
                } else {
                    (
                        StageSource::Function(function(library, vertex)),
                        Some(StageSource::Function(function(library, fragment))),
                    )
                };
                state(name, device, &d)
            };
            Readers {
                kernels: [kernel(&of[0], "fpv_swz_read"), kernel(&of[1], "hs_sample")],
                draws: [
                    draw(&of[2], "colored_vertex", "first_texel_fragment"),
                    draw(&of[3], "rd_entry_vertex", "rd_entry_fragment"),
                ],
                nearest: (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                    .unwrap_or_else(|error| panic!("{name}: {error}")),
                colors: [(); 2].map(|()| target(device, FLOAT, TextureUsage::RENDER_TARGET)),
            }
        }

        /// Encodes each reader's dispatch or draw over `texture`.
        fn encode(&self, name: &str, device: &Device, texture: &Texture) -> Encoded {
            use crate::tests::draw::on_device::{floats, pass, Buffers};
            let step = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut buffers = Buffers::new(device);
            let id = texture.gpu_resource_id().to_bits();
            let written = [(); 2].map(|()| buffers.of(device, &[0; 256]));
            let position = buffers.of(device, &texel_at(1, 1));
            // `hs_sample`'s two members, both of the texture.
            let members = buffers.of(device, &[id.to_le_bytes(); 2].concat());
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            step(encoder.set_sampler_state(Some(&self.nearest), 0));
            step(encoder.set_compute_pipeline_state(&self.kernels[0]));
            step(encoder.set_texture(Some(texture), 0));
            step(encoder.set_buffer(Some(&written[0]), 0, 0));
            step(encoder.set_buffer(Some(&position), 0, 1));
            let at_slot = encoder.dispatch_threads([1; 3], [1; 3]);
            step(encoder.set_compute_pipeline_state(&self.kernels[1]));
            step(encoder.set_texture(None, 0));
            step(encoder.set_buffer(Some(&members), 0, 0));
            step(encoder.set_buffer(Some(&written[1]), 0, 1));
            step(encoder.use_resource(Resource::Texture(texture), ResourceUsage::READ));
            let by_handle = encoder.dispatch_threadgroups([1; 3], [2, 2, 1]);
            encoder.end_encoding();

            // `first_texel_fragment`'s read of texel (0, 0), over the whole target; then
            // `rd_entry_fragment`'s sample, over the pixel ([`PIXEL`]) whose centre its triangle
            // holds.
            let positions = buffers.of(device, &floats(&[-1., -1., 3., -1., -1., 3.]));
            let colors = buffers.of(device, &floats(&[0.0; 12]));
            let corner = buffers.of(device, &floats(&[0.12, 0.12, 0.0, 1.0]));
            let entry = [
                corner.gpu_address(),
                id,
                self.nearest.gpu_resource_id().to_bits(),
            ];
            let entry = buffers.of(device, &entry.map(u64::to_le_bytes).concat());
            let drawn = [0, 1].map(|by_handle| {
                let into = pass(&self.colors[by_handle], None);
                let mut encoder = (command_buffer.render_command_encoder(&into))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                step(encoder.set_render_pipeline_state(&self.draws[by_handle]));
                if by_handle == 0 {
                    step(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    step(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    step(encoder.set_fragment_texture(Some(texture), 0));
                } else {
                    step(encoder.use_resource(Resource::Texture(texture), ResourceUsage::READ));
                    step(encoder.use_resource(Resource::Buffer(&corner), ResourceUsage::READ));
                    step(encoder.set_vertex_buffer(Some(&entry), 0, 0));
                    step(encoder.set_fragment_buffer(Some(&entry), 0, 0));
                }
                let drawn = encoder.draw_primitives(crate::PrimitiveType::Triangle, 0, 3, 1, 0);
                encoder.end_encoding();
                drawn
            });
            let [drawn_slot, drawn_handle] = drawn;
            Encoded {
                answers: [at_slot, by_handle, drawn_slot, drawn_handle],
                command_buffer,
                written,
            }
        }

        /// What each reader reads of `texture`, whose texels are all alike.
        fn read(&self, name: &str, device: &Device, texture: &Texture) -> [[f32; 4]; 4] {
            use crate::tests::draw::on_device::{read, run as finish, SIDE};
            /// The pixel read of each draw's target.
            const PIXEL: [u32; 2] = [4, 3];
            let encoded = self.encode(name, device, texture);
            for (i, answer) in encoded.answers.iter().enumerate() {
                assert!(answer.is_ok(), "{name}: reader {i}: {answer:?}");
            }
            finish(name, &encoded.command_buffer);
            let kernel = |k: usize, at: usize| -> [f32; 4] {
                let contents = encoded.written[k].contents().expect("a Shared buffer");
                // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the
                // host; the buffer holds 256 bytes, 16 float4s.
                let floats =
                    unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 64) };
                std::array::from_fn(|c| floats[4 * at + c])
            };
            let pixel = |color: &Texture| -> [f32; 4] {
                let bytes = read(color, 16);
                let at = 16 * (PIXEL[1] * SIDE + PIXEL[0]) as usize;
                std::array::from_fn(|c| {
                    let at = at + 4 * c;
                    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
                })
            };
            // `hs_sample`'s second float4 is its `float` member's.
            [
                kernel(0, 0),
                kernel(1, 1),
                pixel(&self.colors[0]),
                pixel(&self.colors[1]),
            ]
        }
    }

    /// A Shared 4 by 4 texture of `format` that shaders read, at `index`, each texel `texel`.
    fn filled(
        name: &str,
        device: &Device,
        format: PixelFormat,
        index: u32,
        texel: [u8; 4],
    ) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, 4, 4);
        d.storage_mode = StorageMode::Shared;
        d.usage = TextureUsage::SHADER_READ;
        let texture = (device.new_texture(&d, Some(index)))
            .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
        let region = Region {
            origin: [0; 3],
            size: [4, 4, 1],
        };
        let bytes = texel.repeat(16);
        (texture.replace_region(region, 0, 0, HostBytes::from(&bytes[..]), 16, 64))
            .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
        texture
    }

    /// Codes past one, below zero and on the transfer's linear part, each a lane's (red first), and
    /// the texel that holds them.
    const LANES: [u32; 4] = [1000, 300, 390, 0];
    const LANES_TEXEL: [u8; 4] =
        (LANES[2] | LANES[1] << 10 | LANES[0] << 20 | 3 << 30).to_le_bytes();

    /// A kernel and a render pipeline, each at a slot and through an argument buffer, make a
    /// content lowered for `BGR10_XR_sRGB` once (`Metrics::translations_at_encode`), at the first
    /// dispatch or draw that may reach such a texture, and read Metal's decoded colours. Over an
    /// `RGBA8Unorm` and a `BGR10_XR` texture none makes one while no texture of the format lives,
    /// or only one no shader reads through an index: a render target alone, and a texture made for
    /// its views. While one shaders may read lives, those at a slot still make none for the other
    /// two, and those that reach a texture through a handle make theirs, which reads the other two
    /// as the plain content does.
    #[test]
    fn a_content_is_made_for_a_bgr10_xr_srgb_texture_only_where_a_function_reaches_one() {
        let Some(libraries) = Readers::libraries() else {
            return;
        };
        each_device(Label::ExtendedRangeSrgbVariants, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 4).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let readers = Readers::new(name, &device, &libraries, false);
            let made_at_encode = || device.counters().metrics().translations_at_encode;
            let live = || device.core().counters.live(Gauge::XrSrgbTextures);
            // The contents one read of `texture` by each reader made, whose values are `want`'s,
            // within `step`.
            let round = |texture: &Texture, want: [f32; 4], step: f32, what: &str| {
                let before = made_at_encode();
                for (i, got) in readers.read(name, &device, texture).iter().enumerate() {
                    assert!(
                        (0..4).all(|c| (got[c] - want[c]).abs() <= step),
                        "{name}: {what}: reader {i}: {got:?} for {want:?}"
                    );
                }
                made_at_encode() - before
            };
            let plain = filled(name, &device, PixelFormat::RGBA8Unorm, 1, [255, 0, 255, 0]);
            let linear = filled(name, &device, PixelFormat::BGR10XR, 2, LANES_TEXEL);
            let linear_texel = texel(PixelFormat::BGR10XR, LANES);
            let others = |what: &str| {
                let plain = round(&plain, [1.0, 0.0, 1.0, 0.0], 0.0, what);
                // A driver's own conversion of the field (`lavapipe_sample`) is within this.
                [plain, round(&linear, linear_texel, 1.0 / 1024.0, what)]
            };
            assert_eq!(others("no texture of the format"), [0, 0], "{name}");
            let mut d = TextureDescriptor::new(TextureType::Type2D, SRGB, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let rendered = (device.new_texture(&d, Some(3)))
                .unwrap_or_else(|error| panic!("{name}: a render target: {error}"));
            assert_eq!(live(), 0, "{name}: a render target alone of the format");
            d.usage = TextureUsage::SHADER_READ;
            let for_views = (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{name}: a texture for views: {error}"));
            assert_eq!(live(), 0, "{name}: a texture of the format with no index");
            assert_eq!(others("none a shader reads"), [0, 0], "{name}");

            let srgb = filled(name, &device, SRGB, 4, LANES_TEXEL);
            assert_eq!(live(), 1, "{name}: a texture shaders read");
            let alive = others("a texture of the format alive");
            assert_eq!(alive, [2, 0], "{name}: the two that reach one by handle");
            let decoded = texel(SRGB, LANES);
            assert!((0..3).all(|c| (decoded[c] - linear_texel[c]).abs() > 1.0 / 256.0));
            let first = round(&srgb, decoded, 1.0 / 8192.0, "the first reads");
            assert_eq!(first, 2, "{name}: the two at a slot");
            let again = round(&srgb, decoded, 1.0 / 8192.0, "the second reads");
            assert_eq!(again, 0, "{name}: each made once");
            drop((srgb, rendered, for_views));
            assert_eq!(live(), 0, "{name}: none alive again");
            assert_eq!(others("none alive again"), [0, 0], "{name}");
            println!(
                "{name}: contents for BGR10_XR_sRGB: 4 made, one a pipeline, only where one may \
                 be reached"
            );
        });
    }

    /// Functions the consumer compiled, which the runtime cannot lower for `BGR10_XR_sRGB`, are
    /// refused where they would read its raw codes (`TextureFormatCause::Conversion`): at a slot
    /// bound to such a texture, and through an argument buffer while one lives, whatever texture
    /// the buffer holds. Over a `BGR10_XR` texture with none alive all four run.
    #[test]
    fn every_device_refuses_bgr10_xr_srgb_to_functions_the_consumer_compiled() {
        let Some(libraries) = Readers::libraries() else {
            return;
        };
        each_device(Label::ExtendedRangeSrgbCompiled, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let readers = Readers::new(name, &device, &libraries, true);
            // Whether each reader is refused `texture`; any other answer but its run fails.
            let refused = |texture: &Texture| {
                (readers.encode(name, &device, texture).answers).map(|answer| match answer {
                    Ok(()) => false,
                    Err(crate::Error::Unsupported(crate::Gap::TextureFormat {
                        pixel_format: SRGB,
                        cause: crate::TextureFormatCause::Conversion,
                    })) => true,
                    Err(error) => panic!("{name}: {error}"),
                })
            };
            let linear = filled(name, &device, PixelFormat::BGR10XR, 1, LANES_TEXEL);
            assert_eq!(refused(&linear), [false; 4], "{name}: none alive");
            let srgb = filled(name, &device, SRGB, 2, LANES_TEXEL);
            let by_handle = [false, true, false, true];
            assert_eq!(refused(&linear), by_handle, "{name}: one alive");
            assert_eq!(refused(&srgb), [true; 4], "{name}: one bound");
            drop(srgb);
            assert_eq!(refused(&linear), [false; 4], "{name}: none alive again");
            println!("{name}: BGR10_XR_sRGB refused to functions the consumer compiled");
        });
    }

    /// One backing image, viewed both ways through the same shader. Cover all 1024 codes,
    /// both sides of the transfer knee, all four padding patterns and out-of-bounds reads.
    #[test]
    fn bgr10_xr_srgb_views_decode_every_code_and_keep_alpha_one() {
        let Some(library) = library() else {
            return;
        };
        each_device(Label::ExtendedRangeViews, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 1).unwrap();
            let nearest = device
                .new_sampler_state(&SamplerDescriptor::new(), 1)
                .unwrap();
            let read = state(&device, &library, "fpv_swz_read");
            const WIDTH: u32 = 352;
            let codes = |x: u32| [x, x + WIDTH, (x + 2 * WIDTH) % 1024, 0];
            let raw: Vec<_> = (0..WIDTH)
                .flat_map(|x| {
                    let [r, g, b, _] = codes(x);
                    (b | g << 10 | r << 20 | (x & 3) << 30).to_le_bytes()
                })
                .collect();
            let mut d = TextureDescriptor::new(TextureType::Type2D, SRGB, WIDTH, 1);
            d.storage_mode = StorageMode::Shared;
            d.usage = TextureUsage::SHADER_READ;
            let image = device.new_texture(&d, Some(1)).unwrap();
            let region = Region {
                origin: [0; 3],
                size: [WIDTH, 1, 1],
            };
            let row = u64::from(WIDTH) * 4;
            image
                .replace_region(region, 0, 0, HostBytes::from(&raw[..]), row, row)
                .unwrap();
            let linear = PixelFormat::BGR10XR;
            let view = image
                .new_texture_view(linear, TextureType::Type2D, 0..1, 0..1, Some(2))
                .unwrap();
            for (format, texture) in [(SRGB, &image), (linear, &view)] {
                let positions: Vec<_> = (0..WIDTH).map(|x| texel_at(x, 0)).collect();
                for (i, chunk) in positions.chunks(16).enumerate() {
                    let got = run(&device, (&read, texture, &nearest), chunk);
                    for (j, v) in got.into_iter().enumerate() {
                        let c = codes((16 * i + j) as u32);
                        let want = texel(format, c);
                        assert!(
                            agrees(format, v, want),
                            "{name}: {format:?} {c:?}: {v:?} for {want:?}"
                        );
                        assert_eq!(v[3], 1.0, "{name}: {format:?} padding");
                    }
                }
                let outside = [texel_at(WIDTH, 0), texel_at(0, 1), texel_at(u32::MAX, 0)];
                for v in run(&device, (&read, texture, &nearest), &outside) {
                    assert_eq!(v, [0.0, 0.0, 0.0, 1.0], "{name}: {format:?} outside");
                }
            }
        });
    }

    #[test]
    fn every_device_reads_and_samples_padded_photo_planes() {
        let Some(library) = library() else {
            return;
        };
        each_device(Label::PaddedPhotoPlanes, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 4).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let sampler = device
                .new_sampler_state(&SamplerDescriptor::new(), 1)
                .unwrap();
            let mut desc = SamplerDescriptor::new();
            desc.min_filter = SamplerMinMagFilter::Linear;
            desc.mag_filter = SamplerMinMagFilter::Linear;
            desc.mip_filter = metal2vulkan::metal::SamplerMipFilter::Linear;
            desc.lod_min_clamp = 0.375;
            let linear = device.new_sampler_state(&desc, 2).unwrap();
            let read = state(&device, &library, "fpv_swz_read");
            let sample = state(&device, &library, "fpv_swz_sample");
            for (i, pf) in [PixelFormat::R10UnormX6, PixelFormat::RG10UnormX12]
                .into_iter()
                .enumerate()
            {
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 2, 1);
                d.usage = TextureUsage::empty();
                d.storage_mode = StorageMode::Shared;
                let texture = device.new_texture(&d, Some(1 + i as u32)).unwrap();
                // A cached one-level plan must not authorize a second level.
                d.mipmap_level_count = 2;
                assert!(matches!(
                    device.new_texture(&d, Some(3 + i as u32)),
                    Err(crate::Error::Unsupported(crate::Gap::TextureFormat {
                        pixel_format,
                        cause: crate::TextureFormatCause::Conversion,
                    })) if pixel_format == pf
                ));
                // The clear must convert to ten bits and leave the padding zero.
                let mut pass = crate::tests::draw::on_device::pass(&texture, None);
                pass.color_attachments[0].clear_color = crate::ClearColor::new(0.5, 1.0, 0.0, 1.0);
                let queue = device.new_command_queue(1).unwrap();
                let command = queue.command_buffer().unwrap();
                command
                    .render_command_encoder(&pass)
                    .unwrap()
                    .end_encoding();
                crate::tests::draw::on_device::run(name, &command);
                let region = Region {
                    origin: [0; 3],
                    size: [2, 1, 1],
                };
                let expected: Vec<u8> = [512u16 << 6, 1023u16 << 6][..=i]
                    .repeat(2)
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect();
                let mut cleared = vec![0; expected.len()];
                let pitch = expected.len() as u64;
                texture
                    .get_bytes(&mut cleared, pitch, pitch, region, 0, 0)
                    .unwrap();
                assert_eq!(cleared, expected, "{name}: {pf:?} clear");
                // Set all six padding bits. They must never contribute to the decoded channels.
                let data: Vec<u8> = [[0u16, 1023], [700, 213]]
                    .iter()
                    .flat_map(|texel| texel[..=i].iter().flat_map(|c| (c << 6 | 63).to_le_bytes()))
                    .collect();
                let row = data.len() as u64;
                texture
                    .replace_region(region, 0, 0, HostBytes::from(&data[..]), row, row)
                    .unwrap();
                let mid = run(&device, (&sample, &texture, &linear), &[point(0.5, 0.5)])[0];
                let expected = [350.0 / 1023.0, i as f32 * 618.0 / 1023.0, 0.0, 1.0];
                for (a, b) in mid.into_iter().zip(expected) {
                    assert!((a - b).abs() <= f32::EPSILON, "{name}: {pf:?}: {mid:?}");
                }
                for got in [
                    run(
                        &device,
                        (&read, &texture, &sampler),
                        &[texel_at(0, 0), texel_at(1, 0)],
                    ),
                    run(
                        &device,
                        (&sample, &texture, &sampler),
                        &[point(0.25, 0.5), point(0.75, 0.5)],
                    ),
                ] {
                    let green = i as f32;
                    let want = [
                        [0.0, green, 0.0, 1.0],
                        [700.0 / 1023.0, green * 213.0 / 1023.0, 0.0, 1.0],
                    ];
                    for (a, b) in got.iter().flatten().zip(want.iter().flatten()) {
                        assert!((a - b).abs() <= f32::EPSILON, "{name}: {pf:?}: {got:?}");
                    }
                }
            }
        });
    }

    /// One fragment function draws two different plane layouts through the same slot.
    #[test]
    fn every_device_samples_both_padded_photo_planes_in_a_draw() {
        use crate::tests::draw::on_device as draw;
        let Some(library) = draw::examples() else {
            return;
        };
        let output = PixelFormat::RGBA8Unorm;
        let d = draw::descriptor(&library, "sampled_fragment", output);
        each_device(Label::PaddedPhotoDraw, |name, _, device| {
            device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            device.grant_indices(IndexClass::Sampler, 1, 4).unwrap();
            let state = device
                .new_render_pipeline_state(&d, |s| Ok(vec![draw::CONSTEXPR; s.len()]))
                .unwrap();
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let color = draw::target(&device, output, TextureUsage::RENDER_TARGET);
            let queue = device.new_command_queue(1).unwrap();
            let side = draw::SIDE;
            for (index, pf, green) in [
                (1, PixelFormat::R10UnormX6, 0),
                (2, PixelFormat::RG10UnormX12, 255),
            ] {
                let mut d = TextureDescriptor::new(TextureType::Type2D, pf, side, side);
                d.usage = TextureUsage::SHADER_READ;
                let source = device.new_texture(&d, Some(index)).unwrap();
                let region = Region {
                    origin: [0; 3],
                    size: [side, side, 1],
                };
                let n = (side * side) as usize;
                let pitch = u64::from(side * 2 * index);
                let bytes = [0xff, 0xff].repeat(n * index as usize);
                source
                    .replace_region(
                        region,
                        0,
                        0,
                        HostBytes::from(&bytes[..]),
                        pitch,
                        pitch * u64::from(side),
                    )
                    .unwrap();
                let command = queue.command_buffer().unwrap();
                let mut encoder = command
                    .render_command_encoder(&draw::pass(&color, None))
                    .unwrap();
                encoder.set_render_pipeline_state(&state).unwrap();
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                encoder.set_fragment_texture(Some(&source), 0).unwrap();
                encoder
                    .draw_primitives(crate::PrimitiveType::Triangle, 3, 3, 1, 0)
                    .unwrap();
                encoder.end_encoding();
                draw::run(name, &command);
                assert_eq!(
                    draw::read(&color, 4),
                    [255, green, 0, 255].repeat(n),
                    "{name}: {pf:?}"
                );
            }
        });
    }

    /// A consumer-compiled function cannot be specialized for an integer image at dispatch.
    #[test]
    fn every_device_refuses_a_padded_photo_plane_at_a_precompiled_slot() {
        let Some(library) = library() else {
            return;
        };
        each_device(Label::PaddedPhotoCompiled, |name, _, device| {
            device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
            let pf = PixelFormat::R10UnormX6;
            let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 2, 2);
            d.usage = TextureUsage::SHADER_READ;
            let texture = device.new_texture(&d, Some(1)).unwrap();
            let function = FunctionDescriptor::new(library.function("fpv_swz_read").unwrap());
            let mut desc = ComputePipelineDescriptor::new(StageSource::Function(function.clone()));
            let compiled = device
                .translator()
                .compile_function(
                    &function,
                    &desc.lowering_inputs(),
                    &metal2vulkan::Budget::standard(),
                )
                .unwrap();
            desc.kernel = StageSource::Compiled(compiled);
            let state = device
                .new_compute_pipeline_state(&desc, crate::tests::no_constexpr_samplers)
                .unwrap();
            let queue = device.new_command_queue(1).unwrap();
            let command = queue.command_buffer().unwrap();
            let mut arena = Arena::new(&device);
            let mut encoder = command
                .compute_command_encoder(DispatchType::Serial)
                .unwrap();
            let refused = |result: Result<(), crate::Error>| {
                assert!(
                    matches!(
                        result, Err(crate::Error::Unsupported(crate::Gap::TextureFormat {
                            pixel_format,
                            cause: crate::TextureFormatCause::Conversion,
                        })) if pixel_format == pf
                    ),
                    "{name}: {result:?}"
                );
            };
            // Declaration precedes pipeline selection. Refuse at dispatch instead.
            encoder
                .use_resource(Resource::Texture(&texture), ResourceUsage::READ)
                .unwrap();
            encoder.set_compute_pipeline_state(&state).unwrap();
            encoder.set_texture(Some(&texture), 0).unwrap();
            encoder.set_buffer(Some(&arena.buffer()), 0, 0).unwrap();
            encoder.set_buffer(Some(&arena.buffer()), 0, 1).unwrap();
            refused(encoder.dispatch_threadgroups([1; 3], [1; 3]));
            encoder.end_encoding();

            // A precompiled function reading the plane by handle also cannot specialize.
            let Some(kernel) = library_at(&fixtures_dir().join("examples/heap_samples.ll")) else {
                return;
            };
            let function = FunctionDescriptor::new(kernel.function("hs_sample").unwrap());
            let mut desc = ComputePipelineDescriptor::new(StageSource::Function(function.clone()));
            let compiled = device
                .translator()
                .compile_function(
                    &function,
                    &desc.lowering_inputs(),
                    &metal2vulkan::Budget::standard(),
                )
                .unwrap();
            desc.kernel = StageSource::Compiled(compiled);
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let sampler = device
                .new_sampler_state(&SamplerDescriptor::new(), 1)
                .unwrap();
            let state = device
                .new_compute_pipeline_state(&desc, |s| Ok(vec![2; s.len()]))
                .unwrap();
            let mut encoder = command
                .compute_command_encoder(DispatchType::Serial)
                .unwrap();
            encoder
                .use_resource(Resource::Texture(&texture), ResourceUsage::READ)
                .unwrap();
            encoder.set_compute_pipeline_state(&state).unwrap();
            encoder.set_buffer(Some(&arena.buffer()), 0, 0).unwrap();
            encoder.set_buffer(Some(&arena.buffer()), 0, 1).unwrap();
            encoder.set_sampler_state(Some(&sampler), 0).unwrap();
            refused(encoder.dispatch_threadgroups([1; 3], [2, 2, 1]));
            encoder.end_encoding();
        });
    }

    /// Only the heap is declared. Neither shader has a texture slot to specialize.
    #[test]
    fn every_device_refuses_padded_photo_handles_in_declared_heaps() {
        use crate::tests::draw::on_device::{pass, readable, state as render_state, Buffers};
        use crate::{ColorAttachmentDescriptor, PrimitiveType, RenderPipelineDescriptor};
        let (Some(kernel), Some(draw)) = (
            library_at(&fixtures_dir().join("examples/heap_samples.ll")),
            library_at(&engine_dir().join("resident_draws.ll")),
        ) else {
            return;
        };

        use crate::tests::storage_element::on_device::ARGUMENT_KERNELS;
        // A uint-only writer cannot access the float plane in the same heap.
        let source = ARGUMENT_KERNELS
            .replace("write_texture_2d.v4f32", "write_texture_2d.u.v4i32")
            .replace("texture2d<float, write>", "texture2d<uint, write>")
            .replace(
                "<4 x float> <float 1.0, float 0.5, float 0.25, float 1.0>",
                "<4 x i32> <i32 7, i32 0, i32 0, i32 1>",
            )
            .replace("<4 x float>, i32, i32)", "<4 x i32>, i32, i32)");
        let writer = match metal2vulkan_devtools::llvm_assemble_text(&source) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the uint writer"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("the uint writer: {error:?}"),
        };
        each_device(Label::PaddedPhotoHeap, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 4).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let sampler = device
                .new_sampler_state(&SamplerDescriptor::new(), 1)
                .unwrap();
            let function = |library: &Library, entry| {
                StageSource::Function(FunctionDescriptor::new(library.function(entry).unwrap()))
            };
            let desc = ComputePipelineDescriptor::new(function(&kernel, "hs_sample"));
            let compute = device
                .new_compute_pipeline_state(&desc, |s| Ok(vec![2; s.len()]))
                .unwrap();
            let mut desc = RenderPipelineDescriptor::new(function(&draw, "rd_entry_vertex"));
            desc.fragment = Some(function(&draw, "rd_entry_fragment"));
            desc.color_attachments[0] =
                Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            let render = render_state(name, &device, &desc);
            let target = readable(&device, PixelFormat::RGBA8Unorm, 1, 2);
            let pf = PixelFormat::RG10UnormX12;
            let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 2, 2);
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            let fit = device.heap_texture_size_and_align(&d).unwrap();
            let block = device
                .take_block(MemoryClass::Private, MemoryClass::Private.block_len())
                .unwrap();
            let mut integer =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::R32Uint, 2, 2);
            integer.storage_mode = StorageMode::Private;
            integer.usage = TextureUsage::SHADER_WRITE;
            let need = device.heap_texture_size_and_align(&integer).unwrap();
            let at = fit.size.next_multiple_of(need.align);
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: at + need.size,
            };
            let queue = device.new_command_queue(1).unwrap();
            let command = queue.command_buffer().unwrap();
            let mut encoder = command
                .compute_command_encoder(DispatchType::Serial)
                .unwrap();
            encoder.use_heap(block.id).unwrap();
            // Create it after the declaration, before dispatch.
            let texture = device.new_heap_texture(&d, Some(1), heap, 0).unwrap();
            let id = texture.gpu_resource_id().to_bits();
            let mut buffers = Buffers::new(&device);
            let args = buffers.of(&device, &[id.to_le_bytes(); 2].concat());
            let out = buffers.of(&device, &[0; 256]);
            encoder.set_compute_pipeline_state(&compute).unwrap();
            encoder.set_buffer(Some(&args), 0, 0).unwrap();
            encoder.set_buffer(Some(&out), 0, 1).unwrap();
            encoder.set_sampler_state(Some(&sampler), 0).unwrap();
            let dispatch = encoder.dispatch_threadgroups([1; 3], [2, 2, 1]);
            encoder.end_encoding();

            let position = buffers.of(&device, &[0; 16]);
            let words = [
                position.gpu_address(),
                id,
                sampler.gpu_resource_id().to_bits(),
            ];
            let entry = buffers.of(&device, &words.map(u64::to_le_bytes).concat());
            let mut encoder = command
                .render_command_encoder(&pass(&target, None))
                .unwrap();
            let memory = std::sync::Arc::downgrade(&device.block(block.id).unwrap());
            let held = memory.strong_count();
            for _ in 0..2 {
                encoder.use_heap(block.id).unwrap();
                assert_eq!(
                    memory.strong_count(),
                    held,
                    "{name}: already kept for compute"
                );
            }
            encoder
                .use_resource(Resource::Buffer(&position), ResourceUsage::READ)
                .unwrap();
            encoder.set_render_pipeline_state(&render).unwrap();
            encoder.set_vertex_buffer(Some(&entry), 0, 0).unwrap();
            encoder.set_fragment_buffer(Some(&entry), 0, 0).unwrap();
            let draw = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
            encoder.end_encoding();
            let refused = |result: &Result<(), crate::Error>| {
                matches!(
                    result, Err(crate::Error::Unsupported(crate::Gap::TextureFormat {
                        pixel_format,
                        cause: crate::TextureFormatCause::Conversion,
                    })) if *pixel_format == pf
                )
            };
            assert!(
                refused(&dispatch) && refused(&draw),
                "{name}: {dispatch:?} {draw:?}"
            );

            {
                let dst = device
                    .new_heap_texture(&integer, Some(4), heap, at)
                    .unwrap();
                let writer = state(&device, &writer, "argument_write");
                let arg = buffers.of(&device, &dst.gpu_resource_id().to_bits().to_le_bytes());
                let queue = device.new_command_queue(1).unwrap();
                let cmd = queue.command_buffer().unwrap();
                let mut enc = cmd.compute_command_encoder(DispatchType::Serial).unwrap();
                enc.use_heap(block.id).unwrap();
                enc.use_resource(Resource::Texture(&dst), ResourceUsage::WRITE)
                    .unwrap();
                enc.set_compute_pipeline_state(&writer).unwrap();
                enc.set_buffer(Some(&arg), 0, 0).unwrap();
                enc.dispatch_threadgroups([1; 3], [2, 2, 1]).unwrap();
                enc.end_encoding();
                cmd.commit().unwrap();
                finished(name, &cmd);
                assert_eq!(cmd.error(), None);
            }
            // Neither an unrelated block nor the original block after release is affected.
            let kept = [
                device.block(block.id).unwrap(),
                device.block(position.block()).unwrap(),
            ];
            let mut heaps = crate::texture::DeclaredHeaps::default();
            heaps.insert(position.block(), 1);
            heaps.check_float_handles(&kept).unwrap();
            assert!(heaps.insert(block.id, 0));
            assert!(!heaps.insert(block.id, 0));
            let view = texture
                .new_texture_view(pf, TextureType::Type2D, 0..1, 0..1, Some(3))
                .unwrap();
            drop(texture);
            assert!(refused(&heaps.check_float_handles(&kept)));
            drop(view);
            heaps.check_float_handles(&kept).unwrap();
        });
    }

    #[test]
    fn every_device_reads_samples_and_gathers_extended_range_values() {
        let Some(library) = library() else {
            return;
        };
        let Some(samples) = library_at(&engine_dir().join("xr_samples.ll")) else {
            return;
        };
        each_device(Label::ExtendedRangeKernels, |name, _, device| {
            let half = state(&device, &samples, "xr_sample_runtime_half");
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = SamplerDescriptor::new();
            d.min_filter = SamplerMinMagFilter::Linear;
            d.mag_filter = SamplerMinMagFilter::Linear;
            let linear =
                (device.new_sampler_state(&d, 2)).unwrap_or_else(|error| panic!("{name}: {error}"));
            d.s_address_mode = SamplerAddressMode::ClampToBorderColor;
            d.border_color = SamplerBorderColor::OpaqueWhite;
            let white = device.new_sampler_state(&d, 3).unwrap();
            d.s_address_mode = SamplerAddressMode::ClampToEdge;
            d.mip_filter = metal2vulkan::metal::SamplerMipFilter::Nearest;
            d.lod_min_clamp = 1.0;
            let upper = device.new_sampler_state(&d, 4).unwrap();
            let read = state(&device, &library, "fpv_swz_read");
            let sample = state(&device, &library, "fpv_swz_sample");
            // Lavapipe's conversion of a field (`lavapipe_sample`), the copy_cause tests' cfg.
            let lavapipe = cfg!(m2v_cpu_icd);
            let gathers = ["x", "y", "z", "w"]
                .map(|c| state(&device, &library, &format!("fpv_swz_gather_{c}")));
            use TextureSwizzle::{Alpha, Blue, Red, Zero};
            for format in [PixelFormat::BGR10XR, PixelFormat::BGRA10XR, SRGB] {
                let texel_bytes = if format == PixelFormat::BGRA10XR {
                    8
                } else {
                    4
                };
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
                    assert!(
                        agrees(format, got[i], *w),
                        "{name}: {format:?}: read {i}: {:?} for {w:?}",
                        got[i]
                    );
                    let n = got_nearest[i];
                    // A `BGRA10_XR` texel whose fields' low 6 bits hold ones samples them in,
                    // within `63/64` of a code step (the runtime's known gaps).
                    match format == PixelFormat::BGRA10XR && i % 2 == 1 {
                        false => {
                            let w = match lavapipe && format != SRGB {
                                true => lavapipe_sample(format, CODES[i]),
                                false => *w,
                            };
                            assert!(
                                agrees(format, n, w),
                                "{name}: {format:?}: sample {i}: {n:?} for {w:?}"
                            );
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
                    assert!(
                        agrees(format, got, w),
                        "{name}: {format:?}: gather {c}: {got:?} for {w:?}"
                    );
                }
                let got = run(&device, (&sample, &texture, &linear), &between)[0];
                let mean: [f32; 4] =
                    std::array::from_fn(|c| quad.iter().map(|v| v[c]).sum::<f32>() * 0.25);
                if format == SRGB {
                    assert!(
                        agrees(format, got, mean),
                        "{name}: sRGB linear {got:?} for {mean:?}"
                    );
                } else {
                    // The device's filter and the low bits of two BGRA10_XR texels.
                    assert!(
                        (0..3).all(|c| (got[c] - mean[c]).abs() < 1e-3 + LOW_BITS / 2.0),
                        "{name}: {format:?}: linear {got:?} for {mean:?}"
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
                    assert!(
                        agrees(format, got[i], w),
                        "{name}: {format:?}: view read {i}: {:?} for {w:?}",
                        got[i]
                    );
                }
                for (c, gather) in gathers.iter().enumerate() {
                    let got = run(&device, (gather, &view, &nearest), &between)[0];
                    let w: [f32; 4] = std::array::from_fn(|k| swizzled(quad[k], swizzle)[c]);
                    assert!(
                        agrees(format, got, w),
                        "{name}: {format:?}: view gather {c}: {got:?} for {w:?}"
                    );
                }
                if format == SRGB {
                    // Horizontal and four-tap footprints, partly and fully outside the
                    // left edge too. A swizzle moves red to the alpha lane.
                    let positions = [
                        point(1.75 / W as f32, 0.5 / H as f32),
                        point(2.25 / W as f32, 0.5 / H as f32),
                        between[0],
                        point(0.0, 0.5 / H as f32),
                        point(-0.5 / W as f32, 0.5 / H as f32),
                        point(
                            (1.5 + 169.0 / 256.0) / W as f32,
                            (0.5 + 101.0 / 256.0) / H as f32,
                        ),
                        point(
                            (1.5 + 155.0 / 256.0) / W as f32,
                            (0.5 + 27.0 / 256.0) / H as f32,
                        ),
                        point(
                            (1.5 + 212.0 / 256.0) / W as f32,
                            (0.5 + 20.0 / 256.0) / H as f32,
                        ),
                        point((1.5 + 8.0 / 256.0) / W as f32, 0.5 / H as f32),
                        point((1.5 + 214.0 / 256.0) / W as f32, 0.5 / H as f32),
                    ];
                    let samples = run(&device, (&sample, &view, &white), &positions);
                    // Use the device's own decoded texels. For the last two
                    // 2D positions, rounding just the sum would move the red
                    // channel a step on Metal (637 for 636, -1902 for -1903).
                    let weighted = |x: f64, y: f64| {
                        std::array::from_fn(|c| {
                            let term = |i: usize, w: f64| {
                                (f64::from(got[i][c]) * 8192.0 * 512.0 * w).floor()
                            };
                            let sum = term(1, (1.0 - x) * (1.0 - y))
                                + term(2, x * (1.0 - y))
                                + term(5, (1.0 - x) * y)
                                + term(6, x * y);
                            (sum / 512.0 + 0.5).floor() as f32 / 8192.0
                        })
                    };
                    let border = swizzled([1.0; 4], swizzle);
                    let edge = std::array::from_fn(|c| {
                        ((border[c] + got[0][c]) * 4096.0 + 0.5).floor() / 8192.0
                    });
                    let expected = [
                        weighted(0.25, 0.0),
                        weighted(0.75, 0.0),
                        weighted(0.5, 0.5),
                        edge,
                        border,
                        weighted(169.0 / 256.0, 101.0 / 256.0),
                        weighted(155.0 / 256.0, 27.0 / 256.0),
                        weighted(212.0 / 256.0, 20.0 / 256.0),
                        weighted(8.0 / 256.0, 0.0),
                        weighted(214.0 / 256.0, 0.0),
                    ];
                    // On an M4 Pro the last two samples' red lanes round from
                    // 7802 and -2245 steps to 7804 and -2246, ties away from zero.
                    let halves = run_as(&device, (&half, &view, &white), &positions, true);
                    let narrow = |v: f32| {
                        if v == 0.0 {
                            return v;
                        }
                        let step = 2f32.powi(v.abs().log2().floor() as i32 - 10);
                        (v / step).round() * step
                    };
                    for (i, (v, w)) in samples.into_iter().zip(expected).enumerate() {
                        assert_eq!(v, w, "{name}: sRGB view sample {i}");
                        assert_eq!(halves[i], w.map(narrow), "{name}: half view sample {i}");
                    }
                }
                drop((view, texture));
                if format == SRGB {
                    // The same kernel and slot can next take a mip chain. The
                    // sampler clamps past the black base to the white level.
                    d.mipmap_level_count = 2;
                    let chain = device.new_texture(&d, Some(1)).unwrap();
                    for (level, w, h, code) in [(0, W, H, 384), (1, W / 2, H / 2, 894)] {
                        let data = bytes_of(SRGB, &vec![[code; 4]; (w * h) as usize]);
                        let region = Region {
                            origin: [0; 3],
                            size: [w, h, 1],
                        };
                        let pitch = u64::from(w) * 4;
                        chain
                            .replace_region(
                                region,
                                level,
                                0,
                                HostBytes::from(&data[..]),
                                pitch,
                                pitch * u64::from(h),
                            )
                            .unwrap();
                    }
                    let v = run(&device, (&sample, &chain, &upper), &between)[0];
                    assert!(agrees(SRGB, v, [1.0; 4]), "{name}: sRGB mip level {v:?}");
                }
            }
            println!(
                "{name}: extended-range textures read, sampled and gathered as Metal's values"
            );
        });
    }

    /// `hs_sample` samples a 2 by 2 `BGRA10_XR` texture through its `half` argument beside
    /// an XR texture or a padded photo plane through its `float` argument. The constexpr
    /// sampler is nearest. The slot's sampler is linear for the photo planes.
    #[test]
    fn every_device_samples_extended_range_textures_through_an_argument_buffer() {
        let Some(library) = library_at(&fixtures_dir().join("examples/heap_samples.ll")) else {
            return;
        };
        each_device(Label::ExtendedRangeArgumentBuffer, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut desc = SamplerDescriptor::new();
            desc.min_filter = SamplerMinMagFilter::Linear;
            desc.mag_filter = SamplerMinMagFilter::Linear;
            let linear = device.new_sampler_state(&desc, 3).unwrap();
            let function = library.function("hs_sample").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            // The constexpr sampler at index 2, beside the slot's sampler at 1.
            let state = (device
                .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![2; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: hs_sample: {error}"));
            let codes = &CODES[..4];
            let plane =
                |format| matches!(format, PixelFormat::R10UnormX6 | PixelFormat::RG10UnormX12);
            let made = |format: PixelFormat, index: u32| {
                let texel_bytes = match format {
                    PixelFormat::R10UnormX6 => 2,
                    PixelFormat::BGRA10XR => 8,
                    _ => 4,
                };
                let side = if plane(format) { 3 } else { 2 };
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
                d.usage = TextureUsage::SHADER_READ;
                let texture = (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let whole = Region {
                    origin: [0; 3],
                    size: [side, side, 1],
                };
                let written = match format {
                    // The four codes lie at the corners. The zero cross makes each
                    // linear sample 9/16 of its corner, even with every padding bit set.
                    PixelFormat::R10UnormX6 | PixelFormat::RG10UnormX12 => [
                        codes[0], [0; 4], codes[1], [0; 4], [0; 4], [0; 4], codes[2], [0; 4],
                        codes[3],
                    ]
                    .iter()
                    .flat_map(|texel| {
                        texel[..texel_bytes as usize / 2]
                            .iter()
                            .flat_map(|c| (((c << 6) | 63) as u16).to_le_bytes())
                    })
                    .collect(),
                    _ => bytes_of(format, codes),
                };
                let side = u64::from(side);
                let row = side * texel_bytes;
                (texture.replace_region(
                    whole,
                    0,
                    0,
                    HostBytes::from(&written[..]),
                    row,
                    row * side,
                ))
                .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                texture
            };
            let h = made(PixelFormat::BGRA10XR, 1);
            for format in [
                PixelFormat::BGR10XR,
                SRGB,
                PixelFormat::R10UnormX6,
                PixelFormat::RG10UnormX12,
            ] {
                let f = made(format, 2);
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
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder
                    .set_compute_pipeline_state(&state)
                    .expect("the state");
                encoder
                    .set_buffer(Some(&held), 0, 0)
                    .expect("the argument buffer");
                encoder.set_buffer(Some(&out), 0, 1).expect("the output");
                let sampler = if plane(format) { &linear } else { &nearest };
                (encoder.set_sampler_state(Some(sampler), 0)).expect("the sampler");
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
                let floats =
                    unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 64) };
                for (i, &c) in codes.iter().enumerate() {
                    let half = texel(PixelFormat::BGRA10XR, c);
                    let padded = plane(format);
                    let float = if padded {
                        let green = if format == PixelFormat::RG10UnormX12 {
                            c[1]
                        } else {
                            0
                        };
                        [c[0] as f32 / 1023.0, green as f32 / 1023.0, 0.0, 1.0]
                    } else {
                        texel(format, c)
                    };
                    let at = |k: usize| -> [f32; 4] {
                        std::array::from_fn(|j| floats[16 * i + 4 * k + j])
                    };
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
                        let float = match cfg!(m2v_cpu_icd) && format == PixelFormat::BGR10XR {
                            true => lavapipe_sample(format, c),
                            false => float,
                        };
                        let float = match (padded, k) {
                            (true, 2) => [float[0] * 0.5625, float[1] * 0.5625, 0.0, 1.0],
                            _ => float,
                        };
                        let got = at(k + 1);
                        assert!(
                            if padded {
                                (0..4).all(|j| (got[j] - float[j]).abs() <= f32::EPSILON)
                            } else {
                                agrees(format, got, float)
                            },
                            "{name}: {format:?} {through} {i}: {got:?} for {float:?}"
                        );
                    }
                }
            }
            drop((state, nearest, h));
            println!("{name}: extended-range textures sampled through an argument buffer");
        });
    }

    /// The edge of the handle route (the runtime's README, known gaps): a dispatch encoded while no
    /// texture with a second plane lives on the device runs its kernel's content lowered without
    /// the planes (`LoweringInputs::two_plane_handles` off), and an `RGB10A8_2P_XR10` texture made
    /// in the heap the encoder uses after that dispatch, whose resource ID the argument buffer then
    /// holds, is read there without its plane: `hs_sample`'s samples of it answer alpha 1, the
    /// color plane's, at both members. Nothing past a set is indexed: the base content's layout
    /// holds sets 0 and 1, and the handle's element lies in set 1's arrays; the validation layer
    /// reports nothing (`each_device`'s watch), and no two-plane content is made or launched.
    #[test]
    fn every_device_reads_a_two_plane_texture_made_after_its_dispatch_without_its_plane() {
        let Some(library) = library_at(&fixtures_dir().join("examples/heap_samples.ll")) else {
            return;
        };
        each_device(Label::TwoPlaneHandleEdge, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let function = library.function("hs_sample").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (device
                .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![2; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: hs_sample: {error}"));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGB10A82PXR10, 2, 2);
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            let fit = (device.heap_texture_size_and_align(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: fit.size,
            };
            let mut arena = Arena::new(&device);
            let held = arena.buffer();
            let out = arena.buffer();
            let counters = device.counters();
            let before = counters.metrics();
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let step = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            step(encoder.set_compute_pipeline_state(&state));
            step(encoder.set_buffer(Some(&held), 0, 0));
            step(encoder.set_buffer(Some(&out), 0, 1));
            step(encoder.set_sampler_state(Some(&nearest), 0));
            step(encoder.use_heap(block.id));
            step(encoder.dispatch_threadgroups([1, 1, 1], [2, 2, 1]));
            // The texture lives only now, after the dispatch chose its content.
            let texture = (device.new_heap_texture(&d, Some(1), heap, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let id = texture.gpu_resource_id().to_bits().to_le_bytes();
            let ids: Vec<u8> = id.iter().chain(&id).copied().collect();
            let contents = held.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds 256 bytes, at least the 16 written, and its command buffer is
            // not committed.
            unsafe { (ids.as_ptr()).copy_to_nonoverlapping(contents.as_ptr(), ids.len()) };
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the host;
            // the buffer holds 256 bytes, the 16 float4s written.
            let floats = unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 64) };
            // Each texel's four samples: the `half` member's and the `float` member's, through the
            // constexpr sampler and the slot's. The texels' colour is the heap's, unwritten.
            for (i, sample) in floats.as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(
                    sample[3], 1.0,
                    "{name}: sample {i}'s alpha, the color plane's"
                );
            }
            let after = counters.metrics();
            assert_eq!(
                (after.two_plane_contents, after.two_plane_launches),
                (before.two_plane_contents, before.two_plane_launches),
                "{name}: the base content ran"
            );
            drop((command_buffer, queue, state, nearest, texture));
            println!(
                "{name}: a two-plane texture made after its dispatch is read without its plane"
            );
        });
    }

    /// Metal's texel of `codes` in `RGB10A8_2P_XR10` whose alpha plane holds zero: `BGR10_XR`'s
    /// color, alpha 0; lavapipe's nearest sample of it where `lavapipe` ([`lavapipe_sample`]).
    fn two_plane_texel(codes: [u32; 4], lavapipe: bool) -> [f32; 4] {
        let mut texel = match lavapipe {
            true => lavapipe_sample(PixelFormat::BGR10XR, codes),
            false => texel(PixelFormat::BGR10XR, codes),
        };
        texel[3] = 0.0;
        texel
    }

    /// The bytes `replaceRegion:` takes of an `RGB10A8_2P_XR10` texture of `codes`: its color
    /// words, `BGR10_XR`'s ([`bytes_of`]), which `getBytes:` and a blit move alone.
    fn two_plane_bytes(codes: &[[u32; 4]]) -> Vec<u8> {
        bytes_of(PixelFormat::BGR10XR, codes)
    }

    /// An `RGB10A8_2P_XR10` texture of shader-read usage, `w` by `h` of `codes`, at `index`.
    fn two_plane(
        device: &Device,
        name: &str,
        (w, h): (u32, u32),
        codes: &[[u32; 4]],
        index: u32,
    ) -> Texture {
        let format = PixelFormat::RGB10A82PXR10;
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, w, h);
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Shared;
        let texture = (device.new_texture(&d, Some(index)))
            .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
        let whole = Region {
            origin: [0; 3],
            size: [w, h, 1],
        };
        let written = two_plane_bytes(codes);
        let row = 4 * u64::from(w);
        (texture.replace_region(
            whole,
            0,
            0,
            HostBytes::from(&written[..]),
            row,
            row * u64::from(h),
        ))
        .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
        texture
    }

    /// The bytes `getBytes:` reads of `texture`, `w` by `h` words.
    fn words_of(texture: &Texture, name: &str, (w, h): (u32, u32)) -> Vec<u8> {
        let whole = Region {
            origin: [0; 3],
            size: [w, h, 1],
        };
        let row = 4 * u64::from(w);
        let mut back = vec![0u8; (row * u64::from(h)) as usize];
        (texture.get_bytes(&mut back, row, row * u64::from(h), whole, 0, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        back
    }

    #[test]
    fn every_device_reads_samples_and_gathers_two_plane_values() {
        let Some(library) = library() else {
            return;
        };
        let Some(heap) = library_at(&fixtures_dir().join("examples/heap_samples.ll")) else {
            return;
        };
        each_device(Label::TwoPlaneKernels, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 6))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 5))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = SamplerDescriptor::new();
            d.min_filter = SamplerMinMagFilter::Linear;
            d.mag_filter = SamplerMinMagFilter::Linear;
            let linear =
                (device.new_sampler_state(&d, 2)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let border = |color, index| {
                let mut d = SamplerDescriptor::new();
                d.s_address_mode = SamplerAddressMode::ClampToBorderColor;
                d.t_address_mode = SamplerAddressMode::ClampToBorderColor;
                d.border_color = color;
                (device.new_sampler_state(&d, index))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let white = border(SamplerBorderColor::OpaqueWhite, 3);
            let clear = border(SamplerBorderColor::TransparentBlack, 4);
            let read = state(&device, &library, "fpv_swz_read");
            let sample = state(&device, &library, "fpv_swz_sample");
            let lavapipe = cfg!(m2v_cpu_icd);
            let gathers = ["x", "y", "z", "w"]
                .map(|c| state(&device, &library, &format!("fpv_swz_gather_{c}")));
            let texture = two_plane(&device, name, (W, H), &CODES, 1);
            let written = two_plane_bytes(&CODES);
            assert_eq!(
                words_of(&texture, name, (W, H)),
                written,
                "{name}: the words come back"
            );
            // A blit moves the color words, and the destination's alpha plane stays its own.
            let copy = two_plane(&device, name, (W, H), &[[0; 4]; 8], 2);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            (blit.copy_from_texture(
                &texture,
                TexturePlace::default(),
                [W, H, 1],
                &copy,
                TexturePlace::default(),
            ))
            .unwrap_or_else(|error| panic!("{name}: the blit: {error}"));
            blit.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(
                words_of(&copy, name, (W, H)),
                written,
                "{name}: the blit's words"
            );

            let want: Vec<[f32; 4]> = CODES.iter().map(|&c| two_plane_texel(c, false)).collect();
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
            for (label, texture) in [("texture", &texture), ("blit", &copy)] {
                let got = run(&device, (&read, texture, &nearest), &texels);
                let got_nearest = run(&device, (&sample, texture, &nearest), &centres);
                for (i, w) in want.iter().enumerate() {
                    assert_eq!(bits(got[i]), bits(*w), "{name}: {label}: read {i}");
                    let w = two_plane_texel(CODES[i], lavapipe);
                    assert_eq!(bits(got_nearest[i]), bits(w), "{name}: {label}: sample {i}");
                }
            }
            // Between texels (1, 0), (2, 0), (1, 1) and (2, 1), as the formats' test above.
            let between = [point(2.0 / W as f32, 1.0 / H as f32)];
            let at = |x: usize, y: usize| want[y * W as usize + x];
            let quad = [at(1, 1), at(2, 1), at(2, 0), at(1, 0)];
            for (c, gather) in gathers.iter().enumerate() {
                let got = run(&device, (gather, &texture, &nearest), &between)[0];
                let w: [f32; 4] = std::array::from_fn(|k| quad[k][c]);
                assert_eq!(bits(got), bits(w), "{name}: gather {c}");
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
                assert!(diff < 1e-3, "{name}: linear {c}: {got:?} for {w}");
            }
            assert_eq!(got[3].to_bits(), 0, "{name}: linear alpha: {got:?}");
            // Past the left edge: the plane's border, opaque white's alpha 1, transparent black's 0.
            let outside = [point(-0.5, 0.25)];
            let got = run(&device, (&sample, &texture, &white), &outside)[0];
            assert_eq!(got[3], 1.0, "{name}: opaque white's alpha: {got:?}");
            let got = run(&device, (&sample, &texture, &clear), &outside)[0];
            assert_eq!(
                got[3].to_bits(),
                0,
                "{name}: transparent black's alpha: {got:?}"
            );

            // Through an argument buffer: `hs_sample`'s `half` member a `BGRA10_XR` texture, its
            // `float` member this format's, each 2 by 2 of the first four texels.
            let function = heap.function("hs_sample").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            // The constexpr sampler at index 5, past the states'.
            let state = (device
                .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![5; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: hs_sample: {error}"));
            let four = &CODES[..4];
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::BGRA10XR, 2, 2);
            d.usage = TextureUsage::SHADER_READ;
            let h = (device.new_texture(&d, Some(5)))
                .unwrap_or_else(|error| panic!("{name}: BGRA10_XR: {error}"));
            let whole = Region {
                origin: [0; 3],
                size: [2, 2, 1],
            };
            let half_bytes = bytes_of(PixelFormat::BGRA10XR, four);
            (h.replace_region(whole, 0, 0, HostBytes::from(&half_bytes[..]), 16, 32))
                .unwrap_or_else(|error| panic!("{name}: BGRA10_XR: {error}"));
            let f = two_plane(&device, name, (2, 2), four, 6);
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
            for (i, &c) in four.iter().enumerate() {
                let w = two_plane_texel(c, lavapipe);
                for (k, through) in [(1, "constexpr"), (3, "slot")] {
                    let got: [f32; 4] = std::array::from_fn(|j| floats[16 * i + 4 * k + j]);
                    assert_eq!(bits(got), bits(w), "{name}: argument buffer {through} {i}");
                }
            }
            drop((command_buffer, queue, state, h, f, copy, texture));
            drop((nearest, linear, white, clear));
            println!("{name}: two-plane textures read, sampled and gathered as Metal's values");
        });
    }

    /// The 64 `half` outputs of the draw, red, green, blue and alpha of each: codes' values and
    /// their neighbours a `half` step either side, the ends of the range and past them, NaN, the
    /// infinities and both zeros.
    fn outputs() -> Vec<[u16; 4]> {
        use metal2vulkan::metal::format::ExtendedRange;
        let half = |v: f32| half_bits(v);
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            -0.752_941_2,
            1.252_941_2,
            -2.0,
            3.0,
            1.0,
            0.5,
            -0.5,
        ];
        let x = ExtendedRange::Bgra10 { srgb: false };
        let mut values: Vec<f32> = specials.to_vec();
        for c in (0..1024).step_by(23) {
            let v = x.read_value(c, false).expect("a code's value");
            values.push(v);
            values.push(f32::from_bits(v.to_bits() + 1));
            values.push(f32::from_bits(v.to_bits().saturating_sub(1)));
        }
        (0..64)
            .map(|i| {
                let at = |k: usize| half(values[(i * 4 + k * 17) % values.len()]);
                [at(0), at(1), at(2), at(3)]
            })
            .collect()
    }

    /// The `half` bits nearest `v`, ties to even, a NaN a quiet one.
    fn half_bits(v: f32) -> u16 {
        if v.is_nan() {
            return 0x7e00;
        }
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let a = v.abs();
        if a >= 65520.0 {
            return sign | 0x7c00;
        }
        if a < 6.103_515_6e-5 {
            let q = (a / 5.960_464_5e-8).round_ties_even() as u16;
            return sign | q;
        }
        let e = (a.to_bits() >> 23) as i32 - 127;
        let m = a / 2f32.powi(e) - 1.0;
        let q = (m * 1024.0).round_ties_even() as u32;
        let (e, q) = if q == 1024 { (e + 1, 0) } else { (e, q) };
        sign | (((e + 15) as u16) << 10) | q as u16
    }

    /// The `f32` value of `half` bits `h`.
    fn half_value(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let e = i32::from((h >> 10) & 0x1f);
        let m = f32::from(h & 0x3ff);
        match e {
            0 => sign * m * 5.960_464_5e-8,
            31 if m == 0.0 => sign * f32::INFINITY,
            31 => f32::NAN,
            _ => sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
        }
    }

    /// The bytes Metal stores for the codes `codes` (red first) in `format`: `BGR10_XR`'s word
    /// with its top two bits ones, `BGRA10_XR`'s four fields, blue first, each code times 64.
    fn stored(format: PixelFormat, codes: [u32; 4]) -> Vec<u8> {
        let [r, g, b, a] = codes;
        match format {
            PixelFormat::BGR10XR | SRGB => (b | g << 10 | r << 20 | 3 << 30).to_le_bytes().to_vec(),
            _ => [b, g, r, a]
                .iter()
                .flat_map(|c| ((c << 6) as u16).to_le_bytes())
                .collect(),
        }
    }

    /// The codes Metal stores for the value `v` of each channel (red first).
    fn codes(format: PixelFormat, v: [f32; 4]) -> [u32; 4] {
        let x = metal2vulkan::metal::format::ExtendedRange::of_codes(format).expect("XR format");
        std::array::from_fn(|c| x.write_code(v[c], c == 3).expect("a code"))
    }

    /// The codes Metal's blend of one and zero, added, stores for the value `v` of each channel
    /// (red first): the value clamped as its blend clamps its source, each color channel to the
    /// values of codes 0 and 1022 as the linear codes read them, `(c - 384) / 510`, a NaN to code
    /// 0's, alpha to `[0, 1]`, a NaN to 0. `BGR10_XR_sRGB`'s source is a linear-light value, so it
    /// is clamped to the same before the sRGB encode (code 947 at the top), not to the decodes of
    /// its own codes.
    fn blended_codes(format: PixelFormat, v: [f32; 4]) -> [u32; 4] {
        let linear = metal2vulkan::metal::format::ExtendedRange::of_codes(PixelFormat::BGR10XR)
            .expect("XR format");
        let low = linear.read_value(0, false).expect("lowest code");
        let high = linear.read_value(1022, false).expect("highest blend code");
        codes(
            format,
            std::array::from_fn(|c| {
                let (lo, hi) = match c {
                    3 => (0.0, 1.0),
                    _ => (low, high),
                };
                match v[c].is_nan() {
                    true => lo,
                    false => v[c].clamp(lo, hi),
                }
            }),
        )
    }

    /// The pass whose load clears the target [`blend_srgb`] blends over.
    #[derive(Clone, Copy, PartialEq)]
    enum Cleared {
        /// The drawing pass.
        ByItsPass,
        /// A pass of its own, ended before the drawing pass, which loads the target.
        Before,
    }

    /// Two color attachments and one sample. At half opacity over green the red
    /// and green channels must both be linear 0.5 (code 759). Averaging their encoded values
    /// would give 639. A second draw adds to the first in the same pass. `cleared` says which pass
    /// clears the target to that green.
    fn blend_srgb(name: &str, device: &Device, library: &Library, cleared: Cleared) {
        use crate::tests::draw::on_device::{
            descriptor, floats, pass, read, run, state, target, Buffers, SIDE,
        };
        use crate::texture::TextureObject;
        use crate::{
            Buffer, ClearColor, ColorAttachmentDescriptor, LoadAction, PrimitiveType,
            RenderPassDescriptor, RenderPipelineState,
        };
        use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};

        let _grant = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
        let mut d = TextureDescriptor::new(TextureType::Type2D, SRGB, SIDE, SIDE);
        d.storage_mode = StorageMode::Shared;
        d.usage = TextureUsage::UNKNOWN;
        let color = device.new_texture(&d, Some(1)).expect("XR target");
        let extra = PixelFormat::R8Unorm;
        let other = target(device, extra, TextureUsage::RENDER_TARGET);
        let in_place = device.core().tile_image_color_read
            || (!device.core().feedback_loop && color.takes_input() && other.takes_input());
        let pipeline = |src, dst, op, mask, alpha_to_one| {
            let mut d = descriptor(library, "colored_fragment", SRGB);
            d.alpha_to_one = alpha_to_one;
            d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(extra));
            let c = d.color_attachments[0].as_mut().expect("one color");
            c.blending_enabled = true;
            c.source_rgb_blend_factor = src;
            c.destination_rgb_blend_factor = dst;
            c.rgb_blend_operation = op;
            c.write_mask = mask;
            c.source_alpha_blend_factor = src;
            c.destination_alpha_blend_factor = dst;
            state(name, device, &d)
        };
        let over = pipeline(
            F::SourceAlpha,
            F::OneMinusSourceAlpha,
            O::Add,
            M::ALL,
            false,
        );
        let add = pipeline(F::One, F::One, O::Add, M::ALL, false);
        let mut buffers = Buffers::new(device);
        let positions = buffers.of(device, &floats(&[-1., -1., 3., -1., -1., 3.]));
        let first = buffers.of(device, &floats(&[1., 0., -0.25, 0.5].repeat(3)));
        let second = buffers.of(device, &floats(&[0.75, -0.25, 0.125, 0.].repeat(3)));
        let mut p = pass(&color, None);
        p.color_attachments[0].clear_color = ClearColor::new(0., 1., 0., 1.);
        p.color_attachments[1].texture = Some(other);
        let queue = device.new_command_queue(1).expect("queue");
        let mixed = [0.5, 0.5, -0.125, 1.];
        // The second draw fetches the first draw's stored codes. Near zero, adding
        // 0.125 back to the quantized blue is distinguishable from adding it to -0.125.
        let [r, g, b, _] = texel(SRGB, codes(SRGB, mixed)).map(|v| half_value(half_bits(v)));
        let added = [r + 0.75, g - 0.25, b + 0.125, 1.];
        let check = |pass: &RenderPassDescriptor,
                     draws: &[(&RenderPipelineState, &Buffer)],
                     expected: [f32; 4],
                     reads: u64,
                     what: &str| {
            let counters = device.counters();
            let before = counters.metrics();
            let cb = queue.command_buffer().expect("command buffer");
            let mut pass = pass.clone();
            if cleared == Cleared::Before
                && pass.color_attachments[0].load_action == LoadAction::Clear
            {
                let clear = cb.render_command_encoder(&pass).expect("clearing encoder");
                clear.end_encoding();
                pass.color_attachments[0].load_action = LoadAction::Load;
            }
            let mut enc = cb.render_command_encoder(&pass).expect("encoder");
            enc.set_vertex_buffer(Some(&positions), 0, 0)
                .expect("positions");
            for &(pipeline, colors) in draws {
                enc.set_render_pipeline_state(pipeline).expect("state");
                enc.set_vertex_buffer(Some(colors), 0, 1).expect("colors");
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("draw");
            }
            enc.end_encoding();
            run(name, &cb);
            let after = counters.metrics();
            let [r, g, b, _] = codes(SRGB, expected);
            for &bytes in read(&color, 4).as_chunks::<4>().0 {
                let word = u32::from_le_bytes(bytes);
                assert_eq!(word >> 30, 3, "{name}: {what}: padding");
                for (shift, code) in [(20, r), (10, g), (0, b)] {
                    let got = (word >> shift) & 1023u32;
                    // A saturated highlight must reach the last code, past the input clamp.
                    let tolerance = u32::from(code != 1023);
                    assert!(
                        got.abs_diff(code) <= tolerance,
                        "{name}: {what}: {word:#x} at {shift}, expected {code}, got {got}"
                    );
                }
            }
            assert_eq!(
                after.attachment_in_place_reads - before.attachment_in_place_reads,
                if in_place { reads } else { 0 },
                "{name}: {what}: in-place reads"
            );
        };
        assert_eq!(&codes(SRGB, mixed)[..2], &[759, 759]);
        check(&p, &[(&over, &first)], mixed, 1, "over");
        check(
            &p,
            &[(&over, &first), (&add, &second)],
            added,
            2,
            "over then add",
        );

        // Only attachment zero takes alpha to one. Both RGB factors see it before
        // the shader blends, even though the target has no stored alpha channel.
        if device
            .core()
            .translator
            .profile()
            .enabled()
            .features
            .contains(&metal2vulkan::device::VkFeature::AlphaToOne)
        {
            let red = buffers.of(device, &floats(&[1., 0., 0., 0.5].repeat(3)));
            check(
                &p,
                &[(&over, &red)],
                [0.5, 0.5, 0., 1.],
                1,
                "ordinary alpha",
            );
            let opaque = pipeline(F::SourceAlpha, F::OneMinusSourceAlpha, O::Add, M::ALL, true);
            check(&p, &[(&opaque, &red)], [1., 0., 0., 1.], 0, "alpha to one");
            let keep = pipeline(F::OneMinusSourceAlpha, F::SourceAlpha, O::Add, M::ALL, true);
            check(
                &p,
                &[(&keep, &red)],
                [0., 1., 0., 1.],
                1,
                "alpha to one reversed",
            );
            println!("{name}: XR sRGB alpha to one and both source-alpha factors");
        }

        // Load red with alternating padding bits. Both forms have destination alpha
        // one. The colors differ in every lane, exposing any missing R/B exchange.
        p.color_attachments[0].load_action = LoadAction::Load;
        let region = Region {
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
        };
        let words = bytes_of(SRGB, &vec![[894, 384, 384, 0]; (SIDE * SIDE) as usize]);
        let values = buffers.of(device, &floats(&[0.875, 0.25, 0.5, 0.5].repeat(3)));
        for (src, dst, op, mask, reads, rgb) in [
            (F::One, F::One, O::Add, M::RED, 1, [1.875, 0., 0.]),
            (
                F::DestinationColor,
                F::Zero,
                O::Add,
                M::ALL,
                1,
                [0.875, 0., 0.],
            ),
            (
                F::OneMinusDestinationColor,
                F::One,
                O::Add,
                M::ALL,
                1,
                [1., 0.25, 0.5],
            ),
            (
                F::Zero,
                F::OneMinusSourceColor,
                O::Add,
                M::ALL,
                1,
                [0.125, 0., 0.],
            ),
            (
                F::SourceAlphaSaturated,
                F::DestinationAlpha,
                O::Add,
                M::ALL,
                1,
                [1., 0., 0.],
            ),
            (
                F::DestinationAlpha,
                F::OneMinusDestinationAlpha,
                O::Add,
                M::ALL,
                0,
                [0.875, 0.25, 0.5],
            ),
            (
                F::SourceAlpha,
                F::Zero,
                O::Add,
                M::ALL,
                0,
                [0.4375, 0.125, 0.25],
            ),
            (F::One, F::One, O::Subtract, M::ALL, 1, [-0.125, 0.25, 0.5]),
            (
                F::One,
                F::One,
                O::ReverseSubtract,
                M::ALL,
                1,
                [0.125, -0.25, -0.5],
            ),
            (F::BlendColor, F::Zero, O::Min, M::ALL, 1, [0.875, 0., 0.]),
            (F::Zero, F::BlendAlpha, O::Max, M::ALL, 1, [1., 0.25, 0.5]),
        ] {
            color
                .replace_region(
                    region,
                    0,
                    0,
                    HostBytes::from(&words[..]),
                    u64::from(SIDE) * 4,
                    0,
                )
                .unwrap();
            let state = pipeline(src, dst, op, mask, false);
            let what = format!("{src:?} {dst:?} {op:?} {mask:?}");
            let [r, g, b] = rgb;
            check(&p, &[(&state, &values)], [r, g, b, 1.], reads, &what);
        }
        println!(
            "{name}: XR sRGB source-over, additive and 11 blend cases, in place {in_place}, feedback loop {}",
            color.looped()
        );
    }

    #[test]
    fn bgr10_xr_srgb_blends_in_linear_light() {
        let Some(library) = crate::tests::draw::on_device::examples() else {
            return;
        };
        each_device(Label::ExtendedRangeSrgbBlend, |name, _, device| {
            blend_srgb(name, &device, &library, Cleared::ByItsPass);
        });
    }

    /// The blend on a device without the attachment feedback loop's extensions
    /// (`DeviceOptions::without`), the target cleared as `cleared` says.
    fn blend_srgb_without_the_loop(label: Label, cleared: Cleared) {
        use crate::floor::ATTACHMENT_READ_EXTENSIONS;
        use crate::tests::command::on_device::each_device_with;
        let Some(library) = crate::tests::draw::on_device::examples() else {
            return;
        };
        let options = || crate::DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..crate::DeviceOptions::default()
        };
        each_device_with(label, options, |name, _, device| {
            assert!(!device.core().feedback_loop, "{name}: the loop is off");
            blend_srgb(name, &device, &library, cleared);
        });
    }

    /// A pass of its own clears the target, and the drawing pass loads it. Where the drawing pass
    /// clears the target itself and its first draw reads it in place, RADV with the feedback loop
    /// switched off reads the target as it was before the clear, a known driver fault (Radeon
    /// 780M, RADV, Mesa 26.3.2, job 105583), which
    /// [`bgr10_xr_srgb_blends_over_its_pass_s_clear_without_the_feedback_loop`] holds.
    #[test]
    fn bgr10_xr_srgb_blends_without_the_feedback_loop() {
        blend_srgb_without_the_loop(Label::ExtendedRangeSrgbInput, Cleared::Before);
    }

    /// The drawing pass clears the target as it loads, and its first draw reads the target in
    /// place, through the subpass's input attachment. A known driver fault fails this test: with
    /// the feedback loop switched off, that draw reads the target as it was before the clear, code
    /// 0 in every channel, and stores red code 651 where the blend over the clear's green gives
    /// 759 (Radeon 780M, RADV, Mesa 26.3.2, job 105583). Vulkan orders the clear before the read
    /// with no barrier: a load operation "happens-before any recorded command which accesses the
    /// sample in that render pass instance" ("Render Pass Load Operations"). RADV lists the loop's
    /// extensions on every device, so a program meets the runtime's loop there and not this path.
    #[test]
    #[ignore = "a known RADV fault with the feedback loop off; run it by name with --run-ignored only"]
    fn bgr10_xr_srgb_blends_over_its_pass_s_clear_without_the_feedback_loop() {
        blend_srgb_without_the_loop(Label::ExtendedRangeSrgbClear, Cleared::ByItsPass);
    }

    /// Every device renders both `BGR10_XR` formats and `BGRA10_XR` targets as Metal stores them, of shared and
    /// of private storage: a clear through `half`, a draw of each `half` output's kernel-write code,
    /// and a draw that blends with one and zero, added, of its clamped output's (the module docs).
    #[test]
    fn every_device_renders_extended_range_targets_as_metal_stores_them() {
        use crate::tests::draw::on_device::{run, Buffers};
        use crate::{
            BufferLayout, ClearColor, ColorAttachmentDescriptor, LoadAction, PrimitiveType,
            RenderPassDescriptor, RenderPipelineDescriptor, TexturePlace,
        };
        use metal2vulkan::metal::BlendFactor;
        let Some(library) = library_at(&engine_dir().join("rt6_samples.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        const SIDE: u32 = 8;
        let outputs = outputs();
        let clear = [0.25, -0.25, 1.175_490_196_078_431_4, 0.75];
        each_device(Label::ExtendedRangeTargets, |name, _, device| {
            for format in [PixelFormat::BGR10XR, PixelFormat::BGRA10XR, SRGB] {
                let unit = match format {
                    PixelFormat::BGR10XR | SRGB => 4,
                    _ => 8,
                };
                let state = |blended: bool| {
                    let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
                    d.fragment = Some(function("rt6_fill_rgba16float"));
                    let mut a = ColorAttachmentDescriptor::new(format);
                    // Metal's default factors: one and zero, added.
                    a.blending_enabled = blended;
                    d.color_attachments[0] = Some(a);
                    let state = (device
                        .new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                    .unwrap_or_else(|e| panic!("{name}: {format:?}: {e}"));
                    (state.finish_pipeline()).unwrap_or_else(|e| panic!("{name}: {format:?}: {e}"));
                    state
                };
                let states = [state(false), state(true)];
                // Straight alpha-over, whose color factors read the source's alpha.
                let over = (format == PixelFormat::BGR10XR).then(|| {
                    let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
                    d.fragment = Some(function("rt6_fill_rgba16float"));
                    let mut a = ColorAttachmentDescriptor::new(format);
                    a.blending_enabled = true;
                    a.source_rgb_blend_factor = BlendFactor::SourceAlpha;
                    a.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
                    a.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
                    d.color_attachments[0] = Some(a);
                    let state = (device
                        .new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                    .unwrap_or_else(|e| panic!("{name}: {format:?} over: {e}"));
                    (state.finish_pipeline())
                        .unwrap_or_else(|e| panic!("{name}: {format:?} over: {e}"));
                    state
                });
                for storage in [StorageMode::Shared, StorageMode::Private] {
                    let what = format!("{format:?} {storage:?}");
                    let mut t = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
                    t.usage = TextureUsage::RENDER_TARGET;
                    t.storage_mode = storage;
                    let target = (device.new_texture_for_views(&t))
                        .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                    let mut buffers = Buffers::new(&device);
                    let values: Vec<u8> = outputs
                        .iter()
                        .flat_map(|o| o.iter().flat_map(|h| h.to_le_bytes()))
                        .collect();
                    let values = buffers.of(&device, &values);
                    let shape =
                        buffers.of(&device, &[SIDE.to_le_bytes(), 1u32.to_le_bytes()].concat());
                    let row = SIDE as usize * unit;
                    let out = buffers.of(&device, &vec![0; row * SIDE as usize]);
                    let queue = device.new_command_queue(4).expect("a queue");
                    // The target's bytes: `getBytes` of a shared one, a blit of a private one.
                    let read = || {
                        let mut bytes = vec![0; row * SIDE as usize];
                        if storage == StorageMode::Shared {
                            let region = Region {
                                origin: [0; 3],
                                size: [SIDE, SIDE, 1],
                            };
                            let image = (row * SIDE as usize) as u64;
                            (target.get_bytes(&mut bytes, row as u64, image, region, 0, 0))
                                .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                            return bytes;
                        }
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                        let layout = BufferLayout {
                            offset: 0,
                            bytes_per_row: row as u64,
                            bytes_per_image: 0,
                        };
                        (blit.copy_from_texture_to_buffer(
                            &target,
                            TexturePlace::default(),
                            [SIDE, SIDE, 1],
                            &out,
                            layout,
                        ))
                        .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                        blit.end_encoding();
                        run(name, &command_buffer);
                        let contents = out.contents().expect("a Shared buffer");
                        // SAFETY: the buffer holds the bytes, and its command buffer completed.
                        unsafe {
                            contents
                                .as_ptr()
                                .copy_to_nonoverlapping(bytes.as_mut_ptr(), bytes.len())
                        };
                        bytes
                    };
                    // The clear alone.
                    let mut p = RenderPassDescriptor::default();
                    let c = &mut p.color_attachments[0];
                    c.texture = Some(target.clone());
                    c.load_action = LoadAction::Clear;
                    c.clear_color = ClearColor::new(clear[0], clear[1], clear[2], clear[3]);
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let encoder = (command_buffer.render_command_encoder(&p))
                        .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                    encoder.end_encoding();
                    run(name, &command_buffer);
                    let through_half = clear.map(|v| half_value(half_bits(v as f32)));
                    let want =
                        stored(format, codes(format, through_half)).repeat((SIDE * SIDE) as usize);
                    assert_eq!(read(), want, "{name}: {what}: the clear's codes");
                    // The draws over the cleared target, unblended then blended.
                    p.color_attachments[0].load_action = LoadAction::Load;
                    for (blended, state) in [false, true].into_iter().zip(&states) {
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut encoder = (command_buffer.render_command_encoder(&p))
                            .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                        let draw = |r: Result<(), crate::Error>| {
                            r.unwrap_or_else(|e| panic!("{name}: {e}"))
                        };
                        draw(encoder.set_render_pipeline_state(state));
                        draw(encoder.set_fragment_buffer(Some(&values), 0, 0));
                        draw(encoder.set_fragment_buffer(Some(&shape), 0, 1));
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        encoder.end_encoding();
                        run(name, &command_buffer);
                        let want: Vec<u8> = outputs
                            .iter()
                            .flat_map(|o| {
                                let v = o.map(half_value);
                                stored(
                                    format,
                                    if blended {
                                        blended_codes(format, v)
                                    } else {
                                        codes(format, v)
                                    },
                                )
                            })
                            .collect();
                        let got = read();
                        if format == SRGB {
                            // The device's transfer can differ from Metal's table by one code.
                            assert_eq!(got.len(), want.len());
                            for (i, (&g, &w)) in got
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .zip(want.as_chunks::<4>().0)
                                .enumerate()
                            {
                                let (g, w) = (u32::from_le_bytes(g), u32::from_le_bytes(w));
                                assert_eq!(g >> 30, 3, "{name}: {what}: top bits {i}");
                                for shift in [0, 10, 20] {
                                    let code = |word: u32| (word >> shift) & 1023u32;
                                    assert!(
                                        code(g).abs_diff(code(w)) <= 1,
                                        "{name}: {what}: pixel {i}, bit {shift}, blended {blended}: {} for {}",
                                        code(g), code(w)
                                    );
                                }
                            }
                        } else {
                            assert_eq!(
                                got, want,
                                "{name}: {what}: the draw's codes, blended {blended}"
                            );
                        }
                    }
                    // `BGR10_XR`'s straight alpha-over over words whose two top bits are ones,
                    // which its blend writes as zeros: the source's alpha read from the first
                    // output's alpha lane, its alpha factors zero.
                    if let (Some(over), StorageMode::Shared) = (&over, storage) {
                        let words: Vec<u8> = (0..SIDE * SIDE)
                            .flat_map(|_| (3u32 << 30 | 384 << 20 | 384 << 10 | 384).to_le_bytes())
                            .collect();
                        let whole = Region {
                            origin: [0; 3],
                            size: [SIDE, SIDE, 1],
                        };
                        (target.replace_region(
                            whole,
                            0,
                            0,
                            HostBytes::from(&words[..]),
                            row as u64,
                            0,
                        ))
                        .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut encoder = (command_buffer.render_command_encoder(&p))
                            .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                        let draw = |r: Result<(), crate::Error>| {
                            r.unwrap_or_else(|e| panic!("{name}: {e}"))
                        };
                        draw(encoder.set_render_pipeline_state(over));
                        draw(encoder.set_fragment_buffer(Some(&values), 0, 0));
                        draw(encoder.set_fragment_buffer(Some(&shape), 0, 1));
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        encoder.end_encoding();
                        run(name, &command_buffer);
                        let got = read();
                        let tops: Vec<u32> = got
                            .chunks(4)
                            .map(|w| u32::from_le_bytes(w.try_into().expect("a word")) >> 30)
                            .collect();
                        assert!(
                            tops.iter().all(|&t| t == 0),
                            "{name}: {what}: over: the words' top bits {tops:?}"
                        );
                    }
                    drop((queue, target));
                }
                drop((states, over));
            }
            println!("{name}: extended-range targets render as Metal stores them");
        });
    }
}

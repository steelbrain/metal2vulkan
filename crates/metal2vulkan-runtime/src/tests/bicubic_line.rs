//! A kernel that samples a 1D texture through a bicubic constexpr sampler (the owned fixture
//! `engine/bcu_forms`, whose lane 8 is `l.sample(bicubic_edge, uv.x)`: clamp to edge, normalized
//! coordinates), under a device cfg on every device of the cfg's kind, against Metal's answer:
//! Metal on an Apple M3 Max (macOS 27.0.1) ran the fixture's MSL over the same textures and
//! points. The 1D texture holds 8 texels of `RGBA32Float`, `RGBA16Float` or `RGBA8Unorm`, and
//! the 16 points sample it at fractions `k / 256` between two texels (Metal rounds the fraction
//! half up: a point `1/512` past a texel centre takes `k = 1`, one `1/1024` past takes `k = 0`),
//! and before and past both ends.
//!
//! Metal filters a 1D texture bilinearly over taps `i` and `i + 1`, whatever its format: at
//! `x = 3.0` it reads `6.5` between texels `4` and `9`, where a Catmull-Rom sum reads `6.25`.
//! The pipeline pushes the slot's `BicubicTexels` word. The float formats' samples equal Metal's
//! (their sums are exact on every device); an `RGBA8Unorm` sample lies within a sixteenth of a
//! code of Metal's, `PrecisionNote::BicubicFilterArithmetic`'s bound at 8 bits.
//!
//! `llvm-as` assembles the kernel; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::pipeline::FieldValue;
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::{floats, Buffers};
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, Device, DispatchType, FunctionDescriptor, HostBytes, IndexClass,
        Library, NumberedSampler, PixelFormat, PrecisionNote, Region, StageSource, StorageMode,
        Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{engine_dir, llvm_assemble, AssembleError};

    /// The 1D texture's width.
    const WIDTH: u32 = 8;
    /// The kernel's 1D texture slot, and its `float4`s a thread (the 1D sample the ninth).
    const LINE_SLOT: u32 = 2;
    const PER_THREAD: usize = 10;
    const LINE: usize = 8;
    /// The constexpr sampler's index the test gives the kernel.
    const CONSTEXPR: u32 = 1;
    /// The bytes a dispatch's 16 threads write.
    const OUT_BYTES: usize = XS.len() * PER_THREAD * 16;

    /// The texel-space `x` of each point; the kernel reads `uv = (x / 8, 0.5)`.
    const XS: [f32; 16] = [
        2.5,
        2.5 + 1.0 / 256.0,
        2.5 + 32.0 / 256.0,
        2.5 + 64.0 / 256.0,
        2.5 + 128.0 / 256.0,
        2.5 + 192.0 / 256.0,
        2.5 + 255.0 / 256.0,
        2.5 + 1.0 / 512.0,
        2.5 + 1.0 / 1024.0,
        0.25,
        0.0,
        -4.0,
        7.75,
        8.0,
        12.0,
        5.5 + 100.0 / 256.0,
    ];

    /// Metal's sample at each point, as `float` bits, of each format the test binds.
    const METAL: [(PixelFormat, [[u32; 4]; 16]); 3] = [
        (
            PixelFormat::RGBA32Float,
            [
                [0x40800000, 0x40000000, 0x40c00000, 0xbf800000],
                [0x4080a000, 0x40004000, 0x40bfe000, 0xbf804000],
                [0x40940000, 0x40080000, 0x40bc0000, 0xbf880000],
                [0x40a80000, 0x40100000, 0x40b80000, 0xbf900000],
                [0x40d00000, 0x40200000, 0x40b00000, 0xbfa00000],
                [0x40f80000, 0x40300000, 0x40a80000, 0xbfb00000],
                [0x410fb000, 0x403fc000, 0x40a02000, 0xbfbfc000],
                [0x4080a000, 0x40004000, 0x40bfe000, 0xbf804000],
                [0x40800000, 0x40000000, 0x40c00000, 0xbf800000],
                [0x00000000, 0x00000000, 0x41000000, 0x00000000],
                [0x00000000, 0x00000000, 0x41000000, 0x00000000],
                [0x00000000, 0x00000000, 0x41000000, 0x00000000],
                [0x42440000, 0x40e00000, 0x3f800000, 0xc0600000],
                [0x42440000, 0x40e00000, 0x3f800000, 0xc0600000],
                [0x42440000, 0x40e00000, 0x3f800000, 0xc0600000],
                [0x41ea6000, 0x40ac8000, 0x40270000, 0xc02c8000],
            ],
        ),
        (
            PixelFormat::RGBA16Float,
            [
                [0x3f000000, 0x3f400000, 0x3f000000, 0xbf800000],
                [0x3f004000, 0x3f3fe000, 0x3f000000, 0xbf804000],
                [0x3f080000, 0x3f3c0000, 0x3f000000, 0xbf880000],
                [0x3f100000, 0x3f380000, 0x3f000000, 0xbf900000],
                [0x3f200000, 0x3f300000, 0x3f000000, 0xbfa00000],
                [0x3f300000, 0x3f280000, 0x3f000000, 0xbfb00000],
                [0x3f3fc000, 0x3f202000, 0x3f000000, 0xbfbfc000],
                [0x3f004000, 0x3f3fe000, 0x3f000000, 0xbf804000],
                [0x3f000000, 0x3f400000, 0x3f000000, 0xbf800000],
                [0x00000000, 0x3f800000, 0x3f000000, 0x00000000],
                [0x00000000, 0x3f800000, 0x3f000000, 0x00000000],
                [0x00000000, 0x3f800000, 0x3f000000, 0x00000000],
                [0x3fe00000, 0x3e000000, 0x3f000000, 0xc0600000],
                [0x3fe00000, 0x3e000000, 0x3f000000, 0xc0600000],
                [0x3fe00000, 0x3e000000, 0x3f000000, 0xc0600000],
                [0x3fac8000, 0x3ea70000, 0x3f000000, 0xc02c8000],
            ],
        ),
        (
            PixelFormat::RGBA8Unorm,
            [
                [0x3e808081, 0x3f3fbfc0, 0x3f008081, 0x3e008081],
                [0x3e80c0c1, 0x3f3f9fa0, 0x3f008081, 0x3e00c0c1],
                [0x3e888889, 0x3f3bbbbc, 0x3f008081, 0x3e088889],
                [0x3e909091, 0x3f37b7b8, 0x3f008081, 0x3e109091],
                [0x3ea0a0a1, 0x3f2fafb0, 0x3f008081, 0x3e20a0a1],
                [0x3eb0b0b1, 0x3f27a7a8, 0x3f008081, 0x3e30b0b1],
                [0x3ec08081, 0x3f1fbfc0, 0x3f008081, 0x3e408081],
                [0x3e80c0c1, 0x3f3f9fa0, 0x3f008081, 0x3e00c0c1],
                [0x3e808081, 0x3f3fbfc0, 0x3f008081, 0x3e008081],
                [0x00000000, 0x3f800000, 0x3f008081, 0x00000000],
                [0x00000000, 0x3f800000, 0x3f008081, 0x00000000],
                [0x00000000, 0x3f800000, 0x3f008081, 0x00000000],
                [0x3f60e0e1, 0x3df8f8f9, 0x3f008081, 0x3ee0e0e1],
                [0x3f60e0e1, 0x3df8f8f9, 0x3f008081, 0x3ee0e0e1],
                [0x3f60e0e1, 0x3df8f8f9, 0x3f008081, 0x3ee0e0e1],
                [0x3f2d2d2d, 0x3ea5a5a6, 0x3f008081, 0x3ead2d2d],
            ],
        ),
    ];

    /// `x`'s `half` bits, for a value a `half` holds exactly: zero, or a normal one.
    fn half(x: f32) -> u16 {
        if x == 0.0 {
            return 0;
        }
        let bits = x.to_bits();
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        assert!((1..31).contains(&exponent) && bits & 0x1fff == 0, "{x}");
        ((bits >> 16) & 0x8000) as u16 | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
    }

    /// The 1D texture's texel `j` in `format`, as its bytes.
    fn texel(format: PixelFormat, j: u32) -> Vec<u8> {
        let f = j as f32;
        match format {
            PixelFormat::RGBA32Float => floats(&[f * f, f, 8.0 - f, -0.5 * f]),
            PixelFormat::RGBA16Float => [f * 0.25, 1.0 - f * 0.125, 0.5, -f * 0.5]
                .iter()
                .flat_map(|&v| half(v).to_le_bytes())
                .collect(),
            _ => vec![(32 * j) as u8, (255 - 32 * j) as u8, 128, (16 * j) as u8],
        }
    }

    /// A Shared texture of `texture_type` and `format`, `width` by `height` by `layers`, of
    /// shader-read usage at `index`, holding `bytes` in each layer.
    fn texture(
        device: &Device,
        (texture_type, format): (TextureType, PixelFormat),
        [width, height, layers]: [u32; 3],
        index: u32,
        bytes: &[u8],
    ) -> Texture {
        let mut d = TextureDescriptor::new(texture_type, format, width, height);
        d.array_length = layers;
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Shared;
        let texture = (device.new_texture(&d, Some(index))).expect("a texture");
        let row = bytes.len() as u64 / u64::from(height);
        let region = Region {
            origin: [0; 3],
            size: [width, height, 1],
        };
        for layer in 0..layers {
            let bytes = HostBytes::from(bytes);
            (texture.replace_region(region, 0, layer, bytes, row, row * u64::from(height)))
                .expect("the texels");
        }
        texture
    }

    #[test]
    fn every_device_samples_a_1d_texture_through_a_bicubic_sampler_as_metal_does() {
        let library = match llvm_assemble(&engine_dir().join("bcu_forms.ll")) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("bcu_forms.ll: {error:?}"),
        };
        let function = library.function("bcu_forms").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device(Label::BicubicLine, |name, _, device| {
            let _grants = [
                (IndexClass::Texture, 1, 2 + METAL.len() as u32),
                (IndexClass::Sampler, CONSTEXPR, 1),
            ]
            .map(|(class, first, count)| {
                (device.grant_indices(class, first, count))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            let state = device
                .new_compute_pipeline_state(&descriptor, |samplers| {
                    assert!(
                        matches!(samplers, [NumberedSampler::Constexpr(_)]),
                        "{name}: {samplers:?}"
                    );
                    Ok(vec![CONSTEXPR])
                })
                .unwrap_or_else(|error| panic!("{name}: the state: {error}"));
            // The 1D slot's word is pushed, and the sample carries the note.
            let fields = &state.inner.compiled.whole.interface.fields;
            assert!(
                (fields.iter()).any(|f| matches!(f.value, FieldValue::BicubicTexels(LINE_SLOT))),
                "{name}: the 1D slot's field"
            );
            assert!(
                (state.precision_notes()).contains(&PrecisionNote::BicubicFilterArithmetic),
                "{name}: the note"
            );

            // The 2D texture and the 2D array's two layers hold zeros: their samples are not read.
            let zeros = [0; 4 * 4 * 16];
            let plane = (TextureType::Type2D, PixelFormat::RGBA32Float);
            let plane = texture(&device, plane, [4, 4, 1], 1, &zeros);
            let array = (TextureType::Type2DArray, PixelFormat::RGBA32Float);
            let array = texture(&device, array, [4, 4, 2], 2, &zeros);
            let lines: Vec<Texture> = (METAL.iter().zip(3..))
                .map(|(&(format, _), index)| {
                    let bytes: Vec<u8> = (0..WIDTH).flat_map(|j| texel(format, j)).collect();
                    let line = (TextureType::Type1D, format);
                    texture(&device, line, [WIDTH, 1, 1], index, &bytes)
                })
                .collect();

            let mut buffers = Buffers::new(&device);
            let points: Vec<f32> = (XS.iter()).flat_map(|x| [x / WIDTH as f32, 0.5]).collect();
            let coords = buffers.of(&device, &floats(&points));
            let outs: Vec<_> = (METAL.iter())
                .map(|_| buffers.of(&device, &[0xab; OUT_BYTES]))
                .collect();
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let call = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            call(encoder.set_compute_pipeline_state(&state));
            call(encoder.set_texture(Some(&plane), 0));
            call(encoder.set_texture(Some(&array), 1));
            call(encoder.set_buffer(Some(&coords), 0, 0));
            for (line, out) in lines.iter().zip(&outs) {
                call(encoder.set_texture(Some(line), LINE_SLOT));
                call(encoder.set_buffer(Some(out), 0, 1));
                let threads = XS.len() as u32;
                call(encoder.dispatch_threads([threads, 1, 1], [threads, 1, 1]));
            }
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished("bicubic line", &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");

            for ((format, metal), out) in METAL.iter().zip(&outs) {
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the
                // host; the buffer holds the 16 threads' ten `float4`s.
                let words = unsafe {
                    std::slice::from_raw_parts(
                        contents.as_ptr().cast::<f32>(),
                        4 * PER_THREAD * XS.len(),
                    )
                };
                let bound = match format {
                    PixelFormat::RGBA8Unorm => 1.0 / 4080.0,
                    _ => 0.0,
                };
                let mut worst = 0.0f32;
                for (point, (x, metal)) in XS.iter().zip(metal).enumerate() {
                    let at = 4 * (PER_THREAD * point + LINE);
                    let got: [f32; 4] = std::array::from_fn(|c| words[at + c]);
                    let metal = metal.map(f32::from_bits);
                    for (g, m) in got.iter().zip(metal) {
                        worst = worst.max((g - m).abs());
                    }
                    assert!(
                        (got.iter().zip(metal)).all(|(g, m)| (g - m).abs() <= bound),
                        "{name}: {format:?} at x = {x}: {got:?}, Metal's {metal:?}"
                    );
                }
                println!("{name}: {format:?}: the largest difference from Metal's {worst:e}");
            }
            drop((command_buffer, queue, state, plane, array, lines));
        });
    }
}

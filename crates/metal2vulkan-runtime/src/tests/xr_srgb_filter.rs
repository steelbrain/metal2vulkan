//! A linear sample of a `BGR10_XR_sRGB` texture filters its decoded texels, as Metal does, under a
//! device cfg on every device of the cfg's kind: at a texture slot, through a constexpr sampler and
//! the runtime sampler at slot 0, in kernels (the owned fixtures `msf_runtime_samplers`,
//! `msf_mip_levels` and `a2_kernel_lod_filter`) and at a fragment's implicit level (`device_level`'s `dl_runtime`). Through a
//! handle the device's filter of the codes stays, a known gap (the runtime's README, Known gaps of
//! textures).
//!
//! Each texture holds pseudo-random codes, so a filter of the codes lies far from Metal's. The
//! reference is Metal's rule in `f64`: the position at 1/256 of a texel, each tap addressed on its
//! own, the taps' table values (`ExtendedRange::read_value`) blended, two levels blended under a
//! linear mip filter. A lane agrees within [`BOUND`] of it (`extended_range`'s tests hold the
//! arithmetic to the bit of the device's own texels). A function of more samples than a driver is
//! given that filter for is made and drawn with the device's filter, never refused. Covered: 2D and 2D array textures; clamp to edge, repeat, mirrored repeat and clamp to zero; pixel coordinates; nearest
//! and linear mip filters, and unlike minification and magnification filters.
//!
//! `llvm-as` assembles the functions; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, run, state, target, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::{
        ColorAttachmentDescriptor, ComputePipelineDescriptor, ComputePipelineState, Device,
        DispatchType, FunctionDescriptor, HostBytes, IndexClass, Library, PixelFormat,
        PrimitiveType, Region, RenderPipelineDescriptor, SamplerAddressMode, SamplerDescriptor,
        SamplerMinMagFilter, SamplerMipFilter, SamplerState, StageSource, StorageMode, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::format::ExtendedRange;
    use metal2vulkan_devtools::engine_dir;

    const SRGB: PixelFormat = PixelFormat::BGR10XRSRGB;

    /// The most a lane lies from the reference: a step of Metal's 1/8192 for each decoded tap (the
    /// device's `Pow` beside Metal's table), and half a step for the sum's own rounding.
    const BOUND: f64 = 1.5 / 8192.0 + 1e-6;

    /// The lanes of a dispatch.
    const LANES: usize = 64;

    /// The next of a pseudo-random sequence (splitmix64).
    fn next(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (*seed ^ (*seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// One level of a texture slice: its size, and each texel's codes (red first).
    struct Level {
        size: [i64; 3],
        codes: Vec<[u32; 3]>,
    }

    /// How an axis addresses.
    #[derive(Clone, Copy, PartialEq)]
    enum Address {
        Edge,
        Repeat,
        Mirror,
        Zero,
    }

    impl Address {
        /// The texel tap `i` reads of an axis of `n`, or None for the border.
        fn texel(self, i: i64, n: i64) -> Option<i64> {
            match self {
                Address::Edge => Some(i.clamp(0, n - 1)),
                Address::Repeat => Some(i.rem_euclid(n)),
                Address::Mirror => {
                    let m = i.rem_euclid(2 * n);
                    Some(m.min(2 * n - 1 - m))
                }
                Address::Zero => (0..n).contains(&i).then_some(i),
            }
        }

        fn mode(self) -> SamplerAddressMode {
            match self {
                Address::Edge => SamplerAddressMode::ClampToEdge,
                Address::Repeat => SamplerAddressMode::Repeat,
                Address::Mirror => SamplerAddressMode::MirrorRepeat,
                Address::Zero => SamplerAddressMode::ClampToZero,
            }
        }
    }

    impl Level {
        /// A level of `size` of pseudo-random codes.
        fn new(size: [u32; 3], seed: &mut u64) -> Level {
            let texels = size.iter().product::<u32>();
            Level {
                size: size.map(i64::from),
                codes: (0..texels)
                    .map(|_| {
                        let z = next(seed);
                        [0, 10, 20].map(|shift| (z >> shift) as u32 & 1023)
                    })
                    .collect(),
            }
        }

        /// The texels' bytes, their padding bits ones.
        fn bytes(&self) -> Vec<u8> {
            (self.codes.iter())
                .flat_map(|&[r, g, b]| (b | g << 10 | r << 20 | 3 << 30).to_le_bytes())
                .collect()
        }

        /// The level filtered (linear, else nearest) at texel position `x` (its axes past the
        /// texture's 0.5) under `address`, of texels each of value `texel(code)`.
        fn sample(
            &self,
            x: [f64; 3],
            linear: bool,
            address: Address,
            texel: impl Fn(u32) -> f64,
        ) -> [f64; 3] {
            let axes: [[(Option<i64>, f64); 2]; 3] = std::array::from_fn(|a| {
                if self.size[a] == 1 && x[a] == 0.5 {
                    return [(Some(0), 1.0), (Some(0), 0.0)];
                }
                if !linear {
                    let i = address.texel(x[a].floor() as i64, self.size[a]);
                    return [(i, 1.0), (i, 0.0)];
                }
                let q = (256.0 * x[a] + 0.5).floor() as i64 - 128;
                let (i, f) = (q >> 8, (q & 255) as f64 / 256.0);
                [i, i + 1]
                    .map(|i| address.texel(i, self.size[a]))
                    .into_iter()
                    .zip([1.0 - f, f])
                    .collect::<Vec<_>>()
                    .try_into()
                    .expect("two taps")
            });
            let mut sum = [0.0; 3];
            for (zi, zw) in axes[2] {
                for (yi, yw) in axes[1] {
                    for (xi, xw) in axes[0] {
                        let (Some(xi), Some(yi), Some(zi)) = (xi, yi, zi) else {
                            continue;
                        };
                        let at = xi + self.size[0] * (yi + self.size[1] * zi);
                        for (c, sum) in sum.iter_mut().enumerate() {
                            *sum += xw * yw * zw * texel(self.codes[at as usize][c]);
                        }
                    }
                }
            }
            sum
        }

        /// Metal's sample: [`sample`](Self::sample) of the decoded texels.
        fn metal(&self, x: [f64; 3], linear: bool, address: Address) -> [f64; 3] {
            self.sample(x, linear, address, decoded)
        }
    }

    /// Metal's linear value of code `c`.
    fn decoded(c: u32) -> f64 {
        let form = ExtendedRange::Bgr10 { srgb: true };
        f64::from(form.read_value(c, false).expect("a code"))
    }

    /// Whether `got` is `want` within [`BOUND`], and its alpha one.
    fn agrees(got: [f32; 4], want: [f64; 3]) -> bool {
        got[3] == 1.0 && (0..3).all(|c| (f64::from(got[c]) - want[c]).abs() <= BOUND)
    }

    /// The texture of `levels`, of each slice in turn, its levels in turn, at index `index`.
    fn texture(
        name: &str,
        device: &Device,
        ty: TextureType,
        slices: &[Vec<Level>],
        index: u32,
    ) -> Texture {
        let size = slices[0][0].size.map(|n| n as u32);
        let mut d = TextureDescriptor::new(ty, SRGB, size[0], size[1]);
        d.depth = size[2];
        d.array_length = slices.len() as u32;
        d.mipmap_level_count = slices[0].len() as u32;
        d.storage_mode = StorageMode::Shared;
        d.usage = TextureUsage::SHADER_READ;
        let texture = (device.new_texture(&d, Some(index)))
            .unwrap_or_else(|error| panic!("{name}: {ty:?}: {error}"));
        for (s, levels) in slices.iter().enumerate() {
            for (l, level) in levels.iter().enumerate() {
                let bytes = level.bytes();
                let [w, h, d] = level.size.map(|n| n as u32);
                let region = Region {
                    origin: [0; 3],
                    size: [w, h, d],
                };
                let (row, image) = (4 * u64::from(w), 4 * u64::from(w * h));
                (texture.replace_region(
                    region,
                    l as u32,
                    s as u32,
                    HostBytes::from(&bytes[..]),
                    row,
                    image,
                ))
                .unwrap_or_else(|error| panic!("{name}: {ty:?}: level {l}: {error}"));
            }
        }
        texture
    }

    fn kernel(name: &str, device: &Device, library: &Library, entry: &str) -> ComputePipelineState {
        let function = FunctionDescriptor::new(library.function(entry).expect("the kernel"));
        let d = ComputePipelineDescriptor::new(StageSource::Function(function));
        (device.new_compute_pipeline_state(&d, |samplers| Ok((2..).take(samplers.len()).collect())))
            .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"))
    }

    /// [`LANES`] threads of `kernel` over `texture` at slot 0 (through `sampler` at slot 0) with
    /// `input` at buffer 0 and the output, `each` `float4`s a lane, at buffer 1: what each lane
    /// wrote.
    fn dispatch(
        name: &str,
        device: &Device,
        (kernel, texture, sampler): (&ComputePipelineState, &Texture, Option<&SamplerState>),
        (input, each): (&[u8], usize),
    ) -> Vec<Vec<[f32; 4]>> {
        let step = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut buffers = Buffers::new(device);
        let input = buffers.of(device, input);
        let out = buffers.of(device, &vec![0; 16 * each * LANES]);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        step(encoder.set_compute_pipeline_state(kernel));
        step(encoder.set_texture(Some(texture), 0));
        if let Some(sampler) = sampler {
            step(encoder.set_sampler_state(Some(sampler), 0));
        }
        step(encoder.set_buffer(Some(&input), 0, 0));
        step(encoder.set_buffer(Some(&out), 0, 1));
        step(encoder.dispatch_threads([LANES as u32, 1, 1], [LANES as u32, 1, 1]));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the dispatch that wrote the buffer finished and its writes reach the host; the
        // buffer holds `each` float4s a lane.
        let floats = unsafe {
            std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 4 * each * LANES)
        };
        (floats.chunks(4 * each))
            .map(|lane| {
                (lane.chunks(4))
                    .map(|v| std::array::from_fn(|c| v[c]))
                    .collect()
            })
            .collect()
    }

    /// Each kernel's sample at 64 positions in and around the texture, through its constexpr
    /// sampler and a runtime sampler of that state is Metal's filter of the decoded texels; many
    /// lanes lie far from the filter of the codes.
    #[test]
    fn a_linear_sample_of_bgr10_xr_srgb_filters_the_decoded_texels() {
        use Address::{Edge, Mirror, Repeat, Zero};
        let Some(library) = library(&engine_dir().join("msf_runtime_samplers.ll")) else {
            return;
        };
        // Each kernel, its sampler's address mode, and whether it takes pixel coordinates.
        let size = [7u32, 5, 1];
        let cases = [
            ("msf_slot2d_linear_edge", Edge, false),
            ("msf_slot2d_linear_repeat", Repeat, false),
            ("msf_slot2d_linear_mirror", Mirror, false),
            ("msf_slot2d_linear_zero", Zero, false),
            ("msf_slot2d_linear_edge_pixel", Edge, true),
            ("msf_slot2d_linear_zero_pixel", Zero, true),
        ];
        each_device(Label::ExtendedRangeSrgbFilter, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let mut seed = 0x55_5555;
            for (entry, address, pixel) in cases {
                let what = format!("{name}: {entry}");
                let slices = [vec![Level::new(size, &mut seed)]];
                let level = &slices[0][0];
                let texture = texture(&what, &device, TextureType::Type2D, &slices, 1);
                let mut d = SamplerDescriptor::new();
                d.min_filter = SamplerMinMagFilter::Linear;
                d.mag_filter = SamplerMinMagFilter::Linear;
                [d.s_address_mode, d.t_address_mode, d.r_address_mode] = [address.mode(); 3];
                d.normalized_coordinates = !pixel;
                let sampler = (device.new_sampler_state(&d, 1))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                // A position a quarter of 1/256 of a texel past a multiple, so no rounding of the
                // coordinate's scale moves it to another fraction.
                let positions: Vec<[f64; 3]> = (0..LANES)
                    .map(|_| {
                        std::array::from_fn(|a| {
                            let n = u64::from(size[a]);
                            match n {
                                1 => 0.5,
                                _ => {
                                    let past = if pixel { 1.0 } else { 2.0 };
                                    let span = n * 256 + 2 * (past * 256.0) as u64;
                                    let k = next(&mut seed) % span;
                                    (k as f64 + 0.25) / 256.0 - past
                                }
                            }
                        })
                    })
                    .collect();
                let coords: Vec<f32> = (positions.iter())
                    .flat_map(|x| {
                        (0..2).map(|a| match pixel {
                            true => x[a] as f32,
                            false => (x[a] / f64::from(size[a])) as f32,
                        })
                    })
                    .collect();
                let state = kernel(&what, &device, &library, entry);
                let got = dispatch(
                    &what,
                    &device,
                    (&state, &texture, Some(&sampler)),
                    (&floats(&coords), 2),
                );
                let mut far = 0;
                for (lane, x) in got.iter().zip(&positions) {
                    let want = level.metal(*x, true, address);
                    for (which, &v) in ["constexpr", "slot"].iter().zip(lane) {
                        assert!(
                            agrees(v, want),
                            "{what}: {which}: {x:?}: {v:?} for {want:?}"
                        );
                    }
                    let codes = level.sample(*x, true, address, f64::from);
                    let codes = codes.map(|c| decoded(c.round() as u32));
                    far += usize::from((0..3).any(|c| (codes[c] - want[c]).abs() > 8.0 * BOUND));
                }
                assert!(
                    far > LANES / 4,
                    "{what}: {far} lanes tell the two filters apart"
                );
            }
            println!(
                "{name}: BGR10_XR_sRGB: {} kernels filter decoded texels",
                cases.len()
            );
        });
    }

    /// `msf_lvlarray`'s samples at explicit levels of the centre of a 2D array's second slice,
    /// through each pair of a nearest or linear filter and mip filter.
    #[test]
    fn a_mipped_sample_of_bgr10_xr_srgb_filters_the_decoded_texels() {
        let Some(library) = library(&engine_dir().join("msf_mip_levels.ll")) else {
            return;
        };
        each_device(Label::ExtendedRangeSrgbLevels, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 2, 8).unwrap();
            let mut seed = 0x1e_7e15;
            let slices: [Vec<Level>; 2] = std::array::from_fn(|_| {
                (0..4)
                    .map(|l| Level::new([16 >> l, 16 >> l, 1], &mut seed))
                    .collect()
            });
            let texture = texture(name, &device, TextureType::Type2DArray, &slices, 1);
            let levels = &slices[1];
            // Levels on sixty-fourths from below the base to past the last, but the halves a
            // nearest mip filter rounds at.
            let asked: Vec<f32> = (0..LANES)
                .map(|i| match i as f32 * 5.0 / 64.0 - 0.75 {
                    l if l.fract().abs() == 0.5 => l + 1.0 / 64.0,
                    l => l,
                })
                .collect();
            let state = kernel(name, &device, &library, "msf_lvlarray");
            let got = dispatch(
                name,
                &device,
                (&state, &texture, None),
                (&floats(&asked), 1),
            );
            for (lane, &l) in got.iter().zip(&asked) {
                let clamped = f64::from(l).clamp(0.0, levels.len() as f64 - 1.0);
                for (i, &v) in lane[0].iter().enumerate() {
                    let (linear, linear_mip) = (i >= 2, i % 2 == 1);
                    let at = |l: usize| {
                        let level = &levels[l.min(levels.len() - 1)];
                        let x = [level.size[0] as f64 / 2.0, level.size[1] as f64 / 2.0, 0.5];
                        level.metal(x, linear, Address::Edge)[0]
                    };
                    let (low, f) = (clamped.floor() as usize, clamped.fract());
                    let want = match linear_mip {
                        true => at(low) * (1.0 - f) + at(low + 1) * f,
                        false => at((clamped + 0.5).floor() as usize),
                    };
                    assert!(
                        (f64::from(v) - want).abs() <= BOUND,
                        "{name}: level {l}: sampler {i}: {v} for {want}"
                    );
                }
            }
            println!("{name}: BGR10_XR_sRGB: mipped samples filter decoded texels");
        });
    }

    /// `a2_kernel_lod_filter`'s four samples, whose sampler magnifies nearest and minifies linearly:
    /// at no level, a bias, a least level and both, each a filter of the decoded texels where its
    /// level is above 0 and the nearest texel elsewhere.
    #[test]
    fn a_level_picks_the_filter_of_bgr10_xr_srgbs_decoded_texels() {
        let Some(library) = library(&engine_dir().join("a2_kernel_lod_filter.ll")) else {
            return;
        };
        each_device(Label::ExtendedRangeSrgbLevel, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 2, 8).unwrap();
            let mut seed = 0xa2_10d5;
            let slices = [vec![Level::new([8, 8, 1], &mut seed)]];
            let texture = texture(name, &device, TextureType::Type2D, &slices, 1);
            // A position a quarter of 1/256 of a texel past a multiple, a bias and a least level.
            let asked: Vec<[f64; 4]> = (0..LANES)
                .map(|_| {
                    let mut x = || ((next(&mut seed) % 2048) as f64 + 0.25) / 256.0;
                    let (x, y) = (x(), x());
                    let mut level = || (next(&mut seed) % 5) as f64 * 0.75 - 1.5;
                    [x, y, level(), level()]
                })
                .collect();
            let input: Vec<f32> = (asked.iter())
                .flat_map(|&[x, y, bias, least]| [x / 8.0, y / 8.0, bias, least])
                .map(|v| v as f32)
                .collect();
            let state = kernel(name, &device, &library, "a2_kernel_lod_filter");
            let got = dispatch(
                name,
                &device,
                (&state, &texture, None),
                (&floats(&input), 1),
            );
            for (lane, &[x, y, bias, least]) in got.iter().zip(&asked) {
                let levels = [0.0, bias, least, bias.max(least)];
                for (i, (&v, l)) in lane[0].iter().zip(levels).enumerate() {
                    let want = slices[0][0].metal([x, y, 0.5], l > 0.0, Address::Edge)[0];
                    assert!(
                        (f64::from(v) - want).abs() <= BOUND,
                        "{name}: sample {i}: level {l}: {v} for {want}"
                    );
                }
            }
            println!("{name}: BGR10_XR_sRGB: a level picks the filter of decoded texels");
        });
    }

    /// `grd_half_many_samples`, 40 samples of each of eight slots, has a content for a texture of
    /// the format at every slot, and its pipeline: its samples keep the device's filter of the codes,
    /// where the filter of decoded texels at each would pass the stage bound, past which no render
    /// stage is made.
    #[test]
    fn a_function_of_many_samples_of_bgr10_xr_srgb_slots_is_made() {
        use crate::kernel_map::{Aliases, Chroma};
        let Some(many) = library(&engine_dir().join("grd_half_many_samples.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                many.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("grd_many_vertex"));
        d.fragment = Some(function("grd_half_many_samples"));
        for color in &mut d.color_attachments[..2] {
            *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        }
        each_device(Label::ExtendedRangeSrgbMany, |name, _, device| {
            let state = state(name, &device, &d);
            let chroma = Chroma {
                slots: [0, 0xff],
                planes: [0, 0xff],
                ..Chroma::default()
            };
            let made = (state.for_draws(&device, (0, &Aliases::default(), chroma)))
                .and_then(|content| content.finish_pipeline());
            assert!(made.is_ok(), "{name}: 320 samples of eight slots: {made:?}");
            println!("{name}: BGR10_XR_sRGB: a content of 320 samples made");
        });
    }

    /// A fragment's sample at its implicit level through a runtime sampler, the texture magnified
    /// (half a texel a pixel, the base level) and minified (a texel and a half a pixel, level 1
    /// under a nearest mip filter).
    #[test]
    fn a_fragments_implicit_sample_of_bgr10_xr_srgb_filters_the_decoded_texels() {
        let (Some(examples), Some(levels)) =
            (examples(), library(&engine_dir().join("device_level.ll")))
        else {
            return;
        };
        const FLOAT: PixelFormat = PixelFormat::RGBA32Float;
        let mut d = descriptor(&examples, "colored_fragment", FLOAT);
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            levels.function("dl_runtime").expect("the function"),
        )));
        each_device(Label::ExtendedRangeSrgbImplicit, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 1).unwrap();
            let state = state(name, &device, &d);
            let mut linear = SamplerDescriptor::new();
            linear.min_filter = SamplerMinMagFilter::Linear;
            linear.mag_filter = SamplerMinMagFilter::Linear;
            linear.mip_filter = SamplerMipFilter::Nearest;
            let sampler = (device.new_sampler_state(&linear, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut seed = 0xf_1a7;
            for (side, count, read_level) in [(8u32, 1, 0usize), (24, 3, 1)] {
                let what = format!("{name}: {side} a side");
                let slices = [(0..count)
                    .map(|l| Level::new([side >> l, side >> l, 1], &mut seed))
                    .collect::<Vec<_>>()];
                let texture = texture(&what, &device, TextureType::Type2D, &slices, 1);
                let color = target(&device, FLOAT, TextureUsage::RENDER_TARGET);
                let mut buffers = Buffers::new(&device);
                let positions = buffers.of(&device, &floats(&[-1., -1., 3., -1., -1., 3.]));
                let colors = buffers.of(&device, &floats(&[0.0; 12]));
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let into = pass(&color, None);
                let mut encoder = (command_buffer.render_command_encoder(&into))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let step = |r: Result<(), crate::Error>| {
                    r.unwrap_or_else(|error| panic!("{what}: {error}"))
                };
                step(encoder.set_render_pipeline_state(&state));
                step(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                step(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                step(encoder.set_fragment_texture(Some(&texture), 0));
                step(encoder.set_fragment_sampler_state(Some(&sampler), 0));
                step(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(&what, &command_buffer);
                let texels = read(&color, 16);
                let level = &slices[0][read_level];
                for (i, texel) in texels.chunks(16).enumerate() {
                    let (px, py) = (i as u32 % SIDE, i as u32 / SIDE);
                    let v: [f32; 4] = std::array::from_fn(|c| {
                        f32::from_le_bytes(std::array::from_fn(|b| texel[4 * c + b]))
                    });
                    let x = [px, py].map(|p| (f64::from(p) + 0.5) / 16.0 * level.size[0] as f64);
                    let want = level.metal([x[0], x[1], 0.5], true, Address::Edge);
                    assert!(
                        agrees(v, want),
                        "{what}: pixel {px}, {py}: {v:?} for {want:?}"
                    );
                }
            }
            println!("{name}: BGR10_XR_sRGB: a fragment's sample filters decoded texels");
        });
    }
}

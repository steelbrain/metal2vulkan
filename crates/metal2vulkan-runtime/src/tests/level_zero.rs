//! A texture's level-0 element: what a sample through a runtime sampler whose state reads
//! unnormalized coordinates (`SamplerWord::reads_unnormalized`) reads, under a device cfg on every
//! device of the cfg's kind, through `xr_samples`' `xr_sample_runtime` (a kernel that samples
//! `texture2d<float> t [[texture(0)]]` through `sampler s [[sampler(0)]]` at the coordinates of its
//! buffer 0 into its buffer 1) and `device_level`'s `dl_runtime` (a fragment function that samples
//! `t` through `s` at its position over 16).
//!
//! - A 37 by 23 `RGBA8Unorm` texture, of one level and of six, sampled through a linear
//!   clamp-to-edge pixel state at each texel's centre answers each texel: Metal's texel there.
//! - A texture of more than one level makes one view of its first level
//!   (`Gauges::level_zero_views`, `Metrics::image_view_creates`) at its first dispatch through a
//!   pixel state, and none at its making, at a dispatch through a normalized state, at its next
//!   binds or through a second pixel state; a texture of one level makes none. The view goes with
//!   its texture, once its work has retired.
//! - The same through draws: a draw through a normalized state makes no view, the first through a
//!   pixel state makes one, and ten more, each binding the texture and the state again, make none;
//!   the draws answer texel `(0, 0)`, which every coordinate under a half texel samples.
//! - Two hundred textures of six levels, each made, sampled once through a pixel state and
//!   dropped: the views live after the 100th and the 200th are none, each having made one.
//!
//! `llvm-as` assembles the functions; without it each test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished, within};
    use crate::tests::draw::on_device::{
        examples, library, pass, read, run, state as render_state, target, vertices, Buffers, SIDE,
    };
    use crate::{
        Buffer, ColorAttachmentDescriptor, ComputeCommandEncoder, ComputePipelineDescriptor,
        ComputePipelineState, Device, DispatchType, FunctionDescriptor, IndexClass, Library,
        PixelFormat, PrimitiveType, Region, RenderPipelineDescriptor, SamplerDescriptor,
        SamplerMinMagFilter, SamplerState, StageSource, StorageMode, Texture, TextureDescriptor,
        TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::fixtures_dir;

    const W: u32 = 37;
    const H: u32 = 23;

    /// The texel at `(x, y)` of level 0 of every texture here.
    fn texel(x: u32, y: u32) -> [u8; 4] {
        [
            (x * 7 + y * 3) as u8,
            ((x * 5) ^ (y * 11)) as u8,
            (255 - x * 6) as u8,
            (y * 9 + 13) as u8,
        ]
    }

    fn samples() -> Option<Library> {
        library(&fixtures_dir().join("engine/xr_samples.ll"))
    }

    fn kernel(name: &str, device: &Device, library: &Library) -> ComputePipelineState {
        let function = library.function("xr_sample_runtime").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, |_| Ok(Vec::new())))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// A `W` by `H` `RGBA8Unorm` texture of `levels` levels at `index`, level 0 [`texel`]'s.
    fn texture(name: &str, device: &Device, levels: u32, index: u32) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, W, H);
        d.mipmap_level_count = levels;
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Private;
        let t =
            (device.new_texture(&d, Some(index))).unwrap_or_else(|error| panic!("{name}: {error}"));
        let bytes: Vec<u8> = (0..H)
            .flat_map(|y| (0..W).flat_map(move |x| texel(x, y)))
            .collect();
        let row = u64::from(W) * 4;
        let whole = Region {
            origin: [0; 3],
            size: [W, H, 1],
        };
        (t.replace_region(
            whole,
            0,
            0,
            crate::HostBytes::from(&bytes[..]),
            row,
            row * u64::from(H),
        ))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        t
    }

    /// A clamp-to-edge state of `filter` at `index`, reading pixel coordinates where `pixel`.
    fn sampler(
        name: &str,
        device: &Device,
        filter: SamplerMinMagFilter,
        pixel: bool,
        index: u32,
    ) -> SamplerState {
        let mut s = SamplerDescriptor::new();
        (s.min_filter, s.mag_filter) = (filter, filter);
        s.normalized_coordinates = !pixel;
        (device.new_sampler_state(&s, index)).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// Every texel's centre, in pixels, then its padding to a whole threadgroup of 64.
    fn centres() -> Vec<f32> {
        let mut uv: Vec<f32> = (0..H)
            .flat_map(|y| (0..W).flat_map(move |x| [x as f32 + 0.5, y as f32 + 0.5]))
            .collect();
        uv.resize(2 * (W * H).next_multiple_of(64) as usize, 0.5);
        uv
    }

    /// One dispatch of `state` over every [`centres`] entry, through `texture` and `sampler`.
    fn dispatch(
        encoder: &mut ComputeCommandEncoder,
        (texture, sampler): (&Texture, &SamplerState),
        (uv, out): (&Buffer, &Buffer),
    ) -> Result<(), crate::Error> {
        encoder.set_texture(Some(texture), 0)?;
        encoder.set_sampler_state(Some(sampler), 0)?;
        encoder.set_buffer(Some(uv), 0, 0)?;
        encoder.set_buffer(Some(out), 0, 1)?;
        encoder.dispatch_threadgroups([(W * H).div_ceil(64), 1, 1], [64, 1, 1])
    }

    /// The coordinate and output buffers of [`dispatch`].
    fn buffers(device: &Device, buffers: &mut Buffers) -> (Buffer, Buffer) {
        let uv: Vec<u8> = centres().iter().flat_map(|f| f.to_le_bytes()).collect();
        let out = vec![0xff; 16 * (W * H).next_multiple_of(64) as usize];
        (buffers.of(device, &uv), buffers.of(device, &out))
    }

    /// The float4 answers in `out`, one a texel.
    fn answers(out: &Buffer) -> Vec<[f32; 4]> {
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds a float4 a texel, and no GPU work uses it.
        let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 16 * (W * H) as usize) };
        (bytes.chunks_exact(16))
            .map(|c| {
                std::array::from_fn(|k| f32::from_le_bytes(c[4 * k..][..4].try_into().unwrap()))
            })
            .collect()
    }

    #[test]
    fn every_device_samples_each_texel_centre_through_a_pixel_state_as_the_texel() {
        let Some(library) = samples() else {
            return;
        };
        each_device("level_zero_centres", |name, _, device| {
            let state = kernel(name, &device, &library);
            let _grants = [(IndexClass::Texture, 1, 2), (IndexClass::Sampler, 1, 1)].map(
                |(class, first, n)| {
                    (device.grant_indices(class, first, n))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                },
            );
            let s = sampler(name, &device, SamplerMinMagFilter::Linear, true, 1);
            let mut held = Buffers::new(&device);
            for (levels, index) in [(1, 1), (6, 2)] {
                let t = texture(name, &device, levels, index);
                let (uv, out) = buffers(&device, &mut held);
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (encoder.set_compute_pipeline_state(&state))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (dispatch(&mut encoder, (&t, &s), (&uv, &out)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                run(name, &command_buffer);
                let wrong: Vec<_> = (answers(&out).iter().enumerate())
                    .filter_map(|(at, answer)| {
                        let (x, y) = (at as u32 % W, at as u32 / W);
                        let want = texel(x, y);
                        let off =
                            (0..4).any(|k| (answer[k] * 255.0 - f32::from(want[k])).abs() > 1e-3);
                        off.then_some((x, y, *answer, want))
                    })
                    .collect();
                assert!(
                    wrong.is_empty(),
                    "{name}: {levels} levels: {} texels answer another value, the first {:?}",
                    wrong.len(),
                    &wrong[..wrong.len().min(4)]
                );
            }
        });
    }

    #[test]
    fn every_device_makes_one_level_zero_view_at_a_textures_first_pixel_dispatch() {
        let Some(library) = samples() else {
            return;
        };
        each_device("level_zero_dispatches", |name, _, device| {
            let counters = device.counters();
            let views = || counters.gauges().level_zero_views;
            let made = || counters.metrics().image_view_creates.count;
            let state = kernel(name, &device, &library);
            let _grants = [(IndexClass::Texture, 1, 2), (IndexClass::Sampler, 1, 3)].map(
                |(class, first, n)| {
                    (device.grant_indices(class, first, n))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                },
            );
            let linear = sampler(name, &device, SamplerMinMagFilter::Linear, true, 1);
            let nearest = sampler(name, &device, SamplerMinMagFilter::Nearest, true, 2);
            let normalized = sampler(name, &device, SamplerMinMagFilter::Linear, false, 3);
            let mut held = Buffers::new(&device);
            let (uv, out) = buffers(&device, &mut held);
            let (levels, one) = (texture(name, &device, 6, 1), texture(name, &device, 1, 2));
            assert_eq!(views(), 0, "{name}: the makings");
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_compute_pipeline_state(&state))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut sample = |texture, sampler, what: &str| {
                (dispatch(&mut encoder, (texture, sampler), (&uv, &out)))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"))
            };
            let at = made();
            sample(&levels, &normalized, "normalized");
            assert_eq!((views(), made() - at), (0, 0), "{name}: normalized");
            sample(&levels, &linear, "the first pixel dispatch");
            assert_eq!(
                (views(), made() - at),
                (1, 1),
                "{name}: the first pixel dispatch"
            );
            for _ in 0..4 {
                sample(&levels, &linear, "again");
                sample(&levels, &nearest, "a second pixel state");
                sample(&one, &linear, "one level");
                sample(&levels, &normalized, "normalized again");
            }
            assert_eq!((views(), made() - at), (1, 1), "{name}: the binds after");
            encoder.end_encoding();
            run(name, &command_buffer);
            drop(command_buffer);
            drop(one);
            assert_eq!(views(), 1, "{name}: the texture of one level dropped");
            drop(levels);
            within("the view's release", || views() == 0);
        });
    }

    #[test]
    fn every_device_makes_one_level_zero_view_at_a_textures_first_pixel_draw() {
        let (Some(examples), Some(levels_library)) = (
            examples(),
            library(&fixtures_dir().join("engine/device_level.ll")),
        ) else {
            return;
        };
        let mut descriptor = RenderPipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(examples.function("colored_vertex").expect("the function")),
        ));
        descriptor.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            (levels_library.function("dl_runtime")).expect("the function"),
        )));
        descriptor.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device("level_zero_draws", |name, _, device| {
            let counters = device.counters();
            let views = || counters.gauges().level_zero_views;
            let made = || counters.metrics().image_view_creates.count;
            let state = render_state(name, &device, &descriptor);
            let _grants = [(IndexClass::Texture, 1, 1), (IndexClass::Sampler, 1, 2)].map(
                |(class, first, n)| {
                    (device.grant_indices(class, first, n))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                },
            );
            let linear = sampler(name, &device, SamplerMinMagFilter::Linear, true, 1);
            let normalized = sampler(name, &device, SamplerMinMagFilter::Linear, false, 2);
            let levels = texture(name, &device, 6, 1);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let call = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            call(encoder.set_render_pipeline_state(&state));
            call(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            call(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            let at = made();
            call(encoder.set_fragment_texture(Some(&levels), 0));
            call(encoder.set_fragment_sampler_state(Some(&normalized), 0));
            call(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!((views(), made() - at), (0, 0), "{name}: normalized");
            call(encoder.set_fragment_sampler_state(Some(&linear), 0));
            call(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(
                (views(), made() - at),
                (1, 1),
                "{name}: the first pixel draw"
            );
            for _ in 0..10 {
                call(encoder.set_fragment_texture(Some(&levels), 0));
                call(encoder.set_fragment_sampler_state(Some(&linear), 0));
                call(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            }
            assert_eq!((views(), made() - at), (1, 1), "{name}: the draws after");
            encoder.end_encoding();
            run(name, &command_buffer);
            let texels = read(&color, 4);
            let wrong = (texels.chunks_exact(4))
                .filter(|t| **t != texel(0, 0))
                .count();
            assert_eq!(wrong, 0, "{name}: of {} pixels, {texels:?}", SIDE * SIDE);
            drop(command_buffer);
            drop(levels);
            within("the view's release", || views() == 0);
        });
    }

    #[test]
    fn every_device_holds_its_level_zero_views_flat_over_textures_made_and_dropped() {
        let Some(library) = samples() else {
            return;
        };
        each_device("level_zero_loop", |name, _, device| {
            let counters = device.counters();
            let views = || counters.gauges().level_zero_views;
            let state = kernel(name, &device, &library);
            let _grants = [(IndexClass::Texture, 1, 1), (IndexClass::Sampler, 1, 1)].map(
                |(class, first, n)| {
                    (device.grant_indices(class, first, n))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                },
            );
            let linear = sampler(name, &device, SamplerMinMagFilter::Linear, true, 1);
            let mut held = Buffers::new(&device);
            let (uv, out) = buffers(&device, &mut held);
            let queue = device.new_command_queue(1).expect("a queue");
            for round in 1..=200 {
                let t = texture(name, &device, 6, 1);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (encoder.set_compute_pipeline_state(&state))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (dispatch(&mut encoder, (&t, &linear), (&uv, &out)))
                    .unwrap_or_else(|error| panic!("{name}: round {round}: {error}"));
                assert_eq!(views(), 1, "{name}: round {round}");
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: round {round}");
                drop(command_buffer);
                drop(t);
                within("the view's release", || views() == 0);
            }
        });
    }
}

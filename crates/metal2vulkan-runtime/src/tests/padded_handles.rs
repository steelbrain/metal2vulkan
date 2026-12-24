//! A padded 10-bit plane (`R10Unorm_X6`, `RG10Unorm_X12`) reached through its resource ID, under a
//! device cfg on every device of the cfg's kind, through the owned fixture `pph_accesses` over a
//! 4 by 4 plane whose padding bits are ones:
//!
//! - every read, sample at a level, at a gradient and at a draw's derivatives, gather, constexpr
//!   sample, pixel-coordinate sample and `half` sample answers the plane's value, for samplers whose two filters agree and
//!   whose filters differ and for a border's, and the same bits through an argument buffer and
//!   through slots;
//! - so whichever way the encoder names the plane: `use_resource`, `use_heap` of the heap that
//!   holds it, or a slot of another function;
//! - a plane made between two dispatches of one encoder that change nothing else is noticed;
//! - a function that writes integer textures alone through handles makes no content for a plane;
//! - an exported surface's plane made at an index counts among the living planes, as a texture
//!   does, and no longer once the surface is gone.
//!
//! Each of these kernels may reach a texture (`Interface::reaches_textures`), so its dispatches look
//! for the content a plane asks of it, whatever the encoder bound.
//!
//! `llvm-as` assembles the kernels; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{floats, library, pass, read, run, target, Buffers, SIDE};
    use crate::tests::labels::Label;
    use crate::tests::skips::skipped;
    use crate::texture::live_padded_plane;
    use crate::{
        BufferLayout, ColorAttachmentDescriptor, ComputePipelineDescriptor, ComputePipelineState,
        Device, DispatchType, ExportHandle, FunctionDescriptor, HeapRange, HostBytes, IndexClass,
        Library, MemoryClass, PixelFormat, PlaneSpec, PrimitiveType, Region,
        RenderPipelineDescriptor, Resource, ResourceUsage, SamplerAddressMode, SamplerBorderColor,
        SamplerDescriptor, SamplerMinMagFilter as Filter, SamplerState, StageSource, StorageMode,
        SurfaceForm, SurfaceSpec, Texture, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::engine_dir;

    /// The plane's width and height.
    const N: u32 = 4;
    /// The accesses one thread of the fixture makes.
    const ACCESSES: usize = 10;
    /// The access that answers a `half`.
    const HALF: usize = 7;

    /// Texel `(x, y)`'s two codes: no two texels hold the same.
    fn codes(x: u32, y: u32) -> [u32; 2] {
        [
            (67 * x + 251 * y + 13) % 1024,
            (1000 - 59 * x - 201 * y) % 1024,
        ]
    }

    /// The plane's bytes, `channels` words a texel, every padding bit a one.
    fn bytes(channels: usize) -> Vec<u8> {
        (0..N * N)
            .flat_map(|i| codes(i % N, i / N).into_iter().take(channels))
            .flat_map(|code| ((code << 6 | 63) as u16).to_le_bytes())
            .collect()
    }

    /// Texel `(x, y)`'s value, past the edge as `edge` addresses it: Metal's of an opaque-white
    /// border (the conformance cases `padded-plane-accesses-*`).
    fn texel(channels: usize, [x, y]: [f32; 2], edge: SamplerAddressMode) -> [f32; 4] {
        let inside = [x, y].iter().all(|c| (0.0..N as f32).contains(c));
        if edge == SamplerAddressMode::ClampToBorderColor && !inside {
            // Opaque white, in the lanes the format holds and alpha.
            return [1.0, if channels == 2 { 1.0 } else { 0.0 }, 0.0, 1.0];
        }
        let at = |c: f32| match edge {
            SamplerAddressMode::Repeat => (c as i32).rem_euclid(N as i32) as u32,
            _ => c.clamp(0.0, (N - 1) as f32) as u32,
        };
        let [red, green] = codes(at(x), at(y)).map(|code| code as f32 / 1023.0);
        [red, if channels == 2 { green } else { 0.0 }, 0.0, 1.0]
    }

    /// The value a sample at `uv` through `filter` reads.
    fn sampled(
        channels: usize,
        uv: [f32; 2],
        filter: Filter,
        edge: SamplerAddressMode,
    ) -> [f32; 4] {
        let at = uv.map(|c| c * N as f32);
        if filter == Filter::Nearest {
            return texel(channels, at.map(f32::floor), edge);
        }
        let low = at.map(|c| (c - 0.5).floor());
        let part = [at[0] - 0.5 - low[0], at[1] - 0.5 - low[1]];
        let mut sum = [0.0; 4];
        for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let weight = |k: usize, high: i32| match high {
                0 => 1.0 - part[k],
                _ => part[k],
            };
            let t = texel(channels, [low[0] + i as f32, low[1] + j as f32], edge);
            for (sum, value) in sum.iter_mut().zip(t) {
                *sum += value * weight(0, i) * weight(1, j);
            }
        }
        sum
    }

    /// The points each thread takes, `(u, v, level, gradient)`: inside, at the edge and past it,
    /// each a quarter of a texel off the centres, and levels and gradients on both sides of 0.
    const POINTS: [[f32; 4]; 6] = [
        [0.4375, 0.3125, 0.0, 0.0625],
        [0.4375, 0.8125, 0.25, 0.5],
        [0.8125, 0.5625, -1.0, 0.25],
        [0.0625, 0.0625, 3.0, 2.0],
        [-0.1875, 0.4375, 0.0, 0.125],
        [1.1875, 1.3125, 1.0, 1.0],
    ];

    /// What the fixture writes at `point` over a plane of `channels`, through a sampler of the two
    /// filters.
    fn wanted(
        channels: usize,
        [u, v, level, gradient]: [f32; 4],
        (min, mag): (Filter, Filter),
        edge: SamplerAddressMode,
    ) -> [[f32; 4]; ACCESSES] {
        let uv = [u, v];
        let at = uv.map(|c| c * N as f32);
        let inside = at.iter().all(|c| (0.0..N as f32).contains(c));
        let outside = [0.0, 0.0, 0.0, 1.0];
        let by = |minifies: bool| sampled(channels, uv, if minifies { min } else { mag }, edge);
        let low = at.map(|c| (c - 0.5).floor());
        // Metal's order: (0, 1), (1, 1), (1, 0), (0, 0) of the footprint.
        let gather = |c: usize| {
            [(0., 1.), (1., 1.), (1., 0.), (0., 0.)]
                .map(|(i, j)| texel(channels, [low[0] + i, low[1] + j], edge)[c])
        };
        [
            match inside {
                true => texel(channels, at.map(f32::floor), edge),
                false => outside,
            },
            by(false),
            by(level > 0.0),
            by(gradient * N as f32 > 1.0),
            gather(0),
            gather(1),
            sampled(
                channels,
                uv,
                Filter::Linear,
                SamplerAddressMode::ClampToEdge,
            ),
            by(level > 0.0),
            sampled(
                channels,
                uv,
                Filter::Nearest,
                SamplerAddressMode::ClampToEdge,
            ),
            sampled(
                channels,
                uv,
                Filter::Linear,
                SamplerAddressMode::ClampToEdge,
            ),
        ]
    }

    /// How an encoder names the plane a function reaches.
    #[derive(Clone, Copy, Debug)]
    enum Named {
        /// Through the slots of `pph_slot`, no handle at all.
        Slot,
        /// `use_resource`.
        Resource,
        /// `use_heap` of the block that holds it.
        Heap(crate::BlockId),
        /// Bound at a texture slot `pph_handle` does not have.
        Bound,
    }

    /// The fixture's functions.
    struct Functions {
        library: Library,
        slot: ComputePipelineState,
        handle: ComputePipelineState,
    }

    /// The first index the pipelines take for the fixture's constexpr samplers.
    const CONSTEXPR: u32 = 6;

    fn kernel(device: &Device, library: &Library, name: &str) -> ComputePipelineState {
        let function = FunctionDescriptor::new(library.function(name).expect("the kernel"));
        let d = ComputePipelineDescriptor::new(StageSource::Function(function));
        let state = device
            .new_compute_pipeline_state(&d, |s| Ok((CONSTEXPR..).take(s.len()).collect()))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        // By a slot or by a handle: a dispatch of it looks at the textures there are.
        assert!(state.inner.compiled.whole.interface.reaches_textures);
        state
    }

    impl Functions {
        fn new(device: &Device, library: &Library) -> Functions {
            Functions {
                library: library.clone(),
                slot: kernel(device, library, "pph_slot"),
                handle: kernel(device, library, "pph_handle"),
            }
        }

        /// Every access at every point of `plane` through `sampler`.
        fn accesses(
            &self,
            name: &str,
            device: &Device,
            (plane, named): (&Texture, Named),
            sampler: &SamplerState,
        ) -> Vec<[[f32; 4]; ACCESSES]> {
            let mut buffers = Buffers::new(device);
            let id = plane.gpu_resource_id().to_bits();
            let members = [id, id, sampler.gpu_resource_id().to_bits()];
            let members = buffers.of(device, &members.map(u64::to_le_bytes).concat());
            let at = buffers.of(device, &floats(&POINTS.concat()));
            let out = buffers.of(device, &[0; 16 * ACCESSES * POINTS.len()]);
            let queue = device.new_command_queue(1).expect("a queue");
            let command = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            match named {
                Named::Slot => {
                    encoder.set_compute_pipeline_state(&self.slot).unwrap();
                    encoder.set_texture(Some(plane), 0).unwrap();
                    encoder.set_texture(Some(plane), 1).unwrap();
                    encoder.set_sampler_state(Some(sampler), 0).unwrap();
                }
                _ => {
                    encoder.set_compute_pipeline_state(&self.handle).unwrap();
                    encoder.set_buffer(Some(&members), 0, 0).unwrap();
                }
            }
            match named {
                Named::Slot => {}
                Named::Resource => encoder
                    .use_resource(Resource::Texture(plane), ResourceUsage::READ)
                    .unwrap(),
                Named::Heap(block) => encoder.use_heap(block).unwrap(),
                Named::Bound => encoder.set_texture(Some(plane), 5).unwrap(),
            }
            encoder.set_buffer(Some(&at), 0, 1).unwrap();
            encoder.set_buffer(Some(&out), 0, 2).unwrap();
            let threads = POINTS.len() as u32;
            (encoder.dispatch_threads([threads, 1, 1], [threads, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {named:?}: {error}"));
            encoder.end_encoding();
            run(name, &command);
            let contents = out.contents().expect("a Shared buffer");
            (0..POINTS.len())
                // SAFETY: the buffer holds one such array a point, and its dispatch finished.
                .map(|i| unsafe { contents.cast::<[[f32; 4]; ACCESSES]>().add(i).read() })
                .collect()
        }
    }

    /// The sampler of the two filters and the address mode on both axes, at `index`.
    fn sampler(
        device: &Device,
        index: u32,
        (min, mag): (Filter, Filter),
        edge: SamplerAddressMode,
    ) -> SamplerState {
        let mut d = SamplerDescriptor::new();
        (d.min_filter, d.mag_filter) = (min, mag);
        (d.s_address_mode, d.t_address_mode) = (edge, edge);
        d.border_color = SamplerBorderColor::OpaqueWhite;
        device.new_sampler_state(&d, index).expect("a sampler")
    }

    /// The plane of `format` that `d` describes at `index`, holding [`bytes`].
    fn shared_plane(device: &Device, format: PixelFormat, index: u32) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, N, N);
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Shared;
        let plane = device.new_texture(&d, Some(index)).expect("a plane");
        let data = bytes(channels(format));
        let region = Region {
            origin: [0; 3],
            size: [N, N, 1],
        };
        let size = data.len() as u64;
        (plane.replace_region(
            region,
            0,
            0,
            HostBytes::from(&data[..]),
            size / u64::from(N),
            size,
        ))
        .expect("the plane's bytes");
        plane
    }

    /// The channels a plane of `format` holds.
    fn channels(format: PixelFormat) -> usize {
        match format {
            PixelFormat::R10UnormX6 => 1,
            _ => 2,
        }
    }

    /// The largest difference between two values.
    fn apart(a: [f32; 4], b: [f32; 4]) -> f32 {
        a.into_iter()
            .zip(b)
            .fold(0.0, |most, (a, b)| most.max((a - b).abs()))
    }

    #[test]
    fn every_access_of_a_padded_plane_by_handle_answers_its_values() {
        let Some(library) = library(&engine_dir().join("pph_accesses.ll")) else {
            return;
        };
        each_device(Label::PaddedPhotoHandles, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 8).unwrap();
            let functions = Functions::new(&device, &library);
            const L: Filter = Filter::Linear;
            const P: Filter = Filter::Nearest;
            for format in [PixelFormat::R10UnormX6, PixelFormat::RG10UnormX12] {
                let channels = channels(format);
                let plane = shared_plane(&device, format, 1);
                // The same plane in a heap, reached by no slot and named by the heap alone.
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, N, N);
                d.usage = TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Private;
                let private = MemoryClass::Private;
                let block = device.take_block(private, private.block_len()).unwrap();
                let heap = HeapRange {
                    block: block.id,
                    offset: 0,
                    len: device.heap_texture_size_and_align(&d).unwrap().size,
                };
                let placed = device.new_heap_texture(&d, Some(2), heap, 0).unwrap();
                let mut buffers = Buffers::new(&device);
                let data = bytes(channels);
                let source = buffers.of(&device, &data);
                let queue = device.new_command_queue(1).unwrap();
                let command = queue.command_buffer().unwrap();
                let mut blit = command.blit_command_encoder().unwrap();
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: (data.len() / N as usize) as u64,
                    bytes_per_image: 0,
                };
                blit.copy_from_buffer(&source, layout, [N, N, 1], &placed, TexturePlace::default())
                    .unwrap();
                blit.end_encoding();
                run(name, &command);

                use SamplerAddressMode::{ClampToBorderColor, ClampToEdge, Repeat};
                for (filters, edge) in [
                    ((P, P), ClampToEdge),
                    ((L, L), Repeat),
                    ((L, P), ClampToEdge),
                    ((P, L), Repeat),
                    ((L, P), ClampToBorderColor),
                    ((P, L), ClampToBorderColor),
                ] {
                    let sampler = sampler(&device, 1, filters, edge);
                    let what = format!("{name}: {format:?} {filters:?} {edge:?}");
                    for (plane, named) in [
                        (&plane, Named::Slot),
                        (&plane, Named::Resource),
                        (&placed, Named::Heap(block.id)),
                        (&plane, Named::Bound),
                    ] {
                        let got = functions.accesses(&what, &device, (plane, named), &sampler);
                        for (got, point) in got.iter().zip(POINTS) {
                            let want = wanted(channels, point, filters, edge);
                            for (i, (got, want)) in got.iter().zip(want).enumerate() {
                                let step = if i == HALF { 5e-4 } else { 1e-6 };
                                assert!(
                                    apart(*got, want) <= step,
                                    "{what}: {named:?}: access {i} at {point:?}: {got:?} for \
                                     {want:?}"
                                );
                            }
                        }
                    }
                }
                draws(name, &device, &functions.library, (&placed, block.id));
                drop((plane, placed));
            }
        });
    }

    /// A draw's samples with its own derivatives of `plane`, a heap's texture its encoder names by
    /// the heap alone: magnified, and minified past the plane's one level.
    fn draws(name: &str, device: &Device, library: &Library, plane: (&Texture, crate::BlockId)) {
        let (plane, block) = plane;
        const FLOAT: PixelFormat = PixelFormat::RGBA32Float;
        let format = plane.descriptor().pixel_format;
        let function = |entry: &str| {
            let function = library.function(entry).expect("the function");
            StageSource::Function(FunctionDescriptor::new(function))
        };
        let mut d = RenderPipelineDescriptor::new(function("pph_vertex"));
        d.fragment = Some(function("pph_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FLOAT));
        let state = crate::tests::draw::on_device::state(name, device, &d);
        let color = target(device, FLOAT, TextureUsage::RENDER_TARGET);
        let edge = SamplerAddressMode::Repeat;
        for filters in [
            (Filter::Linear, Filter::Nearest),
            (Filter::Nearest, Filter::Linear),
        ] {
            let sampler = sampler(device, 1, filters, edge);
            // The texels a pixel steps: a half, then one and a half.
            for (spread, filter) in [(1.0f32, filters.1), (3.0, filters.0)] {
                let mut buffers = Buffers::new(device);
                let id = plane.gpu_resource_id().to_bits();
                let members = [id, id, sampler.gpu_resource_id().to_bits()];
                let members = buffers.of(device, &members.map(u64::to_le_bytes).concat());
                let step = buffers.of(device, &floats(&[spread / SIDE as f32; 2]));
                let queue = device.new_command_queue(1).unwrap();
                let command = queue.command_buffer().unwrap();
                let mut encoder = command.render_command_encoder(&pass(&color, None)).unwrap();
                encoder.use_heap(block).unwrap();
                encoder.set_render_pipeline_state(&state).unwrap();
                encoder.set_vertex_buffer(Some(&step), 0, 0).unwrap();
                encoder.set_fragment_buffer(Some(&members), 0, 0).unwrap();
                (encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                encoder.end_encoding();
                run(name, &command);
                let texels = read(&color, 16);
                for (i, texel) in texels.as_chunks::<16>().0.iter().enumerate() {
                    let got: [f32; 4] = std::array::from_fn(|c| {
                        f32::from_le_bytes(std::array::from_fn(|b| texel[4 * c + b]))
                    });
                    let i = i as u32;
                    let pixel = [i % SIDE, i / SIDE];
                    let uv = pixel.map(|p| (p as f32 + 0.5) / SIDE as f32 * spread);
                    let want = sampled(channels(format), uv, filter, edge);
                    assert!(
                        apart(got, want) <= 1e-6,
                        "{name}: {format:?} {filters:?} over {spread} at {pixel:?}: {got:?} for \
                         {want:?}"
                    );
                }
            }
        }
    }

    /// The handle kernel's content for padded planes is made at the first dispatch after one
    /// lives, though the encoder's bindings, state and declarations are those of the dispatch
    /// before, and once. A device with none makes none.
    #[test]
    fn a_plane_made_between_two_like_dispatches_changes_the_content() {
        let Some(library) = library(&engine_dir().join("pph_accesses.ll")) else {
            return;
        };
        each_device(Label::PaddedPhotoBetween, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 3).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 8).unwrap();
            let functions = Functions::new(&device, &library);
            let ends = (Filter::Nearest, Filter::Nearest);
            let sampler = sampler(&device, 1, ends, SamplerAddressMode::ClampToEdge);
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, N, N);
            d.usage = TextureUsage::SHADER_READ;
            let plain = device.new_texture(&d, Some(1)).unwrap();
            let made = || device.counters().metrics().translations_at_encode;
            let live = || live_padded_plane(&device.core().counters);
            let mut buffers = Buffers::new(&device);
            let id = plain.gpu_resource_id().to_bits();
            let members = [id, id, sampler.gpu_resource_id().to_bits()];
            let members = buffers.of(&device, &members.map(u64::to_le_bytes).concat());
            let at = buffers.of(&device, &floats(&POINTS.concat()));
            let out = buffers.of(&device, &[0; 16 * ACCESSES * POINTS.len()]);
            let queue = device.new_command_queue(1).unwrap();
            let command = queue.command_buffer().unwrap();
            let mut encoder = command
                .compute_command_encoder(DispatchType::Serial)
                .unwrap();
            encoder
                .set_compute_pipeline_state(&functions.handle)
                .unwrap();
            encoder.set_buffer(Some(&members), 0, 0).unwrap();
            encoder.set_buffer(Some(&at), 0, 1).unwrap();
            encoder.set_buffer(Some(&out), 0, 2).unwrap();
            encoder
                .use_resource(Resource::Texture(&plain), ResourceUsage::READ)
                .unwrap();
            let mut dispatch = |plane: Option<PixelFormat>| {
                assert_eq!(live(), plane, "{name}");
                let before = made();
                encoder.dispatch_threads([6, 1, 1], [6, 1, 1]).unwrap();
                made() - before
            };
            assert_eq!([dispatch(None), dispatch(None)], [0, 0], "{name}: none");
            let format = PixelFormat::R10UnormX6;
            let plane = shared_plane(&device, format, 2);
            assert_eq!(dispatch(Some(format)), 1, "{name}: the first with one");
            assert_eq!(dispatch(Some(format)), 0, "{name}: the second with one");
            let view = plane
                .new_texture_view(format, TextureType::Type2D, 0..1, 0..1, Some(3))
                .unwrap();
            drop(plane);
            assert_eq!(dispatch(Some(format)), 0, "{name}: its view alone");
            drop(view);
            assert_eq!(dispatch(None), 0, "{name}: none again");
            encoder.end_encoding();
            run(name, &command);
        });
    }

    /// A padded plane of an exported surface made at an index, which a handle may name, is a
    /// living plane from its make to the surface's drop, in place and in the copy form: for each
    /// handle the device exports and each padded format, the plane alive while the surface lives
    /// and once it is gone, printed with the surface's form.
    #[test]
    fn a_surface_s_padded_plane_at_an_index_counts_while_it_lives() {
        each_device(Label::PaddedPhotoSurface, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
            let live = || live_padded_plane(&device.core().counters);
            let exports = &device.core().exports;
            let (mut in_place, mut wrong) = (0, Vec::new());
            for handle in ExportHandle::ALL {
                if !exports.offers(handle) || (handle.foreign() && !exports.foreign) {
                    continue;
                }
                for format in [PixelFormat::R10UnormX6, PixelFormat::RG10UnormX12] {
                    let what = format!("{name}: {handle:?} {format:?}");
                    let mut d = TextureDescriptor::new(TextureType::Type2D, format, 256, 64);
                    d.usage = TextureUsage::SHADER_READ;
                    d.storage_mode = StorageMode::Private;
                    let planes = [PlaneSpec {
                        descriptor: d,
                        index: Some(1),
                        rows_below: 0,
                    }];
                    let spec = SurfaceSpec::new(handle, &planes);
                    let (surface, export) = match device.new_exported_surface(&spec) {
                        Ok(made) => made,
                        Err(error) => {
                            println!("padded surface: {what}: no surface: {error}");
                            continue;
                        }
                    };
                    (surface.wait_until_ready()).unwrap_or_else(|error| panic!("{what}: {error}"));
                    let alive = live();
                    drop(surface);
                    let gone = live();
                    println!(
                        "padded surface: {what}: {:?}: a plane lives {alive:?}, then {gone:?}",
                        export.form
                    );
                    in_place += u32::from(export.form == SurfaceForm::InPlace);
                    if (alive, gone) != (Some(format), None) {
                        wrong.push((what, alive, gone));
                    }
                }
            }
            if in_place == 0 {
                skipped(name, "no padded plane in place");
            }
            assert!(
                wrong.is_empty(),
                "planes that live while their surface does, and after it: {wrong:?}"
            );
        });
    }

    /// While a plane lives, a kernel that writes a `float` texture through a handle runs a content
    /// that may write one, and a kernel that writes a `uint` texture so runs its own.
    #[test]
    fn an_integer_writer_makes_no_content_for_a_padded_plane() {
        use crate::tests::storage_element::on_device::ARGUMENT_KERNELS;
        use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};
        let integers = ARGUMENT_KERNELS
            .replace("write_texture_2d.v4f32", "write_texture_2d.u.v4i32")
            .replace("texture2d<float, write>", "texture2d<uint, write>")
            .replace(
                "<4 x float> <float 1.0, float 0.5, float 0.25, float 1.0>",
                "<4 x i32> <i32 7, i32 0, i32 0, i32 1>",
            )
            .replace("<4 x float>, i32, i32)", "<4 x i32>, i32, i32)");
        let mut libraries = Vec::new();
        for text in [ARGUMENT_KERNELS, &integers] {
            match llvm_assemble_text(text) {
                Ok(bitcode) => libraries.push(Library::from_air(&bitcode).expect("the writer")),
                Err(AssembleError::Missing(why)) => {
                    eprintln!("SKIPPED: {why}");
                    return;
                }
                Err(error) => panic!("the writer: {error:?}"),
            }
        }
        each_device(Label::PaddedPhotoIntegers, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 3).unwrap();
            let _plane = shared_plane(&device, PixelFormat::R10UnormX6, 1);
            for (i, (library, format, content)) in [
                (&libraries[0], PixelFormat::R32Float, 1),
                (&libraries[1], PixelFormat::R32Uint, 0),
            ]
            .into_iter()
            .enumerate()
            {
                let writer = kernel(&device, library, "argument_write");
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, 2, 2);
                d.usage = TextureUsage::SHADER_WRITE;
                d.storage_mode = StorageMode::Shared;
                let written = device.new_texture(&d, Some(2 + i as u32)).unwrap();
                let mut buffers = Buffers::new(&device);
                let id = written.gpu_resource_id().to_bits();
                let argument = buffers.of(&device, &id.to_le_bytes());
                let before = device.counters().metrics().translations_at_encode;
                let queue = device.new_command_queue(1).unwrap();
                let command = queue.command_buffer().unwrap();
                let mut encoder = command
                    .compute_command_encoder(DispatchType::Serial)
                    .unwrap();
                encoder.set_compute_pipeline_state(&writer).unwrap();
                encoder.set_buffer(Some(&argument), 0, 0).unwrap();
                encoder
                    .use_resource(Resource::Texture(&written), ResourceUsage::WRITE)
                    .unwrap();
                encoder.dispatch_threadgroups([1; 3], [2, 2, 1]).unwrap();
                encoder.end_encoding();
                run(name, &command);
                let made = device.counters().metrics().translations_at_encode - before;
                assert_eq!(made, content, "{name}: {format:?}");
                let mut texel = [0; 4];
                let region = Region {
                    origin: [1, 1, 0],
                    size: [1, 1, 1],
                };
                written
                    .get_bytes(&mut texel, 4, 4, region, 0, 0)
                    .expect("the written texel");
                let want = match format {
                    PixelFormat::R32Uint => 7,
                    _ => 1.0f32.to_bits(),
                };
                assert_eq!(u32::from_le_bytes(texel), want, "{name}: {format:?}");
            }
        });
    }

    /// A Private texture of `format` of `size` at `index` holding `bytes`.
    fn private_texture(
        name: &str,
        device: &Device,
        (format, size, index): (PixelFormat, [u32; 2], u32),
        bytes: &[u8],
    ) -> Texture {
        let [width, height] = size;
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, height);
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Private;
        let texture = device.new_texture(&d, Some(index)).expect("a texture");
        let mut buffers = Buffers::sized(device, bytes.len() as u64);
        let source = buffers.of(device, bytes);
        let queue = device.new_command_queue(1).expect("a queue");
        let command = queue.command_buffer().expect("a command buffer");
        let mut blit = command.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: bytes.len() as u64 / u64::from(height),
            bytes_per_image: 0,
        };
        let (size, to) = ([width, height, 1], TexturePlace::default());
        (blit.copy_from_buffer(&source, layout, size, &texture, to)).expect("a copy");
        blit.end_encoding();
        run(name, &command);
        texture
    }

    /// Prints what a living plane costs a kernel that samples through a handle: the making of its
    /// second content, and the GPU time of one linear sample a pixel of a 1080p frame of an
    /// `RGBA8Unorm` texture with none alive and with one, and of an `RG10UnormX12` plane. The
    /// arms take turns, each time a median of nine dispatches of a command buffer of their own.
    #[test]
    #[ignore = "prints times; run it on one device with --run-ignored only"]
    fn time_a_handle_sample_with_a_padded_plane_alive() {
        const SIZE: [u32; 2] = [1920, 1080];
        const RUNS: usize = 9;
        let Some(library) = library(&engine_dir().join("pph_accesses.ll")) else {
            return;
        };
        each_device(Label::PaddedPhotoTime, |name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 8).unwrap();
            let state = kernel(&device, &library, "pph_frame");
            let both = (Filter::Linear, Filter::Linear);
            let sampler = sampler(&device, 1, both, SamplerAddressMode::ClampToEdge);
            let bytes: Vec<u8> = (0..SIZE[0] * SIZE[1] * 4)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
                .collect();
            let plain = private_texture(name, &device, (PixelFormat::RGBA8Unorm, SIZE, 1), &bytes);
            let mut buffers = Buffers::new(&device);
            let pixels = SIZE[0] * SIZE[1];
            let private = MemoryClass::Private;
            let block = device.take_block(private, u64::from(pixels) * 16).unwrap();
            let out = device
                .new_buffer(block.id, 0, u64::from(pixels) * 16, Some(0))
                .unwrap();
            let queue = device.new_command_queue(1).unwrap();
            let mut median = |texture: &Texture| {
                let id = texture.gpu_resource_id().to_bits();
                let members = [id, id, sampler.gpu_resource_id().to_bits()];
                let members = buffers.of(&device, &members.map(u64::to_le_bytes).concat());
                let mut times: Vec<u64> = (0..RUNS)
                    .map(|_| {
                        let command = queue.command_buffer().unwrap();
                        let mut encoder = command
                            .compute_command_encoder(DispatchType::Serial)
                            .unwrap();
                        encoder.set_compute_pipeline_state(&state).unwrap();
                        encoder.set_buffer(Some(&members), 0, 0).unwrap();
                        encoder.set_buffer(Some(&out), 0, 1).unwrap();
                        encoder
                            .use_resource(Resource::Texture(texture), ResourceUsage::READ)
                            .unwrap();
                        encoder
                            .dispatch_threads([SIZE[0], SIZE[1], 1], [8, 8, 1])
                            .unwrap();
                        encoder.end_encoding();
                        run(name, &command);
                        (command.gpu_end_time()).saturating_sub(command.gpu_start_time())
                    })
                    .collect();
                times.sort_unstable();
                times[RUNS / 2]
            };
            for round in 0..5 {
                let none = median(&plain);
                let before = device.counters().metrics();
                let wide = (PixelFormat::RG10UnormX12, SIZE, 2);
                let plane = private_texture(name, &device, wide, &bytes);
                let alive = median(&plain);
                let padded = median(&plane);
                drop(plane);
                let after = device.counters().metrics();
                println!(
                    "{name}: round {round}: an RGBA8Unorm sample {none} ns with none alive, \
                     {alive} ns with one, a plane's {padded} ns; contents made \
                     {} in {} ns",
                    after.translations_at_encode - before.translations_at_encode,
                    after.translation_at_encode_nanos - before.translation_at_encode_nanos,
                );
            }
        });
    }
}

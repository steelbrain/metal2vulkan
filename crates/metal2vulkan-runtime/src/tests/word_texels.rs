//! `ulong` texels a texture atomic updates (`PushField::TextureWordBase`, `PushField::HandleWords`),
//! under a device cfg on every device of the cfg's kind, through the owned fixture
//! `forms/word_texels`, whose answers on Metal the conformance suite's `word_texels` family compares.
//! Here is what the runtime makes for them and what it refuses.
//!
//! - The first dispatch that updates an `RG32Uint` texture of three levels makes a 64-bit view of
//!   each (`Metrics::image_view_creates`) and takes one run for them (`Gauges::level_elements`), a
//!   second makes neither, and the texels hold the greatest word each was offered. Of an argument
//!   buffer's four textures, the three made for atomics take a run each, and the one of two levels a
//!   second for its own views. Every run is back once the textures are released.
//! - The table that names a texture's run by its index is made at the first launch of a function that
//!   looks one up (`Gauges::index_tables`), once, whatever textures come and go over 200 launches, and
//!   goes with the device. An update of a texture at a slot makes none.
//! - A draw behind the update in one command buffer reads the words the kernel left, as Metal's
//!   tracking of a texture says it does. Metal itself reads the texture's old texels there in most
//!   runs, so no recording holds it.
//! - A texture made without `ShaderAtomic` usage is `Refusal::TextureUsageAtSlot`, and an `RG32Uint`
//!   view of an `RGBA16Uint` texture, whose image lists no 64-bit format, is `Gap::StorageElement` of
//!   `StorageElementCase::WholeWords`.
//! - Through a view of a later level, a later slice or both, a function's updates, writes and reads
//!   reach that level and slice and no other; on a driver of `DriverBug::WordAtomicLevels`, and on
//!   every device once that row is set, a view of a later level is `Gap::StorageElement` of
//!   `StorageElementCase::LowerLevelWords`, at a slot and through an argument buffer, and a view of the
//!   first level runs.
//! - On a device described without `shaderImageInt64Atomics`, the states over a texture are refused by
//!   that name, and one over a texture buffer is made.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::floor::DriverBug;
    use crate::tests::command::on_device::{each_device, each_device_with, ran, within};
    use crate::tests::draw::on_device::{self as draw, put, texels_of, Buffers};
    use crate::{
        Buffer, ColorAttachmentDescriptor, ComputeCommandEncoder, ComputePipelineDescriptor,
        ComputePipelineState, Device, DeviceOptions, DispatchType, Error, FunctionDescriptor, Gap,
        Gauges, IndexClass, Library, PixelFormat, PrimitiveType, Refusal, RenderPipelineDescriptor,
        Resource, ResourceUsage, Stage, StageSource, StorageElementCase, StorageMode, Texture,
        TextureBacking, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::device::{DeviceDescription, VkFeature};
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

    const SIDE: u32 = 8;
    const THREADS: u32 = 4096;

    fn library() -> Library {
        let fixture = fixtures_dir().join("forms/word_texels.ll");
        Library::from_air(&llvm_assemble(&fixture)).expect("the library")
    }

    fn state(
        device: &Device,
        library: &Library,
        entry: &str,
    ) -> Result<ComputePipelineState, Error> {
        let function = library.function(entry).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        device.new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()]))
    }

    /// The state of `entry`, or `None` on a device without `shaderImageInt64Atomics`, which refuses
    /// it by that name.
    fn updating(
        name: &str,
        device: &Device,
        library: &Library,
        entry: &str,
    ) -> Option<ComputePipelineState> {
        let state = state(device, library, entry);
        if device.translator().profile().image_int64_atomics() {
            return Some(state.unwrap_or_else(|error| panic!("{name}: {entry}: {error}")));
        }
        let Err(error) = state else {
            panic!("{name}: {entry}: made without the feature");
        };
        let said = format!("{error:?}");
        assert!(
            said.contains("ImageAtomics") && said.contains("ShaderImageInt64Atomics"),
            "{name}: {entry}: {said}"
        );
        println!("word texels: {name}: no shaderImageInt64Atomics");
        None
    }

    /// The usage of a texture a function updates.
    fn updated() -> TextureUsage {
        TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE | TextureUsage::SHADER_ATOMIC
    }

    /// An 8 by 8 texture of `format`, `levels` levels and `usage` at `index`, every byte 0.
    fn texture(
        (name, device): (&str, &Device),
        (format, usage): (PixelFormat, TextureUsage),
        levels: u32,
        index: u32,
    ) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.mipmap_level_count = levels;
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        let texture =
            (device.new_texture(&d, Some(index))).unwrap_or_else(|error| panic!("{name}: {error}"));
        for level in 0..levels {
            let side = (SIDE >> level) as usize;
            put(&texture, level, 0, &vec![0; 8 * side * side]);
        }
        texture
    }

    /// What `wt_race`'s threads leave in each texel of a texture of zeros: the greatest word it was
    /// offered (the fixture's `offered`).
    fn greatest() -> Vec<u64> {
        let mut texels = vec![0u64; (SIDE * SIDE) as usize];
        for i in 0..THREADS {
            let mixed = i.wrapping_mul(2_654_435_761);
            let (x, y) = ((mixed >> 7) % SIDE, (mixed >> 16) % SIDE);
            let depth = (mixed >> 28) * 0x1111_1111;
            let texel = &mut texels[(y * SIDE + x) as usize];
            *texel = (*texel).max(u64::from(depth) << 32 | u64::from(i + 1));
        }
        texels
    }

    /// The first level's texels.
    fn words(texture: &Texture) -> Vec<u64> {
        let bytes = texels_of(texture, 0, 0, (8 * SIDE * SIDE) as usize);
        let each = bytes.as_chunks::<8>().0.iter();
        each.map(|w| u64::from_le_bytes(*w)).collect()
    }

    /// Binds `texture` and dispatches `wt_race`'s threads.
    fn race(encoder: &mut ComputeCommandEncoder, texture: &Texture) -> Result<(), Error> {
        encoder.set_texture(Some(texture), 0)?;
        encoder.set_bytes(&SIDE.to_le_bytes(), 0)?;
        encoder.dispatch_threads([THREADS, 1, 1], [64, 1, 1])
    }

    #[test]
    fn a_texture_s_64_bit_views_are_made_once_and_given_back() {
        let library = library();
        each_device(|name, _, device| {
            let Some(state) = updating(name, &device, &library, "wt_race") else {
                return;
            };
            let counters = device.counters();
            let views = || counters.metrics().image_view_creates.count;
            let runs = || counters.gauges().level_elements;
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let kept = texture((name, &device), (PixelFormat::RG32Uint, updated()), 3, 1);
            let made = views();
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_compute_pipeline_state(&state))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for bind in ["the first bind", "the bind again"] {
                race(&mut encoder, &kept).unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!([views() - made, runs()], [3, 1], "{name}: {bind}");
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(words(&kept), greatest(), "{name}");
            let tables = counters.gauges().index_tables;
            assert_eq!(
                tables, 0,
                "{name}: a launch that looks none up made a table"
            );
            drop(command_buffer);
            drop(kept);
            within("the run's return", || runs() == 0);
        });
    }

    #[test]
    fn an_argument_buffer_s_textures_take_a_run_each_that_is_made_for_atomics() {
        let library = library();
        each_device(|name, _, device| {
            let Some(state) = updating(name, &device, &library, "wt_held") else {
                return;
            };
            let runs = || device.counters().gauges().level_elements;
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let textures = [
                (updated(), 2, 1),
                (updated(), 1, 2),
                (plain, 1, 3),
                (updated(), 1, 4),
            ]
            .map(|(usage, levels, index)| {
                let made = (PixelFormat::RG32Uint, usage);
                texture((name, &device), made, levels, index)
            });
            let mut buffers = Buffers::new(&device);
            let [held, out] = [32, 512].map(|bytes| buffers.of(&device, &vec![0; bytes]));
            place_ids(&held, &textures);
            let queue = device.new_command_queue(1).expect("a queue");
            for turn in ["the first dispatch", "the dispatch again"] {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let call = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {turn}: {error}"))
                };
                call(encoder.set_compute_pipeline_state(&state));
                for texture in &textures {
                    let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                    call(encoder.use_resource(Resource::Texture(texture), usage));
                }
                call(encoder.set_buffer(Some(&held), 0, 0));
                call(encoder.set_bytes(&SIDE.to_le_bytes(), 1));
                call(encoder.set_buffer(Some(&out), 0, 2));
                call(encoder.dispatch_threads([THREADS, 1, 1], [64, 1, 1]));
                encoder.end_encoding();
                ran(name, &command_buffer);
                assert_eq!(runs(), 4, "{name}: {turn}");
            }
            let left = words(&textures[2]);
            assert!(left.iter().all(|&word| word == 0), "{name}: {left:x?}");
            drop(textures);
            within("the runs' return", || runs() == 0);
        });
    }

    #[test]
    fn the_table_of_64_bit_views_is_made_once_and_goes_with_the_device() {
        let library = library();
        each_device(|name, _, device| {
            let Some(state) = updating(name, &device, &library, "wt_held") else {
                return;
            };
            let counters = device.counters();
            let tables = || counters.gauges().index_tables;
            assert_eq!(tables(), 0, "{name}: before the first launch");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let [held, out] = [32, 512].map(|bytes| buffers.of(&device, &vec![0; bytes]));
            let queue = device.new_command_queue(1).expect("a queue");
            let mut made = 0;
            for turn in 0..200 {
                let textures = [1, 2, 3, 4].map(|index| {
                    texture(
                        (name, &device),
                        (PixelFormat::RG32Uint, updated()),
                        2,
                        index,
                    )
                });
                place_ids(&held, &textures);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let call = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {turn}: {error}"))
                };
                call(encoder.set_compute_pipeline_state(&state));
                for texture in &textures {
                    let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                    call(encoder.use_resource(Resource::Texture(texture), usage));
                }
                call(encoder.set_buffer(Some(&held), 0, 0));
                call(encoder.set_bytes(&SIDE.to_le_bytes(), 1));
                call(encoder.set_buffer(Some(&out), 0, 2));
                call(encoder.dispatch_threads([THREADS, 1, 1], [64, 1, 1]));
                encoder.end_encoding();
                ran(name, &command_buffer);
                match turn {
                    0 => made = tables(),
                    _ => assert_eq!(tables(), made, "{name}: launch {turn}"),
                }
            }
            assert!((1..=2).contains(&made), "{name}: {made} tables");
            within("the runs' return", || counters.gauges().level_elements == 0);
            drop((_grant, held, out, buffers, queue, state, device));
            within("the teardown", || counters.gauges() == Gauges::default());
        });
    }

    #[test]
    fn a_draw_behind_an_update_reads_what_it_left() {
        let library = library();
        each_device(|name, _, device| {
            let Some(kernel) = updating(name, &device, &library, "wt_race") else {
                return;
            };
            let function = |entry| {
                StageSource::Function(FunctionDescriptor::new(
                    library.function(entry).expect("the function"),
                ))
            };
            let seen = PixelFormat::RGBA32Uint;
            let mut d = RenderPipelineDescriptor::new(function("wt_cover"));
            d.fragment = Some(function("wt_seen"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(seen));
            let drawn = draw::state(name, &device, &d);
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let kept = texture((name, &device), (PixelFormat::RG32Uint, updated()), 1, 1);
            let color = draw::target(&device, seen, TextureUsage::RENDER_TARGET);
            let queue = device.new_command_queue(1).expect("a queue");
            for turn in 0..20 {
                put(&kept, 0, 0, &[0; 512]);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let call = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {turn}: {error}"))
                };
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                call(encoder.set_compute_pipeline_state(&kernel));
                call(race(&mut encoder, &kept));
                encoder.end_encoding();
                let mut encoder = (command_buffer
                    .render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
                call(encoder.set_render_pipeline_state(&drawn));
                call(encoder.set_fragment_texture(Some(&kept), 0));
                call(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                ran(name, &command_buffer);
                let texels = texels_of(&color, 0, 0, 1024);
                let halves = texels.as_chunks::<8>().0.iter().step_by(2);
                let read: Vec<u64> = halves.map(|word| u64::from_le_bytes(*word)).collect();
                assert_eq!(read, greatest(), "{name}: {turn}");
            }
        });
    }

    /// Writes the resource IDs of `textures` over `held`'s first bytes, in order.
    fn place_ids(held: &Buffer, textures: &[Texture]) {
        let bytes: Vec<u8> = (textures.iter())
            .map(|texture| texture.gpu_resource_id())
            .flat_map(|id| (u64::from(id.index) | u64::from(id.word) << 32).to_le_bytes())
            .collect();
        let contents = held.contents().expect("a Shared buffer");
        // SAFETY: the bytes lie in the buffer, which is alive, and no GPU work uses it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len()) };
    }

    #[test]
    fn a_texture_made_for_no_atomic_or_without_64_bit_views_is_refused() {
        let library = library();
        each_device(|name, _, device| {
            let Some(state) = updating(name, &device, &library, "wt_race") else {
                return;
            };
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let unmarked = texture((name, &device), (PixelFormat::RG32Uint, plain), 1, 1);
            let usage = updated() | TextureUsage::PIXEL_FORMAT_VIEW;
            let other = texture((name, &device), (PixelFormat::RGBA16Uint, usage), 1, 2);
            let format = PixelFormat::RG32Uint;
            let view = (other.new_texture_view(format, TextureType::Type2D, 0..1, 0..1, Some(3)))
                .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_compute_pipeline_state(&state))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let refused = race(&mut encoder, &unmarked);
            let want = |usage| Refusal::TextureUsageAtSlot {
                stage: Stage::Kernel,
                index: 0,
                usage,
            };
            assert!(
                matches!(&refused, Err(Error::Refused(got)) if *got == want(plain)),
                "{name}: {refused:?}"
            );
            let refused = race(&mut encoder, &view);
            let gap = Gap::StorageElement {
                slot: Some(0),
                pixel_format: format,
                case: StorageElementCase::WholeWords,
                backing: TextureBacking::Texture,
            };
            assert!(
                matches!(&refused, Err(Error::Unsupported(got)) if *got == gap),
                "{name}: {refused:?}"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            assert!(words(&unmarked).iter().all(|&word| word == 0), "{name}");
        });
    }

    /// What `wt_group` leaves in the 8 by 8 texels of a texture of zeros: each its lane's write, and
    /// the least four lanes of a group the greatest word its two threads offered.
    fn grouped() -> Vec<u64> {
        let mut texels: Vec<u64> = (0..64).map(|i| ((i % 8) << 40) | 9).collect();
        for i in 0..64u64 {
            let texel = &mut texels[(i / 8 * 8 + (i % 8) / 2) as usize];
            *texel = (*texel).max(((i + 1) << 33) | (i % 8));
        }
        texels
    }

    #[test]
    fn an_update_through_a_view_reaches_its_own_level_and_slice() {
        let library = library();
        each_device(|name, _, device| {
            let Some(state) = updating(name, &device, &library, "wt_group") else {
                return;
            };
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let out = buffers.of(&device, &[0; 1024]);
            let queue = device.new_command_queue(1).expect("a queue");
            let format = PixelFormat::RG32Uint;
            let places = [(0, 0), (0, 1), (1, 0), (1, 1)];
            for (level, slice) in places {
                let mut d = TextureDescriptor::new(TextureType::Type2DArray, format, 16, 16);
                d.mipmap_level_count = 2;
                d.array_length = 2;
                d.usage = updated();
                d.storage_mode = StorageMode::Shared;
                let whole = (device.new_texture(&d, Some(1)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let bytes = |level: u32| 8 * (16usize >> level).pow(2);
                for (level, slice) in places {
                    put(&whole, level, slice, &vec![0; bytes(level)]);
                }
                let (levels, slices) = (level..level + 1, slice..slice + 1);
                let view =
                    (whole.new_texture_view(format, TextureType::Type2D, levels, slices, Some(2)))
                        .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let dispatched = encoder
                    .set_compute_pipeline_state(&state)
                    .and_then(|()| encoder.set_texture(Some(&view), 0))
                    .and_then(|()| encoder.set_buffer(Some(&out), 0, 0))
                    .and_then(|()| encoder.dispatch_threads([64, 1, 1], [8, 1, 1]));
                encoder.end_encoding();
                ran(name, &command_buffer);
                let place = format!("{name}: level {level} slice {slice}");
                let refused = level > 0 && device.core().has_bug(DriverBug::WordAtomicLevels);
                if refused {
                    let gap = lower_level(Some(0));
                    assert!(
                        matches!(&dispatched, Err(Error::Unsupported(got)) if *got == gap),
                        "{place}: {dispatched:?}"
                    );
                    println!("word texels: {place}: refused");
                } else {
                    dispatched.unwrap_or_else(|error| panic!("{place}: {error}"));
                    println!("word texels: {place}: ran");
                }
                for (at, of) in places {
                    let side = 16usize >> at;
                    let held = texels_of(&whole, at, of, bytes(at));
                    let held = held.as_chunks::<8>().0;
                    let mut want = vec![0; side * side];
                    if (at, of) == (level, slice) && !refused {
                        for (i, word) in grouped().into_iter().enumerate() {
                            want[i / 8 * side + i % 8] = word;
                        }
                    }
                    let held: Vec<_> = held.iter().map(|word| u64::from_le_bytes(*word)).collect();
                    assert_eq!(held, want, "{place}: level {at} slice {of} holds");
                }
            }
        });
    }

    /// The refusal of a view of a later level on a driver of `DriverBug::WordAtomicLevels`.
    fn lower_level(slot: Option<u32>) -> Gap {
        Gap::StorageElement {
            slot,
            pixel_format: PixelFormat::RG32Uint,
            case: StorageElementCase::LowerLevelWords,
            backing: TextureBacking::Texture,
        }
    }

    #[test]
    fn a_driver_that_leaves_the_level_out_is_refused_the_views_of_later_levels() {
        let library = library();
        each_device(|name, _, device| {
            let Some(bound) = updating(name, &device, &library, "wt_race") else {
                return;
            };
            let reached = (updating(name, &device, &library, "wt_held")).expect("the same feature");
            lock(&device.core().stands.driver_bugs).push(DriverBug::WordAtomicLevels);
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let whole = texture((name, &device), (PixelFormat::RG32Uint, updated()), 2, 1);
            let view = |level: u32, index| {
                let format = PixelFormat::RG32Uint;
                (whole.new_texture_view(
                    format,
                    TextureType::Type2D,
                    level..level + 1,
                    0..1,
                    Some(index),
                ))
                .unwrap_or_else(|error| panic!("{name}: the view: {error}"))
            };
            let (first, later) = (view(0, 2), view(1, 3));
            let mut buffers = Buffers::new(&device);
            let [held, out] = [32, 512].map(|bytes| buffers.of(&device, &vec![0; bytes]));
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_compute_pipeline_state(&bound))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let refused = race(&mut encoder, &later);
            let gap = lower_level(Some(0));
            assert!(
                matches!(&refused, Err(Error::Unsupported(got)) if *got == gap),
                "{name}: {refused:?}"
            );
            race(&mut encoder, &first).unwrap_or_else(|error| panic!("{name}: {error}"));
            let call = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            call(encoder.set_compute_pipeline_state(&reached));
            call(encoder.use_resource(
                Resource::Texture(&later),
                ResourceUsage::READ | ResourceUsage::WRITE,
            ));
            call(encoder.set_buffer(Some(&held), 0, 0));
            call(encoder.set_bytes(&SIDE.to_le_bytes(), 1));
            call(encoder.set_buffer(Some(&out), 0, 2));
            let refused = encoder.dispatch_threads([THREADS, 1, 1], [64, 1, 1]);
            let gap = lower_level(None);
            assert!(
                matches!(&refused, Err(Error::Unsupported(got)) if *got == gap),
                "{name}: {refused:?}"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(words(&whole), greatest(), "{name}");
        });
    }

    /// A device's description without `shaderImageInt64Atomics`.
    fn without_image_atomics() -> DeviceOptions {
        DeviceOptions {
            described: Some(|mut d: DeviceDescription| {
                d.features.remove(&VkFeature::ShaderImageInt64Atomics);
                d
            }),
            ..DeviceOptions::default()
        }
    }

    #[test]
    fn a_device_without_the_feature_refuses_a_texture_s_update_by_its_name() {
        let library = library();
        each_device_with(without_image_atomics, |name, _, device| {
            for entry in ["wt_race", "wt_race_slices", "wt_held"] {
                let made = updating(name, &device, &library, entry);
                assert!(made.is_none(), "{name}: {entry}");
            }
            let buffers = &device.translator().profile().enabled().features;
            if buffers.contains(&VkFeature::ShaderBufferInt64Atomics) {
                (state(&device, &library, "wt_line"))
                    .unwrap_or_else(|error| panic!("{name}: a texture buffer: {error}"));
            }
        });
    }
}

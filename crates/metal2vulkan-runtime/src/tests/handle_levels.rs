//! Levels of a storage texture an argument buffer holds, under a device cfg on every device of the
//! cfg's kind, through `shader_programs/handle_levels`' kernel `hl_flat`, which writes a number at each
//! texel of each level its grid names. The conformance suite's `handle_levels` family compares what
//! Metal defines of them; here is what it leaves undefined or has no answer for.
//!
//! - A level past the texture's last writes nothing, of it or of the texture beside it.
//! - A texture no encoder declared is written at its first level alone.
//! - A texture of one level at the index of a released one of three has none of that one's levels.
//! - A texture of one level, one no shader writes and one no encoder declared take no level elements.
//! - Textures of nine levels declared until no free run holds another's: the dispatch that may reach
//!   it is `Limit::LevelElements`, making a texture or a pipeline is not, nor is a dispatch of a
//!   kernel that reads those textures through a handle or writes a first level so, and once they are
//!   released the same encoder's kernel runs again.
//! - Texels a threadgroup writes and reads at a level the run finds, and updates between
//!   (`atomic_fetch_or`), through the owned fixture `forms/updated_texels`' `tu_or` (whose answers
//!   on Metal the conformance suite's `updated_texels` family compares): of a texture of three
//!   levels, and of a texture view of another's second and third levels.
//! - The instructions of an encoder that writes a level so, beside those of one that writes a first
//!   level (`crate::tests::budget`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::error::{Error, Limit};
    use crate::tests::budget::DriverBars;
    use crate::tests::command::on_device::{each_device, ran, within, Arena};
    use crate::tests::compute::on_device::words;
    use crate::tests::draw::on_device::{put, texels_of};
    use crate::tests::storage_element::on_device::{place_id, ARGUMENT_KERNELS};
    use crate::{
        Buffer, ComputeCommandEncoder, ComputePipelineDescriptor, ComputePipelineState, Device,
        DispatchType, FunctionDescriptor, IndexClass, Library, PixelFormat, Resource,
        ResourceUsage, StageSource, StorageMode, Texture, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble, llvm_assemble_text};

    const SIDE: u32 = 8;
    const HELD: u32 = 0x5a5a_5a5a;

    fn library() -> Library {
        let fixture = fixtures_dir().join("shader_programs/handle_levels.ll");
        Library::from_air(&llvm_assemble(&fixture)).expect("the library")
    }

    /// Two kernels that write and read the first level of an argument buffer's `texture2d<float>`.
    fn first_level_library() -> Library {
        Library::from_air(&llvm_assemble_text(ARGUMENT_KERNELS)).expect("the library")
    }

    fn state(name: &str, device: &Device, entry: &str) -> ComputePipelineState {
        state_of(name, device, &library(), entry)
    }

    fn state_of(
        name: &str,
        device: &Device,
        library: &Library,
        entry: &str,
    ) -> ComputePipelineState {
        let function = library.function(entry).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The number the fixture's `numbered` gives texel `(x, y)` of level `level`.
    fn numbered(x: u32, y: u32, level: u32) -> u32 {
        1 + x + (y << 6) + (level << 18)
    }

    /// An 8 by 8 texture of `levels` levels at `index`, every texel [`HELD`].
    fn filled(name: &str, device: &Device, levels: u32, index: u32) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::R32Uint, SIDE, SIDE);
        d.mipmap_level_count = levels;
        d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        d.storage_mode = StorageMode::Shared;
        let texture =
            (device.new_texture(&d, Some(index))).unwrap_or_else(|error| panic!("{name}: {error}"));
        for level in 0..levels {
            let texels = ((SIDE >> level) * (SIDE >> level)) as usize;
            put(&texture, level, 0, &HELD.to_le_bytes().repeat(texels));
        }
        texture
    }

    /// Asserts that each level of `texture` below `written` holds its numbers and each past it
    /// [`HELD`].
    fn holds(what: &str, texture: &Texture, levels: u32, written: u32) {
        for level in 0..levels {
            let side = SIDE >> level;
            let bytes = texels_of(texture, level, 0, (4 * side * side) as usize);
            let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            let want: Vec<u32> = (0..side * side)
                .map(|i| match level < written {
                    true => numbered(i % side, i / side, level),
                    false => HELD,
                })
                .collect();
            assert_eq!(words, want, "{what}: level {level}");
        }
    }

    const WIDTH: u32 = 16;
    const TEXELS: u32 = 32;

    /// What `tu_or` stores for each of its 32 threads, in threadgroups of 16: the word another
    /// thread of its group wrote to its own texel, and its own texel's after the group's updates of
    /// its first five.
    fn updated() -> Vec<u32> {
        let begun = |i: u32| i.wrapping_mul(40_503).wrapping_add(17) << 16;
        let words = |i: u32| {
            let (group, lane) = (i / 16 * 16, i % 16);
            let updates = (0..16).filter(|by| by % 5 == lane);
            let now = updates.fold(begun(i), |now, by| now | 1 << ((group + by) / 5 % 16));
            [begun(group + (lane + 8) % 16), now]
        };
        (0..TEXELS).flat_map(words).collect()
    }

    #[test]
    fn every_device_reads_at_a_level_what_a_threadgroup_updated_through_a_handle() {
        let fixture = fixtures_dir().join("forms/updated_texels.ll");
        let library = Library::from_air(&llvm_assemble(&fixture)).expect("the library");
        each_device(|name, _, device| {
            let state = state_of(name, &device, &library, "tu_or");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let format = PixelFormat::R32Uint;
            let made = |scale: u32, levels: u32, index| {
                let [width, height] = [WIDTH, TEXELS / WIDTH].map(|side| side * scale);
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, height);
                d.mipmap_level_count = levels;
                d.usage = TextureUsage::SHADER_READ
                    | TextureUsage::SHADER_WRITE
                    | TextureUsage::SHADER_ATOMIC;
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let (own, parent) = (made(1, 3, 1), made(2, 3, 2));
            let view = (parent.new_texture_view(format, TextureType::Type2D, 1..3, 0..1, Some(3)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(1).expect("a queue");
            let mut arena = Arena::new(&device);
            for (what, texture) in [("three levels", &own), ("a view of two levels", &view)] {
                let (held, out) = (arena.buffer(), arena.buffer());
                place_id(&held, texture);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                let encoded = (encoder.set_compute_pipeline_state(&state))
                    .and_then(|()| encoder.use_resource(Resource::Texture(texture), usage))
                    .and_then(|()| encoder.set_buffer(Some(&held), 0, 0))
                    .and_then(|()| encoder.set_buffer(Some(&out), 0, 1))
                    .and_then(|()| encoder.set_bytes(&0u32.to_le_bytes(), 2))
                    .and_then(|()| encoder.dispatch_threads([TEXELS, 1, 1], [16, 1, 1]));
                encoded.unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
                let want = updated();
                assert_eq!(words(&out)[..want.len()], want, "{name}: {what}");
            }
        });
    }

    /// Dispatches the kernel over nine levels of the texture `held` names.
    fn dispatch(encoder: &mut ComputeCommandEncoder, held: &Buffer) -> Result<(), Error> {
        let grid = [SIDE, SIDE, 1, 9].map(u32::to_le_bytes).concat();
        encoder.set_buffer(Some(held), 0, 0)?;
        encoder.set_bytes(&grid, 1)?;
        encoder.dispatch_threads([SIDE, SIDE, 9], [1, 1, 1])
    }

    #[test]
    fn a_level_a_handle_s_texture_lacks_is_written_nowhere() {
        each_device(|name, _, device| {
            let state = state(name, &device, "hl_flat");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(1).expect("a queue");
            let mut arena = Arena::new(&device);
            let held = arena.buffer();
            let run = |texture: &Texture, declared: &[&Texture]| {
                place_id(&held, texture);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (encoder.set_compute_pipeline_state(&state))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                for texture in declared {
                    (encoder.use_resource(Resource::Texture(texture), ResourceUsage::WRITE))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                }
                dispatch(&mut encoder, &held).unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
            };
            let (three, beside) = (filled(name, &device, 3, 1), filled(name, &device, 3, 2));
            run(&three, &[&beside, &three]);
            holds(&format!("{name}: three levels"), &three, 3, 3);
            holds(&format!("{name}: the texture beside"), &beside, 3, 0);
            let alone = filled(name, &device, 3, 3);
            run(&alone, &[]);
            holds(&format!("{name}: declared nowhere"), &alone, 3, 1);
            let runs = || device.counters().gauges().level_elements;
            drop(three);
            within("the released texture's run", || runs() == 1);
            let one = filled(name, &device, 1, 1);
            run(&one, &[&one]);
            holds(&format!("{name}: one level at its index"), &one, 1, 1);
            holds(&format!("{name}: beside, again"), &beside, 3, 0);
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::R32Uint, 8, 8);
            d.mipmap_level_count = 4;
            d.usage = TextureUsage::SHADER_READ;
            let seen =
                (device.new_texture(&d, Some(4))).unwrap_or_else(|error| panic!("{name}: {error}"));
            run(&beside, &[&beside, &seen, &one]);
            holds(&format!("{name}: beside, declared"), &beside, 3, 3);
            assert_eq!(runs(), 1, "{name}: the run beside alone");
        });
    }

    #[test]
    fn a_handle_s_texture_with_no_free_run_is_refused_where_it_may_be_reached() {
        each_device(|name, _, device| {
            let state = state(name, &device, "hl_flat");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 5000))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(1).expect("a queue");
            let mut arena = Arena::new(&device);
            let held = arena.buffer();
            let runs = || device.counters().gauges().level_elements;
            let written = filled(name, &device, 3, 1);
            place_id(&held, &written);
            let encoded = |textures: &mut Vec<Texture>, most: usize| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (encoder.set_compute_pipeline_state(&state))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (encoder.use_resource(Resource::Texture(&written), ResourceUsage::WRITE))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut last = dispatch(&mut encoder, &held);
                while last.is_ok() && textures.len() < most {
                    let mut d =
                        TextureDescriptor::new(TextureType::Type2D, PixelFormat::R32Uint, 256, 1);
                    d.mipmap_level_count = 9;
                    d.usage = TextureUsage::SHADER_WRITE;
                    d.storage_mode = StorageMode::Private;
                    for _ in 0..512 {
                        let index = 2 + textures.len() as u32;
                        let texture = (device.new_texture(&d, Some(index)))
                            .unwrap_or_else(|error| panic!("{name}: texture {index}: {error}"));
                        (encoder.use_resource(Resource::Texture(&texture), ResourceUsage::WRITE))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                        textures.push(texture);
                    }
                    last = dispatch(&mut encoder, &held);
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                last
            };
            let mut textures = Vec::new();
            let refused = encoded(&mut textures, 4608);
            let max = 65_536;
            assert!(
                matches!(&refused, Err(Error::Limit(limit)) if *limit == Limit::LevelElements { max }),
                "{name}: {refused:?} of {} textures",
                textures.len()
            );
            assert_eq!(textures.len(), 4096, "{name}");
            // Every run of 16 elements but the one cut for three levels.
            assert_eq!(runs(), 4096, "{name}");
            self::state(name, &device, "hl_box");
            // Of the same textures, declared as they are: a kernel that reads one through its handle
            // and one that writes a first level, by an encoder that also makes the refused dispatch.
            let first = first_level_library();
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
            d.mipmap_level_count = 4;
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Shared;
            let index = 2 + textures.len() as u32;
            let colours = (device.new_texture(&d, Some(index)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (names, out) = (arena.buffer(), arena.buffer());
            place_id(&names, &colours);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for texture in textures.iter().chain([&colours, &written]) {
                let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                (encoder.use_resource(Resource::Texture(texture), usage))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            for entry in ["argument_write", "argument_read"] {
                let state = state_of(name, &device, &first, entry);
                let ran = (encoder.set_compute_pipeline_state(&state))
                    .and_then(|()| encoder.set_buffer(Some(&names), 0, 0))
                    .and_then(|()| encoder.set_buffer(Some(&out), 0, 1))
                    .and_then(|()| encoder.dispatch_threads([1, 1, 1], [1, 1, 1]));
                assert!(ran.is_ok(), "{name}: {entry}: {ran:?}");
            }
            (encoder.set_compute_pipeline_state(&state))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let again = dispatch(&mut encoder, &names);
            assert!(
                matches!(&again, Err(Error::Limit(Limit::LevelElements { .. }))),
                "{name}: {again:?}"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(words(&out)[0], 1.0f32.to_bits(), "{name}: read back");
            assert_eq!(runs(), 4096, "{name}: neither takes a run");
            holds(&format!("{name}: before"), &written, 3, 3);
            textures.clear();
            within("the runs' return", || runs() == 1);
            let last = encoded(&mut textures, 0);
            assert!(last.is_ok(), "{name}: once released: {last:?}");
        });
    }

    /// The most user-space instructions a compute encoder of one dispatch that writes a level of an
    /// argument buffer's texture may retire on the encoding thread, open to end, on a device that
    /// reaches a kernel's buffers at their addresses, as [`crate::tests::compute`]'s bars: lavapipe's
    /// 5 744 in the lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4), plus a tenth,
    /// rounded up. The cards measured each bind a kernel's buffers, the form
    /// [`BOUND_LEVEL_ENCODER_INSTRUCTIONS`] holds.
    const ADDRESS_LEVEL_ENCODER_INSTRUCTIONS: u64 = 6_319;

    /// The same of a kernel that writes the first level by the same calls, one that may reach a
    /// `float` texture through its handle: lavapipe's 5 357 there, plus a fiftieth, rounded up, so
    /// that a look at the contents such a state holds, made as each dispatch decides what runs,
    /// shows where nothing that asks one lives.
    const ADDRESS_FIRST_LEVEL_ENCODER_INSTRUCTIONS: u64 = 5_465;

    /// The same on a device that binds a kernel's buffers (`DeviceProfile::binds_kernel_buffers`), a
    /// bar for each driver, as the driver's own calls are most of the count on some: the count
    /// measured there, plus a tenth, rounded up. Measured: the Radeon RX 550's 8 942 and the RX 7900
    /// XTX's 8 820 (RADV on Mesa 26.3.2); the RTX 5080 Laptop's 14 832 (NVIDIA 615.71.09), over the
    /// RTX 2080's 12 825 (620.85.02). ANV's is not counted yet, and the RTX 2080's stands there.
    const BOUND_LEVEL_ENCODER_INSTRUCTIONS: DriverBars = DriverBars {
        radv: 9_837,
        anv: 14_108,
        nvidia: 16_316,
    };

    /// The user-space instructions of an encoder that declares a texture of nine levels, sets a
    /// state, an argument buffer that holds it and 16 bytes, dispatches once and ends, 128 of them
    /// in one command buffer after one uncounted: where the kernel writes at a level the run finds,
    /// at most [`ADDRESS_LEVEL_ENCODER_INSTRUCTIONS`] on a device that reaches a kernel's buffers at
    /// their addresses and [`BOUND_LEVEL_ENCODER_INSTRUCTIONS`] on one that binds them, and where it
    /// writes the first level by the same calls, at most [`ADDRESS_FIRST_LEVEL_ENCODER_INSTRUCTIONS`] in
    /// the first form. Each count is the least of four such command buffers'. Printed, and held, in an
    /// optimised build where the kernel offers the counter (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_writes_a_handle_s_level_within_the_instruction_budget() {
        const ENCODERS: u64 = 128;
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut arena = Arena::new(&device);
            let rows = [
                (library(), "hl_flat", PixelFormat::R32Uint, 1),
                (
                    first_level_library(),
                    "argument_write",
                    PixelFormat::RGBA8Unorm,
                    2,
                ),
            ];
            let counts = rows.map(|(library, entry, format, index)| {
                let state = state_of(name, &device, &library, entry);
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, 256, 256);
                d.mipmap_level_count = 9;
                d.usage = TextureUsage::SHADER_WRITE;
                let texture = (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let held = arena.buffer();
                place_id(&held, &texture);
                let mut least = u64::MAX;
                for _ in 0..4 {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let encode = || {
                        let mut encoder = (command_buffer
                            .compute_command_encoder(DispatchType::Serial))
                        .expect("an encoder");
                        (encoder.use_resource(Resource::Texture(&texture), ResourceUsage::WRITE))
                            .expect("a declaration");
                        encoder.set_compute_pipeline_state(&state).expect("a state");
                        dispatch(&mut encoder, &held)
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                        encoder.end_encoding();
                    };
                    encode();
                    let ((), counted) = (counter.measure(|| (0..ENCODERS).for_each(|_| encode())))
                        .expect("a count");
                    ran(name, &command_buffer);
                    least = least.min(counted / ENCODERS);
                }
                least
            });
            let binds = device.translator().profile().binds_kernel_buffers();
            let (form, bar) = if binds {
                ("bound", BOUND_LEVEL_ENCODER_INSTRUCTIONS.of(&device))
            } else {
                ("address", ADDRESS_LEVEL_ENCODER_INSTRUCTIONS)
            };
            println!(
                "{name}: user-space instructions an encoder of one dispatch, open to end, that \
                 writes an argument buffer's texture: {} at a level the run finds in the {form} \
                 form (the bar {bar}), {} at its first{}",
                counts[0],
                counts[1],
                match binds {
                    true => String::new(),
                    false => format!(" (the bar {ADDRESS_FIRST_LEVEL_ENCODER_INSTRUCTIONS})"),
                }
            );
            crate::tests::budget::measured(name);
            assert!(
                counts[0] <= bar,
                "{name}: {} instructions, over the {form} form's {bar}",
                counts[0]
            );
            assert!(
                binds || counts[1] <= ADDRESS_FIRST_LEVEL_ENCODER_INSTRUCTIONS,
                "{name}: {} instructions at the first level, over \
                 {ADDRESS_FIRST_LEVEL_ENCODER_INSTRUCTIONS}",
                counts[1]
            );
        });
    }
}

//! The device's pools of sets of set 0 (`crate::bound`), under a device cfg on every device of the
//! cfg's kind, through the owned kernel `scale_and_offset` (`examples/runtime_examples.ll`):
//! `output[i] = input[i] * scale + i`, its three buffers bound. Each dispatch binds another output
//! than the one before and one of three scales in turn, so its descriptors begin no set written
//! before and it writes a set of its own (`Metrics::buffer_sets_written`).
//!
//! On a device whose translator binds a kernel's buffers (`DeviceProfile::binds_kernel_buffers`),
//! command buffers share the device's pools:
//!
//! - 200 command buffers of one dispatch each, held at once, take one set each from one pool;
//! - past capacity: one command buffer of `(MOST_FREE + 2) * POOL_SETS` dispatches holds that many
//!   pools; once it retires, the device keeps `MOST_FREE` free besides the one it hands out from
//!   and destroys the one past them; a command buffer of `(MOST_FREE + 1) * POOL_SETS` then takes
//!   those and makes none; in use, one free for a second goes as each later command buffer retires;
//!   quiet, the device keeps `FREE_POOLS` free; and none is left once the device drops;
//! - two threads encoding a command buffer each at once take runs from the same pools, under the
//!   validation layer, whose thread-safety checks report two threads at one pool or one set;
//! - a loop of 200 command buffers, each retired before the next, keeps the pools alive flat
//!   between iterations 100 and 200, and none is left once the device drops.
//!
//! A kernel of each size of set 0 runs after one of every other
//! (`every_device_binds_its_sets_again_for_a_kernel_of_another_size`).
//!
//! Each command buffer's outputs are checked. A device that keeps its kernels' buffers at their
//! addresses writes no set and holds no pool.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::bound::{Size, FREE_POOLS, MOST_FREE, RUN_SETS};
    use crate::memory::QUIET_NANOS;
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{each_device, within, Arena};
    use crate::tests::compute::on_device::slots_kernel;
    use crate::tests::draw::on_device::examples;
    use crate::tests::draw::on_device::{pass, put};
    use crate::tests::real_size::on_device::kernel;
    use crate::{
        BlitOption, Buffer, BufferLayout, CommandBuffer, CommandQueue, ComputeCommandEncoder,
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, FunctionDescriptor,
        IndexClass, Library, MemoryClass, PixelFormat, StageSource, StorageMode, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;
    use std::sync::Barrier;
    use std::thread;

    /// The sets of a pool of the kernel's size, three buffers'.
    const POOL_SETS: u32 = Size::of(3).sets();
    /// Floats in each 256-byte buffer: the threads of a dispatch.
    const FLOATS: usize = 64;

    fn write(buffer: &Buffer, value: impl Fn(usize) -> f32) {
        let contents = buffer.contents().expect("a Shared buffer").cast::<f32>();
        for index in 0..FLOATS {
            // SAFETY: the buffer is alive, 256 bytes long, and no GPU work uses it.
            unsafe { contents.as_ptr().add(index).write_volatile(value(index)) };
        }
    }

    fn read(buffer: &Buffer) -> Vec<f32> {
        let contents = buffer.contents().expect("a Shared buffer").cast::<f32>();
        // SAFETY: the buffer is alive and 256 bytes long, and its work completed.
        (0..FLOATS)
            .map(|index| unsafe { contents.as_ptr().add(index).read_volatile() })
            .collect()
    }

    /// One encoder's buffers: the input, two outputs and three scales, each scale's word its own.
    struct Work {
        input: Buffer,
        outputs: [Buffer; 2],
        scales: [(Buffer, f32); 3],
    }

    impl Work {
        fn new(arena: &mut Arena, scales: [f32; 3]) -> Work {
            let input = arena.buffer();
            write(&input, |index| index as f32 * 0.5);
            let outputs = [arena.buffer(), arena.buffer()];
            let scales = scales.map(|scale| {
                let buffer = arena.buffer();
                write(&buffer, |_| scale);
                (buffer, scale)
            });
            Work {
                input,
                outputs,
                scales,
            }
        }

        /// A command buffer of `queue` with `dispatches` dispatches, the `k`th into output `k % 2`
        /// at scale `k % 3`, each output first cleared.
        fn encode(
            &self,
            name: &str,
            queue: &CommandQueue,
            state: &ComputePipelineState,
            dispatches: usize,
        ) -> CommandBuffer {
            for output in &self.outputs {
                write(output, |_| -1.0);
            }
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(state).expect("a state");
            encoder
                .set_buffer(Some(&self.input), 0, 0)
                .expect("the input");
            for k in 0..dispatches {
                encoder
                    .set_buffer(Some(&self.outputs[k % 2]), 0, 1)
                    .expect("an output");
                encoder
                    .set_buffer(Some(&self.scales[k % 3].0), 0, 2)
                    .expect("a scale");
                encoder
                    .dispatch_threads([FLOATS as u32, 1, 1], [FLOATS as u32, 1, 1])
                    .unwrap_or_else(|error| panic!("{name}: dispatch {k}: {error}"));
            }
            encoder.end_encoding();
            // The sets it wrote are among the device's metrics from here on.
            command_buffer.metrics_for_test();
            command_buffer
        }

        /// Each output as the last of `dispatches` that wrote it left it.
        fn check(&self, what: &str, dispatches: usize) {
            for (output, buffer) in self.outputs.iter().enumerate() {
                let last = (0..dispatches).rev().find(|k| k % 2 == output);
                let want: Vec<f32> = (0..FLOATS)
                    .map(|index| match last {
                        Some(k) => index as f32 * 0.5 * self.scales[k % 3].1 + index as f32,
                        None => -1.0,
                    })
                    .collect();
                assert_eq!(read(buffer), want, "{what}: output {output}");
            }
        }
    }

    fn state(name: &str, device: &Device) -> ComputePipelineState {
        let library = examples();
        kernel(name, device, &library, "scale_and_offset")
    }

    #[test]
    fn every_device_shares_its_set_pools_and_keeps_those_in_use_and_sixteen_once_quiet() {
        each_device(|name, _, device| {
            let state = state(name, &device);
            let bound = device.translator().profile().binds_kernel_buffers();
            let counters = device.counters();
            let pools = || counters.gauges().buffer_set_pools;
            let written = || counters.metrics().buffer_sets_written;
            let queue = device.new_command_queue(256).expect("a queue");
            let mut arena = Arena::new(&device);
            let work = Work::new(&mut arena, [2.0, 3.0, 5.0]);
            let full = POOL_SETS as usize;
            let clock = device.core().pool.hold_idle_clock();
            // Held at once, one set each.
            let start = written();
            let held: Vec<_> = (0..200)
                .map(|_| work.encode(name, &queue, &state, 1))
                .collect();
            let (sets, made) = (written() - start, pools());
            assert_eq!(
                (sets, made),
                if bound { (200, 1) } else { (0, 0) },
                "{name}: 200 command buffers of one dispatch: sets written and pools"
            );
            drop(held);
            assert_eq!(pools(), made, "{name}: the pool kept as they drop");
            // Past capacity: one command buffer holds MOST_FREE + 2 pools.
            let past = (MOST_FREE + 2) * full;
            let start = written();
            let command_buffer = work.encode(name, &queue, &state, past);
            let held = pools();
            assert_eq!(
                (written() - start, held),
                if bound {
                    (past as u64, MOST_FREE as u64 + 2)
                } else {
                    (0, 0)
                },
                "{name}: {past} dispatches in one command buffer: sets written and pools"
            );
            ran(name, &command_buffer);
            drop(command_buffer);
            let kept = if bound { MOST_FREE as u64 + 1 } else { 0 };
            within("the pools' return", || pools() == kept);
            work.check(&format!("{name}: {past} dispatches"), past);
            // The kept pools serve a command buffer as many sets long, which makes none.
            let again = (MOST_FREE + 1) * full;
            let command_buffer = work.encode(name, &queue, &state, again);
            assert_eq!(
                pools(),
                kept,
                "{name}: {again} dispatches from the kept pools"
            );
            ran(name, &command_buffer);
            drop(command_buffer);
            within("the pools' second return", || pools() == kept);
            work.check(&format!("{name}: {again} dispatches"), again);
            // In use: each command buffer that retires a second and more later takes one with it.
            let mut left = kept;
            for (after, goes) in [(QUIET_NANOS / 2, 0), (QUIET_NANOS / 2, 1), (0, 1)] {
                clock.advance(after);
                ran(name, &work.encode(name, &queue, &state, 1));
                left -= if bound { goes } else { 0 };
                within("a pool's age", || pools() == left);
            }
            clock.advance(QUIET_NANOS);
            let quiet = if bound { FREE_POOLS as u64 + 1 } else { 0 };
            assert_eq!(pools(), quiet, "{name}: the pools of a quiet device");
            drop(clock);
            drop((state, work, arena, queue, device));
            assert_eq!(pools(), 0, "{name}: the pools at the device's drop");
            println!(
                "{name}: 200 command buffers of a set each from {made} pool(s); {past} sets in one \
                 held {held} pools, {kept} kept as it retired, and {again} more made none; {left} \
                 a second later in use, {quiet} quiet, 0 at drop"
            );
        });
    }

    #[test]
    fn every_device_takes_sets_from_two_threads_at_once() {
        each_device(|name, _, device| {
            let state = state(name, &device);
            let bound = device.translator().profile().binds_kernel_buffers();
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let works = [
                Work::new(&mut arena, [2.0, 3.0, 5.0]),
                Work::new(&mut arena, [7.0, 11.0, 13.0]),
            ];
            let queues = [
                device.new_command_queue(4).expect("a queue"),
                device.new_command_queue(4).expect("a queue"),
            ];
            const DISPATCHES: usize = 600;
            let start = counters.metrics().buffer_sets_written;
            let together = Barrier::new(2);
            let command_buffers: Vec<CommandBuffer> = thread::scope(|scope| {
                let encoding: Vec<_> = (works.iter().zip(&queues))
                    .map(|(work, queue)| {
                        let (state, together) = (&state, &together);
                        scope.spawn(move || {
                            together.wait();
                            work.encode(name, queue, state, DISPATCHES)
                        })
                    })
                    .collect();
                (encoding.into_iter())
                    .map(|thread| thread.join().expect("an encoding thread"))
                    .collect()
            });
            let sets = counters.metrics().buffer_sets_written - start;
            let pools = counters.gauges().buffer_set_pools;
            // Each holds at most RUN_SETS - 1 sets unused.
            let most = (2 * (DISPATCHES + RUN_SETS as usize - 1)).div_ceil(POOL_SETS as usize);
            match bound {
                true => {
                    assert_eq!(sets, 2 * DISPATCHES as u64, "{name}: the sets written");
                    assert!(
                        (1..=most as u64).contains(&pools),
                        "{name}: {pools} pools for {sets} sets, past {most}"
                    );
                }
                false => assert_eq!((sets, pools), (0, 0), "{name}: sets and pools"),
            }
            for (at, command_buffer) in command_buffers.iter().enumerate() {
                ran(&format!("{name}: thread {at}"), command_buffer);
            }
            for (at, work) in works.iter().enumerate() {
                work.check(&format!("{name}: thread {at}"), DISPATCHES);
            }
            println!(
                "{name}: two threads encoding {DISPATCHES} dispatches each at once wrote {sets} \
                 sets from {pools} pool(s)"
            );
        });
    }

    /// A loop that encodes, retires and encodes again: 200 iterations, each one command buffer of
    /// half a pool's sets and one more, retired before the next, so the pool the device hands out
    /// from runs out every other iteration and a pool's sets come back while another serves. The
    /// pools alive read the same after iterations 100 and 200, and none once the device is gone.
    #[test]
    fn every_device_s_set_pools_hold_flat_across_an_encode_and_retire_loop() {
        each_device(|name, _, device| {
            let state = state(name, &device);
            let bound = device.translator().profile().binds_kernel_buffers();
            let counters = device.counters();
            let pools = || counters.gauges().buffer_set_pools;
            let queue = device.new_command_queue(4).expect("a queue");
            let mut arena = Arena::new(&device);
            let work = Work::new(&mut arena, [2.0, 3.0, 5.0]);
            let dispatches = POOL_SETS as usize / 2 + 1;
            let mut read = Vec::new();
            for iteration in 1..=200 {
                let command_buffer = work.encode(name, &queue, &state, dispatches);
                ran(name, &command_buffer);
                drop(command_buffer);
                within("the command buffer's retirement", || {
                    counters.gauges().command_buffers == 0
                });
                if iteration % 100 == 0 {
                    read.push(pools());
                }
            }
            work.check(
                &format!("{name}: the loop's last command buffer"),
                dispatches,
            );
            println!(
                "set_pools_loop: {name}: pools alive after iterations 100 and 200 of {dispatches} \
                 dispatches each: {read:?}"
            );
            match bound {
                true => {
                    assert_eq!(
                        read[0], read[1],
                        "{name}: the pools at iterations 100 and 200"
                    );
                    assert!(
                        (1..=FREE_POOLS as u64 + 1).contains(&read[1]),
                        "{name}: {} pools alive, past the {} kept",
                        read[1],
                        FREE_POOLS + 1
                    );
                }
                false => assert_eq!(read, [0, 0], "{name}: pools"),
            }
            drop((state, work, arena, queue, device));
            assert_eq!(pools(), 0, "{name}: the pools at the device's drop");
        });
    }

    /// The threads of a dispatch of the kernels below, each a word of every buffer.
    const THREADS: usize = 16;

    /// A kernel's set 0 is of the least of four sizes that holds its buffers, and the sets above it
    /// serve the pipelines of one size alone: a dispatch after one of another size binds the
    /// device's texture arrays and the second planes' again where it reads them. Kernels of 2, 6, 12
    /// and 20 buffers that read a texture, the same reading one held in two planes, and kernels of
    /// as many that read none, run after one another in
    /// every order in one encoder, each into a buffer of its own; then each runs again behind a
    /// render pass, and once more behind a copy the runtime's own kernel makes, whose layout has
    /// the whole set 0: that last one binds its set again and writes none. Every dispatch leaves
    /// what it leaves alone in a command buffer.
    #[test]
    fn every_device_binds_its_sets_again_for_a_kernel_of_another_size() {
        const BUFFERS: [usize; 4] = [2, 6, 12, 20];
        let sizes = BUFFERS.map(|n| Size::of(n).at());
        assert_eq!(sizes, [0, 1, 2, 3], "a kernel of each size");
        // Of each size a kernel that reads no texture and one that reads one.
        let libraries = BUFFERS.map(|buffers| {
            [0, 1].map(|textures| {
                Library::from_air(&llvm_assemble_text(&slots_kernel(textures, buffers)))
                    .expect("the library")
            })
        });
        each_device(|name, _, device| {
            let ok = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"));
            };
            let state = |library: &Library| {
                let function = library.function("slots").expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let states = libraries.each_ref().map(|of| of.each_ref().map(state));
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 4)).expect("a grant");
            let texture = |format, samples, usage, index| {
                let shape = match samples {
                    1 => TextureType::Type2D,
                    _ => TextureType::Type2DMultisample,
                };
                let mut d = TextureDescriptor::new(shape, format, 4, 4);
                (d.sample_count, d.usage) = (samples, usage);
                d.storage_mode = match samples {
                    1 => StorageMode::Shared,
                    _ => StorageMode::Private,
                };
                (device.new_texture(&d, Some(index))).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let read = TextureUsage::SHADER_READ;
            let textures = [
                texture(PixelFormat::RGBA8Unorm, 1, read, 1),
                texture(PixelFormat::RGB10A82PXR10, 1, read, 2),
            ];
            put(&textures[0], 0, 0, &[0x40; 64]);
            put(&textures[1], 0, 0, &[0x95; 64]);
            let both = TextureUsage::RENDER_TARGET | read;
            let color = texture(PixelFormat::RGBA8Unorm, 1, both, 3);
            let samples = texture(PixelFormat::Stencil8, 4, both, 4);
            // Each kernel's buffers, and the texture it reads.
            let kinds: Vec<(usize, Option<usize>)> = (0..BUFFERS.len())
                .flat_map(|kernel| [None, Some(0), Some(1)].map(|texture| (kernel, texture)))
                .collect();
            let count = 20 + kinds.len() * (2 * kinds.len() + 4);
            let block = (device.take_block(MemoryClass::Shared, 256 * count as u64))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = (0..count).map(|at| {
                let buffer =
                    (device.new_buffer(block.id, 256 * at as u64, 256, Some(0))).expect("a buffer");
                let contents = buffer.contents().expect("a Shared buffer").cast::<u32>();
                for word in 0..THREADS {
                    // SAFETY: the buffer is alive, 256 bytes long, and no work uses it.
                    unsafe { contents.as_ptr().add(word).write((at * 1000 + word) as u32) };
                }
                buffer
            });
            let inputs: Vec<Buffer> = buffers.by_ref().take(20).collect();
            let outputs: Vec<Buffer> = buffers.collect();
            let mut outputs = outputs.iter();
            let words = |buffer: &Buffer| -> Vec<u32> {
                let contents = buffer.contents().expect("a Shared buffer").cast::<u32>();
                // SAFETY: the buffer is alive, 256 bytes long, and its work completed.
                (0..THREADS)
                    .map(|at| unsafe { contents.as_ptr().add(at).read_volatile() })
                    .collect()
            };
            let bind = |encoder: &mut ComputeCommandEncoder,
                        (kernel, texture): (usize, Option<usize>),
                        into: &Buffer| {
                ok(encoder
                    .set_compute_pipeline_state(&states[kernel][usize::from(texture.is_some())]));
                ok(encoder.set_texture(texture.map(|texture| &textures[texture]), 0));
                let last = BUFFERS[kernel] - 1;
                for (slot, input) in inputs[..last].iter().enumerate() {
                    ok(encoder.set_buffer(Some(input), 0, slot as u32));
                }
                ok(encoder.set_buffer(Some(into), 0, last as u32));
            };
            let run = |encoder: &mut ComputeCommandEncoder| {
                ok(encoder.dispatch_threadgroups([1, 1, 1], [THREADS as u32, 1, 1]));
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let mut next = || outputs.next().expect("an output for each dispatch");
            // What each leaves alone.
            let alone: Vec<Vec<u32>> = (kinds.iter())
                .map(|&kind| {
                    let into = next();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder =
                        (command_buffer.compute_command_encoder(DispatchType::Serial)).unwrap();
                    bind(&mut encoder, kind, into);
                    run(&mut encoder);
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    words(into)
                })
                .collect();
            for (at, left) in alone.iter().enumerate() {
                assert!(!alone[..at].contains(left), "{name}: kind {at} is its own");
            }
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).unwrap();
            let mut left = Vec::new();
            for first in 0..kinds.len() {
                for second in 0..kinds.len() {
                    for kind in [first, second] {
                        let into = next();
                        bind(&mut encoder, kinds[kind], into);
                        run(&mut encoder);
                        left.push((kind, into, "after another"));
                    }
                }
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let copied = next();
            let bound = device.translator().profile().binds_kernel_buffers();
            for (kind, &of) in kinds.iter().enumerate() {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let (one, two) = (next(), next());
                let encoder = || {
                    (command_buffer.compute_command_encoder(DispatchType::Serial))
                        .expect("an encoder")
                };
                let mut first = encoder();
                bind(&mut first, of, one);
                run(&mut first);
                first.end_encoding();
                (command_buffer.render_command_encoder(&pass(&color, None)))
                    .expect("a render encoder")
                    .end_encoding();
                let mut second = encoder();
                bind(&mut second, of, two);
                run(&mut second);
                second.end_encoding();
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                ok(blit.copy_from_texture_to_buffer_with_options(
                    &samples,
                    TexturePlace::default(),
                    [4, 4, 1],
                    copied,
                    BufferLayout {
                        offset: 0,
                        bytes_per_row: 16,
                        bytes_per_image: 64,
                    },
                    BlitOption::StencilFromDepthStencil,
                ));
                blit.end_encoding();
                let before = device.counters().metrics();
                let mut third = encoder();
                bind(&mut third, of, two);
                run(&mut third);
                third.end_encoding();
                command_buffer.metrics_for_test();
                let after = device.counters().metrics();
                assert_eq!(
                    after.buffer_sets_held - before.buffer_sets_held,
                    u64::from(bound),
                    "{name}: kind {kind}: the set held behind the runtime's own kernel"
                );
                ran(name, &command_buffer);
                left.push((kind, one, "ahead of a pass"));
                left.push((kind, two, "behind a pass and a copy"));
            }
            for (kind, into, what) in left {
                assert_eq!(words(into), alone[kind], "{name}: kind {kind}, {what}");
            }
            println!(
                "{name}: kernels of {BUFFERS:?} buffers in every order, sets of them: {bound}"
            );
        });
    }

    /// Kernels of 2, 6, 12 and 20 buffers over the same buffers, bound once: each, one of another
    /// size, and the first again with nothing changed but the state, so each of the three binds a set
    /// of its own size, and the buffers hold what the three leave in turn.
    #[test]
    fn every_device_binds_the_same_buffers_for_a_kernel_of_another_size() {
        const BUFFERS: [usize; 4] = [2, 6, 12, 20];
        let libraries = BUFFERS.map(|buffers| {
            Library::from_air(&llvm_assemble_text(&slots_kernel(0, buffers))).expect("the library")
        });
        each_device(|name, _, device| {
            let states = libraries.each_ref().map(|library| {
                let function = library.function("slots").expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            let block = (device.take_block(MemoryClass::Shared, 20 * 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffers: Vec<Buffer> = (0..20)
                .map(|at| (device.new_buffer(block.id, 256 * at, 256, Some(0))).expect("a buffer"))
                .collect();
            let contents = |buffer: &Buffer| {
                buffer
                    .contents()
                    .expect("a Shared buffer")
                    .cast::<[u32; THREADS]>()
                    .as_ptr()
            };
            let queue = device.new_command_queue(1).expect("a queue");
            let mut wrong = Vec::new();
            let kernels = 0..BUFFERS.len();
            let pairs = (kernels.clone())
                .flat_map(|first| kernels.clone().map(move |second| [first, second]))
                .filter(|[first, second]| first != second);
            for [first, second] in pairs {
                let mut want: Vec<[u32; THREADS]> = (0..20)
                    .map(|at| std::array::from_fn(|word| (1000 * at + word) as u32))
                    .collect();
                for (buffer, words) in buffers.iter().zip(&want) {
                    // SAFETY: the buffer is alive, 256 bytes long, and no work uses it.
                    unsafe { contents(buffer).write_volatile(*words) };
                }
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                let mut encode = || {
                    for (slot, buffer) in buffers.iter().enumerate() {
                        encoder.set_buffer(Some(buffer), 0, slot as u32)?;
                    }
                    for kernel in [first, second, first] {
                        encoder.set_compute_pipeline_state(&states[kernel])?;
                        encoder.dispatch_threadgroups([1, 1, 1], [THREADS as u32, 1, 1])?;
                    }
                    Ok(())
                };
                encode().unwrap_or_else(|error: crate::Error| panic!("{name}: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
                for kernel in [first, second, first] {
                    let last = BUFFERS[kernel] - 1;
                    want[last] = std::array::from_fn(|word| {
                        (want[..last].iter()).fold(0, |sum: u32, of| sum.wrapping_add(of[word]))
                    });
                }
                // SAFETY: as above, and the work completed.
                let left = buffers
                    .iter()
                    .map(|b| unsafe { contents(b).read_volatile() });
                if left.collect::<Vec<_>>() != want {
                    wrong.push([BUFFERS[first], BUFFERS[second]]);
                }
            }
            assert_eq!(wrong, [[0; 2]; 0], "{name}: the kernels in turn");
        });
    }
}

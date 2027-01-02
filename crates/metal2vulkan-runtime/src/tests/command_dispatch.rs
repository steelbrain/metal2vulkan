//! Executions of an indirect command buffer's dispatches (`crate::command_dispatch`).
//!
//! Under a device cfg, on every device of the cfg's kind, with the owned fixture
//! `engine/icb_replay_template.ll`, whose thread `t` writes `params[0] * (t + 1) + params[1]` to
//! word `t`:
//!
//! - commands with their own state and buffers, with the encoder's buffers, with its state, and
//!   with both write what their dispatches write; neighbours of one state and one threadgroup size
//!   are one run; the only barriers of an execution are the encoder's end and one a command with
//!   `setBarrier`.
//! - a range a buffer holds of more commands than one block of counts holds runs its commands, on
//!   both sides of the blocks' seam, and no other.
//! - a command first encoded behind the execution of it, before the commit, runs as it is at the
//!   commit, between the dispatches before and after the execution, as do the others of the range,
//!   also where several `VkCommandBuffer`s hold one of the executions;
//!   a copy over the range takes no part in what an execution before it runs; an execution the
//!   commit cannot run is dropped alone, its error by its type; one the driver fails, a commit again
//!   runs.
//! - what an execution cannot run is refused by its type, and the encoder goes on: a buffer of the
//!   other kind, a range past the commands, no pipeline state, a state not made for commands, a
//!   kernel with a texture, a threadgroup of more threads than the state takes, and a grid of more
//!   threadgroups along an axis than the device takes, also where the command is given it behind
//!   the execution.
//! - commands the CPU encoded, read back through a buffer, hold what each call stated, and a second
//!   buffer encoded from the reading alone has the same records, word for word, and reads alike.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::command::INDIRECT_DISPATCHES;
    use crate::tests::command::on_device::{dispatched, each_device, ran};
    use crate::tests::draw::on_device::{library, pass, stage, target, Buffers};
    use crate::tests::indirect::on_device::{commands, ok, words};
    use crate::{
        Buffer, ComputeCommandEncoder, ComputePipelineDescriptor, ComputePipelineState, Device,
        DispatchRecord, DispatchType, Error, Gap, IndirectCommandBuffer,
        IndirectCommandBufferDescriptor, IndirectCommandType, IndirectCommandsKind,
        IndirectComputeCommand, Library, MemoryClass, PixelFormat, RecordedDispatch, Refusal,
        Region, Resource, ResourceUsage, TextureUsage,
    };
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};

    const ENTRY: &str = "icb_replay_template";
    /// The words of a command's output.
    const WORDS: u32 = 8;
    /// What no command writes.
    const UNWRITTEN: u32 = 0xeeee_eeee;

    fn template() -> Library {
        library(&engine_dir().join("icb_replay_template.ll"))
    }

    /// The state of kernel `entry` of `library`, made with `supportIndirectCommandBuffers` where
    /// `for_commands`.
    fn state(
        name: &str,
        device: &Device,
        (library, entry): (&Library, &str),
        for_commands: bool,
    ) -> ComputePipelineState {
        let mut d = ComputePipelineDescriptor::new(stage(library, entry));
        d.support_indirect_command_buffers = for_commands;
        ok(
            name,
            device.new_compute_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])),
        )
    }

    /// Commands of two buffers and one threadgroup memory length each.
    fn descriptor() -> IndirectCommandBufferDescriptor {
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types = IndirectCommandType::CONCURRENT_DISPATCH
            | IndirectCommandType::CONCURRENT_DISPATCH_THREADS;
        d.max_kernel_buffer_bind_count = 2;
        d.max_kernel_threadgroup_memory_bind_count = 1;
        d
    }

    /// What the commands read and write: a pair of parameters 16 bytes from the next, and
    /// [`WORDS`] words, a command.
    struct Scene {
        params: Buffer,
        out: Buffer,
    }

    impl Scene {
        fn new(device: &Device, buffers: &mut Buffers, count: u32) -> Scene {
            let pairs: Vec<u32> = (0..count).flat_map(|i| [i + 3, 100 * i, 0, 0]).collect();
            let unwritten = vec![UNWRITTEN; (count * WORDS) as usize];
            Scene {
                params: buffers.of(device, &words(&pairs)),
                out: buffers.of(device, &words(&unwritten)),
            }
        }

        /// Makes both resident for `e`'s commands.
        fn used(&self, name: &str, e: &mut ComputeCommandEncoder) {
            let read = Resource::Buffer(&self.params);
            ok(name, e.use_resource(read, ResourceUsage::READ));
            let written = Resource::Buffer(&self.out);
            ok(name, e.use_resource(written, ResourceUsage::WRITE));
        }

        /// The words of the output.
        fn read(&self) -> Vec<u32> {
            let contents = self.out.contents().expect("a Shared buffer");
            let count = (self.out.length() / 4) as usize;
            // SAFETY: the buffer is alive and holds as many words, and no GPU work uses it.
            let words =
                unsafe { std::slice::from_raw_parts(contents.cast::<u32>().as_ptr(), count) };
            words.to_vec()
        }
    }

    /// What `threads` threads over pair `pair` leave of a command's words.
    fn line(pair: u32, threads: u32) -> Vec<u32> {
        (0..WORDS)
            .map(|t| match t < threads {
                true => (pair + 3) * (t + 1) + 100 * pair,
                false => UNWRITTEN,
            })
            .collect()
    }

    /// What 4 threads leave of a command's words that takes the first two of `words` as its pair.
    fn read_from(words: &[u32]) -> Vec<u32> {
        let of = |t| words[0].wrapping_mul(t + 1).wrapping_add(words[1]);
        (0..WORDS)
            .map(|t| if t < 4 { of(t) } else { UNWRITTEN })
            .collect()
    }

    /// Command `at` of `commands` over its own pair into its own words, of `threads` threads in
    /// threadgroups of 4, its buffers and its state the encoder's where they are `None`.
    fn encode(
        name: &str,
        commands: &IndirectCommandBuffer,
        at: u32,
        state: Option<&ComputePipelineState>,
        scene: Option<&Scene>,
        threads: u32,
    ) {
        let command = ok(name, commands.indirect_compute_command(at));
        if let Some(state) = state {
            ok(name, command.set_compute_pipeline_state(state));
        }
        if let Some(scene) = scene {
            let (pair, out) = (u64::from(at) * 16, u64::from(at * WORDS) * 4);
            ok(
                name,
                command.set_kernel_buffer(Some(&scene.params), pair, 0),
            );
            ok(name, command.set_kernel_buffer(Some(&scene.out), out, 1));
        }
        ok(name, command.set_threadgroup_memory_length(16, 0));
        ok(
            name,
            command.concurrent_dispatch_threads([threads, 1, 1], [4, 1, 1]),
        );
    }

    #[test]
    fn every_device_runs_commands_with_their_own_state_and_the_encoders() {
        let library = template();
        each_device(|name, _, device| {
            let state = state(name, &device, (&library, ENTRY), true);
            for (inherit_state, inherit_buffers) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let what = format!("{name}: inherits {inherit_state} {inherit_buffers}");
                let mut d = descriptor();
                d.inherit_pipeline_state = inherit_state;
                d.inherit_buffers = inherit_buffers;
                let Some(commands) = commands(name, &device, &d, 4) else {
                    return;
                };
                let mut buffers = Buffers::new(&device);
                let scene = Scene::new(&device, &mut buffers, 4);
                for (at, threads) in [(0, 4), (1, 8), (3, 4)] {
                    let own = (!inherit_state).then_some(&state);
                    let bound = (!inherit_buffers).then_some(&scene);
                    encode(&what, &commands, at, own, bound, threads);
                }
                // A buffer of no command runs none, of a range the CPU names or a buffer holds.
                let none = ok(&what, device.new_indirect_command_buffer(&d, 0));
                let range = buffers.of(&device, &words(&[0, 4]));
                let before = device.counters().metrics();
                dispatched(&what, &device, &state, |e| {
                    e.execute_commands_in_buffer(&none, 0..0)?;
                    e.execute_commands_in_buffer_with_range(&none, &range, 0)?;
                    scene.used(&what, e);
                    e.set_buffer(Some(&scene.params), 0, 0)?;
                    e.set_buffer(Some(&scene.out), 0, 1)?;
                    e.execute_commands_in_buffer(&commands, 0..4)
                });
                let after = device.counters().metrics();
                let want = match inherit_buffers {
                    // Every command writes the first words, over the first pair.
                    true => {
                        let mut want = vec![UNWRITTEN; 4 * WORDS as usize];
                        want[..WORDS as usize].copy_from_slice(&line(0, 8));
                        want
                    }
                    false => [line(0, 4), line(1, 8), line(2, 0), line(3, 4)].concat(),
                };
                assert_eq!(scene.read(), want, "{what}");
                let since = |of: fn(&crate::Metrics) -> u64| of(&after) - of(&before);
                assert_eq!(since(|m| m.indirect_executions), 3, "{what}");
                assert_eq!(since(|m| m.indirect_execution_commands), 4, "{what}");
                println!(
                    "{what}: ran in {} runs of one state",
                    since(|m| m.indirect_state_runs)
                );
            }
        });
    }

    /// A dispatch, an execution of a range a buffer holds, which runs a kernel of the runtime's own
    /// first, and the dispatch again with nothing set between them, of more threads: a device that
    /// binds a kernel's buffers writes them one set, which the second dispatch binds again.
    #[test]
    fn every_device_dispatches_again_behind_an_execution_with_the_buffers_it_had() {
        let library = template();
        each_device(|name, _, device| {
            let state = state(name, &device, (&library, ENTRY), true);
            let Some(commands) = commands(name, &device, &descriptor(), 2) else {
                return;
            };
            let mut buffers = Buffers::new(&device);
            let scene = Scene::new(&device, &mut buffers, 3);
            for at in 0..2 {
                encode(name, &commands, at, Some(&state), Some(&scene), 4);
            }
            let range = buffers.of(&device, &words(&[0, 2]));
            let before = device.counters().metrics();
            dispatched(name, &device, &state, |e| {
                scene.used(name, e);
                e.set_buffer(Some(&scene.params), 2 * 16, 0)?;
                e.set_buffer(Some(&scene.out), 2 * u64::from(WORDS) * 4, 1)?;
                e.set_threadgroup_memory_length(16, 0)?;
                e.dispatch_threads([4, 1, 1], [4, 1, 1])?;
                e.execute_commands_in_buffer_with_range(&commands, &range, 0)?;
                e.dispatch_threads([8, 1, 1], [4, 1, 1])
            });
            let after = device.counters().metrics();
            let want = [line(0, 4), line(1, 4), line(2, 8)].concat();
            assert_eq!(scene.read(), want, "{name}");
            let bound = u64::from(device.translator().profile().binds_kernel_buffers());
            let sets = [
                after.buffer_sets_written - before.buffer_sets_written,
                after.buffer_sets_held - before.buffer_sets_held,
            ];
            assert_eq!(sets, [bound; 2], "{name}: the sets written and held");
        });
    }

    /// Commands that each read the first two words of the one before them, as their pair.
    #[test]
    fn every_device_orders_the_commands_with_barriers_alone() {
        const N: u32 = 6;
        let library = template();
        each_device(|name, _, device| {
            let state = state(name, &device, (&library, ENTRY), true);
            let Some(commands) = commands(name, &device, &descriptor(), N) else {
                return;
            };
            // The first execution is the device's first use of what it needs, which is not counted.
            let mut ordered = Vec::new();
            for barriers in [false, false, true] {
                let mut buffers = Buffers::new(&device);
                let scene = Scene::new(&device, &mut buffers, N);
                for at in 0..N {
                    encode(name, &commands, at, Some(&state), Some(&scene), 4);
                    let command = ok(name, commands.indirect_compute_command(at));
                    if barriers && at > 0 {
                        let before = u64::from((at - 1) * WORDS) * 4;
                        ok(name, command.set_kernel_buffer(Some(&scene.out), before, 0));
                        ok(name, command.set_barrier());
                    }
                }
                let before = device.counters().metrics().barriers;
                dispatched(name, &device, &state, |e| {
                    scene.used(name, e);
                    e.execute_commands_in_buffer(&commands, 0..N)
                });
                ordered.push(device.counters().metrics().barriers - before);
                let want: Vec<u32> = match barriers {
                    false => (0..N).flat_map(|at| line(at, 4)).collect(),
                    true => {
                        let (mut want, mut pair) = (Vec::new(), [3, 0]);
                        for _ in 0..N {
                            let words = (0..4u32)
                                .map(|t| u32::wrapping_mul(pair[0], t + 1).wrapping_add(pair[1]));
                            let words: Vec<u32> = words.collect();
                            pair = [words[0], words[1]];
                            want.extend(words);
                            want.extend([UNWRITTEN; 4]);
                        }
                        want
                    }
                };
                assert_eq!(scene.read(), want, "{name}: barriers {barriers}");
            }
            let more = ordered[2] - ordered[1];
            assert_eq!(
                more,
                u64::from(N - 1),
                "{name}: one a command with one: {ordered:?}"
            );
            println!("{name}: {N} commands ordered by {more} barriers, and by none without");
        });
    }

    /// The counts of a held range lie in blocks of 5,458 commands (`HeldCounts::each`), of whose
    /// counts the CPU writes none: what a used chunk of the ring holds there, counts of 1 here,
    /// reaches no dispatch.
    #[test]
    fn every_device_runs_a_held_range_across_two_blocks_of_counts() {
        const N: u32 = 5_600;
        let library = template();
        each_device(|name, _, device| {
            let state = state(name, &device, (&library, ENTRY), true);
            let Some(commands) = commands(name, &device, &descriptor(), N) else {
                return;
            };
            let bytes = u64::from(N * WORDS * 4 + 16 * N);
            let mut buffers = Buffers::sized(&device, bytes + 1024);
            let scene = Scene::new(&device, &mut buffers, N);
            for at in 0..N {
                encode(name, &commands, at, Some(&state), Some(&scene), 4);
            }
            let (first, count) = (5_457, 5);
            let range = buffers.of(&device, &words(&[0, first, count]));
            // More than the execution takes: a take has a chunk of the first block with one free.
            let filled = device.core().ring.fill_free();
            assert!(filled > 3, "{name}: {filled} chunks of words of 1");
            dispatched(name, &device, &state, |e| {
                scene.used(name, e);
                e.execute_commands_in_buffer_with_range(&commands, &range, 4)
            });
            let ran = |at: u32| (first..first + count).contains(&at);
            let words = scene.read();
            let of = words.as_chunks::<{ WORDS as usize }>().0;
            for (at, held) in (0..).zip(of) {
                let threads = if ran(at) { 4 } else { 0 };
                assert_eq!(held[..], line(at, threads), "{name}: command {at}");
            }
            println!("{name}: {count} of {N} commands ran, from {first}");
        });
    }

    /// The records of every command of `commands`, copied behind 16 bytes of a buffer, and what
    /// they read as.
    pub(crate) fn read_back(
        name: &str,
        device: &Device,
        commands: &IndirectCommandBuffer,
    ) -> (Vec<u8>, Vec<DispatchRecord>) {
        let length = commands.records_length(commands.size());
        let mut buffers = Buffers::sized(device, 16 + length);
        let into = buffers.of(device, &vec![0xee; 16 + length as usize]);
        let queue = ok(name, device.new_command_queue(1));
        let command_buffer = ok(name, queue.command_buffer());
        let mut blit = ok(name, command_buffer.blit_command_encoder());
        let range = 0..commands.size();
        let copied = blit.copy_indirect_commands_to_buffer(commands, range, &into, 16);
        let records = ok(name, copied);
        blit.end_encoding();
        ran(name, &command_buffer);
        assert_eq!(records.length(), length, "{name}");
        let contents = into.contents().expect("a Shared buffer").cast::<u8>();
        // SAFETY: the buffer is alive and holds as many bytes, and no GPU work uses it.
        let bytes =
            unsafe { std::slice::from_raw_parts(contents.as_ptr().add(16), length as usize) };
        assert!(
            matches!(
                records.commands(bytes).err(),
                Some(Error::Refused(Refusal::CommandKind))
            ),
            "{name}: dispatches read as draws"
        );
        assert!(
            matches!(
                records.dispatches(&bytes[1..]).err(),
                Some(Error::Refused(Refusal::CommandRange))
            ),
            "{name}: short bytes"
        );
        (bytes.to_vec(), ok(name, records.dispatches(bytes)))
    }

    /// Commands of `descriptor` encoded from `read` alone, whose addresses lie in `buffers`, their
    /// records in a block of the size the size call answers.
    pub(crate) fn encoded_from(
        name: &str,
        device: &Device,
        descriptor: &IndirectCommandBufferDescriptor,
        buffers: &[&Buffer],
        read: &[DispatchRecord],
    ) -> IndirectCommandBuffer {
        let count = read.len() as u32;
        let size = ok(
            name,
            device.indirect_command_buffer_size_and_align(descriptor, count),
        );
        let block = ok(name, device.take_block(MemoryClass::Private, size.size));
        let commands = device.new_indirect_command_buffer_in(descriptor, count, block.id, 0);
        let commands = ok(name, commands);
        // The header, then the records, and nothing past them.
        assert_eq!(32 + commands.records_length(count), size.size, "{name}");
        for (at, record) in (0..).zip(read) {
            let command = ok(name, commands.indirect_compute_command(at));
            if let Some(state) = &record.compute_pipeline_state {
                ok(name, command.set_compute_pipeline_state(state));
            }
            let slots = record.kernel_buffers.iter().zip(&record.kernel_strides);
            for (slot, (&address, &stride)) in (0..).zip(slots) {
                let bound = address.map(|address| {
                    let holds = |buffer: &&&Buffer| {
                        (buffer.gpu_address()..buffer.gpu_address() + buffer.length())
                            .contains(&address)
                    };
                    let buffer = *buffers.iter().find(holds).expect("a buffer at the address");
                    (buffer, address - buffer.gpu_address())
                });
                let (buffer, offset) = (bound.map(|(of, _)| of), bound.map_or(0, |(_, at)| at));
                let set = match stride {
                    0 => command.set_kernel_buffer(buffer, offset, slot),
                    _ => {
                        let stride = u64::from(stride);
                        command
                            .set_kernel_buffer_with_attribute_stride(buffer, offset, stride, slot)
                    }
                };
                ok(name, set);
            }
            for (index, &length) in (0..).zip(&record.threadgroup_memory_lengths) {
                ok(name, command.set_threadgroup_memory_length(length, index));
            }
            let [width, height] = record.imageblock_size;
            ok(name, command.set_imageblock_size(width, height));
            command.set_stage_in_region(record.stage_in_region);
            if record.barrier {
                ok(name, command.set_barrier());
            }
            match record.dispatch {
                Some(RecordedDispatch::Threadgroups {
                    threadgroups_per_grid: grid,
                    threads_per_threadgroup: size,
                }) => ok(name, command.concurrent_dispatch_threadgroups(grid, size)),
                Some(RecordedDispatch::Threads {
                    threads_per_grid: grid,
                    threads_per_threadgroup: size,
                }) => ok(name, command.concurrent_dispatch_threads(grid, size)),
                None => {}
            }
        }
        commands
    }

    /// Checks that `one` and `other` hold the same of every setting.
    pub(crate) fn alike(name: &str, one: &DispatchRecord, other: &DispatchRecord) {
        let held = |of: &DispatchRecord| {
            (
                of.dispatch,
                of.kernel_buffers.clone(),
                of.kernel_strides.clone(),
                of.threadgroup_memory_lengths.clone(),
                (of.imageblock_size, of.stage_in_region, of.barrier),
            )
        };
        assert_eq!(held(one), held(other), "{name}");
        let same = match (&one.compute_pipeline_state, &other.compute_pipeline_state) {
            (Some(one), Some(other)) => one.is(other),
            (one, other) => one.is_none() && other.is_none(),
        };
        assert!(same, "{name}: the pipeline state");
    }

    /// Every setting of a dispatch, over commands of both calls, one given nothing, one reset, one
    /// given all but a dispatch, and one of no threads.
    #[test]
    fn every_device_reads_dispatches_back() {
        let library = template();
        each_device(|name, _, device| {
            let states = [(); 2].map(|()| state(name, &device, (&library, ENTRY), true));
            let mut d = descriptor();
            d.max_kernel_buffer_bind_count = 3;
            d.max_kernel_threadgroup_memory_bind_count = 2;
            d.support_dynamic_attribute_stride = true;
            let Some(commands) = commands(name, &device, &d, 8) else {
                return;
            };
            let mut buffers = Buffers::new(&device);
            let scene = Scene::new(&device, &mut buffers, 8);
            let nothing = |record: &DispatchRecord, at: usize| {
                assert_eq!(record.dispatch, None, "{name}: command {at}");
                assert_eq!(record.kernel_buffers, [None; 3], "{name}: command {at}");
                assert_eq!(record.kernel_strides, [0; 3], "{name}: command {at}");
                assert_eq!(record.threadgroup_memory_lengths, [0; 2], "{name}: {at}");
                assert_eq!(record.imageblock_size, [1, 1], "{name}: command {at}");
                assert_eq!(record.stage_in_region, Region::default(), "{name}: {at}");
                assert!(record.compute_pipeline_state.is_none(), "{name}: {at}");
                assert!(!record.barrier, "{name}: command {at}");
            };
            for (at, record) in read_back(name, &device, &commands).1.iter().enumerate() {
                nothing(record, at);
            }

            let region = |at: u32| Region {
                origin: [at + 1, 2, 3],
                size: [at + 4, 5, 6],
            };
            let of = |at: u32| ok(name, commands.indirect_compute_command(at));
            for at in [0, 1, 2, 4, 5, 6, 7] {
                let command = of(at);
                let state = &states[at as usize % 2];
                ok(name, command.set_compute_pipeline_state(state));
                let set = command.set_kernel_buffer_with_attribute_stride(
                    Some(&scene.params),
                    16 * u64::from(at),
                    12,
                    0,
                );
                ok(name, set);
                // A nil buffer's stride is the slot's.
                ok(
                    name,
                    command.set_kernel_buffer_with_attribute_stride(None, 0, 20, 1),
                );
                let own = u64::from(4 * at * WORDS);
                ok(name, command.set_kernel_buffer(Some(&scene.out), own, 2));
                ok(name, command.set_threadgroup_memory_length(16 * at, 0));
                ok(name, command.set_threadgroup_memory_length(48, 1));
                ok(name, command.set_imageblock_size(8, 1 << (at % 3)));
                command.set_stage_in_region(region(at));
            }
            ok(name, of(1).set_barrier());
            ok(name, of(2).set_barrier());
            let groups = |at, grid, size| {
                ok(name, of(at).concurrent_dispatch_threadgroups(grid, size));
                Some(RecordedDispatch::Threadgroups {
                    threadgroups_per_grid: grid,
                    threads_per_threadgroup: size,
                })
            };
            let threads = |at, grid, size| {
                ok(name, of(at).concurrent_dispatch_threads(grid, size));
                Some(RecordedDispatch::Threads {
                    threads_per_grid: grid,
                    threads_per_threadgroup: size,
                })
            };
            let mut want = [
                groups(0, [3, 2, 1], [4, 2, 1]),
                threads(1, [13, 3, 2], [4, 2, 1]),
                threads(2, [8, 4, 1], [4, 4, 1]),
                None,
                threads(4, [5_000, 1, 7], [1_024, 1, 3]),
                None,
                groups(6, [5, 1, 1], [2, 2, 2]),
                threads(7, [0, 5, 1], [1, 4, 1]),
            ];
            // Whole threadgroups are those however they were counted.
            want[2] = Some(RecordedDispatch::Threadgroups {
                threadgroups_per_grid: [2, 1, 1],
                threads_per_threadgroup: [4, 4, 1],
            });
            want[7] = Some(RecordedDispatch::Threadgroups {
                threadgroups_per_grid: [0; 3],
                threads_per_threadgroup: [1, 4, 1],
            });
            of(6).reset();
            want[6] = None;

            let (bytes, read) = read_back(name, &device, &commands);
            assert_eq!(read.len(), 8, "{name}");
            for (at, record) in read.iter().enumerate() {
                if at == 3 || at == 6 {
                    nothing(record, at);
                    continue;
                }
                assert_eq!(record.dispatch, want[at], "{name}: command {at}");
                let n = at as u32;
                let params = scene.params.gpu_address() + 16 * u64::from(n);
                let out = scene.out.gpu_address() + u64::from(4 * n * WORDS);
                let bound = [Some(params), None, Some(out)];
                assert_eq!(record.kernel_buffers, bound, "{name}: command {at}");
                assert_eq!(record.kernel_strides, [12, 20, 0], "{name}: command {at}");
                let lengths = [16 * n, 48];
                assert_eq!(record.threadgroup_memory_lengths, lengths, "{name}: {at}");
                assert_eq!(record.imageblock_size, [8, 1 << (at % 3)], "{name}: {at}");
                assert_eq!(record.stage_in_region, region(n), "{name}: command {at}");
                assert_eq!(record.barrier, at == 1 || at == 2, "{name}: command {at}");
                let state = record.compute_pipeline_state.as_ref();
                let own = state.is_some_and(|state| state.is(&states[at % 2]));
                assert!(own, "{name}: the state of command {at}");
            }

            let again = encoded_from(name, &device, &d, &[&scene.params, &scene.out], &read);
            let (words, reread) = read_back(name, &device, &again);
            assert!(words == bytes, "{name}: the records of the second buffer");
            for (at, (own, other)) in read.iter().zip(&reread).enumerate() {
                alike(&format!("{name}: command {at}"), own, other);
            }
            println!("{name}: dispatches read back and encoded again are the same");
        });
    }

    /// Four commands of which one is encoded behind the call that executes them: by the range the
    /// CPU names and by one a buffer holds, with a state of each command's own and with the
    /// encoder's. The command reads words a dispatch before the execution wrote, and a dispatch
    /// after it reads the command's.
    #[test]
    fn every_device_runs_a_command_encoded_behind_its_execution() {
        let library = template();
        each_device(|name, _, device| {
            let state = state(name, &device, (&library, ENTRY), true);
            for (held, inherits) in [(false, false), (true, false), (false, true)] {
                let what = format!("{name}: held {held}, the encoder's state {inherits}");
                let mut d = descriptor();
                d.inherit_pipeline_state = inherits;
                let Some(late) = commands(name, &device, &d, 4) else {
                    return;
                };
                let around = ok(name, device.new_indirect_command_buffer(&descriptor(), 2));
                let mut buffers = Buffers::new(&device);
                let scene = Scene::new(&device, &mut buffers, 6);
                let own = (!inherits).then_some(&state);
                for at in 0..3 {
                    encode(&what, &late, at, own, Some(&scene), 4);
                }
                // The output's segments: the commands', then one before them and one after.
                let segment = |at: u32| u64::from(at * WORDS) * 4;
                let bound = |command: &IndirectComputeCommand, from: Option<u32>, to: u32| {
                    let (params, at) = match from {
                        Some(from) => (&scene.out, segment(from)),
                        None => (&scene.params, 0),
                    };
                    ok(&what, command.set_kernel_buffer(Some(params), at, 0));
                    ok(
                        &what,
                        command.set_kernel_buffer(Some(&scene.out), segment(to), 1),
                    );
                };
                encode(&what, &around, 0, Some(&state), Some(&scene), 4);
                bound(&ok(&what, around.indirect_compute_command(0)), None, 4);
                encode(&what, &around, 1, Some(&state), Some(&scene), 4);
                bound(&ok(&what, around.indirect_compute_command(1)), Some(3), 5);
                let range = buffers.of(&device, &words(&[0, 4]));

                let queue = ok(name, device.new_command_queue(4));
                let command_buffer = ok(name, queue.command_buffer());
                let before = device.counters().metrics();
                let serial = DispatchType::Serial;
                let mut e = ok(name, command_buffer.compute_command_encoder(serial));
                scene.used(&what, &mut e);
                ok(&what, e.set_compute_pipeline_state(&state));
                ok(&what, e.execute_commands_in_buffer(&around, 0..1));
                match held {
                    false => ok(&what, e.execute_commands_in_buffer(&late, 0..4)),
                    true => ok(
                        &what,
                        e.execute_commands_in_buffer_with_range(&late, &range, 0),
                    ),
                }
                ok(&what, e.execute_commands_in_buffer(&around, 1..2));
                e.end_encoding();
                encode(&what, &late, 3, own, Some(&scene), 4);
                bound(&ok(&what, late.indirect_compute_command(3)), Some(4), 3);
                // Another size, which another pipeline runs.
                let command = ok(&what, late.indirect_compute_command(1));
                ok(
                    &what,
                    command.concurrent_dispatch_threads([8, 1, 1], [8, 1, 1]),
                );
                ran(&what, &command_buffer);

                let first = line(0, 4);
                let encoded = read_from(&first);
                let last = read_from(&encoded);
                let want = [line(0, 4), line(1, 8), line(2, 4), encoded, first, last];
                assert_eq!(scene.read(), want.concat(), "{what}");
                let after = device.counters().metrics();
                let since = |of: fn(&crate::Metrics) -> u64| of(&after) - of(&before);
                assert_eq!(since(|m| m.indirect_deferred_executions), 1, "{what}");
                assert_eq!(since(|m| m.indirect_executions), 3, "{what}");

                // Every command of the range holds a dispatch now: its execution is recorded where
                // it is called.
                dispatched(&what, &device, &state, |e| {
                    scene.used(&what, e);
                    e.execute_commands_in_buffer(&late, 0..4)
                });
                let more = device.counters().metrics().indirect_deferred_executions;
                assert_eq!(more, after.indirect_deferred_executions, "{what}");
                println!("{what}: a command encoded behind its execution ran");
            }
        });
    }

    /// Two executions left for the commit, the first of more commands than one `VkCommandBuffer`
    /// takes: each runs in its own place, the second behind the last command of the first, whose
    /// words it reads, and ahead of a dispatch that reads the second's.
    #[test]
    fn every_device_runs_two_executions_left_for_the_commit_each_in_its_place() {
        const N: u32 = INDIRECT_DISPATCHES + 52;
        let library = template();
        each_device(|name, _, device| {
            let state = state(name, &device, (&library, ENTRY), true);
            let Some(many) = commands(name, &device, &descriptor(), N) else {
                return;
            };
            let two = ok(name, device.new_indirect_command_buffer(&descriptor(), 2));
            let after = ok(name, device.new_indirect_command_buffer(&descriptor(), 1));
            let segments = N + 3;
            let bytes = u64::from(segments * WORDS * 4 + 16 * segments);
            let mut buffers = Buffers::sized(&device, bytes + 1024);
            let scene = Scene::new(&device, &mut buffers, segments);
            for at in 0..N - 1 {
                encode(name, &many, at, Some(&state), Some(&scene), 4);
            }
            // The command `at` of `of` reads the words of segment `from` and writes segment `to`.
            let reads = |of: &IndirectCommandBuffer, at: u32, from: u32, to: u32| {
                encode(name, of, at, Some(&state), Some(&scene), 4);
                let command = ok(name, of.indirect_compute_command(at));
                let segment = |at: u32| u64::from(at * WORDS) * 4;
                for (index, at) in [(0, from), (1, to)] {
                    let bound = command.set_kernel_buffer(Some(&scene.out), segment(at), index);
                    ok(name, bound);
                }
            };
            reads(&two, 0, N - 1, N);
            reads(&after, 0, N, N + 2);

            let queue = ok(name, device.new_command_queue(1));
            let command_buffer = ok(name, queue.command_buffer());
            let deferred = || device.counters().metrics().indirect_deferred_executions;
            let before = deferred();
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            scene.used(name, &mut e);
            ok(name, e.execute_commands_in_buffer(&many, 0..N));
            ok(name, e.execute_commands_in_buffer(&two, 0..2));
            ok(name, e.execute_commands_in_buffer(&after, 0..1));
            e.end_encoding();
            encode(name, &many, N - 1, Some(&state), Some(&scene), 4);
            reads(&two, 1, N - 1, N + 1);
            ran(name, &command_buffer);
            assert_eq!(deferred() - before, 2, "{name}");

            let words = scene.read();
            let of = words.as_chunks::<{ WORDS as usize }>().0;
            for (at, held) in (0..N).zip(of) {
                assert_eq!(held[..], line(at, 4), "{name}: command {at}");
            }
            let second = read_from(&line(N - 1, 4));
            let last = read_from(&second);
            let want = [second.clone(), second, last];
            assert_eq!(words[(N * WORDS) as usize..], want.concat(), "{name}");
            println!("{name}: {N} commands, then 2, ran at the commit, each in its place");
        });
    }

    /// What an execution costs that is left for the commit: of a command buffer of 64 executions,
    /// each of three dispatches, over ranges of those alone and over ranges that hold a fourth
    /// command with none, of commands that bind their own buffers and of ones that inherit the
    /// encoder's, the user-space instructions from its making to its commit and its GPU
    /// time, the medians of 9 by turns. Printed, and held to no bound:
    /// the known gaps in docs/runtime/INDIRECT-COMMAND-BUFFERS.md carry a release build's figures.
    #[test]
    fn every_device_measures_an_execution_left_for_the_commit() {
        const EXECUTIONS: u32 = 64;
        const TURNS: usize = 9;
        let library = template();
        each_device(|name, _, device| {
            let state = state(name, &device, (&library, ENTRY), true);
            let mut inheriting = descriptor();
            inheriting.inherit_buffers = true;
            let mut buffers = Buffers::new(&device);
            let scene = Scene::new(&device, &mut buffers, 4);
            let mut own = Vec::new();
            for (d, bound) in [(descriptor(), Some(&scene)), (inheriting, None)] {
                let Some(commands) = commands(name, &device, &d, 4) else {
                    return;
                };
                for at in 0..3 {
                    encode(name, &commands, at, Some(&state), bound, 8);
                }
                own.push(commands);
            }
            let queue = ok(name, device.new_command_queue(1));
            let mut counter = crate::tests::budget::open(name);
            let mut turn = |commands: &IndirectCommandBuffer, range: u32| {
                let run = || {
                    let command_buffer = ok(name, queue.command_buffer());
                    let serial = DispatchType::Serial;
                    let mut e = ok(name, command_buffer.compute_command_encoder(serial));
                    scene.used(name, &mut e);
                    ok(name, e.set_buffer(Some(&scene.params), 0, 0));
                    ok(name, e.set_buffer(Some(&scene.out), 0, 1));
                    for _ in 0..EXECUTIONS {
                        ok(name, e.execute_commands_in_buffer(commands, 0..range));
                    }
                    e.end_encoding();
                    ok(name, command_buffer.commit());
                    command_buffer
                };
                let (command_buffer, counted) = match &mut counter {
                    Some(counter) => counter.measure(run).expect("a count"),
                    None => (run(), 0),
                };
                ok(name, command_buffer.wait_until_completed());
                let gpu = command_buffer.gpu_end_time() - command_buffer.gpu_start_time();
                (counted / u64::from(EXECUTIONS), gpu)
            };
            for (commands, buffers) in own.iter().zip(["their own", "the encoder's"]) {
                let mut figures = [const { Vec::new() }; 2];
                for _ in 0..TURNS {
                    for (range, figures) in [3, 4].into_iter().zip(&mut figures) {
                        figures.push(turn(commands, range));
                    }
                }
                let [at_the_call, at_the_commit] = figures.map(|figures| {
                    let of = |figure: fn(&(u64, u64)) -> u64| {
                        let mut all: Vec<u64> = figures.iter().map(figure).collect();
                        all.sort_unstable();
                        (all[TURNS / 2], all[0], all[TURNS - 1])
                    };
                    (of(|f| f.0), of(|f| f.1))
                });
                println!(
                    "{name}: {EXECUTIONS} executions of three dispatches of {buffers} buffers \
                     (instructions an execution, GPU nanoseconds; median, least, most): recorded at \
                     the call {at_the_call:?}, at the commit {at_the_commit:?}"
                );
            }
        });
    }

    /// Three executions left for the commit, or for a copy over their commands, of which the second
    /// is refused for what one of its commands was given behind the call: none of its commands runs,
    /// the first and the third do, and so does the rest of the command buffer, which commits and
    /// answers the error the call would have, once.
    #[test]
    fn every_device_drops_a_refused_execution_left_for_the_commit_alone() {
        let sampled = library(&fixtures_dir().join("harness/workloads.ll"));
        let library = template();
        each_device(|name, _, device| {
            let sampling = state(name, &device, (&sampled, "sample_down"), true);
            let state = state(name, &device, (&library, ENTRY), true);
            let mut inherits = descriptor();
            inherits.inherit_pipeline_state = true;
            if commands(name, &device, &descriptor(), 4).is_none() {
                return;
            }
            let others = ok(name, device.new_indirect_command_buffer(&descriptor(), 1));
            let queue = ok(name, device.new_command_queue(1));
            let most = state.max_total_threads_per_threadgroup();
            let past = device.core().limits.max_group_count[0].checked_add(1);
            for (cause, copies) in ["threads", "threadgroups", "input", "no state"]
                .into_iter()
                .flat_map(|cause| [(cause, false), (cause, true)])
            {
                let late = ok(name, device.new_indirect_command_buffer(&descriptor(), 4));
                let second = match cause {
                    "no state" => ok(name, device.new_indirect_command_buffer(&inherits, 4)),
                    _ => late.clone(),
                };
                let mut buffers = Buffers::new(&device);
                let scene = Scene::new(&device, &mut buffers, 4);
                let command_buffer = ok(name, queue.command_buffer());
                let before = device.counters().metrics();
                let mut e = ok(
                    name,
                    command_buffer.compute_command_encoder(DispatchType::Serial),
                );
                scene.used(name, &mut e);
                for (of, range) in [(&late, 0..1), (&second, 1..3), (&late, 3..4)] {
                    ok(name, e.execute_commands_in_buffer(of, range));
                }
                e.end_encoding();
                for at in [0, 3] {
                    encode(name, &late, at, Some(&state), Some(&scene), 4);
                }
                let own = (cause != "no state").then_some(&state);
                for at in 1..3 {
                    encode(name, &second, at, own, Some(&scene), 4);
                }
                // The first command of the second execution can run, the other cannot.
                let command = ok(name, second.indirect_compute_command(2));
                match (cause, past) {
                    ("threads", _) => ok(
                        name,
                        command.concurrent_dispatch_threadgroups([1, 1, 1], [most + 1, 1, 1]),
                    ),
                    ("threadgroups", Some(past)) => ok(
                        name,
                        command.concurrent_dispatch_threadgroups([past, 1, 1], [1, 1, 1]),
                    ),
                    // A device that takes every count.
                    ("threadgroups", None) => continue,
                    ("input", _) => encode(name, &second, 2, Some(&sampling), None, 4),
                    _ => {}
                }
                if copies {
                    let mut blit = ok(name, command_buffer.blit_command_encoder());
                    ok(
                        name,
                        blit.copy_indirect_command_buffer(&others, 0..1, &late, 3),
                    );
                    blit.end_encoding();
                }
                ran(name, &command_buffer);

                let what = format!("{name}: {cause}, ahead of a copy {copies}");
                let unwritten = vec![UNWRITTEN; WORDS as usize];
                let want = [line(0, 4), unwritten.clone(), unwritten, line(3, 4)];
                assert_eq!(scene.read(), want.concat(), "{what}");
                let after = device.counters().metrics();
                let since = |of: fn(&crate::Metrics) -> u64| of(&after) - of(&before);
                assert_eq!(since(|m| m.indirect_deferred_executions), 3, "{what}");
                let counted = [
                    since(|m| m.indirect_refused_executions),
                    since(|m| m.indirect_unsupported_executions),
                ];
                let errors = command_buffer.take_refused_executions();
                let gap = |kind| Error::Unsupported(Gap::IndirectCommandBuffers { kind });
                let (wanted, by) = match cause {
                    "threads" => {
                        let (size, max) = ([most + 1, 1, 1], most);
                        let error = Error::Refused(Refusal::ThreadgroupSize { size, max });
                        (error, [1, 0])
                    }
                    "threadgroups" => (gap(IndirectCommandsKind::DispatchCounts), [0, 1]),
                    "input" => (gap(IndirectCommandsKind::DispatchInput), [0, 1]),
                    _ => (Error::Refused(Refusal::NoPipeline), [1, 0]),
                };
                let types = descriptor().command_types;
                assert_eq!(
                    (errors.iter())
                        .map(|refused| (refused.command_types, format!("{:?}", refused.error)))
                        .collect::<Vec<_>>(),
                    [(types, format!("{wanted:?}"))],
                    "{what}"
                );
                assert_eq!(counted, by, "{what}");
                assert!(
                    command_buffer.take_refused_executions().is_empty(),
                    "{what}"
                );
            }
            println!("{name}: a refused execution left for the commit costs itself alone");
        });
    }

    /// An execution left for the commit that the driver fails is still left: the commit answers the
    /// failure, and a commit again runs it.
    #[test]
    fn every_device_commits_again_after_a_driver_s_failure_of_an_execution_left() {
        let library = template();
        each_device(|name, _, device| {
            let state = state(name, &device, (&library, ENTRY), true);
            let Some(late) = commands(name, &device, &descriptor(), 1) else {
                return;
            };
            let mut buffers = Buffers::new(&device);
            let scene = Scene::new(&device, &mut buffers, 1);
            let queue = ok(name, device.new_command_queue(1));
            let command_buffer = ok(name, queue.command_buffer());
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            scene.used(name, &mut e);
            ok(name, e.execute_commands_in_buffer(&late, 0..1));
            e.end_encoding();
            encode(name, &late, 0, Some(&state), Some(&scene), 4);
            let fails = &device.core().stands.fail_begins;
            fails.store(1, std::sync::atomic::Ordering::Relaxed);
            match command_buffer.commit() {
                Err(Error::Vulkan { .. }) => {}
                other => panic!("{name}: a commit whose execution the driver fails: {other:?}"),
            }
            assert!(
                command_buffer.take_refused_executions().is_empty(),
                "{name}"
            );
            ran(name, &command_buffer);
            assert_eq!(scene.read(), line(0, 4), "{name}");
        });
    }

    /// What ends an execution left for the commit: a copy over its commands, which comes after it,
    /// and the drop of the command buffer.
    #[test]
    fn every_device_ends_what_an_execution_left_for_the_commit() {
        let library = template();
        each_device(|name, _, device| {
            let state = state(name, &device, (&library, ENTRY), true);
            let Some(late) = commands(name, &device, &descriptor(), 2) else {
                return;
            };
            let others = ok(name, device.new_indirect_command_buffer(&descriptor(), 2));
            let mut buffers = Buffers::new(&device);
            let scene = Scene::new(&device, &mut buffers, 4);
            encode(name, &late, 0, Some(&state), Some(&scene), 4);
            // Commands 0 and 1 of the others write segments 2 and 3.
            for at in 0..2 {
                encode(name, &others, at, Some(&state), Some(&scene), 8);
                let command = ok(name, others.indirect_compute_command(at));
                let out = u64::from((at + 2) * WORDS) * 4;
                ok(name, command.set_kernel_buffer(Some(&scene.out), out, 1));
            }
            let queue = ok(name, device.new_command_queue(4));
            let executes = |command_buffer: &crate::CommandBuffer| {
                let serial = DispatchType::Serial;
                let mut e = ok(name, command_buffer.compute_command_encoder(serial));
                scene.used(name, &mut e);
                ok(name, e.execute_commands_in_buffer(&late, 0..2));
                e.end_encoding();
            };
            let deferred = || device.counters().metrics().indirect_deferred_executions;
            let before = deferred();

            // The copy: the execution before it runs the command as it was at the copy, the one
            // after it the copies. Another command buffer's copy over them is refused.
            let command_buffer = ok(name, queue.command_buffer());
            executes(&command_buffer);
            let elsewhere = ok(name, queue.command_buffer());
            let mut blit = ok(name, elsewhere.blit_command_encoder());
            match blit.copy_indirect_command_buffer(&others, 0..2, &late, 0) {
                Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                    kind: IndirectCommandsKind::StateAfterExecution,
                })) => {}
                other => panic!("{name}: a copy over commands read at a commit: {other:?}"),
            }
            blit.end_encoding();
            encode(name, &late, 1, Some(&state), Some(&scene), 4);
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            ok(
                name,
                blit.copy_indirect_command_buffer(&others, 0..2, &late, 0),
            );
            blit.end_encoding();
            executes(&command_buffer);
            ran(name, &command_buffer);
            let want = [line(0, 4), line(1, 4), line(0, 8), line(1, 8)];
            assert_eq!(scene.read(), want.concat(), "{name}: about a copy");
            assert_eq!(deferred() - before, 1, "{name}");

            // A dropped one reads nothing. The commands hold no dispatch again, so its execution is left.
            ok(name, late.reset(0..2));
            let command_buffer = ok(name, queue.command_buffer());
            executes(&command_buffer);
            drop(command_buffer);
            let elsewhere = ok(name, queue.command_buffer());
            let mut blit = ok(name, elsewhere.blit_command_encoder());
            ok(
                name,
                blit.copy_indirect_command_buffer(&others, 0..2, &late, 0),
            );
            blit.end_encoding();
            ran(name, &elsewhere);
            assert_eq!(deferred() - before, 2, "{name}");
            println!("{name}: a copy and a drop each end what was left");
        });
    }

    #[test]
    fn every_device_refuses_the_dispatches_it_cannot_run_by_their_type() {
        let sampled = library(&fixtures_dir().join("harness/workloads.ll"));
        let library = template();
        each_device(|name, _, device| {
            let state_of = |of, for_commands| state(name, &device, of, for_commands);
            let state = state_of((&library, ENTRY), true);
            let Some(four) = commands(name, &device, &descriptor(), 4) else {
                return;
            };
            let mut buffers = Buffers::new(&device);
            let scene = Scene::new(&device, &mut buffers, 4);
            encode(name, &four, 0, Some(&state), Some(&scene), 4);
            let queue = ok(name, device.new_command_queue(4));
            let command_buffer = ok(name, queue.command_buffer());
            let kind = |answer: Result<(), Error>| match answer {
                Err(Error::Unsupported(Gap::IndirectCommandBuffers { kind })) => kind,
                other => panic!("{name}: {other:?}"),
            };
            let kind_of_buffer = |answer: Option<Error>| match answer {
                Some(Error::Refused(Refusal::CommandKind)) => {}
                other => panic!("{name}: {other:?}"),
            };

            // The other kind of buffer, each way.
            let mut draws = crate::IndirectCommandBufferDescriptor::new();
            draws.command_types = IndirectCommandType::DRAW;
            draws.inherit_pipeline_state = true;
            draws.max_vertex_buffer_bind_count = 1;
            let draws = ok(name, device.new_indirect_command_buffer(&draws, 1));
            kind_of_buffer(draws.indirect_compute_command(0).err());
            kind_of_buffer(four.indirect_render_command(0).err());
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            kind_of_buffer(e.execute_commands_in_buffer(&four, 0..1).err());
            e.end_encoding();

            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            scene.used(name, &mut e);
            kind_of_buffer(e.execute_commands_in_buffer(&draws, 0..1).err());
            match e.execute_commands_in_buffer(&four, 3..5) {
                Err(Error::Refused(Refusal::CommandRange)) => {}
                other => panic!("{name}: past the commands: {other:?}"),
            }

            // The encoder's state, of which it has none.
            let mut inheriting = descriptor();
            inheriting.inherit_pipeline_state = true;
            let inheriting = ok(name, device.new_indirect_command_buffer(&inheriting, 1));
            encode(name, &inheriting, 0, None, Some(&scene), 4);
            match e.execute_commands_in_buffer(&inheriting, 0..1) {
                Err(Error::Refused(Refusal::NoPipeline)) => {}
                other => panic!("{name}: no state: {other:?}"),
            }

            // States no command runs.
            let plain = state_of((&library, ENTRY), false);
            let command = ok(name, four.indirect_compute_command(1));
            let unflagged = kind(command.set_compute_pipeline_state(&plain));
            assert_eq!(unflagged, IndirectCommandsKind::UnflaggedState, "{name}");
            ok(name, e.set_compute_pipeline_state(&plain));
            let unflagged = kind(e.execute_commands_in_buffer(&inheriting, 0..1));
            assert_eq!(unflagged, IndirectCommandsKind::UnflaggedState, "{name}");
            let sampling = state_of((&sampled, "sample_down"), true);
            encode(name, &four, 1, Some(&sampling), None, 4);
            let input = kind(e.execute_commands_in_buffer(&four, 1..2));
            assert_eq!(input, IndirectCommandsKind::DispatchInput, "{name}");

            // Sizes past the state's, and grids past the device's.
            encode(name, &four, 2, Some(&state), Some(&scene), 4);
            let command = ok(name, four.indirect_compute_command(2));
            let most = state.max_total_threads_per_threadgroup();
            ok(
                name,
                command.concurrent_dispatch_threadgroups([1, 1, 1], [most + 1, 1, 1]),
            );
            match e.execute_commands_in_buffer(&four, 2..3) {
                Err(Error::Refused(Refusal::ThreadgroupSize { .. })) => {}
                other => panic!("{name}: a threadgroup of {} threads: {other:?}", most + 1),
            }
            let grids = device.core().limits.max_group_count[0];
            if let Some(past) = grids.checked_add(1) {
                // Each of a command no call above executed, a refused one among them.
                let too_many = |command: &IndirectComputeCommand| {
                    command.concurrent_dispatch_threadgroups([past, 1, 1], [1, 1, 1])
                };
                let one = ok(name, device.new_indirect_command_buffer(&descriptor(), 1));
                encode(name, &one, 0, Some(&state), Some(&scene), 4);
                ok(name, too_many(&ok(name, one.indirect_compute_command(0))));
                let counts = kind(e.execute_commands_in_buffer(&one, 0..1));
                assert_eq!(counts, IndirectCommandsKind::DispatchCounts, "{name}");
                encode(name, &four, 3, Some(&state), Some(&scene), 4);
                let command = ok(name, four.indirect_compute_command(3));
                ok(
                    name,
                    command.concurrent_dispatch_threadgroups([2, 1, 1], [1, 1, 1]),
                );
                ok(name, e.execute_commands_in_buffer(&four, 3..4));
                let behind = kind(too_many(&command));
                assert_eq!(behind, IndirectCommandsKind::StateAfterExecution, "{name}");
                println!("{name}: {past} threadgroups are refused");
            }

            // The encoder goes on.
            ok(name, e.execute_commands_in_buffer(&four, 0..1));
            e.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(scene.read()[..WORDS as usize], line(0, 4), "{name}");
            println!("{name}: what no execution can run is refused by its type");
        });
    }
}

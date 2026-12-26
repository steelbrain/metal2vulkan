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
//! - what an execution cannot run is refused by its type, and the encoder goes on: a buffer of the
//!   other kind, a range past the commands, no pipeline state, a state not made for commands, a
//!   kernel with a texture, a threadgroup of more threads than the state takes, and a grid of more
//!   threadgroups along an axis than the device takes, also where the command is given it behind
//!   the execution.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{dispatched, each_device, ran};
    use crate::tests::draw::on_device::{library, pass, stage, target, Buffers};
    use crate::tests::indirect::on_device::{commands, ok, words};
    use crate::{
        Buffer, ComputeCommandEncoder, ComputePipelineDescriptor, ComputePipelineState, Device,
        DispatchType, Error, Gap, IndirectCommandBuffer, IndirectCommandBufferDescriptor,
        IndirectCommandType, IndirectCommandsKind, IndirectComputeCommand, Library, PixelFormat,
        Refusal, Resource, ResourceUsage, TextureUsage,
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

    /// The counts of a held range lie in blocks of 5,458 commands (`HeldCounts::each`).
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

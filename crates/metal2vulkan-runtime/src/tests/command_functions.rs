//! What functions encode of an indirect command buffer's dispatches (`crate::command_functions`).
//!
//! - What two kernels encode joins: each size once, and the largest length of an index; the
//!   pipelines commands need are one for each size, the CPU's own among them, and one alone for a
//!   kernel that runs in tiles.
//! - A buffer keeps what functions encoded until the CPU resets every command of it while no
//!   command buffer that lets a function write it runs; a new size is refused while the GPU may
//!   still reach an execution encoded without it, and taken where the queue's order puts the
//!   function behind it.
//!
//! Under a device cfg, on every device of the cfg's kind, with the owned fixture
//! `engine/icb_sized_dispatches.ll`:
//!
//! - commands a kernel encodes at three sizes, some of partial threadgroups and one reset, run at
//!   their own sizes: under a kernel that reads its threadgroups, one the CPU encoded beside them,
//!   and over a range a buffer holds; from the command buffer of the encoding, a later one and
//!   another queue's.
//! - commands of one size run with no range kernel, and in tiles whatever size a kernel read.
//! - a kernel that sets no barrier adds none to an execution, and one that does orders its
//!   commands.
//! - what no execution can run is refused by its type: a size read by a kernel for one that
//!   observes it, and a dispatch of a kernel that encodes and declares no buffer.
//! - commands a kernel copies run with the buffers, the dispatch, the size and the pipeline state
//!   of their sources, whatever the CPU encoded of them before; of sources of two states each runs
//!   under its own, and reads back with it; a source's change before the commit is refused.
//! - commands a kernel encoded, read back through a buffer, hold what it encoded, their lengths and
//!   barriers those an execution runs them with; a second buffer the CPU encodes from the reading
//!   alone has the same records but for the tiles a grid is covered by, and runs alike.

use std::sync::Arc;

use metal2vulkan::pipeline::RuntimeFact;

use crate::command_functions::{Encoded, Named};
use crate::command_states::{set_length, CommandStates, Uncommitted};
use crate::{Error, Gap, IndirectCommandsKind};

/// What a kernel of these facts encodes.
fn encoded(facts: &[RuntimeFact]) -> Encoded {
    let mut named = Named::default();
    for &fact in facts {
        assert!(named.state(fact), "{fact:?}");
    }
    Encoded::of(&named)
}

/// A dispatch of threadgroups of `x` threads in a row, in threads where `threads`.
fn sized(x: u32, threads: bool) -> RuntimeFact {
    RuntimeFact::EncodedDispatch {
        size: Some([x, 1, 1]),
        threads,
    }
}

fn memory(length: u32) -> RuntimeFact {
    RuntimeFact::EncodedThreadgroupMemory {
        index: Some(0),
        length: Some(length),
    }
}

/// The kind of the refusal `answer` is.
fn kind<T: std::fmt::Debug>(answer: Result<T, Error>) -> IndirectCommandsKind {
    match answer {
        Err(Error::Unsupported(Gap::IndirectCommandBuffers { kind })) => kind,
        other => panic!("{other:?}"),
    }
}

#[test]
fn what_two_kernels_encode_joins_by_size_and_index() {
    let one = encoded(&[sized(8, false), sized(4, false), memory(16)]);
    let two = encoded(&[sized(4, true), memory(64), RuntimeFact::EncodedBarrier]);
    let both = one.joined(&two);
    assert!(two.joined(&one) == both);
    assert!(both.joined(&one) == both);
    assert!(both.barrier() && !one.barrier());
    assert!(!Named::default().state(RuntimeFact::CommandCopies));

    let states = CommandStates::of_dispatches(2, 1, true);
    let by = Uncommitted::of(0);
    states
        .dispatch(1, |own| (own.size, own.ragged) = (Some([2, 1, 1]), true))
        .expect("a dispatch");
    states.join(&by, &both).expect("a join");
    let runs = states.runs(&by, 0..2);
    // The command the CPU encoded none of holds the functions' alone.
    let sizes = |run: usize, tiles| {
        let run = &runs[run];
        let dispatches = run.dispatches().expect("a dispatch");
        let own = &dispatches.dispatched;
        let held = dispatches.encoded.as_ref().expect("what functions encode");
        let (runs, more) = held.runs(own, tiles, true, true);
        assert!(!more, "every size is named");
        for run in &runs {
            assert_eq!(run.lengths, [(0, 64)]);
        }
        let of = |run: &crate::command_states::Dispatched| (run.size.unwrap()[0], run.ragged);
        runs.iter().map(of).collect::<Vec<_>>()
    };
    assert_eq!(runs.len(), 2);
    assert_eq!(sizes(0, false), [(4, true), (8, false)]);
    assert_eq!(sizes(1, false), [(2, true), (4, true), (8, false)]);
    assert_eq!((sizes(0, true).len(), sizes(1, true).len()), (1, 1));

    // A size, or a length the kernel takes, found as the function ran.
    let own = &runs[1].dispatches().expect("a dispatch").dispatched;
    let read = encoded(&[RuntimeFact::EncodedDispatch {
        size: None,
        threads: false,
    }]);
    let runs = |read: &Encoded, tiles, memory, found| {
        let (runs, more) = read.runs(own, tiles, memory, found);
        (runs.len(), more)
    };
    // The CPU's own size is one the command may still have; the others the records say.
    assert_eq!(runs(&read, false, false, true), (1, true));
    assert_eq!(runs(&read, true, false, true), (1, false), "in tiles");
    // Of an execution ahead of the function.
    assert_eq!(runs(&read, false, false, false), (1, false));
    assert!(read.found() && !both.found());
    // One found of a grid in threads may be a size the function names for whole threadgroups.
    let read = encoded(&[
        sized(8, false),
        RuntimeFact::EncodedDispatch {
            size: None,
            threads: true,
        },
    ]);
    let own = crate::command_states::Dispatched {
        ragged: false,
        ..own.clone()
    };
    let ragged = |found| {
        let runs = read.runs(&own, false, false, found).0;
        runs.iter().map(|run| run.ragged).collect::<Vec<_>>()
    };
    assert_eq!(
        (ragged(true), ragged(false)),
        (vec![true; 2], vec![false; 2])
    );
    let read = encoded(&[RuntimeFact::EncodedThreadgroupMemory {
        index: Some(0),
        length: None,
    }]);
    assert_eq!(runs(&read, true, true, true), (0, true));
    assert_eq!(runs(&read, true, true, false), (1, false));
    assert_eq!(runs(&read, true, false, true), (1, false), "no memory");
    assert!(read.found());
    // Nor does a mesh draw's state take such a length; the others' are the largest of each index.
    assert_eq!(
        kind(read.known_lengths()),
        IndirectCommandsKind::EncodedSizes
    );
    both.known_lengths().expect("lengths the kernels name");
    let own = |length| {
        let mut own = own.clone();
        set_length(&mut own.lengths, length, 0);
        set_length(&mut own.lengths, 8, 2);
        own
    };
    assert_eq!(both.lengths(&own(32).lengths), [(0, 64), (2, 8)]);
    assert_eq!(both.lengths(&own(80).lengths), [(0, 80), (2, 8)]);
}

#[test]
fn a_buffer_keeps_its_sizes_until_the_cpu_resets_it_whole() {
    let states = CommandStates::of_dispatches(4, 1, true);
    let of = |x| encoded(&[sized(x, false)]);
    let first = Uncommitted::of(0);
    for x in 1..=40 {
        states.join(&first, &of(x)).expect("a size");
    }
    states.join(&first, &of(5)).expect("one it has");
    let held = || {
        let runs = states.runs(&Uncommitted::of(0), 0..4);
        let run = runs.first()?;
        let dispatches = run.dispatches().expect("a dispatch");
        let own = &dispatches.dispatched;
        let encoded = dispatches.encoded.as_ref().expect("what functions encode");
        Some(encoded.runs(own, false, false, true).0.len())
    };
    assert_eq!(held(), Some(40));
    // While the encoding command buffer runs, a reset takes nothing back, nor does one of some.
    states.reset(0..4);
    assert_eq!(held(), Some(40));
    let running = Arc::clone(&first.running);
    drop(first);
    states.reset(0..4);
    assert_eq!(held(), Some(40));
    drop(running);
    states.reset(1..4);
    assert_eq!(held(), Some(40));
    states.reset(0..4);
    assert_eq!(held(), None);
    states
        .join(&Uncommitted::of(0), &of(9))
        .expect("the first again");
    assert_eq!(held(), Some(1));
}

#[test]
fn a_size_an_execution_was_encoded_without_waits_for_it() {
    let of = |x| encoded(&[sized(x, false)]);
    let after = IndirectCommandsKind::StateAfterExecution;
    let states = || {
        let states = CommandStates::of_dispatches(4, 1, true);
        states.join(&Uncommitted::of(0), &of(4)).expect("a size");
        states
    };
    // An execution not yet committed: another command buffer's may run behind the function's, its
    // own runs before it.
    let held = states();
    let by = Uncommitted::of(0);
    held.runs(&by, 0..4);
    let other = Uncommitted::of(0);
    held.join(&other, &of(4)).expect("a size it has");
    assert_eq!(kind(held.join(&other, &of(8))), after);
    held.join(&by, &of(8)).expect("its own");
    held.join(&other, &of(8)).expect("the same");
    // One committed that runs with what is committed, whether the GPU has or not: it runs before
    // the function of any queue.
    let held = states();
    let by = Uncommitted::of(1);
    held.runs(&by, 0..4);
    let running = Arc::clone(&by.running);
    drop(by);
    held.join(&Uncommitted::of(2), &of(8)).expect("behind it");
    drop(running);
    held.join(&Uncommitted::of(2), &of(2)).expect("behind it");
}

#[test]
fn the_list_of_command_buffers_that_write_is_swept() {
    let states = CommandStates::of_dispatches(1, 1, true);
    let live = Uncommitted::of(0);
    states.runs(&live, 0..1);
    let mut most = 0;
    for _ in 0..1_000 {
        let by = Uncommitted::of(0);
        for _ in 0..3 {
            states.runs(&by, 0..1);
            states.join(&by, &Encoded::default()).expect("nothing");
        }
        most = most.max(states.writing());
    }
    assert!(most <= 32, "{most}");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::kind;
    use crate::tests::command::on_device::{
        dispatched_on, each_device, each_device_in_both_forms, ran,
    };
    use crate::tests::command_dispatch::on_device::{alike, encoded_from, read_back};
    use crate::tests::copy_over::on_device as copy_over;
    use crate::tests::draw::on_device::{bytes_of, library, stage, Buffers};
    use crate::tests::indirect::on_device::{commands, ok, words};
    use crate::tests::skips::other_form;
    use crate::{
        Buffer, CommandBuffer, CommandQueue, ComputePipelineDescriptor, ComputePipelineState,
        Device, DispatchType, Error, HeapRange, IndexClass, IndirectCommandBuffer,
        IndirectCommandBufferDescriptor, IndirectCommandType, IndirectCommandsKind, Library,
        MemoryClass, Metrics, RecordedDispatch, Resource, ResourceUsage, SharedEvent, StorageMode,
        TextureUsage,
    };
    use metal2vulkan::pipeline::IndirectDispatchLayout;
    use metal2vulkan_devtools::engine_dir;

    /// The words a command binds, from its own first on.
    const WORDS: usize = 32;
    const UNWRITTEN: u32 = 0xeeee_eeee;

    /// A command's plan: its grid's width, its choice, and its kind.
    type Plan = [u32; 3];
    const GROUPS: u32 = 0;
    const THREADS: u32 = 1;
    const RESET: u32 = 2;

    struct Scene {
        device: Device,
        queue: CommandQueue,
        library: Library,
        buffers: Buffers,
        commands: IndirectCommandBuffer,
        /// The argument buffer whose first word names the commands.
        argument: Buffer,
        out: Buffer,
    }

    /// Commands that inherit the encoder's state and bind a buffer and a threadgroup memory length
    /// of their own.
    fn descriptor() -> IndirectCommandBufferDescriptor {
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types = IndirectCommandType::CONCURRENT_DISPATCH
            | IndirectCommandType::CONCURRENT_DISPATCH_THREADS;
        d.inherit_pipeline_state = true;
        d.max_kernel_buffer_bind_count = 1;
        d.max_kernel_threadgroup_memory_bind_count = 1;
        d
    }

    impl Scene {
        /// `count` commands of [`descriptor`]; none on a device that makes no such buffer.
        fn new(name: &str, device: &Device, count: u32) -> Option<Scene> {
            Scene::of(name, device, &descriptor(), count)
        }

        /// The same, of `descriptor`.
        fn of(
            name: &str,
            device: &Device,
            descriptor: &IndirectCommandBufferDescriptor,
            count: u32,
        ) -> Option<Scene> {
            let commands = commands(name, device, descriptor, count)?;
            commands.reset(0..count).expect("a reset");
            let mut buffers = Buffers::new(device);
            let word: Vec<u8> = commands.gpu_resource_id().to_le_bytes().to_vec();
            let argument = buffers.of(device, &word);
            let unwritten = vec![UNWRITTEN; count as usize * WORDS];
            let out = buffers.of(device, &words(&unwritten));
            Some(Scene {
                device: device.clone(),
                queue: ok(name, device.new_command_queue(4)),
                library: library(&engine_dir().join("icb_sized_dispatches.ll")),
                buffers,
                commands,
                argument,
                out,
            })
        }

        fn state(&self, entry: &str) -> ComputePipelineState {
            let mut d = ComputePipelineDescriptor::new(stage(&self.library, entry));
            d.support_indirect_command_buffers = true;
            let device = &self.device;
            ok(
                entry,
                device.new_compute_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])),
            )
        }

        /// `entry` encodes a command of each of `plans`, on `queue`.
        fn encode(&mut self, name: &str, queue: &CommandQueue, entry: &str, plans: &[Plan]) {
            let words_of: Vec<u32> = plans.iter().flat_map(|&[x, y, z]| [x, y, z, 0]).collect();
            let plan = self.buffers.of(&self.device, &words(&words_of));
            let state = self.state(entry);
            dispatched_on(name, queue, &state, |e| {
                let commands = Resource::IndirectCommandBuffer(&self.commands);
                e.use_resource(commands, ResourceUsage::WRITE)?;
                e.set_buffer(Some(&self.argument), 0, 0)?;
                e.set_buffer(Some(&plan), 0, 1)?;
                e.set_buffer(Some(&self.out), 0, 2)?;
                e.dispatch_threads([plans.len() as u32, 1, 1], [1, 1, 1])
            });
        }

        /// The counters a run of every command under `entry` moved, over `range` where it names
        /// one.
        fn execute(&mut self, name: &str, entry: &str, range: Option<[u32; 2]>) -> [Metrics; 2] {
            let state = self.state(entry);
            self.execute_as(name, &state, range)
        }

        /// [`execute`](Self::execute), under `state`.
        fn execute_as(
            &mut self,
            name: &str,
            state: &ComputePipelineState,
            range: Option<[u32; 2]>,
        ) -> [Metrics; 2] {
            let held = range.map(|range| self.buffers.of(&self.device, &words(&range)));
            let before = self.device.counters().metrics();
            dispatched_on(name, &self.queue, state, |e| {
                let out = Resource::Buffer(&self.out);
                e.use_resource(out, ResourceUsage::READ | ResourceUsage::WRITE)?;
                match &held {
                    Some(held) => e.execute_commands_in_buffer_with_range(&self.commands, held, 0),
                    None => e.execute_commands_in_buffer(&self.commands, 0..self.commands.size()),
                }
            });
            [before, self.device.counters().metrics()]
        }

        /// The words of the output, which are then unwritten again.
        fn take(&self) -> Vec<u32> {
            let contents = self.out.contents().expect("a Shared buffer").cast::<u32>();
            let count = (self.out.length() / 4) as usize;
            // SAFETY: the buffer is alive and holds as many words, and no GPU work uses it.
            let held = unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), count) };
            let taken = held.to_vec();
            held.fill(UNWRITTEN);
            taken
        }
    }

    /// The first row `isd_sizes` leaves of a command of `plan`, in threadgroups of `side` threads a
    /// row.
    fn row([x, _, kind]: Plan, side: u32) -> Vec<u32> {
        let threads = match kind {
            GROUPS => x * side,
            THREADS => x,
            _ => 0,
        };
        (0..WORDS as u32)
            .map(|t| match t < threads {
                true => {
                    let (group, local) = (t / side, t % side);
                    10_000 * side.min(threads - group * side) + 100 * group + local
                }
                false => UNWRITTEN,
            })
            .collect()
    }

    /// The side `isd_encode` takes for `plan`.
    fn side([_, choice, _]: Plan) -> u32 {
        [4, 8, 2][choice.min(2) as usize]
    }

    #[test]
    fn every_device_runs_commands_at_the_sizes_a_kernel_gives_them() {
        const PLANS: [Plan; 6] = [
            [3, 0, GROUPS],
            [13, 1, THREADS],
            [9, 0, THREADS],
            [5, 0, RESET],
            [7, 2, GROUPS],
            [2, 1, GROUPS],
        ];
        each_device(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 6) else {
                return;
            };
            let queue = scene.queue.clone();
            scene.encode(name, &queue, "isd_encode", &PLANS);
            let rows = || PLANS.map(|plan| row(plan, side(plan)));
            scene.execute(name, "isd_sizes", None);
            assert_eq!(
                scene.take(),
                rows().concat(),
                "{name}: a later command buffer"
            );
            // The range a buffer holds.
            scene.execute(name, "isd_sizes", Some([1, 4]));
            let mut want = rows();
            (want[0], want[5]) = (vec![UNWRITTEN; WORDS], vec![UNWRITTEN; WORDS]);
            assert_eq!(scene.take(), want.concat(), "{name}: a held range");
            // One the CPU encodes beside them, of a size of its own.
            let command = ok(name, scene.commands.indirect_compute_command(3));
            let at = 3 * 4 * WORDS as u64;
            ok(name, command.set_kernel_buffer(Some(&scene.out), at, 0));
            ok(
                name,
                command.concurrent_dispatch_threadgroups([4, 1, 1], [5, 1, 1]),
            );
            scene.execute(name, "isd_sizes", None);
            let mut want = rows();
            want[3] = row([4, 0, GROUPS], 5);
            assert_eq!(scene.take(), want.concat(), "{name}: beside the CPU's");
            // Encoded again on another queue, a size it has.
            let other = ok(name, device.new_command_queue(1));
            scene.encode(name, &other, "isd_encode_one", &[[6, 0, THREADS]; 6]);
            scene.execute(name, "isd_sizes", None);
            let want = [(); 6].map(|()| row([6, 0, THREADS], 4)).concat();
            assert_eq!(scene.take(), want, "{name}: another queue's");
            // Under a state of 4 threads a threadgroup, which the size of 8 the kernel names too,
            // and the 5 the CPU gave a command once, are past.
            let small = PLANS.map(|[x, choice, kind]| [x, choice & 2, kind]);
            scene.encode(name, &queue, "isd_encode", &small);
            let mut d = ComputePipelineDescriptor::new(stage(&scene.library, "isd_sizes"));
            d.support_indirect_command_buffers = true;
            d.max_total_threads_per_threadgroup = Some(4);
            let state = ok(
                name,
                device.new_compute_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])),
            );
            scene.execute_as(name, &state, None);
            let want = small.map(|plan| row(plan, side(plan))).concat();
            assert_eq!(scene.take(), want, "{name}: a state of 4 threads");
            println!("{name}: each command ran at its own size");
        });
    }

    /// A command buffer of `queue` that runs every command of `scene` behind each value of `event`
    /// among `waits` and, for one that signals, before `signal`.
    fn executing(
        scene: &Scene,
        queue: &CommandQueue,
        event: &SharedEvent,
        (waits, signal): (&[u64], u64),
    ) -> CommandBuffer {
        let name = "an execution";
        let state = scene.state("isd_sizes");
        let command_buffer = ok(name, queue.command_buffer());
        for &value in waits {
            let waited = command_buffer.encode_wait_for_event(event.as_event(), value);
            ok(name, waited);
        }
        let mut e = ok(
            name,
            command_buffer.compute_command_encoder(DispatchType::Serial),
        );
        ok(name, e.set_compute_pipeline_state(&state));
        let out = Resource::Buffer(&scene.out);
        ok(
            name,
            e.use_resource(out, ResourceUsage::READ | ResourceUsage::WRITE),
        );
        let commands = &scene.commands;
        ok(
            name,
            e.execute_commands_in_buffer(commands, 0..commands.size()),
        );
        e.end_encoding();
        ok(
            name,
            command_buffer.encode_signal_event(event.as_event(), signal),
        );
        command_buffer
    }

    /// `command_buffer` runs `isd_encode`, which gives each command another size than 4.
    fn resizes(scene: &mut Scene, command_buffer: &CommandBuffer) -> Result<(), Error> {
        let plan = scene.buffers.of(&scene.device, &words(&[8, 1, THREADS, 0]));
        let state = scene.state("isd_encode");
        let mut e = ok(
            "a function",
            command_buffer.compute_command_encoder(DispatchType::Serial),
        );
        e.set_compute_pipeline_state(&state)?;
        let commands = Resource::IndirectCommandBuffer(&scene.commands);
        e.use_resource(commands, ResourceUsage::WRITE)?;
        e.set_buffer(Some(&scene.argument), 0, 0)?;
        e.set_buffer(Some(&plan), 0, 1)?;
        e.set_buffer(Some(&scene.out), 0, 2)?;
        e.dispatch_threads([1, 1, 1], [1, 1, 1])
    }

    /// A function gives a command a size it never had, behind an execution on another queue that it
    /// waits for: taken where the program's calls so far let the execution run, however far the GPU
    /// is, and each execution runs at its own size.
    #[test]
    fn every_device_takes_a_new_size_behind_what_runs_with_what_is_committed() {
        each_device(|name, _, device| {
            for finished in [false, true] {
                let Some(mut scene) = Scene::new(name, &device, 1) else {
                    return;
                };
                let queues = [(); 3].map(|()| ok(name, device.new_command_queue(4)));
                let event = ok(name, device.new_shared_event());
                scene.encode(name, &queues[0], "isd_encode_one", &[[8, 0, THREADS]]);
                let work = &device.core().work;
                if !finished {
                    work.pause();
                }
                let signals = ok(name, queues[2].command_buffer());
                ok(name, signals.encode_signal_event(event.as_event(), 1));
                let first = executing(&scene, &queues[0], &event, (&[1], 2));
                ok(name, first.commit());
                ok(name, signals.commit());
                if finished {
                    ok(name, first.wait_until_completed());
                    assert_eq!(scene.take(), row([8, 0, THREADS], 4), "{name}");
                }
                let second = ok(name, queues[1].command_buffer());
                ok(name, second.encode_wait_for_event(event.as_event(), 2));
                let taken = resizes(&mut scene, &second);
                if !finished {
                    work.resume();
                }
                ok(name, taken);
                ran(name, &second);
                if !finished {
                    assert_eq!(scene.take(), row([8, 0, THREADS], 4), "{name}");
                }
                scene.execute(name, "isd_sizes", None);
                assert_eq!(scene.take(), row([8, 1, THREADS], 8), "{name}");
            }
            println!("{name}: a size behind an execution of another queue is taken");
        });
    }

    /// A commit asks whether its commands are held by the head of each queue's list, not by a walk
    /// of all that waits there, whether it joins the list or goes on another queue.
    #[test]
    fn every_device_commits_beside_many_held_executions_without_a_walk_of_them() {
        const HELD: u64 = 60;
        each_device(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 1) else {
                return;
            };
            let queues = [(); 2].map(|()| ok(name, device.new_command_queue(HELD as u32 + 4)));
            let events = [(); 2].map(|()| ok(name, device.new_shared_event()));
            scene.encode(name, &queues[1], "isd_encode_one", &[[8, 0, THREADS]]);
            // What a commit of `first` looks at.
            let looks = |first: &CommandBuffer| {
                device.core().work.lock().walked.set(0);
                ok(name, first.commit());
                device.core().work.lock().walked.get()
            };
            let held: Vec<CommandBuffer> = (0..HELD)
                .map(|at| {
                    let first = executing(&scene, &queues[0], &events[0], (&[1], at + 2));
                    let looked = looks(&first);
                    // Itself, at the list's end, and the head's segments.
                    assert!(
                        (1..=4).contains(&looked),
                        "{name}: {looked} behind {at} held"
                    );
                    first
                })
                .collect();
            let beside = executing(&scene, &queues[1], &events[1], (&[], 1));
            let looked = looks(&beside);
            // Itself, the held list's head, its own segments and its end.
            assert!(
                (1..=6).contains(&looked),
                "{name}: {looked} beside {HELD} held"
            );
            ok(name, beside.wait_until_completed());
            events[0].set_signaled_value(1);
            for first in &held {
                ok(name, first.wait_until_completed());
            }
            assert_eq!(scene.take(), row([8, 0, THREADS], 4), "{name}");
            println!("{name}: a commit beside {HELD} held executions looks at the lists' heads");
        });
    }

    /// An execution committed that still waits for what the program has not committed or set may run
    /// behind what comes: a size a function gives that it was encoded without is refused.
    #[test]
    fn every_device_refuses_a_new_size_an_execution_that_waits_may_run_behind() {
        each_device(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 1) else {
                return;
            };
            let after = IndirectCommandsKind::StateAfterExecution;
            let queues = [(); 3].map(|()| ok(name, device.new_command_queue(4)));
            let fresh = |scene: &mut Scene| {
                scene.commands.reset(0..1).expect("a reset");
                scene.encode(name, &queues[0], "isd_encode_one", &[[8, 0, THREADS]]);
                ok(name, device.new_shared_event())
            };
            // A function that comes on `queue`.
            let takes = |scene: &mut Scene, queue: &CommandQueue| {
                resizes(scene, &ok(name, queue.command_buffer()))
            };
            let ends = |scene: &Scene, first: &CommandBuffer| {
                ok(name, first.wait_until_completed());
                assert_eq!(scene.take(), row([8, 0, THREADS], 4), "{name}");
            };

            // A value the host sets later.
            let event = fresh(&mut scene);
            let first = executing(&scene, &queues[0], &event, (&[1], 2));
            ok(name, first.commit());
            assert_eq!(
                kind(takes(&mut scene, &queues[1])),
                after,
                "{name}: the host's"
            );
            // In its own queue the function runs behind it, whatever it waits for.
            ok(name, takes(&mut scene, &queues[0]));
            event.set_signaled_value(1);
            ends(&scene, &first);

            // A signal committed, of a command buffer that itself waits for one that is not.
            let event = fresh(&mut scene);
            let other = ok(name, device.new_shared_event());
            let signals = ok(name, queues[2].command_buffer());
            ok(name, signals.encode_wait_for_event(other.as_event(), 1));
            ok(name, signals.encode_signal_event(event.as_event(), 1));
            ok(name, signals.commit());
            let first = executing(&scene, &queues[0], &event, (&[1], 2));
            ok(name, first.commit());
            assert_eq!(
                kind(takes(&mut scene, &queues[1])),
                after,
                "{name}: a signal's"
            );
            other.set_signaled_value(1);
            ok(name, takes(&mut scene, &queues[1]));
            ends(&scene, &first);

            // A wait behind the execution holds it nowhere.
            let event = fresh(&mut scene);
            let first = executing(&scene, &queues[0], &event, (&[], 1));
            ok(name, first.encode_wait_for_event(event.as_event(), 2));
            ok(name, first.commit());
            ok(name, takes(&mut scene, &queues[1]));
            event.set_signaled_value(2);
            ends(&scene, &first);

            // One of its own queue that took its place there before the execution's.
            let event = fresh(&mut scene);
            let before = ok(name, queues[0].command_buffer());
            ok(name, before.enqueue());
            let first = executing(&scene, &queues[0], &event, (&[], 1));
            ok(name, first.commit());
            let resized = resizes(&mut scene, &before);
            assert_eq!(kind(resized), after, "{name}: its place");
            assert_eq!(
                kind(takes(&mut scene, &queues[1])),
                after,
                "{name}: behind a place not committed"
            );
            ok(name, before.commit());
            ok(name, takes(&mut scene, &queues[1]));
            ends(&scene, &first);
            println!("{name}: a size an execution may run behind is refused");
        });
    }

    /// The encoding and the execution in one encoder, the threadgroup memory the larger one a
    /// kernel names.
    #[test]
    fn every_device_runs_commands_with_the_memory_a_kernel_gives_them() {
        each_device(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 2) else {
                return;
            };
            let queue = scene.queue.clone();
            scene.encode(
                name,
                &queue,
                "isd_encode_memory",
                &[[3, 0, GROUPS], [6, 1, THREADS]],
            );
            let zeros = scene.out.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, holds as many bytes, and no GPU work uses it.
            unsafe { std::ptr::write_bytes(zeros.as_ptr().cast::<u8>(), 0, 8 * WORDS) };
            scene.execute(name, "isd_count", None);
            let held = scene.take();
            assert_eq!(held[..4], [4, 4, 4, 0], "{name}");
            assert_eq!(held[WORDS..][..3], [4, 2, 0], "{name}");
            println!("{name}: each threadgroup counted its threads in the memory it was given");
        });
    }

    /// Six commands that each make one word three times it and one more: in order where the kernel
    /// that encoded them sets barriers, and with no barrier where none did.
    #[test]
    fn every_device_orders_the_commands_a_kernel_gives_barriers() {
        const N: usize = 6;
        each_device(|name, _, device| {
            let barriers = |[before, after]: [Metrics; 2]| after.barriers - before.barriers;
            let mut moved = Vec::new();
            for entry in ["isd_encode_one", "isd_encode_one", "isd_encode_ordered"] {
                let Some(mut scene) = Scene::new(name, &device, N as u32) else {
                    return;
                };
                let queue = scene.queue.clone();
                scene.encode(name, &queue, entry, &[[4, 0, THREADS]; N]);
                moved.push(barriers(scene.execute(name, "isd_step", None)));
                let held = scene.take();
                let step = |from: u32, times| {
                    (0..times).fold(from, |x: u32, _| x.wrapping_mul(3).wrapping_add(1))
                };
                match entry {
                    "isd_encode_ordered" => assert_eq!(held[0], step(UNWRITTEN, N), "{name}"),
                    _ => {
                        for at in 0..N {
                            assert_eq!(held[at * WORDS], step(UNWRITTEN, 1), "{name}: {at}");
                        }
                    }
                }
            }
            // The first is the device's first use of what an execution needs.
            let more = moved[2] - moved[1];
            assert_eq!(more, N as u64, "{name}: {moved:?}");
            println!("{name}: {N} commands ordered by {more} barriers, and by none without");
        });
    }

    /// Three kernels' commands: at three sizes and one reset, with threadgroup memory of two
    /// lengths, and with barriers. The CPU had encoded the first and the one a kernel resets: each
    /// reads as it was last encoded, at the kernel's size, with the length the kernel gave it or
    /// else the CPU's, and the one reset as a dispatch of nothing.
    #[test]
    fn every_device_reads_back_the_dispatches_a_kernel_encodes() {
        const PLANS: [Plan; 6] = [
            [3, 0, GROUPS],
            [13, 1, THREADS],
            [9, 0, THREADS],
            [5, 0, RESET],
            [7, 2, GROUPS],
            [2, 1, GROUPS],
        ];
        each_device(|name, _, device| {
            for (entry, plans, lengths, barrier) in [
                ("isd_encode", &PLANS[..], None, false),
                (
                    "isd_encode_memory",
                    &[[3, 0, GROUPS], [6, 1, THREADS]][..],
                    Some([16, 64]),
                    false,
                ),
                ("isd_encode_ordered", &[[4, 0, THREADS]; 3][..], None, true),
            ] {
                let what = format!("{name}: {entry}");
                let Some(mut scene) = Scene::new(name, &device, plans.len() as u32) else {
                    return;
                };
                for at in [0, 3u32] {
                    if at < scene.commands.size() {
                        let command = ok(name, scene.commands.indirect_compute_command(at));
                        ok(name, command.set_threadgroup_memory_length(32, 0));
                        ok(name, command.set_imageblock_size(4, 2));
                        ok(
                            name,
                            command.concurrent_dispatch_threads([9, 2, 1], [5, 1, 1]),
                        );
                    }
                }
                let queue = scene.queue.clone();
                scene.encode(name, &queue, entry, plans);
                let (bytes, read) = read_back(name, &device, &scene.commands);
                assert_eq!(read.len(), plans.len(), "{what}");
                for (at, (&[x, choice, kind], command)) in plans.iter().zip(&read).enumerate() {
                    let threads_per_threadgroup = match (entry, choice) {
                        ("isd_encode", 1) => [8, 1, 1],
                        ("isd_encode", 2) => [2, 2, 1],
                        _ => [4, 1, 1],
                    };
                    let whole = x % threads_per_threadgroup[0] == 0;
                    let groups = |x| RecordedDispatch::Threadgroups {
                        threadgroups_per_grid: [x, 1, 1],
                        threads_per_threadgroup,
                    };
                    let dispatch = match kind {
                        GROUPS => Some(groups(x)),
                        THREADS if whole => Some(groups(x / threads_per_threadgroup[0])),
                        THREADS => Some(RecordedDispatch::Threads {
                            threads_per_grid: [x, 1, 1],
                            threads_per_threadgroup,
                        }),
                        _ => Some(RecordedDispatch::Threadgroups {
                            threadgroups_per_grid: [0; 3],
                            threads_per_threadgroup: [5, 1, 1],
                        }),
                    };
                    assert_eq!(command.dispatch, dispatch, "{what}: command {at}");
                    let encoded = at == 0 || at == 3;
                    let size = if encoded { [4, 2] } else { [1, 1] };
                    assert_eq!(command.imageblock_size, size, "{what}: command {at}");
                    let length = match lengths {
                        _ if kind == RESET => 0,
                        Some(lengths) => lengths[at],
                        None if encoded => 32,
                        None => 0,
                    };
                    if kind != RESET {
                        let own = match entry {
                            "isd_encode_ordered" => 0,
                            _ => (at * WORDS * 4) as u64,
                        };
                        let own = Some(scene.out.gpu_address() + own);
                        assert_eq!(command.kernel_buffers, [own], "{what}: command {at}");
                    }
                    assert_eq!(command.threadgroup_memory_lengths, [length], "{what}: {at}");
                    assert_eq!(command.barrier, barrier, "{what}: command {at}");
                    assert!(command.compute_pipeline_state.is_none(), "{what}: {at}");
                }
                let again = encoded_from(name, &device, &descriptor(), &[&scene.out], &read);
                let (words, reread) = read_back(name, &device, &again);
                // A kernel covers a grid by other tiles than the CPU does, which run it alike, and
                // its reset leaves the region of a dispatch of nothing, which none reads.
                let layout = IndirectDispatchLayout::new(1).expect("a layout");
                let layout = layout.with_lengths(1);
                let tiles = [(layout.counts(true), 16), (layout.region(true), 32)];
                let unread = |at: u32| {
                    let (command, at) = (at / layout.stride(), at % layout.stride());
                    let reset = plans[command as usize][2] == RESET;
                    let region = (layout.region(false), if reset { 32 } else { 0 });
                    (tiles.into_iter().chain([region]))
                        .any(|(of, len)| (of..of + len).contains(&at))
                };
                let other: Vec<_> = (0u32..)
                    .zip(bytes.chunks(4).zip(words.chunks(4)))
                    .filter(|&(at, (own, again))| own != again && !unread(4 * at))
                    .collect();
                assert!(
                    other.is_empty(),
                    "{what}: words of the second buffer: {other:x?}"
                );
                for (own, other) in read.iter().zip(&reread) {
                    alike(&what, own, other);
                }
                if entry == "isd_encode" {
                    scene.commands = again;
                    scene.execute(name, "isd_sizes", None);
                    let want = PLANS.map(|plan| row(plan, side(plan))).concat();
                    assert_eq!(scene.take(), want, "{what}: the second buffer runs alike");
                }
            }
            println!("{name}: a kernel's dispatches read back and encoded again are the same");
        });
    }

    /// Commands of sizes a kernel reads: the ones of a size its fellows name run where the call is,
    /// and the others once the CPU has read their records, each once.
    #[test]
    fn every_device_runs_commands_at_the_sizes_a_kernel_reads() {
        const READ: [Plan; 6] = [
            [3, 5, GROUPS],
            [13, 6, THREADS],
            [2, 4, GROUPS],
            [0, 7, GROUPS],
            [9, 6, THREADS],
            [2, 5, GROUPS],
        ];
        each_device(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 6) else {
                return;
            };
            let queue = scene.queue.clone();
            let moved = |[before, after]: [Metrics; 2]| {
                (
                    after.indirect_state_trips - before.indirect_state_trips,
                    after.indirect_deferred_executions - before.indirect_deferred_executions,
                    after.indirect_state_runs - before.indirect_state_runs,
                )
            };
            // A kernel that runs in tiles takes any size.
            scene.encode(name, &queue, "isd_encode_read", &READ);
            let tiles = moved(scene.execute(name, "isd_step", None));
            assert_eq!(tiles, (0, 0, 1), "{name}: in tiles");
            let held = scene.take();
            let stepped = UNWRITTEN.wrapping_mul(3).wrapping_add(1);
            for (at, [x, ..]) in READ.into_iter().enumerate() {
                let want = if x == 0 { UNWRITTEN } else { stepped };
                assert_eq!(held[at * WORDS], want, "{name}: command {at}");
            }
            // One that observes it.
            let rows = || READ.map(|plan| row(plan, plan[1]));
            let read = moved(scene.execute(name, "isd_sizes", None));
            assert_eq!(scene.take(), rows().concat(), "{name}: each once");
            assert_eq!((read.0, read.1), (1, 1), "{name}: one wait");
            // The range a buffer holds.
            scene.execute(name, "isd_sizes", Some([1, 4]));
            let mut want = rows();
            (want[0], want[5]) = (vec![UNWRITTEN; WORDS], vec![UNWRITTEN; WORDS]);
            assert_eq!(scene.take(), want.concat(), "{name}: a held range");
            // Beside sizes another kernel names: `isd_step` tells how often a command ran.
            scene.encode(
                name,
                &queue,
                "isd_encode",
                &READ.map(|[x, _, kind]| [x, 1, kind]),
            );
            let named = moved(scene.execute(name, "isd_sizes", None));
            let want = READ.map(|plan| row(plan, 8)).concat();
            assert_eq!(scene.take(), want, "{name}: sizes that are named");
            assert_eq!(
                (named.0, named.1),
                (1, 1),
                "{name}: which only the records say"
            );
            println!("{name}: each command ran once, at the size a kernel read");
        });
    }

    /// Commands that inherit the encoder's buffers, of a size a kernel reads and of one it names,
    /// each execution with what the encoder had bound at its call: a buffer it binds another over
    /// behind the call, and at another offset; and beside them a command first encoded behind the
    /// call that executes it.
    #[test]
    fn every_device_runs_commands_with_what_the_encoder_bound_at_the_call() {
        const READ: [Plan; 2] = [[3, 5, GROUPS], [2, 6, GROUPS]];
        each_device(|name, _, device| {
            let mut d = descriptor();
            d.inherit_buffers = true;
            let Some(mut scene) = Scene::of(name, &device, &d, 5) else {
                return;
            };
            let queue = scene.queue.clone();
            scene.encode(name, &queue, "isd_encode_read", &READ);
            let state = scene.state("isd_sizes");
            let step = scene.state("isd_step");
            let at = |command: usize| (4 * WORDS * command) as u64;
            let deferred = |m: Metrics| (m.indirect_state_trips, m.indirect_deferred_executions);
            let before = deferred(device.counters().metrics());
            let command_buffer = ok(name, queue.command_buffer());
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&state));
            for command in 0..3u32 {
                let out = at(command as usize);
                ok(name, e.set_buffer(Some(&scene.out), out, 0));
                let own = command.min(1);
                ok(
                    name,
                    e.execute_commands_in_buffer(&scene.commands, own..own + 1),
                );
            }
            // What comes behind them reads what they wrote.
            ok(name, e.set_compute_pipeline_state(&step));
            ok(name, e.set_buffer(Some(&scene.out), at(2), 0));
            ok(name, e.dispatch_threads([1, 1, 1], [1, 1, 1]));
            ok(name, e.set_compute_pipeline_state(&state));
            // One of no dispatch yet.
            ok(name, e.set_buffer(Some(&scene.out), at(3), 0));
            ok(name, e.execute_commands_in_buffer(&scene.commands, 3..4));
            ok(name, e.set_buffer(None, 0, 0));
            e.end_encoding();
            let late = ok(name, scene.commands.indirect_compute_command(3));
            ok(
                name,
                late.concurrent_dispatch_threadgroups([2, 1, 1], [7, 1, 1]),
            );
            drop(state);
            ran(name, &command_buffer);
            assert!(
                command_buffer.take_refused_executions().is_empty(),
                "{name}"
            );
            let mut want = [
                row(READ[0], 5),
                row(READ[1], 6),
                row(READ[1], 6),
                row([2, 0, GROUPS], 7),
                vec![UNWRITTEN; WORDS],
            ];
            want[2][0] = want[2][0] * 3 + 1;
            assert_eq!(scene.take(), want.concat(), "{name}");
            let after = deferred(device.counters().metrics());
            assert_eq!(after.1 - before.1, 4, "{name}: each left at its call");
            assert_eq!(after.0 - before.0, 1, "{name}: one wait");
            println!("{name}: each execution ran with what was bound at its call");
        });
    }

    /// Sizes a kernel reads, of commands executed on a device where two heap placements share their
    /// bytes: no execution is left for the commit there, and each runs behind what its encoder
    /// recorded so far, at every command's own size, with what the encoder had bound at its call.
    /// The commands write one of the two, a buffer, behind a write of the other, a texture, that is
    /// written again and read behind them.
    #[test]
    fn every_device_runs_the_sizes_a_kernel_reads_beside_placements_that_share_bytes() {
        const READ: [Plan; 2] = [[3, 5, GROUPS], [2, 6, GROUPS]];
        each_device(|name, _, device| {
            let mut d = descriptor();
            d.inherit_buffers = true;
            let Some(mut scene) = Scene::of(name, &device, &d, 2) else {
                return;
            };
            let mut d = copy_over::descriptor();
            d.storage_mode = StorageMode::Private;
            let len = ok(name, device.heap_texture_size_and_align(&d))
                .size
                .max(1024);
            let block = ok(name, device.take_block(MemoryClass::Private, len));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len,
            };
            ok(name, device.grant_indices(IndexClass::Texture, 4096, 1));
            let texture = ok(name, device.new_heap_texture(&d, Some(4096), heap, 0));
            let placed = ok(name, device.new_heap_buffer(heap, 0, len));
            assert!(device.core().heap_ids.any_linked(), "{name}: they overlap");
            let texels = [1, 2].map(copy_over::texels);
            let from = (texels.each_ref()).map(|texels| copy_over::plain(name, &device, texels));
            let scratch = copy_over::plain(name, &device, &copy_over::texels(0));

            let queue = scene.queue.clone();
            scene.encode(name, &queue, "isd_encode_read", &READ);
            let state = scene.state("isd_sizes");
            let range = scene.buffers.of(&device, &words(&[1, 1]));
            let out = scene.buffers.of(&device, &words(&[0; 3 * WORDS]));
            let at = |row: usize| (4 * WORDS * row) as u64;
            let counted = |m: Metrics| (m.indirect_state_trips, m.indirect_deferred_executions);
            let before = counted(device.counters().metrics());
            let command_buffer = ok(name, queue.command_buffer());
            copy_over::blit(&command_buffer, &from[0], &texture);
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&state));
            ok(name, e.set_buffer(Some(&placed), at(0), 0));
            ok(name, e.execute_commands_in_buffer(&scene.commands, 0..1));
            ok(name, e.set_buffer(Some(&placed), at(1), 0));
            ok(name, e.execute_commands_in_buffer(&scene.commands, 1..2));
            ok(name, e.set_buffer(Some(&placed), at(2), 0));
            let ranged = e.execute_commands_in_buffer_with_range(&scene.commands, &range, 0);
            ok(name, ranged);
            ok(name, e.set_buffer(None, 0, 0));
            e.end_encoding();
            let mut e = ok(name, command_buffer.blit_command_encoder());
            ok(
                name,
                e.copy_from_buffer_to_buffer(&placed, 0, &out, 0, at(3)),
            );
            e.end_encoding();
            copy_over::blit(&command_buffer, &from[1], &texture);
            copy_over::blit(&command_buffer, &texture, &scratch);
            drop(state);
            ran(name, &command_buffer);
            let after = counted(device.counters().metrics());
            assert_eq!(
                after.0 - before.0,
                3,
                "{name}: each waits behind the encoder's part"
            );
            assert_eq!(after.1 - before.1, 0, "{name}: none left for the commit");
            // What no command wrote is the texture's before it, which no program may read.
            let want = [row(READ[0], 5), row(READ[1], 6), row(READ[1], 6)].concat();
            for (at, (held, want)) in bytes_of(&out).chunks(4).zip(want).enumerate() {
                let held = u32::from_le_bytes(held.try_into().expect("4 bytes"));
                assert!(
                    want == UNWRITTEN || held == want,
                    "{name}: word {at}: {held}, {want}"
                );
            }
            assert_eq!(
                copy_over::image(name, &scratch),
                texels[1],
                "{name}: the texture behind them"
            );
        });
    }

    /// Sizes a kernel reads, of commands that write a buffer a texture lies over in an image of its
    /// own (`crate::over`): the texture is written before them and read behind them, in one command
    /// buffer, so its texels are in the buffer when the commands run, and theirs in the texture when
    /// it is read.
    #[test]
    fn every_device_runs_the_sizes_a_kernel_reads_over_a_texture_s_buffer() {
        const READ: [Plan; 2] = [[3, 5, GROUPS], [2, 6, GROUPS]];
        each_device_in_both_forms(|name, _, device| {
            for managed in [false, true] {
                if managed && device.core().unified_memory() {
                    other_form(name, "unified memory: no copy of a Managed buffer");
                    continue;
                }
                let Some(mut scene) = Scene::new(name, &device, 2) else {
                    return;
                };
                let index = 4096 + u32::from(managed);
                ok(name, device.grant_indices(IndexClass::Texture, index, 1));
                let of = (TextureUsage::RENDER_TARGET, managed);
                let (_cpu, buffer, texture) = copy_over::copied_at(name, &device, of, index);
                let texels = copy_over::texels(3);
                let from = copy_over::plain(name, &device, &texels);
                let scratch = copy_over::plain(name, &device, &copy_over::texels(0));
                scene.out = buffer;
                let queue = scene.queue.clone();
                scene.encode(name, &queue, "isd_encode_read", &READ);
                let state = scene.state("isd_sizes");
                let command_buffer = ok(name, queue.command_buffer());
                copy_over::fill_with(&command_buffer, &scene.out, 0xee);
                copy_over::blit(&command_buffer, &from, &texture);
                let mut e = ok(
                    name,
                    command_buffer.compute_command_encoder(DispatchType::Serial),
                );
                ok(name, e.set_compute_pipeline_state(&state));
                let out = Resource::Buffer(&scene.out);
                let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                ok(name, e.use_resource(out, usage));
                ok(name, e.execute_commands_in_buffer(&scene.commands, 0..2));
                e.end_encoding();
                copy_over::blit(&command_buffer, &texture, &scratch);
                ran(name, &command_buffer);
                let mut want = vec![0xee; copy_over::LEN as usize];
                let pitch = copy_over::pitch(&device);
                copy_over::lay(&mut want, &texels, 0, pitch);
                let wrote = [row(READ[0], 5), row(READ[1], 6)].concat();
                for (held, wrote) in want.chunks_mut(4).zip(wrote) {
                    if wrote != UNWRITTEN {
                        held.copy_from_slice(&wrote.to_le_bytes());
                    }
                }
                let rows = copy_over::rows(&want, 0, pitch);
                assert_eq!(
                    copy_over::image(name, &scratch),
                    rows,
                    "{name}: managed {managed}"
                );
                if !managed {
                    assert!(bytes_of(&scene.out) == want, "{name}: the buffer's bytes");
                }
            }
        });
    }

    #[test]
    fn every_device_refuses_what_a_kernel_encodes_that_no_execution_can_run() {
        each_device(|name, _, device| {
            let Some(scene) = Scene::new(name, &device, 2) else {
                return;
            };
            let queue = scene.queue.clone();
            let command_buffer = ok(name, queue.command_buffer());
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            // No buffer declared.
            let many = scene.state("isd_encode_many");
            ok(name, e.set_compute_pipeline_state(&many));
            ok(name, e.set_buffer(Some(&scene.argument), 0, 0));
            ok(name, e.set_buffer(Some(&scene.out), 0, 1));
            ok(name, e.set_buffer(Some(&scene.out), 0, 2));
            let undeclared = kind(e.dispatch_threads([1, 1, 1], [1, 1, 1]));
            let wanted = IndirectCommandsKind::UndeclaredCommands;
            assert_eq!(undeclared, wanted, "{name}");
            let commands = Resource::IndirectCommandBuffer(&scene.commands);
            ok(name, e.use_resource(commands, ResourceUsage::WRITE));
            e.end_encoding();
            println!("{name}: what a kernel encodes that no execution can run is refused");
        });
    }

    /// The command buffer of a kernel that copies command `copies[t][1]` of `from` over command
    /// `copies[t][0]` of `into`, not yet committed; `into` is declared where `declares`.
    fn copying(
        scene: &mut Scene,
        (into, from): (&IndirectCommandBuffer, &IndirectCommandBuffer),
        copies: &[[u32; 2]],
        declares: bool,
    ) -> (CommandBuffer, Result<(), Error>) {
        let copier = library(&engine_dir().join("icb_command_copies.ll"));
        let state = ok(
            "the copying kernel",
            scene.device.new_compute_pipeline_state(
                &ComputePipelineDescriptor::new(stage(&copier, "icb_copies_compute")),
                |samplers| Ok(vec![0; samplers.len()]),
            ),
        );
        let ids = [into, from]
            .map(|of| of.gpu_resource_id().to_le_bytes())
            .concat();
        let ids = scene.buffers.of(&scene.device, &ids);
        let plan = scene
            .buffers
            .of(&scene.device, &words(copies.as_flattened()));
        let command_buffer = ok("a copy", scene.queue.command_buffer());
        let mut e = ok(
            "a copy",
            command_buffer.compute_command_encoder(DispatchType::Serial),
        );
        let made = (|| {
            e.set_compute_pipeline_state(&state)?;
            e.use_resource(Resource::IndirectCommandBuffer(from), ResourceUsage::READ)?;
            if declares {
                e.use_resource(Resource::IndirectCommandBuffer(into), ResourceUsage::WRITE)?;
            }
            e.set_buffer(Some(&ids), 0, 0)?;
            e.set_buffer(Some(&plan), 0, 1)?;
            e.dispatch_threads([copies.len() as u32, 1, 1], [1, 1, 1])
        })();
        e.end_encoding();
        (command_buffer, made)
    }

    #[test]
    fn every_device_runs_the_commands_a_kernel_copies() {
        const PLANS: [(Plan, u32); 4] = [
            ([3, 0, GROUPS], 4),
            ([13, 0, THREADS], 5),
            ([2, 0, GROUPS], 6),
            ([9, 0, THREADS], 3),
        ];
        each_device(|name, _, device| {
            let mut d = descriptor();
            d.inherit_pipeline_state = false;
            let Some(mut scene) = Scene::new(name, &device, 4) else {
                return;
            };
            let states = [(); 2].map(|()| scene.state("isd_sizes"));
            let Some(from) = commands(name, &device, &d, 4) else {
                return;
            };
            let Some(into) = commands(name, &device, &d, 3) else {
                return;
            };
            let place = |commands: &IndirectCommandBuffer, at: u32, own: &ComputePipelineState| {
                let ([x, _, kind], side) = PLANS[at as usize];
                let command = commands.indirect_compute_command(at)?;
                command.set_compute_pipeline_state(own)?;
                command.set_kernel_buffer(Some(&scene.out), u64::from(at) * 4 * WORDS as u64, 0)?;
                match kind {
                    GROUPS => command.concurrent_dispatch_threadgroups([x, 1, 1], [side, 1, 1]),
                    _ => command.concurrent_dispatch_threads([x, 1, 1], [side, 1, 1]),
                }
            };
            for at in 0..4 {
                ok(name, place(&from, at, &states[0]));
            }
            // One the copy writes over, of a size and a place of its own.
            ok(name, place(&into, 2, &states[0]));

            // No buffer to write declared.
            let (_, made) = copying(&mut scene, (&into, &from), &[[0, 3]], false);
            assert_eq!(
                kind(made),
                IndirectCommandsKind::UndeclaredCommands,
                "{name}"
            );

            let (command_buffer, made) =
                copying(&mut scene, (&into, &from), &[[0, 3], [2, 1]], true);
            ok(name, made);
            // The copy reads its sources as they were: another size is refused until its commit.
            let command = ok(name, from.indirect_compute_command(1));
            let changed = kind(command.concurrent_dispatch_threads([1, 1, 1], [7, 1, 1]));
            assert_eq!(changed, IndirectCommandsKind::StateAfterExecution, "{name}");
            ran(name, &command_buffer);
            ok(
                name,
                command.concurrent_dispatch_threads([1, 1, 1], [7, 1, 1]),
            );

            let execute = |scene: &Scene| {
                let command_buffer = ok(name, scene.queue.command_buffer());
                let mut e = ok(
                    name,
                    command_buffer.compute_command_encoder(DispatchType::Serial),
                );
                let out = Resource::Buffer(&scene.out);
                ok(name, e.use_resource(out, ResourceUsage::WRITE));
                let made = e.execute_commands_in_buffer(&into, 0..3);
                e.end_encoding();
                ran(name, &command_buffer);
                made
            };
            ok(name, execute(&scene));
            let want = (0..4).map(|at| match PLANS[at] {
                (plan, side) if at == 1 || at == 3 => row(plan, side),
                _ => vec![UNWRITTEN; WORDS],
            });
            let want: Vec<u32> = want.flatten().collect();
            assert_eq!(scene.take(), want, "{name}: the copies");
            let (_, read) = read_back(name, &device, &into);
            for at in [0, 2] {
                let state = read[at].compute_pipeline_state.as_ref();
                assert!(
                    state.is_some_and(|state| state.is(&states[0])),
                    "{name}: {at}"
                );
            }

            // A source of another state beside them, copied too: each command runs under its own,
            // which its record names.
            let command = ok(name, from.indirect_compute_command(0));
            ok(name, command.set_compute_pipeline_state(&states[1]));
            let (command_buffer, made) =
                copying(&mut scene, (&into, &from), &[[1, 2], [0, 0]], true);
            ok(name, made);
            ran(name, &command_buffer);
            ok(name, execute(&scene));
            let want = (0..4).map(|at| match PLANS[at] {
                (plan, side) if at != 3 => row(plan, side),
                _ => vec![UNWRITTEN; WORDS],
            });
            let want: Vec<u32> = want.flatten().collect();
            assert_eq!(scene.take(), want, "{name}: copies of two states");
            let (_, read) = read_back(name, &device, &into);
            for (at, own) in [1, 0, 0].into_iter().enumerate() {
                let state = read[at].compute_pipeline_state.as_ref();
                assert!(
                    state.is_some_and(|state| state.is(&states[own])),
                    "{name}: {at}"
                );
            }
            println!("{name}: a kernel's copies of commands run as their sources do");
        });
    }
}

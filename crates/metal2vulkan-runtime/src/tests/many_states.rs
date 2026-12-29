//! An execution of an indirect command buffer's dispatches of which a kernel gave each one of many
//! pipeline states (`crate::deferred::Words`), under a device cfg on every device of the cfg's kind,
//! with the owned fixture `shader_programs/named_states.ll`:
//!
//! - Each command runs under its own state, over the whole buffer, a part of it and a range a buffer
//!   holds, as it does where the states are few enough for each to be dispatched
//!   ([`in_place`](crate::deferred::in_place)). Of many, the executions behind one write wait once,
//!   those behind the next once more; of few, and of many over a few commands alone, none.
//! - A command buffer committed behind it on its queue finds what it wrote, and one of another queue,
//!   with such an execution of its own, runs to its end while it waits.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::deferred::STATES_IN_PLACE;
    use crate::tests::command::on_device::{each_device, finished, ran, shared_event};
    use crate::tests::draw::on_device::{library, stage, Buffers};
    use crate::tests::indirect::on_device::{commands, ok, words};
    use crate::{
        Buffer, CommandBuffer, CommandBufferStatus, ComputeCommandEncoder,
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType,
        IndirectCommandBuffer, IndirectCommandBufferDescriptor, IndirectCommandType, Library,
        Resource, ResourceUsage,
    };
    use metal2vulkan_devtools::fixtures_dir;

    /// The states the kernel gives its commands in turn, each adding a number of its own.
    const USED: [&str; 4] = ["ns_first", "ns_second", "ns_third", "ns_fourth"];
    const COMMANDS: u32 = 64;

    fn state(device: &Device, library: &Library, entry: &str) -> ComputePipelineState {
        let mut d = ComputePipelineDescriptor::new(stage(library, entry));
        d.support_indirect_command_buffers = true;
        let made = device.new_compute_pipeline_state(&d, |s| Ok(vec![0; s.len()]));
        ok(entry, made)
    }

    /// The kernel's state, and the states the program asked for their IDs: the four the kernel gives,
    /// and others.
    struct States<'a> {
        device: &'a Device,
        library: &'a Library,
        encode: ComputePipelineState,
        asked: Vec<ComputePipelineState>,
    }

    impl<'a> States<'a> {
        fn new(device: &'a Device, library: &'a Library) -> States<'a> {
            let of = |entry: &str| state(device, library, entry);
            States {
                device,
                library,
                encode: of("ns_encode"),
                asked: Vec::from(USED.map(of)),
            }
        }

        /// Asks until `many` are asked.
        fn ask(&mut self, many: usize) {
            while self.asked.len() < many {
                self.asked.push(state(self.device, self.library, USED[0]));
            }
            assert!((self.asked.iter()).all(|state| state.gpu_resource_id() != 0));
        }
    }

    /// Commands a kernel gives their states, and what they write: a word each.
    struct Chosen {
        commands: IndirectCommandBuffer,
        held: Buffer,
        out: Buffer,
    }

    impl Chosen {
        /// None on a device that makes no such commands.
        fn new(name: &str, states: &States<'_>, buffers: &mut Buffers) -> Option<Chosen> {
            let device = states.device;
            let mut d = IndirectCommandBufferDescriptor::new();
            d.command_types = IndirectCommandType::CONCURRENT_DISPATCH;
            d.max_kernel_buffer_bind_count = 1;
            let commands = commands(name, device, &d, COMMANDS)?;
            ok(name, commands.reset(0..COMMANDS));
            let ids = std::iter::once(commands.gpu_resource_id()).chain(
                states.asked[..USED.len()]
                    .iter()
                    .map(|s| s.gpu_resource_id()),
            );
            let held: Vec<u8> = ids.flat_map(u64::to_le_bytes).collect();
            Some(Chosen {
                commands,
                held: buffers.of(device, &held),
                out: buffers.of(device, &words(&[0; COMMANDS as usize])),
            })
        }

        /// The kernel in an encoder of `command_buffer`, then `body` in another.
        fn encode(
            &self,
            name: &str,
            command_buffer: &CommandBuffer,
            states: &States<'_>,
            body: impl FnOnce(&mut ComputeCommandEncoder, &IndirectCommandBuffer),
        ) {
            let encoder = || {
                let serial = DispatchType::Serial;
                ok(name, command_buffer.compute_command_encoder(serial))
            };
            let mut e = encoder();
            ok(name, e.set_compute_pipeline_state(&states.encode));
            let commands = Resource::IndirectCommandBuffer(&self.commands);
            ok(name, e.use_resource(commands, ResourceUsage::WRITE));
            ok(name, e.set_buffer(Some(&self.held), 0, 0));
            ok(name, e.set_buffer(Some(&self.out), 0, 1));
            ok(name, e.dispatch_threads([COMMANDS, 1, 1], [8, 1, 1]));
            e.end_encoding();
            let mut e = encoder();
            let used = ResourceUsage::READ | ResourceUsage::WRITE;
            ok(name, e.use_resource(Resource::Buffer(&self.out), used));
            body(&mut e, &self.commands);
            e.end_encoding();
        }
    }

    /// The words of `buffer`, one for each command, which nothing writes any more.
    fn left(buffer: &Buffer) -> Vec<u32> {
        let left = buffer.contents().expect("a Shared buffer").cast::<u32>();
        (0..COMMANDS as usize)
            // SAFETY: the buffer holds a word for each command, and nothing runs.
            .map(|at| unsafe { left.add(at).read_unaligned() })
            .collect()
    }

    fn trips(device: &Device) -> u64 {
        device.counters().metrics().indirect_state_trips
    }

    #[test]
    fn every_device_runs_each_command_under_its_own_of_many_states() {
        let library = library(&fixtures_dir().join("shader_programs/named_states.ll"));
        each_device(|name, _, device| {
            let mut states = States::new(&device, &library);
            let mut buffers = Buffers::new(&device);
            let range = buffers.of(&device, &words(&[7, 20]));
            let queue = ok(name, device.new_command_queue(2));
            for many in [STATES_IN_PLACE, STATES_IN_PLACE + 1] {
                states.ask(many);
                let Some(chosen) = Chosen::new(name, &states, &mut buffers) else {
                    return;
                };
                let before = trips(&device);
                let command_buffer = ok(name, queue.command_buffer());
                for _ in 0..2 {
                    chosen.encode(name, &command_buffer, &states, |e, commands| {
                        ok(name, e.execute_commands_in_buffer(commands, 0..COMMANDS));
                        ok(name, e.execute_commands_in_buffer(commands, 5..11));
                        let held = e.execute_commands_in_buffer_with_range(commands, &range, 0);
                        ok(name, held);
                    });
                }
                ran(name, &command_buffer);
                let waits = 2 * u64::from(many > STATES_IN_PLACE);
                assert_eq!(trips(&device) - before, waits, "{name}: {many}");
                let want: Vec<u32> = (0..COMMANDS)
                    .map(|at| {
                        let part = u32::from((5..11).contains(&at));
                        let held = u32::from((7..27).contains(&at));
                        2 * (1 + part + held) * (at % 4 + 1)
                    })
                    .collect();
                assert_eq!(left(&chosen.out), want, "{name}: {many}");

                let before = trips(&device);
                let command_buffer = ok(name, queue.command_buffer());
                chosen.encode(name, &command_buffer, &states, |e, commands| {
                    ok(name, e.execute_commands_in_buffer(commands, 5..11));
                });
                ran(name, &command_buffer);
                assert_eq!(trips(&device), before, "{name}: {many} over six commands");
                let more = |at: u32| u32::from((5..11).contains(&at)) * (at % 4 + 1);
                let want: Vec<u32> = (0..).zip(want).map(|(at, was)| was + more(at)).collect();
                assert_eq!(left(&chosen.out), want, "{name}: {many} over six commands");
            }
        });
    }

    #[test]
    fn every_device_keeps_a_queue_s_order_behind_such_an_execution_and_holds_up_no_other_queue() {
        let library = library(&fixtures_dir().join("shader_programs/named_states.ll"));
        each_device(|name, _, device| {
            let mut states = States::new(&device, &library);
            states.ask(STATES_IN_PLACE + 1);
            let mut buffers = Buffers::new(&device);
            let [Some(own), Some(other)] =
                [(); 2].map(|()| Chosen::new(name, &states, &mut buffers))
            else {
                return;
            };
            let want: Vec<u32> = (0..COMMANDS).map(|at| at % 4 + 1).collect();
            let every = |e: &mut ComputeCommandEncoder, commands: &IndirectCommandBuffer| {
                ok(name, e.execute_commands_in_buffer(commands, 0..COMMANDS));
            };
            let before = trips(&device);
            let queues = [(); 2].map(|()| ok(name, device.new_command_queue(4)));
            let event = shared_event(&device);

            // Two of one queue, the first behind an event: the second copies what it writes.
            let first = ok(name, queues[0].command_buffer());
            ok(name, first.encode_wait_for_event(event.as_event(), 1));
            own.encode(name, &first, &states, every);
            ok(name, first.commit());
            let copy = buffers.of(&device, &words(&[9; COMMANDS as usize]));
            let second = ok(name, queues[0].command_buffer());
            let mut blit = ok(name, second.blit_command_encoder());
            let length = 4 * u64::from(COMMANDS);
            ok(
                name,
                blit.copy_from_buffer_to_buffer(&own.out, 0, &copy, 0, length),
            );
            blit.end_encoding();
            ok(name, second.commit());

            // One of the other queue runs meanwhile.
            let beside = ok(name, queues[1].command_buffer());
            other.encode(name, &beside, &states, every);
            ran(name, &beside);
            assert_eq!(left(&other.out), want, "{name}: the other queue's");
            assert_eq!(trips(&device) - before, 2, "{name}: one each");
            for waiting in [&first, &second] {
                assert_ne!(waiting.status(), CommandBufferStatus::Completed, "{name}");
            }

            event.set_signaled_value(1);
            finished(name, &second);
            finished(name, &first);
            assert_eq!([first.error(), second.error()], [None, None], "{name}");
            assert_eq!(left(&copy), want, "{name}: what the second found");
            assert_eq!(left(&own.out), want, "{name}");
        });
    }
}

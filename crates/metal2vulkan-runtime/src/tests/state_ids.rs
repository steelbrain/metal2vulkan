//! The numbers pipeline states have as their `gpuResourceID` (`crate::state_ids`).
//!
//! - A grant of a list, in any order and with gaps, is each number of it once, and none where one
//!   is 0, past `i32::MAX`, held or twice in the list; the runtime's own numbers lie past every
//!   grant and never come again, and a granted one is free as its holder drops.
//!
//! Under a device cfg, on every device of the cfg's kind:
//!
//! - a compute and a render state of a program made again have the numbers they are given, a kernel
//!   that finds one in bytes gives a command its state by it, and the command reads back with the
//!   state;
//! - a command that names a state that is gone runs nothing, though another state is left, and reads
//!   back with the number alone;
//! - a number is refused for as long as a handle, a command of an indirect command buffer, what reads
//!   commands back or a command buffer in flight holds its state, and free after that;
//! - a state that has a number, or is not made for commands, takes none, and answers it back;
//! - with one state alive, the numbers of the commands a kernel gives states are compared where the
//!   process granted some or a state is gone, and where neither is, or the CPU gave the states, an
//!   execution records what it did.

use crate::state_ids::{give, grant, PipelineStateId, StateId};
use crate::{Error, PipelineStateIdCause, Refusal};
use PipelineStateIdCause::{OutOfRange, Taken};

/// What rules out the number `id`, for which `answer` is refused.
#[track_caller]
fn why<T>(answer: Result<T, Error>, id: u64) -> PipelineStateIdCause {
    match answer.err() {
        Some(Error::Refused(Refusal::PipelineStateId { id: of, cause })) => {
            assert_eq!(of, id);
            cause
        }
        other => panic!("{id}: {other:?}"),
    }
}

#[test]
fn a_number_is_one_holders_and_the_runtimes_own_never_come_again() {
    // Past those of the states of other tests in the process.
    const FROM: u64 = 1 << 20;
    let first = StateId::default();
    assert_eq!(first.word(), first.word());
    let held = u64::from(first.word());
    assert_eq!(why(grant(&[FROM, held]), held), Taken);
    let list = [FROM + 900, FROM + 7, FROM + 8];
    let granted = grant(&list).expect("a list with gaps");
    assert_eq!(
        granted.iter().map(PipelineStateId::id).collect::<Vec<_>>(),
        list
    );
    // None of a list one of which is refused.
    for (list, id, cause) in [
        ([FROM + 1, 0], 0, OutOfRange),
        ([FROM + 1, 1 << 31], 1 << 31, OutOfRange),
        ([FROM + 1, u64::MAX], u64::MAX, OutOfRange),
        ([FROM + 1, FROM + 1], FROM + 1, Taken),
        ([FROM + 1, FROM + 7], FROM + 7, Taken),
    ] {
        assert_eq!(why(grant(&list), id), cause, "{list:?}");
    }
    // Every number of a list no state took comes free as its answers are dropped.
    let unused = [FROM + 1, FROM + 2, FROM + 3];
    drop(grant(&unused).expect("numbers no grant took"));
    drop(grant(&unused).expect("the same again"));
    assert!(grant(&[]).expect("no list").is_empty());

    let own = StateId::default();
    assert!(u64::from(own.word()) > FROM + 900, "past every grant");
    let mut granted = granted.into_iter();
    let given = StateId::default();
    given
        .give(granted.next().expect("a number"))
        .expect("a number");
    assert_eq!(u64::from(given.word()), FROM + 900);
    let more = granted.next().expect("a number");
    let back = given.give(more).expect_err("a second number");
    assert_eq!((given.word(), back.id()), ((FROM + 900) as u32, FROM + 7));
    let of_none = give(None, back).expect_err("a state made for no commands");
    let id = of_none.id.id();
    assert_eq!(
        why(Err::<(), _>(of_none.error()), id),
        PipelineStateIdCause::Unflagged
    );
    // Given back, it is granted still, until it is dropped.
    assert_eq!(why(grant(&[FROM + 7]), FROM + 7), Taken);
    drop(of_none.id);
    let again = grant(&[FROM + 7]).expect("free");
    assert_eq!(why(grant(&[FROM + 900]), FROM + 900), Taken);
    drop(given);
    drop(grant(&[FROM + 900]).expect("free"));
    let last = own.word();
    drop((own, again));
    assert!(StateId::default().word() > last, "never again");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::{why, Taken};
    use crate::tests::command::on_device::{dispatched_on, each_device, finished, within};
    use crate::tests::command_dispatch::on_device::read_back;
    use crate::tests::draw::on_device::{library, stage, Buffers};
    use crate::tests::indirect::on_device::{commands, ok, words};
    use crate::{
        Buffer, CommandQueue, ComputePipelineDescriptor, ComputePipelineState, Device,
        DispatchType, IndirectCommandBuffer, IndirectCommandBufferDescriptor, IndirectCommandType,
        Library, PipelineStateIdCause, RenderPipelineDescriptor, Resource, ResourceUsage,
    };
    use metal2vulkan_devtools::engine_dir;

    /// Numbers past those of other tests in the process.
    const FROM: u64 = 1 << 22;
    const UNWRITTEN: u32 = 0xeeee_eeee;

    fn state(
        name: &str,
        device: &Device,
        of: (&Library, &str),
        flagged: bool,
    ) -> ComputePipelineState {
        let (library, entry) = of;
        let mut d = ComputePipelineDescriptor::new(stage(library, entry));
        d.support_indirect_command_buffers = flagged;
        ok(
            name,
            device.new_compute_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])),
        )
    }

    struct Scene<'a> {
        name: &'a str,
        device: &'a Device,
        queue: CommandQueue,
        buffers: Buffers,
        /// `irw_encode_dispatch`, which gives command 0 the state its argument buffer names.
        encodes: ComputePipelineState,
        commands: IndirectCommandBuffer,
        out: Buffer,
    }

    /// The kernels of the tests: those that encode and mark, and the one that answers sizes.
    fn libraries() -> [Library; 2] {
        ["icb_routed_writes.ll", "icb_sized_dispatches.ll"]
            .map(|file| library(&engine_dir().join(file)))
    }

    /// A buffer of one dispatch, reset; none where the device has no indirect command buffers.
    fn one_dispatch(name: &str, device: &Device) -> Option<IndirectCommandBuffer> {
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types = IndirectCommandType::CONCURRENT_DISPATCH;
        d.inherit_pipeline_state = false;
        d.max_kernel_buffer_bind_count = 1;
        let commands = commands(name, device, &d, 1)?;
        commands.reset(0..1).expect("a reset");
        Some(commands)
    }

    impl<'a> Scene<'a> {
        fn new(name: &'a str, device: &'a Device, routed: &Library) -> Option<Scene<'a>> {
            let mut buffers = Buffers::new(device);
            Some(Scene {
                commands: one_dispatch(name, device)?,
                out: buffers.of(device, &words(&[UNWRITTEN; 32])),
                name,
                device,
                queue: ok(name, device.new_command_queue(4)),
                buffers,
                encodes: state(name, device, (routed, "irw_encode_dispatch"), false),
            })
        }

        /// The first words of what command 0 leaves, once the kernel gave it the state of `id`.
        fn ran(&mut self, id: u64) -> [u32; 5] {
            let contents = self.out.contents().expect("a Shared buffer").cast::<u32>();
            // SAFETY: the buffer is alive and holds as many words, and no GPU work uses it.
            let held = unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), 5) };
            held.fill(UNWRITTEN);
            let table = [self.commands.gpu_resource_id(), id].map(u64::to_le_bytes);
            let table = self.buffers.of(self.device, &table.concat());
            dispatched_on(self.name, &self.queue, &self.encodes, |e| {
                let commands = Resource::IndirectCommandBuffer(&self.commands);
                e.use_resource(commands, ResourceUsage::WRITE)?;
                e.set_buffer(Some(&table), 0, 0)?;
                e.set_buffer(Some(&self.out), 0, 1)?;
                e.dispatch_threads([1, 1, 1], [1, 1, 1])
            });
            self.barriers(&self.commands);
            std::array::from_fn(|at| held[at])
        }

        /// Executes command 0 of `commands` and answers the barriers this recorded: the kernel that
        /// compares numbers has one behind it.
        fn barriers(&self, commands: &IndirectCommandBuffer) -> u64 {
            let before = self.device.counters().metrics().other_barriers;
            dispatched_on(self.name, &self.queue, &self.encodes, |e| {
                let out = Resource::Buffer(&self.out);
                e.use_resource(out, ResourceUsage::READ | ResourceUsage::WRITE)?;
                e.execute_commands_in_buffer(commands, 0..1)
            });
            self.device.counters().metrics().other_barriers - before
        }
    }

    #[test]
    fn every_device_runs_a_kernels_commands_by_the_numbers_states_are_given() {
        each_device(|name, _, device| {
            let [routed, sized] = libraries();
            let Some(mut scene) = Scene::new(name, &device, &routed) else {
                return;
            };

            // The list first, one of it no state's.
            let ids = [FROM + 30, FROM + 2, FROM + 9, FROM + 4];
            let granted = ok(name, device.grant_pipeline_state_ids(&ids));
            let [mark, sizes, drawn, spare] = granted.try_into().expect("four numbers");
            let marks = state(name, &device, (&routed, "irw_mark"), true);
            ok(
                name,
                marks
                    .set_gpu_resource_id(mark)
                    .map_err(|refused| refused.error()),
            );
            let sized = state(name, &device, (&sized, "isd_sizes"), true);
            ok(
                name,
                sized
                    .set_gpu_resource_id(sizes)
                    .map_err(|refused| refused.error()),
            );
            let mut d = RenderPipelineDescriptor::new(stage(&routed, "irw_vertex"));
            d.support_indirect_command_buffers = true;
            d.rasterization_enabled = false;
            let draws = ok(
                name,
                device.new_render_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])),
            );
            ok(
                name,
                draws
                    .set_gpu_resource_id(drawn)
                    .map_err(|refused| refused.error()),
            );
            assert_eq!(marks.gpu_resource_id(), ids[0], "{name}");
            assert_eq!(sized.gpu_resource_id(), ids[1], "{name}");
            assert_eq!(draws.gpu_resource_id(), ids[2], "{name}");

            let marked = [0x100, 0x101, 0x102, 0x103, UNWRITTEN];
            assert_eq!(scene.ran(ids[0]), marked, "{name}");
            assert_eq!(
                scene.ran(ids[1]),
                [40_000, 40_001, 40_002, 40_003, UNWRITTEN],
                "{name}"
            );
            let read = || read_back(name, &device, &scene.commands).1;
            let held = read();
            assert!(
                (held[0].compute_pipeline_state.as_ref()).is_some_and(|state| state.is(&sized)),
                "{name}"
            );
            assert_eq!(held[0].compute_pipeline_state_id, ids[1], "{name}");

            // One state's end, what read it back holding it still.
            drop(sized);
            let taken = |id| why(device.grant_pipeline_state_ids(&[id]), id);
            assert_eq!(taken(ids[1]), Taken, "{name}: read back");
            drop(held);
            within("the state's number", || {
                device.grant_pipeline_state_ids(&[ids[1]]).is_ok()
            });
            let held = read();
            assert!(held[0].compute_pipeline_state.is_none(), "{name}");
            assert_eq!(held[0].compute_pipeline_state_id, ids[1], "{name}: gone");
            assert_eq!(scene.ran(ids[1]), [UNWRITTEN; 5], "{name}: a gone state's");
            assert_eq!(scene.ran(ids[0]), marked, "{name}: the one left");

            // A command the CPU gives a state holds it, until it is reset.
            let command = ok(name, scene.commands.indirect_compute_command(0));
            ok(name, command.set_compute_pipeline_state(&marks));
            drop(marks);
            assert_eq!(taken(ids[0]), Taken, "{name}: a command's");
            ok(name, scene.commands.reset(0..1));
            within("the command's state's number", || {
                device.grant_pipeline_state_ids(&[ids[0]]).is_ok()
            });
            let held = read_back(name, &device, &scene.commands).1;
            assert!(held[0].compute_pipeline_state.is_none(), "{name}");
            assert_eq!(held[0].compute_pipeline_state_id, 0, "{name}: never set");

            // So does a render command.
            let mut d = IndirectCommandBufferDescriptor::new();
            d.command_types = IndirectCommandType::DRAW;
            d.inherit_pipeline_state = false;
            let drawing = ok(name, device.new_indirect_command_buffer(&d, 1));
            let command = ok(name, drawing.indirect_render_command(0));
            ok(name, command.set_render_pipeline_state(&draws));
            drop(draws);
            assert_eq!(taken(ids[2]), Taken, "{name}: a render command's");
            drop((command, drawing));
            within("the render command's state's number", || {
                device.grant_pipeline_state_ids(&[ids[2]]).is_ok()
            });

            // And a command buffer that has not completed.
            let again = ok(name, device.grant_pipeline_state_ids(&[ids[0]])).remove(0);
            let marks = state(name, &device, (&routed, "irw_mark"), true);
            ok(
                name,
                marks
                    .set_gpu_resource_id(again)
                    .map_err(|refused| refused.error()),
            );
            let command_buffer = ok(name, scene.queue.command_buffer());
            let made = command_buffer.compute_command_encoder(DispatchType::Serial);
            let mut e = ok(name, made);
            ok(name, e.set_compute_pipeline_state(&marks));
            ok(name, e.set_buffer(Some(&scene.out), 0, 0));
            ok(name, e.dispatch_threads([4, 1, 1], [4, 1, 1]));
            e.end_encoding();
            drop(marks);
            assert_eq!(taken(ids[0]), Taken, "{name}: not committed");
            let core = device.core();
            core.work.pause();
            ok(name, command_buffer.commit());
            assert_eq!(taken(ids[0]), Taken, "{name}: in flight");
            core.work.resume();
            finished(name, &command_buffer);
            within("the command buffer's state's number", || {
                device.grant_pipeline_state_ids(&[ids[0]]).is_ok()
            });

            // The runtime's own, past every grant, and no state's second.
            let own = state(name, &device, (&routed, "irw_mark"), true);
            assert!(own.gpu_resource_id() > ids[0], "{name}");
            let back = own
                .set_gpu_resource_id(spare)
                .expect_err("a state with a number");
            assert_eq!(
                why(Err::<(), _>(back.error()), ids[3]),
                PipelineStateIdCause::Numbered,
                "{name}"
            );
            let id = own.gpu_resource_id();
            assert_eq!(scene.ran(id), marked, "{name}: a state of its own number");
            let back = (scene.encodes.set_gpu_resource_id(back.id)).expect_err("not for commands");
            let refused = why(Err::<(), _>(back.error()), ids[3]);
            assert_eq!(refused, PipelineStateIdCause::Unflagged, "{name}");
            assert_eq!(scene.encodes.gpu_resource_id(), 0, "{name}");
            println!("{name}: a kernel's commands run by the numbers states are given");
        });
    }

    #[test]
    fn every_device_compares_the_numbers_of_a_kernels_commands_alone() {
        each_device(|name, _, device| {
            crate::state_ids::forget_grants_for_test();
            let [routed, _] = libraries();
            let Some(mut scene) = Scene::new(name, &device, &routed) else {
                return;
            };
            let marks = state(name, &device, (&routed, "irw_mark"), true);
            let id = marks.gpu_resource_id();
            let marked = [0x100, 0x101, 0x102, 0x103, UNWRITTEN];
            let cpus = one_dispatch(name, &device).expect("as the scene's");
            let command = ok(name, cpus.indirect_compute_command(0));
            ok(name, command.set_compute_pipeline_state(&marks));
            ok(name, command.set_kernel_buffer(Some(&scene.out), 0, 0));
            ok(
                name,
                command.concurrent_dispatch_threads([4, 1, 1], [4, 1, 1]),
            );
            assert_eq!(scene.ran(id), marked, "{name}");
            let plain = [scene.barriers(&scene.commands), scene.barriers(&cpus)];

            // A list granted: the numbers of a kernel's commands alone are read.
            let granted = ok(name, device.grant_pipeline_state_ids(&[FROM << 1]));
            assert_eq!(scene.ran(id), marked, "{name}: granted");
            let granted_now = [scene.barriers(&scene.commands), scene.barriers(&cpus)];
            assert_eq!(granted_now, [plain[0] + 1, plain[1]], "{name}: granted");
            drop(granted);
            crate::state_ids::forget_grants_for_test();
            let again = [scene.barriers(&scene.commands), scene.barriers(&cpus)];
            assert_eq!(again, plain, "{name}: no grant");

            // Nor without one, until a state whose number the program has is gone.
            let gone = state(name, &device, (&routed, "irw_mark"), true);
            let number = gone.gpu_resource_id();
            drop(gone);
            within("the state's end", || {
                device.grant_pipeline_state_ids(&[number]).is_ok()
            });
            crate::state_ids::forget_grants_for_test();
            let gone = [scene.barriers(&scene.commands), scene.barriers(&cpus)];
            assert_eq!(gone, [plain[0] + 1, plain[1]], "{name}: gone");
            assert_eq!(scene.ran(id), marked, "{name}: gone");
            println!("{name}: the numbers of a kernel's commands alone are compared");
        });
    }
}

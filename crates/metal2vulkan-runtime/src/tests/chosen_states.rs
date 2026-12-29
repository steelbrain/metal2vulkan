//! Executions of an indirect command buffer's draws whose pipeline states a kernel chose
//! (`crate::render_encoder::chosen_states`), under a device cfg on every device of the cfg's kind,
//! with the owned fixture `shader_programs/indirect_draw_states.ll`:
//!
//! - 1,024 commands of states taken in turn, one adding to the target what the next subtracts, leave
//!   what their draws direct leave: the commands run in their order, whatever their states.
//! - An execution of commands nothing wrote since the last waits for nothing more; one behind another
//!   write does. Commands whose states the CPU set wait for none.
//! - The calls return before the GPU chose: one behind an event the program signals once they did, and
//!   a commit, block nothing.
//! - What the encoder held for the execution, its inline bytes among it, is what the execution draws
//!   with, whatever other command buffers take and give back while it waits.
//! - A pass of multisampled and depth attachments it neither loads nor stores, drawn on both sides of
//!   the execution, holds what the pass uncut does.
//! - Two executions of one encoder that begin at one command and differ in length each run their own
//!   range, where Metal runs one with the other's length.
//! - A visibility mode counts the draws of an execution with those of the pass around it.
//! - What cannot be drawn is refused by its type: at the call, a pass of a target of two planes, and in
//!   the running, an execution of a state of another format than the pass's, whole, beside which the
//!   rest of the pass draws.
//! - A program that lets go of everything behind the commit ends the device once the execution ran.
//! - While the pipeline of a state a kernel chose is made, what other queues committed runs, an
//!   execution of such a state on another queue among it, and the queue's own order holds; and a
//!   device let go of meanwhile ends once the make did.
//! - Commands whose states the CPU set draw with them beside ones a kernel gives others, though the
//!   records name the CPU's only from the kernel's declaration or a copy on: set before it, behind it
//!   up to the commit, by another thread meanwhile, copied from another buffer, and reset; and set or
//!   reset since, before a command buffer with no kernel. The records of a buffer that neither meets
//!   name none.
//! - The words of a state the program let go of draw nothing, and the runtime keeps none alive.
//! - A command read back tells its state's number, whoever set it, and one a kernel gave tells it
//!   with no state once the program let go of that, in a copy of the commands too, until a reset.
//! - The device holds no more after 200 executions than after 100: drawn under a visibility mode,
//!   of commands that draw nothing, and refused.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{
        fill, finished, ran, shared_event, within, Arena, Busy,
    };
    use crate::tests::draw::on_device::{
        bytes_of, library, pass, read, stage, state, target, write, Buffers, SIDE,
    };
    use crate::tests::indirect::on_device::{commands, each_form, kernel, ok, words};
    use crate::tests::later::rounds_hold_alike;
    use crate::{
        ColorAttachmentDescriptor, CommandBuffer, CommandBufferStatus, CommandQueue,
        CompareFunction, ComputePipelineState, DepthStencilDescriptor, Device, DispatchType, Error,
        Gap, IndexClass, IndirectCommandBuffer, IndirectCommandBufferDescriptor,
        IndirectCommandType, Library, LoadAction, MemoryClass, PixelFormat, PrimitiveType,
        RefusedExecution, RenderCommandEncoder, RenderPassDescriptor, RenderPipelineDescriptor,
        RenderPipelineState, Resource, ResourceUsage, ScissorRect, StorageMode, StoreAction,
        Texture, TextureDescriptor, TextureType, TextureUsage, TriangleFillMode,
        VisibilityResultMode, VisibilityResultType, YCbCrMatrix, YCbCrRange,
    };
    use metal2vulkan::metal::{
        BlendFactor, BlendOperation, ColorWriteMask, PrimitiveTopologyClass,
    };
    use metal2vulkan_devtools::fixtures_dir;
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::{Duration, Instant};

    /// A plan's words that name no state: the command reset, and left as it is.
    const RESET: u32 = u32::MAX;
    const LEFT: u32 = u32::MAX - 1;

    /// The colour of a state's target: what the draws leave there, clamped to 0 and 1, the order of
    /// states that add and of ones that subtract decides.
    fn blended(format: PixelFormat, operation: BlendOperation) -> ColorAttachmentDescriptor {
        let mut color = ColorAttachmentDescriptor::new(format);
        color.blending_enabled = true;
        color.source_rgb_blend_factor = BlendFactor::One;
        color.destination_rgb_blend_factor = BlendFactor::One;
        color.rgb_blend_operation = operation;
        color.source_alpha_blend_factor = BlendFactor::One;
        color.destination_alpha_blend_factor = BlendFactor::One;
        color.alpha_blend_operation = operation;
        color
    }

    struct Scene {
        device: Device,
        queue: CommandQueue,
        library: Library,
        kernel: ComputePipelineState,
        buffers: Buffers,
        commands: IndirectCommandBuffer,
        states: Vec<RenderPipelineState>,
    }

    /// The descriptors of the four states of passes of `samples`, with a depth attachment where
    /// `depth`: add, subtract, and two that write a channel or two as they are.
    fn descriptors(
        library: &Library,
        samples: u32,
        depth: Option<PixelFormat>,
    ) -> [RenderPipelineDescriptor; 4] {
        let format = PixelFormat::RGBA8Unorm;
        let masked = |mask| {
            let mut color = ColorAttachmentDescriptor::new(format);
            color.write_mask = mask;
            color
        };
        [
            blended(format, BlendOperation::Add),
            blended(format, BlendOperation::ReverseSubtract),
            masked(ColorWriteMask::RED),
            masked(ColorWriteMask::GREEN | ColorWriteMask::ALPHA),
        ]
        .map(|color| {
            let mut d = RenderPipelineDescriptor::new(stage(library, "ids_vertex"));
            d.fragment = Some(stage(library, "ids_fragment"));
            d.color_attachments[0] = Some(color);
            d.support_indirect_command_buffers = true;
            d.raster_sample_count = samples;
            d.depth_format = depth;
            d
        })
    }

    impl Scene {
        /// `count` commands, reset, whose buffers are the encoder's; none on a device that makes no
        /// such buffer.
        fn new(name: &str, device: &Device, count: u32) -> Option<Scene> {
            Scene::of(name, device, count, 1, None)
        }

        fn of(
            name: &str,
            device: &Device,
            count: u32,
            samples: u32,
            depth: Option<PixelFormat>,
        ) -> Option<Scene> {
            let mut d = IndirectCommandBufferDescriptor::new();
            d.command_types = IndirectCommandType::DRAW;
            d.inherit_buffers = true;
            let commands = commands(name, device, &d, count)?;
            commands.reset(0..count).expect("a reset");
            let library = library(&fixtures_dir().join("shader_programs/indirect_draw_states.ll"));
            let states = descriptors(&library, samples, depth);
            Some(Scene {
                device: device.clone(),
                queue: ok(name, device.new_command_queue(16)),
                kernel: kernel(name, device, &library, "ids_encode"),
                states: (states.iter()).map(|d| state(name, device, d)).collect(),
                library,
                buffers: Buffers::sized(device, 1 << 20),
                commands,
            })
        }

        /// Dispatches the kernel in `command_buffer`: command `i` takes the state `plan[i]` names of
        /// `states`.
        fn choose(
            &mut self,
            name: &str,
            command_buffer: &CommandBuffer,
            states: &[RenderPipelineState],
            plan: &[u32],
        ) {
            let mut held = [0u64; 9];
            held[0] = self.commands.gpu_resource_id();
            for (into, state) in held[1..].iter_mut().zip(states) {
                *into = state.gpu_resource_id();
            }
            let held: Vec<u8> = held.iter().flat_map(|id| id.to_le_bytes()).collect();
            let held = self.buffers.of(&self.device, &held);
            let plan_words = self.buffers.of(&self.device, &words(plan));
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&self.kernel));
            let commands = Resource::IndirectCommandBuffer(&self.commands);
            ok(name, e.use_resource(commands, ResourceUsage::WRITE));
            ok(name, e.set_buffer(Some(&held), 0, 0));
            ok(name, e.set_buffer(Some(&plan_words), 0, 1));
            ok(
                name,
                e.dispatch_threads([plan.len() as u32, 1, 1], [1, 1, 1]),
            );
            e.end_encoding();
        }

        /// A command buffer of the scene's queue.
        fn begun(&self) -> CommandBuffer {
            self.queue.command_buffer().expect("a command buffer")
        }

        /// Another buffer, whose commands the CPU gave the states of `plan`.
        fn own(&self, name: &str, plan: &[u32]) -> IndirectCommandBuffer {
            let mut d = IndirectCommandBufferDescriptor::new();
            d.command_types = IndirectCommandType::DRAW;
            d.inherit_buffers = true;
            let own = self
                .device
                .new_indirect_command_buffer(&d, plan.len() as u32);
            let own = ok(name, own);
            for (at, &chosen) in (0u32..).zip(plan) {
                let command = ok(name, own.indirect_render_command(at));
                let state = &self.states[chosen as usize];
                ok(name, command.set_render_pipeline_state(state));
                ok(name, command.draw_primitives(TRIANGLE, 0, 3, 1, at));
            }
            own
        }

        /// The commands of `plan` drawn direct.
        fn direct(&self, name: &str, e: &mut RenderCommandEncoder, plan: &[u32]) {
            for (at, &chosen) in (0u32..).zip(plan) {
                if let Some(state) = self.states.get(chosen as usize) {
                    ok(name, e.set_render_pipeline_state(state));
                    ok(name, e.draw_primitives(TRIANGLE, 0, 3, 1, at));
                }
            }
        }

        /// The texels of a pass over a cleared target that `body` draws.
        fn drawn(&self, name: &str, body: impl FnOnce(&mut RenderCommandEncoder)) -> Vec<u8> {
            let color = target(
                &self.device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let command_buffer = self.begun();
            pass_of(name, &command_buffer, &pass(&color, None), body);
            ran(name, &command_buffer);
            read(&color, 4)
        }
    }

    const TRIANGLE: PrimitiveType = PrimitiveType::Triangle;

    /// The pass `d` of `command_buffer`, whose fragment functions read a number `body` may set again.
    fn pass_of(
        name: &str,
        command_buffer: &CommandBuffer,
        d: &RenderPassDescriptor,
        body: impl FnOnce(&mut RenderCommandEncoder),
    ) {
        let mut e = ok(name, command_buffer.render_command_encoder(d));
        ok(name, e.set_fragment_bytes(&7u32.to_le_bytes(), 0));
        body(&mut e);
        e.end_encoding();
    }

    fn execute(name: &str, e: &mut RenderCommandEncoder, commands: &IndirectCommandBuffer) {
        ok(
            name,
            e.execute_commands_in_buffer(commands, 0..commands.size()),
        );
    }

    fn trips(device: &Device) -> u64 {
        device.counters().metrics().indirect_state_trips
    }

    #[test]
    fn every_device_draws_the_commands_of_the_states_a_kernel_chose_in_their_order() {
        const N: u32 = 1024;
        let turns: Vec<u32> = (0..N).map(|at| at % 2).collect();
        // Runs of one state, of all four, with commands reset and ones that draw nothing.
        let mixed: Vec<u32> = (0..N)
            .map(|at| match (at / 3).wrapping_mul(2_654_435_761) >> 29 {
                4 => RESET,
                other => other % 4,
            })
            .collect();
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, N) else {
                return;
            };
            let states = scene.states.clone();
            for (what, plan) in [("in turn", &turns), ("mixed", &mixed)] {
                let what = format!("{name}: {what}");
                let command_buffer = scene.begun();
                scene.choose(&what, &command_buffer, &states, plan);
                ran(&what, &command_buffer);
                let before = trips(&device);
                let drew = scene.drawn(&what, |e| execute(&what, e, &scene.commands));
                assert_eq!(trips(&device) - before, 1, "{what}");
                let want = scene.drawn(&what, |e| scene.direct(&what, e, plan));
                assert_eq!(drew, want, "{what}");
                // The order decides: the same draws the other way around leave other texels.
                let mut other = plan.clone();
                other.reverse();
                assert_ne!(want, scene.drawn(&what, |e| scene.direct(&what, e, &other)));
                // A range of them, one the call names and one a buffer holds.
                let range = scene.buffers.of(&device, &words(&[17, 500]));
                let part = |e: &mut RenderCommandEncoder| {
                    let commands = &scene.commands;
                    ok(&what, e.execute_commands_in_buffer(commands, 17..517));
                };
                let held = |e: &mut RenderCommandEncoder| {
                    let commands = &scene.commands;
                    ok(
                        &what,
                        e.execute_commands_in_buffer_with_range(commands, &range, 0),
                    );
                };
                let within: Vec<u32> = (0..517)
                    .map(|at| if at < 17 { RESET } else { plan[at] })
                    .collect();
                let want = scene.drawn(&what, |e| scene.direct(&what, e, &within));
                assert_eq!(scene.drawn(&what, part), want, "{what}: a range");
                assert_eq!(scene.drawn(&what, held), want, "{what}: a held range");
            }
        });
    }

    /// Two executions of one pass that begin at one command, of different lengths, the ranges the
    /// calls' or held in a buffer, of commands whose states a kernel chose and the CPU set.
    #[test]
    fn every_device_runs_each_execution_of_an_encoder_over_its_own_range() {
        const RANGES: [[u32; 2]; 2] = [[1, 4], [1, 2]];
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 6) else {
                return;
            };
            let states = scene.states.clone();
            let plan = [0, 0, 1, 0, 0, 1];
            let command_buffer = scene.begun();
            scene.choose(name, &command_buffer, &states, &plan);
            ran(name, &command_buffer);
            let own = scene.own(name, &plan);
            let ranges = scene.buffers.of(&device, &words(RANGES.as_flattened()));
            // A fault of lavapipe's: a plain indirect draw takes the count buffer of the counted one
            // before it in its command buffer. The CPU's commands draw both executions in one.
            let indirect = device.core().indirect.as_ref();
            let miscounts =
                cfg!(m2v_cpu_icd) && indirect.is_some_and(|indirect| indirect.reads_records());
            let mut wrong = Vec::new();
            for order in [[0, 1], [1, 0]] {
                let want = scene.drawn(name, |e| {
                    for at in order {
                        let [first, count] = RANGES[at].map(|n| n as usize);
                        let mut within = [RESET; 6];
                        within[first..first + count].copy_from_slice(&plan[first..first + count]);
                        scene.direct(name, e, &within);
                    }
                });
                for (what, held) in (0..2).flat_map(|what| (0..4).map(move |held| (what, held))) {
                    if miscounts && (what, held) == (1, 0b01) {
                        continue;
                    }
                    let commands = [&scene.commands, &own][what];
                    let drew = scene.drawn(name, |e| {
                        for (turn, at) in order.into_iter().enumerate() {
                            let [first, count] = RANGES[at];
                            let ran = match held >> turn & 1 {
                                0 => e.execute_commands_in_buffer(commands, first..first + count),
                                _ => {
                                    let offset = 8 * at as u64;
                                    e.execute_commands_in_buffer_with_range(
                                        commands, &ranges, offset,
                                    )
                                }
                            };
                            ok(name, ran);
                        }
                    });
                    if drew != want {
                        let whose = ["a kernel's", "the CPU's"][what];
                        wrong.push((whose, order, format!("held {held:02b}")));
                    }
                }
            }
            assert!(wrong.is_empty(), "{name}: {wrong:?}");
        });
    }

    /// One command buffer: a kernel, a pass of two executions with a draw between, a kernel that
    /// changes some commands, a pass of one more. Then commands the CPU gave their states.
    #[test]
    fn every_device_waits_once_for_all_executions_of_one_write() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 6) else {
                return;
            };
            let states = scene.states.clone();
            let (first, then) = ([0, 1, 0, RESET, 2, 1], [LEFT, 0, LEFT, 1, 3, RESET]);
            let both = [0, 0, 0, 1, 3, RESET];
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut again = pass(&color, None);
            again.color_attachments[0].load_action = LoadAction::Load;
            let before = [trips(&device), device.counters().metrics().submissions];
            let command_buffer = scene.begun();
            scene.choose(name, &command_buffer, &states, &first);
            pass_of(name, &command_buffer, &pass(&color, None), |e| {
                execute(name, e, &scene.commands);
                ok(name, e.set_render_pipeline_state(&scene.states[0]));
                ok(name, e.draw_primitives(TRIANGLE, 0, 3, 1, 90));
                execute(name, e, &scene.commands);
            });
            scene.choose(name, &command_buffer, &states, &then);
            pass_of(name, &command_buffer, &again, |e| {
                execute(name, e, &scene.commands);
            });
            ran(name, &command_buffer);
            let after = [trips(&device), device.counters().metrics().submissions];
            assert_eq!(after[0] - before[0], 2, "{name}: one for each write");
            let metrics = device.counters().metrics();
            let counted = metrics.visibility_results_summed + metrics.visibility_queries_split;
            assert_eq!(counted, 0, "{name}: no visibility mode, nothing counted");
            assert_eq!(
                after[1] - before[1],
                3,
                "{name}: a submission more for each"
            );
            let drew = read(&color, 4);
            let want = scene.drawn(name, |e| {
                scene.direct(name, e, &first);
                ok(name, e.set_render_pipeline_state(&scene.states[0]));
                ok(name, e.draw_primitives(TRIANGLE, 0, 3, 1, 90));
                scene.direct(name, e, &first);
                scene.direct(name, e, &both);
            });
            assert_eq!(drew, want, "{name}");

            // The CPU's states: no kernel of this device wrote these commands.
            let own = scene.own(name, &[0, 1]);
            let before = trips(&device);
            let drew = scene.drawn(name, |e| execute(name, e, &own));
            let want = scene.drawn(name, |e| scene.direct(name, e, &[0, 1]));
            assert_eq!((drew, trips(&device)), (want, before), "{name}: the CPU's");
        });
    }

    /// Command `at` of `commands` given `state` and its draw by the CPU.
    fn set(name: &str, commands: &IndirectCommandBuffer, at: u32, state: &RenderPipelineState) {
        let command = ok(name, commands.indirect_render_command(at));
        ok(name, command.set_render_pipeline_state(state));
        ok(name, command.draw_primitives(TRIANGLE, 0, 3, 1, at));
    }

    #[test]
    fn every_device_draws_the_states_the_cpu_set_beside_the_ones_a_kernel_chose() {
        const N: u32 = 64;
        each_form(|name, _, device| {
            let states: Vec<u32> = (0..N).map(|at| (at / 3) % 4).collect();
            let others: Vec<u32> = (0..N).map(|at| (at + 1) % 4).collect();
            // Every other pair of commands is the kernel's.
            let plan: Vec<u32> = (0..N)
                .map(|at| {
                    if at / 2 % 2 == 0 {
                        LEFT
                    } else {
                        others[at as usize]
                    }
                })
                .collect();
            let merged = |cpu: &[u32]| -> Vec<u32> {
                (plan.iter().zip(cpu))
                    .map(|(&chosen, &own)| if chosen == LEFT { own } else { chosen })
                    .collect()
            };
            for how in ["set before", "set behind", "by a thread", "copied"] {
                let what = format!("{name}: {how}");
                let Some(mut scene) = Scene::new(&what, &device, N) else {
                    return;
                };
                let made = scene.states.clone();
                let source = scene.own(&what, &states);
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let mut cpu = states.clone();
                if how != "copied" {
                    for (at, &state) in (0..).zip(&states) {
                        set(&what, &scene.commands, at, &made[state as usize]);
                    }
                }
                assert!(!scene.commands.states().names(), "{what}: no word yet");
                let command_buffer = scene.begun();
                match how {
                    "copied" => {
                        // Over commands of other states, which a pass before the copy draws.
                        for (at, &state) in (0..).zip(&others) {
                            set(&what, &scene.commands, at, &made[state as usize]);
                        }
                        let mut blit = ok(&what, command_buffer.blit_command_encoder());
                        let into = &scene.commands;
                        ok(
                            &what,
                            blit.copy_indirect_command_buffer(&source, 0..N, into, 0),
                        );
                        blit.end_encoding();
                        scene.choose(&what, &command_buffer, &made, &plan);
                    }
                    "by a thread" => {
                        cpu = others.clone();
                        let commands = scene.commands.clone();
                        std::thread::scope(|threads| {
                            threads.spawn(|| {
                                for (at, &state) in (0..).zip(&others) {
                                    set(&what, &commands, at, &made[state as usize]);
                                }
                            });
                            scene.choose(&what, &command_buffer, &made, &plan);
                        });
                    }
                    _ => scene.choose(&what, &command_buffer, &made, &plan),
                }
                assert!(
                    scene.commands.states().names(),
                    "{what}: the records name them"
                );
                if how == "set behind" {
                    // Up to the commit, which writes them ahead of the kernel.
                    cpu = others.clone();
                    for (at, &state) in (0..).zip(&others) {
                        set(&what, &scene.commands, at, &made[state as usize]);
                    }
                    ok(&what, scene.commands.reset(4..6));
                    cpu[4..6].fill(RESET);
                }
                pass_of(&what, &command_buffer, &pass(&color, None), |e| {
                    execute(&what, e, &scene.commands);
                });
                ran(&what, &command_buffer);
                let want = scene.drawn(&what, |e| scene.direct(&what, e, &merged(&cpu)));
                assert_eq!(read(&color, 4), want, "{what}");
                // A later command buffer with no kernel, behind the CPU's sets and resets since: of
                // commands the kernel gave a state and of ones it left.
                let mut later = merged(&cpu);
                for at in [0, 2, 33, 34] {
                    later[at] = (states[at] + 2) % 4;
                    let state = &made[later[at] as usize];
                    set(&what, &scene.commands, at as u32, state);
                }
                ok(&what, scene.commands.reset(17..23));
                later[17..23].fill(RESET);
                let drew = scene.drawn(&what, |e| execute(&what, e, &scene.commands));
                let want = scene.drawn(&what, |e| scene.direct(&what, e, &later));
                assert_eq!(drew, want, "{what}: set and reset since");
                // The CPU's own, executed alone, never cost a word.
                let own = scene.own(&what, &states);
                let drew = scene.drawn(&what, |e| execute(&what, e, &own));
                let want = scene.drawn(&what, |e| scene.direct(&what, e, &states));
                assert_eq!((drew, own.states().names()), (want, false), "{what}");
            }
        });
    }

    /// The kernel stands behind an event only the program signals, once every call and the commit
    /// returned.
    #[test]
    fn every_device_returns_from_the_calls_before_the_gpu_chose() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 4) else {
                return;
            };
            let states = scene.states.clone();
            let plan = [1, 0, 1, 0];
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let event = shared_event(&device);
            let command_buffer = scene.begun();
            ok(
                name,
                command_buffer.encode_wait_for_event(event.as_event(), 1),
            );
            scene.choose(name, &command_buffer, &states, &plan);
            pass_of(name, &command_buffer, &pass(&color, None), |e| {
                execute(name, e, &scene.commands);
            });
            ok(name, command_buffer.commit());
            assert_ne!(command_buffer.status(), CommandBufferStatus::Completed);
            event.set_signaled_value(1);
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let want = scene.drawn(name, |e| scene.direct(name, e, &plan));
            assert_eq!(read(&color, 4), want, "{name}");
        });
    }

    /// While the GPU has not begun the part ahead of the execution, 64 other command buffers of
    /// inline bytes, bindings and buffers of their own are committed on another queue, and as many
    /// buffers are made and let go.
    #[test]
    fn every_device_draws_with_what_the_encoder_held_whatever_others_take_meanwhile() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 8) else {
                return;
            };
            let states = scene.states.clone();
            let plan = [0, 1, 0, 2, 1, 3, 0, 1];
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let other = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut arena = Arena::new(&device);
            let into = arena.buffer();
            let aside = ok(name, device.new_command_queue(128));
            let busy = Busy::new(&device);
            let command_buffer = scene.begun();
            scene.choose(name, &command_buffer, &states, &plan);
            pass_of(name, &command_buffer, &pass(&color, None), |e| {
                ok(name, e.set_fragment_bytes(&40u32.to_le_bytes(), 0));
                execute(name, e, &scene.commands);
                ok(name, e.set_fragment_bytes(&41u32.to_le_bytes(), 0));
                scene.direct(name, e, &[1, 0]);
            });
            ok(name, command_buffer.commit());
            let mut others = Vec::new();
            for number in 0..64u32 {
                let one = aside.command_buffer().expect("a command buffer");
                pass_of(name, &one, &pass(&other, None), |e| {
                    ok(name, e.set_fragment_bytes(&number.to_le_bytes(), 0));
                    scene.direct(name, e, &[0, 1, 2]);
                });
                fill(&one, &into, number);
                ok(name, one.commit());
                others.push(one);
                let mut buffers = Buffers::sized(&device, 4096);
                drop(buffers.of(&device, &[0xff; 4096]));
            }
            busy.open();
            for one in others.iter().chain([&command_buffer]) {
                finished(name, one);
                assert_eq!(one.error(), None, "{name}");
            }
            let want = scene.drawn(name, |e| {
                ok(name, e.set_fragment_bytes(&40u32.to_le_bytes(), 0));
                scene.direct(name, e, &plan);
                ok(name, e.set_fragment_bytes(&41u32.to_le_bytes(), 0));
                scene.direct(name, e, &[1, 0]);
            });
            assert_eq!(read(&color, 4), want, "{name}");
        });
    }

    /// Four samples resolved, neither they nor the depth kept, on Private and on memoryless textures;
    /// the depth the draws ahead of the execution wrote refuses none of it.
    #[test]
    fn every_device_keeps_a_pass_s_attachments_over_the_execution() {
        let depth = PixelFormat::Depth32Float;
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::of(name, &device, 5, 4, Some(depth)) else {
                return;
            };
            let states = scene.states.clone();
            let plan = [0, 1, 2, 0, 1];
            let command_buffer = scene.begun();
            scene.choose(name, &command_buffer, &states, &plan);
            ran(name, &command_buffer);
            let mut tests = DepthStencilDescriptor::default();
            tests.depth_write_enabled = true;
            tests.depth_compare_function = CompareFunction::LessEqual;
            let tests = device.new_depth_stencil_state(&tests);
            for storage in [StorageMode::Private, StorageMode::Memoryless] {
                let made = |format| {
                    let mut d =
                        TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
                    d.sample_count = 4;
                    d.usage = TextureUsage::RENDER_TARGET;
                    d.storage_mode = storage;
                    ok(name, device.new_texture_for_views(&d))
                };
                let [first, second] = [true, false].map(|chosen| {
                    let color = target(
                        &device,
                        PixelFormat::RGBA8Unorm,
                        TextureUsage::RENDER_TARGET,
                    );
                    let mut d = pass(&made(PixelFormat::RGBA8Unorm), None);
                    d.color_attachments[0].store_action = StoreAction::MultisampleResolve;
                    d.color_attachments[0].resolve_texture = Some(color.clone());
                    d.depth_attachment.texture = Some(made(depth));
                    d.depth_attachment.load_action = LoadAction::Clear;
                    d.depth_attachment.store_action = StoreAction::DontCare;
                    let command_buffer = scene.begun();
                    pass_of(name, &command_buffer, &d, |e| {
                        ok(name, e.set_depth_stencil_state(Some(&tests)));
                        scene.direct(name, e, &[0, 3]);
                        match chosen {
                            true => execute(name, e, &scene.commands),
                            false => scene.direct(name, e, &plan),
                        }
                        scene.direct(name, e, &[1]);
                    });
                    ran(name, &command_buffer);
                    read(&color, 4)
                });
                assert_eq!(first, second, "{name}: {storage:?}");
                assert!(first.iter().any(|&byte| byte != 0), "{name}: drawn");
            }
        });
    }

    #[test]
    fn every_device_refuses_what_it_cannot_draw_and_draws_the_rest() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 3) else {
                return;
            };
            let mut states = scene.states.clone();
            let mut d = descriptors(&scene.library, 1, None)[0].clone();
            d.color_attachments[0] = Some(blended(PixelFormat::RGBA16Float, BlendOperation::Add));
            states[2] = state(name, &device, &d);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            // A state of another format: found as the GPU chose it.
            let command_buffer = scene.begun();
            scene.choose(name, &command_buffer, &states, &[0, 2, 1]);
            pass_of(name, &command_buffer, &pass(&color, None), |e| {
                scene.direct(name, e, &[0]);
                execute(name, e, &scene.commands);
                scene.direct(name, e, &[0, 0]);
            });
            ran(name, &command_buffer);
            let refused = command_buffer.take_refused_executions();
            assert!(
                matches!(
                    refused[..],
                    [RefusedExecution {
                        command_types: IndirectCommandType::DRAW,
                        error: Error::Unsupported(Gap::Draw { .. }),
                        ..
                    }]
                ),
                "{name}: {refused:?}"
            );
            let want = scene.drawn(name, |e| {
                scene.direct(name, e, &[0]);
                scene.direct(name, e, &[0, 0]);
            });
            assert_eq!(read(&color, 4), want, "{name}: none of the execution");
        });
    }

    /// A pass whose first or second attachment is a texture of two planes or, of a linear surface
    /// plane beside another attachment, a stand-in: the planes hold what the draws of the states
    /// leave there, whether the pass loads them or clears them, draws ahead of the execution,
    /// behind it, or both, and in a part of the target alone, whose other texels keep their bytes
    /// where the pass loads them.
    #[test]
    fn every_device_parts_a_pass_that_renders_in_two_planes() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 3) else {
                return;
            };
            ok(name, device.grant_indices(IndexClass::Texture, 4096, 64));
            let mut index = 4096..;
            let length = 256 * u64::from(SIDE);
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt709);
            for format in [PixelFormat::RGB84202P, PixelFormat::YCBCR84202P] {
                let states: Vec<_> = (descriptors(&scene.library, 1, None).iter())
                    .map(|d| {
                        let mut d = d.clone();
                        let color = d.color_attachments[0].as_mut().expect("a colour");
                        color.pixel_format = format;
                        state(name, &device, &d)
                    })
                    .collect();
                for (load, scissored) in [
                    (LoadAction::Clear, false),
                    (LoadAction::Load, false),
                    (LoadAction::Load, true),
                ] {
                    for (ahead, behind) in
                        [(true, true), (false, true), (true, false), (false, false)]
                    {
                        let what =
                            format!("{name}: {format:?} {load:?} {scissored} {ahead} {behind}");
                        let mut leaves = |scene: &mut Scene, direct: bool| {
                            let bytes = vec![0x5a; 2 * length as usize];
                            let block = device.take_block(MemoryClass::Shared, 2 * length);
                            let block = ok(&what, block);
                            let surface = device.new_buffer(block.id, 0, 2 * length, Some(0));
                            let surface = ok(&what, surface);
                            write(&surface, &bytes);
                            let kind = TextureType::Type2D;
                            let mut d = TextureDescriptor::new(kind, format, SIDE, SIDE);
                            d.usage = TextureUsage::RENDER_TARGET;
                            let planes = [(0, 256), (length, 256)];
                            let made =
                                surface.new_ycbcr_texture(&d, index.next(), planes, conversion);
                            let planes = ok(&what, made);
                            let command_buffer = scene.begun();
                            scene.choose(&what, &command_buffer, &states, &[0, 1, 2]);
                            let mut pass = pass(&planes, None);
                            pass.color_attachments[0].load_action = load;
                            pass_of(&what, &command_buffer, &pass, |e| {
                                if scissored {
                                    e.set_scissor_rect(ScissorRect {
                                        x: 2,
                                        y: 2,
                                        width: u64::from(SIDE - 4),
                                        height: u64::from(SIDE - 4),
                                    });
                                }
                                let own = std::mem::replace(&mut scene.states, states.clone());
                                if ahead {
                                    scene.direct(&what, e, &[0, 0]);
                                }
                                match direct {
                                    true => scene.direct(&what, e, &[0, 1, 2]),
                                    false => execute(&what, e, &scene.commands),
                                }
                                if behind {
                                    scene.direct(&what, e, &[1, 3]);
                                }
                                scene.states = own;
                            });
                            ran(&what, &command_buffer);
                            assert!(
                                command_buffer.take_refused_executions().is_empty(),
                                "{what}"
                            );
                            bytes_of(&surface)
                        };
                        let before = trips(&device);
                        let drew = leaves(&mut scene, false);
                        assert_eq!(trips(&device) - before, 1, "{what}");
                        let want = leaves(&mut scene, true);
                        assert_eq!(trips(&device) - before, 1, "{what}");
                        assert!(drew == want, "{what}: other bytes than the direct draws'");
                        assert!(want.iter().any(|&byte| byte != 0x5a), "{what}: drawn");
                    }
                }
            }
        });
    }

    /// A pass whose modes count draws on both sides of an execution, the execution alone, and the
    /// draws behind one that draws nothing: each result is the direct draws', whether it takes the
    /// word's place or adds to it.
    #[test]
    fn every_device_counts_the_samples_of_an_execution_beside_the_pass_s_draws() {
        let (boolean, counting) = (
            VisibilityResultMode::Boolean,
            VisibilityResultMode::Counting,
        );
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 6) else {
                return;
            };
            let states = scene.states.clone();
            let plan = [0, 1, RESET, 2, 0, 3];
            for kind in [
                VisibilityResultType::Reset,
                VisibilityResultType::Accumulate,
            ] {
                let mut counted = |direct: bool| {
                    let counts = scene.buffers.of(&device, &words(&[5, 0, 0, 0, 7, 0, 9, 9]));
                    let color = target(
                        &device,
                        PixelFormat::RGBA8Unorm,
                        TextureUsage::RENDER_TARGET,
                    );
                    let mut d = pass(&color, None);
                    d.visibility_result_buffer = Some(counts.clone());
                    d.visibility_result_type = kind;
                    let command_buffer = scene.begun();
                    scene.choose(name, &command_buffer, &states, &plan);
                    pass_of(name, &command_buffer, &d, |e| {
                        let runs = |e: &mut RenderCommandEncoder, range: std::ops::Range<u32>| {
                            match direct {
                                true => {
                                    let mut own = plan;
                                    for (at, one) in (0..).zip(&mut own) {
                                        if !range.contains(&at) {
                                            *one = RESET;
                                        }
                                    }
                                    scene.direct(name, e, &own);
                                }
                                false => {
                                    ok(name, e.execute_commands_in_buffer(&scene.commands, range))
                                }
                            }
                        };
                        ok(name, e.set_visibility_result_mode(counting, 0));
                        scene.direct(name, e, &[0]);
                        runs(e, 0..6);
                        scene.direct(name, e, &[1, 0]);
                        ok(name, e.set_visibility_result_mode(boolean, 8));
                        runs(e, 0..6);
                        ok(name, e.set_visibility_result_mode(counting, 16));
                        runs(e, 2..3);
                        scene.direct(name, e, &[0]);
                        runs(e, 1..4);
                    });
                    ran(name, &command_buffer);
                    let held = counts.contents().expect("a Shared buffer").cast::<u64>();
                    // SAFETY: the buffer holds 32 bytes and nothing runs.
                    let held = [0, 1, 2, 3].map(|at| unsafe { held.add(at).read_unaligned() });
                    let [first, second, third, last] = held;
                    (
                        [first, u64::from(second != 0), third, last],
                        read(&color, 4),
                    )
                };
                let want = counted(true);
                let summed = || device.counters().metrics().visibility_results_summed;
                let before = summed();
                assert_eq!(counted(false), want, "{name}: {kind:?}");
                // One for each mode, and two more at most for each execution.
                let took = summed() - before;
                assert!((1..=3 + 2 * 4).contains(&took), "{name}: {kind:?}: {took}");
                let area = u64::from(SIDE * SIDE);
                let before = match kind {
                    VisibilityResultType::Accumulate => [5, 7],
                    _ => [0; 2],
                };
                let of = [before[0] + 8 * area, 1, before[1] + 3 * area, 9 | 9 << 32];
                assert_eq!(want.0, of, "{name}: {kind:?}");
            }
        });
    }

    /// 300 states whose IDs the program asked for, each let go before the next: the runtime holds as
    /// many as live. A command whose state is gone draws nothing.
    #[test]
    fn every_device_keeps_no_state_alive_for_its_number() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 2) else {
                return;
            };
            let states = scene.states.clone();
            let live = || {
                let indirect = device.core().indirect.as_ref().expect("commands");
                indirect.named_draws.held_for_test()
            };
            let [d, ..] = descriptors(&scene.library, 1, None);
            let command_buffer = scene.begun();
            let gone = state(name, &device, &d);
            scene.choose(name, &command_buffer, &[states[0].clone(), gone], &[1, 0]);
            ran(name, &command_buffer);
            for _ in 0..300 {
                assert_ne!(state(name, &device, &d).gpu_resource_id(), 0, "{name}");
            }
            let held = live();
            assert!(held <= 64, "{name}: {held} held");
            let drew = scene.drawn(name, |e| execute(name, e, &scene.commands));
            let want = scene.drawn(name, |e| scene.direct(name, e, &[RESET, 0]));
            assert_eq!(drew, want, "{name}");
        });
    }

    /// The number of each command's state in `commands`, as a copy of its records tells it, and
    /// whether the record gives the state.
    fn numbers(name: &str, scene: &Scene, commands: &IndirectCommandBuffer) -> Vec<(u64, bool)> {
        let length = commands.records_length(commands.size());
        let mut own = Buffers::sized(&scene.device, length);
        let into = own.of(&scene.device, &vec![0; length as usize]);
        let command_buffer = scene.begun();
        let mut blit = ok(name, command_buffer.blit_command_encoder());
        let all = 0..commands.size();
        let records = blit.copy_indirect_commands_to_buffer(commands, all, &into, 0);
        let records = ok(name, records);
        blit.end_encoding();
        ran(name, &command_buffer);
        let contents = into.contents().expect("a Shared buffer");
        let bytes: Vec<u8> = (0..length as usize)
            // SAFETY: the byte lies in the buffer, which no GPU work uses any more.
            .map(|at| unsafe { contents.add(at).read_volatile() })
            .collect();
        (ok(name, records.commands(&bytes)).iter())
            .map(|command| {
                let state = command.render_pipeline_state.as_ref();
                let id = command.render_pipeline_state_id;
                assert!(
                    state.is_none_or(|state| state.gpu_resource_id() == id),
                    "{name}"
                );
                (id, state.is_some())
            })
            .collect()
    }

    /// A command read back tells the number of its state, the CPU's before any record names one, and
    /// a kernel's once no state has it any more, which nothing but a reset or another state clears.
    #[test]
    fn every_device_tells_the_number_of_a_command_s_state_that_is_gone() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 3) else {
                return;
            };
            let [d, ..] = descriptors(&scene.library, 1, None);
            let own = state(name, &device, &d);
            set(name, &scene.commands, 1, &own);
            let read = numbers(name, &scene, &scene.commands);
            let mine = own.gpu_resource_id();
            assert_ne!(mine, 0, "{name}");
            assert_eq!(read, [(0, false), (mine, true), (0, false)], "{name}: set");
            drop(own);

            let gone = state(name, &device, &d);
            let id = gone.gpu_resource_id();
            let command_buffer = scene.begun();
            scene.choose(name, &command_buffer, &[gone], &[0, LEFT, LEFT]);
            ran(name, &command_buffer);
            drop(command_buffer);
            let held = [(id, false), (mine, true), (0, false)];
            let read = numbers(name, &scene, &scene.commands);
            assert_eq!(read, held, "{name}: a kernel's");

            // Copied, which has the CPU's states written into both buffers' records.
            let copy = scene.own(name, &[1, 1, 1]);
            let command_buffer = scene.begun();
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            ok(
                name,
                blit.copy_indirect_command_buffer(&scene.commands, 0..3, &copy, 0),
            );
            blit.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(numbers(name, &scene, &copy), held, "{name}: a copy's");
            let read = numbers(name, &scene, &scene.commands);
            assert_eq!(read, held, "{name}: still the kernel's");

            ok(name, scene.commands.reset(0..2));
            let read = numbers(name, &scene, &scene.commands);
            assert_eq!(read, [(0, false); 3], "{name}: reset");
        });
    }

    /// Executions drawn under a visibility mode with draws of the pass around them, of commands that
    /// name no state, and refused for a state of another format: every gauge is after 200 what it was
    /// after 100.
    #[test]
    fn every_device_holds_no_more_after_200_executions_than_after_100() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 3) else {
                return;
            };
            let mut states = scene.states.clone();
            let mut d = descriptors(&scene.library, 1, None)[0].clone();
            d.color_attachments[0] = Some(blended(PixelFormat::RGBA16Float, BlendOperation::Add));
            states[2] = state(name, &device, &d);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(scene.buffers.of(&device, &[0; 8]));
            rounds_hold_alike(name, &device, |round| {
                let plan = [[0, 1, 0], [RESET; 3], [0, 2, 1]][round as usize % 3];
                let command_buffer = scene.begun();
                scene.choose(name, &command_buffer, &states, &plan);
                pass_of(name, &command_buffer, &d, |e| {
                    ok(
                        name,
                        e.set_visibility_result_mode(VisibilityResultMode::Counting, 0),
                    );
                    scene.direct(name, e, &[0]);
                    execute(name, e, &scene.commands);
                    scene.direct(name, e, &[1]);
                });
                ran(name, &command_buffer);
                let refused = command_buffer.take_refused_executions().len();
                assert_eq!(
                    refused,
                    usize::from(round % 3 == 2),
                    "{name}: round {round}"
                );
            });
        });
    }

    /// The program lets go of everything behind the commit, while the part ahead of the execution
    /// waits for its event: nothing held for the execution, the range it reads and the pass's
    /// attachment among it, is a handle of the device, whose last one then ends it once all of it
    /// ran.
    #[test]
    fn every_device_runs_the_execution_before_it_closes() {
        each_form(|name, _, device| {
            let event = shared_event(&device);
            let handles = device.handles();
            let Some(mut scene) = Scene::new(name, &device, 4) else {
                return;
            };
            let states = scene.states.clone();
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let range = scene.buffers.of(&device, &words(&[1, 3]));
            let command_buffer = scene.begun();
            ok(
                name,
                command_buffer.encode_wait_for_event(event.as_event(), 1),
            );
            scene.choose(name, &command_buffer, &states, &[0, 1, 0, 1]);
            pass_of(name, &command_buffer, &pass(&color, None), |e| {
                let commands = &scene.commands;
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(commands, &range, 0),
                );
            });
            let ended = Arc::new(Mutex::new(None));
            let told = Arc::clone(&ended);
            (command_buffer.add_completed_handler(move |done| {
                let refused = done.take_refused_executions().len();
                *told.lock().expect("the end") = Some((done.status(), done.error(), refused));
            }))
            .expect("a handler");
            ok(name, command_buffer.commit());
            drop((command_buffer, color, range, states, scene));
            assert_eq!(device.handles(), handles, "{name}: handles held in flight");
            event.set_signaled_value(1);
            drop((event, device));
            assert_eq!(
                *ended.lock().expect("the end"),
                Some((CommandBufferStatus::Completed, None, 0)),
                "{name}"
            );
        });
    }

    /// The states of [`descriptors`], of a content of their own no pipeline is made of yet.
    fn fresh(name: &str, scene: &Scene) -> [RenderPipelineState; 4] {
        descriptors(&scene.library, 1, None).map(|mut d| {
            d.input_primitive_topology = PrimitiveTopologyClass::Triangle;
            crate::tests::draw::on_device::unfinished(name, &scene.device, &d)
        })
    }

    /// Commits to `scene`'s queue an execution of commands of [`fresh`] states in the fill mode
    /// `fill`, whose pipelines are not made yet, and answers the command buffer once the thread that records it gave up its place as the submit
    /// thread (`GateAt::HandedOver`), its target, and what lets that thread go on.
    fn out(
        name: &str,
        scene: &mut Scene,
        plan: &[u32],
        fill: TriangleFillMode,
    ) -> (CommandBuffer, Texture, mpsc::Sender<()>) {
        let device = scene.device.clone();
        let states = fresh(name, scene);
        let ((arrived, arrives), (go, goes)) = (mpsc::channel(), mpsc::channel());
        (device.core().pool).gate(crate::memory::GateAt::HandedOver, (arrived, goes));
        let color = target(
            &device,
            PixelFormat::RGBA8Unorm,
            TextureUsage::RENDER_TARGET,
        );
        let command_buffer = scene.begun();
        scene.choose(name, &command_buffer, &states, plan);
        pass_of(name, &command_buffer, &pass(&color, None), |e| {
            ok(name, e.set_triangle_fill_mode(fill));
            execute(name, e, &scene.commands);
        });
        ok(name, command_buffer.commit());
        (arrives.recv_timeout(Duration::from_secs(30))).expect("the thread at its gate");
        (command_buffer, color, go)
    }

    #[test]
    fn every_device_goes_on_with_other_queues_while_a_chosen_state_s_pipeline_is_made() {
        const PLAN: [u32; 4] = [0, 1, 0, 2];
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 4) else {
                return;
            };
            let Some(mut other) = Scene::new(name, &device, 4) else {
                return;
            };
            let want = scene.drawn(name, |e| scene.direct(name, e, &PLAN));
            let listed = || device.counters().gauges().threads;
            let before = listed();
            let (command_buffer, color, go) = out(name, &mut scene, &PLAN, TriangleFillMode::Fill);
            let behind = scene.begun();
            ok(name, behind.commit());
            // Another queue's draws, and its own execution of states no pipeline is made of either,
            // which makes them itself.
            assert_eq!(other.drawn(name, |e| other.direct(name, e, &PLAN)), want);
            let states = fresh(name, &other);
            let chosen = other.begun();
            other.choose(name, &chosen, &states, &PLAN);
            let beside = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            pass_of(name, &chosen, &pass(&beside, None), |e| {
                execute(name, e, &other.commands);
            });
            ran(name, &chosen);
            assert_eq!(read(&beside, 4), want, "{name}: the other queue's");
            for waiting in [&command_buffer, &behind] {
                assert_ne!(waiting.status(), CommandBufferStatus::Completed, "{name}");
            }
            drop(go);
            finished(name, &behind);
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(read(&color, 4), want, "{name}");
            // The thread that took the place goes on alone, and gives it up again.
            let want = scene.drawn(name, |e| {
                ok(name, e.set_triangle_fill_mode(TriangleFillMode::Lines));
                scene.direct(name, e, &PLAN);
            });
            let (again, color, go) = out(name, &mut scene, &PLAN, TriangleFillMode::Lines);
            drop(go);
            finished(name, &again);
            assert_eq!(read(&color, 4), want, "{name}: once more");
            // The device lists the thread that has the place by then, and none that gave it up.
            within("the slot of a thread that gave its place up", || {
                !listed().contains(&0) && listed() != before
            });
        });
    }

    #[test]
    fn every_device_closes_once_the_pipeline_of_a_chosen_state_is_made() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 4) else {
                return;
            };
            let (command_buffer, color, go) =
                out(name, &mut scene, &[0, 1, 0, 1], TriangleFillMode::Fill);
            let lets_go = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(100));
                drop(go);
            });
            drop((command_buffer, color, scene, device));
            assert!(lets_go.is_finished(), "{name}: the device waited");
            lets_go.join().expect("the thread that lets go");
        });
    }

    /// Prints what one execution costs the CPU in a program that asked 1,000 states for their IDs,
    /// beside the same frame with four asked: nothing of it may grow with the states a kernel did not
    /// choose but the search for a word among them.
    #[test]
    fn every_device_prints_an_execution_s_cost_beside_a_thousand_states() {
        each_form(|name, _, device| {
            let Some(mut scene) = Scene::new(name, &device, 64) else {
                return;
            };
            let states = scene.states.clone();
            let plan: Vec<u32> = (0..64).map(|at| at % 4).collect();
            let frames = |scene: &mut Scene| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                (0..9)
                    .map(|_| {
                        let command_buffer = scene.begun();
                        scene.choose(name, &command_buffer, &states, &plan);
                        let start = Instant::now();
                        pass_of(name, &command_buffer, &pass(&color, None), |e| {
                            execute(name, e, &scene.commands);
                        });
                        ok(name, command_buffer.commit());
                        let encoded = start.elapsed().as_micros();
                        finished(name, &command_buffer);
                        assert_eq!(command_buffer.error(), None, "{name}");
                        (encoded, start.elapsed().as_micros())
                    })
                    .collect::<Vec<_>>()
            };
            let few = frames(&mut scene);
            let [d, ..] = descriptors(&scene.library, 1, None);
            let many: Vec<_> = (0..1000)
                .map(|_| {
                    let one = crate::tests::draw::on_device::unfinished(name, &device, &d);
                    assert_ne!(one.gpu_resource_id(), 0);
                    one
                })
                .collect();
            let beside = frames(&mut scene);
            drop(many);
            println!(
                "M2V-COST {name}: us of the pass and the commit, and to the end: {few:?}; beside 1,000 states: {beside:?}"
            );
        });
    }
}

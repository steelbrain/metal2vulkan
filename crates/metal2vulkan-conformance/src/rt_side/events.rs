//! The rt side's event and handler probes: the orders of [`crate::event_orders`] and
//! [`crate::scheduled_handlers`], made on the runtime's
//! events, command buffers and handlers.
//!
//! Each probe makes its own queues, as `newCommandQueue` does. The runtime's waits have no bound,
//! so a wait for a command buffer here is [`waited_for`]'s, on a thread of its own: one that never
//! returns is recorded as the probe's negative fact rather than hanging the suite. A command
//! buffer held by an event the host raises is released before any refusal after its commit is
//! answered, so no refusal leaves it held.

use super::{host_address, waited_for, RtSide, QUEUE_COMMAND_BUFFERS};
use crate::beside_writes::{shown, BesideWrites};
use crate::case::{Answer, Failure};
use crate::event_orders::{
    CrossQueueWait, HeldCommandBuffer, SignalBeforeWait, Status, WaitBehindRunningSignal,
    COMPLETED, COMPLETION, HALF, HELD_FOR, LONG_FILLS, LONG_FILL_BYTES, RUNNING_WINDOW, SCHEDULED,
    SCRATCH, SIGNALLING_BYTE, SIGNAL_WAIT, WAITING_BYTE,
};
use crate::host_writes::{
    HostWrites, Seen, States, AFTER, BEFORE, DRAWN_BYTES, PARAMS, READ_BYTES, SETTLING, SIDE,
    TEXTURE_BYTES,
};
use crate::scheduled_handlers::{
    HandlersWithAnEncoderOpen, OpenEncoder, Returned, ScheduledHandlerOrder, ARRIVAL, ENDED,
    HOLD_LIMIT, WINDOW,
};
use crate::shared_events::{
    EventHandleRoundTrip, EventRise, HANDLE_FIRST_VALUE, HANDLE_SECOND_VALUE,
    HANDLE_UNREACHED_VALUE, WAIT_MS,
};
use metal2vulkan_runtime as rt;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// A typed error of the runtime as the failure it records.
pub(super) fn of_rt(error: rt::Error) -> Failure {
    Failure::of_rt(&error)
}

/// The command buffer's status now, as the probes read it.
pub(super) fn status(command_buffer: &rt::CommandBuffer) -> Status {
    Status::read(format!("{:?}", command_buffer.status()))
}

/// The command buffer's status once its wait returned within `bound`, or that it never did.
pub(super) fn settled(command_buffer: &rt::CommandBuffer, bound: Duration) -> Status {
    waited_for(command_buffer, bound).map_or(Status::NeverSettled, Status::read)
}

/// One blit encoder on `command_buffer` filling `range` of `buffer` with `byte`.
pub(super) fn fill(
    command_buffer: &rt::CommandBuffer,
    buffer: &rt::Buffer,
    range: Range<u64>,
    byte: u8,
) -> Answer<()> {
    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
    blit.fill_buffer(buffer, range, byte).map_err(of_rt)?;
    blit.end_encoding();
    Ok(())
}

/// The first `length` bytes of a Shared buffer, read once the command buffers that wrote them
/// were waited for.
pub(super) fn read(buffer: &rt::Buffer, length: u64) -> Answer<Vec<u8>> {
    let contents = host_address(buffer)?;
    // SAFETY: the probe made the buffer `length` bytes long, the host reaches them, and the caller
    // waited for the command buffers that wrote them.
    let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), length as usize) };
    Ok(bytes.to_vec())
}

/// Raises a shared event to 1 when dropped: the command buffer it holds is released wherever the
/// probe returns, a refusal past its commit included.
pub(super) struct Raise<'a>(pub(super) &'a rt::SharedEvent);

impl Drop for Raise<'_> {
    fn drop(&mut self) {
        self.0.set_signaled_value(1);
    }
}

/// The names a command buffer's handlers logged, in the order they were called, each also sent so
/// the probe waits for the one it reads after rather than guessing when the log is whole.
pub(super) struct HandlerLog {
    called: Arc<Mutex<Vec<String>>>,
    sender: mpsc::Sender<String>,
    arrived: mpsc::Receiver<String>,
}

impl HandlerLog {
    pub(super) fn new() -> Self {
        let (sender, arrived) = mpsc::channel();
        Self {
            called: Arc::default(),
            sender,
            arrived,
        }
    }

    /// A handler that logs itself as `name`.
    pub(super) fn handler(
        &self,
        name: &'static str,
    ) -> impl FnOnce(&rt::CommandBuffer) + Send + 'static {
        let (called, sender) = (Arc::clone(&self.called), self.sender.clone());
        move |_: &rt::CommandBuffer| {
            if let Ok(mut called) = called.lock() {
                called.push(name.to_owned());
            }
            let _ = sender.send(name.to_owned());
        }
    }

    /// Wait until the handler named `name` has been called, or `bound` runs out.
    pub(super) fn wait_for(&self, name: &str, bound: Duration) {
        let deadline = Instant::now() + bound;
        loop {
            if (self.called.lock()).is_ok_and(|called| called.iter().any(|held| held == name)) {
                return;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || self.arrived.recv_timeout(left).is_err() {
                return;
            }
        }
    }

    /// The names logged so far, in order.
    pub(super) fn names(&self) -> Vec<String> {
        (self.called.lock())
            .map(|called| called.clone())
            .unwrap_or_default()
    }
}

impl RtSide<'_> {
    /// A queue of the probe's own, as `newCommandQueue`.
    pub(super) fn own_queue(&self) -> Answer<rt::CommandQueue> {
        (self.on.device.new_command_queue(QUEUE_COMMAND_BUFFERS)).map_err(of_rt)
    }

    /// A buffer of `length` bytes in a block of `class` of its own: a Shared one zeroed, as
    /// `newBufferWithLength:options:` zeroes, and a Private one, which nothing reads, not.
    pub(super) fn scratch(&self, class: rt::MemoryClass, length: u64) -> Answer<rt::Buffer> {
        let device = &self.on.device;
        let block = device.take_block(class, length).map_err(of_rt)?;
        let zeroed = (class == rt::MemoryClass::Shared).then_some(0);
        (device.new_buffer(block.id, 0, length, zeroed)).map_err(of_rt)
    }

    /// [`crate::case::Side::event_cross_queue_wait`].
    pub(super) fn cross_queue_wait(&mut self) -> Answer<CrossQueueWait> {
        let (waiting_queue, signalling_queue) = (self.own_queue()?, self.own_queue()?);
        let event = self.on.device.new_event().map_err(of_rt)?;
        let scratch = self.scratch(rt::MemoryClass::Shared, SCRATCH)?;
        let waiting = waiting_queue.command_buffer().map_err(of_rt)?;
        waiting.encode_wait_for_event(&event, 1).map_err(of_rt)?;
        fill(&waiting, &scratch, 0..HALF, WAITING_BYTE)?;
        let signalling = signalling_queue.command_buffer().map_err(of_rt)?;
        fill(&signalling, &scratch, HALF..SCRATCH, SIGNALLING_BYTE)?;
        signalling.encode_signal_event(&event, 1).map_err(of_rt)?;
        // The waiting one first: its signal is not committed yet.
        waiting.commit().map_err(of_rt)?;
        let waiting_after_its_commit = status(&waiting);
        signalling.commit().map_err(of_rt)?;
        let signalling_at_the_end = settled(&signalling, COMPLETION);
        let waiting_at_the_end = settled(&waiting, COMPLETION);
        Ok(CrossQueueWait {
            waiting_after_its_commit,
            waiting_at_the_end,
            signalling_at_the_end,
            bytes: read(&scratch, SCRATCH)?,
        })
    }

    /// [`crate::case::Side::shared_event_rises`]: the host's sets, the GPU's signals and the
    /// host's bounded waits on one shared event of the runtime's. The runtime keeps no label, so
    /// the side states none and the label is a refused field (the consumer's own).
    pub(super) fn event_rise(&mut self) -> Answer<EventRise> {
        let bound = Duration::from_millis(WAIT_MS);
        let queue = self.own_queue()?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let initial = event.signaled_value();
        // The host's sets: a lower value leaves the event where it was.
        event.set_signaled_value(5);
        event.set_signaled_value(3);
        event.set_signaled_value(5);
        let after_host_sets = event.signaled_value();
        let signal = |value: u64| -> Answer<u64> {
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            (command_buffer.encode_signal_event(event.as_event(), value)).map_err(of_rt)?;
            command_buffer.commit().map_err(of_rt)?;
            if waited_for(&command_buffer, COMPLETION).is_none() {
                return Err(Failure::named(
                    "NeverCompleted",
                    format!("the command buffer signalling {value}"),
                ));
            }
            Ok(event.signaled_value())
        };
        let wait = |value: u64| (event.wait_until_signaled_value(value, bound)).map_err(of_rt);
        let after_gpu_signals = [signal(3)?, signal(5)?];
        let waits = [wait(3)?, wait(5)?, wait(6)?];
        let after_max_signal = signal(u64::MAX)?;
        let waited_for_max = wait(u64::MAX)?;
        Ok(EventRise {
            label: Err(Failure::unavailable("label")),
            initial,
            after_host_sets,
            after_gpu_signals,
            waits,
            after_max_signal,
            waited_for_max,
        })
    }

    /// [`crate::case::Side::shared_event_handle_round_trip`]: the runtime's handle of a shared
    /// event, and the event its device opens from it. The runtime keeps no label, and its shared
    /// event has no `device` getter, so those fields are refused (the consumer's own).
    pub(super) fn event_handle_round_trip(&mut self) -> Answer<EventHandleRoundTrip> {
        let bound = Duration::from_millis(WAIT_MS);
        let device = &self.on.device;
        let event = device.new_shared_event().map_err(of_rt)?;
        let value_at_first = event.signaled_value();
        event.set_signaled_value(HANDLE_FIRST_VALUE);
        let value_after_the_host_set_it = event.signaled_value();
        let handle = event.new_shared_event_handle();
        let reopened = (device.new_shared_event_with_handle(&handle)).map_err(of_rt)?;
        let reopened_value = reopened.signaled_value();
        reopened.set_signaled_value(HANDLE_SECOND_VALUE);
        let value_on_the_first_after_the_second_was_set = event.signaled_value();
        let wait = |value: u64| (reopened.wait_until_signaled_value(value, bound)).map_err(of_rt);
        Ok(EventHandleRoundTrip {
            label: Err(Failure::unavailable("label")),
            device_is_the_cases: Err(Failure::unavailable("device")),
            value_at_first,
            value_after_the_host_set_it,
            handle_label: Err(Failure::unavailable("label")),
            reopened_label: Err(Failure::unavailable("label")),
            reopened_device_is_the_cases: Err(Failure::unavailable("device")),
            reopened_value,
            value_on_the_first_after_the_second_was_set,
            reopened_waits: [wait(HANDLE_SECOND_VALUE)?, wait(HANDLE_UNREACHED_VALUE)?],
        })
    }

    /// [`crate::case::Side::event_highest_signal`].
    pub(super) fn highest_signal(&mut self, values: [u64; 2]) -> Answer<u64> {
        let queues = [self.own_queue()?, self.own_queue()?];
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let scratch = self.scratch(rt::MemoryClass::Private, SCRATCH)?;
        let mut committed = Vec::new();
        for (queue, &value) in queues.iter().zip(&values) {
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            fill(&command_buffer, &scratch, 0..SCRATCH, value as u8)?;
            (command_buffer.encode_signal_event(event.as_event(), value)).map_err(of_rt)?;
            command_buffer.commit().map_err(of_rt)?;
            committed.push(command_buffer);
        }
        for command_buffer in &committed {
            if waited_for(command_buffer, COMPLETION).is_none() {
                return Err(Failure::named(
                    "NeverCompleted",
                    "a signalling command buffer",
                ));
            }
        }
        Ok(event.signaled_value())
    }

    /// [`crate::case::Side::held_command_buffer`].
    pub(super) fn held_command_buffer_probe(&mut self) -> Answer<HeldCommandBuffer> {
        let (held_queue, other_queue) = (self.own_queue()?, self.own_queue()?);
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let scratch = self.scratch(rt::MemoryClass::Private, SCRATCH)?;
        let log = HandlerLog::new();
        let held = held_queue.command_buffer().map_err(of_rt)?;
        (held.encode_wait_for_event(event.as_event(), 1)).map_err(of_rt)?;
        fill(&held, &scratch, 0..SCRATCH, 1)?;
        (held.add_scheduled_handler(log.handler(SCHEDULED))).map_err(of_rt)?;
        (held.add_completed_handler(log.handler(COMPLETED))).map_err(of_rt)?;
        held.commit().map_err(of_rt)?;
        let raise = Raise(&event);
        let behind = held_queue.command_buffer().map_err(of_rt)?;
        fill(&behind, &scratch, 0..SCRATCH, 2)?;
        behind.commit().map_err(of_rt)?;
        let other = other_queue.command_buffer().map_err(of_rt)?;
        fill(&other, &scratch, 0..SCRATCH, 3)?;
        other.commit().map_err(of_rt)?;
        let other_queue = settled(&other, COMPLETION);
        // The window the negative facts are false in.
        std::thread::sleep(HELD_FOR);
        let held_while_waiting = status(&held);
        let behind_while_waiting = status(&behind);
        let handlers_while_waiting = log.names();
        drop(raise);
        // The held command buffer's completed handler is the last of its handlers to run: once it
        // has, the log is whole and the status settled.
        log.wait_for(COMPLETED, COMPLETION);
        let handlers_at_the_end = log.names();
        let held_at_the_end = match handlers_at_the_end.iter().any(|name| name == COMPLETED) {
            true => status(&held),
            false => Status::NeverSettled,
        };
        Ok(HeldCommandBuffer {
            other_queue,
            held_while_waiting,
            behind_while_waiting,
            handlers_while_waiting,
            handlers_at_the_end,
            held_at_the_end,
            behind_at_the_end: settled(&behind, COMPLETION),
        })
    }

    /// One command buffer that waits for a shared event at 1 and then runs what `encode` encodes;
    /// [`SETTLING`] after its commit `host` runs, then the host sets the event. Its status once
    /// it completed.
    fn held_while(
        &self,
        encode: impl FnOnce(&rt::CommandQueue, &mut rt::CommandBuffer) -> Answer<()>,
        host: impl FnOnce() -> Answer<()>,
    ) -> Answer<Status> {
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let queue = self.own_queue()?;
        let mut held = queue.command_buffer().map_err(of_rt)?;
        (held.encode_wait_for_event(event.as_event(), 1)).map_err(of_rt)?;
        encode(&queue, &mut held)?;
        held.commit().map_err(of_rt)?;
        let raise = Raise(&event);
        std::thread::sleep(SETTLING);
        host()?;
        drop(raise);
        Ok(settled(&held, COMPLETION))
    }

    /// [`crate::case::Side::host_writes_behind_a_wait`].
    pub(super) fn host_writes_behind_wait(&mut self, states: States) -> Answer<HostWrites> {
        let device = &self.on.device;
        let mut descriptor = rt::TextureDescriptor::new(
            rt::TextureType::Type2D,
            rt::PixelFormat::RGBA8Unorm,
            SIDE,
            SIDE,
        );
        descriptor.usage = rt::TextureUsage::SHADER_READ;
        descriptor.storage_mode = rt::StorageMode::Shared;
        let row = 4 * u64::from(SIDE);
        let whole = rt::Region {
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
        };
        let write = |texture: &rt::Texture, byte: u8| {
            let bytes = vec![byte; TEXTURE_BYTES as usize];
            (texture.replace_region(whole, 0, 0, bytes[..].into(), row, 0)).map_err(of_rt)
        };

        let copied = self.scratch(rt::MemoryClass::Shared, TEXTURE_BYTES)?;
        let index = self.on.next_index(rt::IndexClass::Texture);
        let texture = (device.new_texture(&descriptor, Some(index))).map_err(of_rt)?;
        write(&texture, BEFORE)?;
        let status = self.held_while(
            |_, held| {
                let mut blit = held.blit_command_encoder().map_err(of_rt)?;
                let layout = rt::BufferLayout {
                    offset: 0,
                    bytes_per_row: row,
                    bytes_per_image: 0,
                };
                let from = rt::TexturePlace::default();
                (blit.copy_from_texture_to_buffer(&texture, from, whole.size, &copied, layout))
                    .map_err(of_rt)?;
                blit.end_encoding();
                Ok(())
            },
            || write(&texture, AFTER),
        )?;
        let texture = Seen {
            status,
            bytes: read(&copied, TEXTURE_BYTES)?,
        };

        let state = (self.render_pipelines.get(states.draws.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", "the draws' render pipeline"))?;
        let drawn = self.scratch(rt::MemoryClass::Shared, DRAWN_BYTES)?;
        let mut commands = rt::IndirectCommandBufferDescriptor::new();
        commands.command_types = rt::IndirectCommandType::DRAW;
        commands.inherit_pipeline_state = true;
        commands.inherit_buffers = true;
        let commands = (device.new_indirect_command_buffer(&commands, 2)).map_err(of_rt)?;
        let draw = |instance: u32| {
            (commands.indirect_render_command(instance))
                .and_then(|command| {
                    command.draw_primitives(rt::PrimitiveType::Triangle, 0, 3, 1, instance)
                })
                .map_err(of_rt)
        };
        commands.reset(0..2).map_err(of_rt)?;
        draw(0)?;
        let status = self.held_while(
            |queue, held| {
                let pass = rt::RenderPassDescriptor {
                    render_target_width: 16,
                    render_target_height: 16,
                    default_raster_sample_count: 1,
                    ..rt::RenderPassDescriptor::default()
                };
                let mut render = held.render_command_encoder(&pass).map_err(of_rt)?;
                render.set_render_pipeline_state(state).map_err(of_rt)?;
                let params = PARAMS.map(u32::to_le_bytes).concat();
                render.set_vertex_bytes(&params, 0).map_err(of_rt)?;
                (render.set_vertex_buffer(Some(&drawn), 0, 1)).map_err(of_rt)?;
                (render.draw_primitives(rt::PrimitiveType::Triangle, 3, 3, 1, 1)).map_err(of_rt)?;
                self.ahead_of_a_draw(queue, held, &mut render)?;
                (render.execute_commands_in_buffer(&commands, 0..2)).map_err(of_rt)?;
                render.end_encoding();
                Ok(())
            },
            || {
                commands.reset(0..1).map_err(of_rt)?;
                draw(1)
            },
        )?;
        let commands = Seen {
            status,
            bytes: read(&drawn, DRAWN_BYTES)?,
        };

        let state = self.held_pipeline(states.reads)?;
        let names = self.scratch(rt::MemoryClass::Shared, 8)?;
        let texel = self.scratch(rt::MemoryClass::Shared, READ_BYTES)?;
        let len = (device.heap_texture_size_and_align(&descriptor)).map_err(of_rt)?;
        let block = (device.take_block(rt::MemoryClass::Shared, len.size)).map_err(of_rt)?;
        let heap = rt::HeapRange {
            block: block.id,
            offset: 0,
            len: len.size,
        };
        let index = self.on.next_index(rt::IndexClass::Texture);
        let mut made = None;
        let status = self.held_while(
            |_, held| {
                let mut compute =
                    (held.compute_command_encoder(rt::DispatchType::Serial)).map_err(of_rt)?;
                compute.set_compute_pipeline_state(state).map_err(of_rt)?;
                compute.set_buffer(Some(&names), 0, 0).map_err(of_rt)?;
                compute.set_buffer(Some(&texel), 0, 1).map_err(of_rt)?;
                compute.use_heap(block.id).map_err(of_rt)?;
                (compute.dispatch_threadgroups([1; 3], [1; 3])).map_err(of_rt)?;
                compute.end_encoding();
                Ok(())
            },
            || {
                let texture =
                    (device.new_heap_texture(&descriptor, Some(index), heap, 0)).map_err(of_rt)?;
                write(&texture, AFTER)?;
                let id = texture.gpu_resource_id().to_bits().to_le_bytes();
                let contents = host_address(&names)?;
                // SAFETY: the buffer holds 8 bytes, and the one command that reads them waits
                // for the event the host has not yet set.
                unsafe { contents.as_ptr().copy_from_nonoverlapping(id.as_ptr(), 8) };
                made = Some(texture);
                Ok(())
            },
        )?;
        drop(made);
        let heap_texture = Seen {
            status,
            bytes: read(&texel, READ_BYTES)?,
        };
        Ok(HostWrites {
            texture,
            commands,
            heap_texture,
        })
    }

    /// [`crate::case::Side::host_writes_beside_the_gpus`].
    pub(super) fn writes_beside_the_gpus(&mut self) -> Answer<BesideWrites> {
        use crate::beside_writes::{BEFORE, BYTES, HOST, PITCH, ROWS, SIDE, SIZE, WRITTEN};
        let device = &self.on.device;
        let queue = self.own_queue()?;
        let event = || device.new_shared_event().map_err(of_rt);
        let (started, ended) = (event()?, event()?);
        let filled = |length: u64, byte: u8| {
            let made = self.scratch(rt::MemoryClass::Shared, length)?;
            // SAFETY: the host reaches the buffer's `length` bytes, and no command names it yet.
            unsafe {
                (host_address(&made)?.as_ptr()).write_bytes(byte, length as usize);
            }
            Ok::<_, Failure>(made)
        };
        let row = u64::from(4 * SIZE[0]);
        let source = filled(row * u64::from(SIZE[1]), WRITTEN)?;
        let long = self.scratch(rt::MemoryClass::Private, LONG_FILL_BYTES)?;
        let over = || {
            let held = filled(BYTES, BEFORE)?;
            let mut descriptor = rt::TextureDescriptor::new(
                rt::TextureType::Type2D,
                rt::PixelFormat::RGBA8Unorm,
                SIDE,
                SIDE,
            );
            descriptor.usage = rt::TextureUsage::SHADER_READ | rt::TextureUsage::RENDER_TARGET;
            let index = self.on.next_index(rt::IndexClass::Texture);
            let texture = (held.new_texture(&descriptor, Some(index), 0, PITCH)).map_err(of_rt)?;
            Ok::<_, Failure>((held, texture))
        };
        let ((blitted, into), (cleared, target)) = (over()?, over()?);
        let first = queue.command_buffer().map_err(of_rt)?;
        (first.encode_signal_event(started.as_event(), 1)).map_err(of_rt)?;
        let running = queue.command_buffer().map_err(of_rt)?;
        let mut blit = running.blit_command_encoder().map_err(of_rt)?;
        for at in 0..LONG_FILLS {
            (blit.fill_buffer(&long, 0..LONG_FILL_BYTES, at as u8)).map_err(of_rt)?;
        }
        let layout = rt::BufferLayout {
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
        };
        let [width, height] = SIZE;
        let place = rt::TexturePlace::default();
        (blit.copy_from_buffer(&source, layout, [width, height, 1], &into, place))
            .map_err(of_rt)?;
        blit.end_encoding();
        let mut pass = rt::RenderPassDescriptor {
            render_target_width: width,
            render_target_height: height,
            ..rt::RenderPassDescriptor::default()
        };
        pass.color_attachments[0].texture = Some(target);
        pass.color_attachments[0].load_action = rt::LoadAction::Clear;
        pass.color_attachments[0].store_action = rt::StoreAction::Store;
        pass.color_attachments[0].clear_color = rt::ClearColor {
            red: 1.0,
            green: 1.0,
            blue: 1.0,
            alpha: 1.0,
        };
        (running.render_command_encoder(&pass).map_err(of_rt)?).end_encoding();
        (running.encode_signal_event(ended.as_event(), 1)).map_err(of_rt)?;
        first.commit().map_err(of_rt)?;
        running.commit().map_err(of_rt)?;
        (started.wait_until_signaled_value(1, COMPLETION)).map_err(of_rt)?;
        std::thread::sleep(RUNNING_WINDOW);
        for held in [&blitted, &cleared] {
            for at in ROWS {
                // SAFETY: the row's texel bytes lie in the buffer, and no command names its texels.
                unsafe {
                    (host_address(held)?.as_ptr())
                        .add((u64::from(at) * PITCH) as usize)
                        .write_bytes(HOST, 4 * SIDE as usize);
                }
            }
        }
        let ended_before_the_write = ended.signaled_value() != 0;
        Ok(BesideWrites {
            ended_before_the_write,
            status: settled(&running, COMPLETION),
            blit: shown(&read(&blitted, BYTES)?),
            pass: shown(&read(&cleared, BYTES)?),
        })
    }

    /// [`crate::case::Side::event_wait_behind_a_running_signal`].
    pub(super) fn wait_behind_a_running_signal(
        &mut self,
        shared: bool,
    ) -> Answer<WaitBehindRunningSignal> {
        let device = &self.on.device;
        let (signalling_queue, waiting_queue) = (self.own_queue()?, self.own_queue()?);
        let (event, shared_event) = match shared {
            true => {
                let made = device.new_shared_event().map_err(of_rt)?;
                (made.as_event().clone(), Some(made))
            }
            false => (device.new_event().map_err(of_rt)?, None),
        };
        let event = &event;
        // The companion the signaller signals just before the event: still 0 when read, last, it
        // says the event's signal had not landed when the rest was read.
        let landed = device.new_shared_event().map_err(of_rt)?;
        let long = self.scratch(rt::MemoryClass::Private, LONG_FILL_BYTES)?;
        let scratch = self.scratch(rt::MemoryClass::Shared, SCRATCH)?;
        let signalling = signalling_queue.command_buffer().map_err(of_rt)?;
        let mut blit = signalling.blit_command_encoder().map_err(of_rt)?;
        for at in 0..LONG_FILLS {
            (blit.fill_buffer(&long, 0..LONG_FILL_BYTES, at as u8)).map_err(of_rt)?;
        }
        blit.end_encoding();
        (signalling.encode_signal_event(landed.as_event(), 1)).map_err(of_rt)?;
        signalling.encode_signal_event(event, 1).map_err(of_rt)?;
        let waiting = waiting_queue.command_buffer().map_err(of_rt)?;
        waiting.encode_wait_for_event(event, 1).map_err(of_rt)?;
        fill(&waiting, &scratch, 0..SCRATCH, WAITING_BYTE)?;
        let log = HandlerLog::new();
        (waiting.add_scheduled_handler(log.handler(SCHEDULED))).map_err(of_rt)?;
        (waiting.add_completed_handler(log.handler(COMPLETED))).map_err(of_rt)?;
        // The signaller first, so its signal is submitted ahead of the wait.
        signalling.commit().map_err(of_rt)?;
        waiting.commit().map_err(of_rt)?;
        std::thread::sleep(RUNNING_WINDOW);
        let waiting_while_it_runs = status(&waiting);
        let waiting_handlers_while_it_runs = log.names();
        let value_while_it_runs = shared_event.as_ref().map(rt::SharedEvent::signaled_value);
        let signalling_while_it_runs = status(&signalling);
        // Last: 0 says nothing above was read after the event's signal landed.
        let landed_before_the_reading = landed.signaled_value() != 0;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(read) = &self.read_while_running {
            let _ = read.send(());
        }
        log.wait_for(COMPLETED, COMPLETION);
        let waiting_handlers_at_the_end = log.names();
        let waiting_at_the_end = match waiting_handlers_at_the_end.iter().any(|n| n == COMPLETED) {
            true => status(&waiting),
            false => Status::NeverSettled,
        };
        Ok(WaitBehindRunningSignal {
            landed_before_the_reading,
            waiting_while_it_runs,
            waiting_handlers_while_it_runs,
            value_while_it_runs,
            signalling_while_it_runs,
            waiting_handlers_at_the_end,
            waiting_at_the_end,
            signalling_at_the_end: settled(&signalling, COMPLETION),
            bytes: read(&scratch, SCRATCH)?,
        })
    }

    /// [`crate::case::Side::signal_before_a_wait`].
    pub(super) fn signal_before_wait(&mut self) -> Answer<SignalBeforeWait> {
        let queue = self.own_queue()?;
        let event = || self.on.device.new_shared_event().map_err(of_rt);
        let (before, gate, after) = (event()?, event()?, event()?);
        let scratch = self.scratch(rt::MemoryClass::Private, SCRATCH)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        fill(&command_buffer, &scratch, 0..SCRATCH, 1)?;
        (command_buffer.encode_signal_event(before.as_event(), 1)).map_err(of_rt)?;
        (command_buffer.encode_wait_for_event(gate.as_event(), 1)).map_err(of_rt)?;
        fill(&command_buffer, &scratch, 0..SCRATCH, 2)?;
        (command_buffer.encode_signal_event(after.as_event(), 1)).map_err(of_rt)?;
        command_buffer.commit().map_err(of_rt)?;
        let raise = Raise(&gate);
        let before_landed = (before.wait_until_signaled_value(1, SIGNAL_WAIT)).map_err(of_rt)?;
        // The window the two negative facts are false in.
        std::thread::sleep(HELD_FOR);
        let after_while_pending = after.signaled_value();
        let status_while_pending = status(&command_buffer);
        drop(raise);
        let status_at_the_end = settled(&command_buffer, COMPLETION);
        Ok(SignalBeforeWait {
            before_landed,
            after_while_pending,
            status_while_pending,
            after_at_the_end: after.signaled_value(),
            status_at_the_end,
        })
    }

    /// [`crate::case::Side::scheduled_handler_order`]. The handler is held inside itself, bounded
    /// by [`HOLD_LIMIT`], while the probe reads the status and a `wait_until_scheduled` runs on a
    /// thread of its own, which a wait that never returns leaves behind.
    pub(super) fn scheduled_handler_order_probe(&mut self) -> Answer<ScheduledHandlerOrder> {
        let queue = self.own_queue()?;
        let scratch = self.scratch(rt::MemoryClass::Private, SCRATCH)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        fill(&command_buffer, &scratch, 0..SCRATCH, 1)?;
        let order: Arc<Mutex<Vec<String>>> = Arc::default();
        let (entered, entering) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let in_order = Arc::clone(&order);
        (command_buffer.add_scheduled_handler(move |own: &rt::CommandBuffer| {
            if let Ok(mut order) = in_order.lock() {
                order.push(SCHEDULED.to_owned());
            }
            let _ = entered.send(format!("{:?}", own.status()));
            let _ = released.recv_timeout(HOLD_LIMIT);
        }))
        .map_err(of_rt)?;
        let (done, completing) = mpsc::channel();
        let in_order = Arc::clone(&order);
        (command_buffer.add_completed_handler(move |own: &rt::CommandBuffer| {
            if let Ok(mut order) = in_order.lock() {
                order.push(COMPLETED.to_owned());
            }
            let _ = done.send(format!("{:?}", own.status()));
        }))
        .map_err(of_rt)?;
        let before_the_commit = status(&command_buffer);
        command_buffer.commit().map_err(of_rt)?;
        let inside_the_handler =
            (entering.recv_timeout(ARRIVAL)).map_or(Status::NeverSettled, Status::read);
        let while_the_handler_ran = status(&command_buffer);
        let returned = Arc::new(AtomicBool::new(false));
        let (answered, answer) = mpsc::channel();
        let (waited, in_wait) = (command_buffer.clone(), Arc::clone(&returned));
        std::thread::spawn(move || {
            let answer = waited.wait_until_scheduled();
            in_wait.store(true, Ordering::SeqCst);
            let _ = answered.send(answer.err().map(of_rt));
        });
        // The window the negative fact is false in.
        std::thread::sleep(WINDOW);
        let wait_returned_while_the_handler_ran = returned.load(Ordering::SeqCst);
        let _ = release.send(());
        let wait_answered = match answer.recv_timeout(ARRIVAL) {
            Ok(None) => Returned::Ok,
            Ok(Some(failure)) => Returned::Err(failure.recorded()),
            Err(_) => Returned::NotWithinTheWindow,
        };
        let inside_the_completed_handler =
            (completing.recv_timeout(ARRIVAL)).map_or(Status::NeverSettled, Status::read);
        Ok(ScheduledHandlerOrder {
            before_the_commit,
            inside_the_handler,
            while_the_handler_ran,
            wait_returned_while_the_handler_ran,
            wait_answered,
            inside_the_completed_handler,
            handler_order: order.lock().map(|order| order.clone()).unwrap_or_default(),
        })
    }

    /// [`OpenEncoder`]'s probe: the handlers and the `enqueue` between the encoder's making and its
    /// end.
    pub(super) fn handlers_with_an_encoder_open_probe(
        &mut self,
        encoder: OpenEncoder,
    ) -> Answer<HandlersWithAnEncoderOpen> {
        let queue = self.own_queue()?;
        let scratch = self.scratch(rt::MemoryClass::Private, SCRATCH)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let order: Arc<Mutex<Vec<String>>> = Arc::default();
        let named = |name: &'static str| {
            let order = Arc::clone(&order);
            move |_: &rt::CommandBuffer| {
                if let Ok(mut order) = order.lock() {
                    order.push(name.to_owned());
                }
            }
        };
        let open = || -> Answer<Status> {
            (command_buffer.add_scheduled_handler(named(SCHEDULED))).map_err(of_rt)?;
            (command_buffer.add_completed_handler(named(COMPLETED))).map_err(of_rt)?;
            command_buffer.enqueue().map_err(of_rt)?;
            Ok(status(&command_buffer))
        };
        let after_the_enqueue = match encoder {
            OpenEncoder::Blit => {
                let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                let answered = open()?;
                blit.fill_buffer(&scratch, 0..SCRATCH, 1).map_err(of_rt)?;
                blit.end_encoding();
                answered
            }
            OpenEncoder::Compute => {
                let compute = (command_buffer.compute_command_encoder(rt::DispatchType::Serial))
                    .map_err(of_rt)?;
                let answered = open()?;
                compute.end_encoding();
                answered
            }
            OpenEncoder::Render => {
                let pass = rt::RenderPassDescriptor {
                    render_target_width: 4,
                    render_target_height: 4,
                    default_raster_sample_count: 1,
                    ..rt::RenderPassDescriptor::default()
                };
                let render = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
                let answered = open()?;
                render.end_encoding();
                answered
            }
        };
        let (done, last) = mpsc::channel();
        let ended = named(ENDED);
        (command_buffer.add_completed_handler(move |own: &rt::CommandBuffer| {
            ended(own);
            let _ = done.send(format!("{:?}", own.status()));
        }))
        .map_err(of_rt)?;
        command_buffer.commit().map_err(of_rt)?;
        let in_the_last_handler =
            (last.recv_timeout(ARRIVAL)).map_or(Status::NeverSettled, Status::read);
        Ok(HandlersWithAnEncoderOpen {
            after_the_enqueue,
            handler_order: order.lock().map(|order| order.clone()).unwrap_or_default(),
            in_the_last_handler,
        })
    }
}

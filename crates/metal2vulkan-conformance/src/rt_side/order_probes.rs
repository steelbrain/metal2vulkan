//! The rt side of [`crate::case::Side::order_probe`] ([`crate::order_probes`]), on the runtime's
//! queues, events, buffer textures and indirect command buffers.

use super::api_probes::{compute, run, words_dispatch, words_of, write_words};
use super::events::{fill, of_rt, settled, Raise};
use super::RtSide;
use crate::api_probes::{ramp, Facts, BOUND, SETTLING};
use crate::case::{Answer, Handle};
use crate::event_orders::{Status, COMPLETION};
use crate::order_probes::{
    behind_a_waiter, called, corner_words, index_words, values, BehindAWaiter, Drawn, OrderProbe,
    Primitive, AFTER, AWAITED, BEFORE, BUFFER_WORDS, COMMANDS, COMPLETED_HANDLERS, CORNERS,
    ENQUEUED, EXECUTED, FILLED, FILLED_FIRST, HANDLED, HANDLER_STAYS, INDEX_ROOM, IN_TURN,
    ROW_BYTES, SCHEDULED_HANDLERS, SET_FIRST, SET_LAST, STEPPED, WAITED_BYTE, WORDS, WORKED,
};
use metal2vulkan_runtime as rt;
use std::sync::mpsc;

/// The whole of a probe's target, as a grid and as a threadgroup.
const GRID: [u32; 3] = [8, 8, 1];

/// One encoder that works on [`WORDS`] words of `buffer` from byte `at` in place.
fn encode_in_place(
    command_buffer: &rt::CommandBuffer,
    state: &rt::ComputePipelineState,
    (buffer, at): (&rt::Buffer, usize),
    k: [u32; 2],
) -> Answer<()> {
    let mut encoder = compute(command_buffer, rt::DispatchType::Serial, state)?;
    words_dispatch(&mut encoder, (buffer, at), (buffer, at), k, WORDS)?;
    encoder.end_encoding();
    Ok(())
}

/// The kernel that reads `texture`, set on `encoder`, into `out`.
fn read_texels(
    encoder: &mut rt::ComputeCommandEncoder,
    texture: &rt::Texture,
    out: &rt::Buffer,
) -> Answer<()> {
    encoder.set_texture(Some(texture), 0).map_err(of_rt)?;
    encoder.set_buffer(Some(out), 0, 0).map_err(of_rt)?;
    encoder.dispatch_threads(GRID, GRID).map_err(of_rt)
}

impl RtSide<'_> {
    /// [`crate::case::Side::order_probe`].
    pub(super) fn answer_order_probe(
        &mut self,
        probe: OrderProbe,
        library: Handle,
    ) -> Answer<Facts> {
        match probe {
            OrderProbe::EnqueuedByOneThread => self.enqueued_by_one_thread(library),
            OrderProbe::HandlersInOrder => self.handlers_in_order(library),
            OrderProbe::WaitsPassed => self.waits_passed(library),
            OrderProbe::SignalledInTheMiddle => self.signalled_in_the_middle(library),
            OrderProbe::ListenerCommits => self.listener_commits(library),
            OrderProbe::EventsAlone => self.events_alone(library),
            OrderProbe::ValueBehindAWaiter(how) => self.value_behind_a_waiter(how),
            OrderProbe::BufferTextures => self.buffer_textures(library),
            OrderProbe::IndirectCommands => self.indirect_commands(library),
        }
    }

    /// [`OrderProbe::EnqueuedByOneThread`].
    fn enqueued_by_one_thread(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let mut made = Vec::new();
        for _ in ENQUEUED {
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            command_buffer.enqueue().map_err(of_rt)?;
            made.push(command_buffer);
        }
        let encoded = std::thread::scope(|scope| {
            let threads: Vec<_> = (made.iter().zip(ENQUEUED).rev())
                .map(|(command_buffer, k)| {
                    let (state, words) = (&state, &words);
                    scope.spawn(move || {
                        let encoded = encode_in_place(command_buffer, state, (words, 0), k);
                        command_buffer.commit().is_ok() && encoded.is_ok()
                    })
                })
                .collect();
            (threads.into_iter()).all(|thread| thread.join().unwrap_or(false))
        });
        let last = made.last().expect("eight were made");
        Ok(Facts::new()
            .truth("encoded", encoded)
            .value("status", settled(last, COMPLETION).value())
            .words("words", &words_of(&words, WORDS)?))
    }

    /// [`OrderProbe::HandlersInOrder`].
    fn handlers_in_order(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let (completed, completions) = mpsc::channel::<u64>();
        let (scheduled, schedulings) = mpsc::channel::<u64>();
        let handler = |sender: &mpsc::Sender<u64>, code: u64| {
            let sender = sender.clone();
            move |_: &rt::CommandBuffer| {
                let _ = sender.send(code);
            }
        };
        let mut made = Vec::new();
        for (at, k) in ENQUEUED.into_iter().enumerate().take(HANDLED) {
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            encode_in_place(&command_buffer, &state, (&words, 0), k)?;
            for place in 0..COMPLETED_HANDLERS {
                (command_buffer
                    .add_completed_handler(handler(&completed, (10 * at + place) as u64)))
                .map_err(of_rt)?;
            }
            for place in 0..SCHEDULED_HANDLERS {
                (command_buffer
                    .add_scheduled_handler(handler(&scheduled, (10 * at + place) as u64)))
                .map_err(of_rt)?;
            }
            made.push(command_buffer);
        }
        for command_buffer in &made {
            command_buffer.commit().map_err(of_rt)?;
        }
        let mut last = Status::NeverSettled;
        for command_buffer in &made {
            last = settled(command_buffer, COMPLETION);
        }
        let heard = |calls: &mpsc::Receiver<u64>, count: usize| -> Vec<Option<u64>> {
            (0..count).map(|_| calls.recv_timeout(BOUND).ok()).collect()
        };
        let completions = heard(&completions, HANDLED * COMPLETED_HANDLERS);
        let schedulings = heard(&schedulings, HANDLED * SCHEDULED_HANDLERS);
        let facts = Facts::new().value("status", last.value());
        let facts = called(facts, "completed", &completions);
        Ok(called(facts, "scheduled", &schedulings).words("words", &words_of(&words, WORDS)?))
    }

    /// [`OrderProbe::WaitsPassed`].
    fn waits_passed(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "aor_words")?;
        let count = AWAITED.len();
        let words = self.shared_words(&ramp(1, count * WORDS), count * WORDS)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let mut made = Vec::new();
        for (at, awaited) in AWAITED.into_iter().enumerate() {
            let queue = self.own_queue()?;
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            (command_buffer.encode_wait_for_event(event.as_event(), awaited)).map_err(of_rt)?;
            encode_in_place(&command_buffer, &state, (&words, 4 * WORDS * at), BEFORE)?;
            command_buffer.commit().map_err(of_rt)?;
            made.push(command_buffer);
        }
        event.set_signaled_value(SET_FIRST);
        let mut facts = Facts::new();
        let (last, passed) = made.split_last().expect("four were made");
        for (at, command_buffer) in passed.iter().enumerate() {
            let status = settled(command_buffer, COMPLETION);
            facts = facts.value(format!("{at}/status"), status.value());
        }
        std::thread::sleep(SETTLING);
        let held = words_of(&words, count * WORDS);
        event.set_signaled_value(SET_LAST);
        Ok(facts
            .words("the-last-before-its-value", &held?[(count - 1) * WORDS..])
            .value("last/status", settled(last, COMPLETION).value())
            .words("words", &words_of(&words, count * WORDS)?))
    }

    /// [`OrderProbe::SignalledInTheMiddle`].
    fn signalled_in_the_middle(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, 2 * WORDS), 2 * WORDS)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let (sender, seen) = mpsc::channel::<Vec<u32>>();
        let (own, raised) = (words.clone(), event.clone());
        (event.notify_listener(1, move |_| {
            let _ = sender.send(words_of(&own, WORDS).unwrap_or_default());
            raised.set_signaled_value(2);
        }))
        .map_err(of_rt)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        encode_in_place(&command_buffer, &state, (&words, 0), BEFORE)?;
        (command_buffer.encode_signal_event(event.as_event(), 1)).map_err(of_rt)?;
        (command_buffer.encode_wait_for_event(event.as_event(), 2)).map_err(of_rt)?;
        encode_in_place(&command_buffer, &state, (&words, 4 * WORDS), AFTER)?;
        command_buffer.commit().map_err(of_rt)?;
        let host = event.wait_until_signaled_value(1, BOUND);
        let heard = seen.recv_timeout(BOUND).ok();
        let status = settled(&command_buffer, COMPLETION);
        event.set_signaled_value(2);
        Ok(Facts::new()
            .truth("the-hosts-wait-answers", host.map_err(of_rt)?)
            .truth("the-listener-is-called", heard.is_some())
            .words("words-in-the-middle", &heard.unwrap_or_default())
            .value("status", status.value())
            .words("words", &words_of(&words, 2 * WORDS)?))
    }

    /// [`OrderProbe::ListenerCommits`].
    fn listener_commits(&self, library: Handle) -> Answer<Facts> {
        let (queue, other) = (self.own_queue()?, self.own_queue()?);
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let (sender, committed) = mpsc::channel::<bool>();
        let (own_state, own_words, own_event) = (state.clone(), words.clone(), event.clone());
        (event.notify_listener(1, move |_| {
            let made = (other.command_buffer().map_err(of_rt)).and_then(|command_buffer| {
                encode_in_place(&command_buffer, &own_state, (&own_words, 0), ENQUEUED[1])?;
                (command_buffer.encode_signal_event(own_event.as_event(), 2)).map_err(of_rt)?;
                command_buffer.commit().map_err(of_rt)
            });
            let _ = sender.send(made.is_ok());
        }))
        .map_err(of_rt)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        encode_in_place(&command_buffer, &state, (&words, 0), BEFORE)?;
        (command_buffer.encode_signal_event(event.as_event(), 1)).map_err(of_rt)?;
        (command_buffer.encode_wait_for_event(event.as_event(), 2)).map_err(of_rt)?;
        encode_in_place(&command_buffer, &state, (&words, 0), AFTER)?;
        command_buffer.commit().map_err(of_rt)?;
        let committed = committed.recv_timeout(BOUND).unwrap_or(false);
        let status = settled(&command_buffer, COMPLETION);
        event.set_signaled_value(2);
        Ok(Facts::new()
            .truth("committed-in-the-listener", committed)
            .value("status", status.value())
            .words("words", &words_of(&words, WORDS)?))
    }

    /// [`OrderProbe::EventsAlone`].
    fn events_alone(&self, library: Handle) -> Answer<Facts> {
        let queues = [self.own_queue()?, self.own_queue()?];
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let mut made = Vec::new();
        for at in 0..IN_TURN {
            let command_buffer = queues[at % 2].command_buffer().map_err(of_rt)?;
            if at > 0 {
                (command_buffer.encode_wait_for_event(event.as_event(), at as u64))
                    .map_err(of_rt)?;
            }
            (command_buffer.encode_signal_event(event.as_event(), at as u64 + 1)).map_err(of_rt)?;
            made.push(command_buffer);
        }
        let raise = Raise(&event);
        let second = made.iter().skip(1).step_by(2);
        for command_buffer in second.chain(made.iter().step_by(2)) {
            command_buffer.commit().map_err(of_rt)?;
        }
        let reached = event.wait_until_signaled_value(IN_TURN as u64, BOUND);
        drop(raise);
        let behind = queues[0].command_buffer().map_err(of_rt)?;
        (behind.encode_wait_for_event(event.as_event(), 1)).map_err(of_rt)?;
        encode_in_place(&behind, &state, (&words, 0), BEFORE)?;
        let status = run(&behind)?;
        Ok(Facts::new()
            .truth("the-last-signal-is-reached", reached.map_err(of_rt)?)
            .count("signaled-value", event.signaled_value())
            .value("behind/status", status.value())
            .words("words", &words_of(&words, WORDS)?))
    }

    /// [`OrderProbe::ValueBehindAWaiter`].
    fn value_behind_a_waiter(&self, how: BehindAWaiter) -> Answer<Facts> {
        let queues = [self.own_queue()?, self.own_queue()?];
        let (large, small) = (
            self.shared_words(&[], FILLED_FIRST)?,
            self.shared_words(&[], 1)?,
        );
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let signals = queues[0].command_buffer().map_err(of_rt)?;
        fill(&signals, &large, 0..4 * FILLED_FIRST as u64, 1)?;
        for value in 1..=how.signals {
            (signals.encode_signal_event(event.as_event(), value)).map_err(of_rt)?;
        }
        (signals.add_completed_handler(|_| std::thread::sleep(HANDLER_STAYS))).map_err(of_rt)?;
        let waits = queues[1].command_buffer().map_err(of_rt)?;
        (waits.encode_wait_for_event(event.as_event(), how.awaited)).map_err(of_rt)?;
        fill(&waits, &small, 0..4, WAITED_BYTE)?;
        let (sender, seen) = mpsc::channel::<[u64; 2]>();
        if how.in_its_handler {
            let own = event.clone();
            (waits.add_completed_handler(move |_| {
                let _ = sender.send([own.signaled_value(), own.signaled_value()]);
            }))
            .map_err(of_rt)?;
        }
        let both = [&signals, &waits];
        for at in if how.waiter_first { [1, 0] } else { [0, 1] } {
            both[at].commit().map_err(of_rt)?;
        }
        let waiter = settled(&waits, COMPLETION);
        let reads = match how.in_its_handler {
            true => seen.recv_timeout(BOUND).ok(),
            false => Some([event.signaled_value(), event.signaled_value()]),
        };
        let word = words_of(&small, 1)?;
        let signaller = settled(&signals, COMPLETION);
        let last = (signaller, event.signaled_value());
        Ok(behind_a_waiter(how, (waiter, &word), reads, last))
    }

    /// [`OrderProbe::BufferTextures`].
    fn buffer_textures(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let fill = self.state_named(library, "aor_fill")?;
        let step = self.state_named(library, "aor_step")?;
        let texels = self.state_named(library, "aor_texels")?;
        let words = self.state_named(library, "aor_words")?;
        let bytes = 4 * BUFFER_WORDS as u64;
        let buffer = self.scratch(rt::MemoryClass::Private, bytes)?;
        let mut descriptor =
            rt::TextureDescriptor::new(rt::TextureType::Type2D, rt::PixelFormat::R32Uint, 8, 8);
        descriptor.usage = rt::TextureUsage::SHADER_READ | rt::TextureUsage::SHADER_WRITE;
        descriptor.storage_mode = rt::StorageMode::Private;
        let over = || {
            let index = self.on.next_index(rt::IndexClass::Texture);
            (buffer.new_texture(&descriptor, Some(index), 0, ROW_BYTES as u64)).map_err(of_rt)
        };
        let (first, second) = (over()?, over()?);
        let fences = [(); 5].map(|()| self.on.device.new_fence());
        let out = self.shared_words(&[], WORDS + BUFFER_WORDS)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
        blit.fill_buffer(&buffer, 0..bytes, 0).map_err(of_rt)?;
        blit.update_fence(&fences[0]).map_err(of_rt)?;
        blit.end_encoding();
        for at in 0..4 {
            let state = [&fill, &words, &texels, &step][at];
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, state)?;
            encoder.wait_for_fence(&fences[at]).map_err(of_rt)?;
            match at {
                1 => {
                    let whole = (&buffer, 0);
                    words_dispatch(&mut encoder, whole, whole, WORKED, BUFFER_WORDS)?;
                }
                2 => read_texels(&mut encoder, &second, &out)?,
                _ => {
                    let (texture, k) = match at {
                        0 => (&first, FILLED),
                        _ => (&second, STEPPED),
                    };
                    let k: Vec<u8> = k.iter().flat_map(|word| word.to_le_bytes()).collect();
                    encoder.set_texture(Some(texture), 0).map_err(of_rt)?;
                    encoder.set_bytes(&k, 0).map_err(of_rt)?;
                    encoder.dispatch_threads(GRID, GRID).map_err(of_rt)?;
                }
            }
            encoder.update_fence(&fences[at + 1]).map_err(of_rt)?;
            encoder.end_encoding();
        }
        let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
        blit.wait_for_fence(&fences[4]).map_err(of_rt)?;
        (blit.copy_from_buffer_to_buffer(&buffer, 0, &out, 4 * WORDS as u64, bytes))
            .map_err(of_rt)?;
        blit.end_encoding();
        let status = run(&command_buffer)?;
        let read = words_of(&out, WORDS + BUFFER_WORDS)?;
        Ok(Facts::new()
            .value("status", status.value())
            .words("texels", &read[..WORDS])
            .words("buffer", &read[WORDS..]))
    }

    /// The render pipeline of the commands, made for indirect command buffers.
    fn command_pipeline(&self, library: Handle) -> Answer<rt::RenderPipelineState> {
        let on = self.on;
        let mut descriptor = rt::RenderPipelineDescriptor::new(self.kernel(library, "aor_corner")?);
        descriptor.fragment = Some(self.kernel(library, "aor_value")?);
        descriptor.support_indirect_command_buffers = true;
        descriptor.color_attachments[0] =
            Some(rt::ColorAttachmentDescriptor::new(rt::PixelFormat::R32Uint));
        (on.device)
            .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))
    }

    /// The probe's commands, encoded by the host over `corners`, `indices` and `values`.
    fn probe_commands(
        &self,
        state: &rt::RenderPipelineState,
        [corners, indices, values]: [&rt::Buffer; 3],
    ) -> Answer<rt::IndirectCommandBuffer> {
        let mut descriptor = rt::IndirectCommandBufferDescriptor::new();
        descriptor.command_types =
            rt::IndirectCommandType::DRAW | rt::IndirectCommandType::DRAW_INDEXED;
        descriptor.inherit_pipeline_state = false;
        descriptor.inherit_buffers = false;
        descriptor.max_vertex_buffer_bind_count = 1;
        descriptor.max_fragment_buffer_bind_count = 1;
        let made = (self.on.device)
            .new_indirect_command_buffer(&descriptor, COMMANDS.len() as u32)
            .map_err(of_rt)?;
        for (at, command) in COMMANDS.iter().enumerate() {
            let Some(command) = command else { continue };
            let kind = match command.primitive {
                Primitive::Point => rt::PrimitiveType::Point,
                Primitive::Triangle => rt::PrimitiveType::Triangle,
                Primitive::TriangleStrip => rt::PrimitiveType::TriangleStrip,
            };
            let encoder = made.indirect_render_command(at as u32).map_err(of_rt)?;
            encoder.set_render_pipeline_state(state).map_err(of_rt)?;
            (encoder.set_vertex_buffer(Some(corners), (8 * CORNERS * at) as u64, 0))
                .map_err(of_rt)?;
            (encoder.set_fragment_buffer(Some(values), 4 * at as u64, 0)).map_err(of_rt)?;
            match command.drawn {
                Drawn::Corners => {
                    encoder.draw_primitives(kind, 0, command.count, command.instances, 0)
                }
                Drawn::Indexed { wide, base_vertex } => {
                    let indices = rt::IndexBuffer {
                        buffer: indices,
                        offset: (INDEX_ROOM * at) as u64,
                        index_type: match wide {
                            true => rt::IndexType::UInt32,
                            false => rt::IndexType::UInt16,
                        },
                    };
                    encoder.draw_indexed_primitives(
                        kind,
                        command.count,
                        indices,
                        command.instances,
                        base_vertex as i32,
                        0,
                    )
                }
            }
            .map_err(of_rt)?;
            if command.reset {
                encoder.reset();
            }
        }
        Ok(made)
    }

    /// [`OrderProbe::IndirectCommands`]. The runtime's compute pipelines take no word of indirect
    /// command buffers: each is dispatched directly.
    fn indirect_commands(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.command_pipeline(library)?;
        let texels = self.state_named(library, "aor_texels")?;
        let direct = self.state_named(library, "aor_words")?;
        let corners = self.shared_words(&corner_words(0), corner_words(0).len())?;
        let indices = self.shared_words(&index_words(), index_words().len())?;
        let drawn = self.shared_words(&values(0), COMMANDS.len())?;
        let commands = self.probe_commands(&state, [&corners, &indices, &drawn])?;
        let mut target =
            rt::TextureDescriptor::new(rt::TextureType::Type2D, rt::PixelFormat::R32Uint, 8, 8);
        target.usage = rt::TextureUsage::RENDER_TARGET | rt::TextureUsage::SHADER_READ;
        target.storage_mode = rt::StorageMode::Private;
        let index = self.on.next_index(rt::IndexClass::Texture);
        let target = (self.on.device.new_texture(&target, Some(index))).map_err(of_rt)?;
        let mut facts = Facts::new().count("size", commands.size().into());
        for (frame, [first, count]) in EXECUTED.into_iter().enumerate() {
            write_words(&corners, 0, &corner_words(frame))?;
            write_words(&drawn, 0, &values(frame))?;
            let out = self.shared_words(&[], 2 * WORDS)?;
            let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
            let mut pass = rt::RenderPassDescriptor::default();
            let attachment = &mut pass.color_attachments[0];
            attachment.texture = Some(target.clone());
            attachment.load_action = rt::LoadAction::Clear;
            attachment.clear_color = rt::ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            };
            attachment.store_action = rt::StoreAction::Store;
            let mut encoder = command_buffer
                .render_command_encoder(&pass)
                .map_err(of_rt)?;
            for buffer in [&corners, &indices, &drawn] {
                (encoder.use_resource(rt::Resource::Buffer(buffer), rt::ResourceUsage::READ))
                    .map_err(of_rt)?;
            }
            self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
            (encoder.execute_commands_in_buffer(&commands, first..first + count)).map_err(of_rt)?;
            encoder.end_encoding();
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &texels)?;
            read_texels(&mut encoder, &target, &out)?;
            (encoder.set_compute_pipeline_state(&direct)).map_err(of_rt)?;
            words_dispatch(&mut encoder, (&out, 4 * WORDS), (&out, 0), BEFORE, WORDS)?;
            encoder.end_encoding();
            let status = run(&command_buffer)?;
            let read = words_of(&out, 2 * WORDS)?;
            facts = facts
                .value(format!("frame/{frame}/status"), status.value())
                .words(format!("frame/{frame}/texels"), &read[..WORDS])
                .words(format!("frame/{frame}/dispatched-directly"), &read[WORDS..]);
        }
        Ok(facts)
    }
}

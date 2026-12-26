//! Metal's side of [`crate::case::Side::order_probe`] ([`crate::order_probes`]).

use super::api_probes::{
    run, words_dispatch, words_of, write_words, Buffer, CommandBuffer, Compute,
};
use super::{
    blit_encoder, command_buffer_of, completion_channel, compute_encoder, fill_range, new_queue,
    settled, size, status_word, waited, MetalSide,
};
use crate::api_probes::{ramp, Facts, BOUND, SETTLING};
use crate::case::{Answer, Failure, Handle};
use crate::event_orders::Status;
use crate::order_probes::{
    behind_a_waiter, called, corner_words, index_words, values, BehindAWaiter, Drawn, OrderProbe,
    Primitive, AFTER, AWAITED, BEFORE, BUFFER_WORDS, COMMANDS, COMPLETED_HANDLERS, CORNERS,
    ENQUEUED, EXECUTED, FILLED, FILLED_FIRST, HANDLED, HANDLER_STAYS, INDEX_ROOM, IN_TURN,
    ROW_BYTES, SCHEDULED_HANDLERS, SET_FIRST, SET_LAST, STEPPED, WAITED_BYTE, WORDS, WORKED,
};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLComputePipelineDescriptor, MTLDevice, MTLFence, MTLIndexType,
    MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType,
    MTLIndirectRenderCommand, MTLLoadAction, MTLPipelineOption, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLRenderStages, MTLResourceOptions, MTLResourceUsage, MTLSharedEvent,
    MTLSharedEventListener, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage,
};
use std::ptr::NonNull;
use std::sync::mpsc;

type SharedEvent = Retained<ProtocolObject<dyn MTLSharedEvent>>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Fence = Retained<ProtocolObject<dyn MTLFence>>;

/// Objects one thread hands another.
pub(super) struct Handed<T>(pub(super) T);

// SAFETY: Metal's command buffers, pipelines and buffers may be used from any thread, one thread at
// a time each, and a handed command buffer is the receiving thread's alone.
unsafe impl<T> Send for Handed<T> {}

impl<T> Handed<T> {
    /// The object: a call, so a closure captures the whole of it.
    pub(super) fn take(self) -> T {
        self.0
    }
}

/// One encoder that works on `words` of `buffer` from byte `at` in place.
fn encode_in_place(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    state: &Compute,
    (buffer, at): (&Buffer, usize),
    k: [u32; 2],
) -> Answer<()> {
    let encoder = compute_encoder(command_buffer)?;
    encoder.setComputePipelineState(state);
    words_dispatch(&encoder, (buffer, at), (buffer, at), k, WORDS);
    encoder.endEncoding();
    Ok(())
}

impl MetalSide {
    /// [`crate::case::Side::order_probe`].
    pub(super) fn answer_order_probe(
        &mut self,
        probe: OrderProbe,
        library: Handle,
    ) -> Answer<Facts> {
        autoreleasepool(|_| match probe {
            OrderProbe::EnqueuedByOneThread => self.enqueued_by_one_thread(library),
            OrderProbe::HandlersInOrder => self.handlers_in_order(library),
            OrderProbe::WaitsPassed => self.waits_passed(library),
            OrderProbe::SignalledInTheMiddle => self.signalled_in_the_middle(library),
            OrderProbe::ListenerCommits => self.listener_commits(library),
            OrderProbe::EventsAlone => self.events_alone(library),
            OrderProbe::ValueBehindAWaiter(how) => self.value_behind_a_waiter(how),
            OrderProbe::BufferTextures => self.buffer_textures(library),
            OrderProbe::IndirectCommands => self.indirect_commands(library),
        })
    }

    fn probe_event(&self) -> Answer<SharedEvent> {
        (self.device.newSharedEvent())
            .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))
    }

    /// [`OrderProbe::EnqueuedByOneThread`].
    fn enqueued_by_one_thread(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let mut made: Vec<CommandBuffer> = Vec::new();
        for _ in ENQUEUED {
            let command_buffer = command_buffer_of(&queue)?;
            command_buffer.enqueue();
            made.push(command_buffer);
        }
        let last = made.last().expect("eight were made").clone();
        let done = completion_channel(&last);
        let encoded = std::thread::scope(|scope| {
            // The threads start in the reverse of the enqueue order.
            let threads: Vec<_> = (made.iter().zip(ENQUEUED).rev())
                .map(|(command_buffer, k)| {
                    let own = Handed((command_buffer.clone(), state.clone(), words.clone()));
                    scope.spawn(move || {
                        let (command_buffer, state, words) = own.take();
                        let encoded = encode_in_place(&command_buffer, &state, (&words, 0), k);
                        command_buffer.commit();
                        encoded.is_ok()
                    })
                })
                .collect();
            (threads.into_iter()).all(|thread| thread.join().unwrap_or(false))
        });
        Ok(Facts::new()
            .truth("encoded", encoded)
            .value("status", settled(&done, &last).value())
            .words("words", &words_of(&words, WORDS)))
    }

    /// [`OrderProbe::HandlersInOrder`].
    fn handlers_in_order(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let (completed, completions) = mpsc::channel::<u64>();
        let (scheduled, schedulings) = mpsc::channel::<u64>();
        let handler = |sender: &mpsc::Sender<u64>, code: u64| {
            let sender = sender.clone();
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let _ = sender.send(code);
            })
        };
        let mut last = Status::NeverSettled;
        let mut made = Vec::new();
        for (at, k) in ENQUEUED.into_iter().enumerate().take(HANDLED) {
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            encode_in_place(&command_buffer, &state, (&words, 0), k)?;
            for place in 0..COMPLETED_HANDLERS {
                let block = handler(&completed, (10 * at + place) as u64);
                // SAFETY: Metal copies the block as it takes it.
                unsafe { command_buffer.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };
            }
            for place in 0..SCHEDULED_HANDLERS {
                let block = handler(&scheduled, (10 * at + place) as u64);
                // SAFETY: as above.
                unsafe { command_buffer.addScheduledHandler(block2::RcBlock::as_ptr(&block)) };
            }
            made.push((completion_channel(&command_buffer), command_buffer));
        }
        for (_, command_buffer) in &made {
            command_buffer.commit();
        }
        for (done, command_buffer) in &made {
            last = settled(done, command_buffer);
        }
        let heard = |calls: &mpsc::Receiver<u64>, count: usize| -> Vec<Option<u64>> {
            (0..count).map(|_| calls.recv_timeout(BOUND).ok()).collect()
        };
        let completions = heard(&completions, HANDLED * COMPLETED_HANDLERS);
        let schedulings = heard(&schedulings, HANDLED * SCHEDULED_HANDLERS);
        let facts = Facts::new().value("status", last.value());
        let facts = called(facts, "completed", &completions);
        Ok(called(facts, "scheduled", &schedulings).words("words", &words_of(&words, WORDS)))
    }

    /// [`OrderProbe::WaitsPassed`].
    fn waits_passed(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "aor_words")?;
        let count = AWAITED.len();
        let words = self.shared_words(&ramp(1, count * WORDS), count * WORDS)?;
        let event = self.probe_event()?;
        let mut made = Vec::new();
        for (at, awaited) in AWAITED.into_iter().enumerate() {
            let queue = new_queue(&self.device)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            command_buffer.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), awaited);
            encode_in_place(&command_buffer, &state, (&words, 4 * WORDS * at), BEFORE)?;
            let done = completion_channel(&command_buffer);
            command_buffer.commit();
            made.push((done, command_buffer));
        }
        event.setSignaledValue(SET_FIRST);
        let mut facts = Facts::new();
        let (last, passed) = made.split_last().expect("four were made");
        for (at, (done, command_buffer)) in passed.iter().enumerate() {
            facts = facts.value(
                format!("{at}/status"),
                settled(done, command_buffer).value(),
            );
        }
        std::thread::sleep(SETTLING);
        let held = words_of(&words, count * WORDS)[(count - 1) * WORDS..].to_vec();
        facts = facts.words("the-last-before-its-value", &held);
        event.setSignaledValue(SET_LAST);
        Ok(facts
            .value("last/status", settled(&last.0, &last.1).value())
            .words("words", &words_of(&words, count * WORDS)))
    }

    /// A block the event calls once at `value`, and the listener that holds its queue.
    fn listen(
        event: &SharedEvent,
        value: u64,
        heard: impl Fn() + 'static,
    ) -> Retained<MTLSharedEventListener> {
        let listener: Retained<MTLSharedEventListener> = MTLSharedEventListener::new();
        let block = block2::RcBlock::new(
            move |_: NonNull<ProtocolObject<dyn MTLSharedEvent>>, _: u64| heard(),
        );
        // SAFETY: Metal copies the block as it takes it.
        unsafe {
            event.notifyListener_atValue_block(&listener, value, block2::RcBlock::as_ptr(&block));
        }
        listener
    }

    /// [`OrderProbe::SignalledInTheMiddle`].
    fn signalled_in_the_middle(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, 2 * WORDS), 2 * WORDS)?;
        let event = self.probe_event()?;
        let raised = event.clone();
        let (sender, seen) = mpsc::channel::<()>();
        let (own, first) = (words.clone(), mpsc::channel::<Vec<u32>>());
        let listener = Self::listen(&event, 1, move || {
            // The words the work before the signal wrote, while the rest of it waits.
            let _ = first.0.send(words_of(&own, WORDS));
            let _ = sender.send(());
            raised.setSignaledValue(2);
        });
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        encode_in_place(&command_buffer, &state, (&words, 0), BEFORE)?;
        command_buffer.encodeSignalEvent_value(ProtocolObject::from_ref(&*event), 1);
        command_buffer.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 2);
        encode_in_place(&command_buffer, &state, (&words, 4 * WORDS), AFTER)?;
        let done = completion_channel(&command_buffer);
        command_buffer.commit();
        let host = event.waitUntilSignaledValue_timeoutMS(1, BOUND.as_millis() as u64);
        let listened = seen.recv_timeout(BOUND).is_ok();
        let status = settled(&done, &command_buffer);
        // Nothing stays held where the listener was not called.
        event.setSignaledValue(2);
        drop(listener);
        Ok(Facts::new()
            .truth("the-hosts-wait-answers", host)
            .truth("the-listener-is-called", listened)
            .words(
                "words-in-the-middle",
                &first.1.try_recv().unwrap_or_default(),
            )
            .value("status", status.value())
            .words("words", &words_of(&words, 2 * WORDS)))
    }

    /// [`OrderProbe::ListenerCommits`].
    fn listener_commits(&self, library: Handle) -> Answer<Facts> {
        let (queue, other) = (new_queue(&self.device)?, new_queue(&self.device)?);
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let event = self.probe_event()?;
        let (own_state, own_words, own_event) = (state.clone(), words.clone(), event.clone());
        let (sender, committed) = mpsc::channel::<bool>();
        let listener = Self::listen(&event, 1, move || {
            let made = command_buffer_of(&other).and_then(|command_buffer| {
                encode_in_place(&command_buffer, &own_state, (&own_words, 0), ENQUEUED[1])?;
                command_buffer.encodeSignalEvent_value(ProtocolObject::from_ref(&*own_event), 2);
                command_buffer.commit();
                Ok(())
            });
            let _ = sender.send(made.is_ok());
        });
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        encode_in_place(&command_buffer, &state, (&words, 0), BEFORE)?;
        command_buffer.encodeSignalEvent_value(ProtocolObject::from_ref(&*event), 1);
        command_buffer.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 2);
        encode_in_place(&command_buffer, &state, (&words, 0), AFTER)?;
        let done = completion_channel(&command_buffer);
        command_buffer.commit();
        let committed = committed.recv_timeout(BOUND).unwrap_or(false);
        let status = settled(&done, &command_buffer);
        event.setSignaledValue(2);
        drop(listener);
        Ok(Facts::new()
            .truth("committed-in-the-listener", committed)
            .value("status", status.value())
            .words("words", &words_of(&words, WORDS)))
    }

    /// [`OrderProbe::EventsAlone`].
    fn events_alone(&self, library: Handle) -> Answer<Facts> {
        let queues = [new_queue(&self.device)?, new_queue(&self.device)?];
        let state = self.state_named(library, "aor_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let event = self.probe_event()?;
        let mut made: Vec<CommandBuffer> = Vec::new();
        for at in 0..IN_TURN {
            let command_buffer = command_buffer_of(&queues[at % 2])?;
            let event = ProtocolObject::from_ref(&*event);
            if at > 0 {
                command_buffer.encodeWaitForEvent_value(event, at as u64);
            }
            command_buffer.encodeSignalEvent_value(event, at as u64 + 1);
            made.push(command_buffer);
        }
        // The second queue's go first, so every one of them waits.
        for command_buffer in made.iter().skip(1).step_by(2) {
            command_buffer.commit();
        }
        for command_buffer in made.iter().step_by(2) {
            command_buffer.commit();
        }
        let bound = BOUND.as_millis() as u64;
        let reached = event.waitUntilSignaledValue_timeoutMS(IN_TURN as u64, bound);
        // A wait for a value already passed.
        let behind: CommandBuffer = command_buffer_of(&queues[0])?;
        behind.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
        encode_in_place(&behind, &state, (&words, 0), BEFORE)?;
        let status = run(&behind);
        Ok(Facts::new()
            .truth("the-last-signal-is-reached", reached)
            .count("signaled-value", event.signaledValue())
            .value("behind/status", status.value())
            .words("words", &words_of(&words, WORDS)))
    }

    /// [`OrderProbe::ValueBehindAWaiter`]. Both command buffers are committed before either is
    /// waited for, so the wait ends.
    fn value_behind_a_waiter(&self, how: BehindAWaiter) -> Answer<Facts> {
        type Handler = dyn Fn(NonNull<ProtocolObject<dyn MTLCommandBuffer>>);
        let queues = [new_queue(&self.device)?, new_queue(&self.device)?];
        let (large, small) = (
            self.shared_words(&[], FILLED_FIRST)?,
            self.shared_words(&[], 1)?,
        );
        let event = self.probe_event()?;
        let signals = command_buffer_of(&queues[0])?;
        fill_range(&signals, &large, 0..4 * FILLED_FIRST as u64, 1)?;
        for value in 1..=how.signals {
            signals.encodeSignalEvent_value(ProtocolObject::from_ref(&*event), value);
        }
        let stays: block2::RcBlock<Handler> =
            block2::RcBlock::new(|_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                std::thread::sleep(HANDLER_STAYS);
            });
        // SAFETY: the block lives past the buffer's last handler, which is awaited below.
        unsafe { signals.addCompletedHandler(block2::RcBlock::as_ptr(&stays)) };
        let signalled = completion_channel(&signals);
        let waits = command_buffer_of(&queues[1])?;
        waits.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), how.awaited);
        fill_range(&waits, &small, 0..4, WAITED_BYTE)?;
        let (sender, seen) = mpsc::channel::<[u64; 2]>();
        let own = event.clone();
        let reads: block2::RcBlock<Handler> =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let _ = sender.send([own.signaledValue(), own.signaledValue()]);
            });
        if how.in_its_handler {
            // SAFETY: as above, awaited by its message.
            unsafe { waits.addCompletedHandler(block2::RcBlock::as_ptr(&reads)) };
        }
        let both = [&signals, &waits];
        for at in if how.waiter_first { [1, 0] } else { [0, 1] } {
            both[at].commit();
        }
        waited(&waits);
        let reads = match how.in_its_handler {
            true => seen.recv_timeout(BOUND).ok(),
            false => Some([event.signaledValue(), event.signaledValue()]),
        };
        let waiter = Status::read(status_word(waits.status()));
        let word = words_of(&small, 1);
        let signaller = settled(&signalled, &signals);
        let last = (signaller, event.signaledValue());
        Ok(behind_a_waiter(how, (waiter, &word), reads, last))
    }

    /// [`OrderProbe::BufferTextures`].
    fn buffer_textures(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let fill = self.state_named(library, "aor_fill")?;
        let step = self.state_named(library, "aor_step")?;
        let texels = self.state_named(library, "aor_texels")?;
        let words = self.state_named(library, "aor_words")?;
        let options = MTLResourceOptions::StorageModePrivate
            | MTLResourceOptions::HazardTrackingModeUntracked;
        let bytes = 4 * BUFFER_WORDS;
        let buffer = self.probe_buffer(bytes as u64, options)?;
        // SAFETY: a width and a height Metal takes.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Uint,
                8,
                8,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        descriptor.setResourceOptions(options);
        let over = || -> Answer<Texture> {
            (buffer.newTextureWithDescriptor_offset_bytesPerRow(&descriptor, 0, ROW_BYTES))
                .ok_or_else(|| Failure::named("NewTextureOverBuffer", "returned nil"))
        };
        let (first, second) = (over()?, over()?);
        let mut fences: Vec<Fence> = Vec::new();
        for _ in 0..5 {
            fences.push(
                (self.device.newFence())
                    .ok_or_else(|| Failure::named("NewFence", "returned nil"))?,
            );
        }
        let out = self.shared_words(&[], WORDS + BUFFER_WORDS)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let blit = blit_encoder(&command_buffer)?;
        blit.fillBuffer_range_value(&buffer, NSRange::new(0, bytes), 0);
        blit.updateFence(&fences[0]);
        blit.endEncoding();
        let grid = size([8, 8, 1]);
        for at in 0..4 {
            let encoder = compute_encoder(&command_buffer)?;
            encoder.waitForFence(&fences[at]);
            let texel_step = |state: &Compute, texture: &Texture, k: [u32; 2]| {
                encoder.setComputePipelineState(state);
                let k: Vec<u8> = k.iter().flat_map(|word| word.to_le_bytes()).collect();
                // SAFETY: the kernel works on the 8x8 texture and reads the eight bytes copied.
                unsafe {
                    encoder.setTexture_atIndex(Some(texture), 0);
                    encoder.setBytes_length_atIndex(NonNull::from(&k[..]).cast(), 8, 0);
                }
                encoder.dispatchThreads_threadsPerThreadgroup(grid, grid);
            };
            match at {
                0 => texel_step(&fill, &first, FILLED),
                1 => {
                    encoder.setComputePipelineState(&words);
                    let whole = (&buffer, 0);
                    words_dispatch(&encoder, whole, whole, WORKED, BUFFER_WORDS);
                }
                2 => {
                    encoder.setComputePipelineState(&texels);
                    // SAFETY: the kernel reads the texture and writes a word a texel.
                    unsafe {
                        encoder.setTexture_atIndex(Some(&second), 0);
                        encoder.setBuffer_offset_atIndex(Some(&out), 0, 0);
                    }
                    encoder.dispatchThreads_threadsPerThreadgroup(grid, grid);
                }
                _ => texel_step(&step, &second, STEPPED),
            }
            encoder.updateFence(&fences[at + 1]);
            encoder.endEncoding();
        }
        let blit = blit_encoder(&command_buffer)?;
        blit.waitForFence(&fences[4]);
        // SAFETY: the buffer's bytes, behind the texels' words.
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &buffer,
                0,
                &out,
                4 * WORDS,
                bytes,
            );
        }
        blit.endEncoding();
        let status = run(&command_buffer);
        let read = words_of(&out, WORDS + BUFFER_WORDS);
        Ok(Facts::new()
            .value("status", status.value())
            .words("texels", &read[..WORDS])
            .words("buffer", &read[WORDS..]))
    }

    /// The render pipeline of the commands, made for indirect command buffers.
    fn command_pipeline(
        &self,
        library: Handle,
    ) -> Answer<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&*self.function_of(library, "aor_corner")?));
        descriptor.setFragmentFunction(Some(&*self.function_of(library, "aor_value")?));
        descriptor.setSupportIndirectCommandBuffers(true);
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setPixelFormat(MTLPixelFormat::R32Uint);
        (self.device)
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|error| Failure::named("NewRenderPipelineState", error.to_string()))
    }

    /// The probe's commands, encoded by the host over `corners`, `indices` and `values`.
    fn probe_commands(
        &self,
        state: &ProtocolObject<dyn MTLRenderPipelineState>,
        [corners, indices, values]: [&Buffer; 3],
    ) -> Answer<Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>> {
        let descriptor = MTLIndirectCommandBufferDescriptor::new();
        descriptor
            .setCommandTypes(MTLIndirectCommandType::Draw | MTLIndirectCommandType::DrawIndexed);
        descriptor.setInheritPipelineState(false);
        descriptor.setInheritBuffers(false);
        descriptor.setMaxVertexBufferBindCount(1);
        descriptor.setMaxFragmentBufferBindCount(1);
        // SAFETY: the count is the commands the probe states.
        let made = unsafe {
            (self.device).newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                &descriptor,
                COMMANDS.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| Failure::named("NewIndirectCommandBuffer", "returned nil"))?;
        for (at, command) in COMMANDS.iter().enumerate() {
            let Some(command) = command else { continue };
            let kind = match command.primitive {
                Primitive::Point => MTLPrimitiveType::Point,
                Primitive::Triangle => MTLPrimitiveType::Triangle,
                Primitive::TriangleStrip => MTLPrimitiveType::TriangleStrip,
            };
            // SAFETY: the command is one of the buffer's; its corners, indices and value lie in
            // the room each buffer has for it.
            unsafe {
                let encoder: Retained<ProtocolObject<dyn MTLIndirectRenderCommand>> =
                    made.indirectRenderCommandAtIndex(at);
                encoder.setRenderPipelineState(state);
                encoder.setVertexBuffer_offset_atIndex(corners, 8 * CORNERS * at, 0);
                encoder.setFragmentBuffer_offset_atIndex(values, 4 * at, 0);
                match command.drawn {
                    Drawn::Corners => encoder
                        .drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                            kind,
                            0,
                            command.count as usize,
                            command.instances as usize,
                            0,
                        ),
                    Drawn::Indexed { wide, base_vertex } => encoder
                        .drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                            kind,
                            command.count as usize,
                            if wide { MTLIndexType::UInt32 } else { MTLIndexType::UInt16 },
                            indices,
                            INDEX_ROOM * at,
                            command.instances as usize,
                            base_vertex as isize,
                            0,
                        ),
                }
                if command.reset {
                    encoder.reset();
                }
            }
        }
        Ok(made)
    }

    /// [`OrderProbe::IndirectCommands`].
    fn indirect_commands(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.command_pipeline(library)?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&*self.function_of(library, "aor_words")?));
        // Made for indirect command buffers, and dispatched by the encoder below.
        descriptor.setSupportIndirectCommandBuffers(true);
        let direct: Compute = (self.device)
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|error| Failure::named("NewComputePipelineState", error.to_string()))?;
        let texels = self.state_named(library, "aor_texels")?;
        let corners = self.shared_words(&corner_words(0), corner_words(0).len())?;
        let indices = self.shared_words(&index_words(), index_words().len())?;
        let drawn = self.shared_words(&values(0), COMMANDS.len())?;
        let commands = self.probe_commands(&state, [&corners, &indices, &drawn])?;
        // SAFETY: a width and a height Metal takes.
        let target = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Uint,
                8,
                8,
                false,
            )
        };
        target.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        target.setStorageMode(MTLStorageMode::Private);
        let target: Texture = (self.device.newTextureWithDescriptor(&target))
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))?;
        let mut facts = Facts::new().count("size", commands.size() as u64);
        for (frame, [first, count]) in EXECUTED.into_iter().enumerate() {
            write_words(&corners, 0, &corner_words(frame));
            write_words(&drawn, 0, &values(frame));
            let out = self.shared_words(&[], 2 * WORDS)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            let pass = MTLRenderPassDescriptor::renderPassDescriptor();
            // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
            let colour = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            colour.setTexture(Some(&target));
            colour.setLoadAction(MTLLoadAction::Clear);
            colour.setClearColor(MTLClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            });
            colour.setStoreAction(MTLStoreAction::Store);
            let encoder: Retained<ProtocolObject<dyn MTLRenderCommandEncoder>> = command_buffer
                .renderCommandEncoderWithDescriptor(&pass)
                .ok_or_else(|| Failure::named("RenderCommandEncoder", "returned nil"))?;
            for buffer in [&corners, &indices, &drawn] {
                encoder.useResource_usage_stages(
                    ProtocolObject::from_ref(&**buffer),
                    MTLResourceUsage::Read,
                    MTLRenderStages::Vertex | MTLRenderStages::Fragment,
                );
            }
            let range = NSRange::new(first as usize, count as usize);
            // SAFETY: the range is inside the buffer's commands.
            unsafe { encoder.executeCommandsInBuffer_withRange(&commands, range) };
            encoder.endEncoding();
            let encoder = compute_encoder(&command_buffer)?;
            encoder.setComputePipelineState(&texels);
            // SAFETY: the kernel reads the target and writes a word a texel.
            unsafe {
                encoder.setTexture_atIndex(Some(&target), 0);
                encoder.setBuffer_offset_atIndex(Some(&out), 0, 0);
            }
            encoder.dispatchThreads_threadsPerThreadgroup(size([8, 8, 1]), size([8, 8, 1]));
            encoder.setComputePipelineState(&direct);
            words_dispatch(&encoder, (&out, 4 * WORDS), (&out, 0), BEFORE, WORDS);
            encoder.endEncoding();
            let status = run(&command_buffer);
            let read = words_of(&out, 2 * WORDS);
            facts = facts
                .value(format!("frame/{frame}/status"), status.value())
                .words(format!("frame/{frame}/texels"), &read[..WORDS])
                .words(format!("frame/{frame}/dispatched-directly"), &read[WORDS..]);
        }
        Ok(facts)
    }
}

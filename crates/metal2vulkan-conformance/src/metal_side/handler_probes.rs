//! Metal's side of [`crate::case::Side::handler_probe`] ([`crate::handler_probes`]).

use super::{
    blit_encoder, command_buffer_of, completion_channel, fill_range, new_queue, settled,
    status_word, waited, HandlerBlock, MetalSide, Waited,
};
use crate::api_probes::{Facts, BOUND, SETTLING};
use crate::case::{Answer, Failure};
use crate::event_orders::{Status, COMPLETION};
use crate::handler_probes::{
    come_to_hold, filled_inside, placed, said, Behind, Caller, HandlerProbe, InOrder, Kind, Log,
    Said, BESIDE, CALLS, COMMITTED_INSIDE, COMPLETED_EACH, FILL, FILLED_WITH, LAST_OF_THE_BLOCKED,
    LATER, MANY, NOT_SIGNALLED_FOR, TEXTURE_SIDE, WRITTEN,
};
use crate::transcript::Value;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLDevice, MTLOrigin, MTLPixelFormat, MTLRegion, MTLResourceOptions, MTLSharedEvent,
    MTLSharedEventListener, MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage,
};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

/// A block a shared event's listener calls.
type ListenerBlock = block2::RcBlock<dyn Fn(NonNull<ProtocolObject<dyn MTLSharedEvent>>, u64)>;

type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// A handler of `body`, handed the status its command buffer reads then.
fn handler(body: impl Fn(Status) + 'static) -> HandlerBlock {
    block2::RcBlock::new(move |own: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        // SAFETY: Metal hands the handler its own command buffer, which is alive for the call.
        body(Status::read(status_word(unsafe { own.as_ref() }.status())));
    })
}

/// A handler that logs `name`.
fn logs(log: &Log, name: &'static str) -> HandlerBlock {
    let log = log.clone();
    handler(move |_| log.say(name))
}

/// `addScheduledHandler:` or `addCompletedHandler:` of `block`, which `kept` holds past the probe's
/// last wait.
fn add(
    command_buffer: &CommandBuffer,
    kind: Kind,
    block: HandlerBlock,
    kept: &mut Vec<HandlerBlock>,
) {
    // SAFETY: the block lives in `kept` until every handler of the probe has run, and Metal keeps
    // its own copy.
    unsafe {
        match kind {
            Kind::Scheduled => {
                command_buffer.addScheduledHandler(block2::RcBlock::as_ptr(&block));
            }
            Kind::Completed => {
                command_buffer.addCompletedHandler(block2::RcBlock::as_ptr(&block));
            }
        }
    }
    kept.push(block);
}

/// The command buffer's status now.
fn status(command_buffer: &CommandBuffer) -> Status {
    Status::read(status_word(command_buffer.status()))
}

/// What the calls of [`HandlerProbe::CallsIn`] are made of: this queue, another, the Shared buffer
/// their command buffers fill and copy into, the events they signal and the texture.
struct Inside {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queues: [Retained<ProtocolObject<dyn MTLCommandQueue>>; 2],
    bytes: Retained<ProtocolObject<dyn MTLBuffer>>,
    events: [Retained<ProtocolObject<dyn MTLSharedEvent>>; 2],
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
}

impl Inside {
    /// A command buffer of queue `at` that fills its bytes and signals its event, committed.
    fn committed(&self, at: usize) -> Answer<CommandBuffer> {
        let command_buffer = command_buffer_of(&self.queues[at])?;
        let range = at as u64 * FILL..(at as u64 + 1) * FILL;
        fill_range(&command_buffer, &self.bytes, range, COMMITTED_INSIDE[at])?;
        command_buffer.encodeSignalEvent_value(ProtocolObject::from_ref(&*self.events[at]), 1);
        command_buffer.commit();
        Ok(command_buffer)
    }

    /// `waitUntilSignaledValue:timeoutMS:` of event `at`.
    fn signalled(&self, at: usize, value: u64, bound: Duration) -> Answer<Value> {
        let bound = bound.as_millis() as u64;
        Ok(Value::Bool(
            self.events[at].waitUntilSignaledValue_timeoutMS(value, bound),
        ))
    }

    /// Whether the texture holds what it was given.
    fn textured(&self) -> Answer<Value> {
        let side = TEXTURE_SIDE as usize;
        let whole = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: side,
                height: side,
                depth: 1,
            },
        };
        let row = FILL as usize / side;
        let mut held = [0u8; FILL as usize];
        // SAFETY: both arrays hold the texture's rows, `row` bytes each.
        unsafe {
            (self.texture).replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                whole,
                0,
                NonNull::from(&WRITTEN).cast(),
                row,
            );
            (self.texture).getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::from(&mut held).cast(),
                row,
                whole,
                0,
            );
        }
        Ok(Value::Bool(held == WRITTEN))
    }

    /// The bytes of `buffer` from `at`, [`FILL`] of them, once the command buffers that wrote them
    /// completed.
    fn read(buffer: &ProtocolObject<dyn MTLBuffer>, at: u64, length: u64) -> Vec<u8> {
        let contents = buffer.contents().as_ptr().cast::<u8>().cast_const();
        // SAFETY: the caller's range lies in the buffer, which the host reaches.
        unsafe { std::slice::from_raw_parts(contents.add(at as usize), length as usize) }.to_vec()
    }

    /// Whether the other queue copied the bytes of a Managed buffer made here.
    fn copied(&self) -> Answer<Value> {
        let managed = (self.device)
            .newBufferWithLength_options(FILL as usize, MTLResourceOptions::StorageModeManaged)
            .ok_or_else(|| Failure::named("NewBuffer", "returned nil"))?;
        // SAFETY: the buffer holds `FILL` bytes, which nothing reads yet.
        unsafe {
            let to = managed.contents().as_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(WRITTEN.as_ptr(), to, WRITTEN.len());
        }
        managed.didModifyRange(NSRange::new(0, FILL as usize));
        let command_buffer = command_buffer_of(&self.queues[1])?;
        let blit = blit_encoder(&command_buffer)?;
        // SAFETY: both ranges lie in their buffers.
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &managed,
                0,
                &self.bytes,
                2 * FILL as usize,
                FILL as usize,
            );
        }
        blit.endEncoding();
        command_buffer.commit();
        waited(&command_buffer);
        Ok(Value::Bool(
            Self::read(&self.bytes, 2 * FILL, FILL) == WRITTEN,
        ))
    }

    /// Every call, each answer said, and the command buffer of this queue given to `made`.
    fn call(&self, said: &Said, made: &mpsc::Sender<CommandBuffer>) {
        let committed = |answer: &Answer<_>| answer.clone().map(|_| Value::Bool(true));
        let own = self.committed(0);
        said.say(CALLS[0], committed(&own));
        if let Ok(own) = own {
            let _ = made.send(own);
        }
        let other = self.committed(1);
        said.say(CALLS[1], committed(&other));
        said.say(CALLS[2], self.signalled(0, 1, BOUND));
        said.say(CALLS[3], self.signalled(1, 1, BOUND));
        let scheduled = |other: CommandBuffer| {
            other.waitUntilScheduled();
            let reached = ["Scheduled", "Completed"].map(Status::read);
            Value::Bool(reached.contains(&status(&other)))
        };
        said.say(CALLS[4], other.clone().map(scheduled));
        let completed = |other: CommandBuffer| {
            waited(&other);
            status(&other).value()
        };
        said.say(CALLS[5], other.map(completed));
        said.say(CALLS[6], self.signalled(0, 2, NOT_SIGNALLED_FOR));
        said.say(CALLS[7], self.textured());
        said.say(CALLS[8], self.copied());
    }
}

impl MetalSide {
    /// [`HandlerProbe::CallsIn`].
    fn calls_in(&self, caller: Caller) -> Answer<Facts> {
        let queues = [new_queue(&self.device)?, new_queue(&self.device)?];
        let bytes = self.probe_buffer(4 * FILL, MTLResourceOptions::StorageModeShared)?;
        let event = || {
            (self.device.newSharedEvent())
                .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))
        };
        // SAFETY: the descriptor constructor reads only the format and the size it is given.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA8Unorm,
                TEXTURE_SIDE as usize,
                TEXTURE_SIDE as usize,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let texture = (self.device.newTextureWithDescriptor(&descriptor))
            .ok_or_else(|| Failure::named("NewTextureWithDescriptor", "returned nil"))?;
        let inside = Inside {
            device: self.device.clone(),
            queues: queues.clone(),
            bytes: bytes.clone(),
            events: [event()?, event()?],
            texture,
        };
        let first = command_buffer_of(&queues[0])?;
        fill_range(&first, &bytes, 3 * FILL..4 * FILL, 1)?;
        let (said, heard) = said();
        let (made, own) = mpsc::channel();
        let called = event()?;
        let listener = MTLSharedEventListener::new();
        let mut kept = Vec::new();
        let block: Option<ListenerBlock> = match caller {
            Caller::Handler(kind) => {
                add(
                    &first,
                    kind,
                    handler(move |_| inside.call(&said, &made)),
                    &mut kept,
                );
                None
            }
            Caller::Listener => {
                first.encodeSignalEvent_value(ProtocolObject::from_ref(&*called), 1);
                let block: ListenerBlock =
                    block2::RcBlock::new(move |_, _| inside.call(&said, &made));
                // SAFETY: the block lives until the probe has heard its calls, and Metal keeps its
                // own copy.
                unsafe {
                    called.notifyListener_atValue_block(
                        &listener,
                        1,
                        block2::RcBlock::as_ptr(&block),
                    );
                }
                Some(block)
            }
        };
        let done = completion_channel(&first);
        first.commit();
        let facts = heard.facts();
        let own = match own.recv_timeout(SETTLING) {
            Ok(own) => {
                let (answered, answer) = mpsc::channel();
                let ahead = Waited(own.clone());
                // On a thread of its own, since Metal's wait takes no bound.
                std::thread::spawn(move || {
                    ahead.wait_until_completed();
                    let _ = answered.send(());
                });
                match answer.recv_timeout(COMPLETION) {
                    Ok(()) => status(&own),
                    Err(_) => Status::NeverSettled,
                }
            }
            Err(_) => Status::NeverSettled,
        };
        settled(&done, &first);
        drop((block, kept));
        Ok(filled_inside(
            facts,
            own,
            &Inside::read(&bytes, 0, 2 * FILL),
        ))
    }

    /// [`crate::case::Side::handler_probe`].
    pub(super) fn answer_handlers(&mut self, probe: HandlerProbe) -> Answer<Facts> {
        objc2::rc::autoreleasepool(|_| match probe {
            HandlerProbe::Behind(kind) => Ok(self.behind(kind)?.facts()),
            HandlerProbe::InOrder => Ok(self.in_order()?.facts()),
            HandlerProbe::CallsIn(caller) => self.calls_in(caller),
        })
    }

    /// [`HandlerProbe::Behind`].
    fn behind(&self, kind: Kind) -> Answer<Behind> {
        let (queue, other) = (new_queue(&self.device)?, new_queue(&self.device)?);
        let bytes = self.probe_buffer(3 * FILL, MTLResourceOptions::StorageModeShared)?;
        let log = Log::new();
        let mut kept = Vec::new();
        let mut made: Vec<CommandBuffer> = Vec::new();
        for (at, of) in (0u64..).zip([&queue, &queue, &other]) {
            let command_buffer = command_buffer_of(of)?;
            let range = at * FILL..(at + 1) * FILL;
            fill_range(&command_buffer, &bytes, range, FILLED_WITH[at as usize])?;
            made.push(command_buffer);
        }
        let [blocked, later, beside] = [&made[0], &made[1], &made[2]];
        let (entered, entering) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let holds = handler(move |own| {
            let _ = entered.send(own);
            // Bounded, so the handler leaves Metal's thread whatever the probe does.
            let _ = released.recv_timeout(COMPLETION);
        });
        add(blocked, kind, holds, &mut kept);
        add(
            blocked,
            Kind::Completed,
            logs(&log, LAST_OF_THE_BLOCKED),
            &mut kept,
        );
        for (command_buffer, names) in [(later, LATER), (beside, BESIDE)] {
            for (kind, name) in [Kind::Scheduled, Kind::Completed].into_iter().zip(names) {
                add(command_buffer, kind, logs(&log, name), &mut kept);
            }
        }
        let done = [blocked, later, beside].map(|held| completion_channel(held));
        blocked.commit();
        let in_the_handler = (entering.recv_timeout(BOUND)).unwrap_or(Status::NeverSettled);
        later.commit();
        beside.commit();
        let contents = bytes.contents().as_ptr().cast::<u8>().cast_const();
        // SAFETY: each fill's bytes lie in the Shared buffer, which lives past the probe.
        let filled = [1, 2]
            .map(|at| unsafe { come_to_hold(contents.add(at * FILL as usize), FILLED_WITH[at]) });
        std::thread::sleep(SETTLING);
        let while_blocked = [status(blocked), status(later), status(beside)];
        let ran_meanwhile = log.names();
        let (answered, answer) = mpsc::channel();
        let ahead = Waited(later.clone());
        // On a thread of its own, since Metal's wait takes no bound.
        std::thread::spawn(move || {
            ahead.wait_until_completed();
            let _ = answered.send(());
        });
        let wait_returned = answer.recv_timeout(SETTLING).is_ok();
        let _ = release.send(());
        let ran = log.once(1 + LATER.len() + BESIDE.len(), BOUND);
        let at_the_end = [
            settled(&done[0], blocked),
            settled(&done[1], later),
            settled(&done[2], beside),
        ];
        drop(kept);
        Ok(Behind {
            in_the_handler,
            filled,
            while_blocked,
            wait_returned,
            ran_meanwhile,
            ran,
            at_the_end,
        })
    }

    /// [`HandlerProbe::InOrder`].
    fn in_order(&self) -> Answer<InOrder> {
        let queue = new_queue(&self.device)?;
        let bytes = self.probe_buffer(FILL, MTLResourceOptions::StorageModePrivate)?;
        let (scheduled, completed) = (Log::new(), Log::new());
        let [read_scheduled, read_completed] = [(); 2].map(|()| Arc::new(AtomicBool::new(true)));
        let mut kept = Vec::new();
        let mut made: Vec<CommandBuffer> = Vec::new();
        for at in 0..MANY {
            let command_buffer = command_buffer_of(&queue)?;
            fill_range(&command_buffer, &bytes, 0..FILL, at as u8)?;
            let (log, all) = (scheduled.clone(), Arc::clone(&read_scheduled));
            let first = handler(move |own| {
                let reached = ["Scheduled", "Completed"].map(Status::read);
                all.fetch_and(reached.contains(&own), Ordering::SeqCst);
                log.say_inside(placed(at, 0));
            });
            add(&command_buffer, Kind::Scheduled, first, &mut kept);
            for nth in 0..COMPLETED_EACH {
                let (log, all) = (completed.clone(), Arc::clone(&read_completed));
                let block = handler(move |own| {
                    all.fetch_and(own == Status::read("Completed"), Ordering::SeqCst);
                    log.say_inside(placed(at, nth));
                });
                add(&command_buffer, Kind::Completed, block, &mut kept);
            }
            made.push(command_buffer);
        }
        for command_buffer in &made {
            command_buffer.commit();
        }
        waited(&made[MANY - 1]);
        let before_the_wait_returned = completed.names().len();
        completed.once(MANY * COMPLETED_EACH, BOUND);
        scheduled.once(MANY, BOUND);
        drop(kept);
        Ok(InOrder {
            scheduled,
            completed,
            before_the_wait_returned,
            completed_in_all: read_completed.load(Ordering::SeqCst),
            scheduled_in_all: read_scheduled.load(Ordering::SeqCst),
        })
    }
}

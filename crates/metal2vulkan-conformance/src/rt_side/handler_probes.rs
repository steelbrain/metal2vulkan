//! The rt side of [`crate::case::Side::handler_probe`] ([`crate::handler_probes`]).

use super::events::{fill, of_rt, read, settled, status};
use super::work::write;
use super::{waited_for, RtSide};
use crate::api_probes::{Facts, BOUND, SETTLING};
use crate::case::{Answer, Failure};
use crate::event_orders::{Status, COMPLETION};
use crate::handler_probes::{
    come_to_hold, filled_inside, placed, said, Behind, Caller, HandlerProbe, InOrder, Kind, Log,
    Said, BESIDE, CALLS, COMMITTED_INSIDE, COMPLETED_EACH, FILL, FILLED_WITH, LAST_OF_THE_BLOCKED,
    LATER, MANY, NOT_SIGNALLED_FOR, TEXTURE_SIDE, WRITTEN,
};
use crate::transcript::Value;
use metal2vulkan_runtime as rt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

/// Adds handlers to `command_buffer` that log both of `names`.
fn logging(command_buffer: &rt::CommandBuffer, log: &Log, names: [&'static str; 2]) -> Answer<()> {
    let [scheduled, completed] = names.map(|name| {
        let log = log.clone();
        move |_: &rt::CommandBuffer| log.say(name)
    });
    (command_buffer.add_scheduled_handler(scheduled)).map_err(of_rt)?;
    (command_buffer.add_completed_handler(completed)).map_err(of_rt)
}

/// What the calls of [`HandlerProbe::CallsIn`] are made of: this queue, another, the Shared buffer
/// their command buffers fill and copy into, the events they signal, the texture, and the places
/// of the Managed buffer.
struct Inside {
    device: rt::Device,
    queues: [rt::CommandQueue; 2],
    bytes: rt::Buffer,
    events: [rt::SharedEvent; 2],
    texture: rt::Texture,
    managed: [Option<rt::BlockId>; 2],
}

impl Inside {
    /// A command buffer of queue `at` that fills its bytes and signals its event, committed.
    fn committed(&self, at: usize) -> Answer<rt::CommandBuffer> {
        let command_buffer = self.queues[at].command_buffer().map_err(of_rt)?;
        let range = at as u64 * FILL..(at as u64 + 1) * FILL;
        fill(&command_buffer, &self.bytes, range, COMMITTED_INSIDE[at])?;
        (command_buffer.encode_signal_event(self.events[at].as_event(), 1)).map_err(of_rt)?;
        command_buffer.commit().map_err(of_rt)?;
        Ok(command_buffer)
    }

    /// `waitUntilSignaledValue:timeoutMS:` of event `at`.
    fn signalled(&self, at: usize, value: u64, bound: Duration) -> Answer<Value> {
        (self.events[at].wait_until_signaled_value(value, bound))
            .map(Value::Bool)
            .map_err(of_rt)
    }

    /// Whether the texture holds what it was given.
    fn textured(&self) -> Answer<Value> {
        let whole = rt::Region {
            origin: [0; 3],
            size: [TEXTURE_SIDE, TEXTURE_SIDE, 1],
        };
        let row = FILL / u64::from(TEXTURE_SIDE);
        (self
            .texture
            .replace_region(whole, 0, 0, WRITTEN[..].into(), row, 0))
        .map_err(of_rt)?;
        let mut held = [0; FILL as usize];
        (self.texture.get_bytes(&mut held, row, 0, whole, 0, 0)).map_err(of_rt)?;
        Ok(Value::Bool(held == WRITTEN))
    }

    /// Whether the other queue copied the bytes of a Managed buffer made here.
    fn copied(&self) -> Answer<Value> {
        let at = |block: Option<rt::BlockId>| block.map(|id| (id, 0));
        let [Some(bytes), copy] = self.managed.map(at) else {
            return Err(Failure::named("NoBlock", "the Managed buffer's bytes"));
        };
        let managed = (self.device.new_managed_buffer(bytes, copy, FILL, 0)).map_err(of_rt)?;
        write(&managed, &WRITTEN)?;
        managed.did_modify_range(0, FILL).map_err(of_rt)?;
        let command_buffer = self.queues[1].command_buffer().map_err(of_rt)?;
        let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
        (blit.copy_from_buffer_to_buffer(&managed, 0, &self.bytes, 2 * FILL, FILL))
            .map_err(of_rt)?;
        blit.end_encoding();
        command_buffer.commit().map_err(of_rt)?;
        command_buffer.wait_until_completed().map_err(of_rt)?;
        let held = read(&self.bytes, 3 * FILL)?;
        Ok(Value::Bool(held[2 * FILL as usize..] == WRITTEN))
    }

    /// Every call, each answer said, and the command buffer of this queue given to `made`.
    fn call(self, said: &Said, made: &mpsc::Sender<rt::CommandBuffer>) {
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
        let scheduled = |other: rt::CommandBuffer| {
            other.wait_until_scheduled().map_err(of_rt)?;
            let reached = ["Scheduled", "Completed"].map(Status::read);
            Ok(Value::Bool(reached.contains(&status(&other))))
        };
        said.say(CALLS[4], other.clone().and_then(scheduled));
        let completed = |other: rt::CommandBuffer| {
            other.wait_until_completed().map_err(of_rt)?;
            Ok(status(&other).value())
        };
        said.say(CALLS[5], other.and_then(completed));
        said.say(CALLS[6], self.signalled(0, 2, NOT_SIGNALLED_FOR));
        said.say(CALLS[7], self.textured());
        said.say(CALLS[8], self.copied());
    }
}

impl RtSide<'_> {
    /// [`HandlerProbe::CallsIn`].
    fn calls_in(&self, caller: Caller) -> Answer<Facts> {
        let device = &self.on.device;
        let queues = [self.own_queue()?, self.own_queue()?];
        let bytes = self.scratch(rt::MemoryClass::Shared, 4 * FILL)?;
        let event = || device.new_shared_event().map_err(of_rt);
        let mut descriptor = rt::TextureDescriptor::new(
            rt::TextureType::Type2D,
            rt::PixelFormat::RGBA8Unorm,
            TEXTURE_SIDE,
            TEXTURE_SIDE,
        );
        descriptor.usage = rt::TextureUsage::SHADER_READ;
        descriptor.storage_mode = rt::StorageMode::Shared;
        let index = self.on.next_index(rt::IndexClass::Texture);
        let texture = (device.new_texture(&descriptor, Some(index))).map_err(of_rt)?;
        // The blocks live here past the Managed buffer.
        let block = |class| device.take_block(class, FILL).map_err(of_rt);
        let blocks = [
            Some(block(rt::MemoryClass::Shared)?),
            match device.has_unified_memory() {
                true => None,
                false => Some(block(rt::MemoryClass::Private)?),
            },
        ];
        let inside = Inside {
            device: device.clone(),
            queues: queues.clone(),
            bytes: bytes.clone(),
            events: [event()?, event()?],
            texture,
            managed: [&blocks[0], &blocks[1]].map(|held| held.as_ref().map(|held| held.id)),
        };
        let first = queues[0].command_buffer().map_err(of_rt)?;
        fill(&first, &bytes, 3 * FILL..4 * FILL, 1)?;
        let (said, heard) = said();
        let (made, own) = mpsc::channel();
        let called = event()?;
        match caller {
            Caller::Handler(Kind::Scheduled) => {
                first.add_scheduled_handler(move |_: &rt::CommandBuffer| inside.call(&said, &made))
            }
            Caller::Handler(Kind::Completed) => {
                first.add_completed_handler(move |_: &rt::CommandBuffer| inside.call(&said, &made))
            }
            Caller::Listener => {
                (first.encode_signal_event(called.as_event(), 1)).map_err(of_rt)?;
                called.notify_listener(1, move |_| inside.call(&said, &made))
            }
        }
        .map_err(of_rt)?;
        first.commit().map_err(of_rt)?;
        let facts = heard.facts();
        let own = match own.recv_timeout(SETTLING) {
            Ok(own) => settled(&own, COMPLETION),
            Err(_) => Status::NeverSettled,
        };
        settled(&first, COMPLETION);
        let held = read(&bytes, 2 * FILL)?;
        Ok(filled_inside(facts, own, &held))
    }

    /// [`crate::case::Side::handler_probe`].
    pub(super) fn answer_handlers(&mut self, probe: HandlerProbe) -> Answer<Facts> {
        match probe {
            HandlerProbe::Behind(kind) => Ok(self.behind(kind)?.facts()),
            HandlerProbe::InOrder => Ok(self.in_order()?.facts()),
            HandlerProbe::CallsIn(caller) => self.calls_in(caller),
        }
    }

    /// [`HandlerProbe::Behind`].
    fn behind(&self, kind: Kind) -> Answer<Behind> {
        let (queue, other) = (self.own_queue()?, self.own_queue()?);
        let bytes = self.scratch(rt::MemoryClass::Shared, 3 * FILL)?;
        let log = Log::new();
        let mut made = Vec::new();
        for (at, of) in (0u64..).zip([&queue, &queue, &other]) {
            let command_buffer = of.command_buffer().map_err(of_rt)?;
            let range = at * FILL..(at + 1) * FILL;
            fill(&command_buffer, &bytes, range, FILLED_WITH[at as usize])?;
            made.push(command_buffer);
        }
        let [blocked, later, beside] = [&made[0], &made[1], &made[2]];
        let (entered, entering) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let holds = move |own: &rt::CommandBuffer| {
            let _ = entered.send(status(own));
            // Bounded, so the handler leaves whatever the probe does.
            let _ = released.recv_timeout(COMPLETION);
        };
        match kind {
            Kind::Scheduled => blocked.add_scheduled_handler(holds).map_err(of_rt)?,
            Kind::Completed => blocked.add_completed_handler(holds).map_err(of_rt)?,
        }
        let last = log.clone();
        (blocked.add_completed_handler(move |_: &rt::CommandBuffer| last.say(LAST_OF_THE_BLOCKED)))
            .map_err(of_rt)?;
        logging(later, &log, LATER)?;
        logging(beside, &log, BESIDE)?;
        blocked.commit().map_err(of_rt)?;
        let in_the_handler = (entering.recv_timeout(BOUND)).unwrap_or(Status::NeverSettled);
        later.commit().map_err(of_rt)?;
        beside.commit().map_err(of_rt)?;
        let contents = (bytes.contents())
            .ok_or_else(|| Failure::named("NoContents", "a buffer the host does not reach"))?
            .as_ptr()
            .cast::<u8>()
            .cast_const();
        // SAFETY: each fill's bytes lie in the Shared buffer, which lives past the probe.
        let filled = [1, 2]
            .map(|at| unsafe { come_to_hold(contents.add(at * FILL as usize), FILLED_WITH[at]) });
        std::thread::sleep(SETTLING);
        let while_blocked = [status(blocked), status(later), status(beside)];
        let ran_meanwhile = log.names();
        let wait_returned = waited_for(later, SETTLING).is_some();
        let _ = release.send(());
        let at_the_end =
            [blocked, later, beside].map(|command_buffer| settled(command_buffer, COMPLETION));
        Ok(Behind {
            in_the_handler,
            filled,
            while_blocked,
            wait_returned,
            ran_meanwhile,
            ran: log.once(1 + LATER.len() + BESIDE.len(), BOUND),
            at_the_end,
        })
    }

    /// [`HandlerProbe::InOrder`].
    fn in_order(&self) -> Answer<InOrder> {
        let queue = self.own_queue()?;
        let bytes = self.scratch(rt::MemoryClass::Private, FILL)?;
        let (scheduled, completed) = (Log::new(), Log::new());
        let [read_scheduled, read_completed] = [(); 2].map(|()| Arc::new(AtomicBool::new(true)));
        let mut made = Vec::new();
        for at in 0..MANY {
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            fill(&command_buffer, &bytes, 0..FILL, at as u8)?;
            let (log, all) = (scheduled.clone(), Arc::clone(&read_scheduled));
            (command_buffer.add_scheduled_handler(move |own: &rt::CommandBuffer| {
                let reached = ["Scheduled", "Completed"].map(Status::read);
                all.fetch_and(reached.contains(&status(own)), Ordering::SeqCst);
                log.say_inside(placed(at, 0));
            }))
            .map_err(of_rt)?;
            for nth in 0..COMPLETED_EACH {
                let (log, all) = (completed.clone(), Arc::clone(&read_completed));
                (command_buffer.add_completed_handler(move |own: &rt::CommandBuffer| {
                    all.fetch_and(status(own) == Status::read("Completed"), Ordering::SeqCst);
                    log.say_inside(placed(at, nth));
                }))
                .map_err(of_rt)?;
            }
            made.push(command_buffer);
        }
        for command_buffer in &made {
            command_buffer.commit().map_err(of_rt)?;
        }
        settled(&made[MANY - 1], COMPLETION);
        let before_the_wait_returned = completed.names().len();
        completed.once(MANY * COMPLETED_EACH, BOUND);
        scheduled.once(MANY, BOUND);
        Ok(InOrder {
            scheduled,
            completed,
            before_the_wait_returned,
            completed_in_all: read_completed.load(Ordering::SeqCst),
            scheduled_in_all: read_scheduled.load(Ordering::SeqCst),
        })
    }
}

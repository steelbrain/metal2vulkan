//! Metal's side of [`crate::case::Side::handler_probe`] ([`crate::handler_probes`]).

use super::{
    command_buffer_of, completion_channel, fill_range, new_queue, settled, status_word, waited,
    HandlerBlock, MetalSide, Waited,
};
use crate::api_probes::{Facts, BOUND, SETTLING};
use crate::case::Answer;
use crate::event_orders::{Status, COMPLETION};
use crate::handler_probes::{
    come_to_hold, placed, Behind, HandlerProbe, InOrder, Kind, Log, BESIDE, COMPLETED_EACH, FILL,
    FILLED_WITH, LAST_OF_THE_BLOCKED, LATER, MANY,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLResourceOptions};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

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

impl MetalSide {
    /// [`crate::case::Side::handler_probe`].
    pub(super) fn answer_handlers(&mut self, probe: HandlerProbe) -> Answer<Facts> {
        objc2::rc::autoreleasepool(|_| match probe {
            HandlerProbe::Behind(kind) => Ok(self.behind(kind)?.facts()),
            HandlerProbe::InOrder => Ok(self.in_order()?.facts()),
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

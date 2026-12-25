//! The rt side of [`crate::case::Side::handler_probe`] ([`crate::handler_probes`]).

use super::events::{fill, of_rt, settled, status};
use super::{waited_for, RtSide};
use crate::api_probes::{Facts, BOUND, SETTLING};
use crate::case::{Answer, Failure};
use crate::event_orders::{Status, COMPLETION};
use crate::handler_probes::{
    come_to_hold, placed, Behind, HandlerProbe, InOrder, Kind, Log, BESIDE, COMPLETED_EACH, FILL,
    FILLED_WITH, LAST_OF_THE_BLOCKED, LATER, MANY,
};
use metal2vulkan_runtime as rt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

/// Adds handlers to `command_buffer` that log both of `names`.
fn logging(command_buffer: &rt::CommandBuffer, log: &Log, names: [&'static str; 2]) -> Answer<()> {
    let [scheduled, completed] = names.map(|name| {
        let log = log.clone();
        move |_: &rt::CommandBuffer| log.say(name)
    });
    (command_buffer.add_scheduled_handler(scheduled)).map_err(of_rt)?;
    (command_buffer.add_completed_handler(completed)).map_err(of_rt)
}

impl RtSide<'_> {
    /// [`crate::case::Side::handler_probe`].
    pub(super) fn answer_handlers(&mut self, probe: HandlerProbe) -> Answer<Facts> {
        match probe {
            HandlerProbe::Behind(kind) => Ok(self.behind(kind)?.facts()),
            HandlerProbe::InOrder => Ok(self.in_order()?.facts()),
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

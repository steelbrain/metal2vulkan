//! Probes of what a handler that does not return holds back, of the order a queue's handlers run in,
//! and of the calls a program makes inside one.
//!
//! As [`crate::api_probes`], whose [`Facts`] they answer in: each side writes the program out, and
//! the two sides state the same names. Every command buffer is one fill of 64 bytes, and every
//! handler that blocks leaves by itself once [`COMPLETION`](crate::event_orders::COMPLETION) is
//! over, so no thread of either side stays held.

use crate::api_probes::Facts;
use crate::case::Answer;
use crate::event_orders::Status;
use crate::transcript::Value;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// The probes, one a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandlerProbe {
    /// What command buffers committed behind one whose handler of this kind blocks show while it
    /// does, on its queue and on another.
    Behind(Kind),
    /// The order the handlers of one queue's command buffers run in, and how many at once.
    InOrder,
    /// What each of [`CALLS`] answers inside a handler or a listener's block.
    CallsIn(Caller),
}

/// Where [`HandlerProbe::CallsIn`] makes its calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Caller {
    /// A handler of a command buffer of the probe's first queue.
    Handler(Kind),
    /// The block of a shared event's listener, at a value a command buffer of the first queue
    /// signals.
    Listener,
}

/// A handler's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `addScheduledHandler:`.
    Scheduled,
    /// `addCompletedHandler:`.
    Completed,
}

/// The bytes each command buffer fills, and the byte of each of [`HandlerProbe::Behind`]'s three:
/// the one whose handler blocks, the one behind it on its queue and the one of another queue.
pub const FILL: u64 = 64;
pub const FILLED_WITH: [u8; 3] = [1, 2, 3];

/// How long the probe looks for the bytes of a command buffer behind the blocked handler.
pub const LOOKED_FOR: Duration = Duration::from_secs(2);

/// The command buffers of [`HandlerProbe::InOrder`], the completed handlers each has beside its
/// one scheduled handler, and how long a handler stays inside itself, so two that ran at once are
/// seen.
pub const MANY: usize = 8;
pub const COMPLETED_EACH: usize = 2;
pub const INSIDE_FOR: Duration = Duration::from_millis(2);

/// The handlers of [`HandlerProbe::Behind`]: the blocked command buffer's completed handler added
/// after the one that may block, and both of the other two's.
pub const LAST_OF_THE_BLOCKED: &str = "blocked/completed-handler";
pub const LATER: [&str; 2] = ["later/scheduled-handler", "later/completed-handler"];
pub const BESIDE: [&str; 2] = [
    "other-queue/scheduled-handler",
    "other-queue/completed-handler",
];

/// The calls of [`HandlerProbe::CallsIn`], in the order they are made, each with what it answers.
pub const CALLS: [&str; 9] = [
    // A command buffer of the same queue made, encoded and committed.
    "this-queue/committed",
    // One of another queue.
    "other-queue/committed",
    // `waitUntilSignaledValue:timeoutMS:` for the value each of them signals.
    "this-queue/signal-seen",
    "other-queue/signal-seen",
    // The other queue's: whether it reads scheduled after `waitUntilScheduled`, and what it reads
    // after `waitUntilCompleted`.
    "other-queue/scheduled-after-the-wait",
    "other-queue/status-after-the-wait",
    // `waitUntilSignaledValue:timeoutMS:` for a value nothing signals.
    "wait-for-a-value-not-signalled",
    // `replaceRegion:` of a Shared texture, then `getBytes:`.
    "texture/holds-what-was-written",
    // A Managed buffer made, written and named by `didModifyRange:`, which the other queue copies.
    "managed-buffer/copied-as-written",
];

/// The byte each of the first two command buffers of [`CALLS`] fills its [`FILL`] bytes with, the
/// bytes the texture and the Managed buffer hold, and the wait for a value nothing signals.
pub const COMMITTED_INSIDE: [u8; 2] = [4, 5];
pub const WRITTEN: [u8; FILL as usize] = {
    let mut bytes = [0; FILL as usize];
    let mut at = 0;
    while at < bytes.len() {
        bytes[at] = 3 * at as u8 + 7;
        at += 1;
    }
    bytes
};
pub const NOT_SIGNALLED_FOR: Duration = Duration::from_millis(50);

/// The side of the texture of [`CALLS`], in RGBA8 texels: [`WRITTEN`] is all of it.
pub const TEXTURE_SIDE: u32 = 4;

/// Where a handler says what its calls answered.
pub struct Said(mpsc::Sender<(&'static str, Value)>);

/// Where the probe's own thread hears it.
pub struct Heard(mpsc::Receiver<(&'static str, Value)>);

/// Both ends.
pub fn said() -> (Said, Heard) {
    let (sender, receiver) = mpsc::channel();
    (Said(sender), Heard(receiver))
}

impl Said {
    /// `call`, one of [`CALLS`], answered `answer`.
    pub fn say(&self, call: &'static str, answer: Answer<Value>) {
        let _ = self
            .0
            .send((call, answer.unwrap_or_else(|failure| failure.recorded())));
    }
}

impl Heard {
    /// What each of [`CALLS`] answered: one that said nothing before
    /// [`COMPLETION`](crate::event_orders::COMPLETION) was over never returned.
    pub fn facts(&self) -> Facts {
        let until = Instant::now() + crate::event_orders::COMPLETION;
        CALLS.iter().fold(Facts::new(), |facts, call| {
            let left = until.saturating_duration_since(Instant::now());
            let value = match self.0.recv_timeout(left) {
                Ok((said, value)) if said == *call => value,
                _ => Status::NeverSettled.value(),
            };
            facts.value(*call, value)
        })
    }
}

/// `facts`, with this queue's command buffer as it ended and whether both of the first two filled
/// their bytes, the first `2 * FILL` of `held`.
pub fn filled_inside(facts: Facts, own: Status, held: &[u8]) -> Facts {
    let filled = held
        .chunks(FILL as usize)
        .zip(COMMITTED_INSIDE)
        .all(|(held, byte)| held.iter().all(|held| *held == byte));
    facts
        .value("this-queue/status-at-the-end", own.value())
        .truth("both-filled-their-bytes", filled)
}

/// The names handlers logged, in the order they ran, with how many were inside one at once.
#[derive(Clone, Default)]
pub struct Log(Arc<Held>);

#[derive(Default)]
struct Held {
    names: Mutex<Vec<String>>,
    logged: Condvar,
    inside: AtomicUsize,
    most: AtomicUsize,
}

impl Log {
    /// An empty log.
    pub fn new() -> Self {
        Self::default()
    }

    /// Log `name`.
    pub fn say(&self, name: impl Into<String>) {
        let mut names = self.0.names.lock().unwrap_or_else(PoisonError::into_inner);
        names.push(name.into());
        self.0.logged.notify_all();
    }

    /// Log `name` from inside a handler, and stay there for [`INSIDE_FOR`].
    pub fn say_inside(&self, name: impl Into<String>) {
        let inside = self.0.inside.fetch_add(1, Ordering::SeqCst) + 1;
        self.0.most.fetch_max(inside, Ordering::SeqCst);
        self.say(name);
        std::thread::sleep(INSIDE_FOR);
        self.0.inside.fetch_sub(1, Ordering::SeqCst);
    }

    /// The names so far.
    pub fn names(&self) -> Vec<String> {
        (self.0.names.lock().unwrap_or_else(PoisonError::into_inner)).clone()
    }

    /// The names once there are `count` of them, or `bound` is over.
    pub fn once(&self, count: usize, bound: Duration) -> Vec<String> {
        let names = self.0.names.lock().unwrap_or_else(PoisonError::into_inner);
        let (names, _) = (self.0.logged)
            .wait_timeout_while(names, bound, |names| names.len() < count)
            .unwrap_or_else(PoisonError::into_inner);
        names.clone()
    }

    /// The most handlers that were inside [`say_inside`](Self::say_inside) at once.
    pub fn most(&self) -> u64 {
        self.0.most.load(Ordering::SeqCst) as u64
    }
}

/// Whether the [`FILL`] bytes at `at` all come to hold `byte` within [`LOOKED_FOR`].
///
/// # Safety
///
/// The bytes lie in a Shared buffer that lives past the call.
pub unsafe fn come_to_hold(at: *const u8, byte: u8) -> bool {
    let until = Instant::now() + LOOKED_FOR;
    loop {
        // SAFETY: the caller's; the GPU may still write them, so each is read as volatile.
        let all = (0..FILL as usize).all(|k| unsafe { at.add(k).read_volatile() } == byte);
        if all || Instant::now() >= until {
            return all;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// What [`HandlerProbe::Behind`] read while the handler blocked, and once it was let go.
pub struct Behind {
    /// The status the handler that blocks read of its own command buffer.
    pub in_the_handler: Status,
    /// Whether the bytes of the later command buffer and of the other queue's came.
    pub filled: [bool; 2],
    /// The statuses of the three, on the probe's thread.
    pub while_blocked: [Status; 3],
    /// Whether `waitUntilCompleted` of the later command buffer returned meanwhile.
    pub wait_returned: bool,
    /// The handlers that ran meanwhile, and all of them in the end.
    pub ran_meanwhile: Vec<String>,
    pub ran: Vec<String>,
    /// The three's last statuses.
    pub at_the_end: [Status; 3],
}

impl Behind {
    /// The answers, a queue's handlers in the order they ran.
    pub fn facts(self) -> Facts {
        let places = ["blocked", "later", "other-queue"];
        let mut facts =
            Facts::new().value("blocked/status-in-its-handler", self.in_the_handler.value());
        for (name, filled) in places[1..].iter().zip(self.filled) {
            facts = facts.truth(format!("meanwhile/{name}/filled-its-bytes"), filled);
        }
        for (name, status) in places.iter().zip(self.while_blocked) {
            facts = facts.value(format!("meanwhile/{name}/status"), status.value());
        }
        facts = facts.truth(
            "meanwhile/later/wait-until-completed-returned",
            self.wait_returned,
        );
        for name in [LAST_OF_THE_BLOCKED].iter().chain(&LATER).chain(&BESIDE) {
            let ran = self.ran_meanwhile.iter().any(|held| held == name);
            facts = facts.truth(format!("meanwhile/{name}-ran"), ran);
        }
        // Metal orders the handlers of one kind alone: a later command buffer's scheduled handler may
        // run before or after an earlier one's completed handler.
        let ran_of = |names: &[&str]| {
            let ran = self.ran.iter().filter(|ran| names.contains(&ran.as_str()));
            Value::Lines(ran.cloned().collect())
        };
        facts = facts
            .value(
                "the-queue's-completed-handlers-in-order",
                ran_of(&[LAST_OF_THE_BLOCKED, LATER[1]]),
            )
            .truth(
                "later/scheduled-handler-ran-in-the-end",
                self.ran.iter().any(|ran| ran == LATER[0]),
            )
            .value("the-other-queue's-handlers-in-order", ran_of(&BESIDE));
        for (name, status) in places.iter().zip(self.at_the_end) {
            facts = facts.value(format!("at-the-end/{name}/status"), status.value());
        }
        facts
    }
}

/// What [`HandlerProbe::InOrder`] read.
pub struct InOrder {
    /// The scheduled handlers', and the completed handlers' log.
    pub scheduled: Log,
    pub completed: Log,
    /// The completed handlers logged when `waitUntilCompleted` of the last command buffer returned.
    pub before_the_wait_returned: usize,
    /// Whether every completed handler read `Completed` of its own command buffer, and every
    /// scheduled one a status past `Committed`.
    pub completed_in_all: bool,
    pub scheduled_in_all: bool,
}

/// The name a handler of [`HandlerProbe::InOrder`] logs: its command buffer's place, and its own
/// among that one's.
pub fn placed(command_buffer: usize, handler: usize) -> String {
    format!("{command_buffer}, handler {handler}")
}

impl InOrder {
    pub fn facts(self) -> Facts {
        Facts::new()
            .value("scheduled-handlers", Value::Lines(self.scheduled.names()))
            .value("completed-handlers", Value::Lines(self.completed.names()))
            .count("scheduled-handlers/at-once", self.scheduled.most())
            .count("completed-handlers/at-once", self.completed.most())
            .count(
                "completed-handlers/before-the-last-wait-returned",
                self.before_the_wait_returned as u64,
            )
            .truth("completed-handlers/read-completed", self.completed_in_all)
            .truth(
                "scheduled-handlers/read-scheduled-or-later",
                self.scheduled_in_all,
            )
    }
}

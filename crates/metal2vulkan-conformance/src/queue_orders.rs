//! What one queue's command buffers show of their order, and what a command buffer that waits for
//! an event shows of its times.
//!
//! Five probes, one struct of answers each:
//!
//! - [`EnqueueOrder`]: two command buffers enqueued in one order and committed in the other;
//! - [`DuringAHandler`]: the waits that answer while another command buffer's completed handler
//!   still runs;
//! - [`BehindAHandler`]: a command buffer the GPU ran while the completed handler of the one before
//!   it had not returned;
//! - [`FarEventValues`]: GPU signals and waits of event values further apart than 31 bits;
//! - [`HeldTimes`]: the times of a command buffer an event holds back, and of one that is scheduled
//!   and still runs;
//! - [`EncodersTime`]: whether a command buffer's GPU times lie around a moment the host held it
//!   between two of its encoders, and after one the host paused at while it encoded them.

use crate::event_orders::Status;
use crate::transcript::{ByteLayout, Element, Node, NodeName, Observed, Value};
use std::time::Duration;

/// The longest a probe waits for what its answer says came, or did not: ten seconds, so a loaded
/// machine does not turn an answer that came into one that did not.
pub const BOUND: Duration = Duration::from_secs(10);

/// The values [`FarEventValues`] signals and waits for, in order: each further from the one before
/// than a signed 32-bit difference holds, the last past 63 bits.
pub const FAR_VALUES: [u64; 4] = [1, (1 << 32) + 5, 1 << 62, (1 << 63) + 9];

/// The bytes of each fill of [`FarEventValues`].
pub const FILL: u64 = 16;

/// The bytes [`FarEventValues`]'s waiting command buffers fill, [`FILL`] a value.
pub const FILLS: u64 = FILL * FAR_VALUES.len() as u64;

/// What two command buffers of one queue answered that were enqueued in one order and committed in
/// the other. Each fills the same bytes with its own number, 1 and 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnqueueOrder {
    /// The second command buffer's status once it was committed and the first was not.
    pub second_before_the_first_commit: Status,
    /// The names of the completed handlers, in the order they were called.
    pub handlers: Vec<String>,
    /// The bytes both filled, once both completed.
    pub bytes: Vec<u8>,
}

impl EnqueueOrder {
    /// The observations as the sites a case emits under one node.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        let layout = ByteLayout::buffer(0, self.bytes.len() as u64, Element::U8);
        Node::branch(name, Vec::new())
            .with(Node::leaf(
                "second/status-before-the-first-is-committed",
                Observed::value(self.second_before_the_first_commit.value()),
            ))
            .with(Node::leaf(
                "completed-handlers",
                Observed::value(Value::Lines(self.handlers.clone())),
            ))
            .with(Node::leaf(
                "filled-by",
                Observed::bytes(self.bytes.clone(), layout),
            ))
    }
}

/// What answered within [`BOUND`] while the completed handler of a queue's second command buffer
/// ran, held inside itself until every answer was read. Both run while the completed handler of a
/// command buffer ahead of them is held, so an implementation finds the two complete together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DuringAHandler {
    /// `waitUntilCompleted` of the queue's first command buffer.
    pub earlier_wait: bool,
    /// `waitUntilSignaledValue:timeoutMS:` of a value that a command buffer committed meanwhile, of
    /// another queue, signals behind [`FILLS_AHEAD`] long fills: whether it answered true in less
    /// than half of [`BOUND`], since one that slept to its bound also finds the value there.
    pub event_wait: bool,
    /// The second command buffer's status, read inside its handler.
    pub inside_the_handler: Status,
}

impl DuringAHandler {
    /// The observations as the sites a case emits under one node.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        Node::branch(name, Vec::new())
            .with(Node::leaf(
                "earlier-command-buffers-wait-answered",
                Observed::value(Value::Bool(self.earlier_wait)),
            ))
            .with(Node::leaf(
                "event-wait-answered",
                Observed::value(Value::Bool(self.event_wait)),
            ))
            .with(Node::leaf(
                "status-inside-the-handler",
                Observed::value(self.inside_the_handler.value()),
            ))
    }
}

/// What a queue's second command buffer showed while the completed handler of the first held, and
/// once it returned. The GPU ran both: the second signals an event behind its fill, which the host
/// saw before it asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BehindAHandler {
    /// The first one's status, read inside its handler.
    pub first_in_its_handler: Status,
    /// Whether the second one's event was signalled, and its fill read, while the handler held.
    pub ran: bool,
    /// Its status [`crate::event_orders::HELD_FOR`] after that, the handler still held.
    pub while_held: Status,
    /// Whether its own completed handler had been called by then.
    pub handler_called: bool,
    /// Its status once it completed, the first one's handler having returned.
    pub released: Status,
}

impl BehindAHandler {
    /// The observations as the sites a case emits under one node.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        let mut node = Node::branch(name, Vec::new());
        for (name, value) in [
            (
                "first/status-in-its-handler",
                self.first_in_its_handler.value(),
            ),
            ("second/the-gpu-ran-it", Value::Bool(self.ran)),
            ("second/status-while-held", self.while_held.value()),
            (
                "second/handler-called-while-held",
                Value::Bool(self.handler_called),
            ),
            ("second/status-once-released", self.released.value()),
        ] {
            node = node.with(Node::leaf(name, Observed::value(value)));
        }
        node
    }
}

/// What a shared event answered whose [`FAR_VALUES`] one queue's command buffers signal in turn, a
/// command buffer of another queue waiting for each before it fills its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarEventValues {
    /// `signaledValue` once each value's two command buffers completed.
    pub signaled: Vec<u64>,
    /// The waiting command buffers' statuses at their ends.
    pub waiting: Vec<Status>,
    /// The bytes they filled, each with its value's number from 1.
    pub bytes: Vec<u8>,
}

impl FarEventValues {
    /// The observations as the sites a case emits under one node.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        let mut node = Node::branch(name, Vec::new());
        for (at, (signaled, waiting)) in self.signaled.iter().zip(&self.waiting).enumerate() {
            node = node
                .with(Node::leaf(
                    format!("{at}/signaled-value"),
                    Observed::value(Value::Uint(*signaled)),
                ))
                .with(Node::leaf(
                    format!("{at}/waiting-status"),
                    Observed::value(waiting.value()),
                ));
        }
        let layout = ByteLayout::buffer(0, self.bytes.len() as u64, Element::U8);
        node.with(Node::leaf(
            "filled",
            Observed::bytes(self.bytes.clone(), layout),
        ))
    }
}

/// The bytes of the Private buffer the long work of [`HeldTimes`] and [`DuringAHandler`] fills, over
/// and over: 64 MiB.
pub const RUNNING_BYTES: u64 = 64 << 20;

/// How many fills of [`RUNNING_BYTES`] go ahead of the signal [`DuringAHandler`] waits for, so the
/// wait begins before the signal lands: 1 GiB written.
pub const FILLS_AHEAD: u32 = 16;

/// How many fills of [`RUNNING_BYTES`] keep the GPU at work while the times are read: fills alone,
/// no loop on the GPU, 4 GiB written.
pub const RUNNING_FILLS: u32 = 64;

/// How many command buffers [`HeldTimes`] runs at most to read one's times while it is scheduled
/// and has not completed.
pub const RUNNING_TRIES: u32 = 8;

/// Whether each of a command buffer's four times is above 0, in the order `kernelStartTime`,
/// `kernelEndTime`, `GPUStartTime`, `GPUEndTime`.
pub type Told = [bool; 4];

/// The names of [`Told`]'s times.
const TIMES: [&str; 4] = [
    "kernelStartTime",
    "kernelEndTime",
    "GPUStartTime",
    "GPUEndTime",
];

/// What a command buffer that waits for an event told of its times before the event's signal
/// ([`crate::event_orders::HELD_FOR`] after its commit), and once it completed; and what one of
/// [`RUNNING_FILLS`] long fills told in its scheduled handler, and right after it while the GPU
/// still ran it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldTimes {
    /// Its status while it waited.
    pub held: Status,
    pub while_held: Told,
    pub once_completed: Told,
    /// The running one's status and times, read inside its scheduled handler.
    pub in_the_scheduled_handler: (Status, Told),
    /// Its times, read between two reads of its status that both answered `Scheduled`; `None`
    /// where none of [`RUNNING_TRIES`] command buffers was met so.
    pub while_running: Option<Told>,
}

impl HeldTimes {
    /// The observations as the sites a case emits under one node.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        let mut node = Node::branch(name, Vec::new()).with(Node::leaf(
            "status-while-held",
            Observed::value(self.held.value()),
        ));
        let (status, in_the_scheduled_handler) = &self.in_the_scheduled_handler;
        node = node
            .with(Node::leaf(
                "status-in-its-scheduled-handler",
                Observed::value(status.value()),
            ))
            .with(Node::leaf(
                "met-scheduled-while-the-gpu-ran-it",
                Observed::value(Value::Bool(self.while_running.is_some())),
            ));
        for (when, told) in [
            ("while-held", self.while_held),
            ("once-completed", self.once_completed),
            ("in-its-scheduled-handler", *in_the_scheduled_handler),
            ("while-running", self.while_running.unwrap_or_default()),
        ] {
            for (time, told) in TIMES.into_iter().zip(told) {
                node = node.with(Node::leaf(
                    format!("{when}/{time}-is-above-0"),
                    Observed::value(Value::Bool(told)),
                ));
            }
        }
        node
    }
}

/// How many encoders each of [`EncodersTime`]'s two command buffers holds, half of them on each side
/// of the moment the host reads its clock. Each fills [`FILL`] bytes.
pub const ENCODERS: usize = 4;

/// How long the host sleeps before and after it reads its clock, in the pause it takes halfway
/// through encoding [`EncodersTime`]'s second command buffer.
pub const PAUSE: Duration = Duration::from_millis(10);

/// A command buffer's `GPUStartTime` and `GPUEndTime`, and a moment of the host's between two of
/// its encoders, all in nanoseconds of the host's clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Met {
    pub start: u64,
    pub end: u64,
    pub moment: u64,
}

/// What `GPUStartTime` and `GPUEndTime` count of a command buffer of [`ENCODERS`] encoders, each
/// answer an order of times of the host's clock. How long the GPU took is no answer, nor does one
/// rest on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodersTime {
    /// Whether the GPU times lie on both sides of a moment at which the first encoders had run and
    /// the others waited for an event the host held back for [`crate::event_orders::HELD_FOR`]:
    /// not so for times that count the first or the last encoders alone, or the encoders' own time
    /// without the wait between them.
    pub every_encoder: bool,
    /// Whether the GPU times begin after a moment at which the host had encoded the first encoders,
    /// and not yet the others nor committed: not so for times that count the encoding.
    pub no_pause: bool,
}

impl EncodersTime {
    /// The answers of the command buffer `held` between its encoders, and of the one the host
    /// `paused` in while it encoded it.
    pub fn of(held: Met, paused: Met) -> Self {
        Self {
            every_encoder: held.start > 0 && held.start <= held.moment && held.moment <= held.end,
            no_pause: paused.moment <= paused.start && paused.start <= paused.end,
        }
    }

    /// The observations as the sites a case emits under one node.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        Node::branch(name, Vec::new())
            .with(Node::leaf(
                "spans-a-wait-between-its-encoders",
                Observed::value(Value::Bool(self.every_encoder)),
            ))
            .with(Node::leaf(
                "begins-after-a-pause-between-encoders",
                Observed::value(Value::Bool(self.no_pause)),
            ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each wrong way to count a command buffer's time answers false.
    #[test]
    fn a_time_that_misses_encoders_or_holds_the_pauses_is_told() {
        let met = |start, end| Met {
            start,
            end,
            moment: 100,
        };
        let answers = |held, paused| {
            let time = EncodersTime::of(held, paused);
            (time.every_encoder, time.no_pause)
        };
        let (whole, after) = (met(20, 180), met(120, 121));
        assert_eq!(answers(whole, after), (true, true));
        let (the_first_alone, the_last_alone) = (met(20, 21), met(179, 180));
        assert_eq!(answers(the_first_alone, after), (false, true));
        assert_eq!(answers(the_last_alone, after), (false, true));
        let from_the_first_encode = met(80, 121);
        assert_eq!(answers(whole, from_the_first_encode), (true, false));
        let untimed = met(0, 0);
        assert_eq!(answers(untimed, untimed), (false, false));
    }
}

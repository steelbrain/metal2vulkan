//! What one queue's command buffers show of their order, and what a command buffer that waits for
//! an event shows of its times.
//!
//! Five probes, one struct of answers each:
//!
//! - [`EnqueueOrder`]: two command buffers enqueued in one order and committed in the other;
//! - [`DuringAHandler`]: the waits that answer while another command buffer's completed handler
//!   still runs;
//! - [`FarEventValues`]: GPU signals and waits of event values further apart than 31 bits;
//! - [`HeldTimes`]: the times of a command buffer an event holds back, and of one that is scheduled
//!   and still runs;
//! - [`EncodersTime`]: how long a command buffer of several encoders ran on the GPU, against the
//!   same encoders in a command buffer each, and against one encoded with pauses.

use crate::case::Answer;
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

/// How many encoders [`EncodersTime`]'s command buffers hold in all, each one fill of
/// [`ENCODER_BYTES`].
pub const ENCODERS: usize = 8;

/// The bytes of the Private buffer each of [`EncodersTime`]'s encoders fills whole: 64 MiB.
pub const ENCODER_BYTES: u64 = 64 << 20;

/// How many times [`EncodersTime`] runs each of its three forms: the shortest of each is read, so
/// other work of the GPU's in one run does not decide the answer.
pub const TIMED_RUNS: usize = 3;

/// How long [`EncodersTime`] sleeps between two encoders: as long as all the encoders ran together,
/// within these bounds, so the pauses are several times the work.
pub const PAUSE: std::ops::RangeInclusive<Duration> =
    Duration::from_millis(2)..=Duration::from_millis(50);

/// What `GPUStartTime` and `GPUEndTime` count of a command buffer of [`ENCODERS`] encoders, each
/// as whether a sum holds that is far off where they count something else. No time is an answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodersTime {
    /// Whether the command buffer's time is the encoders' times together, within a factor of 3:
    /// one that counted a single encoder would answer an eighth.
    pub all_encoders: bool,
    /// Whether the time stays the same, within half the pauses, where the host pauses between the
    /// encoders while it encodes them.
    pub no_pause: bool,
}

/// [`EncodersTime`]'s runs, both sides' in one order. `ran` runs a command buffer of so many
/// encoders, with that pause between them as they are encoded, and answers its time on the GPU.
pub fn encoders_time(
    mut ran: impl FnMut(usize, Duration) -> Answer<Duration>,
) -> Answer<EncodersTime> {
    let (mut whole, mut apart, mut paused) = (Duration::MAX, Duration::MAX, Duration::MAX);
    for _ in 0..TIMED_RUNS {
        whole = whole.min(ran(ENCODERS, Duration::ZERO)?);
        let mut sum = Duration::ZERO;
        for _ in 0..ENCODERS {
            sum += ran(1, Duration::ZERO)?;
        }
        apart = apart.min(sum);
    }
    let between = whole.clamp(*PAUSE.start(), *PAUSE.end());
    for _ in 0..TIMED_RUNS {
        paused = paused.min(ran(ENCODERS, between)?);
    }
    Ok(EncodersTime::of(
        whole,
        apart,
        paused,
        between * (ENCODERS as u32 - 1),
    ))
}

impl EncodersTime {
    /// The answers of three times: of the encoders in one command buffer, of one command buffer an
    /// encoder, summed, and of the first form encoded with `pauses` in all.
    pub fn of(whole: Duration, apart: Duration, paused: Duration, pauses: Duration) -> Self {
        let ran = !whole.is_zero() && !apart.is_zero() && !paused.is_zero();
        Self {
            all_encoders: ran && whole * 3 >= apart && whole <= apart * 3,
            no_pause: ran && paused < whole + pauses / 2,
        }
    }

    /// The observations as the sites a case emits under one node.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        Node::branch(name, Vec::new())
            .with(Node::leaf(
                "is-its-encoders-times-together",
                Observed::value(Value::Bool(self.all_encoders)),
            ))
            .with(Node::leaf(
                "counts-no-pause-between-encoders",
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
        let ms = Duration::from_millis;
        let right = EncodersTime::of(ms(80), ms(90), ms(85), ms(350));
        assert_eq!((right.all_encoders, right.no_pause), (true, true));
        let the_last_alone = EncodersTime::of(ms(10), ms(90), ms(10), ms(70));
        assert!(!the_last_alone.all_encoders);
        let from_the_first_encode = EncodersTime::of(ms(80), ms(90), ms(430), ms(350));
        assert!(!from_the_first_encode.no_pause);
        let untimed = EncodersTime::of(ms(0), ms(0), ms(0), ms(14));
        assert_eq!((untimed.all_encoders, untimed.no_pause), (false, false));
    }
}

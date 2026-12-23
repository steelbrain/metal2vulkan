//! Why a command buffer waited from its commit to its scheduling
//! ([`Metrics::longest_unsubmitted_cause`](crate::Metrics::longest_unsubmitted_cause)).
//!
//! The submit thread schedules every command buffer, and keeps, under the work lock it holds as it
//! does, how long each cause has held its queue or the thread itself, in running totals
//! ([`Spent`]) made from the host times it reads for its passes and submissions anyway. A commit
//! copies the totals, so what each cause took of one command buffer's wait is their difference as
//! it is scheduled ([`cause`]), worked out only for a wait longer than the longest so far.

/// What a command buffer waited for between its commit and its scheduling
/// ([`Metrics::longest_unsubmitted_cause`](crate::Metrics::longest_unsubmitted_cause)). Metal has
/// no counterpart.
///
/// No pipeline compile is among them: a pipeline is made on the thread that asks for it or that
/// encodes the command that needs it, before the commit.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UnsubmittedCause {
    /// No wait was recorded.
    #[default]
    None,
    /// An event's value that no committed command buffer was to signal yet, and that the host had
    /// not set: its own wait's, or that of a command buffer ahead of it in its queue.
    EventUncommitted,
    /// An event's value whose signalling command buffer was committed and not yet submitted: it
    /// waited itself, for an event or for its queue.
    EventHeld,
    /// A command buffer enqueued ahead of it in its queue and not yet committed.
    Uncommitted,
    /// Scheduled handlers, which run on the submit thread: those of other command buffers.
    Handler,
    /// The submit thread inside earlier submissions, their recording and `vkQueueSubmit2` with its
    /// queue's lock included.
    Submission,
    /// Memory: an earlier submission the driver had no memory for, which waited for the GPU and
    /// was made again ([`Metrics::submit_retries`](crate::Metrics::submit_retries)), or one whose
    /// `vkQueueSubmit2` met the runtime's own memory calls
    /// ([`Metrics::submissions_during_frees`](crate::Metrics::submissions_during_frees)).
    Memory,
    /// None of the others took as long as what they leave: the thread's start of a pass, mostly.
    Other,
}

/// A cause the totals count, in the order a wait is shared out among them.
#[derive(Clone, Copy)]
pub(crate) enum By {
    /// [`UnsubmittedCause::EventHeld`], its queue's: the end of an event's hold, so it goes first.
    Signaller,
    /// [`UnsubmittedCause::EventUncommitted`], its queue's.
    NoSignaller,
    /// [`UnsubmittedCause::Memory`], the submit thread's, as the two after it are.
    Memory,
    Submission,
    Handler,
}

/// The nanoseconds each cause has held its queue or the submit thread so far, by [`By`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Spent([u64; 5]);

impl Spent {
    /// `nanos` more for `by`.
    pub(crate) fn add(&mut self, by: By, nanos: u64) {
        self.0[by as usize] += nanos;
    }

    /// An event's hold from `since` to `until`, whose signalling command buffer was committed at
    /// `signaller`, None where none was by `until`.
    pub(crate) fn hold(&mut self, since: u64, until: u64, signaller: Option<u64>) {
        let committed = signaller.map_or(until, |at| at.clamp(since, until.max(since)));
        self.add(By::NoSignaller, committed - since);
        self.add(By::Signaller, until.saturating_sub(committed));
    }

    /// The two's totals together: a queue's and the submit thread's.
    pub(crate) fn with(mut self, other: &Spent) -> Spent {
        for (nanos, more) in self.0.iter_mut().zip(other.0) {
            *nanos += more;
        }
        self
    }
}

/// What a committed command buffer keeps to name the cause of its wait.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Since {
    /// Its queue's and the submit thread's totals at its commit.
    pub(crate) spent: Spent,
    /// How long after its commit the last command buffer enqueued ahead of it was committed.
    pub(crate) behind: u64,
}

/// The cause that took the most of a wait of `wait` nanoseconds, the totals `spent` at its end.
///
/// Each takes at most what those before it left: a cause that already held as the command buffer
/// was committed added its whole length since, and its last part is the command buffer's.
pub(crate) fn cause(wait: u64, since: &Since, spent: &Spent) -> UnsubmittedCause {
    use UnsubmittedCause as Cause;
    let took = |by: By| spent.0[by as usize].saturating_sub(since.spent.0[by as usize]);
    let mut left = wait;
    let mut most = (0, Cause::Other);
    for (nanos, cause) in [
        (since.behind, Cause::Uncommitted),
        (took(By::Signaller), Cause::EventHeld),
        (took(By::NoSignaller), Cause::EventUncommitted),
        (took(By::Memory), Cause::Memory),
        (took(By::Submission), Cause::Submission),
        (took(By::Handler), Cause::Handler),
    ] {
        let nanos = nanos.min(left);
        left -= nanos;
        if nanos > most.0 {
            most = (nanos, cause);
        }
    }
    match left > most.0 {
        true => Cause::Other,
        false => most.1,
    }
}

//! The longest wait of a command buffer from its commit to its scheduling, without a device
//! (`Metrics::longest_unsubmitted_nanos`, `Metrics::longest_unsubmitted_at` and
//! `Metrics::longest_unsubmitted_submit_nanos`): the longest wait is kept with the host time of
//! its commit and the submit thread's time inside `vkQueueSubmit2` since then, a wait still
//! running that the submit thread looks at again grows its own record, and a wait no longer than
//! the longest changes none of the three.

use crate::counters::Counters;

/// A millisecond in nanoseconds of host time.
const MS: u64 = 1_000_000;

/// The longest, its commit's time and its time in submit calls, as a read of the counters gives
/// them.
fn longest(counters: &Counters) -> (u64, u64, u64) {
    let m = counters.metrics();
    (
        m.longest_unsubmitted_nanos,
        m.longest_unsubmitted_at,
        m.longest_unsubmitted_submit_nanos,
    )
}

/// Waits in milliseconds of host time, with no submit call: the longest is the one committed at
/// 10 ms, looked at still waiting at 12 ms and scheduled at 15 ms, kept with its commit's 10 ms
/// through a shorter wait after it and one of the same length.
#[test]
fn the_longest_wait_keeps_its_commit_time() {
    let counters = Counters::new();
    assert_eq!(longest(&counters), (0, 0, 0));
    counters.unsubmitted_for(MS, 0, 3 * MS);
    assert_eq!(longest(&counters), (2 * MS, MS, 0));
    counters.unsubmitted_for(10 * MS, 0, 12 * MS);
    assert_eq!(longest(&counters), (2 * MS, MS, 0));
    counters.unsubmitted_for(10 * MS, 0, 15 * MS);
    assert_eq!(longest(&counters), (5 * MS, 10 * MS, 0));
    counters.unsubmitted_for(20 * MS, 0, 21 * MS);
    counters.unsubmitted_for(30 * MS, 0, 35 * MS);
    assert_eq!(longest(&counters), (5 * MS, 10 * MS, 0));
}

/// The submit calls of 4 ms before a commit count in no wait after it; those of 1 and 2 ms during
/// the longest wait, from its commit at 10 ms to its scheduling at 16 ms, count in it, as seen at
/// a look while it still waits and at its scheduling; a call of 7 ms after it and a shorter wait
/// over it leave the record as it was.
#[test]
fn the_longest_wait_keeps_its_time_in_submit_calls() {
    let counters = Counters::new();
    counters.submit_call(4 * MS);
    let at_commit = counters.submit_call_nanos();
    assert_eq!(at_commit, 4 * MS);
    counters.submit_call(MS);
    counters.unsubmitted_for(10 * MS, at_commit, 12 * MS);
    assert_eq!(longest(&counters), (2 * MS, 10 * MS, MS));
    counters.submit_call(2 * MS);
    counters.unsubmitted_for(10 * MS, at_commit, 16 * MS);
    assert_eq!(longest(&counters), (6 * MS, 10 * MS, 3 * MS));
    counters.submit_call(7 * MS);
    counters.unsubmitted_for(20 * MS, counters.submit_call_nanos(), 23 * MS);
    assert_eq!(longest(&counters), (6 * MS, 10 * MS, 3 * MS));
}

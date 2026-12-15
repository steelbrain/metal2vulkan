//! The longest wait of a command buffer from its commit to its scheduling, without a device
//! (`Metrics::longest_unsubmitted_nanos` and `Metrics::longest_unsubmitted_at`): the longest wait
//! is kept with the host time of its commit, a wait still running that the submit thread looks at
//! again grows its own record, and a wait no longer than the longest changes neither.

use crate::counters::Counters;

/// The longest and its commit's time, as a read of the counters gives them.
fn longest(counters: &Counters) -> (u64, u64) {
    let m = counters.metrics();
    (m.longest_unsubmitted_nanos, m.longest_unsubmitted_at)
}

/// Waits in milliseconds of host time: the longest is the one committed at 10 ms, looked at
/// still waiting at 12 ms and scheduled at 15 ms, kept with its commit's 10 ms through a shorter
/// wait after it and one of the same length.
#[test]
fn the_longest_wait_keeps_its_commit_time() {
    const MS: u64 = 1_000_000;
    let counters = Counters::new();
    assert_eq!(longest(&counters), (0, 0));
    counters.unsubmitted_for(MS, 3 * MS);
    assert_eq!(longest(&counters), (2 * MS, MS));
    counters.unsubmitted_for(10 * MS, 12 * MS);
    assert_eq!(longest(&counters), (2 * MS, MS));
    counters.unsubmitted_for(10 * MS, 15 * MS);
    assert_eq!(longest(&counters), (5 * MS, 10 * MS));
    counters.unsubmitted_for(20 * MS, 21 * MS);
    counters.unsubmitted_for(30 * MS, 35 * MS);
    assert_eq!(longest(&counters), (5 * MS, 10 * MS));
}

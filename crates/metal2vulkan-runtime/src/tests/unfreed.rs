//! Memory given back and not yet freed, without a device: `Metrics::unfreed_bytes_max` keeps the
//! most bytes `Gauges::unfreed_bytes` counted at once, so a burst of give-backs the block-maker
//! thread frees before any read of the gauge still shows its peak.

use crate::counters::{Counters, Gauge};

const MIB: u64 = 1 << 20;

/// Give-backs of 64 and 16 MiB, the first freed before a third of 4 MiB comes, then all freed
/// before any read: the gauge reads 0 and the maximum 80 MiB, the most held at once, neither the
/// give-backs' sum (84 MiB) nor the gauge after the last one (20 MiB). Past that read, a burst of
/// less leaves it, and a burst of more raises it to its own peak.
#[test]
fn a_burst_of_give_backs_freed_before_any_read_keeps_its_peak() {
    let counters = Counters::new();
    let free = |bytes| counters.fall_by(Gauge::UnfreedBytes, bytes);
    let read = || {
        let unfreed = counters.gauges().unfreed_bytes;
        (unfreed, counters.metrics().unfreed_bytes_max)
    };
    counters.given_back(64 * MIB);
    counters.given_back(16 * MIB);
    free(64 * MIB);
    counters.given_back(4 * MIB);
    free(16 * MIB);
    free(4 * MIB);
    assert_eq!(read(), (0, 80 * MIB));
    counters.given_back(8 * MIB);
    free(8 * MIB);
    assert_eq!(read(), (0, 80 * MIB));
    counters.given_back(48 * MIB);
    counters.given_back(48 * MIB);
    free(48 * MIB);
    free(48 * MIB);
    assert_eq!(read(), (0, 96 * MIB));
}

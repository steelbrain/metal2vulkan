//! A command buffer's times (`times.rs`) without a device: the durations of the GPU's ticks across
//! the wrap of their valid bits; timestamps placed on the host clock by a calibration either side
//! of its reading, by the completion seen where the calibration would place them after it, and by
//! the kernel start where it would place them before it; the overlap pairings taken at completions
//! allow; the period a pairing holds for; and the host clock they are placed on rising.

use crate::times::{Calibration, Ticks, CALIBRATION_PERIOD};

/// A calibration that read the GPU's tick `tick` at host nanosecond `host`, taken then.
fn calibration(tick: u64, host: u64) -> Calibration {
    Calibration {
        tick,
        host,
        taken: host,
    }
}

#[test]
fn durations_count_ticks_of_the_period_across_a_wrap() {
    let ticks = Ticks::new(52.083_332, 36);
    assert_eq!(ticks.span(1_000, 1_000), 0);
    assert_eq!(ticks.span(1_000, 1_096), 5_000);
    // From 10 ticks before the 36 bits wrap to 5 after: 15 ticks.
    let before = (1u64 << 36) - 10;
    assert_eq!(ticks.span(before, 5), 781);
    // An end before the start is no duration.
    assert_eq!(ticks.span(1_096, 1_000), 0);
    // Only the valid bits count: values with bits set past a queue's 48 span as their low 48
    // bits do, across the wrap (8 ticks of 2.5 ns).
    let bits48 = Ticks::new(2.5, 48);
    assert_eq!(bits48.span(u64::MAX - 4, (1 << 60) | 3), 20);
    let full = Ticks::new(1.0, 64);
    assert_eq!(full.span(u64::MAX - 1, 3), 5);
}

#[test]
fn a_calibration_places_timestamps_on_the_hosts_clock_either_side_of_it() {
    let ticks = Ticks::new(2.0, 64);
    let pair = calibration(1_000, 5_000_000);
    assert_eq!(pair.at(&ticks, 1_000), 5_000_000);
    assert_eq!(pair.at(&ticks, 1_500), 5_001_000);
    assert_eq!(pair.at(&ticks, 500), 4_999_000);
    // Across the bits' wrap, the nearer direction: 8 bits, 6 ticks after 250 is 0 after the wrap.
    let narrow = Ticks::new(1.0, 8);
    let pair = calibration(250, 1_000);
    assert_eq!(pair.at(&narrow, 0), 1_006);
    assert_eq!(pair.at(&narrow, 244), 994);
}

/// A command buffer's two timestamps that the calibration places after its kernel start and
/// before the completion seen are the calibration's placement.
#[test]
fn a_span_is_placed_by_the_calibration() {
    let ticks = Ticks::new(1.0, 64);
    let mut reading = calibration(100, 10_000);
    let within = (10_000, 99_999);
    assert_eq!(reading.place(&ticks, (150, 400), within), (10_050, 10_300));
}

/// A calibration 65 s off, as a Radeon 780M's after two MODE2 resets (the device's timestamps run
/// 65.15 s past the domain the calibration read), would place the times far past the completion
/// seen: they are placed by the completion, the end at it and the start their exact span before.
#[test]
fn a_calibration_65_s_ahead_places_times_by_the_completion() {
    let ticks = Ticks::new(1.0, 64);
    // The work ran 1_000 ns from 2_000_100 to 2_001_100 (ticks equal host nanoseconds by the
    // sound calibration), its kernel start 100 ns before, and its completion was seen at
    // 2_002_000.
    let (start, end, from, seen) = (2_000_100, 2_001_100, 2_000_000, 2_002_000);
    let ahead = 65_152_099_677;
    let mut off = calibration(1_000_000, 1_000_000);
    assert_eq!(
        off.place(&ticks, (start + ahead, end + ahead), (from, seen)),
        (2_001_000, 2_002_000)
    );
}

/// A calibration read early, its host value taken before the GPU's tick or behind it by the GPU
/// clock's drift since the pairing, would place a command buffer's start before its kernel start,
/// before which none of its work went to the GPU: the start is its kernel start and the end its
/// exact span after it, before the completion seen, and the pairing moves later by the deficit, so
/// a command buffer placed after the move keeps its order against the first.
#[test]
fn a_calibration_read_early_places_no_start_before_its_kernel_start() {
    let ticks = Ticks::new(1.0, 64);
    // The GPU's tick `t` is host nanosecond `t + TRUE`; the calibration's host value is 300 us
    // early.
    const TRUE: u64 = 10_000_000;
    let mut pairing = calibration(1_000, 1_000 + TRUE - 300_000);
    // The first command buffer's kernel start is 10 us before its run, ticks 60_000 to 61_000;
    // its completion was seen 30 us after its end.
    let (first, first_from) = ((60_000, 61_000), 50_000 + TRUE);
    let first_seen = first.1 + TRUE + 30_000;
    let placed_first = pairing.place(&ticks, first, (first_from, first_seen));
    assert_eq!(placed_first, (first_from, first_from + 1_000));
    // The second's kernel start is the first's kernel end, before the first ran; it ran ticks
    // 61_000 to 64_000, right behind the first, and was seen 20 us after its end. The pairing
    // the first moved places it after its kernel start, by the first's 10 us.
    let (second, second_from) = ((61_000, 64_000), 50_500 + TRUE);
    let second_seen = second.1 + TRUE + 20_000;
    let (start, end) = pairing.place(&ticks, second, (second_from, second_seen));
    assert!(second_from <= start, "{second_from} {start}");
    assert_eq!((start, end), (51_000 + TRUE, 54_000 + TRUE));
    assert!(placed_first.1 <= start, "{placed_first:?} then {start}");
}

/// A span longer than the host time from its kernel start to its completion seen, which no run
/// between the two can take on the host's clock (the GPU's clock running fast against it), fits
/// no placement: its start is its kernel start and its end the completion seen, so neither passes
/// its bound and the end is never before the start.
#[test]
fn a_span_longer_than_its_kernel_start_to_its_completion_ends_at_the_completion() {
    let ticks = Ticks::new(1.0, 64);
    let mut pairing = calibration(0, 0);
    // Its kernel start is host 5_000, its completion was seen at 9_000, and its ticks span 5_000.
    let (from, seen) = (5_000, 9_000);
    assert_eq!(
        pairing.place(&ticks, (4_000, 9_000), (from, seen)),
        (from, seen)
    );
}

/// A device without clock calibration pairs its clocks at completions (`Calibration::seen`): the
/// round's latest end timestamp at the host time the round was seen. A later round seen sooner
/// after its end moves the pairing earlier, and a command buffer placed before the move keeps its
/// times, so two command buffers of one queue are placed overlapping by the difference of the two
/// completions' latencies less the gap between them on the GPU, never more; each span stays
/// exact, and no time is earlier than the GPU's own (the runtime's known gaps).
#[test]
fn completion_pairings_overlap_two_command_buffers_by_at_most_their_latencies_difference() {
    let ticks = Ticks::new(1.0, 64);
    // The GPU's tick `t` is host nanosecond `t + TRUE`.
    const TRUE: u64 = 10_000_000;
    // The first command buffer ran ticks 1_000 to 2_000 and its round was seen 200 us after its
    // end; the round's pairing is its end at that host time.
    let (first, first_late) = ((1_000, 2_000), 200_000);
    let first_seen = first.1 + TRUE + first_late;
    let mut pairing = calibration(first.1, first_seen);
    // Each kernel start is 5 us before its run.
    let first_from = first.0 + TRUE - 5_000;
    let placed_first = pairing.place(&ticks, first, (first_from, first_seen));
    assert_eq!(placed_first, (first.0 + TRUE + first_late, first_seen));
    for gap in [0, 50_000, 180_000, 300_000] {
        let mut pairing = pairing;
        // The second starts `gap` ticks after the first ends, runs 3_000, and its round is seen
        // 20 us after its end.
        let second = (first.1 + gap, first.1 + gap + 3_000);
        let second_late = 20_000;
        let second_seen = second.1 + TRUE + second_late;
        let second_from = second.0 + TRUE - 5_000;
        let (start, end) = pairing.place(&ticks, second, (second_from, second_seen));
        assert_eq!(end - start, 3_000, "gap {gap}: the span");
        assert!(
            end <= second_seen,
            "gap {gap}: no end after its completion was seen"
        );
        assert!(
            start >= second.0 + TRUE,
            "gap {gap}: no time before the GPU's own"
        );
        let overlap = placed_first.1.saturating_sub(start);
        assert_eq!(
            overlap,
            (first_late - second_late).saturating_sub(gap),
            "gap {gap}: the overlap is the latencies' difference less the gap"
        );
    }
}

/// A round's command buffers, all seen complete at one host time, are placed by a pairing bounded
/// first by their latest end ([`Calibration::bound`]): however late the pairing, none is placed
/// after that time and each keeps the gap to the one before it that the GPU's clock gives,
/// where one placed after another with no bound ends where the one before it does. The latest end
/// is the latest across the wrap of the valid bits, whatever its place in the round, and a pairing
/// that places it no later than the time seen is not moved.
#[test]
fn a_rounds_latest_end_bounds_its_pairing_before_any_of_it_is_placed() {
    let ticks = Ticks::new(1.0, 20);
    let top = 1u64 << 20;
    // The GPU's tick `top - 5_000` is host nanosecond 10_000_000 by the true pairing; the third
    // command buffer runs across the counter's wrap. All are seen 20 us after the third's end.
    let pairs = [
        (top - 5_000, top - 4_000),
        (top - 3_500, top - 1_000),
        (top - 500, 700),
    ];
    let seen = 10_000_000 + 5_700 + 20_000;
    for late in [0, 25_000, 400_000] {
        let mut pairing = calibration(top - 5_000, 10_000_000 + late);
        let mut unbounded = pairing;
        pairing.bound(&ticks, [pairs[2].1, pairs[0].1, pairs[1].1], seen);
        let start = 10_000_000 + late.min(20_000);
        assert_eq!(pairing.host, start, "{late}");
        assert_eq!(pairing.taken, unbounded.taken, "{late}: its period");
        let place = |pairing: &mut Calibration| {
            pairs.map(|pair| pairing.place(&ticks, pair, (9_990_000, seen)))
        };
        assert_eq!(
            place(&mut pairing),
            [(0, 1_000), (1_500, 4_000), (4_500, 5_700)].map(|(a, b)| (start + a, start + b)),
            "{late}"
        );
        // What the bound is for: without it, a pairing later than the round was seen places the
        // second over the first.
        let without = place(&mut unbounded);
        assert_eq!(without[1].0 < without[0].1, late > 20_000, "{late}");
    }
    let mut pairing = calibration(0, 5);
    pairing.bound(&ticks, [], 0);
    assert_eq!(pairing.host, 5, "a round with no timestamps");
}

/// A pairing holds for its period from when it was taken, however far a placement moved its host
/// time: earlier, by a completion seen sooner after its end than the pairing's own, or later, by a
/// kernel start.
#[test]
fn a_pairing_is_due_a_period_after_it_was_taken_wherever_a_placement_moved_it() {
    let ticks = Ticks::new(1.0, 64);
    const TAKEN: u64 = 1_000_000_000;
    let due_at = |pairing: Calibration, what: &str| {
        assert!(!pairing.due(TAKEN), "{what}: as it was taken");
        assert!(
            !pairing.due(TAKEN + CALIBRATION_PERIOD - 1),
            "{what}: early"
        );
        assert!(pairing.due(TAKEN + CALIBRATION_PERIOD), "{what}: late");
    };
    due_at(calibration(5_000, TAKEN), "not moved");
    // A completion seen 1 ms after the pairing, of a run whose end the pairing places 60 ms after
    // it: the pairing's host time moves 59 ms earlier.
    let mut earlier = calibration(5_000, TAKEN);
    let end = 5_000 + 60_000_000;
    let placed = earlier.place(&ticks, (end - 1_000, end), (0, TAKEN + 1_000_000));
    assert_eq!(placed.1, TAKEN + 1_000_000);
    due_at(earlier, "moved earlier");
    // A kernel start 40 ms after where the pairing places the start: it moves 40 ms later.
    let mut later = calibration(5_000, TAKEN);
    let within = (TAKEN + 40_000_000, TAKEN + 50_000_000);
    let placed = later.place(&ticks, (5_000, 6_000), within);
    assert_eq!(placed.0, TAKEN + 40_000_000);
    due_at(later, "moved later");
}

#[test]
fn the_host_time_rises() {
    let first = crate::host_time();
    let second = crate::host_time();
    assert!(first > 0 && second >= first, "{first} then {second}");
}

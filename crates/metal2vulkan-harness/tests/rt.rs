//! The runtime through the harness, on the device the cfg names (docs/VALIDATION.md): a range
//! given back is the next one taken, buffers alive at once lie apart, and a buffer longer than a
//! pooled block takes a block of its own; and what textures released under work in flight leave
//! waiting stays within what the work in flight accounts for (`releases_under_work`), and a
//! queue's command buffers beside another queue's backlog complete, each waiter after its
//! signaller (`two_queues`); each churn row's gauges hold still from its 100th iteration to its
//! 200th, read quiet, and from its first busy read to its second, read with no quiet wait, the
//! first past 1,280 of the device's events after the quiet read, its allocations in use and its
//! parameter ring's blocks among them, and read 0 once its device dropped (`churn_all_day`,
//! `churn_rest`); long Private lengths taken again at a slow program's pace are made once and never freed (`slow_reuse`);
//! and an idle device comes back to no Private memory within the row's patience, its time and
//! count recorded (`returns_to_fixed`).
#![cfg(any(m2v_gpu, m2v_cpu_icd))]

use metal2vulkan_harness::authored::OwnRow;
use metal2vulkan_harness::run::OwnReport;
use metal2vulkan_harness::{rt, Buffer, Device, Storage};

#[test]
fn a_range_given_back_is_the_next_taken_and_live_buffers_lie_apart() {
    let device = rt::system_default(None).unwrap();
    let at = |buffer: &rt::Buffer| buffer.contents().unwrap().as_ptr() as usize;
    let first = device.new_buffer(4096, Storage::Shared).unwrap();
    let second = device.new_buffer(4096, Storage::Shared).unwrap();
    let (first_at, second_at) = (at(&first), at(&second));
    assert!(
        second_at >= first_at + 4096 || second_at + 4096 <= first_at,
        "{first_at:#x} and {second_at:#x} overlap"
    );
    drop(first);
    let third = device.new_buffer(4096, Storage::Shared).unwrap();
    assert_eq!(at(&third), first_at, "the range given back is taken again");
    let private = device.new_buffer(4096, Storage::Private).unwrap();
    assert!(private.contents().is_none());
    // Past a pooled block: a dedicated block, released when the buffer is dropped.
    let long = (device.new_buffer(256 << 20 | 4096, Storage::Shared)).unwrap();
    metal2vulkan_harness::run::zeroed(&long, 256 << 20 | 4096, 4096).unwrap();
    drop(long);
    drop((second, third, private));
}

/// The runtime's row `releases_under_work` passes its check: textures released while three
/// command buffers keep the GPU running leave, at the 100th and the 200th iteration, no more
/// waiting and live than the work in flight accounts for.
#[test]
fn releases_under_work_in_flight_stay_flat() {
    let device = rt::system_default(None).unwrap();
    let report = (device.own_row(OwnRow::ReleasesUnderWork))
        .expect("a row of the runtime's own")
        .unwrap_or_else(|why| panic!("{why}"));
    println!("releases_under_work: {}", report.lines.join("; "));
}

/// The runtime's row `two_queues` passes its check: every command buffer a queue commits beside
/// another queue's backlog completes, and each that waits for a signal of the other's ends after
/// its signaller. Each part counts its backlog's gaps with a run of the other queue's in them and
/// without, and records the percentiles of each kind it has a gap of.
#[test]
fn two_queues_complete_each_waiter_after_its_signaller() {
    let device = rt::system_default(None).unwrap();
    let report = (device.own_row(OwnRow::TwoQueues))
        .expect("a row of the runtime's own")
        .unwrap_or_else(|why| panic!("{why}"));
    println!("two_queues: {}", report.lines.join("; "));
    let count = |key: &str| (report.metrics.iter()).find(|(name, _)| *name == key);
    let timed = |key: &str| report.times.iter().any(|(name, _)| *name == key);
    for part in ["a_gap", "wait_a_gap"] {
        let mut gaps = 0;
        for kind in ["no_b", "with_b"] {
            let (_, n) = count(&format!("{part}_{kind}_count")).expect("a count of each kind");
            for p in ["p50", "p90"] {
                assert_eq!(
                    timed(&format!("{part}_{kind}_{p}")),
                    *n > 0,
                    "{part}_{kind}_{p}"
                );
            }
            gaps += n;
        }
        assert!(gaps > 0, "{part}: no gap of A's");
    }
}

/// The runtime's row `slow_reuse` counts what the matrix holds it to on every card: its three
/// long Private lengths, taken again each 300 ms frame and then each frame with a command buffer
/// in flight for 1.2 s, made once each, nothing freed and nothing made again after a free.
#[test]
fn slow_reuse_makes_each_long_length_once_and_frees_nothing() {
    let device = rt::system_default(None).unwrap();
    let report = (device.own_row(OwnRow::SlowReuse))
        .expect("a row of the runtime's own")
        .unwrap_or_else(|why| panic!("{why}"));
    println!("slow_reuse: {}", report.lines.join("; "));
    assert!(report.times.is_empty());
    assert_eq!(
        report.metrics,
        [("makes", 3), ("frees", 0), ("remade", 0)],
        "{}",
        report.lines.join("; ")
    );
}

/// The runtime's row `returns_to_fixed` passes its check: the textures and Private blocks of the
/// runtime's own return test, released at once, leave the device with no Private memory within
/// a minute, once it is quiet; it records its time, `took`, and its count, `most_bytes`. The count is read
/// once the block-maker thread made the class's reserve after the takes, so it holds the reserve
/// wherever that thread had got when the last take returned. A take that no free range fits
/// makes a unit of its own while that thread may be making one ahead, so a second device's count
/// is within one unit of the first's, as the matrix holds it to its base's, not equal to it (on
/// lavapipe, two devices in one process counted 496,893,952 and 480,116,736 bytes).
#[test]
fn returns_to_fixed_comes_back_within_its_patience_and_records_how_soon() {
    let run = || {
        let device = rt::system_default(None).unwrap();
        let report = (device.own_row(OwnRow::ReturnsToFixed))
            .expect("a row of the runtime's own")
            .unwrap_or_else(|why| panic!("{why}"));
        println!("returns_to_fixed: {}", report.lines.join("; "));
        report
    };
    let report = run();
    let times: Vec<&str> = report.times.iter().map(|(what, _)| *what).collect();
    let metrics: Vec<&str> = report.metrics.iter().map(|(what, _)| *what).collect();
    assert_eq!((times, metrics), (vec!["took"], vec!["most_bytes"]));
    let most = |metrics: &[(&str, u64)]| match metrics {
        [("most_bytes", bytes)] => *bytes,
        other => panic!("{other:?}"),
    };
    let (first, second) = (most(&report.metrics), most(&run().metrics));
    assert!(
        first.abs_diff(second) <= metal2vulkan_runtime::MemoryClass::Private.block_len(),
        "a second device's most_bytes, {second}, is more than one unit from the first's, {first}"
    );
}

/// `row`'s report, its lines printed under `name`, its gauges held as the matrix judges them:
/// each still from `@100` to `@200` and from `@busy1` to `@busy2`, the allocations in use and the
/// ring's blocks among them, but the memory pool's `blocks`, which may only fall, and each 0 at
/// `@drop`.
fn churned(name: &str, row: OwnRow) {
    let device = rt::system_default(None).unwrap();
    let report: OwnReport = (device.own_row(row))
        .expect("a row of the runtime's own")
        .unwrap_or_else(|why| panic!("{why}"));
    for line in &report.lines {
        println!("{name}: {line}");
    }
    let at = |point: &str| {
        let read = report.gauges.iter().find(|(at, _)| *at == point);
        read.unwrap_or_else(|| panic!("{name}: no read at {point}"))
            .1
            .clone()
    };
    // Each pair held as the matrix holds it: the quiet reads, then the busy ones.
    let moved: Vec<String> = [("100", "200"), ("busy1", "busy2")]
        .into_iter()
        .flat_map(|(first, second)| {
            let (first, second) = (at(first), at(second));
            (first.into_iter().zip(second))
                .filter(|((gauge, at), (_, then))| match *gauge {
                    "blocks" => then > at,
                    _ => then != at,
                })
                .map(|((gauge, at), (_, then))| format!("{gauge} {at} -> {then}"))
                .collect::<Vec<_>>()
        })
        .collect();
    let dropped = at("drop");
    let live: Vec<String> = (dropped.iter())
        .filter(|(_, value)| *value != 0)
        .map(|(gauge, value)| format!("{gauge} {value}"))
        .collect();
    assert!(
        moved.is_empty() && live.is_empty(),
        "{name}: from the 100th iteration to the 200th, or the first busy read to the second: \
         {moved:?}; live at the device's drop: {live:?}"
    );
}

/// The runtime's row `churn_all_day`: the kinds a long-running VM makes and releases all day, made
/// and released together in each iteration, leave the device's gauges still from the 100th
/// iteration to the 200th, read quiet, and from the first busy read to the second, read with no
/// quiet wait, and none live once its device dropped.
#[test]
fn churn_all_day_holds_every_gauge_still_and_frees_all_at_the_drop() {
    churned("churn_all_day", OwnRow::ChurnAllDay);
}

/// The runtime's row `churn_rest`: the other kinds, as `churn_all_day`'s are.
#[test]
fn churn_rest_holds_every_gauge_still_and_frees_all_at_the_drop() {
    churned("churn_rest", OwnRow::ChurnRest);
}

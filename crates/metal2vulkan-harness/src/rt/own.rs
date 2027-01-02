//! The runtime's rows of its own ([`OwnRow`]), each on a device of its own on the harness's GPU, so
//! that nothing an earlier workload left in the harness's device runs beside it.
//!
//! The idle rows hold the runtime's idle rule: an idle allocation is freed once 250 ms and 1,024 of
//! the device's events (its takes of blocks, its copies' spans of staging and its command buffers
//! committed) have passed since it went idle, or once the device is quiet, with nothing in flight
//! and no event for a second, when everything idle goes but, while the device holds a block, each
//! class's reserve. A free's start is read from the idle bytes (`Gauges::shared_idle_bytes`,
//! `Gauges::private_idle_bytes`), which fall as the block-maker thread takes an allocation out of
//! the pool to free it; an allocation going idle raises them. A small block held to the end keeps
//! the Shared class's first allocation live, and so each class's reserve through the quiet second,
//! and each unit block is taken once the block-maker thread has made the class's wholly free unit
//! ahead of need, read from the class's idle bytes, which a take and a make set as each lands
//! (never from `Gauges::shared_reserve_bytes`, which the thread sets only as its next pass
//! begins), so each lies in an allocation of its own. Without commits, the row's frees are the
//! quiet second's, the four units given back; the first is to
//! begin within 25 ms of a second after the row's last take, and none before it, every free is to
//! end before the row reads its counts, and the reserves, the Shared unit made after the last
//! take and the Private class's first allocation, are to stay. With a
//! commit every 2 ms the device is never quiet, and each free is to begin once 1,024 commits have
//! passed since its allocation went idle, within 12 commits more: the Shared class keeps the unit
//! a block was given back in last, so the first to go is the unit made ahead that no block was
//! taken in, idle since before the first commit, and the two after it the units of the first two
//! of the row's three blocks, given back one after the other. Each row's counts are its frees and
//! those of each cause (`Metrics::idle_frees_by_cause`).
//!
//! The slow-reuse row takes long lengths again at a slow program's pace: two Private blocks and a
//! Private texture, each longer than the 16 MiB unit so each makes an allocation of its own
//! length, made and released each 300 ms frame, past the idle age but a few events a frame, then
//! each frame with a command buffer held in flight at an event's wait for longer than the quiet
//! second. Its counts are the long Private allocations made (`Metrics::private_makes_by_len`), the
//! idle allocations freed and the Private allocations made again within a second of a free
//! (`Metrics::private_remade_after_frees`); the matrix holds them at 3, 0 and 0.
//!
//! The return row makes the mix of the runtime's own test of an idle device's return to no
//! Private memory (`every_device_returns_to_no_private_memory_once_quiet` in its places tests)
//! through the API, releases it all, and times the return: the test proves the device comes back,
//! and the row records how soon. The xorshift sequence that sizes the textures and blocks is the
//! test's, so the two make the same work.
//!
//! The export row times `vkQueueSubmit2` of one command buffer that records a global memory
//! barrier, on the presenting queue, waited for by a fence before the next, in rounds that take
//! turns with no export and with 64 live; its times are the medians of the rounds' medians, in
//! microseconds. A device that exports no handle reports so and times nothing.
//!
//! The releases row reads the runtime's gauges with its work in flight, never at an idle device:
//! a release that waits for more than the work committed before it is freed only as the GPU idles,
//! so a read at idle would not see it wait.
//!
//! The two-queue row sizes queue A's command buffers by one fill's GPU run, the least of five
//! on a queue of its own, and times queue B's from just before its commit to its completed
//! handler. A's thread commits while its queue has room for a command buffer, so its backlog
//! stays full throughout. A's gaps, the GPU idle between two of its command buffers less B's
//! runs within it, are split by the GPU times recorded: those where one of B's runs falls in the
//! gap, at least in part, and those where none does ([`a_gaps`]); each kind has its percentiles
//! and its count. A gap whose recorded times cross, A's next start placed before its last end, is
//! in neither kind and has a count of its own.

use super::{churn, error, sparse};
use crate::authored::OwnRow;
use crate::run::OwnReport;
use crate::Result;
use ash::vk;
use metal2vulkan_runtime as rt;
use std::cmp;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// The matrix's names of the idle rows' counts beside `frees`: those of each cause of
/// `Metrics::idle_frees_by_cause` the rows hold.
const CAUSE_COUNTS: [&str; 2] = ["passed_over_frees", "quiet_frees"];

/// The runtime's quiet time: a device with nothing in flight and no event for this long frees
/// everything idle but, while it holds a block, each class's reserve.
pub(super) const QUIET: Duration = Duration::from_secs(1);

/// How far past [`QUIET`] after its last take the idle row without commits allows its first
/// free to begin, and how far before it, for the runtime's clock against the row's.
const ON_TIME: Duration = Duration::from_millis(25);
const EARLY: Duration = Duration::from_millis(2);

/// The runtime's idle events: an idle allocation is passed over, and freed, once this many of
/// the device's events have passed since it went idle, as well as 250 ms.
pub(super) const IDLE_EVENTS: u64 = 1024;

/// How many commits past [`IDLE_EVENTS`] the idle row with commits allows a free to begin: about
/// 25 ms of them.
const LATE_COMMITS: u64 = 12;

/// When the idle row with commits gives its first block back, after its commits began.
const FIRST_AFTER: Duration = Duration::from_millis(500);

/// How often the idle row with commits commits a command buffer.
const COMMIT_EVERY: Duration = Duration::from_millis(2);

/// The longest a row waits for a unit made ahead of need, a block given back, or the idle row
/// without commits for its frees past [`QUIET`].
const WAIT: Duration = Duration::from_secs(10);

/// The blocks the idle row with commits takes and gives back, and so its frees.
const BLOCKS: usize = 3;

/// The longest the idle row with commits waits for its [`BLOCKS`] frees: they take about 5 s at
/// [`COMMIT_EVERY`], and more where a sleep is longer.
const COMMITS_WAIT: Duration = Duration::from_secs(60);

/// The slow-reuse row's long lengths: two Private blocks and the side of a square `RGBA8Unorm`
/// Private texture, each longer than the 16 MiB unit (the texture 20.25 MiB).
const SLOW_LENS: [u64; 2] = [18 * (1 << 20) + 192 * 1024, 40 << 20];
const SLOW_SIDE: u32 = 2304;

/// The slow-reuse row's frames: those with nothing in flight between them, each this long past
/// its release, past the idle age; then those with a command buffer held in flight at an event's
/// wait for [`HELD_FOR`], past [`QUIET`].
const SLOW_FRAMES: u32 = 10;
const SLOW_FRAME: Duration = Duration::from_millis(300);
const HELD_FRAMES: u32 = 3;
const HELD_FOR: Duration = Duration::from_millis(1200);

/// The textures the return row makes, and the Private blocks it takes beside its long one.
const RETURN_TEXTURES: u32 = 160;
const RETURN_BLOCKS: u32 = 64;

/// The longest the return row waits for the device to come back to its fixed Private memory: the
/// guard of its check against a device that never comes back, no bound on how soon.
const PATIENCE: Duration = Duration::from_secs(60);

/// The exports live in the export row's second kind of round: the consumer's cap of surface
/// caches.
const EXPORTS: usize = 64;

/// The bytes of each export of the export row.
const EXPORT_LEN: u64 = 1 << 16;

/// The submissions of each kind in a round of the export row.
const SUBMITS: usize = 200;

/// The rounds of the export row.
const ROUNDS: usize = 3;

/// The iterations of the releases row, and those after which it reads the gauges.
const ITERATIONS: u32 = 200;
const READ_AFTER: [u32; 2] = [100, 200];

/// The command buffers the releases row keeps in flight.
const IN_FLIGHT: usize = 3;

/// The textures each iteration of the releases row makes, each with a view, and their side.
const TEXTURES: u32 = 8;
const SIDE: u32 = 64;

/// The bytes of the buffer the releases row's command buffers write, and the fills of it each
/// makes: 1 GiB written a command buffer.
const FILL_LEN: u64 = 256 << 20;
const FILLS: u32 = 4;

/// The iterations' worth of releases waiting and of live textures the releases row allows at
/// each read: one for each command buffer in flight and one for the one being made.
const HELD_ITERATIONS: u64 = IN_FLIGHT as u64 + 1;

/// The iterations' worth of the texture blocks' bytes the releases row allows at each read: the
/// iterations whose images today's runtime still holds ([`releases_under_work`]).
const PLACED_ITERATIONS: u64 = 2 * IN_FLIGHT as u64 - 1;

/// The command buffers queue A of the two-queue row keeps uncompleted, its queue's maximum; the
/// GPU run it sizes each to, in nanoseconds, and the most fills it gives one for it.
const BACKLOG: u32 = 8;
const LONG_RUN: u64 = 20_000_000;
const MOST_FILLS: u64 = 256;

/// Queue B's maximum in the two-queue row, past the command buffers it keeps uncompleted, and the
/// bytes of the buffer each of its command buffers fills once.
const B_COUNT: u32 = 64;
const SMALL_LEN: u64 = 4096;

/// How often the two-queue row commits queue B's command buffer, and how many it commits in each
/// part.
const FRAME: Duration = Duration::from_micros(16_667);
const FRAMES: u32 = 60;

/// `row` on a device of its own on `physical`. A row that records gauges records them once more
/// after the device dropped, through its counters, which outlive it.
pub(super) fn run(physical: &rt::PhysicalDevice, row: OwnRow) -> Result<OwnReport> {
    let device = rt::Device::new(physical, rt::DeviceOptions::default()).map_err(error)?;
    let counters = device.counters();
    let mut report = match row {
        OwnRow::IdleFrees => idle_frees(&device),
        OwnRow::IdleFreesUnderCommits => idle_frees_under_commits(&device),
        OwnRow::SlowReuse => slow_reuse(&device),
        OwnRow::ReturnsToFixed => returns_to_fixed(&device),
        OwnRow::ExportSubmitCost => export_submit_cost(&device),
        OwnRow::ReleasesUnderWork => releases_under_work(&device),
        OwnRow::TwoQueues => two_queues(&device),
        OwnRow::SparseCommits => sparse::sparse_commits(&device),
        OwnRow::ChurnAllDay => churn::all_day(&device),
        OwnRow::ChurnRest => churn::rest(&device),
    }?;
    if !report.gauges.is_empty() {
        drop(device);
        report
            .gauges
            .push(("drop", churn::recorded(counters.gauges())));
    }
    Ok(report)
}

/// The two-queue row ([`OwnRow::TwoQueues`]): its part with unrelated work, then its part in
/// the consumer's shape, each of A's command buffers signalling at its tail and a waiter on B
/// committed right after it.
fn two_queues(device: &rt::Device) -> Result<OwnReport> {
    let block = (device.take_block(rt::MemoryClass::Private, FILL_LEN)).map_err(error)?;
    let long = (device.new_buffer(block.id, 0, FILL_LEN, None)).map_err(error)?;
    let small_block = (device.take_block(rt::MemoryClass::Shared, SMALL_LEN)).map_err(error)?;
    let small = (device.new_buffer(small_block.id, 0, SMALL_LEN, None)).map_err(error)?;
    // One fill's GPU run, the least of five on a queue of its own after a warm-up of
    // [`MOST_FILLS`] fills that brings the GPU's clock up, sizes A's command buffers.
    let calibrate = device.new_command_queue(1).map_err(error)?;
    let mut fill_run = u64::MAX;
    for fills in [MOST_FILLS, 1, 1, 1, 1, 1] {
        let command_buffer = calibrate.command_buffer().map_err(error)?;
        fill(&command_buffer, &long, FILL_LEN, fills)?;
        command_buffer.commit().map_err(error)?;
        command_buffer.wait_until_completed().map_err(error)?;
        let run = (command_buffer.gpu_end_time()).saturating_sub(command_buffer.gpu_start_time());
        if fills == 1 {
            fill_run = fill_run.min(run.max(1));
        }
    }
    let fills = LONG_RUN.div_ceil(fill_run).clamp(1, MOST_FILLS);
    let unrelated = two_queue_part(device, &long, &small, fills, false)?;
    let signalled = two_queue_part(device, &long, &small, fills, true)?;
    drop((long, block, small, small_block));
    Ok(two_queues_report(fills, &unrelated, &signalled))
}

/// The keys of a part's gaps ([`Gaps`]): for those without a B, then those with one, their 50th
/// and 90th percentiles, times, and their count, a metric; then the count of those whose times
/// cross, a metric.
type GapKeys = ([[&'static str; 3]; 2], &'static str);

/// The unrelated part's gap keys, and the signalled part's.
const GAPS: GapKeys = (
    [
        ["a_gap_no_b_p50", "a_gap_no_b_p90", "a_gap_no_b_count"],
        ["a_gap_with_b_p50", "a_gap_with_b_p90", "a_gap_with_b_count"],
    ],
    "a_gap_crossed_count",
);
const WAIT_GAPS: GapKeys = (
    [
        [
            "wait_a_gap_no_b_p50",
            "wait_a_gap_no_b_p90",
            "wait_a_gap_no_b_count",
        ],
        [
            "wait_a_gap_with_b_p50",
            "wait_a_gap_with_b_p90",
            "wait_a_gap_with_b_count",
        ],
    ],
    "wait_a_gap_crossed_count",
);

/// The two-queue row's report of its two parts, `unrelated` and `signalled`, A's command buffers
/// `fills` fills each.
pub(crate) fn two_queues_report(fills: u64, unrelated: &Part, signalled: &Part) -> OwnReport {
    let at = |values: &[f64], p| crate::run::percentile(values, p).unwrap_or(0.0);
    let mut times = vec![
        ("b_p50", at(&unrelated.b, 50)),
        ("b_p90", at(&unrelated.b, 90)),
        ("b_max", at(&unrelated.b, 100)),
        ("a_run", at(&unrelated.a_run, 50)),
    ];
    let mut metrics = Vec::new();
    gap_records(&unrelated.a_gap, GAPS, &mut times, &mut metrics);
    times.extend([
        ("a_per_cb", unrelated.a_per_cb),
        ("wait_p50", at(&signalled.after, 50)),
        ("wait_p90", at(&signalled.after, 90)),
    ]);
    gap_records(&signalled.a_gap, WAIT_GAPS, &mut times, &mut metrics);
    times.push(("wait_a_per_cb", signalled.a_per_cb));
    let ms = |us: f64| us / 1000.0;
    let lines = vec![
        format!(
            "B every {FRAME:?} beside A's backlog of {BACKLOG}, {fills} fills each, {:.1} ms \
             on the GPU at p50: B committed to completed p50 {:.1} ms, p90 {:.1} ms, max \
             {:.1} ms; A's GPU idle between two of its: {}; its GPU time a command buffer \
             {:.1} us; {} held for room",
            ms(at(&unrelated.a_run, 50)),
            ms(at(&unrelated.b, 50)),
            ms(at(&unrelated.b, 90)),
            ms(at(&unrelated.b, 100)),
            gaps_shown(&unrelated.a_gap),
            unrelated.a_per_cb,
            unrelated.held,
        ),
        format!(
            "each of A's signalling at its tail, a waiter on B committed right after it: B's \
             GPU start after the signaller's GPU end p50 {:.1} us, p90 {:.1} us; A's GPU idle \
             between two of its: {}; its GPU time a command buffer {:.1} us; B committed to \
             completed p50 {:.1} ms; {} held for room",
            at(&signalled.after, 50),
            at(&signalled.after, 90),
            gaps_shown(&signalled.a_gap),
            signalled.a_per_cb,
            ms(at(&signalled.b, 50)),
            signalled.held,
        ),
    ];
    OwnReport {
        lines,
        times,
        metrics,
        gauges: Vec::new(),
    }
}

/// `gaps`' records under `keys` ([`GapKeys`]) into `times` and `metrics`: for those without a B,
/// then those with one, the 50th and 90th percentiles where there is a gap of the kind, and the
/// count; then the count of those whose times cross.
fn gap_records(
    gaps: &Gaps,
    (keys, crossed): GapKeys,
    times: &mut Vec<(&'static str, f64)>,
    metrics: &mut Vec<(&'static str, u64)>,
) {
    for (values, [p50, p90, count]) in [&gaps.no_b, &gaps.with_b].into_iter().zip(keys) {
        let at = |p| crate::run::percentile(values, p);
        if let (Some(at50), Some(at90)) = (at(50), at(90)) {
            times.extend([(p50, at50), (p90, at90)]);
        }
        metrics.push((count, values.len() as u64));
    }
    metrics.push((crossed, gaps.crossed));
}

/// `gaps` on the row's line: each kind's count, and its 50th and 90th percentiles where it has a
/// gap; then the count of those whose times cross.
fn gaps_shown(gaps: &Gaps) -> String {
    let kind = |values: &[f64], what: &str| {
        let at = |p| crate::run::percentile(values, p);
        match (at(50), at(90)) {
            (Some(at50), Some(at90)) => {
                format!(
                    "{} {what}, p50 {at50:.1} us, p90 {at90:.1} us",
                    values.len()
                )
            }
            _ => format!("0 {what}"),
        }
    };
    format!(
        "{}; {}; {} crossed, the next start placed before the last end",
        kind(gaps.no_b.as_slice(), "gaps with no run of B's in them"),
        kind(gaps.with_b.as_slice(), "with one"),
        gaps.crossed
    )
}

/// What a part of the two-queue row measured, in microseconds: each of B's command buffers'
/// commit to completed, each GPU start of B's after the GPU end of the signaller it waited for,
/// each of A's GPU runs and A's gaps ([`a_gaps`]); and the command buffers held for room during
/// it.
pub(crate) struct Part {
    pub(crate) b: Vec<f64>,
    pub(crate) after: Vec<f64>,
    pub(crate) a_run: Vec<f64>,
    pub(crate) a_gap: Gaps,
    pub(crate) a_per_cb: f64,
    pub(crate) held: u64,
}

/// A's gaps in a part of the two-queue row ([`a_gaps`]), in microseconds: those with no run of
/// B's command buffers in them, and those with one; and how many crossed, timed in neither.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Gaps {
    pub(crate) no_b: Vec<f64>,
    pub(crate) with_b: Vec<f64>,
    pub(crate) crossed: u64,
}

/// A's gaps, from `a`, A's command buffers' GPU runs in commit order, and `b`, B's, each its
/// `GPUStartTime` and `GPUEndTime` in nanoseconds of the runtime's host clock: the GPU idle from
/// the end of each of A's to the start of the next, less the time B's runs cover within it, each
/// moment once, in microseconds. A gap holds a B where the recorded times put one of B's runs in
/// it, at least in part: the run started before the gap's end and ended after its start.
/// Submission order decides nothing: a B committed between two of A's whose run the GPU placed
/// elsewhere leaves the gap without one. A gap whose times cross, the next start placed before the
/// last end, is only counted ([`Gaps::crossed`]): the runtime places a command buffer's GPU times
/// by its pairing of the GPU's clock with the host's as it stands when the command buffer
/// completes, and a pairing moved earlier or read again between two placements can put the later
/// start before the earlier end ("Known gaps" in docs/runtime/QUEUES.md), so such a gap has no
/// time.
pub(crate) fn a_gaps(a: &[(u64, u64)], b: &[(u64, u64)]) -> Gaps {
    let mut gaps = Gaps::default();
    for pair in a.windows(2) {
        let (from, to) = (pair[0].1, pair[1].0);
        if to < from {
            gaps.crossed += 1;
            continue;
        }
        let mut in_gap: Vec<(u64, u64)> = (b.iter())
            .filter(|&&(start, end)| start < to && end > from)
            .map(|&(start, end)| (start.max(from), end.min(to)))
            .collect();
        in_gap.sort_unstable();
        let (mut within, mut reached) = (0, from);
        for &(start, end) in &in_gap {
            let start = start.max(reached);
            if start < end {
                within += end - start;
                reached = end;
            }
        }
        let idle = (to - from - within) as f64 / 1000.0;
        match in_gap.is_empty() {
            false => gaps.with_b.push(idle),
            true => gaps.no_b.push(idle),
        }
    }
    gaps
}

/// One part of the two-queue row: queue A keeps [`BACKLOG`] command buffers of `fills` fills of
/// `long` uncompleted, from a thread of its own. Without `signal`, once it has, queue B commits
/// [`FRAMES`] command buffers, one each [`FRAME`], each one fill of `small`. With it, each of
/// A's signals a shared event with its count after its fills, and A's thread commits on B right
/// after it a command buffer that waits for that count, then fills `small` once, for as long.
/// Every command buffer is to complete, and each of B's after the signaller it waited for.
fn two_queue_part(
    device: &rt::Device,
    long: &rt::Buffer,
    small: &rt::Buffer,
    fills: u64,
    signal: bool,
) -> Result<Part> {
    let event = device.new_shared_event().map_err(error)?;
    let a = device.new_command_queue(BACKLOG).map_err(error)?;
    let b = device.new_command_queue(B_COUNT).map_err(error)?;
    let held = || device.counters().metrics().held_for_room;
    let before = held();
    let committed = Mutex::new(Vec::new());
    let lock = || committed.lock().unwrap_or_else(PoisonError::into_inner);
    let frames = Mutex::new(Vec::new());
    let done: Arc<Mutex<Vec<(usize, Instant)>>> = Arc::default();
    let stop = AtomicBool::new(false);
    // B's command buffer, waiting first for `value` where it is above 0, committed now, its
    // completion timed by its completed handler.
    let commit_b = |value: u64| {
        let fail = |error: rt::Error| error.to_string();
        let command_buffer = b.command_buffer().map_err(fail)?;
        if value > 0 {
            (command_buffer.encode_wait_for_event(event.as_event(), value)).map_err(fail)?;
        }
        fill(&command_buffer, small, SMALL_LEN, 1).map_err(|error| error.to_string())?;
        let mut frames = frames.lock().unwrap_or_else(PoisonError::into_inner);
        let (done, index) = (Arc::clone(&done), frames.len());
        (command_buffer.add_completed_handler(move |_| {
            let mut done = done.lock().unwrap_or_else(PoisonError::into_inner);
            done.push((index, Instant::now()));
        }))
        .map_err(fail)?;
        let at = Instant::now();
        command_buffer.commit().map_err(fail)?;
        frames.push((command_buffer, value, at));
        Ok::<_, String>(())
    };
    let (ran, made) = thread::scope(|scope| {
        // A commits while it has room for a command buffer, as Metal's `commandBuffer` waits.
        let backlog = scope.spawn(|| {
            let fail = |error: rt::Error| error.to_string();
            while !stop.load(Ordering::Relaxed) {
                let command_buffer = a.command_buffer().map_err(fail)?;
                fill(&command_buffer, long, FILL_LEN, fills).map_err(|error| error.to_string())?;
                let mut committed = lock();
                let value = committed.len() as u64 + 1;
                if signal {
                    (command_buffer.encode_signal_event(event.as_event(), value)).map_err(fail)?;
                }
                command_buffer.commit().map_err(fail)?;
                committed.push(command_buffer);
                drop(committed);
                if signal {
                    commit_b(value)?;
                }
            }
            Ok::<_, String>(())
        });
        let ran = (|| -> Result<()> {
            let since = Instant::now();
            while lock().len() < BACKLOG as usize {
                if since.elapsed() > WAIT || backlog.is_finished() {
                    return Err(format!("A committed {} of {BACKLOG}", lock().len()).into());
                }
                thread::sleep(Duration::from_millis(1));
            }
            let started = Instant::now();
            for frame in 0..FRAMES {
                thread::sleep((started + FRAME * frame).saturating_duration_since(Instant::now()));
                if !signal {
                    commit_b(0)?;
                }
            }
            Ok(())
        })();
        stop.store(true, Ordering::Relaxed);
        let made = (backlog.join()).unwrap_or_else(|_| Err("A's thread panicked".into()));
        (ran, made)
    });
    made?;
    ran?;
    let of_a = committed
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    let frames = frames.into_inner().unwrap_or_else(PoisonError::into_inner);
    let all = (of_a.iter()).chain(frames.iter().map(|(command_buffer, ..)| command_buffer));
    for command_buffer in all {
        command_buffer.wait_until_completed().map_err(error)?;
        let status = command_buffer.status();
        if status != rt::CommandBufferStatus::Completed {
            return Err(format!("a command buffer ended {status:?}").into());
        }
    }
    // Completed handlers run after the completion that ends the waits.
    let started = Instant::now();
    while done.lock().unwrap_or_else(PoisonError::into_inner).len() < frames.len() {
        if started.elapsed() > WAIT {
            return Err(format!("B's completed handlers did not run in {WAIT:?}").into());
        }
        thread::sleep(Duration::from_millis(1));
    }
    let done = done.lock().unwrap_or_else(PoisonError::into_inner);
    let us = |nanos: f64| nanos / 1000.0;
    // The GPU time from `earlier`'s end to `later`'s start, in microseconds.
    let gap = |earlier: &rt::CommandBuffer, later: &rt::CommandBuffer| {
        us(later.gpu_start_time() as f64 - earlier.gpu_end_time() as f64)
    };
    let mut after = Vec::new();
    for (command_buffer, value, _) in frames.iter().filter(|(_, value, _)| *value > 0) {
        let signaller = &of_a[*value as usize - 1];
        if command_buffer.gpu_end_time() < signaller.gpu_end_time() {
            return Err(format!("B's command buffer ended before the signal of {value}").into());
        }
        after.push(gap(signaller, command_buffer));
    }
    // A's GPU time a command buffer, its first start to its last end over their count.
    let a_per_cb = match (of_a.first(), of_a.last()) {
        (Some(first), Some(last)) => {
            us(last.gpu_end_time() as f64 - first.gpu_start_time() as f64) / of_a.len() as f64
        }
        _ => 0.0,
    };
    let run = |command_buffer: &rt::CommandBuffer| {
        (
            command_buffer.gpu_start_time(),
            command_buffer.gpu_end_time(),
        )
    };
    let b_runs: Vec<(u64, u64)> = (frames.iter())
        .map(|(command_buffer, ..)| run(command_buffer))
        .collect();
    Ok(Part {
        a_per_cb,
        b: (done.iter())
            .map(|&(index, at)| us(at.duration_since(frames[index].2).as_nanos() as f64))
            .collect(),
        after,
        a_run: (of_a.iter())
            .map(|command_buffer| {
                us(command_buffer
                    .gpu_end_time()
                    .saturating_sub(command_buffer.gpu_start_time()) as f64)
            })
            .collect(),
        a_gap: a_gaps(&of_a.iter().map(run).collect::<Vec<_>>(), &b_runs),
        held: held() - before,
    })
}

/// Encodes into `command_buffer` `fills` fills of `buffer`'s first `len` bytes.
pub(super) fn fill(
    command_buffer: &rt::CommandBuffer,
    buffer: &rt::Buffer,
    len: u64,
    fills: u64,
) -> Result<()> {
    let mut encoder = command_buffer.blit_command_encoder().map_err(error)?;
    for fill in 0..fills {
        (encoder.fill_buffer(buffer, 0..len, fill as u8)).map_err(error)?;
    }
    encoder.end_encoding();
    Ok(())
}

/// The releases row ([`OwnRow::ReleasesUnderWork`]).
fn releases_under_work(device: &rt::Device) -> Result<OwnReport> {
    let counters = device.counters();
    let class = rt::IndexClass::Texture;
    let range = class.range();
    (device.grant_indices(class, range.start, range.end - range.start)).map_err(error)?;
    let block = (device.take_block(rt::MemoryClass::Private, FILL_LEN)).map_err(error)?;
    let buffer = (device.new_buffer(block.id, 0, FILL_LEN, None)).map_err(error)?;
    let queue = device.new_command_queue(IN_FLIGHT as u32).map_err(error)?;
    let mut descriptor = rt::TextureDescriptor::new(
        rt::TextureType::Type2D,
        rt::PixelFormat::RGBA8Unorm,
        SIDE,
        SIDE,
    );
    descriptor.usage = rt::TextureUsage::SHADER_READ;
    descriptor.storage_mode = rt::StorageMode::Private;
    let mut indices = range;
    let mut index = || indices.next().ok_or("the texture indices ran out");
    // The command buffer at the front, waited for, is to have completed.
    let completed = |command_buffer: rt::CommandBuffer| -> Result<()> {
        command_buffer.wait_until_completed().map_err(error)?;
        match command_buffer.status() {
            rt::CommandBufferStatus::Completed => Ok(()),
            status => Err(format!("a command buffer ended {status:?}").into()),
        }
    };
    let mut in_flight = VecDeque::with_capacity(IN_FLIGHT);
    // The live textures and the texture blocks' bytes one iteration's textures and views add.
    let mut each = None;
    let mut reads = Vec::new();
    for iteration in 1..=ITERATIONS {
        let before = counters.gauges();
        let mut made = Vec::with_capacity(2 * TEXTURES as usize);
        for _ in 0..TEXTURES {
            let texture = (device.new_texture(&descriptor, Some(index()?))).map_err(error)?;
            let format = rt::PixelFormat::RGBA8Unorm;
            let view = texture.new_texture_view(
                format,
                rt::TextureType::Type2D,
                0..1,
                0..1,
                Some(index()?),
            );
            made.push(view.map_err(error)?);
            made.push(texture);
        }
        // Read at the first iteration, before anything is released.
        each.get_or_insert_with(|| {
            let after = counters.gauges();
            (
                after.textures - before.textures,
                after.texture_block_bytes - before.texture_block_bytes,
            )
        });
        let command_buffer = queue.command_buffer().map_err(error)?;
        let mut encoder = command_buffer.blit_command_encoder().map_err(error)?;
        for _ in 0..FILLS {
            (encoder.fill_buffer(&buffer, 0..FILL_LEN, iteration as u8)).map_err(error)?;
        }
        encoder.end_encoding();
        command_buffer.commit().map_err(error)?;
        in_flight.push_back(command_buffer);
        // Released under the work in flight, the command buffer just committed among it.
        drop(made);
        if in_flight.len() == IN_FLIGHT {
            completed(in_flight.pop_front().ok_or("a command buffer in flight")?)?;
        }
        if READ_AFTER.contains(&iteration) {
            // A completed command buffer's releases leave the gauges on the block-maker thread, a
            // turn of its loop after the completion thread wakes it, so the read waits, at most
            // `WAIT`, for that thread to reach the bounds; a gauge still past one then fails.
            let (textures, bytes) = each.ok_or("no iteration ran")?;
            let within = |g: &rt::Gauges| {
                g.releases_waiting <= 2 * textures * HELD_ITERATIONS
                    && g.textures <= textures * HELD_ITERATIONS
                    && g.texture_block_bytes <= bytes * PLACED_ITERATIONS
            };
            let since = Instant::now();
            let mut read = counters.gauges();
            while !within(&read) && since.elapsed() < WAIT {
                thread::sleep(Duration::from_millis(1));
                read = counters.gauges();
            }
            reads.push(read);
        }
    }
    for command_buffer in in_flight {
        completed(command_buffer)?;
    }
    drop((buffer, block));
    let (textures, bytes) = each.ok_or("no iteration ran")?;
    let [first, second] = [&reads[0], &reads[1]];
    // The bounds, held at both reads, in what the first iteration added. A read follows the wait
    // for the command buffer committed `IN_FLIGHT - 1` iterations before. Each texture and view
    // leaves its image or views and its index, released at its drop against the command buffers
    // committed by then: `HELD_ITERATIONS` iterations' worth of releases waiting and of live
    // textures, one for each command buffer in flight and one for the one being made. An image
    // stays longer, in today's structure: the upload that zeroed it rides its iteration's command
    // buffer and holds it until that retires, and its release is then queued against every
    // command buffer committed so far, the `IN_FLIGHT - 1` after its own. So an iteration's views
    // stay `IN_FLIGHT` iterations and its images `PLACED_ITERATIONS`, here 3 and 5, and the texture
    // blocks' bytes, the images' places, are allowed `PLACED_ITERATIONS` iterations' worth. A
    // runtime that frees an image sooner only lowers the reads.
    let gauges = [
        (
            "releases_waiting",
            first.releases_waiting,
            second.releases_waiting,
            2 * textures * HELD_ITERATIONS,
        ),
        (
            "textures",
            first.textures,
            second.textures,
            textures * HELD_ITERATIONS,
        ),
        (
            "texture_block_bytes",
            first.texture_block_bytes,
            second.texture_block_bytes,
            bytes * PLACED_ITERATIONS,
        ),
    ];
    let shown = (gauges.iter())
        .map(|(gauge, first, second, bound)| {
            format!("{gauge} {first} -> {second} (at most {bound})")
        })
        .collect::<Vec<_>>()
        .join(", ");
    let [at, then] = READ_AFTER;
    let line = format!(
        "{shown} from iteration {at} to {then}, {IN_FLIGHT} command buffers writing 1 GiB each in flight"
    );
    let over: Vec<&str> = (gauges.iter())
        .filter(|(_, first, second, bound)| first.max(second) > bound)
        .map(|(gauge, ..)| *gauge)
        .collect();
    if !over.is_empty() {
        return Err(format!(
            "{} passed its bound under the work: {line}",
            over.join(", ")
        )
        .into());
    }
    Ok(OwnReport {
        lines: vec![line],
        times: Vec::new(),
        metrics: Vec::new(),
        gauges: Vec::new(),
    })
}

/// The idle row without commits (the module's docs): four Shared unit blocks, each taken in a
/// unit made ahead of need ([`made_ahead`]), given back at once after the last take once the unit
/// after it is made, with no event after it. The idle bytes but each class's reserve, read every
/// millisecond, are to fall first, as the quiet second's frees begin, within [`ON_TIME`] past
/// [`QUIET`] after the last take and not before it, and then to come to none, every free ended
/// ([`quiet_frees_ended`]) and the quiet second's; each class's reserve, one unit, is to stay, as
/// the small block held keeps it: the Private class's is its first allocation, made in the
/// device's making. So the quiet second frees four allocations, the units given back. The row's
/// line names the takes that landed in a unit made ahead and those that allocated
/// (`Metrics::shared_take_allocations`), and each class's allocation bytes from the give-back to
/// the end, which say what each class freed.
fn idle_frees(device: &rt::Device) -> Result<OwnReport> {
    let shared = rt::MemoryClass::Shared;
    let counters = device.counters();
    let started = counters.metrics();
    let small = device.take_block(shared, 1).map_err(error)?;
    let mut blocks = Vec::new();
    for _ in 0..4 {
        made_ahead(&counters, shared)?;
        blocks.push(
            device
                .take_block(shared, shared.block_len())
                .map_err(error)?,
        );
    }
    let last = Instant::now();
    // The unit made after the last take is the reserve, made after every unit given back.
    made_ahead(&counters, shared)?;
    let before = counters.metrics();
    let (takes, took) = (
        started.shared_take_allocations,
        before.shared_take_allocations,
    );
    let (ahead, allocated) = (
        took.takes_ahead - takes.takes_ahead,
        took.count - takes.count,
    );
    // A block is given back by its release alone: a dropped one would be given back too.
    for block in blocks {
        device.release_block(block).map_err(error)?;
    }
    // Read before the quiet second, with nothing made or freed: every unit is made, and nothing
    // is due before it.
    let given = counters.gauges();
    let (mut was, mut first) = (idle_but_reserve(&given), None);
    // Each class's allocation bytes from `given` to `gauges`.
    let allocations = |gauges: &rt::Gauges| {
        format!(
            "Private allocations {} -> {} bytes, Shared {} -> {} bytes",
            given.private_allocation_bytes,
            gauges.private_allocation_bytes,
            given.shared_allocation_bytes,
            gauges.shared_allocation_bytes
        )
    };
    let (gauges, after) = loop {
        let gauges = counters.gauges();
        let now = idle_but_reserve(&gauges);
        if first.is_none() && now < was {
            first = Some(last.elapsed());
        }
        was = now;
        let metrics = counters.metrics();
        if quiet_frees_ended(&given, &gauges, &before, &metrics) {
            break (gauges, metrics);
        }
        if last.elapsed() > QUIET + WAIT {
            let freed = metrics.allocations_freed - before.allocations_freed;
            return Err(format!(
                "{now} idle bytes {:?} after the last take, {freed} freed; {}",
                last.elapsed(),
                allocations(&gauges)
            )
            .into());
        }
        thread::sleep(Duration::from_millis(1));
    };
    let kept = counters.gauges();
    let reserves = [kept.shared_reserve_bytes, kept.private_reserve_bytes];
    device.release_block(small).map_err(error)?;
    let frees = after.allocations_freed - before.allocations_freed;
    let [passed_over, quiet, short, spilled, over_bound] = by_cause(&before, &after);
    let first = first.ok_or("the idle bytes came to none with no fall read")?;
    let line = format!(
        "{frees} frees with no commits, the first begun {:.1} ms after the last take; passed \
         over {passed_over}, quiet {quiet}, short of memory {short}, spilled {spilled}, over the \
         long bound {over_bound}; the reserves kept {reserves:?} bytes, Shared and \
         Private; takes in a unit made \
         ahead {ahead}, takes that allocated {allocated}; {}",
        first.as_secs_f64() * 1e3,
        allocations(&gauges)
    );
    if first + EARLY < QUIET || first > QUIET + ON_TIME {
        return Err(format!(
            "the first free began outside {ON_TIME:?} past the quiet second: {line}"
        )
        .into());
    }
    if quiet != frees {
        return Err(format!("not every free was the quiet second's: {line}").into());
    }
    if reserves[0] != shared.block_len() || reserves[1] < shared.block_len() {
        return Err(format!("a class's reserve not kept with a block held: {line}").into());
    }
    Ok(OwnReport {
        lines: vec![line],
        times: Vec::new(),
        metrics: idle_counts(frees, passed_over, quiet),
        gauges: Vec::new(),
    })
}

/// The idle bytes the quiet second frees in the idle row without commits: all but each class's
/// reserve, which the small block held keeps.
fn idle_but_reserve(gauges: &rt::Gauges) -> u64 {
    (gauges.shared_idle_bytes).saturating_sub(gauges.shared_reserve_bytes)
        + (gauges.private_idle_bytes).saturating_sub(gauges.private_reserve_bytes)
}

/// Whether the idle row without commits has every free of the quiet second behind it, by `gauges`
/// and then `metrics`, read in that order, from `given`, the gauges read once its blocks were
/// given back, and `before`, the metrics read before that: its idle bytes but each class's reserve
/// none ([`idle_but_reserve`]), so every free has begun, and every free ended. A free leaves its
/// class's idle bytes as it begins, is counted by cause, leaves its allocation bytes
/// (`Gauges::shared_allocation_bytes`, `Gauges::private_allocation_bytes`) as its `vkFreeMemory`
/// returns, and is counted freed (`Metrics::allocations_freed`) last. So each class's allocation
/// bytes are to be its idle bytes and those of its allocations that hold a block, as `given` read
/// them: the Shared unit the small block holds, and none of the Private class, which holds no
/// block; and the frees those counted by cause.
pub(crate) fn quiet_frees_ended(
    given: &rt::Gauges,
    gauges: &rt::Gauges,
    before: &rt::Metrics,
    metrics: &rt::Metrics,
) -> bool {
    // The bytes of each class's allocations that hold a block, where no free is in flight.
    let held = |gauges: &rt::Gauges| {
        [
            (gauges.private_allocation_bytes).checked_sub(gauges.private_idle_bytes),
            (gauges.shared_allocation_bytes).checked_sub(gauges.shared_idle_bytes),
        ]
    };
    let freed = metrics.allocations_freed - before.allocations_freed;
    idle_but_reserve(gauges) == 0
        && held(gauges) == held(given)
        && freed == by_cause(before, metrics).iter().sum::<u64>()
}

/// The idle row with commits (the module's docs): three Shared unit blocks, each taken in a unit
/// made ahead of need, while a command buffer is committed every [`COMMIT_EVERY`], the first
/// given back [`FIRST_AFTER`] in and each other once one more free ended. The Shared idle bytes,
/// read after each commit, rise as a block's allocation goes idle and fall as a free begins. The
/// class keeps the unit given back last, so the frees are, in this order, that of the unit made
/// ahead that no block was taken in, idle before the first commit, that of the first block's and
/// that of the second's; each is to begin [`IDLE_EVENTS`] commits after its own allocation went
/// idle, less one for where a rise lies between two reads, to at most [`LATE_COMMITS`] more, and
/// to be passed over.
fn idle_frees_under_commits(device: &rt::Device) -> Result<OwnReport> {
    let shared = rt::MemoryClass::Shared;
    let counters = device.counters();
    let small = device.take_block(shared, 1).map_err(error)?;
    let mut blocks = VecDeque::new();
    for _ in 0..BLOCKS {
        made_ahead(&counters, shared)?;
        blocks.push_back(
            device
                .take_block(shared, shared.block_len())
                .map_err(error)?,
        );
    }
    made_ahead(&counters, shared)?;
    let queue = device.new_command_queue(1).map_err(error)?;
    let before = counters.metrics();
    let freed = || counters.metrics().allocations_freed - before.allocations_freed;
    let idle = || counters.gauges().shared_idle_bytes;
    let started = Instant::now();
    // The commits when each allocation was read idle, the unit no block was taken in first, and
    // when each free was read begun.
    let (mut idle_from, mut begun): (Vec<u64>, Vec<u64>) = (vec![0], Vec::new());
    let (mut committed, mut was) = (0u64, idle());
    while freed() < BLOCKS as u64 {
        if started.elapsed() > COMMITS_WAIT {
            return Err(format!(
                "{} of {BLOCKS} idle allocations freed in {COMMITS_WAIT:?}",
                freed()
            )
            .into());
        }
        let next = match BLOCKS - blocks.len() {
            0 => started.elapsed() >= FIRST_AFTER,
            given => freed() == given as u64,
        };
        if let Some(block) = next.then(|| blocks.pop_front()).flatten() {
            device.release_block(block).map_err(error)?;
        }
        queue
            .command_buffer()
            .and_then(|command_buffer| command_buffer.commit())
            .map_err(error)?;
        committed += 1;
        thread::sleep(COMMIT_EVERY);
        let now = idle();
        match now.cmp(&was) {
            cmp::Ordering::Greater => idle_from.push(committed),
            cmp::Ordering::Less => begun.push(committed),
            cmp::Ordering::Equal => {}
        }
        was = now;
    }
    let after = counters.metrics();
    device.release_block(small).map_err(error)?;
    let frees = after.allocations_freed - before.allocations_freed;
    let [passed_over, quiet, short, spilled, over_bound] = by_cause(&before, &after);
    let waits: Vec<u64> = (begun.iter().zip(&idle_from))
        .map(|(begun, idle)| begun - idle)
        .collect();
    let line = format!(
        "{frees} frees while {committed} command buffers were committed, each begun {waits:?} \
         commits after its allocation went idle; passed over {passed_over}, quiet {quiet}, short \
         of memory {short}, spilled {spilled}, over the long bound {over_bound}"
    );
    let bounds = IDLE_EVENTS - 1..=IDLE_EVENTS + LATE_COMMITS;
    if waits.len() != BLOCKS || !waits.iter().all(|wait| bounds.contains(wait)) {
        return Err(format!(
            "a free did not begin {bounds:?} commits after its allocation went idle: {line}"
        )
        .into());
    }
    if passed_over != frees {
        return Err(format!("not every free was passed over: {line}").into());
    }
    Ok(OwnReport {
        lines: vec![line],
        times: Vec::new(),
        metrics: idle_counts(frees, passed_over, quiet),
        gauges: Vec::new(),
    })
}

/// The slow-reuse row (the module's docs): each frame takes [`SLOW_LENS`]' Private blocks, fills
/// each, makes a Private texture of [`SLOW_SIDE`], commits and waits, releases them all and waits
/// until they are given back; then the first [`SLOW_FRAMES`] wait [`SLOW_FRAME`], and the last
/// [`HELD_FRAMES`] commit a command buffer that waits at an event that the row signals
/// [`HELD_FOR`] later, and wait for it.
fn slow_reuse(device: &rt::Device) -> Result<OwnReport> {
    let private = rt::MemoryClass::Private;
    let counters = device.counters();
    // A take first, an event, so the device is in use, and the class's reserve made after it,
    // so the counts hold the row's frames alone.
    let small = device.take_block(private, 1).map_err(error)?;
    made_ahead(&counters, private)?;
    let queue = device.new_command_queue(1).map_err(error)?;
    let event = device.new_shared_event().map_err(error)?;
    // An index for each frame's texture: a texture shaders may read takes one.
    let class = rt::IndexClass::Texture;
    let first = class.range().start;
    let _grant = (device.grant_indices(class, first, SLOW_FRAMES + HELD_FRAMES)).map_err(error)?;
    let mut descriptor = rt::TextureDescriptor::new(
        rt::TextureType::Type2D,
        rt::PixelFormat::RGBA8Unorm,
        SLOW_SIDE,
        SLOW_SIDE,
    );
    descriptor.storage_mode = rt::StorageMode::Private;
    let (taken, textures) = {
        let gauges = counters.gauges();
        (gauges.private_take_bytes, gauges.textures)
    };
    let before = counters.metrics();
    for frame in 0..SLOW_FRAMES + HELD_FRAMES {
        let command_buffer = queue.command_buffer().map_err(error)?;
        let mut kept = Vec::with_capacity(SLOW_LENS.len());
        for len in SLOW_LENS {
            let block = device.take_block(private, len).map_err(error)?;
            let buffer = (device.new_buffer(block.id, 0, len, None)).map_err(error)?;
            fill(&command_buffer, &buffer, len, 1)?;
            kept.push((buffer, block));
        }
        let texture = (device.new_texture(&descriptor, Some(first + frame))).map_err(error)?;
        command_buffer.commit().map_err(error)?;
        command_buffer.wait_until_completed().map_err(error)?;
        drop(texture);
        for (buffer, block) in kept {
            drop(buffer);
            device.release_block(block).map_err(error)?;
        }
        given_back(&counters, taken, textures)?;
        if frame < SLOW_FRAMES {
            thread::sleep(SLOW_FRAME);
            continue;
        }
        let value = u64::from(frame + 1);
        let held = queue.command_buffer().map_err(error)?;
        (held.encode_wait_for_event(event.as_event(), value)).map_err(error)?;
        held.commit().map_err(error)?;
        thread::sleep(HELD_FOR);
        event.set_signaled_value(value);
        held.wait_until_completed().map_err(error)?;
    }
    let after = counters.metrics();
    device.release_block(small).map_err(error)?;
    let long = |metrics: &rt::Metrics| -> u64 {
        (metrics.private_makes_by_len[1..].iter())
            .map(|bucket| bucket.count)
            .sum()
    };
    let makes = long(&after) - long(&before);
    let frees = after.allocations_freed - before.allocations_freed;
    let remade = after.private_remade_after_frees - before.private_remade_after_frees;
    let line = format!(
        "{makes} long Private allocations made, {frees} idle allocations freed and {remade} \
         Private allocations made again within a second of a free, over {SLOW_FRAMES} frames \
         {SLOW_FRAME:?} apart and {HELD_FRAMES} with a command buffer in flight for {HELD_FOR:?}"
    );
    Ok(OwnReport {
        lines: vec![line],
        times: Vec::new(),
        metrics: vec![("makes", makes), ("frees", frees), ("remade", remade)],
        gauges: Vec::new(),
    })
}

/// Waits, at most [`WAIT`], until the slow-reuse row's frame is given back: its blocks
/// (`Gauges::private_take_bytes` back at `taken`), its texture freed (`Gauges::textures` back at
/// `textures`) and the texture's block given back (`Gauges::texture_block_held_bytes` at 0).
fn given_back(counters: &rt::Counters, taken: u64, textures: u64) -> Result<()> {
    let since = Instant::now();
    loop {
        let gauges = counters.gauges();
        let now = (
            gauges.private_take_bytes,
            gauges.textures,
            gauges.texture_block_held_bytes,
        );
        if now == (taken, textures, 0) {
            return Ok(());
        }
        if since.elapsed() > WAIT {
            return Err(format!(
                "a frame not given back in {WAIT:?}: Private blocks taken, textures and texture \
                 blocks held {now:?}, against ({taken}, {textures}, 0)"
            )
            .into());
        }
        thread::sleep(Duration::from_millis(1));
    }
}

/// The idle frees from `before` to `after` by cause (`Metrics::idle_frees_by_cause`): passed
/// over, quiet, short of memory, spilled and over the long bound.
fn by_cause(before: &rt::Metrics, after: &rt::Metrics) -> [u64; 5] {
    let (before, after) = (before.idle_frees_by_cause, after.idle_frees_by_cause);
    [
        after.passed_over - before.passed_over,
        after.quiet - before.quiet,
        after.short_of_memory - before.short_of_memory,
        after.spilled - before.spilled,
        after.over_bound - before.over_bound,
    ]
}

/// The return row (the module's docs): the textures and blocks of the runtime's own test of the
/// same return, made through the API, its count of Private bytes read once the class holds its
/// reserve again, all released, then the device's Private memory read every millisecond, at most
/// [`PATIENCE`], until it holds no Private allocation, the reserve included, and no texture
/// block: the quiet second's frees.
fn returns_to_fixed(device: &rt::Device) -> Result<OwnReport> {
    let private = rt::MemoryClass::Private;
    let unit = private.block_len();
    let counters = device.counters();
    let class = rt::IndexClass::Texture;
    let first = class.range().start;
    let _grant = (device.grant_indices(class, first, RETURN_TEXTURES)).map_err(error)?;
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut textures = Vec::with_capacity(RETURN_TEXTURES as usize);
    for index in 0..RETURN_TEXTURES {
        // Sides of 64 to 2,048 texels, and every fortieth longer than a block.
        let (width, height) = match index % 40 {
            0 => (4096, 1025 + (next() % 1024) as u32),
            _ => (64 << (next() % 6), 64 << (next() % 6)),
        };
        let descriptor = rt::TextureDescriptor::new(
            rt::TextureType::Type2D,
            rt::PixelFormat::RGBA8Unorm,
            width,
            height,
        );
        textures.push((device.new_texture(&descriptor, Some(first + index))).map_err(error)?);
    }
    let mut blocks = Vec::with_capacity(RETURN_BLOCKS as usize + 1);
    for _ in 0..RETURN_BLOCKS {
        let len = (64 << 10) << (next() % 7);
        blocks.push((device.take_block(private, len)).map_err(error)?);
    }
    blocks.push((device.take_block(private, unit + 1)).map_err(error)?);
    // Read once the block-maker thread made the class's reserve after the takes, so the count
    // holds it whether the thread had made it by the last take's return or not.
    made_ahead(&counters, private)?;
    let most = counters.gauges().private_allocation_bytes;
    drop(textures);
    for block in blocks {
        device.release_block(block).map_err(error)?;
    }
    let released = Instant::now();
    // The allocations, the idle ones, the reserve, and the texture blocks held: none once quiet.
    let fixed = [0; 4];
    let read = || {
        let gauges = counters.gauges();
        [
            gauges.private_allocation_bytes,
            gauges.private_idle_bytes,
            gauges.private_reserve_bytes,
            gauges.texture_block_held_bytes,
        ]
    };
    let mut now = read();
    while now != fixed && released.elapsed() < PATIENCE {
        thread::sleep(Duration::from_millis(1));
        now = read();
    }
    let took = released.elapsed();
    let [allocations, idle, reserve, held] = now;
    let line = format!(
        "{most} bytes of Private allocations at the most, the reserve made after the takes among \
         them; {took:?} after the release: \
         allocations {allocations}, idle {idle}, reserve {reserve}, texture blocks held {held} bytes"
    );
    if now != fixed {
        return Err(format!("not back to no Private memory in {PATIENCE:?}: {line}").into());
    }
    Ok(OwnReport {
        lines: vec![line],
        times: vec![("took", took.as_secs_f64() * 1e6)],
        metrics: vec![("most_bytes", most)],
        gauges: Vec::new(),
    })
}

/// Waits, at most [`WAIT`], until `class` holds a wholly free unit made ahead of need
/// ([`holds_unit_ahead`]): the block-maker thread makes one while the class holds none, and makes
/// none while it holds one. Each caller waits where the class holds no other idle allocation.
fn made_ahead(counters: &rt::Counters, class: rt::MemoryClass) -> Result<()> {
    let since = Instant::now();
    while !holds_unit_ahead(&counters.gauges(), class) {
        if since.elapsed() > WAIT {
            return Err(format!("no {class:?} unit made ahead in {WAIT:?}").into());
        }
        thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

/// Whether `class` holds a wholly free unit made ahead of need by `gauges`, where it holds no
/// other idle allocation ([`made_ahead`]): its idle bytes (`Gauges::shared_idle_bytes`,
/// `Gauges::private_idle_bytes`) hold a unit. A take and the block-maker thread's make set them
/// under the pool's lock as each lands. Its reserve's bytes (`Gauges::shared_reserve_bytes`,
/// `Gauges::private_reserve_bytes`) do not say it: the thread sets them only as its next pass
/// begins, so a take that fills the reserve leaves them reading it until then, and a wait on them
/// ends at once, before the next unit is made.
pub(crate) fn holds_unit_ahead(gauges: &rt::Gauges, class: rt::MemoryClass) -> bool {
    let idle = match class {
        rt::MemoryClass::Shared => gauges.shared_idle_bytes,
        rt::MemoryClass::Private => gauges.private_idle_bytes,
    };
    idle >= class.block_len()
}

/// An idle row's counts: its `frees`, then those passed over and those of the quiet second, by
/// their names in [`CAUSE_COUNTS`].
pub(crate) fn idle_counts(frees: u64, passed_over: u64, quiet: u64) -> Vec<(&'static str, u64)> {
    let causes = CAUSE_COUNTS.iter().copied().zip([passed_over, quiet]);
    std::iter::once(("frees", frees)).chain(causes).collect()
}

/// The export row (the module's docs).
fn export_submit_cost(device: &rt::Device) -> Result<OwnReport> {
    let handles = [
        rt::ExportHandle::OpaqueFd,
        rt::ExportHandle::DmaBuf,
        rt::ExportHandle::OpaqueWin32,
    ];
    let mut chosen = None;
    for handle in handles {
        match device.new_exported_block(handle, EXPORT_LEN) {
            Ok(export) => {
                chosen = Some((handle, export));
                break;
            }
            Err(rt::Error::Limit(_)) => {}
            Err(why) => return Err(error(why)),
        }
    }
    let Some((handle, export)) = chosen else {
        return Ok(OwnReport {
            lines: vec!["exports no handle: nothing timed".to_owned()],
            times: Vec::new(),
            metrics: Vec::new(),
            gauges: Vec::new(),
        });
    };
    drop(export);
    exports_freed(device)?;
    let raw = device.raw();
    let ash = raw.device;
    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(raw.queue_family_index);
    // SAFETY: the family is the device's.
    let pool = unsafe { ash.create_command_pool(&pool_info, None) }?;
    let allocate = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: the pool is live; the command buffer is new, and records one barrier.
    let command = unsafe {
        let command = ash.allocate_command_buffers(&allocate)?[0];
        ash.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
        let dependency = vk::DependencyInfo::default().memory_barriers(&barrier);
        ash.cmd_pipeline_barrier2(command, &dependency);
        ash.end_command_buffer(command)?;
        command
    };
    // SAFETY: the device is live.
    let fence = unsafe { ash.create_fence(&vk::FenceCreateInfo::default(), None) }?;
    // The median nanoseconds of one submit.
    let submits = || -> Result<u64> {
        let mut times = Vec::with_capacity(SUBMITS);
        for _ in 0..SUBMITS {
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
            let start = Instant::now();
            // SAFETY: the command buffer is executable and not pending (the fence waited for its
            // last submission); the queue is held for the call.
            device
                .with_present_queue(|queue| unsafe { ash.queue_submit2(queue, &submit, fence) })?;
            times.push(start.elapsed().as_nanos() as u64);
            // SAFETY: the fence was submitted.
            unsafe {
                ash.wait_for_fences(&[fence], true, u64::MAX)?;
                ash.reset_fences(&[fence])?;
            }
        }
        times.sort_unstable();
        Ok(times[SUBMITS / 2])
    };
    let timed = rounds(device, handle, &submits);
    // SAFETY: nothing is pending: each submission was waited for.
    unsafe {
        ash.destroy_fence(fence, None);
        ash.destroy_command_pool(pool, None);
    }
    let (mut none, mut live) = timed?;
    none.sort_unstable();
    live.sort_unstable();
    let (none, live) = (none[ROUNDS / 2] as f64 / 1e3, live[ROUNDS / 2] as f64 / 1e3);
    Ok(OwnReport {
        lines: vec![format!(
            "{handle:?}: a submit takes {none:.3} us with no export and {live:.3} us with {EXPORTS} live"
        )],
        times: vec![("none", none), ("exports_64", live)],
        metrics: Vec::new(),
        gauges: Vec::new(),
    })
}

/// The export row's [`ROUNDS`] of `submits` (a submission's median nanoseconds) with no export
/// and with [`EXPORTS`] of `handle` live: each kind's medians.
fn rounds(
    device: &rt::Device,
    handle: rt::ExportHandle,
    submits: &dyn Fn() -> Result<u64>,
) -> Result<(Vec<u64>, Vec<u64>)> {
    let (mut none, mut live) = (Vec::new(), Vec::new());
    for _ in 0..ROUNDS {
        none.push(submits()?);
        let exports = (0..EXPORTS)
            .map(|_| device.new_exported_block(handle, EXPORT_LEN))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(error)?;
        live.push(submits()?);
        drop(exports);
        exports_freed(device)?;
    }
    Ok((none, live))
}

/// Waits, at most [`WAIT`], until `device` holds no export.
fn exports_freed(device: &rt::Device) -> Result<()> {
    let started = Instant::now();
    while device.counters().gauges().exports != 0 {
        if started.elapsed() > WAIT {
            return Err(format!("the exports not freed in {WAIT:?}").into());
        }
        thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

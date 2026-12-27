//! The runtime's sparse row ([`OwnRow::SparseCommits`]): one small command buffer at a time, at a
//! display's pace, and when its handlers run. Every other row keeps the device busy or reads it
//! idle; here each command buffer finds the runtime's threads asleep, as those of a desktop at rest
//! under a moving pointer do.
//!
//! [`OwnRow::SparseCommits`]: crate::authored::OwnRow::SparseCommits

use super::error;
use crate::run::{percentile, OwnReport};
use crate::Result;
use metal2vulkan_runtime as rt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

/// The bytes each command buffer fills.
const LEN: u64 = 4 << 20;

/// The paces, each with its times' names, and the command buffers at each.
const PACES: [(Duration, [&str; 4]); 2] = [
    (
        Duration::from_micros(16_667),
        [
            "at_60_scheduled_p50",
            "at_60_scheduled_p90",
            "at_60_done_p50",
            "at_60_done_p90",
        ],
    ),
    (
        Duration::from_micros(8_333),
        [
            "at_120_scheduled_p50",
            "at_120_scheduled_p90",
            "at_120_done_p50",
            "at_120_done_p90",
        ],
    ),
];
const PACED: usize = 300;

/// How long a completed handler stays, whether it is of another queue than the command buffer
/// committed while it does, and that one's times' names; and how often each is tried.
const STAYS: [(u64, bool, [&str; 2]); 4] = [
    (4, false, ["own_4_scheduled_p50", "own_4_scheduled_p90"]),
    (12, false, ["own_12_scheduled_p50", "own_12_scheduled_p90"]),
    (4, true, ["other_4_scheduled_p50", "other_4_scheduled_p90"]),
    (
        12,
        true,
        ["other_12_scheduled_p50", "other_12_scheduled_p90"],
    ),
];
const STAYED: usize = 60;

/// How long after the staying handler began the next command buffer is committed.
const INTO: Duration = Duration::from_millis(1);

/// The longest the row waits for a handler.
const WAIT: Duration = Duration::from_secs(10);

/// One command buffer's host times: just before its commit, in its scheduled handler, and in its
/// completed one, which reads its GPU end too.
#[derive(Default)]
struct Times {
    commit: AtomicU64,
    scheduled: AtomicU64,
    completed: AtomicU64,
    gpu_end: AtomicU64,
}

impl Times {
    fn scheduled(&self) -> f64 {
        self.since(&self.commit, &self.scheduled)
    }

    fn done(&self) -> f64 {
        self.since(&self.gpu_end, &self.completed)
    }

    fn since(&self, from: &AtomicU64, to: &AtomicU64) -> f64 {
        let at = |time: &AtomicU64| time.load(Ordering::Acquire);
        at(to).saturating_sub(at(from)) as f64 / 1000.0
    }
}

/// What a command buffer's completed handler does once it took its times.
type Then = Box<dyn FnOnce() + Send>;

/// Commits one command buffer on `queue`: its times, and what tells that its completed handler
/// began.
fn commit(
    queue: &rt::CommandQueue,
    buffer: &rt::Buffer,
    then: Option<Then>,
) -> Result<(Arc<Times>, mpsc::Receiver<()>)> {
    let times = Arc::new(Times::default());
    let (tell, told) = mpsc::channel();
    let command_buffer = queue.command_buffer().map_err(error)?;
    super::own::fill(&command_buffer, buffer, LEN, 1)?;
    let seen = Arc::clone(&times);
    let scheduled = move |_: &rt::CommandBuffer| {
        seen.scheduled.store(rt::host_time(), Ordering::Release);
    };
    (command_buffer.add_scheduled_handler(scheduled)).map_err(error)?;
    let seen = Arc::clone(&times);
    let completed = move |command_buffer: &rt::CommandBuffer| {
        seen.completed.store(rt::host_time(), Ordering::Release);
        (seen.gpu_end).store(command_buffer.gpu_end_time(), Ordering::Release);
        // The row stopped listening where it failed.
        let _ = tell.send(());
        if let Some(then) = then {
            then();
        }
    };
    (command_buffer.add_completed_handler(completed)).map_err(error)?;
    times.commit.store(rt::host_time(), Ordering::Release);
    command_buffer.commit().map_err(error)?;
    Ok((times, told))
}

/// Waits for a completed handler to begin.
fn began(told: &mpsc::Receiver<()>) -> Result<()> {
    (told.recv_timeout(WAIT))
        .map_err(|_| format!("a command buffer's completed handler not run in {WAIT:?}").into())
}

/// The row.
pub(super) fn sparse_commits(device: &rt::Device) -> Result<OwnReport> {
    let block = (device.take_block(rt::MemoryClass::Private, LEN)).map_err(error)?;
    let buffer = (device.new_buffer(block.id, 0, LEN, None)).map_err(error)?;
    let queue = device.new_command_queue(8).map_err(error)?;
    let other = device.new_command_queue(8).map_err(error)?;
    let mut report = OwnReport {
        lines: Vec::new(),
        times: Vec::new(),
        metrics: Vec::new(),
        gauges: Vec::new(),
    };
    let at = |values: &[f64], p| percentile(values, p).unwrap_or(0.0);
    for (pace, [scheduled_p50, scheduled_p90, done_p50, done_p90]) in PACES {
        let mut due = Instant::now();
        let mut paced = Vec::with_capacity(PACED);
        for _ in 0..PACED {
            due += pace;
            thread::sleep(due.saturating_duration_since(Instant::now()));
            let (times, told) = commit(&queue, &buffer, None)?;
            began(&told)?;
            paced.push(times);
        }
        let scheduled: Vec<f64> = paced.iter().map(|times| times.scheduled()).collect();
        let done: Vec<f64> = paced.iter().map(|times| times.done()).collect();
        report.lines.push(format!(
            "one every {pace:?}: committed to scheduled handler p50 {:.0} us, p90 {:.0} us, max \
             {:.0} us; GPU end to completed handler p50 {:.0} us, p90 {:.0} us, max {:.0} us",
            at(&scheduled, 50),
            at(&scheduled, 90),
            at(&scheduled, 100),
            at(&done, 50),
            at(&done, 90),
            at(&done, 100),
        ));
        report.times.extend([
            (scheduled_p50, at(&scheduled, 50)),
            (scheduled_p90, at(&scheduled, 90)),
            (done_p50, at(&done, 50)),
            (done_p90, at(&done, 90)),
        ]);
    }
    for (stay, on_other, [p50, p90]) in STAYS {
        let stays = Duration::from_millis(stay);
        let mut scheduled = Vec::with_capacity(STAYED);
        for _ in 0..STAYED {
            let (left, returned) = mpsc::channel();
            let then: Then = Box::new(move || {
                thread::sleep(stays);
                // The row stopped listening where it failed.
                let _ = left.send(());
            });
            let staying = if on_other { &other } else { &queue };
            let (_, told) = commit(staying, &buffer, Some(then))?;
            began(&told)?;
            thread::sleep(INTO);
            let (times, told) = commit(&queue, &buffer, None)?;
            began(&told)?;
            began(&returned)?;
            scheduled.push(times.scheduled());
        }
        report.lines.push(format!(
            "committed {INTO:?} into a completed handler of {} that stays {stays:?}: to its \
             scheduled handler p50 {:.0} us, p90 {:.0} us, max {:.0} us",
            if on_other {
                "another queue's"
            } else {
                "its queue's"
            },
            at(&scheduled, 50),
            at(&scheduled, 90),
            at(&scheduled, 100),
        ));
        (report.times).extend([(p50, at(&scheduled, 50)), (p90, at(&scheduled, 90))]);
    }
    Ok(report)
}

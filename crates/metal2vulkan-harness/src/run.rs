//! A plan on a device: its objects made, its first run checked, the runs after it timed.

use crate::authored::{
    Makes, OwnRow, FIRST_THREADGROUP, STATE_CREATIONS, WARM_FRAGMENT, WARM_KERNEL,
};
use crate::plan::{
    Binding, Blit, BufferPlan, Constant, Grid, Plan, SamplerPlan, Scaled, Source, TexturePlan,
    TextureSource,
};
use crate::{
    clocks, BlitCommandEncoder, Buffer, Code, CommandBuffer, CommandQueue, ComputeCommandEncoder,
    ComputeDevice, Device, Failed, Library, Refused, RenderCommandEncoder, Result, Storage,
    Texture, Waits,
};
use metal2vulkan_devtools::instructions::{this_thread, ProcessInstructions, ThreadInstructions};
use std::collections::HashMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// The whole process's user-space instruction counter, once [`count_instructions`] opened it;
/// None where the kernel refused it (`perf_event_paranoid` above 2, no hardware counters, or not
/// Linux), and then the harness records no instructions.
static INSTRUCTIONS: OnceLock<Option<ProcessInstructions>> = OnceLock::new();

/// Opens the process's instruction counter. The harness calls it before it makes any device, so
/// that the threads a runtime and its driver start count on it.
pub fn count_instructions() {
    INSTRUCTIONS.get_or_init(|| ProcessInstructions::new().ok());
}

/// The process's user-space instructions so far, where its counter is open; an error where the
/// counter refused its count, which would be short (`ProcessInstructions::read`).
fn instructions() -> Result<Option<u64>> {
    match INSTRUCTIONS.get().and_then(Option::as_ref) {
        Some(counter) => Ok(Some(counter.read()?)),
        None => Ok(None),
    }
}

/// The kernel of the authored library that moves bytes for the harness, 16 a thread.
const COPY_FUNCTION: &str = "copy_words";

/// The kernels of the authored library that move texels for the harness, between a buffer of
/// `float4`s and a texture, one a thread, in threadgroups of 16x16: into the texture, and out.
const TEXELS_FUNCTIONS: [&str; 2] = ["texels_in", "texels_out"];

/// The most threadgroups a dispatch of the copy kernel takes in x: the least
/// `maxComputeWorkGroupCount[0]` Vulkan allows.
const COPY_GROUPS: u64 = 65535;

/// How many runs follow the checked first one: untimed ones, then `timed`.
#[derive(Clone, Copy, Debug)]
pub struct Runs {
    /// The fewest untimed runs.
    pub warmup: u32,
    /// Whether the untimed runs go on until the time settles ([`warm_up`]).
    pub settle: bool,
    /// Timed runs.
    pub timed: u32,
}

/// The runs of a settling window.
const WINDOW: usize = 10;

/// The largest difference between the medians of the last two windows, as a share of the larger,
/// at which the time has settled.
const SETTLED: f64 = 0.03;

/// The shortest settling warm-up: an integrated GPU raises its clock over hundreds of
/// milliseconds of load.
const SETTLE_LEAST: Duration = Duration::from_millis(500);

/// The longest settling warm-up; the timed runs start then, settled or not.
const SETTLE_MOST: Duration = Duration::from_secs(5);

/// The fewest timed runs that give a workload a time ([`steady`]).
pub const LEAST_TIMED: usize = 5;

/// A workload's time from its timed runs' `times`: the lowest mean of their consecutive windows
/// of 10 runs, the time 10 runs took over 10, so that a clock that drops partway through the runs
/// does not move it; with fewer than 10 runs, their mean; `None` with fewer than [`LEAST_TIMED`].
/// A mean, not a median: where a runtime reports two runs' completions together, one run's wait
/// takes both runs' time and the next run's none, and a median of such alternating runs is the
/// short one's, while their mean is the time each run took.
pub fn steady(times: &[f64]) -> Option<f64> {
    if times.len() < LEAST_TIMED {
        return None;
    }
    let mean = |window: &[f64]| window.iter().sum::<f64>() / window.len() as f64;
    if times.len() < WINDOW {
        return Some(mean(times));
    }
    (times.as_chunks::<WINDOW>().0.iter())
        .map(|window| mean(window))
        .min_by(f64::total_cmp)
}

/// The median of a row's timed runs' `times`, the run at the 50th percentile, with at least
/// [`LEAST_TIMED`] runs, as [`steady`] takes them: recorded beside the steady time, never in its
/// place. A median well above the steady time says the runs took two levels, the steady window
/// the lower one.
pub fn median(times: &[f64]) -> Option<f64> {
    (times.len() >= LEAST_TIMED)
        .then(|| percentile(times, 50))
        .flatten()
}

/// The time the matrix judges a plan's row by, in microseconds: what a program waits on, timed
/// on the host. Where the plan's runs are frames ([`Plan::frames`]), the [`steady`] time of
/// their throughput ([`Report::throughput_us`]), the time each frame adds with two in flight;
/// their latency from idle ([`Report::from_idle_us`]) is a row of its own. Else, where the plan
/// times each command buffer's commit to its completed handler ([`Plan::commit_to_complete`]),
/// the [`steady`] time of each run's last command buffer's commit-to-complete time: a program
/// that waits for its run waits for its last command buffer, and the earlier ones' lateness
/// ([`Report::late_us`]) is a column of its own. Else the [`steady`] time of the runs' wall times
/// ([`Report::wall_us`]). A run's GPU time ([`Report::gpu_us`]) decides no row.
pub fn matrix_time(report: &Report) -> Option<f64> {
    steady(matrix_runs(report))
}

/// The [`median`] of the runs [`matrix_time`] takes its steady time of: a plan row's median run,
/// beside its matrix time.
pub fn matrix_median(report: &Report) -> Option<f64> {
    median(matrix_runs(report))
}

/// The runs [`matrix_time`] takes its steady time of, in microseconds each.
fn matrix_runs(report: &Report) -> &[f64] {
    if !report.throughput_us.is_empty() {
        return &report.throughput_us;
    }
    report
        .commit_us
        .last()
        .map_or(&report.wall_us, Vec::as_slice)
}

/// The untimed runs before a workload's timed ones.
#[derive(Clone, Copy, Debug, Default)]
pub struct Warmup {
    /// How many ran.
    pub runs: u32,
    /// Whether the time settled: the medians of the last two windows of 10 runs within
    /// 3% of each other.
    pub settled: bool,
}

/// The untimed runs of `run`, which returns a run's time: `runs.warmup` of them, and where
/// `runs.settle`, as many more as the time takes to settle, for at least half a second, and at
/// most five seconds.
pub fn warm_up(runs: Runs, mut run: impl FnMut() -> Result<f64>) -> Result<Warmup> {
    let started = Instant::now();
    let mut times = Vec::new();
    loop {
        let least = times.len() >= runs.warmup as usize;
        if least && !runs.settle {
            return Ok(Warmup {
                runs: runs.warmup,
                settled: false,
            });
        }
        let elapsed = started.elapsed();
        if least && elapsed >= SETTLE_LEAST && settled(&times) {
            return Ok(Warmup {
                runs: times.len() as u32,
                settled: true,
            });
        }
        if least && elapsed >= SETTLE_MOST {
            return Ok(Warmup {
                runs: times.len() as u32,
                settled: false,
            });
        }
        times.push(run()?);
    }
}

/// Whether the medians of the last two windows of `times` are within [`SETTLED`] of each other.
pub(crate) fn settled(times: &[f64]) -> bool {
    let Some(start) = times.len().checked_sub(2 * WINDOW) else {
        return false;
    };
    let window = |at: usize| percentile(&times[at..at + WINDOW], 50).unwrap_or(0.0);
    let (before, last) = (window(start), window(start + WINDOW));
    (last - before).abs() <= SETTLED * last.max(before)
}

/// What the timed runs of a plan measured.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// The dispatches of a run.
    pub dispatches: usize,
    /// Each run's GPU time, from its first command buffer's `GPUStartTime` to its last's
    /// `GPUEndTime`, in microseconds: a diagnostic, which decides no row ([`matrix_time`]).
    pub gpu_us: Vec<f64>,
    /// Each timed run's host wall time, from the start of its encoding until the wait for the run
    /// before it returned, in microseconds: with two runs in flight, the time each run adds. The
    /// 100th and 200th runs' times leave out the wait for the device to go idle that reads the
    /// gauges, and an untimed run follows that wait, so the next timed run waits for a run in
    /// flight, as every other does.
    pub wall_us: Vec<f64>,
    /// The runtime's counts of its work ([`Device::counts`]) over one run after the timed ones,
    /// committed alone and waited for, so nothing else is in flight.
    pub counts: Vec<(&'static str, u64)>,
    /// The runtime's submissions ([`Device::submissions`]) over that run.
    pub submissions: u64,
    /// The runtime's submissions over the timed runs, two in flight, per run: how many its
    /// grouping made of them.
    pub timed_submissions: f64,
    /// The submit infos those submissions passed, per run ([`Device::submit_infos`]); `None`
    /// where the runtime does not count them.
    pub timed_submit_infos: Option<f64>,
    /// Each run's encoding thread's wall time from the command buffer's creation through
    /// `commit`'s return, in nanoseconds.
    pub encode_ns: Vec<f64>,
    /// Each run's process CPU time from before its command buffer's creation through the return
    /// of the wait for the run before it, in nanoseconds; empty where the host has no such clock.
    pub cpu_ns: Vec<f64>,
    /// Each run's user-space instructions in the whole process from just before its command
    /// buffer's creation through just after the wait, every thread of the runtime and its driver
    /// included ([`count_instructions`]); empty where the kernel refused the counter. A counter
    /// that refuses a count, which would be short, fails the run.
    pub instructions: Vec<u64>,
    /// Each run's user-space instructions over the same span on the harness's own thread and the
    /// threads the runtime started ([`Device::threads`]), the runtime's own work; empty where the
    /// runtime names no thread or the kernel refused the counter. The rest of
    /// [`instructions`](Self::instructions) is the threads a driver started for itself.
    pub own_instructions: Vec<u64>,
    /// What counted [`own_instructions`](Self::own_instructions): its events, threads and units
    /// (`ThreadInstructions`' `Display`); `None` where nothing did.
    pub own_counter: Option<String>,
    /// Each timed command buffer's time from just before its `commit` until its completed
    /// handler ran, in microseconds, by its place in its run: one list per place, the first
    /// committed first, each in the order the handlers ran. Empty unless the plan asks for it
    /// ([`Plan::commit_to_complete`]).
    pub commit_us: Vec<Vec<f64>>,
    /// Each of those command buffers' lateness, by its place in its run as
    /// [`commit_us`](Self::commit_us) is: from its `GPUEndTime` to its completed handler's start,
    /// both on the runtime's host clock, in microseconds. A command buffer reported complete only
    /// with a later one is late by the time between their ends.
    pub late_us: Vec<Vec<f64>>,
    /// Where the plan's runs are frames ([`Plan::frames`]): each pair of consecutive timed runs'
    /// time from the earlier's last completed handler to the later's, two runs in flight, in
    /// microseconds: the time each frame adds. The pairs around the waits that read the gauges
    /// ([`GAUGE_RUNS`]) are left out. Empty for another plan.
    pub throughput_us: Vec<f64>,
    /// Where the plan's runs are frames: as many runs again after the timed ones, one in flight,
    /// each committed once the one before it completed, each one's time from just before its
    /// first `commit` until its last completed handler ran, in microseconds: a frame's latency
    /// from an idle device. Empty for another plan.
    pub from_idle_us: Vec<f64>,
    /// Where the plan is [`Scaled`], the size it ran at and the time that size came from
    /// ([`run_each`]).
    pub scaled_to: Option<ScaledTo>,
    /// The device's gauges after the 100th and the 200th timed run, where there were that many,
    /// read once the work committed by then completed: what the runs left behind.
    pub gauges: Vec<(u32, Vec<(&'static str, u64)>)>,
    /// The contents of the plan's outputs after the first run, in its order.
    pub outputs: Vec<Vec<u8>>,
    /// The untimed runs.
    pub warmup: Warmup,
}

/// Microseconds of each timed run, one list per command buffer's place in its run.
type ByPlace = Vec<Vec<f64>>;

/// The timed runs after which the harness waits for the device to go idle and reads its gauges
/// ([`Report::gauges`]).
pub const GAUGE_RUNS: [u32; 2] = [100, 200];

/// The end of the name of a frames workload's row of its latency from idle
/// ([`Report::from_idle_us`]), after the workload's name: the matrix's `results.FROM_IDLE`.
pub const FROM_IDLE: &str = "_from_idle";

/// What the completed handlers of a plan's timed command buffers report
/// ([`Plan::commit_to_complete`]).
struct Completions {
    /// Where the times reported count from.
    origin: Instant,
    /// The reports, in the order the handlers ran.
    times: Mutex<Vec<Ran>>,
    /// Signalled at each report.
    reported: Condvar,
}

/// One completed handler's report: its command buffer's place in its run, the time just before
/// its `commit` and the time the handler ran, in microseconds from [`Completions::origin`], and
/// its lateness, in microseconds.
#[derive(Clone, Copy)]
struct Ran {
    place: usize,
    committed_us: f64,
    handled_us: f64,
    late_us: f64,
}

/// The reports of a plan's timed runs, by command buffer's place in its run, each place's in run
/// order ([`Completions::wait`]).
pub(crate) struct Handled {
    /// Each time just before a `commit`, in microseconds from [`Completions::origin`].
    pub(crate) committed: ByPlace,
    /// Each time a completed handler ran, on the same scale.
    pub(crate) handled: ByPlace,
    /// Each lateness ([`Report::late_us`]).
    pub(crate) late: ByPlace,
}

impl Handled {
    /// Each command buffer's commit-to-complete time ([`Report::commit_us`]).
    pub(crate) fn commit_us(&self) -> ByPlace {
        (self.committed.iter().zip(&self.handled))
            .map(|(committed, handled)| {
                (committed.iter().zip(handled))
                    .map(|(committed, handled)| handled - committed)
                    .collect()
            })
            .collect()
    }

    /// The time from each run's last completed handler to the next's, the pairs around the
    /// gauges' waits left out ([`Report::throughput_us`]).
    pub(crate) fn throughput_us(&self) -> Vec<f64> {
        let last = self.handled.last().map_or(&[][..], Vec::as_slice);
        (last.windows(2).enumerate())
            .filter(|(pair, _)| !GAUGE_RUNS.contains(&(*pair as u32 + 1)))
            .map(|(_, ends)| ends[1] - ends[0])
            .collect()
    }

    /// Each run's time from its first `commit` to its last completed handler
    /// ([`Report::from_idle_us`]).
    pub(crate) fn idle_latency_us(&self) -> Vec<f64> {
        let (Some(first), Some(last)) = (self.committed.first(), self.handled.last()) else {
            return Vec::new();
        };
        (first.iter().zip(last))
            .map(|(committed, handled)| handled - committed)
            .collect()
    }
}

/// How long [`Completions::wait`] waits for the handlers of command buffers already complete.
const HANDLERS_RUN: Duration = Duration::from_secs(10);

impl Completions {
    fn new() -> Completions {
        Completions {
            origin: Instant::now(),
            times: Mutex::new(Vec::new()),
            reported: Condvar::new(),
        }
    }

    /// Reports, as its completed handler runs, the command buffer at `place` in its run,
    /// `committed` just before its `commit`, and its lateness in microseconds.
    fn ran(&self, place: usize, committed: Instant, late_us: f64) {
        let handled = Instant::now();
        let us = |at: Instant| at.saturating_duration_since(self.origin).as_secs_f64() * 1e6;
        let mut times = self.times.lock().unwrap_or_else(PoisonError::into_inner);
        times.push(Ran {
            place,
            committed_us: us(committed),
            handled_us: us(handled),
            late_us,
        });
        self.reported.notify_all();
    }

    /// The reports of `runs` runs of `places` command buffers each, by place, once their
    /// handlers have run: a completed handler may run after the wait for its command buffer
    /// returns. An error where fewer have run within [`HANDLERS_RUN`].
    fn wait(&self, runs: usize, places: usize) -> Result<Handled> {
        let count = runs * places;
        let times = self.times.lock().unwrap_or_else(PoisonError::into_inner);
        let (times, _) = (self.reported)
            .wait_timeout_while(times, HANDLERS_RUN, |times| times.len() < count)
            .unwrap_or_else(PoisonError::into_inner);
        if times.len() < count {
            return Err(format!("{} of {count} completed handlers ran", times.len()).into());
        }
        let by_place = || vec![Vec::with_capacity(runs); places];
        let mut handled = Handled {
            committed: by_place(),
            handled: by_place(),
            late: by_place(),
        };
        for ran in times.iter() {
            handled.committed[ran.place].push(ran.committed_us);
            handled.handled[ran.place].push(ran.handled_us);
            handled.late[ran.place].push(ran.late_us);
        }
        Ok(handled)
    }
}

/// `Ok` where `other`'s outputs of `plan` match `reference`'s, each by its comparison.
pub fn compare_outputs(plan: &Plan, reference: &Report, other: &Report) -> Result<()> {
    let pairs = reference.outputs.iter().zip(&other.outputs);
    for (output, (want, got)) in plan.outputs.iter().zip(pairs) {
        let buffer = output.buffer;
        (output.comparison.values(want).compare(got))
            .map_err(|why| format!("{}: buffer {buffer}: {why}", plan.name))?;
    }
    Ok(())
}

/// A runtime's device with the harness on it, without its types, so that runtimes of different
/// types run each workload in turn.
pub trait Session {
    /// The device's `name`.
    fn device_name(&self) -> String;

    /// `plan`'s first run, checked against its expectations and its outputs kept, then `runs`.
    fn run(&mut self, plan: &Plan, runs: Runs) -> Result<Report>;

    /// The objects `makes` says, made and released in turn. `Shared` buffers of a length, so each
    /// takes the range the last one left: one checked whole, then `runs`, each checked to start
    /// zero (every 4 KiB), then written all over before its release. Compute pipeline states of
    /// one content: the first, of a content the device has not seen, timed apart, then `runs`'
    /// warm-up and [`crate::authored::STATE_CREATIONS`] timed ones. Each kind's first sample
    /// follows a warm-up of its kind ([`CreateReport::device_first_us`]).
    fn create(&mut self, makes: Makes, runs: Runs) -> Result<CreateReport>;

    /// The device's [`Device::own_row`] of `row`.
    fn own_row(&mut self, row: OwnRow) -> Option<Result<OwnReport>>;

    /// Drops the session, its device last; the device's gauges after that, where the runtime's
    /// gauges outlive the device.
    fn finish(self: Box<Self>) -> Option<Vec<(&'static str, u64)>>;

    /// The device's [`Device::totals`].
    fn totals(&self) -> Vec<(&'static str, u64)>;

    /// The device's [`Device::pipelines_created`].
    fn pipelines_created(&self) -> u64;

    /// The device's [`Device::first_use_waits`].
    fn first_use_waits(&self) -> Option<Waits>;
}

/// The size a [`Scaled`] workload ran at, and the time it was sized from.
#[derive(Clone, Copy, Debug)]
pub struct ScaledTo {
    /// The size timed first.
    pub base: u32,
    /// The GPU time of a command buffer at `base` on the first runtime that ran it, in
    /// microseconds: the median run's over its command buffers, its dispatches timed in one
    /// command buffer. `None` where the caller gave the size ([`run_each`]).
    pub base_us: Option<f64>,
    /// The size it ran at ([`Scaled::size`]).
    pub size: u32,
}

/// `plan` on each session in turn: its report, or its runtime's typed refusal. An error where a
/// session failed ([`Failed`], naming its runtime), or where the outputs of the sessions that ran
/// it differ. A [`Scaled`] plan runs at `size` where it is given, so that a runtime timed in
/// another process times the same work as the one that sized it there; else it is timed at its
/// base size on the first session that runs it, and every session runs it at the size that time
/// gives ([`Report::scaled_to`]), so the runtimes time the same work. An error where `size` is
/// given for a plan that is not [`Scaled`].
pub fn run_each(
    plan: &Plan,
    sessions: &mut [(&str, Box<dyn Session>)],
    runs: Runs,
    size: Option<u32>,
) -> Result<Vec<std::result::Result<Report, Box<Refused>>>> {
    let mut sized = match (plan.scaled, size) {
        (_, None) => None,
        (Some(scaled), Some(size)) => Some(ScaledTo {
            base: scaled.base,
            base_us: None,
            size,
        }),
        (None, Some(_)) => return Err("a size is given for a workload of one size".into()),
    };
    let mut each = Vec::with_capacity(sessions.len());
    for (runtime, session) in sessions.iter_mut() {
        let ran = match plan.scaled {
            None => session.run(plan, runs),
            Some(scaled) => run_scaled(&mut **session, plan, scaled, &mut sized, runs),
        };
        each.push(match ran {
            Ok(report) => Ok(report),
            Err(why) => Err(why.downcast::<Refused>().map_err(|why| Failed {
                runtime: runtime.to_string(),
                why,
            })?),
        });
    }
    let mut ran = each.iter().filter_map(|run| run.as_ref().ok());
    if let Some(first) = ran.next() {
        for report in ran {
            compare_outputs(plan, first, report)?;
        }
    }
    Ok(each)
}

/// `plan`, a [`Scaled`] workload at its base size, on `session` at the size `sized` holds. Where
/// no session sized it yet, this one times it at the base first and sizes it by a command
/// buffer's GPU time there: the median of three runs over its command buffers, after a warm-up
/// that goes on until the time settles, as [`warm_up`] does for the timed workloads, since a
/// clock still rising reads the base long. The base is timed with all its dispatches in one
/// command buffer: a run of several command buffers is timed from the first's `GPUStartTime` to
/// the last's `GPUEndTime`, which can count less than their work where they complete together,
/// while one command buffer's times bound its work alone.
fn run_scaled(
    session: &mut dyn Session,
    plan: &Plan,
    scaled: Scaled,
    sized: &mut Option<ScaledTo>,
    runs: Runs,
) -> Result<Report> {
    let to = match *sized {
        Some(to) => to,
        None => {
            let timing = Runs {
                warmup: 2,
                settle: true,
                timed: 3,
            };
            let as_one = Plan {
                per_command_buffer: None,
                commit_to_complete: false,
                frames: false,
                ..plan.clone()
            };
            let at_base = session.run(&as_one, timing)?;
            let base_us =
                percentile(&at_base.gpu_us, 50).unwrap_or(0.0) / plan.command_buffers() as f64;
            *sized.insert(ScaledTo {
                base: scaled.base,
                base_us: Some(base_us),
                size: scaled.size(base_us),
            })
        }
    };
    let mut report = session.run(&(scaled.build)(to.size), runs)?;
    report.scaled_to = Some(to);
    Ok(report)
}

/// What a row of one runtime's own ([`crate::authored::OwnRow`]) measured and checked.
#[derive(Clone, Debug, Default)]
pub struct OwnReport {
    /// Its lines, which the command prints under the row's name.
    pub lines: Vec<String>,
    /// Its times, each the last part of its matrix key under the row and microseconds.
    pub times: Vec<(&'static str, f64)>,
    /// Its counts, each the last part of its matrix key under the row and the count.
    pub metrics: Vec<(&'static str, u64)>,
    /// Its gauges, each read at a point (`100` and `200`, after those iterations, and `drop`,
    /// after its device dropped), by name: the matrix's gauge records of the row, which hold
    /// still from `100` to `200` and read 0 at `drop`. Empty for a row that records none.
    pub gauges: Vec<(&'static str, Vec<(&'static str, u64)>)>,
}

/// What the timed creations measured.
#[derive(Clone, Debug, Default)]
pub struct CreateReport {
    /// Each timed creation call's wall time, in microseconds.
    pub create_us: Vec<f64>,
    /// The first creation's wall time, in microseconds, where it is timed apart: a pipeline
    /// state's of a content the device had not seen. A compute pipeline state's holds one
    /// dispatch of it through to completion, one threadgroup of [`FIRST_THREADGROUP`], since a
    /// runtime may pay its pipeline's compile in the creation or at the first dispatch and the sum
    /// holds both, and the creation of the buffer the dispatch writes (16 bytes a thread), the
    /// guest's take of memory beside it; a render pipeline state's is its creation alone.
    pub first_us: Option<f64>,
    /// The warm-up ahead of the first creation, in microseconds: an object of the row's kind made
    /// and used as the first is, and kept until the first is done, so that the first is a fresh
    /// object's on a device that has gone that way once. A buffer of the same length; a compute
    /// pipeline state of another kernel ([`WARM_KERNEL`]), with its dispatch; a render pipeline
    /// state of another fragment function ([`WARM_FRAGMENT`]). Where the row is the first of its
    /// kind on the device, it holds what the device pays once, beside the object's own costs.
    pub device_first_us: Option<f64>,
    /// The first creation's wall time alone, in microseconds: for a pipeline state, the part of
    /// [`first_us`](Self::first_us) the creation call paid, all of it for a render pipeline
    /// state; for a buffer, the device's first take of memory for a buffer of its length.
    pub first_create_us: Option<f64>,
    /// For a compute pipeline state, the warm-up's creation call alone, in microseconds: the part
    /// of [`device_first_us`](Self::device_first_us) the creation call paid.
    pub device_first_create_us: Option<f64>,
    /// For a compute pipeline state, the warm-up's dispatch from just before its `commit` to its
    /// `GPUStartTime`, in microseconds, both on the runtime's host clock
    /// ([`ComputeDevice::host_time`]): the part of
    /// [`device_first_us`](Self::device_first_us) from the commit until the GPU began it.
    pub device_first_to_gpu_us: Option<f64>,
    /// For a compute pipeline state, the first's dispatch from just before its `commit` to its
    /// `GPUStartTime`, as [`device_first_to_gpu_us`](Self::device_first_to_gpu_us) is: the part
    /// of [`first_us`](Self::first_us) from the commit until the GPU began it.
    pub first_to_gpu_us: Option<f64>,
    /// For a compute pipeline state, the first of another content the device has not seen,
    /// timed as [`first_us`](Self::first_us) is but with its dispatch one thread, after the
    /// first, in microseconds: shown beside the first, whose dispatch is a threadgroup of
    /// [`FIRST_THREADGROUP`].
    pub one_thread_first_us: Option<f64>,
    /// For a buffer, the wall time of the creation after the first's release, in microseconds,
    /// which a runtime may serve from the memory that buffer gave back.
    pub again_us: Option<f64>,
    /// The runtime's memory allocations on the caller's thread during the first creation (with
    /// its dispatch and its buffer, for a compute pipeline state): their count and time, and the
    /// longest since the device was made ([`Device::allocations`]); `None` where it does not count
    /// them.
    pub first_allocations: Option<Waits>,
    /// Each timed creation's user-space instructions in the whole process, its checks and the
    /// release of what it made included, as a [`Report`]'s are a run's
    /// ([`Report::instructions`]).
    pub instructions: Vec<u64>,
    /// Those of the harness's own thread and the threads the runtime started
    /// ([`Report::own_instructions`]).
    pub own_instructions: Vec<u64>,
    /// What counted [`own_instructions`](Self::own_instructions) ([`Report::own_counter`]).
    pub own_counter: Option<String>,
    /// The device's gauges after the 100th and the 200th timed creation, where there were that
    /// many.
    pub gauges: Vec<(u32, Vec<(&'static str, u64)>)>,
    /// The untimed creations.
    pub warmup: Warmup,
}

/// The `p`th percentile of `values` by nearest rank; `None` for no values.
pub fn percentile(values: &[f64], p: u32) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = (p as usize * sorted.len()).div_ceil(100).max(1);
    sorted.get(rank - 1).copied()
}

/// The harness on a device: its own queue, the authored library and its copy kernel, its texel
/// kernels once a plan moves texels, and the metallibs the plans named so far.
pub struct Harness<D: ComputeDevice> {
    queue: D::CommandQueue,
    copy: D::ComputePipelineState,
    /// The pipeline states of [`TEXELS_FUNCTIONS`], made for the first plan that moves texels
    /// ([`Plan::moves_texels`]), so a session that runs none makes no more pipelines than before.
    texels: Option<[D::ComputePipelineState; 2]>,
    authored: D::Library,
    /// The render library, made for the first plan that names it.
    render: Option<D::Library>,
    metallibs: HashMap<PathBuf, D::Library>,
    device: D,
}

/// A plan's objects on the device.
struct Made<D: ComputeDevice> {
    buffers: Vec<D::Buffer>,
    textures: Vec<D::Texture>,
    /// A sampler state for each descriptor the plan's bindings name.
    samplers: Vec<(SamplerPlan, D::SamplerState)>,
    states: Vec<D::ComputePipelineState>,
    /// The render pipeline state of each vertex function, fragment function and target the
    /// plan's draws name.
    render_states: Vec<D::RenderPipelineState>,
    /// The index in `states` of each dispatch's, or in `render_states` of each draw's.
    state_of: Vec<usize>,
}

impl<D: ComputeDevice> Harness<D> {
    /// The harness on `device`, with the authored library of the AIR `authored`
    /// ([`authored::library_air`](crate::authored::library_air)).
    pub fn new(device: D, authored: &[u8]) -> Result<Self> {
        let authored = device.new_library(Code::Air(authored))?;
        let copy =
            device.new_compute_pipeline_state(&authored.new_function(COPY_FUNCTION, &[])?, &[])?;
        Ok(Harness {
            queue: device.new_command_queue()?,
            copy,
            texels: None,
            authored,
            render: None,
            metallibs: HashMap::new(),
            device,
        })
    }

    /// Commits a run of `plan`, then waits for `in_flight`, the run before it, which the new one
    /// replaces: that run's GPU time in microseconds, and the new run's encoding time, from its
    /// first command buffer's creation through its last `commit`'s return.
    /// Where `completions` is given, each command buffer of the new run reports its
    /// commit-to-complete time there.
    fn next(
        &self,
        plan: &Plan,
        made: &Made<D>,
        in_flight: &mut Vec<D::CommandBuffer>,
        completions: Option<&Arc<Completions>>,
    ) -> Result<(f64, Duration)> {
        let started = Instant::now();
        let run = self.commit_run(plan, made, completions)?;
        let encoded = started.elapsed();
        let before = std::mem::replace(in_flight, run);
        Ok((wait_run::<D>(&before)?, encoded))
    }

    /// Makes the library `source` names, where it is the render library or a metallib no plan
    /// named before.
    fn load(&mut self, source: &Source) -> Result<()> {
        if *source == Source::Render && self.render.is_none() {
            let air = crate::authored::render_library_air()?;
            self.render = Some(self.device.new_library(Code::Air(&air))?);
        }
        if let Source::Metallib(path) = source {
            if !self.metallibs.contains_key(path) {
                let bytes =
                    std::fs::read(path).map_err(|why| format!("read {}: {why}", path.display()))?;
                let library = self.device.new_library(Code::Metallib(&bytes))?;
                self.metallibs.insert(path.clone(), library);
            }
        }
        Ok(())
    }

    /// The library `source` names, which [`load`](Self::load) made.
    fn library(&self, source: &Source) -> &D::Library {
        match source {
            Source::Authored => &self.authored,
            Source::Render => (self.render.as_ref()).expect("`load` made the render library"),
            Source::Metallib(path) => &self.metallibs[path],
        }
    }

    /// `plan`'s buffers, textures and sampler states, and its pipeline states, one per kernel, from
    /// its library, which [`load`](Self::load) made. The buffers and textures come first: a
    /// runtime that makes none refuses the plan for that before its kernels are translated.
    fn make(&self, plan: &Plan) -> Result<Made<D>> {
        // The buffers first: a texture buffer is a view of one.
        let buffers = (plan.buffers.iter())
            .map(|buffer| self.device.new_buffer(buffer.length, buffer.storage))
            .collect::<Result<Vec<_>>>()?;
        let mut textures: Vec<D::Texture> = Vec::with_capacity(plan.textures.len());
        for texture in &plan.textures {
            let made = match texture.source {
                TextureSource::View { parent, slice } => {
                    let parent = (textures.get(parent)).ok_or("a view's parent is unmade")?;
                    let slices = slice..slice + texture.array_length;
                    self.device.new_texture_view(parent, texture, slices)?
                }
                TextureSource::Buffer { buffer } => {
                    let buffer =
                        (buffers.get(buffer)).ok_or("a texture buffer's buffer is unmade")?;
                    self.device.new_texture_buffer(buffer, texture)?
                }
                _ => self.device.new_texture(texture)?,
            };
            textures.push(made);
        }
        let mut samplers: Vec<(SamplerPlan, D::SamplerState)> = Vec::new();
        for binding in plan
            .dispatches
            .iter()
            .flat_map(|dispatch| &dispatch.bindings)
        {
            if let Binding::Sampler { sampler, .. } = binding {
                if !samplers.iter().any(|(made, _)| made == sampler) {
                    samplers.push((*sampler, self.device.new_sampler_state(*sampler)?));
                }
            }
        }
        let library = self.library(&plan.library);
        // Each function with its constants' values and its linked functions, made once.
        let mut functions: Vec<(&str, &[Constant], &[String])> = Vec::new();
        let mut states = Vec::new();
        let mut renders: Vec<(&str, &str, usize)> = Vec::new();
        let mut render_states = Vec::new();
        let mut state_of = Vec::with_capacity(plan.dispatches.len());
        for dispatch in &plan.dispatches {
            if let Grid::Draw {
                fragment, target, ..
            } = dispatch.grid
            {
                let key = (dispatch.function.as_str(), fragment, target);
                let at = match renders.iter().position(|known| *known == key) {
                    Some(at) => at,
                    None => {
                        let vertex = library.new_function(key.0, &dispatch.constants)?;
                        let fragment = library.new_function(fragment, &dispatch.constants)?;
                        let drawn = &plan.textures[target];
                        render_states.push(self.device.new_render_pipeline_state(
                            &vertex,
                            &fragment,
                            drawn.pixel_format,
                            drawn.sample_count,
                        )?);
                        renders.push(key);
                        renders.len() - 1
                    }
                };
                state_of.push(at);
                continue;
            }
            let key = (
                dispatch.function.as_str(),
                dispatch.constants.as_slice(),
                dispatch.linked.as_slice(),
            );
            let at = match functions.iter().position(|known| *known == key) {
                Some(at) => at,
                None => {
                    let function = library.new_function(key.0, key.1)?;
                    let private = (key.2.iter())
                        .map(|name| library.new_function(name, key.1))
                        .collect::<Result<Vec<_>>>()?;
                    states.push(
                        self.device
                            .new_compute_pipeline_state(&function, &private)?,
                    );
                    functions.push(key);
                    functions.len() - 1
                }
            };
            state_of.push(at);
        }
        Ok(Made {
            buffers,
            textures,
            samplers,
            states,
            render_states,
            state_of,
        })
    }

    /// A run of `plan`, committed: its command buffers in order, `per_command_buffer`
    /// dispatches each (or all in one), with no wait between. Each takes a scheduled handler and
    /// a completed handler, as the consumer's command buffers do. Where `completions` is given,
    /// the completed handler reports its commit-to-complete time there, with its place.
    fn commit_run(
        &self,
        plan: &Plan,
        made: &Made<D>,
        completions: Option<&Arc<Completions>>,
    ) -> Result<Vec<D::CommandBuffer>> {
        for (buffer, object) in plan.buffers.iter().zip(&made.buffers) {
            if let Some(range) = &buffer.modified {
                modify(object, buffer, range)?;
            }
        }
        parts(0..plan.dispatches.len(), plan.per_command_buffer)
            .enumerate()
            .map(|(place, range)| {
                let command_buffer = self.encode(plan, made, range)?;
                command_buffer.add_scheduled_handler(Box::new(|| {}))?;
                match completions {
                    Some(completions) => {
                        let (completions, committed) = (Arc::clone(completions), Instant::now());
                        command_buffer.add_completed_handler(Box::new(move |late_us| {
                            completions.ran(place, committed, late_us);
                        }))?;
                    }
                    None => command_buffer.add_completed_handler(Box::new(|_| {}))?,
                }
                command_buffer.commit()?;
                Ok(command_buffer)
            })
            .collect()
    }

    /// The dispatches `range` of `plan`: a command buffer of compute encoders of `per_encoder`
    /// dispatches each (or one of them all), ended, not committed.
    fn encode(&self, plan: &Plan, made: &Made<D>, range: Range<usize>) -> Result<D::CommandBuffer> {
        let command_buffer = self.queue.command_buffer()?;
        for range in parts(range, plan.per_encoder) {
            self.encode_pass(&command_buffer, plan, made, range)?;
        }
        Ok(command_buffer)
    }

    /// The dispatches `range` of `plan` in a compute encoder of `command_buffer`, ended. A
    /// dispatch's blit commands end the compute encoder before them and go in a blit encoder; a
    /// new compute encoder takes the dispatch.
    fn encode_pass(
        &self,
        command_buffer: &D::CommandBuffer,
        plan: &Plan,
        made: &Made<D>,
        range: Range<usize>,
    ) -> Result<()> {
        let mut open: Option<D::ComputeCommandEncoder> = None;
        let mut current = None;
        // The open render encoder, its target and its pipeline state.
        let mut pass: Option<(D::RenderCommandEncoder, usize, Option<usize>)> = None;
        let states = &made.state_of[range.clone()];
        for (dispatch, &state) in plan.dispatches[range].iter().zip(states) {
            if let Grid::Draw {
                target,
                resolve,
                vertex_count,
                ..
            } = dispatch.grid
            {
                if let Some(encoder) = open.take() {
                    encoder.end_encoding()?;
                }
                current = None;
                if let Some((encoder, _, _)) = pass.take_if(|(_, into, _)| *into != target) {
                    encoder.end_encoding()?;
                }
                let (encoder, _, bound) = match pass {
                    Some(ref mut pass) => pass,
                    None => {
                        let made_texture = |at: usize| {
                            (made.textures.get(at)).ok_or("a texture the plan names is unmade")
                        };
                        let texture = made_texture(target)?;
                        let resolve = resolve.map(made_texture).transpose()?;
                        pass.insert((
                            command_buffer.render_command_encoder(texture, resolve)?,
                            target,
                            None,
                        ))
                    }
                };
                if *bound != Some(state) {
                    encoder.set_render_pipeline_state(&made.render_states[state])?;
                    *bound = Some(state);
                }
                for binding in &dispatch.bindings {
                    match binding {
                        Binding::Buffer {
                            index,
                            buffer,
                            offset,
                        } => encoder.set_vertex_buffer(&made.buffers[*buffer], *offset, *index)?,
                        Binding::Texture { index, texture } => {
                            encoder.set_fragment_texture(&made.textures[*texture], *index)?
                        }
                        _ => {}
                    }
                }
                encoder.draw_triangles(0, vertex_count)?;
                continue;
            }
            if let Some((encoder, _, _)) = pass.take() {
                encoder.end_encoding()?;
            }
            if !dispatch.blits.is_empty() {
                if let Some(encoder) = open.take() {
                    encoder.end_encoding()?;
                }
                current = None;
                let mut encoder = command_buffer.blit_command_encoder()?;
                let texture =
                    |at: usize| (made.textures.get(at)).ok_or("a texture the plan names is unmade");
                let buffer =
                    |at: usize| (made.buffers.get(at)).ok_or("a buffer the plan names is unmade");
                for blit in &dispatch.blits {
                    match blit {
                        Blit::Texture(copy) => encoder.copy_from_texture(
                            copy,
                            texture(copy.source)?,
                            texture(copy.destination)?,
                        )?,
                        Blit::FromBuffer(copy) => encoder.copy_from_buffer(
                            copy,
                            buffer(copy.buffer)?,
                            texture(copy.texture)?,
                        )?,
                        Blit::ToBuffer(copy) => encoder.copy_from_texture_to_buffer(
                            copy,
                            texture(copy.texture)?,
                            buffer(copy.buffer)?,
                        )?,
                        Blit::Fill(fill) => encoder.fill_buffer(
                            buffer(fill.buffer)?,
                            fill.range.clone(),
                            fill.value,
                        )?,
                        &Blit::Synchronize(at) => encoder.synchronize_resource(buffer(at)?)?,
                    }
                }
                encoder.end_encoding()?;
            }
            let encoder = match open {
                Some(ref mut encoder) => encoder,
                None => open.insert(command_buffer.compute_command_encoder()?),
            };
            if current != Some(state) {
                encoder.set_compute_pipeline_state(&made.states[state])?;
                current = Some(state);
            }
            for binding in &dispatch.bindings {
                match binding {
                    Binding::Buffer {
                        index,
                        buffer,
                        offset,
                    } => encoder.set_buffer(&made.buffers[*buffer], *offset, *index)?,
                    Binding::Bytes { index, bytes } => encoder.set_bytes(bytes, *index)?,
                    Binding::Texture { index, texture } => {
                        encoder.set_texture(&made.textures[*texture], *index)?
                    }
                    Binding::TextureHandle {
                        index,
                        texture,
                        heap,
                    } => {
                        let heap = heap.map(|buffer| &made.buffers[buffer]);
                        encoder.set_texture_handle(&made.textures[*texture], heap, *index)?
                    }
                    Binding::Sampler { index, sampler } => {
                        // `make` made one for every descriptor a binding names.
                        let made = made.samplers.iter().find(|(made, _)| made == sampler);
                        let (_, sampler) =
                            made.ok_or("a sampler state the plan names is unmade")?;
                        encoder.set_sampler_state(sampler, *index)?
                    }
                    Binding::ThreadgroupMemory { index, length } => {
                        encoder.set_threadgroup_memory_length(*length, *index)?
                    }
                }
            }
            match dispatch.grid {
                Grid::Threadgroups { groups, threads } => {
                    encoder.dispatch_threadgroups(groups, threads)?
                }
                Grid::Threads { threads, per_group } => {
                    encoder.dispatch_threads(threads, per_group)?
                }
                Grid::Draw { .. } => unreachable!("a draw is recorded above"),
            }
        }
        if let Some((encoder, _, _)) = pass {
            encoder.end_encoding()?;
        }
        match open {
            Some(encoder) => encoder.end_encoding(),
            None => Ok(()),
        }
    }

    /// Every buffer's starting contents: a `Shared` one's written through `contents`, a
    /// `Managed` one's too, then `didModifyRange:` over them, and a `Private` one's, or a
    /// `Managed` one's without a CPU copy, copied in from a `Shared` buffer, all in one command
    /// buffer, waited for.
    fn fill(&self, plans: &[BufferPlan], buffers: &[D::Buffer]) -> Result<()> {
        let mut staged = Vec::new();
        for (plan, buffer) in plans.iter().zip(buffers) {
            let Some(contents) = &plan.contents else {
                continue;
            };
            match (plan.storage, buffer.contents()) {
                (Storage::Shared, _) => write(buffer, contents)?,
                (Storage::Managed, Some(_)) => {
                    write(buffer, contents)?;
                    buffer.did_modify_range(0, plan.length)?;
                }
                (Storage::Private | Storage::Managed, _) => {
                    let stage = self.device.new_buffer(plan.length, Storage::Shared)?;
                    write(&stage, contents)?;
                    staged.push((stage, buffer, plan.length));
                }
            }
        }
        if staged.is_empty() {
            return Ok(());
        }
        let command_buffer = self.queue.command_buffer()?;
        let mut encoder = command_buffer.compute_command_encoder()?;
        encoder.set_compute_pipeline_state(&self.copy)?;
        for (stage, buffer, length) in &staged {
            copy::<D>(&mut encoder, stage, buffer, *length)?;
        }
        encoder.end_encoding()?;
        command_buffer.commit()?;
        command_buffer.wait_until_completed()
    }

    /// The texel kernels' pipeline states.
    fn make_texels(&self) -> Result<[D::ComputePipelineState; 2]> {
        let [into, out] = TEXELS_FUNCTIONS.map(|name| {
            let function = self.authored.new_function(name, &[])?;
            self.device.new_compute_pipeline_state(&function, &[])
        });
        Ok([into?, out?])
    }

    /// The texel kernels' pipeline states, which `run` makes for the first plan with a texture.
    fn texels(&self) -> Result<&[D::ComputePipelineState; 2]> {
        Ok(self.texels.as_ref().ok_or("the texel kernels are unmade")?)
    }

    /// Every texture's starting bytes, written by the CPU slice by slice, and its starting
    /// texels, written in from `Shared` buffers by the texel kernel, all in one command buffer,
    /// waited for.
    fn fill_textures(&self, plans: &[TexturePlan], textures: &[D::Texture]) -> Result<()> {
        for (plan, texture) in plans.iter().zip(textures) {
            let Some(bytes) = &plan.bytes else {
                continue;
            };
            // `Plan::validate` checked the format's size and that the bytes are whole slices.
            let row = plan
                .row_bytes()
                .ok_or("a texture's format has no known size")?;
            let image = usize::try_from(row * u64::from(plan.height))?;
            for (slice, image) in (0u32..).zip(bytes.chunks(image)) {
                texture.replace_region(slice, [plan.width, plan.height], image, row)?;
            }
        }
        let mut staged = Vec::new();
        for (plan, texture) in plans.iter().zip(textures) {
            let Some(texels) = &plan.texels else {
                continue;
            };
            let bytes: Vec<u8> = texels
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let stage = self
                .device
                .new_buffer(bytes.len() as u64, Storage::Shared)?;
            write(&stage, &bytes)?;
            staged.push((stage, texture, plan));
        }
        if staged.is_empty() {
            return Ok(());
        }
        let [into, _] = self.texels()?;
        let command_buffer = self.queue.command_buffer()?;
        let mut encoder = command_buffer.compute_command_encoder()?;
        encoder.set_compute_pipeline_state(into)?;
        for (stage, texture, plan) in &staged {
            encoder.set_buffer(stage, 0, 0)?;
            encoder.set_bytes(&plan.width.to_le_bytes(), 1)?;
            encoder.set_texture(texture, 0)?;
            encoder.dispatch_threadgroups(tiles(plan), [16, 16, 1])?;
        }
        encoder.end_encoding()?;
        command_buffer.commit()?;
        command_buffer.wait_until_completed()
    }

    /// A texture's texels, row by row, four `float`s each: read out to a `Shared` buffer by the
    /// texel kernel.
    fn read_texture(&self, texture: &D::Texture, plan: &TexturePlan) -> Result<Vec<u8>> {
        let length = 16 * u64::from(plan.width) * u64::from(plan.height);
        let stage = self.device.new_buffer(length, Storage::Shared)?;
        let [_, out] = self.texels()?;
        let command_buffer = self.queue.command_buffer()?;
        let mut encoder = command_buffer.compute_command_encoder()?;
        encoder.set_compute_pipeline_state(out)?;
        encoder.set_texture(texture, 0)?;
        encoder.set_buffer(&stage, 0, 0)?;
        encoder.set_bytes(&plan.width.to_le_bytes(), 1)?;
        encoder.dispatch_threadgroups(tiles(plan), [16, 16, 1])?;
        encoder.end_encoding()?;
        command_buffer.commit()?;
        command_buffer.wait_until_completed()?;
        bytes(&stage, length)
    }

    /// The first `length` bytes of `buffer`: a `Shared` one's through `contents`, a `Private`
    /// one's copied out to a `Shared` buffer first.
    fn read(&self, buffer: &D::Buffer, storage: Storage, length: u64) -> Result<Vec<u8>> {
        if storage == Storage::Shared {
            return bytes(buffer, length);
        }
        // Buffer lengths are whole multiples of 16 (`Plan::validate`), so this is within it.
        let whole = length.next_multiple_of(16);
        let stage = self.device.new_buffer(whole, Storage::Shared)?;
        let command_buffer = self.queue.command_buffer()?;
        let mut encoder = command_buffer.compute_command_encoder()?;
        encoder.set_compute_pipeline_state(&self.copy)?;
        copy::<D>(&mut encoder, buffer, &stage, whole)?;
        encoder.end_encoding()?;
        command_buffer.commit()?;
        command_buffer.wait_until_completed()?;
        bytes(&stage, length)
    }
}

impl<D: ComputeDevice> Session for Harness<D> {
    fn device_name(&self) -> String {
        self.device.name()
    }

    fn run(&mut self, plan: &Plan, runs: Runs) -> Result<Report> {
        plan.validate()?;
        self.load(&plan.library)?;
        let made = self.make(plan)?;
        if plan.moves_texels() && self.texels.is_none() {
            self.texels = Some(self.make_texels()?);
        }
        self.fill(&plan.buffers, &made.buffers)?;
        for (i, (buffer, object)) in plan.buffers.iter().zip(&made.buffers).enumerate() {
            if buffer.modified.is_some() && object.contents().is_none() {
                return Err(Box::new(Refused(format!(
                    "{}: buffer {i}, which the CPU writes before each run, is {:?}, and this \
                     runtime gives it no CPU copy",
                    plan.name, buffer.storage
                ))));
            }
        }
        self.fill_textures(&plan.textures, &made.textures)?;
        wait_run::<D>(&self.commit_run(plan, &made, None)?)?;
        for expect in &plan.expect {
            let storage = plan.buffers[expect.buffer].storage;
            let bytes = self.read(
                &made.buffers[expect.buffer],
                storage,
                expect.values.length(),
            )?;
            let buffer = expect.buffer;
            (expect.values.compare(&bytes))
                .map_err(|why| format!("{}: buffer {buffer}: {why}", plan.name))?;
        }
        for expect in &plan.expect_textures {
            let texture = expect.texture;
            let bytes = self.read_texture(&made.textures[texture], &plan.textures[texture])?;
            (expect.values.compare(&bytes))
                .map_err(|why| format!("{}: texture {texture}: {why}", plan.name))?;
        }
        let mut outputs = Vec::with_capacity(plan.outputs.len());
        for output in &plan.outputs {
            let buffer = &plan.buffers[output.buffer];
            outputs.push(self.read(&made.buffers[output.buffer], buffer.storage, buffer.length)?);
        }
        // The runs after the first keep two command buffers in flight: each is committed while
        // the GPU runs the one before it, so the GPU does not idle between runs and its clock
        // holds, as it does under a program that keeps it busy.
        let mut in_flight = self.commit_run(plan, &made, None)?;
        let warmup = warm_up(runs, || Ok(self.next(plan, &made, &mut in_flight, None)?.0))?;
        let mut report = Report {
            dispatches: plan.dispatches.len(),
            outputs,
            warmup,
            ..Report::default()
        };
        let completions = (plan.commit_to_complete).then(|| Arc::new(Completions::new()));
        let (submitted, infos) = (self.device.submissions(), self.device.submit_infos());
        let own = own_threads(&self.device);
        report.own_counter = own.as_ref().map(ThreadInstructions::to_string);
        // A counter that refuses its count fails the run: the count would be short.
        let own_count = || own.as_ref().map(ThreadInstructions::read).transpose();
        for run in 1..=runs.timed {
            // The counters are read outside the timed span, so their reads do not lengthen it.
            let (retired, owned) = (instructions()?, own_count()?);
            let wall = Instant::now();
            let cpu = clocks::process_cpu_nanos();
            let (gpu_us, encoded) = self.next(plan, &made, &mut in_flight, completions.as_ref())?;
            if let (Some(before), Some(after)) = (cpu, clocks::process_cpu_nanos()) {
                report.cpu_ns.push(after.saturating_sub(before) as f64);
            }
            report.wall_us.push(wall.elapsed().as_secs_f64() * 1e6);
            if let (Some(before), Some(after)) = (owned, own_count()?) {
                report.own_instructions.push(after.saturating_sub(before));
            }
            if let (Some(before), Some(after)) = (retired, instructions()?) {
                report.instructions.push(after.saturating_sub(before));
            }
            report.encode_ns.push(encoded.as_nanos() as f64);
            report.gpu_us.push(gpu_us);
            if GAUGE_RUNS.contains(&run) {
                // With the device idle, so the gauges count what the runs left behind, not the
                // work in flight at that moment, which moves with completion timing.
                wait_run::<D>(&in_flight)?;
                report.gauges.push((run, self.device.gauges()));
                // An untimed run, so two are in flight again: the next timed run's wait is then
                // for a run the GPU was running, not for this idle device's last one, whose wait
                // returns at once and would time the encoding alone.
                if run < runs.timed {
                    self.next(plan, &made, &mut in_flight, None)?;
                }
            }
        }
        wait_run::<D>(&in_flight)?;
        let timed = f64::from(runs.timed.max(1));
        report.timed_submissions = (self.device.submissions() - submitted) as f64 / timed;
        report.timed_submit_infos = (infos.zip(self.device.submit_infos()))
            .map(|(before, after)| (after - before) as f64 / timed);
        if let Some(completions) = completions {
            let handled = completions.wait(runs.timed as usize, plan.command_buffers())?;
            report.commit_us = handled.commit_us();
            if plan.frames {
                report.throughput_us = handled.throughput_us();
            }
            report.late_us = handled.late;
        }
        if plan.frames {
            // One run in flight: each committed once the one before it completed, so each starts
            // on an idle device, as a program's frame does after a pause.
            let idle = Arc::new(Completions::new());
            for _ in 0..runs.timed {
                wait_run::<D>(&self.commit_run(plan, &made, Some(&idle))?)?;
            }
            report.from_idle_us =
                (idle.wait(runs.timed as usize, plan.command_buffers())?).idle_latency_us();
        }
        let (before, submissions) = (self.device.counts(), self.device.submissions());
        wait_run::<D>(&self.commit_run(plan, &made, None)?)?;
        report.counts = (before.into_iter().zip(self.device.counts()))
            .map(|((count, before), (_, after))| (count, after - before))
            .collect();
        report.submissions = self.device.submissions() - submissions;
        Ok(report)
    }

    fn create(&mut self, makes: Makes, runs: Runs) -> Result<CreateReport> {
        match makes {
            Makes::Buffers { length } => create(&self.device, length, runs),
            Makes::PrivateBuffers { length } => self.create_private(length, runs),
            Makes::States {
                function,
                constants,
                one_thread,
            } => self.create_states(function, constants, one_thread, runs),
            Makes::RenderStates {
                vertex,
                fragment,
                color,
            } => {
                let library = (self.device)
                    .new_library(Code::Air(&crate::authored::render_library_air()?))?;
                let vertex = library.new_function(vertex, &[])?;
                let fragment = library.new_function(fragment, &[])?;
                let warm = library.new_function(WARM_FRAGMENT, &[])?;
                let started = Instant::now();
                let warm = (self.device).new_render_pipeline_state(&vertex, &warm, color, 1)?;
                let device_first = started.elapsed().as_secs_f64() * 1e6;
                let make = || (self.device).new_render_pipeline_state(&vertex, &fragment, color, 1);
                let started = Instant::now();
                let state = make()?;
                let first = started.elapsed().as_secs_f64() * 1e6;
                drop((state, warm));
                let mut report = self.time_states(make, first, runs)?;
                report.device_first_us = Some(device_first);
                report.first_create_us = Some(first);
                Ok(report)
            }
        }
    }

    fn finish(self: Box<Self>) -> Option<Vec<(&'static str, u64)>> {
        let reader = self.device.gauges_after_drop();
        drop(self);
        reader.map(|read| read())
    }

    fn totals(&self) -> Vec<(&'static str, u64)> {
        self.device.totals()
    }

    fn pipelines_created(&self) -> u64 {
        self.device.pipelines_created()
    }

    fn first_use_waits(&self) -> Option<Waits> {
        self.device.first_use_waits()
    }

    fn own_row(&mut self, row: OwnRow) -> Option<Result<OwnReport>> {
        self.device.own_row(row)
    }
}

/// Waits for `run`, a run's command buffers in order, as a program waits once for a burst it
/// committed: for its last command buffer, then for the others, each wait returning at once for
/// one already complete. The run's GPU time in microseconds, from its first command buffer's
/// `GPUStartTime` to its last's `GPUEndTime`.
fn wait_run<D: ComputeDevice>(run: &[D::CommandBuffer]) -> Result<f64> {
    let (Some(first), Some(last)) = (run.first(), run.last()) else {
        unreachable!("a validated plan's run has a command buffer");
    };
    last.wait_until_completed()?;
    for command_buffer in run {
        command_buffer.wait_until_completed()?;
    }
    Ok((last.gpu_end_time()? - first.gpu_start_time()?) * 1e6)
}

/// `range` cut in order into parts of `per` (the last one shorter where `per` does not divide
/// it), or one part of it all where `per` is `None`. `per` and `range` hold at least 1:
/// `Plan::validate` refuses a plan of no dispatch, or a `per_command_buffer` or `per_encoder` of
/// 0.
pub(crate) fn parts(range: Range<usize>, per: Option<usize>) -> impl Iterator<Item = Range<usize>> {
    let (end, per) = (range.end, per.unwrap_or(range.len()));
    range
        .step_by(per)
        .map(move |start| start..(start + per).min(end))
}

impl<D: ComputeDevice> Harness<D> {
    /// [`Session::create`] of `Private` buffers of `length` bytes (at least 32): each made, then
    /// used once by the copy kernel, which moves its first and last 16 bytes into a `Shared`
    /// buffer, through to completion, the copy checked zero; timed from the creation to the
    /// completion. The first is made while the warm-up's buffer is kept
    /// ([`CreateReport::device_first_us`]), so it takes memory the warm-up did not give back.
    fn create_private(&self, length: u64, runs: Runs) -> Result<CreateReport> {
        let out = self.device.new_buffer(32, Storage::Shared)?;
        let take = || -> Result<(f64, D::Buffer)> {
            scribble(&out, 32)?;
            let started = Instant::now();
            let buffer = self.device.new_buffer(length, Storage::Private)?;
            let command_buffer = self.queue.command_buffer()?;
            let mut encoder = command_buffer.compute_command_encoder()?;
            encoder.set_compute_pipeline_state(&self.copy)?;
            for (from, to) in [(0, 0), (length - 16, 16)] {
                encoder.set_buffer(&buffer, from, 0)?;
                encoder.set_buffer(&out, to, 1)?;
                encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1])?;
            }
            encoder.end_encoding()?;
            command_buffer.commit()?;
            command_buffer.wait_until_completed()?;
            let used = started.elapsed();
            zeroed(&out, 32, 4)?;
            Ok((used.as_secs_f64() * 1e6, buffer))
        };
        let once = || take().map(|(us, _)| us);
        let (device_first, warm) = take()?;
        let before = self.device.allocations();
        let first = once()?;
        let first_allocations = since(before, self.device.allocations());
        let again = once()?;
        drop(warm);
        let mut report = CreateReport {
            device_first_us: Some(device_first),
            first_create_us: Some(first),
            again_us: Some(again),
            first_allocations,
            warmup: warm_up(runs, &once)?,
            ..CreateReport::default()
        };
        time_creations(&self.device, &mut report, runs.timed, once)?;
        Ok(report)
    }

    /// [`Session::create`] of pipeline states of `function` with the `float` constants
    /// `constants`: each made, timed, and released. The first, of a content the device has not
    /// seen, is timed with one dispatch of it through to completion, one threadgroup of
    /// [`FIRST_THREADGROUP`], its output checked; the warm-up ahead of it is a state of
    /// [`WARM_KERNEL`] made and dispatched as one thread, kept until the first is done
    /// ([`CreateReport::device_first_us`]). After it, the first of another content, `function`
    /// with the constants `one_thread`, dispatched as one thread
    /// ([`CreateReport::one_thread_first_us`]).
    fn create_states(
        &self,
        function: &str,
        constants: &[(u32, f32)],
        one_thread: &[(u32, f32)],
        runs: Runs,
    ) -> Result<CreateReport> {
        let of = |constants: &[(u32, f32)]| {
            let values: Vec<Constant> = (constants.iter())
                .map(|&(index, value)| Constant {
                    index,
                    // `MTLDataTypeFloat`.
                    data_type: 3,
                    value: value.to_le_bytes().to_vec(),
                })
                .collect();
            self.authored.new_function(function, &values)
        };
        let (main, other) = (of(constants)?, of(one_thread)?);
        let warm = self.authored.new_function(WARM_KERNEL, &[])?;
        // Word 0 stepped once from zero with an increment of 1.
        let (device_first_create, device_first, device_first_to_gpu, warm) =
            self.first_state(&warm, [1, 1, 1], |_| [1, 0, 0, 0])?;
        let before = self.device.allocations();
        let (first_create, first, first_to_gpu, _) =
            self.first_state(&main, FIRST_THREADGROUP, |thread| {
                products(constants, thread)
            })?;
        let allocations = since(before, self.device.allocations());
        drop(warm);
        let (_, one_thread_first, _, _) =
            self.first_state(&other, [1, 1, 1], |thread| products(one_thread, thread))?;
        let mut report = self.time_states(
            || self.device.new_compute_pipeline_state(&main, &[]),
            first,
            runs,
        )?;
        report.device_first_us = Some(device_first);
        report.device_first_create_us = Some(device_first_create);
        report.device_first_to_gpu_us = Some(device_first_to_gpu);
        report.first_create_us = Some(first_create);
        report.first_to_gpu_us = Some(first_to_gpu);
        report.one_thread_first_us = Some(one_thread_first);
        report.first_allocations = allocations;
        Ok(report)
    }

    /// [`Session::create`] of the states `make` makes, after the first, which the caller timed
    /// (`first`): `runs`' warm-up and [`STATE_CREATIONS`] timed ones, each released before the
    /// next.
    fn time_states<S>(
        &self,
        make: impl Fn() -> Result<S>,
        first: f64,
        runs: Runs,
    ) -> Result<CreateReport> {
        let once = || -> Result<f64> {
            let started = Instant::now();
            let state = make()?;
            let made = started.elapsed();
            drop(state);
            Ok(made.as_secs_f64() * 1e6)
        };
        let mut report = CreateReport {
            first_us: Some(first),
            warmup: warm_up(runs, &once)?,
            ..CreateReport::default()
        };
        time_creations(&self.device, &mut report, STATE_CREATIONS, once)?;
        Ok(report)
    }

    /// A first state of `function`, a kernel whose thread at grid position `i` writes up to 16
    /// bytes at byte `16 * i` of buffer 0 and reads a `uint` at buffer 1, made, then dispatched
    /// once, one threadgroup of `size` (one row: `size[1]` and `size[2]` are 1) with 1 at buffer
    /// 1, through to completion: the creation's wall time, the whole's, and the time from just
    /// before the dispatch's `commit` to its `GPUStartTime` on the runtime's host clock
    /// ([`ComputeDevice::host_time`]), in microseconds, and the state. Each thread's 16 bytes are
    /// checked against `want` of its index, four little-endian words.
    fn first_state(
        &self,
        function: &D::Function,
        size: [u32; 3],
        want: impl Fn(u32) -> [u32; 4],
    ) -> Result<(f64, f64, f64, D::ComputePipelineState)> {
        let threads = size[0];
        let started = Instant::now();
        let destination = self
            .device
            .new_buffer(16 * u64::from(threads), Storage::Shared)?;
        let creating = Instant::now();
        let state = self.device.new_compute_pipeline_state(function, &[])?;
        let made = creating.elapsed();
        let command_buffer = self.queue.command_buffer()?;
        let mut encoder = command_buffer.compute_command_encoder()?;
        encoder.set_compute_pipeline_state(&state)?;
        encoder.set_buffer(&destination, 0, 0)?;
        encoder.set_bytes(&1u32.to_le_bytes(), 1)?;
        encoder.dispatch_threadgroups([1, 1, 1], size.map(u64::from))?;
        encoder.end_encoding()?;
        let committed = self.device.host_time();
        command_buffer.commit()?;
        command_buffer.wait_until_completed()?;
        let whole = started.elapsed();
        let to_gpu = (command_buffer.gpu_start_time()? - committed) * 1e6;
        let contents = destination
            .contents()
            .ok_or("the first state's destination has no contents")?;
        for thread in 0..threads {
            let mut got = [0u32; 4];
            for (at, value) in got.iter_mut().enumerate() {
                let byte = 16 * thread as usize + 4 * at;
                // SAFETY: the buffer holds 16 bytes a thread and its command buffer has completed.
                let bytes = unsafe { contents.as_ptr().add(byte).cast::<[u8; 4]>().read() };
                *value = u32::from_le_bytes(bytes);
            }
            let want = want(thread);
            if got != want {
                return Err(format!(
                    "the first state's dispatch wrote {got:#x?} at thread {thread}, not {want:#x?}"
                )
                .into());
            }
        }
        let (made, whole) = (made.as_secs_f64() * 1e6, whole.as_secs_f64() * 1e6);
        Ok((made, whole, to_gpu, state))
    }
}

/// What `signed_zero_products` with the `float` constants `constants` writes for thread
/// `thread`, one round: its start (`thread & 63`, `-((thread >> 6) & 63)`, 0.5, -0.25) after the
/// FMA step, plus the products' difference of the start, `a * positive - a * negative`, as four
/// little-endian words.
fn products(constants: &[(u32, f32)], thread: u32) -> [u32; 4] {
    let factor = |index| {
        (constants.iter())
            .find(|&&(at, _)| at == index)
            .map_or(0.0, |&(_, value)| value)
    };
    let start = [
        (thread & 63) as f32,
        -(((thread >> 6) & 63) as f32),
        0.5,
        -0.25,
    ];
    start.map(|a| (a.mul_add(0.96875, 0.03125) + (0.0 + a * factor(0) - a * factor(1))).to_bits())
}

/// The allocations between two reads of [`Device::allocations`]: their count and time, and
/// the longest since the device was made.
fn since(before: Option<Waits>, after: Option<Waits>) -> Option<Waits> {
    let (before, after) = (before?, after?);
    Some(Waits {
        count: after.count - before.count,
        nanos: after.nanos - before.nanos,
        longest_nanos: after.longest_nanos,
    })
}

/// The counter of a runtime's own work on `device`: the harness's thread and the threads the
/// runtime started ([`Device::threads`]), a thread that may end before the last read among them
/// (the runtime's cache directory's removal thread); none where the runtime names no thread or the
/// kernel refuses the counter. Its events are pinned, so no flexible event, the thread's or a
/// CPU's, takes their counters, and each thread's count is held to its task clock, so one
/// that ended cannot hide a short count (`ThreadInstructions`).
fn own_threads<D: Device>(device: &D) -> Option<ThreadInstructions> {
    let runtime = device.threads();
    if runtime.is_empty() {
        return None;
    }
    let ids: Vec<u64> = this_thread().into_iter().chain(runtime).collect();
    ThreadInstructions::new(&ids).ok()
}

/// `times` timed creations on `device`, each the microseconds `once` gives, into `report`: their
/// times, their instructions, read outside the timed span and holding all of `once` (its checks
/// and the release of what it made), and the device's gauges after the 100th and the 200th. A
/// counter that refuses its count fails the row: the count would be short.
fn time_creations<D: Device>(
    device: &D,
    report: &mut CreateReport,
    times: u32,
    once: impl Fn() -> Result<f64>,
) -> Result<()> {
    let own = own_threads(device);
    report.own_counter = own.as_ref().map(ThreadInstructions::to_string);
    let own_count = || own.as_ref().map(ThreadInstructions::read).transpose();
    for run in 1..=times {
        let (retired, owned) = (instructions()?, own_count()?);
        report.create_us.push(once()?);
        if let (Some(before), Some(after)) = (owned, own_count()?) {
            report.own_instructions.push(after.saturating_sub(before));
        }
        if let (Some(before), Some(after)) = (retired, instructions()?) {
            report.instructions.push(after.saturating_sub(before));
        }
        if run == 100 || run == 200 {
            report.gauges.push((run, device.gauges()));
        }
    }
    Ok(())
}

/// [`Session::create`] of buffers on `device`.
pub(crate) fn create<D: Device>(device: &D, length: u64, runs: Runs) -> Result<CreateReport> {
    // A creation's time and its buffer, checked zero at every `stride`th byte, then written all
    // over.
    let take = |stride| -> Result<(f64, D::Buffer)> {
        let started = Instant::now();
        let buffer = device.new_buffer(length, Storage::Shared)?;
        let created = started.elapsed();
        zeroed(&buffer, length, stride)?;
        scribble(&buffer, length)?;
        Ok((created.as_secs_f64() * 1e6, buffer))
    };
    // A creation, its buffer then released.
    let once = |stride| take(stride).map(|(us, _)| us);
    // The warm-up's buffer, kept; the first take of memory for a buffer of the length beside it,
    // then the first after its release.
    let (device_first, warm) = take(4)?;
    let before = device.allocations();
    let first = once(4)?;
    let first_allocations = since(before, device.allocations());
    let again = once(4)?;
    drop(warm);
    let mut report = CreateReport {
        device_first_us: Some(device_first),
        first_create_us: Some(first),
        again_us: Some(again),
        first_allocations,
        warmup: warm_up(runs, || once(4096))?,
        ..CreateReport::default()
    };
    time_creations(device, &mut report, runs.timed, || once(4096))?;
    Ok(report)
}

/// The threadgroups of 16x16 that cover a texture (whole ones: `Plan::validate`).
fn tiles(plan: &TexturePlan) -> crate::Size {
    [u64::from(plan.width / 16), u64::from(plan.height / 16), 1]
}

/// Dispatches of the copy kernel, already set on `encoder`, moving the first `length` bytes (a
/// multiple of 16) of `from` to `to` ([`copy_dispatches`]).
fn copy<D: ComputeDevice>(
    encoder: &mut D::ComputeCommandEncoder,
    from: &D::Buffer,
    to: &D::Buffer,
    length: u64,
) -> Result<()> {
    for (offset, groups, threads) in copy_dispatches(length) {
        encoder.set_buffer(from, offset, 0)?;
        encoder.set_buffer(to, offset, 1)?;
        encoder.dispatch_threadgroups([groups, 1, 1], [threads, 1, 1])?;
    }
    Ok(())
}

/// The copy kernel's dispatches for `length` bytes (a multiple of 16), 16 bytes a thread, each
/// as `(offset, threadgroups, threads per threadgroup)`: whole threadgroups of 256 threads, as
/// many dispatches as the threadgroup count limit needs, then one threadgroup of the threads left.
/// No dispatch ends in a partial threadgroup, which not every runtime dispatches.
pub(crate) fn copy_dispatches(length: u64) -> Vec<(u64, u64, u64)> {
    let threads = length / 16;
    let whole = threads / 256;
    let mut dispatches: Vec<(u64, u64, u64)> = (0..whole)
        .step_by(COPY_GROUPS as usize)
        .map(|group| (group * 256 * 16, (whole - group).min(COPY_GROUPS), 256))
        .collect();
    if threads % 256 > 0 {
        dispatches.push((whole * 256 * 16, 1, threads % 256));
    }
    dispatches
}

/// `Ok` where the first `length` bytes of the `Shared` buffer `buffer` are zero at every
/// `stride`th byte (a multiple of 4), which no GPU work writes now.
pub fn zeroed(buffer: &impl Buffer, length: u64, stride: u64) -> Result<()> {
    let contents = buffer.contents().ok_or("a Shared buffer has no contents")?;
    for at in (0..length.saturating_sub(3)).step_by(stride as usize) {
        // SAFETY: `contents` holds the buffer's bytes, at least `length` of them (the caller's
        // length), and `at + 4` is within them; no command buffer writes them now.
        let word = unsafe {
            contents
                .as_ptr()
                .add(at as usize)
                .cast::<u32>()
                .read_unaligned()
        };
        if word != 0 {
            return Err(
                format!("a new buffer of {length} bytes holds {word:#x} at byte {at}").into(),
            );
        }
    }
    Ok(())
}

/// The first `length` bytes of the `Shared` buffer `buffer`, which no GPU work uses now, all set
/// to a byte other than zero.
fn scribble(buffer: &impl Buffer, length: u64) -> Result<()> {
    let contents = buffer.contents().ok_or("a Shared buffer has no contents")?;
    // SAFETY: `contents` holds the buffer's bytes, at least `length` of them (the caller's
    // length), and no command buffer uses them now.
    unsafe { std::ptr::write_bytes(contents.as_ptr(), 0xa5, length as usize) };
    Ok(())
}

/// `bytes` written at the start of the `Shared` buffer `buffer`, which no GPU work uses now.
fn write(buffer: &impl Buffer, bytes: &[u8]) -> Result<()> {
    let contents = buffer.contents().ok_or("a Shared buffer has no contents")?;
    // SAFETY: `contents` holds the buffer's bytes, at least `bytes.len()` of them (the plan's
    // length, `Plan::validate`), and no command buffer uses them now.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len()) };
    Ok(())
}

/// The CPU's write of `range` of `buffer` before a run: `plan`'s starting bytes there, or zero
/// where it has none, marked with `didModifyRange:` where `Managed`. The bytes are those the range
/// already holds, so a run still in flight reads the same values.
fn modify(buffer: &impl Buffer, plan: &BufferPlan, range: &Range<u64>) -> Result<()> {
    let contents = buffer
        .contents()
        .ok_or("a modified buffer has no contents")?;
    let (at, length) = (range.start as usize, (range.end - range.start) as usize);
    // SAFETY: `contents` holds the buffer's `plan.length` bytes, `range` is within them
    // (`Plan::validate`), and so it is within the starting bytes.
    unsafe {
        let to = contents.as_ptr().add(at);
        match &plan.contents {
            Some(bytes) => std::ptr::copy_nonoverlapping(bytes[at..].as_ptr(), to, length),
            None => std::ptr::write_bytes(to, 0, length),
        }
    }
    if plan.storage == Storage::Managed {
        buffer.did_modify_range(range.start, range.end - range.start)?;
    }
    Ok(())
}

/// A copy of the first `length` bytes of the `Shared` buffer `buffer`, which no GPU work writes
/// now.
fn bytes(buffer: &impl Buffer, length: u64) -> Result<Vec<u8>> {
    let contents = buffer.contents().ok_or("a Shared buffer has no contents")?;
    // SAFETY: `contents` holds the buffer's bytes, at least `length` of them (the caller's
    // length), and no command buffer writes them now.
    let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), length as usize) };
    Ok(bytes.to_vec())
}

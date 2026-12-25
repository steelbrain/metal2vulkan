//! A command buffer's times: Metal's `kernelStartTime`, `kernelEndTime`, `GPUStartTime` and
//! `GPUEndTime`, all in nanoseconds of one host clock, [`host_time`].
//!
//! Each command buffer takes a pair of timestamp queries from the device's pools ([`StampPools`])
//! as it records its first commands. Its first command buffer writes the first where its commands
//! begin; its last segment writes the second as its last command, after the copies back of the
//! images its commands wrote and its end barrier, so the pair spans all the GPU work done for it.
//! One that finds no pair, or was made to take none
//! ([`CommandQueue::untimed_command_buffer`](crate::CommandQueue::untimed_command_buffer)), runs
//! untimed. The runtime's own command buffers, which no Metal command
//! buffer is (the uploads and the Managed buffers' copy-ins), take none.
//! The GPU times are the two timestamps placed on the host clock by the device's last pairing of a
//! GPU tick with a host time ([`Calibration`]), the pairing moved earlier where it would place a
//! command buffer's end after the host time the completion thread saw it complete, and later where
//! it would place its end before its kernel end, or its start before its kernel start (before its
//! kernel end too, where all its commands went to the GPU after it). A device with clock calibration
//! (`VK_KHR_calibrated_timestamps`, else `VK_EXT_calibrated_timestamps`, whose time domains hold
//! both of [`TIME_DOMAINS`](crate::floor::TIME_DOMAINS)) pairs by reading both clocks together: as
//! the device starts, then at a completion once [`CALIBRATION_PERIOD`] has passed since the last. A
//! device without it pairs by the completion itself: the latest end timestamp of the completion
//! thread's round with the host time the thread saw the round complete, taken at its first
//! completion, then at a completion once [`CALIBRATION_PERIOD`] has passed since the last. The
//! kernel times are the host time at commit and as its last segment joined a submission, or for one
//! that presents a drawable, just before the submit calls that passed it.

use crate::counters::{Counters, Gauge, Metric};
use crate::device::{lock, Core};
use crate::fault::GpuProgress;
use crate::readback;
use ash::vk;
use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

/// No Metal counterpart: the host clock every time of a command buffer counts, its GPU times
/// included, in nanoseconds: `CLOCK_MONOTONIC` on Linux and other Unix systems,
/// `CLOCK_MONOTONIC_RAW` on macOS, and the performance counter (`QueryPerformanceCounter`) on
/// Windows, each the host time domain a device with clock calibration reads with its GPU clock
/// ([`HOST_DOMAIN`]). On macOS it counts while the system sleeps, where Metal's times
/// (`mach_absolute_time`) do not. 0 where the clock cannot be read.
pub fn host_time() -> u64 {
    #[cfg(unix)]
    {
        read_clock().unwrap_or(0)
    }
    #[cfg(windows)]
    {
        read_counter().unwrap_or(0)
    }
}

/// The host's clock now.
#[cfg(unix)]
fn read_clock() -> Option<u64> {
    #[cfg(target_os = "macos")]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC_RAW;
    #[cfg(not(target_os = "macos"))]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC;
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `now` is a valid timespec for the call to fill.
    if unsafe { libc::clock_gettime(CLOCK, &mut now) } != 0 {
        return None;
    }
    let seconds = u64::try_from(now.tv_sec).ok()?;
    let nanos = u64::try_from(now.tv_nsec).ok()?;
    Some(seconds * 1_000_000_000 + nanos)
}

/// The performance counter now, in nanoseconds of its frequency, which is fixed at boot.
#[cfg(windows)]
fn read_counter() -> Option<u64> {
    use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
    let mut ticks = 0_i64;
    // SAFETY: `ticks` is a valid value for the call to fill.
    let read = unsafe { QueryPerformanceCounter(&mut ticks) };
    host_nanos((read != 0).then(|| u64::try_from(ticks).ok()).flatten()?)
}

/// A value of [`HOST_DOMAIN`] in nanoseconds: the clock's own on Unix, the performance counter's
/// ticks at its frequency, fixed at boot, on Windows.
fn host_nanos(value: u64) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        use windows_sys::Win32::System::Performance::QueryPerformanceFrequency;
        static FREQUENCY: OnceLock<Option<u64>> = OnceLock::new();
        let frequency = FREQUENCY.get_or_init(|| {
            let mut frequency = 0_i64;
            // SAFETY: `frequency` is a valid value for the call to fill.
            let read = unsafe { QueryPerformanceFrequency(&mut frequency) };
            (read != 0)
                .then(|| u64::try_from(frequency).ok())
                .flatten()
                .filter(|&frequency| frequency > 0)
        });
        let nanos = u128::from(value) * 1_000_000_000 / u128::from((*frequency)?);
        u64::try_from(nanos).ok()
    }
    #[cfg(not(windows))]
    {
        Some(value)
    }
}

/// No Metal counterpart: the host time domain of [`host_time`]'s clock, which a device with clock
/// calibration reads together with its own (`VK_TIME_DOMAIN_DEVICE_KHR`).
#[cfg(all(unix, not(target_os = "macos")))]
pub const HOST_DOMAIN: vk::TimeDomainKHR = vk::TimeDomainKHR::CLOCK_MONOTONIC;
/// No Metal counterpart: the host time domain of [`host_time`]'s clock, which a device with clock
/// calibration reads together with its own (`VK_TIME_DOMAIN_DEVICE_KHR`).
#[cfg(target_os = "macos")]
pub const HOST_DOMAIN: vk::TimeDomainKHR = vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW;
/// No Metal counterpart: the host time domain of [`host_time`]'s clock, which a device with clock
/// calibration reads together with its own (`VK_TIME_DOMAIN_DEVICE_KHR`).
#[cfg(windows)]
pub const HOST_DOMAIN: vk::TimeDomainKHR = vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER;

/// How long the completion thread places GPU times by one pairing ([`Calibration`]): once this
/// much has passed since the last, the next completion takes another before it places them.
pub(crate) const CALIBRATION_PERIOD: u64 = 100_000_000;

/// A command buffer's times in nanoseconds of [`host_time`], each 0 until known.
#[derive(Clone, Copy, Default)]
pub(crate) struct Times {
    pub(crate) kernel_start: u64,
    pub(crate) kernel_end: u64,
    pub(crate) gpu_start: u64,
    pub(crate) gpu_end: u64,
}

/// The device's timestamp facts: what a tick is, and which bits count.
#[derive(Clone, Copy)]
pub(crate) struct Ticks {
    /// `timestampPeriod`: nanoseconds per tick.
    period: f64,
    /// The queue family's `timestampValidBits`, as a mask.
    mask: u64,
}

impl Ticks {
    pub(crate) fn new(period: f32, valid_bits: u32) -> Ticks {
        Ticks {
            period: f64::from(period),
            mask: u64::MAX >> (64 - valid_bits.clamp(1, 64)),
        }
    }

    /// Nanoseconds from timestamp `start` to `end`, to the nearest whole one, 0 where `end` is
    /// the earlier.
    pub(crate) fn span(&self, start: u64, end: u64) -> u64 {
        self.nanos(start, end).round() as u64
    }

    /// Nanoseconds from timestamp `from` to `to`, negative where `to` is the earlier, within the
    /// valid bits: exact across the counter's wrap for two timestamps less than half its range
    /// apart.
    pub(crate) fn nanos(&self, from: u64, to: u64) -> f64 {
        let ahead = to.wrapping_sub(from) & self.mask;
        if ahead <= self.mask / 2 {
            ahead as f64 * self.period
        } else {
            -((from.wrapping_sub(to) & self.mask) as f64 * self.period)
        }
    }

    /// The latest of `stamps`, each less than half the valid bits' range from the others; none of
    /// none.
    fn latest(&self, stamps: impl IntoIterator<Item = u64>) -> Option<u64> {
        (stamps.into_iter()).reduce(|latest, stamp| match self.nanos(latest, stamp) > 0.0 {
            true => stamp,
            false => latest,
        })
    }
}

/// For the tests: one pair of timestamps the completion thread read as it retired their command
/// buffer, in the GPU's raw ticks ([`Ticks`]).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stamped {
    pub(crate) start: u64,
    pub(crate) end: u64,
}

/// The device's commands of the clock calibration extension the floor chose
/// (`floor::CALIBRATED_TIMESTAMP_EXTENSIONS`): the KHR, else the EXT it was promoted from, whose
/// commands and structures are the KHR's.
pub(crate) enum CalibratedTimestamps {
    Khr(ash::khr::calibrated_timestamps::Device),
    Ext(ash::ext::calibrated_timestamps::Device),
}

impl CalibratedTimestamps {
    /// The commands of the calibration extension among `enabled`, the extensions `device` was
    /// made with, or none where it holds neither.
    pub(crate) fn load(
        instance: &ash::Instance,
        device: &ash::Device,
        enabled: &[&std::ffi::CStr],
    ) -> Option<CalibratedTimestamps> {
        if enabled.contains(&ash::khr::calibrated_timestamps::NAME) {
            let khr = ash::khr::calibrated_timestamps::Device::new(instance, device);
            Some(CalibratedTimestamps::Khr(khr))
        } else if enabled.contains(&ash::ext::calibrated_timestamps::NAME) {
            let ext = ash::ext::calibrated_timestamps::Device::new(instance, device);
            Some(CalibratedTimestamps::Ext(ext))
        } else {
            None
        }
    }

    /// For the device tests: the extension's name.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn name(&self) -> &'static std::ffi::CStr {
        match self {
            CalibratedTimestamps::Khr(_) => ash::khr::calibrated_timestamps::NAME,
            CalibratedTimestamps::Ext(_) => ash::ext::calibrated_timestamps::NAME,
        }
    }

    /// Reads the clocks `infos` name in one call.
    ///
    /// # Safety
    ///
    /// The device calibrates every domain `infos` names.
    unsafe fn read(
        &self,
        infos: &[vk::CalibratedTimestampInfoKHR<'_>],
    ) -> ash::prelude::VkResult<(Vec<u64>, u64)> {
        // SAFETY: by the caller.
        unsafe {
            match self {
                CalibratedTimestamps::Khr(khr) => khr.get_calibrated_timestamps(infos),
                CalibratedTimestamps::Ext(ext) => ext.get_calibrated_timestamps(infos),
            }
        }
    }
}

/// A pairing of the GPU's clock with the host's: a device tick and the host nanoseconds taken for
/// the same moment. A device with clock calibration reads both clocks together ([`read`]); one
/// without pairs a completion's latest end timestamp with the host time the completion thread saw
/// it ([`seen`]), which is no earlier than the tick's moment. Either moves as it places
/// ([`place`]).
///
/// [`read`]: Calibration::read
/// [`seen`]: Calibration::seen
/// [`place`]: Calibration::place
#[derive(Clone, Copy)]
pub(crate) struct Calibration {
    pub(crate) tick: u64,
    pub(crate) host: u64,
    /// The host time it was taken at, which no placement moves: its period runs from here
    /// ([`due`](Self::due)).
    pub(crate) taken: u64,
}

impl Calibration {
    /// Reads the two clocks in one call, counted ([`Metrics::calibrations`]), a pairing taken as
    /// the call begins, or none where the device has no clock calibration or the call fails.
    ///
    /// [`Metrics::calibrations`]: crate::Metrics::calibrations
    pub(crate) fn read(core: &Core) -> Option<Calibration> {
        let calibrated = core.calibrated.as_ref()?;
        let infos = [
            vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
            vk::CalibratedTimestampInfoKHR::default().time_domain(HOST_DOMAIN),
        ];
        // The call's own time, counted with it (`Metrics::calibrations`): two clock reads.
        let began = host_time();
        // SAFETY: the device was made with the extension, which the floor chose where its time
        // domains hold both (`floor::TIME_DOMAINS`).
        let read = unsafe { calibrated.read(&infos) };
        core.counters.calibrated(host_time().saturating_sub(began));
        let (values, _) = read.ok()?;
        let host = host_nanos(values[1])?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let host = host.saturating_add_signed(
            core.stands
                .calibration_shift
                .load(std::sync::atomic::Ordering::Relaxed),
        );
        Some(Calibration {
            tick: values[0],
            host,
            taken: began,
        })
    }

    /// The pairing of a device without clock calibration, taken at a completion: the latest of
    /// `ends`, the end timestamps of the command buffers the completion thread's round retires,
    /// with `seen`, the host time the thread saw the round complete, which no end of the round
    /// passes, taken at host time `taken`. Counted ([`Metrics::completion_pairings`]); none where
    /// the round holds no end.
    ///
    /// [`Metrics::completion_pairings`]: crate::Metrics::completion_pairings
    pub(crate) fn seen(
        core: &Core,
        ends: impl IntoIterator<Item = u64>,
        seen: u64,
        taken: u64,
    ) -> Option<Calibration> {
        let tick = core.ticks.latest(ends)?;
        core.counters.count(Metric::CompletionPairings);
        Some(Calibration {
            tick,
            host: seen,
            taken,
        })
    }

    /// Whether a completion at host time `now` takes another pairing in its place: once
    /// [`CALIBRATION_PERIOD`] has passed since it was taken, wherever a placement moved it.
    pub(crate) fn due(&self, now: u64) -> bool {
        now.saturating_sub(self.taken) >= CALIBRATION_PERIOD
    }

    /// Before the command buffers of a round of several are placed ([`place`](Self::place)): moves
    /// the pairing's host time earlier where it would place the latest of `ends`, their end
    /// timestamps, after `seen`, the host time the completion thread saw them all complete. Every
    /// end of the round then lies no later than `seen`, so no placement of the round moves the
    /// pairing earlier again, and its command buffers keep on the host's clock the order and the
    /// gaps they had on the GPU's.
    pub(crate) fn bound(&mut self, ticks: &Ticks, ends: impl IntoIterator<Item = u64>, seen: u64) {
        let Some(latest) = ticks.latest(ends) else {
            return;
        };
        let placed = self.at(ticks, latest);
        self.host = (self.host + seen.min(placed)).saturating_sub(placed);
    }

    /// The host times of a command buffer's two timestamps, apart by the ticks' own span
    /// ([`Ticks::span`]), between `from`, the earliest host time its commands can have begun
    /// (`complete::Retiree::earliest_start`, by its kernel times), and `seen`, the host time the
    /// completion thread saw it complete. Where its end would fall after `seen`, the pairing's
    /// host time moves earlier by that excess, and where its start would fall before `from`,
    /// later by that deficit, for this placement and every later one, so the two move together.
    /// A pairing's host time is late where the driver reads it after the GPU's tick (Mesa's
    /// drivers read the domains in turn, in the order asked, the GPU's first) or where it is a
    /// completion seen after its end ([`seen`](Self::seen)), and each completion bounds it from
    /// above. It is early where the host's clock is read before the GPU's tick, or where the
    /// GPU's clock runs slow against the host's since the pairing, and each `from` bounds it from
    /// below: none of a command buffer's work goes to the GPU before its commit, or before its
    /// queue's command buffer before it is scheduled, and the last of it goes after its kernel
    /// end. So a move only takes it toward the moment of the tick. A command buffer placed before
    /// a move keeps its times: one of a later round placed after a move earlier of more than the
    /// gap between the two starts before the earlier one's end ([`bound`](Self::bound) makes a
    /// round's move before any of it is placed). A span longer than the host time from `from` to
    /// `seen`, which no run between the two can take on the host's clock, fits neither bound: its
    /// start is `from` and its end `seen`. A float-to-integer cast saturates at 0.
    pub(crate) fn place(
        &mut self,
        ticks: &Ticks,
        (start, end): (u64, u64),
        (from, seen): (u64, u64),
    ) -> (u64, u64) {
        let span = ticks.span(start, end);
        let placed = self.at(ticks, start);
        let start = placed.min(seen.saturating_sub(span)).max(from);
        self.host = (self.host + start).saturating_sub(placed);
        (start, (start + span).min(seen.max(start)))
    }

    /// The host time of timestamp `tick` by this calibration as it stands, which moves nothing. To
    /// the nearest whole nanosecond.
    pub(crate) fn at(&self, ticks: &Ticks, tick: u64) -> u64 {
        (self.host as f64 + ticks.nanos(self.tick, tick)).round() as u64
    }
}

/// How many of the latest GPU spans the completion thread keeps ([`Spans`]): more than the
/// command buffers of a queue's three submissions in flight at sixteen each.
pub(crate) const SPANS_KEPT: usize = 128;

/// The completion thread's latest GPU spans on the host clock, of the command buffers it retired
/// with both timestamps, those that meet merged into one: in order, apart from each other, the
/// latest [`SPANS_KEPT`] of them, in one allocation made with it.
pub(crate) struct Spans(VecDeque<(u64, u64)>);

impl Spans {
    pub(crate) fn new() -> Spans {
        Spans(VecDeque::with_capacity(SPANS_KEPT))
    }

    /// One more span, from `start` to `end`, merged with those it meets, which are the last ones
    /// where spans come in the order they end; one of no length is not kept.
    pub(crate) fn push(&mut self, (mut start, mut end): (u64, u64)) {
        if end <= start {
            return;
        }
        let spans = &mut self.0;
        let mut after = spans.len();
        while after > 0 && spans[after - 1].0 > end {
            after -= 1;
        }
        let mut at = after;
        while at > 0 && spans[at - 1].1 >= start {
            at -= 1;
            start = start.min(spans[at].0);
            end = end.max(spans[at].1);
        }
        if at < after {
            spans[at] = (start, end);
            spans.drain(at + 1..after);
            return;
        }
        if spans.len() == SPANS_KEPT {
            if at == 0 {
                return;
            }
            spans.pop_front();
            at -= 1;
        }
        spans.insert(at, (start, end));
    }

    /// The nanoseconds from `from` to `to` that lie under any span kept
    /// (`Metrics::scheduled_to_gpu_start_behind_nanos`): from the latest span back to the last
    /// that ends by `from`.
    pub(crate) fn covered(&self, from: u64, to: u64) -> u64 {
        (self.0.iter().rev())
            .take_while(|&&(_, end)| end > from)
            .map(|&(start, end)| end.min(to).saturating_sub(start.max(from)))
            .sum()
    }
}

/// The queries of one of the device's timestamp pools: those of 1,365 command buffers. Neither
/// a pool's most queries nor the most pools a device makes is a Vulkan query; the smallest met is
/// this many a pool (Mesa's Apple-GPU driver, whose pools are Metal counter heaps of at most 4,096
/// entries, at most 32 of them live in a process).
pub(crate) const POOL_QUERIES: u32 = 4096;

/// A command buffer's timestamp queries: its start at `first`, its end at the next, and, behind
/// every pair of the pool ([`ahead_query`](Self::ahead_query)), the start of the copies that go
/// ahead of its first segment, where it has any (`crate::joined`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pair {
    pub(crate) pool: vk::QueryPool,
    pub(crate) first: u32,
    /// The command buffer's start is its third query's: its first segment's copies wrote it.
    pub(crate) ahead: bool,
    /// Its command buffer was in flight at the loss, whose record reads its queries on the thread
    /// that met the loss ([`written`](Self::written)): nothing resets them, and it stays out of the
    /// free pairs to the device's teardown.
    pub(crate) at_loss: bool,
}

/// The command buffers a pool holds queries for: a pair each, side by side from the pool's first,
/// then a third each.
const POOL_PAIRS: u32 = POOL_QUERIES / 3;

impl Pair {
    /// The query of the start of the copies that go ahead of its command buffer's first segment.
    pub(crate) fn ahead_query(self) -> u32 {
        2 * POOL_PAIRS + self.first / 2
    }

    /// Its two timestamps, read once its command buffer's submission signalled: none where they
    /// read as not available ([`readback::timestamps`]), each such read counted
    /// (`Metrics::stamps_not_available`).
    ///
    /// # Safety
    ///
    /// The pair's pool is `device`'s, and no other thread resets its two queries while it reads.
    pub(crate) unsafe fn times(
        self,
        device: &ash::Device,
        counters: &Counters,
    ) -> Option<(u64, u64)> {
        // SAFETY: by the caller.
        let read = unsafe {
            readback::timestamps(
                device,
                self.pool,
                self.first,
                self.ahead.then(|| self.ahead_query()),
            )
        };
        if read.is_none() {
            counters.count(Metric::StampsNotAvailable);
        }
        read
    }

    /// How far the GPU came in its command buffer, in flight at a loss, by which of its timestamps
    /// are written ([`readback::written`]). Err: the driver's answer, where it gave none.
    pub(crate) fn written(self, core: &Core) -> Result<GpuProgress, vk::Result> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let stand = core.stands.loss_read();
        #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
        let stand = None;
        let read = stand.unwrap_or_else(|| {
            let ahead = self.ahead.then(|| self.ahead_query());
            // SAFETY: the pair's pool is the device's, and nothing resets the queries of a pair
            // read at the loss ([`recycle`]).
            unsafe { readback::written(&core.device, self.pool, self.first, ahead) }
        });
        read.map(|written| match written {
            (_, true) => GpuProgress::Ended,
            (true, false) => GpuProgress::Begun,
            (false, false) => GpuProgress::NotBegun,
        })
    }
}

/// The device's timestamp pools, which every queue's command buffers take their pairs from: made
/// on demand, [`POOL_QUERIES`] queries each, kept until the device's teardown, so their count is
/// the most command buffers ever timed at once over 1,365. A pair given back is taken again before
/// any of a pool not yet taken, and a new pool is made only once every pair is taken. A command
/// buffer that finds no pair free where the device refuses a pool runs untimed
/// (`Metrics::untimed_command_buffers`), and so does each after it for [`REFUSED_PERIOD`]; the
/// next asks the device again.
pub(crate) struct StampPools {
    state: Mutex<PoolsState>,
    /// For the device tests: how many more makings of a pool the device refuses.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail: std::sync::atomic::AtomicU32,
}

/// How long after the device refused a timestamp pool none is asked for: a driver at a limit of its
/// own refuses each, so that its refusal costs a call a second, not one a command buffer.
pub(crate) const REFUSED_PERIOD: u64 = 1_000_000_000;

#[derive(Default)]
struct PoolsState {
    pools: Vec<vk::QueryPool>,
    /// The pairs given back, every query of each reset.
    free: Vec<Pair>,
    /// The pairs of the newest pool below it have been taken.
    next: u32,
    /// The host time ([`host_time`]) at which the device last refused a pool.
    refused: Option<u64>,
}

impl StampPools {
    pub(crate) fn new() -> StampPools {
        StampPools {
            state: Mutex::new(PoolsState::default()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// A free pair, both its queries reset: one given back, else the next of the newest pool, else
    /// the first of a new pool; `None` where every pair is taken and the device refuses a pool, or
    /// refused one within [`REFUSED_PERIOD`]. A new pool is counted ([`Gauge::TimestampPools`]).
    pub(crate) fn take(&self, device: &ash::Device, counters: &Counters) -> Option<Pair> {
        let mut state = lock(&self.state);
        if let Some(pair) = state.free.pop() {
            return Some(pair);
        }
        if let Some(&pool) = state.pools.last() {
            if state.next < POOL_PAIRS {
                let first = state.next * 2;
                state.next += 1;
                return Some(Pair {
                    pool,
                    first,
                    ahead: false,
                    at_loss: false,
                });
            }
        }
        if (state.refused).is_some_and(|at| host_time().saturating_sub(at) < REFUSED_PERIOD) {
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(POOL_QUERIES);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if crate::record::fails(&self.fail) {
            state.refused = Some(host_time());
            return None;
        }
        // SAFETY: the info is complete.
        let Ok(pool) = (unsafe { device.create_query_pool(&info, None) }) else {
            state.refused = Some(host_time());
            return None;
        };
        reset(device, pool, 0, POOL_QUERIES);
        counters.rise(Gauge::TimestampPools);
        state.pools.push(pool);
        state.next = 1;
        Some(Pair {
            pool,
            first: 0,
            ahead: false,
            at_loss: false,
        })
    }

    /// Gives back `pair`, both its queries reset.
    pub(crate) fn give_back(&self, pair: Pair) {
        let pair = Pair {
            ahead: false,
            ..pair
        };
        lock(&self.state).free.push(pair);
    }

    /// For the device tests: how many pairs [`take`](Self::take) has carved from its pools.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn carved(&self) -> u64 {
        let state = lock(&self.state);
        let full = state.pools.len().saturating_sub(1) as u64;
        full * u64::from(POOL_PAIRS) + u64::from(state.next)
    }

    /// At the device's teardown, once it is idle: destroys every pool.
    pub(crate) fn destroy(&mut self, device: &ash::Device, counters: &Counters) {
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        for pool in state.pools.drain(..) {
            // SAFETY: the device is idle, and no call reads the pool.
            unsafe { device.destroy_query_pool(pool, None) };
            counters.fall(Gauge::TimestampPools);
        }
        state.free.clear();
    }
}

/// Resets `count` queries from `first` on the host (`hostQueryReset`, in the floor): every query
/// as the pool is made, and as a command buffer retires, those of its pair that a submission
/// wrote, so a free pair's queries are always reset. A reset happens before any later
/// submission that names them ("anything that happened-before" `vkQueueSubmit2` is in its first
/// synchronization scope), so no command buffer the GPU runs resets a query. A query no
/// submission wrote (its command buffer ended or was dropped before its commands went, or its
/// submission withdrew it, `Pending::stamps_written`) is still reset, so it is not reset again:
/// the validation layer (Vulkan SDK 1.4.363) reports a reset of a query not available while other
/// work naming the pool is pending.
pub(crate) fn reset(device: &ash::Device, pool: vk::QueryPool, first: u32, count: u32) {
    if count == 0 {
        return;
    }
    // SAFETY: the device enables `hostQueryReset`; the queries are in the pool; no submitted
    // command that names them is pending (the pool is new, or the command buffer that wrote them
    // retired), and their readback, on the thread that resets them, finished first.
    unsafe { device.reset_query_pool(pool, first, count) };
}

/// Records, at the start of a command buffer's first `VkCommandBuffer`, its start timestamp. Its
/// two queries are reset: a free pair's always are ([`reset`]).
pub(crate) fn write_start(
    device: &ash::Device,
    command: vk::CommandBuffer,
    pool: vk::QueryPool,
    first: u32,
) {
    // SAFETY: the buffer is recording outside any render pass; the query is in the pool and was
    // reset on the host before any submission of it.
    unsafe {
        device.cmd_write_timestamp2(command, vk::PipelineStageFlags2::TOP_OF_PIPE, pool, first);
    }
}

/// Records the end timestamp: written once every earlier command of the queue has completed
/// (`vkCmdWriteTimestamp2`'s first synchronization scope is every command earlier in submission
/// order, at its stage, and in a first scope the bottom-of-pipe stage is every stage).
pub(crate) fn write_end(
    device: &ash::Device,
    command: vk::CommandBuffer,
    pool: vk::QueryPool,
    first: u32,
) {
    // SAFETY: the buffer is recording, and the query is in the pool and was reset on the host
    // before any submission of it.
    unsafe {
        device.cmd_write_timestamp2(
            command,
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            pool,
            first + 1,
        )
    };
}

/// Gives back `pair`, the first `count` of its queries reset first ([`reset`]): a retired command
/// buffer's once its round's handlers returned (`complete::Recycle`), or an unsent one's.
///
/// One a loss's record reads stays as it is ([`Pair::at_loss`]).
pub(crate) fn recycle(core: &Core, pair: Pair, count: u32) {
    if pair.at_loss {
        return;
    }
    reset(&core.device, pair.pool, pair.first, count);
    // Written in the submission that wrote the first.
    if pair.ahead && count > 0 {
        reset(&core.device, pair.pool, pair.ahead_query(), 1);
    }
    core.stamps.give_back(pair);
}

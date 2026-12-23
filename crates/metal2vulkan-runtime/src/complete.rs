//! The completion thread: it retires command buffers and uploads as the GPU completes them, runs
//! their completed handlers, follows the event signals it submitted and runs listeners, and ends
//! the work in flight at a loss.
//!
//! **What a value seen on the host means.** A retirement, a host read of bytes the GPU wrote, a
//! value the guest sees that a GPU signal raised, and a free are gated by a host wait on the
//! semaphore's value (`vkWaitSemaphores`, a timeout of 0 allowed), never by a counter read
//! (`vkGetSemaphoreCounterValue`) alone; the counter read may find which value to confirm. The
//! Vulkan specification states an execution dependency for waiting on a fence, by
//! `vkWaitForFences` or by polling `vkGetFenceStatus` (Fences, 7.3), and for a semaphore names
//! the host's wait alone: the semaphores' overview (7.4) has them "insert a dependency ... between
//! a queue operation and the host", and the memory model's System-Synchronizes-With note lists
//! "signal operations happening before host operations that wait on them". Host Operations on
//! Semaphores (7.4.4) carries no "defines an execution dependency" sentence. Once a wait has seen
//! a value, the Queue Operation section (3.2.1) gives what came before its signal: "Before a
//! fence or semaphore is signaled, it is guaranteed that any previously submitted queue
//! operations have completed execution, and that memory writes from those queue operations are
//! available to future queue operations."
//!
//! Host visibility does not come from the semaphore: it comes from the barrier `record::end`
//! records at the end of each segment that writes Shared memory or signals an event
//! (`Reach::Host`, whose second scope is `ALL_COMMANDS | HOST` with `HOST_READ` among its
//! accesses). After it, host-coherent memory holds the writes for the host, and where the Shared
//! memory type is not host-coherent, the flush then invalidate of `crate::coherence` makes them
//! visible.
//!
//! **What a lost device's semaphores say.** Vulkan lets a host wait on a lost device answer
//! success (Lost Device: "a return value of VK_ERROR_DEVICE_LOST is equivalent to VK_SUCCESS"), and
//! a driver was seen to read 2^64-1 from the counter of a lost device's timeline. So a value above
//! the highest one a submission was given is no progress: it is a lost device ([`judge`]), and
//! what it would complete ends with the loss. A round that reads the counter judges what it read.
//! One that finds a single value in flight makes no call but the wait: it reads the counter only
//! where a command buffer the wait reported complete lacks the timestamps its work writes.

use crate::capture::CopyIn;
use crate::command::{self, CbInner, CommandBufferError, DeviceLoss, Gpu, Handlers, Pending};
use crate::counters::{Gauge, Metric, HANDLER_STEPS};
use crate::device::{lock, Core};
use crate::error::Error;
use crate::event::{self, EventInner, Listener};
use crate::fault::{self, FaultRange, LossTiming, Timed};
use crate::queue::QueueInner;
use crate::record::Recorder;
use crate::submit::{Ended, Finished, Unsignalled, Upload};
use crate::times::{self, Calibration, OwnEnd, Spans, Spent};
use ash::vk;
use std::collections::VecDeque;
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How long [`Done::wait`] waits on the GPU at a time before it checks for a loss, how long
/// [`wait_through`] pauses after a failed call before it calls again, and how long a submission
/// or a recording that failed for want of memory waits for the block-maker thread's frees before
/// its retry (`crate::submit`, `crate::record`).
pub(crate) const LOSS_POLL: Duration = Duration::from_millis(100);

/// Calls `wait`, a host wait on what the GPU has pending, again until it succeeds or the driver
/// answers it `VK_ERROR_DEVICE_LOST`, after which nothing is pending (Lost Device: "a return value
/// of VK_ERROR_DEVICE_LOST is equivalent to VK_SUCCESS"). A failure for want of memory, or
/// `VK_ERROR_UNKNOWN`, says nothing of what is pending, whatever loss the runtime has met: a loss
/// it only learned of (a submission's failure for want of memory, the consumer's report) leaves
/// the driver running what it was given. So the next call comes [`LOSS_POLL`] later. A failure
/// that lasts on a live device waits as long as it lasts; on a lost device, the driver answers
/// each wait with success or `VK_ERROR_DEVICE_LOST` in finite time (Lost Device).
pub(crate) fn wait_through(core: &Core, mut wait: impl FnMut() -> Result<(), vk::Result>) {
    loop {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let failed = (core.fail_waits)
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
        let failed = false;
        let _ = core;
        let result = match failed {
            true => Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            false => wait(),
        };
        match result {
            Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => return,
            Err(_) => std::thread::sleep(LOSS_POLL),
        }
    }
}

/// The completion side: what the completion thread has to do, and its two timeline semaphores.
pub(crate) struct Done {
    state: Mutex<DoneState>,
    /// Wakes the completion thread while it waits on the host.
    changed: Condvar,
    /// Each batch signals its value when it completes.
    pub(crate) progress: vk::Semaphore,
    /// The host signals it to wake the completion thread from a GPU wait.
    wake: vk::Semaphore,
    /// The highest progress value the completion thread has seen reached, or, at a loss, that
    /// the lost device's idle wait covered.
    completed: AtomicU64,
    /// The highest progress value a submission was given, stored before its `vkQueueSubmit2`
    /// ([`Done::submitting`]). It stays where that call failed or its work was withdrawn, so it
    /// can be above every value the GPU was given to signal, never below one: [`judge`] is then
    /// the more lenient, and takes no live device for a lost one.
    submitted: AtomicU64,
    /// For the device tests: the step of its round the completion thread last entered
    /// ([`Done::enter`], [`Done::stall`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    step: Mutex<String>,
}

struct DoneState {
    /// Work submitted, by progress value: each retires once the progress semaphore reaches it.
    flight: VecDeque<Retiree>,
    /// Command buffers that ended without anything in flight: they retire at once.
    ended: Vec<Retiree>,
    /// Events with submitted signals the completion thread has not yet seen.
    watched: Vec<Arc<EventInner>>,
    /// Events whose listeners a host value may reach.
    fire: Vec<Arc<EventInner>>,
    waiting: Waiting,
    /// The wake semaphore's last value.
    woken: u64,
    /// A wake whose signal failed, which the next wake delivers ([`Done::wake`]); cleared as the
    /// thread next reads the state.
    owed: bool,
    stop: bool,
    lost: bool,
    /// The command buffers in flight: submitted, whole or in part, and not yet seen complete, each
    /// an [`Item::Command`] of `flight`. One per command buffer, whatever its parts.
    cbs_in_flight: u64,
    /// The host time of the last round that saw work complete, the round's `seen_at`, with the
    /// command buffers in flight once it took what completed from `flight`
    /// ([`Done::loss_timing`]).
    last_reached: Option<(u64, u64)>,
    /// What the completion side read as it learned of the device's first loss
    /// ([`Done::loss_timing`]), read once.
    loss: Option<AtLoss>,
    /// For the device tests: the values the completion thread's last GPU wait waits for, in its
    /// order: the progress semaphore's where it waits for it, each watched event's next pending
    /// signal's count, then the wake semaphore's ([`Done::stall`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    waits_for: Vec<u64>,
}

/// Where the completion thread waits.
#[derive(Clone, Copy)]
enum Waiting {
    /// It does not: it reads the state before it next waits.
    Not,
    /// On the host, for a change of the state.
    Host,
    /// On the GPU; `progress` where it waits for the progress semaphore too, so that more work in
    /// flight needs no wake.
    Gpu { progress: bool },
}

struct Retiree {
    value: u64,
    /// Of a held group's submission ([`Sent::held`]): its last progress value, which its members
    /// share where it goes member by member, each with a value of its own.
    held: Option<u64>,
    /// Its submission's progress value. A member of a group sent member by member that retires
    /// before it, at a value of its own, feeds its queue's expected run only as that value
    /// retires, as it would with one signal for the group ([`Completion::expects`]).
    last: u64,
    /// In flight at a loss ([`Retiree::lost`]): nothing of it is read.
    lost: bool,
    item: Item,
}

/// A submission passed to `vkQueueSubmit2`: its progress value, and whether it is a group its
/// queue held without room that goes because a completion left room (`Metrics::held_starts`).
pub(crate) struct Sent {
    pub(crate) value: u64,
    pub(crate) held: bool,
}

enum Item {
    Command {
        cb: Arc<CbInner>,
        gpu: Box<Gpu>,
        handlers: Handlers,
        error: Option<CommandBufferError>,
        /// How many of its two queries a submission wrote.
        written: u32,
    },
    Upload(Box<Upload>),
    /// A Managed buffer's copy-in the submission took (`crate::capture`).
    CopyIn(CopyIn),
    /// A submission with nothing else that retires: a part of a command buffer that goes at an
    /// event's signal before its last part (`crate::submit`). Its queue counts it in flight, so
    /// its completion can leave the room the rest of that command buffer waits for
    /// (`crate::submit::room`), which the submit thread learns only from a completion this thread
    /// sees ([`Work::completed`](crate::submit::Work::completed)).
    Part,
}

impl Done {
    /// Waits until the progress semaphore reaches `value`, a value [`Work::flush`] gave: once
    /// what that batch carries has completed.
    ///
    /// `vkWaitSemaphores` fails for want of memory or with `VK_ERROR_UNKNOWN`, which say nothing
    /// of the batch: it stays pending, and what it carries may still write after the call
    /// returns. Such a call is made again ([`wait_through`]) until it succeeds or the driver
    /// answers `VK_ERROR_DEVICE_LOST`, so no caller returns while that batch may still run on a
    /// live device: a restoring make's write-back of the host's bytes among them
    /// (`crate::texture`), and a read's copy into its staging span. A lasting failure on a live
    /// device so waits.
    ///
    /// After a loss the batch's signal may never come: its submission may have failed, or never
    /// been made. A loss the runtime only learned of (a submission's failure for want of memory,
    /// the consumer's report) leaves the driver running what it was given, so the loss alone ends
    /// no wait. Once the submit thread has ended its work at the loss
    /// ([`WorkState::never_signals`]), nothing more is submitted, and once the device's idle wait
    /// returns as its driver answers it ([`Core::wait_idle`], at once on a lost device), nothing
    /// of the batch runs: the wait ends then, as the batch's completion where the semaphore
    /// reached `value`, else as the loss. A batch that a stop came before is never submitted, and
    /// its wait ends once the submit thread has ended.
    ///
    /// A lost device may answer the wait with success, so the counter is read once behind it: one
    /// that reads as a lost device's ([`Done::read`]) ends the wait as the loss.
    ///
    /// Err: [`Error::Vulkan`] (`VK_ERROR_DEVICE_LOST`) where the device is lost first;
    /// [`Error::Quiesced`] where it stopped first, not lost, and the batch was never submitted.
    ///
    /// [`Work::flush`]: crate::submit::Work::flush
    /// [`WorkState::never_signals`]: crate::submit::WorkState::never_signals
    pub(crate) fn wait(&self, core: &Core, value: u64) -> Result<(), Error> {
        let semaphores = [self.progress];
        let values = [value];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let (mut reached, mut stopped) = (false, false);
        let answer = |reached: &mut bool, by: bool| {
            *reached = by && self.lost_by_value(core).is_none();
            match *reached {
                true => Ok(()),
                false => Err(vk::Result::ERROR_DEVICE_LOST),
            }
        };
        wait_through(core, || loop {
            // SAFETY: the progress semaphore is the device's, live while the core is.
            match unsafe {
                core.device
                    .wait_semaphores(&wait, LOSS_POLL.as_nanos() as u64)
            } {
                Ok(()) => return answer(&mut reached, true),
                Err(vk::Result::TIMEOUT) => {
                    let never = core.work.lock().never_signals(value);
                    match never {
                        None => {}
                        // Nothing more is submitted: once the device is idle as its driver answers,
                        // nothing of the batch runs.
                        Some(Unsignalled::Lost) => {
                            core.wait_idle();
                            let by =
                                matches!(reached_by_wait(core, self.progress, value), Ok(true));
                            return answer(&mut reached, by);
                        }
                        Some(Unsignalled::Stopped) => {
                            stopped = true;
                            return Ok(());
                        }
                    }
                }
                Err(result) => return Err(result),
            }
        });
        match (reached, stopped) {
            (true, _) => Ok(()),
            (false, true) => Err(Error::Quiesced),
            (false, false) => Err(Error::Vulkan {
                call: "vkWaitSemaphores",
                result: vk::Result::ERROR_DEVICE_LOST,
            }),
        }
    }

    /// Makes the two semaphores.
    ///
    /// # Safety
    ///
    /// `device` is live.
    pub(crate) unsafe fn new(device: &ash::Device) -> Result<Done, Error> {
        let progress = event::timeline(device)?;
        let wake = event::timeline(device).inspect_err(|_| {
            // SAFETY: the semaphore is unused.
            unsafe { device.destroy_semaphore(progress, None) };
        })?;
        Ok(Done {
            state: Mutex::new(DoneState {
                flight: VecDeque::new(),
                ended: Vec::new(),
                watched: Vec::new(),
                fire: Vec::new(),
                waiting: Waiting::Not,
                woken: 0,
                owed: false,
                stop: false,
                lost: false,
                cbs_in_flight: 0,
                last_reached: None,
                loss: None,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                waits_for: Vec::new(),
            }),
            changed: Condvar::new(),
            progress,
            wake,
            completed: AtomicU64::new(0),
            submitted: AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            step: Mutex::new("none yet".to_owned()),
        })
    }

    /// Destroys the semaphores.
    ///
    /// # Safety
    ///
    /// No pending work names them.
    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: the caller's contract.
        unsafe {
            device.destroy_semaphore(self.progress, None);
            device.destroy_semaphore(self.wake, None);
        }
    }

    fn lock(&self) -> MutexGuard<'_, DoneState> {
        lock(&self.state)
    }

    /// The highest progress value the completion thread has seen reached, or, at a loss, that
    /// the lost device's idle wait covered.
    pub(crate) fn completed(&self) -> u64 {
        self.completed.load(Ordering::SeqCst)
    }

    /// From the submit thread, before the `vkQueueSubmit2` calls that signal the progress semaphore
    /// up to `value`: no value the GPU signals is above the highest given here.
    pub(crate) fn submitting(&self, value: u64) {
        self.submitted.store(value, Ordering::Release);
    }

    /// The progress semaphore's counter, a value a submission was given ([`judge`]).
    ///
    /// Err: the loss a failed read names, or the lost device a value above every submission's is.
    fn read(&self, core: &Core) -> Result<u64, DeviceLoss> {
        let read =
            counter(core, self.progress).map_err(DeviceLoss::of("vkGetSemaphoreCounterValue"))?;
        // The counter is read before the highest value submitted, which was stored before the GPU
        // had the work that signals it: a value read is never above it on a live device.
        fence(Ordering::Acquire);
        judge(self.submitted.load(Ordering::Relaxed), read)
    }

    /// The loss of a device whose progress semaphore reads as a lost device's, or whose driver
    /// answers the read `VK_ERROR_DEVICE_LOST`, behind a wait on it that succeeded. A read that
    /// fails otherwise says nothing, and the wait's answer stands.
    fn lost_by_value(&self, core: &Core) -> Option<DeviceLoss> {
        (self.read(core).err()).filter(|loss| loss.result == vk::Result::ERROR_DEVICE_LOST)
    }

    /// When the device's first loss came, against the completion thread's last completion before
    /// it; None while the completion side has not learned of a loss
    /// ([`Device::loss_timing`](crate::Device::loss_timing)).
    pub(crate) fn loss_timing(&self) -> Option<LossTiming> {
        let state = self.lock();
        let loss = state.loss.as_ref()?;
        let (last_completion, in_flight) = match state.last_reached {
            Some((seen, in_flight)) => (Some(seen), in_flight),
            None => (None, 0),
        };
        Some(LossTiming {
            at: loss.at,
            last_completion,
            in_flight,
            call_nanos: loss.call.map(|call| call.nanos),
            call_met_free: loss.call.and_then(|call| call.met_free),
            frees_in_flight: loss.frees_in_flight,
            freed: loss.freed.clone(),
        })
    }

    /// For the device tests: the command buffers in flight as the completion side counts them:
    /// each from when the submit thread hands it over ([`Done::submitted`]), after its
    /// `vkQueueSubmit2` returned, until the completion thread sees it complete.
    /// [`Metrics::submissions`](crate::Metrics::submissions) counts a submission before that call,
    /// so a test that needs it known to the completion thread waits for this count.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn command_buffers_in_flight(&self) -> u64 {
        self.lock().cbs_in_flight
    }

    /// For the device tests: the completion thread enters `step` of its round, which a timed-out
    /// wait names ([`Done::stall`]) where the thread is not in a wait of its own.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn enter(&self, step: String) {
        *lock(&self.step) = step;
    }

    /// For the device tests: the values of the completion thread's GPU wait, where it waits on the
    /// GPU (the progress semaphore's first, then the watched events', the wake semaphore's last).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gpu_wait(&self) -> Option<Vec<u64>> {
        let state = self.lock();
        matches!(state.waiting, Waiting::Gpu { .. }).then(|| state.waits_for.clone())
    }

    /// For the device tests: what the completion side holds, read at once, for a wait that timed
    /// out. The command buffers in flight (submitted and not retired) among its retirees; the
    /// oldest retiree's progress value, the progress semaphore's counter, and whether a wait of
    /// timeout 0 on that value reports it reached (the oldest's fence: signalled or not); and
    /// where the completion thread waits, with the values of its GPU wait and the wake
    /// semaphore's counter, or, in no wait of its own, the step of its round it last entered
    /// ([`Done::enter`]). Its lock is tried for a second: one held longer is named, not waited
    /// for.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stall(&self, core: &Core) -> String {
        use std::sync::TryLockError;
        let deadline = Instant::now() + Duration::from_secs(1);
        let state = loop {
            match self.state.try_lock() {
                Ok(state) => break state,
                Err(TryLockError::Poisoned(poisoned)) => break poisoned.into_inner(),
                Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(TryLockError::WouldBlock) => {
                    return "the completion side's lock held by another thread for a second"
                        .to_owned();
                }
            }
        };
        let counter = |semaphore: vk::Semaphore| match counter(core, semaphore) {
            Ok(value) => value.to_string(),
            Err(result) => format!("unread ({result:?})"),
        };
        let commands = (state.flight.iter())
            .filter(|retiree| matches!(retiree.item, Item::Command { .. }))
            .count();
        let oldest = match state.flight.front() {
            None => "nothing in flight".to_owned(),
            Some(oldest) => {
                let kind = match oldest.item {
                    Item::Command { .. } => "a command buffer",
                    Item::Upload(_) => "an upload",
                    Item::CopyIn(_) => "a copy-in",
                    Item::Part => "a command buffer's part",
                };
                let reached = match reached_by_wait(core, self.progress, oldest.value) {
                    Ok(reached) => reached.to_string(),
                    Err(_) => "no: the wait failed, a loss".to_owned(),
                };
                format!(
                    "the oldest, {kind}, at progress {}: the progress semaphore's counter {}, a \
                     wait of timeout 0 reports it reached: {reached}",
                    oldest.value,
                    counter(self.progress)
                )
            }
        };
        let waiting = match state.waiting {
            Waiting::Not => format!(
                "in no wait of its own: in a round, its step last entered {}",
                lock(&self.step)
            ),
            Waiting::Host => "on the host, for a change of the completion side's state".to_owned(),
            Waiting::Gpu { progress } => format!(
                "on the GPU, for any of the values {:?} ({} the progress semaphore's first, then \
                 the watched events', the wake semaphore's last), the wake semaphore's counter {}",
                state.waits_for,
                match progress {
                    true => "with",
                    false => "without",
                },
                counter(self.wake)
            ),
        };
        format!(
            "in flight {commands} command buffers among {} retirees, {} ended with nothing in \
             flight; {oldest}; the completion thread, which saw progress {} reached, waits \
             {waiting}; watched events {}, lost {}, stopping {}",
            state.flight.len(),
            state.ended.len(),
            self.completed(),
            state.watched.len(),
            state.lost,
            state.stop
        )
    }

    /// Wakes the completion thread where it waits. With `flight_only` (the change is only more
    /// work in flight, or what is seen complete no earlier than the work it waits for), a thread
    /// that already waits for the progress semaphore is left to wait, unless a wake is owed.
    ///
    /// `vkSignalSemaphore` fails only for want of memory or with `VK_ERROR_UNKNOWN`, never with a
    /// loss. A wake whose signal fails leaves the thread in its wait and is owed: the thread stays
    /// marked waiting on the GPU, so the next wake from any thread, flight-only ones included,
    /// signals again at a higher value, which the thread's wait also meets. The limit: a failed
    /// wake that no later wake follows waits for the wait's other semaphores. Where nothing is in
    /// flight, those are signals of batches that completed; where something is, a listener or an
    /// end waits for the front batch, a deadlock only where that batch waits on a host signal the
    /// listener or the end's handlers would give.
    fn wake(&self, state: &mut DoneState, core: &Core, flight_only: bool) {
        match state.waiting {
            Waiting::Not => return,
            Waiting::Gpu { progress: true } if flight_only && !state.owed => return,
            Waiting::Host => self.changed.notify_one(),
            Waiting::Gpu { .. } => {
                state.woken += 1;
                state.owed = self.signal_wake(core, state.woken).is_err();
                if state.owed {
                    return;
                }
            }
        }
        state.waiting = Waiting::Not;
    }

    /// Signals the wake semaphore to `value`, above every value it was given.
    fn signal_wake(&self, core: &Core, value: u64) -> Result<(), vk::Result> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if (core.fail_wakes)
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_ok()
        {
            return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        }
        let signal = vk::SemaphoreSignalInfo::default()
            .semaphore(self.wake)
            .value(value);
        // SAFETY: only the host signals the semaphore, under the completion side's lock, each
        // time higher.
        unsafe { core.device.signal_semaphore(&signal) }
    }

    /// From the submit thread: a submission passed to `vkQueueSubmit2` (`sent`). Its command
    /// buffers retire in order, each once its own progress value is reached (the submission's,
    /// or where it goes member by member its part's), each ended one with its error; its uploads
    /// and the copy-ins it took once the submission completes. One with none of these, a command
    /// buffer's part, is still seen complete ([`Item::Part`]). An event of `watch` signals with the
    /// submission's own progress value, so a thread that waits for an earlier one is left to wait
    /// ([`wake`](Self::wake)) and reads the event as it wakes for that.
    pub(crate) fn submitted(
        &self,
        core: &Core,
        sent: Sent,
        uploads: Vec<Upload>,
        copy_ins: Vec<CopyIn>,
        finished: Vec<Finished>,
        watch: Vec<Arc<EventInner>>,
    ) {
        let Sent { value, held } = sent;
        let (held, last) = (held.then_some(value), value);
        let part = uploads.is_empty() && copy_ins.is_empty() && finished.is_empty();
        let mut state = self.lock();
        state.cbs_in_flight += finished.len() as u64;
        if part {
            state.flight.push_back(Retiree {
                value,
                held,
                last,
                lost: false,
                item: Item::Part,
            });
        }
        for upload in uploads {
            state.flight.push_back(Retiree {
                value,
                held,
                last,
                lost: false,
                item: Item::Upload(Box::new(upload)),
            });
        }
        for copy_in in copy_ins {
            state.flight.push_back(Retiree {
                value,
                held,
                last,
                lost: false,
                item: Item::CopyIn(copy_in),
            });
        }
        for (cb, pending, error) in finished {
            let written = pending.stamps_written();
            // Its segments never submitted owe nothing for their writes.
            command::unpend(&pending.gpu.segments[pending.next..]);
            let Pending {
                value,
                gpu,
                handlers,
                ..
            } = pending;
            let at = state.flight.partition_point(|other| other.value <= value);
            state.flight.insert(
                at,
                Retiree {
                    value,
                    held,
                    last,
                    lost: false,
                    item: Item::Command {
                        cb,
                        gpu,
                        handlers,
                        error,
                        written,
                    },
                },
            );
        }
        state.watched.extend(watch);
        self.wake(&mut state, core, true);
    }

    /// Command buffers that retire with no submission of their own, each with its error where
    /// it ended: each retires once what it had in flight completes, at once where it had nothing
    /// in flight. One that retires no earlier than the oldest work in flight, which the thread
    /// already waits for, leaves it to wait ([`wake`](Self::wake)).
    pub(crate) fn end_all(&self, core: &Core, ended: Vec<Ended>) {
        if ended.is_empty() {
            return;
        }
        let mut state = self.lock();
        let front = state.flight.front().map(|retiree| retiree.value);
        let mut flight_only = true;
        for (cb, pending, error) in ended {
            let written = pending.stamps_written();
            // Its segments never submitted owe nothing for their writes.
            command::unpend(&pending.gpu.segments[pending.next..]);
            let Pending {
                value,
                gpu,
                handlers,
                ..
            } = pending;
            let retiree = Retiree {
                value,
                held: None,
                last: value,
                lost: false,
                item: Item::Command {
                    cb,
                    gpu,
                    handlers,
                    error,
                    written,
                },
            };
            flight_only &= value > 0 && front.is_some_and(|front| front <= value);
            if value == 0 {
                state.ended.push(retiree);
            } else {
                state.cbs_in_flight += 1;
                let at = state.flight.partition_point(|other| other.value <= value);
                state.flight.insert(at, retiree);
            }
        }
        self.wake(&mut state, core, flight_only);
    }

    /// A host value of `event` may reach some of its listeners.
    pub(crate) fn fire(&self, core: &Core, event: Arc<EventInner>) {
        let mut state = self.lock();
        state.fire.push(event);
        self.wake(&mut state, core, false);
    }

    /// Tells the completion thread to end once nothing is in flight. The submit thread tells it
    /// as it ends, after the last command buffers it ended came here, so none comes after the
    /// thread. The thread ends then whatever a stop's deadline was: one past a quiesce's deadline
    /// ends alone, once the GPU completed what was in flight and it retired that, so nothing in
    /// flight is left holding what it used, the core among it; the teardown joins it.
    pub(crate) fn stop(&self, core: &Core) {
        let mut state = self.lock();
        state.stop = true;
        self.wake(&mut state, core, false);
    }
}

/// The device is lost, or a submission failed, from `loss`, whose failing call the runtime timed
/// as `call` where it did: the submit thread ends what it holds and every later commit, and the
/// completion thread ends what is in flight once the device is idle, without waiting on the GPU
/// again. The loss's time and what is read with it are kept first, so they are set before
/// [`Device::loss`](crate::Device::loss) answers the loss and before any command buffer ends with
/// it ([`Done::loss_timing`]).
pub(crate) fn lose(core: &Core, loss: DeviceLoss, call: Option<Timed>) {
    core.done.lock().loss_seen(core, call);
    core.work.lose(loss);
    let mut state = core.done.lock();
    state.lost = true;
    core.done.wake(&mut state, core, false);
}

/// What the completion side reads once, as it learns of the device's first loss
/// ([`Done::loss_timing`]).
struct AtLoss {
    /// The host time it learned of the loss.
    at: u64,
    /// The failing call, where the runtime timed it.
    call: Option<Timed>,
    /// `Gauges::frees_in_flight` then.
    frees_in_flight: u64,
    /// The ranges freed in the [`fault::TRAIL`] before it, oldest first.
    freed: Vec<FaultRange>,
}

impl DoneState {
    /// A loss came, its failing call timed as `call` where the runtime timed it: for the first,
    /// its host time is read once, with the frees in flight and the ranges freed in the
    /// [`fault::TRAIL`] before it. The device's book of ranges takes its own lock under this
    /// one, as nothing that holds that lock takes this one.
    fn loss_seen(&mut self, core: &Core, call: Option<Timed>) {
        if self.loss.is_none() {
            let at = times::host_time();
            self.loss = Some(AtLoss {
                at,
                call,
                frees_in_flight: core.counters.live(Gauge::FreesInFlight),
                freed: core.spans.freed_since(at.saturating_sub(fault::TRAIL)),
            });
        }
    }

    /// The device is lost, as the completion thread finds it, at a call it timed as `call`
    /// where it did.
    fn lose(&mut self, core: &Core, call: Option<Timed>) {
        self.lost = true;
        self.loss_seen(core, call);
    }
}

/// What an upload's or a copy-in's retirement gives back once its round's handlers and listeners
/// returned ([`run`](Self::run)), so no handler waits for it: its recorder, whose command pool is
/// reset (`vkResetCommandPool`), and its pair of timestamp queries, the queries its submission
/// wrote reset first (`vkResetQueryPool`). A command buffer gives back what it used once its own
/// handlers returned, before its wait returns (`command::retire`).
#[derive(Default)]
pub(crate) struct Recycle {
    pub(crate) recorder: Option<Recorder>,
    /// The pair, with how many of its queries are reset ([`times::recycle`]).
    pub(crate) stamps: Option<Spent>,
    /// An upload's semaphores of release points, whose waits completed or were never submitted
    /// (`crate::release`), destroyed.
    pub(crate) semaphores: Vec<vk::Semaphore>,
}

impl Recycle {
    /// Gives it all back, the recorder first.
    pub(crate) fn run(self, core: &Core) {
        if let Some(recorder) = self.recorder {
            core.recorders.give_back(core, recorder);
        }
        if let Some((pair, count)) = self.stamps {
            times::recycle(core, pair, count);
        }
        for semaphore in self.semaphores {
            // SAFETY: the upload that waited for it retired: its wait completed, or its
            // submission never went.
            unsafe { core.device.destroy_semaphore(semaphore, None) };
        }
    }
}

impl Retiree {
    /// Retires it, a command buffer by its `completion`; an upload or a copy-in with its
    /// timestamps read where it completed (`times::read_own`), which it answers where both
    /// read. Answers too what it gives back once the round's handlers returned.
    fn retire(self, core: &Core, completion: Completion<'_>) -> (Option<(u64, u64)>, Recycle) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        core.done.enter(format!(
            "retiring {} of progress {}{}",
            match self.item {
                Item::Command { .. } => "a command buffer",
                Item::Upload(_) => "an upload",
                Item::CopyIn(_) => "a copy-in",
                Item::Part => "a command buffer's part",
            },
            self.value,
            if self.lost { ", lost" } else { "" }
        ));
        let end = match self.lost {
            true => OwnEnd::Lost,
            false => OwnEnd::Completed,
        };
        match self.item {
            Item::Command {
                cb,
                gpu,
                handlers,
                error,
                written,
            } => {
                command::retire(core, cb, gpu, handlers, error, written, completion);
                (None, Recycle::default())
            }
            Item::Upload(upload) => upload.answer(core, end),
            Item::CopyIn(copy_in) => copy_in.answer(core, end),
            Item::Part => (None, Recycle::default()),
        }
    }

    /// A completed command buffer's two timestamps, where it recorded both: the read does not
    /// wait (`readback::timestamps`), so a pair a cancelled submission never wrote reads as none.
    fn stamps(&self, core: &Core) -> Option<(u64, u64)> {
        // For the device tests: a lost device's answer (`Core::lost_answers`). Lavapipe's read
        // waits for the work the tests hold, where a driver answers that it wrote none.
        #[cfg(all(test, m2v_cpu_icd))]
        if core.lost_answers.load(Ordering::SeqCst) {
            return None;
        }
        match &self.item {
            Item::Command {
                cb,
                error: None,
                written: 2,
                ..
            } => cb.stamps(core),
            _ => None,
        }
    }

    /// The earliest host time the commands of a command buffer whose GPU run took `run`
    /// nanoseconds can have begun, by its kernel times ([`CbInner::kernel_times`]), for
    /// `Calibration::place`; 0 for anything else. None began before its kernel start. Its last
    /// segment went to the GPU after its kernel end, so none of one segment began before that,
    /// and one of several, whose first may have gone before it, did not end before it.
    fn earliest_start(&self, run: u64) -> u64 {
        let Item::Command { cb, gpu, .. } = &self.item else {
            return 0;
        };
        let (start, end) = cb.kernel_times();
        start.max(match gpu.segments.len() {
            1 => end,
            _ => end.saturating_sub(run),
        })
    }

    /// Whether it is a command buffer whose work, once it ran, wrote both its timestamps.
    fn timed(&self) -> bool {
        matches!(
            self.item,
            Item::Command {
                error: None,
                written: 2,
                ..
            }
        )
    }

    /// In flight at a loss.
    fn lost(mut self) -> Retiree {
        self.lost = true;
        if let Item::Command { error, .. } = &mut self.item {
            error.get_or_insert(CommandBufferError::DeviceLost { in_flight: true });
        }
        self
    }
}

/// The host times of a round of the completion thread's steps, which split each of its command
/// buffers' spans from their GPU end to their handlers (`Metrics::gpu_end_to_handler_steps_nanos`).
pub(crate) struct Round {
    /// The thread saw the round's completions.
    seen: u64,
    /// Its read of the round's timestamps began.
    read: u64,
    /// That read ended.
    stamped: u64,
    /// Its calibration ended, where the round read one; else the read's end.
    calibrated: u64,
}

impl Round {
    /// A round that saw its completions at `seen`, read its timestamps from `read` to `stamped`,
    /// and ended its calibration at `calibrated` (`stamped` where it read none).
    pub(crate) fn at(seen: u64, read: u64, stamped: u64, calibrated: u64) -> Round {
        Round {
            seen,
            read,
            stamped,
            calibrated,
        }
    }

    /// The steps of a command buffer's span from its GPU end, `end`, to its handlers, which
    /// begin at `handled`, its retirement having begun at `retiring`: each from the earlier of
    /// its two host times, 0 where the later comes first.
    pub(crate) fn steps(&self, end: u64, retiring: u64, handled: u64) -> [u64; HANDLER_STEPS] {
        [
            self.seen.saturating_sub(end),
            self.read.saturating_sub(self.seen),
            self.stamped.saturating_sub(self.read),
            self.calibrated.saturating_sub(self.stamped),
            retiring.saturating_sub(self.calibrated),
            handled.saturating_sub(retiring),
        ]
    }
}

/// What the completion thread knows of a command buffer's completion as it retires it: its GPU
/// times where they were read, its round, and the GPU spans retired before it.
pub(crate) struct Completion<'a> {
    pub(crate) gpu_times: Option<(u64, u64)>,
    /// Its GPU run, by its two timestamps' own span (`Ticks::span`), where
    /// both were read.
    pub(crate) gpu_run: Option<u64>,
    pub(crate) round: &'a Round,
    pub(crate) spans: &'a Spans,
    /// Whether its GPU run feeds its queue's expected run as it retires (`QueueInner::ran`): not
    /// for a member that completes before its submission's last, whose run the completion thread
    /// feeds as the last retires. So the join, the unseen joins and the parting of the groups
    /// the submit thread forms read the same runs, at the same points, as with one signal.
    pub(crate) expects: bool,
}

/// What a round of the completion thread saw of the progress semaphore.
enum Seen {
    /// A host wait reported this value reached (0: nothing new).
    Reached(u64),
    /// The counter read this value, which a host wait then reported not reached.
    Behind(u64),
}

/// What `read`, a counter value of a timeline semaphore that only the runtime's submissions
/// signal, says, `submitted` being the highest value one of them was given: progress, at or below
/// it. A value above it no work signalled, so it is a lost device's (the module doc).
///
/// Err: that loss.
pub(crate) fn judge(submitted: u64, read: u64) -> Result<u64, DeviceLoss> {
    match read <= submitted {
        true => Ok(read),
        false => Err(DeviceLoss::of("vkGetSemaphoreCounterValue")(
            vk::Result::ERROR_DEVICE_LOST,
        )),
    }
}

/// The counter of `semaphore`, a timeline semaphore of the device, as its driver answers it.
pub(crate) fn counter(core: &Core, semaphore: vk::Semaphore) -> Result<u64, vk::Result> {
    // For the device tests: a lost device's answer (`Core::lost_answers`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if core.lost_answers.load(Ordering::SeqCst) {
        return Ok(u64::MAX);
    }
    // SAFETY: the semaphore is a timeline semaphore of the device.
    unsafe { core.device.get_semaphore_counter_value(semaphore) }
}

/// Whether a host wait on `semaphore` for `value`, with a timeout of 0, reports it reached.
///
/// Err: the loss a failed wait names.
pub(crate) fn reached_by_wait(
    core: &Core,
    semaphore: vk::Semaphore,
    value: u64,
) -> Result<bool, DeviceLoss> {
    let semaphores = [semaphore];
    let values = [value];
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(&semaphores)
        .values(&values);
    // For the device tests: a lost device's answer (`Core::lost_answers`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if core.lost_answers.load(Ordering::SeqCst) {
        return Ok(true);
    }
    // SAFETY: the semaphore is a timeline semaphore of the device.
    match unsafe { core.device.wait_semaphores(&wait, 0) } {
        Ok(()) => Ok(true),
        Err(vk::Result::TIMEOUT) => Ok(false),
        Err(result) => Err(DeviceLoss::of("vkWaitSemaphores")(result)),
    }
}

/// The completion thread, until it is stopped.
pub(crate) fn run(core: Arc<Core>) {
    let done = &core.done;
    let device = &core.device;
    // The pairing of the GPU's clock with the host's (`Calibration`): on a device with clock
    // calibration, read as the device starts and again at a completion once the period has
    // passed since the last; on one without, taken at its first completion and again at a
    // completion once the period has passed.
    let mut calibration = Calibration::read(&core);
    // The latest end timestamp of a command buffer retired, and the value of the last held
    // group's submission whose gap was counted (`Metrics::held_start_gap_nanos`).
    let mut last_end: Option<u64> = None;
    let mut gapped = 0;
    // The GPU runs of the members of a group sent member by member that retired before its last,
    // in their order, with their queues: each feeds its queue's expected run as the last retires
    // (`Completion::expects`). No other submission's retirees come between, its values being
    // consecutive.
    let mut deferred: Vec<(Arc<QueueInner>, u64)> = Vec::new();
    // The latest GPU spans retired, on the host clock, under which a command buffer's span from
    // its scheduling to its GPU start may lie (`Metrics::scheduled_to_gpu_start_behind_nanos`).
    let mut spans = Spans::new();
    // A value the counter read and the host wait then reported not reached: the next wait is for
    // it, so the thread sleeps until the wait agrees rather than reading the counter again.
    let mut behind: Option<u64> = None;
    let mut state = done.lock();
    loop {
        let mut retire = std::mem::take(&mut state.ended);
        // Those from here on retire from what was in flight.
        let ended = retire.len();
        // The last completion seen before this round's.
        let last_reached = state.last_reached;
        let fired = std::mem::take(&mut state.fire);
        let mut fire: Vec<(Listener, u64)> = Vec::new();
        let mut newly_lost = None;
        // The host time the thread saw this round's completions, which no GPU time of theirs
        // passes (`Calibration::place`).
        let mut seen_at = None;
        if state.lost {
            // The signals pending never come: the host waits for them end first.
            for event in state.watched.drain(..) {
                event.lose();
            }
            if let Some(last) = state.flight.back().map(|retiree| retiree.value) {
                // Nothing is pending once the device is idle, which a lost device reaches at once:
                // what was in flight before the idle wait no longer uses what it held, a lost
                // device's wait answering as its success does for that. Its values are marked
                // completed before it retires, as the GPU's are, so what waits for them goes
                // (`memory::Wait`). One submitted during the wait stays in flight for the next
                // round's own idle wait.
                state.waiting = Waiting::Not;
                drop(state);
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                done.enter("the lost device's idle wait (vkDeviceWaitIdle)".to_owned());
                core.wait_idle();
                state = done.lock();
                done.completed.fetch_max(last, Ordering::SeqCst);
                let idle = state
                    .flight
                    .partition_point(|retiree| retiree.value <= last);
                let commands = (state.flight.range(..idle))
                    .filter(|retiree| matches!(retiree.item, Item::Command { .. }))
                    .count();
                state.cbs_in_flight -= commands as u64;
                retire.extend(state.flight.drain(..idle).map(Retiree::lost));
            }
        } else {
            if let (Some(front), Some(back)) = (state.flight.front(), state.flight.back()) {
                // A retirement tells the guest its command buffer completed and lets it read
                // what the GPU wrote, which Vulkan orders after the signal only through a host
                // wait on it ("signal operations happening before host operations that wait on
                // them"); the counter read states no such order. So nothing retires until a wait
                // on its value, with a timeout of 0, says it is reached. With one value pending,
                // that wait is the one call; with more, the counter read finds the highest value
                // reached and the wait confirms it. A value above every submission's is a lost
                // device's (`Done::read`).
                let (front, back) = (front.value, back.value);
                let seen = match front == back {
                    true => reached_by_wait(&core, done.progress, front)
                        .map(|by| Seen::Reached(if by { front } else { 0 })),
                    false => done.read(&core).and_then(|read| match read >= front {
                        true => reached_by_wait(&core, done.progress, read).map(|by| {
                            if by {
                                Seen::Reached(read)
                            } else {
                                Seen::Behind(read)
                            }
                        }),
                        false => Ok(Seen::Reached(read)),
                    }),
                };
                match seen {
                    Ok(Seen::Reached(reached)) => {
                        let seen = times::host_time();
                        seen_at = Some(seen);
                        behind = None;
                        // Before the submit thread's mark is read (`Work::completed`).
                        done.completed.fetch_max(reached, Ordering::SeqCst);
                        while state
                            .flight
                            .front()
                            .is_some_and(|retiree| retiree.value <= reached)
                        {
                            retire.extend(state.flight.pop_front());
                        }
                        // A round that took work: its time, with the command buffers still in
                        // flight, for a loss's timing (`Done::loss_timing`).
                        if retire.len() > ended {
                            let commands = (retire[ended..].iter())
                                .filter(|retiree| matches!(retiree.item, Item::Command { .. }))
                                .count();
                            state.cbs_in_flight -= commands as u64;
                            state.last_reached = Some((seen, state.cbs_in_flight));
                        }
                    }
                    Ok(Seen::Behind(read)) => {
                        // Nothing retires this round: the thread waits for the value again.
                        behind = Some(read);
                        core.counters.count(Metric::WaitsBehindCounter);
                    }
                    Err(loss) => {
                        state.lose(&core, None);
                        newly_lost = Some(loss);
                    }
                }
            }
            let mut index = 0;
            while index < state.watched.len() {
                // Only a count a host wait confirmed is the event's (`EventInner::take_in`); a
                // count read that none confirmed leaves the event watched, and the round's GPU
                // wait below blocks on its next pending signal.
                match state.watched[index].take_in(&mut fire) {
                    Ok(true) => index += 1,
                    Ok(false) => {
                        state.watched.swap_remove(index);
                    }
                    // The next round ends the watched events' waits.
                    Err(loss) => {
                        state.lose(&core, None);
                        newly_lost.get_or_insert(loss);
                        break;
                    }
                }
            }
        }
        for event in &fired {
            event.observe(None, &mut fire);
        }
        if newly_lost.is_some() || !retire.is_empty() || !fire.is_empty() {
            state.waiting = Waiting::Not;
            drop(state);
            // A round that fired events or found the device lost wakes held work whatever it
            // reached (`Work::completed`).
            let reached = (newly_lost.is_none() && fire.is_empty()).then(|| done.completed());
            if let Some(loss) = newly_lost {
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                done.enter(format!("the loss's fault report and work.lose ({loss:?})"));
                core.work.lose(fault::report(&core, loss));
            }
            // `completed` was raised before the submit thread's mark is read (`Work::completed`):
            // what it holds goes as the completion left room. The round sees no completion until
            // it ends, so held work waits for its end.
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter("work.completed".to_owned());
            core.work.completed(reached);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter("pool.retired".to_owned());
            core.pool.retired();
            // Handlers and listeners run with no lock held.
            // Each completed command buffer's timestamps are placed on the host clock by the
            // last pairing, taken again first where the period has passed since it, moved
            // earlier where it would place an end after the host time the thread saw it complete,
            // by the round's latest end before any of the round is placed, so the round's keep
            // the GPU's order; and later where it would place a start or an end before the
            // command buffer's kernel times allow (`Retiree::earliest_start`).
            // A device with clock calibration reads both clocks; one without pairs the round's
            // latest end with that host time, so the round's own command buffers are placed by
            // it, the device's first included. The round's steps are timed by clock reads around
            // them (`Round`): two, and a third where it reads a calibration.
            let seen = seen_at.unwrap_or_else(times::host_time);
            let read = times::host_time();
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter(format!("reading {} retirees' timestamps", retire.len()));
            let stamps: Vec<Option<(u64, u64)>> =
                retire.iter().map(|retiree| retiree.stamps(&core)).collect();
            // Work a wait reported complete that left no timestamps did not run, or its device
            // cancelled it: the counter tells which, read only here, so a round of one value
            // whose timestamps are there makes no call for it. On a lost device what the round
            // took from flight without timestamps was in flight at the loss, and retires once
            // the device is idle, as the next round's does.
            let unrun = (retire.iter().zip(&stamps))
                .any(|(retiree, stamps)| stamps.is_none() && retiree.timed());
            if let Some(loss) = unrun.then(|| done.lost_by_value(&core)).flatten() {
                let mut state = done.lock();
                state.last_reached = last_reached;
                state.lose(&core, None);
                drop(state);
                core.work.lose(fault::report(&core, loss));
                core.wait_idle();
                retire = (retire.into_iter().zip(&stamps).enumerate())
                    .map(
                        |(at, (retiree, stamps))| match at >= ended && stamps.is_none() {
                            true => retiree.lost(),
                            false => retiree,
                        },
                    )
                    .collect();
            }
            let stamped = times::host_time();
            let mut calibrated = stamped;
            if stamps.iter().any(Option::is_some)
                && calibration.is_none_or(|last| last.due(stamped))
            {
                let taken = match core.calibrated {
                    Some(_) => {
                        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                        done.enter("reading the GPU clock's calibration".to_owned());
                        let read = Calibration::read(&core);
                        calibrated = times::host_time();
                        read
                    }
                    None => {
                        let ends = stamps.iter().flatten().map(|s| s.1);
                        Calibration::seen(&core, ends, seen, stamped)
                    }
                };
                calibration = taken.or(calibration);
            }
            // One command buffer alone is bounded as it is placed.
            if let (Some(calibration), true) = (&mut calibration, stamps.len() > 1) {
                let ends = stamps.iter().flatten().map(|&(_, end)| end);
                calibration.bound(&core.ticks, ends, seen);
            }
            let round = Round::at(seen, read, stamped, calibrated);
            let mut recycles = Vec::with_capacity(retire.len());
            for (retiree, stamps) in retire.into_iter().zip(stamps) {
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                if let Some((start, end)) = stamps {
                    let own = false;
                    lock(&core.stamped).push(times::Stamped { own, start, end });
                }
                if let Some((start, end)) = stamps {
                    // Retirees come in submission order: the first of a held group's command
                    // buffers with both timestamps starts the GPU's time behind it, from the
                    // latest end before it where the start is the later.
                    if let Some(group) = retiree.held.filter(|&group| group != gapped) {
                        gapped = group;
                        if let Some(last) = last_end {
                            core.counters.held_start_gap(core.ticks.span(last, start));
                        }
                    }
                    if last_end.is_none_or(|last| core.ticks.span(last, end) > 0) {
                        last_end = Some(end);
                    }
                }
                let gpu_run = stamps.map(|(start, end)| core.ticks.span(start, end));
                let times = (stamps.zip(gpu_run)).zip(calibration.as_mut()).map(
                    |((stamps, run), calibration)| {
                        let within = (retiree.earliest_start(run), seen);
                        calibration.place(&core.ticks, stamps, within)
                    },
                );
                let early = retiree.value < retiree.last;
                if !early {
                    for (queue, run) in deferred.drain(..) {
                        queue.ran(run);
                    }
                } else if let (Item::Command { cb, .. }, Some(run)) = (&retiree.item, gpu_run) {
                    deferred.push((cb.queue.clone(), run));
                }
                let completion = Completion {
                    gpu_times: times,
                    gpu_run,
                    round: &round,
                    spans: &spans,
                    expects: !early,
                };
                // Its GPU span joins those the later ones' spans lie under: a command buffer's as
                // placed, an upload's or a copy-in's by the calibration as it stands.
                let (own, recycle) = retiree.retire(&core, completion);
                recycles.push(recycle);
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                if let Some((start, end)) = own {
                    lock(&core.stamped).push(times::Stamped {
                        own: true,
                        start,
                        end,
                    });
                }
                let own = own
                    .zip(calibration.as_ref())
                    .map(|((start, end), calibration)| {
                        (
                            calibration.at(&core.ticks, start),
                            calibration.at(&core.ticks, end),
                        )
                    });
                if let Some(span) = own.or(times) {
                    spans.push(span);
                }
            }
            // The GPU's writes before the signals the listeners see are the host's first: the
            // Shared memory the command buffers in flight may write is settled
            // (`crate::coherence`).
            if let Some(coherence) = &core.coherence {
                if !fire.is_empty() {
                    coherence.signal_seen(&core);
                }
            }
            for (listener, value) in fire {
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                done.enter(format!("a listener of the value {value}"));
                listener(value);
            }
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter("dropping the round's fired events".to_owned());
            drop(fired);
            // What the round's uploads and copy-ins used goes back once its handlers and listeners
            // returned, so none of them waited for it: their command pools and timestamp queries
            // reset.
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter(format!("recycling {} retirees", recycles.len()));
            for recycle in recycles {
                recycle.run(&core);
            }
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter("taking the completion side's lock at the round's end".to_owned());
            state = done.lock();
            continue;
        }
        drop(fired);
        if state.stop && state.flight.is_empty() {
            break;
        }
        if state.lost || (state.flight.is_empty() && state.watched.is_empty()) {
            state.waiting = Waiting::Host;
            state = done
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            state.waiting = Waiting::Not;
            continue;
        }
        let mut semaphores = Vec::new();
        let mut values = Vec::new();
        let target = (state.flight.front()).map(|retiree| retiree.value.max(behind.unwrap_or(0)));
        if let Some(value) = target {
            semaphores.push(done.progress);
            values.push(value);
        }
        for event in &state.watched {
            if let Some(count) = event.next_pending() {
                semaphores.push(event.semaphore);
                values.push(count);
            }
        }
        semaphores.push(done.wake);
        values.push(state.woken + 1);
        state.waiting = Waiting::Gpu {
            progress: target.is_some(),
        };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        state.waits_for.clone_from(&values);
        drop(state);
        let wait = vk::SemaphoreWaitInfo::default()
            .flags(vk::SemaphoreWaitFlags::ANY)
            .semaphores(&semaphores)
            .values(&values);
        // The wait's start, which a loss at it names: how long the failing wait was in the driver
        // (`LossTiming::call_nanos`), a read at the loss alone giving its end.
        let began = times::host_time();
        // SAFETY: every semaphore is a timeline semaphore of the device, live while the state
        // holds its event or the core lives.
        let result = unsafe { device.wait_semaphores(&wait, u64::MAX) };
        // For the device tests: the wait fails as out of host memory once the driver's call
        // returned (`Core::fail_gpu_waits`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let result =
            match (core.fail_gpu_waits).try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            }) {
                Ok(_) => Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                Err(_) => result,
            };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        core.counters.event_read(crate::counters::event_step::WAKE);
        state = done.lock();
        state.waiting = Waiting::Not;
        // The round reads every change, an owed wake's among them.
        state.owed = false;
        match result {
            Err(vk::Result::TIMEOUT) | Ok(()) => {}
            Err(result) => {
                let nanos = times::host_time().saturating_sub(began);
                let met_free = None;
                state.lose(&core, Some(Timed { nanos, met_free }));
                drop(state);
                core.work.lose(fault::report(
                    &core,
                    DeviceLoss::of("vkWaitSemaphores")(result),
                ));
                state = done.lock();
            }
        }
    }
    let watched = std::mem::take(&mut state.watched);
    let fired = std::mem::take(&mut state.fire);
    drop(state);
    drop((watched, fired));
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

impl Core {
    /// Waits, up to `deadline`, for the batch of progress `value` and every one before it. True
    /// once they completed, or the device is lost and runs nothing more; false at the deadline. A
    /// call that fails otherwise, which says nothing of what is pending, is made again
    /// ([`wait_through`]) until then.
    pub(crate) fn wait_progress(&self, value: u64, deadline: Option<Instant>) -> bool {
        self.wait_timeline(self.done.progress, value, deadline)
    }

    /// [`wait_progress`](Self::wait_progress), of any timeline of the device's that a submission
    /// signals. The progress semaphore's is asked again each [`LOSS_POLL`]: at a loss the driver
    /// may know nothing of, a submission that failed signals its value never. Once the submit
    /// thread has ended its work ([`WorkState::submits_no_more`]), everything it submitted has
    /// completed once the completion thread, which waits for the device's idle at a loss, has
    /// raised [`Done::completed`] to it.
    ///
    /// [`WorkState::submits_no_more`]: crate::submit::WorkState::submits_no_more
    pub(crate) fn wait_timeline(
        &self,
        timeline: vk::Semaphore,
        value: u64,
        deadline: Option<Instant>,
    ) -> bool {
        let semaphores = [timeline];
        let values = [value];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let mut done = false;
        wait_through(self, || {
            loop {
                let left = deadline.map_or(u64::MAX, |deadline| {
                    nanos(deadline.saturating_duration_since(Instant::now()))
                });
                let slice = match timeline == self.done.progress {
                    true => left.min(nanos(LOSS_POLL)),
                    false => left,
                };
                // SAFETY: the timeline is the device's.
                match unsafe { self.device.wait_semaphores(&wait, slice) } {
                    Err(vk::Result::TIMEOUT) => {
                        done = timeline == self.done.progress && self.ran_all(value);
                        if done || slice == left {
                            return Ok(());
                        }
                    }
                    Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => {
                        done = true;
                        return Ok(());
                    }
                    // Past the deadline, no further call.
                    Err(_) if left == 0 => return Ok(()),
                    failed => return failed,
                }
            }
        });
        done
    }

    /// Whether the submit thread has ended its work and every batch it submitted up to progress
    /// `value` has completed, or was in flight at a loss and runs no more.
    fn ran_all(&self, value: u64) -> bool {
        let work = self.work.lock();
        work.submits_no_more() && self.done.completed() >= value.min(work.last())
    }
}

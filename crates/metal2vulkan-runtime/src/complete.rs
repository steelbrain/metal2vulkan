//! The completion side: it retires command buffers and uploads as the GPU completes them, runs
//! their completed handlers, follows the event signals submitted and runs listeners, and ends the
//! work in flight at a loss, a round at a time ([`round`]).
//!
//! **One thread leads.** The thread that leads ([`lead`]) waits for one thing at a time: with work in
//! flight, for the progress semaphore to reach the oldest of it, the one semaphore of its one
//! `vkWaitSemaphores`; with none, for a change on the host. A wait for any of several semaphores
//! could end for either, but a driver with no such wait of its own spins in it (Mesa's common
//! runtime does), for as long as the GPU has work. So a change the host makes while that thread
//! waits on the GPU (a listener a host value reaches, a scheduled handler, a command buffer that
//! ends with nothing in flight, a loss) is a standby's ([`stand_by`]): it sleeps until one comes,
//! runs the rounds it asks for, and sleeps again. The completion thread ([`run`]) begins as the
//! one that leads and the host thread ([`run_standby`]) as the standby.
//!
//! **A round, and the lines.** A round takes what is due under [`Done::rounds`], in order: scheduled
//! handlers as the submit thread handed them over, command buffers as the GPU completed them, in
//! commit order, then listeners. The lock is let go while the program's code runs, so any thread
//! may take what is due next. What keeps a queue's handlers one at a time and in order is its line
//! ([`Line`]): while one of them runs, whatever else of the queue comes due is put behind it, and
//! whoever holds the rounds first once it returned goes on with that, the thread it ran on or
//! another. The device's listeners are one line too.
//! It is let go too while the round reads from the driver what the completed work left (its
//! timestamps, the clocks' calibration): such a call may wait, and on one driver does until the
//! whole device is idle (lavapipe). The thread is away meanwhile ([`Waiting::Reads`]), and a standby
//! runs what the submit thread hands over; whatever else comes due is behind what is being read
//! ([`Rounds::reading`]).
//! So a handler that does not return holds back its own line alone. A line stands only while a
//! handler runs, and a command buffer without a handler, of a queue without a line, makes none.
//!
//! **The order.** All of the program's code runs from [`round`], as one numbered handler after
//! another: a thread takes the first there is of what is due and may begin ([`Rounds::next`]), under
//! [`Done::rounds`], and gives it the next number ([`Done::take_turn`]), once the one numbered
//! before it began and returned, waits inside itself for another thread ([`waits_inside`]) or began
//! [`STAYS`] ago ([`Done::settled`]). So handlers begin in the order they came due in, whichever
//! threads run them, but behind one that stays; and where one command buffer waited on the GPU for
//! another queue's, its handlers never overtake that one's.
//!
//! **A handler that stays.** The thread that leads runs handlers itself, so none waits for another
//! thread to wake; while it is inside one it neither waits on the GPU nor takes what is due. Where
//! something may be held back so (more is due or in flight as the handler begins, or comes during
//! it), a standby is woken for one timed wait of [`STAYS`], and where the same handler still runs
//! as that ends, the standby leads from then on ([`Done::lead`]). Where the handler waits in a call
//! of the runtime's for what another thread does, a standby leads at once ([`waits_inside`]). The
//! thread the handler was on
//! ends that queue's line as it returns, and stands by. A thread that goes into a handler with no
//! standby left starts one, so there is always one while handlers run, up to
//! [`COMPLETION_THREADS`]; past that a handler that stays holds back what is behind it (the
//! runtime's README, Known gaps). A standby ends once another has slept beside it for [`SPARE`].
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
use crate::command::{
    self, CbInner, CommandBufferError, DeviceLoss, Gpu, Handler, Handlers, Pending,
};
use crate::counters::{os_thread_id, Counters, Gauge, Metric, HANDLER_STEPS};
use crate::device::{lock, Core};
use crate::error::Error;
use crate::event::{EventInner, Listener};
use crate::fault::{
    self, FaultRange, GpuProgress, LossMetBy, LossTiming, Timed, UnfinishedCommandBuffer,
};
use crate::queue::QueueInner;
use crate::record::Recorder;
use crate::submit::{Ended, Finished, Unsignalled, Upload, UPLOADS_KEPT};
use crate::times::{self, Calibration, Pair, Spans};
use ash::vk;
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// How long [`Done::wait`] waits on the GPU at a time before it checks for a loss, and how long
/// [`wait_through`] pauses after a failed call before it calls again.
pub(crate) const LOSS_POLL: Duration = Duration::from_millis(100);

/// How long the device completes nothing, with work in flight, before the runtime makes a
/// submission of its own (`Settle::ask`), and each time again until something completes: a driver
/// may tell a loss to a later submission alone, and never end the wait for the work the loss cut
/// off (NVIDIA's; the runtime's README, Known gaps). Work that runs longer than this takes one
/// command buffer that does no work behind it for each.
const LOSS_ASK: Duration = Duration::from_secs(5);

/// How long a handler runs on the thread that leads before a standby leads in its place, at most
/// twice this: the module doc. Long beside the handlers of a program that hands work on, short
/// beside a wait someone notices.
pub(crate) const STAYS: Duration = Duration::from_millis(10);

/// The most threads of the completion side: as many handlers may stay inside at once, but one, and
/// every other queue's go on.
pub(crate) const COMPLETION_THREADS: u32 = 64;

/// How long a standby sleeps beside another before it ends.
const SPARE: Duration = Duration::from_secs(1);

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
        let failed = (core.stands.fail_waits)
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

/// The completion side: what its threads have to do, and the device's progress semaphore.
pub(crate) struct Done {
    /// What is due and what a round carries to the next one, held by the thread that runs one but
    /// while the program's code runs. Taken before `state`, never under it.
    rounds: Mutex<Rounds>,
    state: Mutex<DoneState>,
    /// Wakes the thread that leads while it waits on the host.
    changed: Condvar,
    /// Wakes a standby, once `DoneState::asked`, `Done::watch` or `DoneState::over` is set.
    asked: Condvar,
    /// Which thread leads, and whether it is inside a handler: odd while it is. Only the thread
    /// that leads makes it odd, and whoever makes it even again leads: that thread as its handler
    /// returns, or the standby that takes its place, one exchange either way.
    lead: AtomicU64,
    /// The handlers taken that have not returned, the last of which the next one waits for
    /// ([`settled`](Self::settled)). Locked under `rounds`, and alone as a handler begins and
    /// returns.
    turns: Mutex<Turns>,
    /// Wakes the thread that waits for the last of `turns`.
    turned: Condvar,
    /// The standbys asleep, written under `state`.
    standing: AtomicU32,
    /// The completion side's threads.
    threads: AtomicU32,
    /// A standby is to look, [`STAYS`] from now, whether the handler the thread that leads is
    /// inside is still the same.
    watch: AtomicBool,
    /// How many times something was handed to the completion side, written under `state`: a thread
    /// that goes into a handler finds what came since it last read the state.
    handed: AtomicU64,
    /// Each batch signals its value when it completes.
    pub(crate) progress: vk::Semaphore,
    /// The highest progress value handed over ([`Done::submitted`]) that the completion thread has
    /// seen reached, or, at a loss, that the lost device's idle wait covered.
    completed: AtomicU64,
    /// The highest progress value a host wait saw reached, a round's or an event read's
    /// ([`EventInner::reached`]). Never raised at a loss, unlike `completed`.
    confirmed: AtomicU64,
    /// The highest progress value a submission was given, stored before its `vkQueueSubmit2`
    /// ([`Done::submitting`]). It stays where that call failed or its work was withdrawn, so it
    /// can be above every value the GPU was given to signal, never below one: [`judge`] is then
    /// the more lenient, and takes no live device for a lost one.
    submitted: AtomicU64,
    /// How far the GPU came in each command buffer [`AtLoss::unfinished`] names, read once with no
    /// lock of the state's held, as the driver may take its time ([`lose`]). A thread that meets
    /// the loss meanwhile waits for it.
    progress_at_loss: OnceLock<Vec<GpuProgress>>,
    /// For the device tests: the timed waits a standby began to watch a handler ([`Done::watch`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    watches: AtomicU64,
    /// For the device tests: the milliseconds a standby watches a handler for in [`STAYS`]' place; 0
    /// for its own.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) stays: AtomicU64,
    /// For the device tests: the step of its round the completion thread last entered
    /// ([`Done::enter`], [`Done::stall`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    step: Mutex<String>,
    /// For the device tests: run by the completion thread as it ends, once it let the lock go
    /// under which it took the events left for the last time.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) last_take: Mutex<Option<crate::encoded::Hook>>,
}

/// The handlers taken under [`Done::rounds`], numbered from 1.
#[derive(Default)]
struct Turns {
    /// The number of the last one, and how far it is.
    last: u64,
    ahead: Ahead,
    /// A thread waits for it.
    waited: bool,
    /// The numbers of those that have not returned.
    inside: Vec<u64>,
}

/// How far the handler taken last is, for the one after it.
#[derive(Clone, Copy, Default)]
enum Ahead {
    /// It returned, or waits inside itself for another thread.
    #[default]
    Past,
    /// It has not begun: its thread is on the way to it.
    Taken,
    /// It began then.
    Began(Instant),
}

struct DoneState {
    /// Scheduled and submitted handlers to run, in the order the submit thread came to them.
    told: Vec<Told>,
    /// Work submitted, by progress value: each retires once the progress semaphore reaches it.
    flight: VecDeque<Retiree>,
    /// Command buffers that ended without anything in flight: they retire at once.
    ended: Vec<Retiree>,
    /// Events with submitted signals the completion thread has not yet seen.
    watched: Vec<Arc<EventInner>>,
    /// Events whose listeners a host value may reach.
    fire: Vec<Arc<EventInner>>,
    waiting: Waiting,
    /// A standby has a round to run: a change came while the thread that leads waited on the GPU or
    /// was inside a handler ([`Done::wake`]).
    asked: bool,
    /// A standby sleeps the timed wait `Done::watch` asked for.
    watching: bool,
    /// The thread that led waits inside a handler and gave the lead up: whoever stands by next
    /// leads ([`waits_inside`]).
    vacant: bool,
    /// The thread that led has ended, and every standby ends too: nothing takes `fire` any more.
    over: bool,
    /// The ids of the completion side's threads that found no slot of `Gauges::threads` free
    /// ([`Done::joins`]).
    slotless: Vec<u64>,
    /// A value the counter read and the host wait then reported not reached: the next GPU wait is
    /// for it, so the thread sleeps until the wait agrees rather than reading the counter again.
    behind: Option<u64>,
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
    /// For the device tests: the progress value the completion thread's last GPU wait waits for
    /// ([`Done::stall`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    waits_for: u64,
}

/// Handlers the submit thread hands to the completion side ([`Done::tell`]).
pub(crate) enum Told {
    /// A command buffer scheduled whose status or handlers its queue's line gives
    /// (`command::run_scheduled`).
    Scheduled(Arc<CbInner>, Vec<Handler>),
    /// Its submitted handlers.
    Submitted(Arc<CbInner>, Vec<Handler>),
}

/// Where the thread that leads waits.
#[derive(Clone, Copy)]
enum Waiting {
    /// It does not: it reads the state before it next waits.
    Not,
    /// On the host, for a change of the state.
    Host,
    /// On the GPU, for the progress semaphore, so that more work in flight needs no wake.
    Gpu,
    /// It does not, but it is inside the driver, reading what completed work left ([`due`]), and
    /// reads the state again after it: more work in flight needs no wake either.
    Reads,
}

struct Retiree {
    value: u64,
    /// Of a held group's submission ([`Sent::held`]).
    held: bool,
    /// Its submission's progress value: the last of a group sent member by member. A member that
    /// retires before it, at a value of its own, feeds its queue's expected run only as that value
    /// retires, as it would with one signal for the group ([`Completion::expects`]).
    last: u64,
    item: Item,
}

impl Retiree {
    /// A command buffer that ended, at its own progress value, 0 where nothing of it is in flight:
    /// `held` and `last` as the fields say, `last` its own value where it is `None`.
    fn command((cb, pending): Ended, held: bool, last: Option<u64>) -> Retiree {
        let written = pending.stamps_written();
        let reaches = pending.reaches();
        let Pending {
            value,
            error,
            gpu,
            handlers,
            stamps,
            committed,
            ..
        } = pending;
        Retiree {
            value,
            held,
            last: last.unwrap_or(value),
            item: Item::Command {
                cb,
                gpu,
                handlers,
                error,
                stamps: stamps.map(|pair| (pair, written)),
                reaches,
                committed,
            },
        }
    }
}

/// The places of those of `ended` that may reach past what they keep ([`crate::reaching`]).
fn reaching(ended: &[Ended]) -> impl Iterator<Item = u64> + '_ {
    (ended.iter()).filter_map(|(_, pending)| pending.reaches())
}

impl DoneState {
    /// Puts a command buffer in flight, behind what retires no later than it.
    fn fly(&mut self, command: Retiree) {
        self.cbs_in_flight += 1;
        // Of one whose every segment was submitted: its value is its last segment's.
        if let Item::Command {
            cb, error: None, ..
        } = &command.item
        {
            cb.end.store(command.value, Ordering::Release);
        }
        let at = (self.flight).partition_point(|other| other.value <= command.value);
        self.flight.insert(at, command);
    }

    /// The uploads among the first `reached` in flight.
    fn uploads(&self, reached: usize) -> usize {
        let upload = |retiree: &&Retiree| matches!(retiree.item, Item::Upload(_));
        self.flight.range(..reached).filter(upload).count()
    }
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
        /// Its pair of timestamp queries, and how many of the two a submission wrote.
        stamps: Option<(Pair, u32)>,
        /// Its place where it may reach past what it keeps ([`Pending::reaches`]).
        reaches: Option<u64>,
        /// The host time at its commit, for a loss ([`UnfinishedCommandBuffer::committed`]).
        committed: u64,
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
    /// It needs the submit thread and the GPU alone, no round of the completion side: inside a
    /// handler it ends with the lead kept ([`waits_inside`] is for the waits that need one).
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
                            let by = matches!(reached_by_wait(core, value), Ok(true));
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

    /// Makes the progress semaphore.
    ///
    /// # Safety
    ///
    /// `device` is live.
    pub(crate) unsafe fn new(device: &ash::Device) -> Result<Done, Error> {
        let progress = timeline(device)?;
        Ok(Done {
            rounds: Mutex::new(Rounds::new()),
            state: Mutex::new(DoneState {
                told: Vec::new(),
                flight: VecDeque::new(),
                ended: Vec::new(),
                watched: Vec::new(),
                fire: Vec::new(),
                waiting: Waiting::Not,
                asked: false,
                watching: false,
                vacant: false,
                over: false,
                slotless: Vec::new(),
                behind: None,
                stop: false,
                lost: false,
                cbs_in_flight: 0,
                last_reached: None,
                loss: None,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                waits_for: 0,
            }),
            changed: Condvar::new(),
            asked: Condvar::new(),
            lead: AtomicU64::new(0),
            turns: Mutex::new(Turns::default()),
            turned: Condvar::new(),
            standing: AtomicU32::new(0),
            threads: AtomicU32::new(0),
            watch: AtomicBool::new(false),
            handed: AtomicU64::new(0),
            progress,
            completed: AtomicU64::new(0),
            confirmed: AtomicU64::new(0),
            submitted: AtomicU64::new(0),
            progress_at_loss: OnceLock::new(),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            watches: AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            stays: AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            step: Mutex::new("none yet".to_owned()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            last_take: Mutex::new(None),
        })
    }

    /// Destroys the semaphore.
    ///
    /// # Safety
    ///
    /// No pending work names it.
    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: the caller's contract.
        unsafe { device.destroy_semaphore(self.progress, None) };
    }

    fn lock(&self) -> MutexGuard<'_, DoneState> {
        lock(&self.state)
    }

    /// The highest progress value handed over ([`Done::submitted`]) that the completion thread has
    /// seen reached, or, at a loss, that the lost device's idle wait covered.
    pub(crate) fn completed(&self) -> u64 {
        self.completed.load(Ordering::SeqCst)
    }

    /// Whether the thread that leads waits on the GPU.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn waits_on_gpu(&self) -> bool {
        matches!(self.lock().waiting, Waiting::Gpu)
    }

    /// Whether the thread that leads waits on the GPU, reads from the driver or is inside a handler,
    /// so a round is a standby's.
    fn away(&self) -> bool {
        matches!(self.lock().waiting, Waiting::Gpu | Waiting::Reads)
            || self.lead.load(Ordering::SeqCst) & 1 == 1
    }

    /// Waits on the calling thread, up to `limit`, until progress `value` is reached, and confirms
    /// it: for a host wait for an event's value, which a round of the completion side would end
    /// late, as its handlers run in it. False where the device is lost, by a call of another
    /// thread's or as its own driver answers, whose wait may succeed at once, again and again; a
    /// call that fails otherwise pauses for `limit`.
    pub(crate) fn wait_signal(&self, core: &Core, value: u64, limit: Duration) -> bool {
        match reached_within(core, value, limit) {
            Ok(true) if self.lost_by_value(core).is_some() => return false,
            Ok(true) => {
                self.confirm(value);
                return true;
            }
            Ok(false) => {}
            Err(loss) if loss.result == vk::Result::ERROR_DEVICE_LOST => return false,
            Err(_) => std::thread::sleep(limit),
        }
        !self.lock().lost
    }

    /// The highest progress value a host wait saw reached.
    pub(crate) fn confirmed(&self) -> u64 {
        self.confirmed.load(Ordering::Acquire)
    }

    /// A host wait saw progress `value` reached: the highest one a wait did.
    pub(crate) fn confirm(&self, value: u64) -> u64 {
        self.confirmed.fetch_max(value, Ordering::AcqRel).max(value)
    }

    /// Whether the GPU reached progress `value`, a submission's, by a host wait of no time, made
    /// where none confirmed it before: false on a lost device, by the wait's failure, by a counter
    /// that reads as a lost device's behind a wait answered with success, and once the completion
    /// side has learned of the loss. The counter is read behind another's wait too: a round confirms
    /// a single value in flight before it knows of a loss (the module doc).
    pub(crate) fn passed(&self, core: &Core, value: u64) -> bool {
        let reached = self.confirmed() >= value || reached_by_wait(core, value) == Ok(true);
        if !reached || self.lost_by_value(core).is_some() || self.lock().lost {
            return false;
        }
        self.confirm(value);
        true
    }

    /// From the submit thread, before the `vkQueueSubmit2` calls that signal the progress semaphore
    /// up to `value`: no value the GPU signals is above the highest given here.
    pub(crate) fn submitting(&self, value: u64) {
        self.submitted.store(value, Ordering::Release);
    }

    /// Whether every submission made has completed, by a host wait of no time, which orders what the
    /// caller does next after all of them. The caller holds the runtime queue's lock, so none is
    /// made until it lets go. A submission whose call failed, or whose work was withdrawn, may
    /// leave it false until a later one completes.
    ///
    /// Err: [`Error::Vulkan`] where the wait fails.
    #[cfg(unix)]
    pub(crate) fn all_reached(&self, core: &Core) -> Result<bool, Error> {
        let semaphores = [self.progress];
        let values = [self.submitted.load(Ordering::Acquire)];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the progress semaphore is the device's, live while the core is.
        match unsafe { core.device.wait_semaphores(&wait, 0) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(result) => Err(Error::vulkan("vkWaitSemaphores")(result)),
        }
    }

    /// The progress semaphore's counter, a value a submission was given ([`judge`]).
    ///
    /// Err: the loss a failed read names, or the lost device a value above every submission's is.
    pub(crate) fn read(&self, core: &Core) -> Result<u64, DeviceLoss> {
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
    /// it; None while the completion side has not learned of a loss, and read what goes with it
    /// ([`Device::loss_timing`](crate::Device::loss_timing)).
    pub(crate) fn loss_timing(&self) -> Option<LossTiming> {
        let progress = self.progress_at_loss.get()?;
        let state = self.lock();
        let loss = state.loss.as_ref()?;
        let (last_completion, in_flight) = match state.last_reached {
            Some((seen, in_flight)) => (Some(seen), in_flight),
            None => (None, 0),
        };
        Some(LossTiming {
            at: loss.at,
            met_by: loss.met_by,
            last_completion,
            in_flight,
            call_nanos: loss.call.map(|call| call.nanos),
            call_met_free: loss.call.and_then(|call| call.met_free),
            frees_in_flight: loss.frees_in_flight,
            freed: loss.freed.clone(),
            unfinished: (loss.unfinished.iter().zip(progress))
                .map(|(unfinished, &progress)| UnfinishedCommandBuffer {
                    progress,
                    ..unfinished.named.clone()
                })
                .collect(),
            pipelines_destroyed: loss.pipelines_destroyed.clone(),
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

    /// How long a standby watches a handler before it leads in its place: [`STAYS`], or what a
    /// device test set.
    fn stays(&self) -> Duration {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let set @ 1.. = self.stays.load(Ordering::Relaxed) {
            return Duration::from_millis(set);
        }
        STAYS
    }

    /// For the device tests: how many times a standby watched a handler for [`STAYS`].
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn watches(&self) -> u64 {
        self.watches.load(Ordering::SeqCst)
    }

    /// For the device tests: no round begins, nor goes on past the handler it is in, until what this
    /// answers drops: the completion side as a host that runs its threads late leaves it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_rounds(&self) -> MutexGuard<'_, Rounds> {
        lock(&self.rounds)
    }

    /// For the device tests: whether the thread that leads is inside a handler.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn inside_one(&self) -> bool {
        self.lead.load(Ordering::SeqCst) & 1 == 1
    }

    /// For the device tests: the progress value the completion thread waits on the GPU for, where
    /// it does.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gpu_wait(&self) -> Option<u64> {
        let state = self.lock();
        matches!(state.waiting, Waiting::Gpu).then_some(state.waits_for)
    }

    /// For the device tests: what the completion side holds, read at once, for a wait that timed
    /// out. The command buffers in flight (submitted and not retired) among its retirees; the
    /// oldest retiree's progress value, the progress semaphore's counter, and whether a wait of
    /// timeout 0 on that value reports it reached (the oldest's fence: signalled or not); and
    /// where the completion thread waits, with the value of its GPU wait, or, in no wait of its
    /// own, the step last entered of a round ([`Done::enter`]). Its lock is tried for a second: one
    /// held longer is named, not waited for.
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
                let reached = match reached_by_wait(core, oldest.value) {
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
            Waiting::Reads => "inside the driver, reading what completed work left".to_owned(),
            Waiting::Host => "on the host, for a change of the completion side's state".to_owned(),
            Waiting::Gpu => format!(
                "on the GPU, for progress {}; the host thread {}, the step last entered of a \
                 round {}",
                state.waits_for,
                match state.asked {
                    true => "asked for a round it has not begun",
                    false => "not asked",
                },
                lock(&self.step)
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

    /// Has a round run for a change of the state: by the thread that leads where it waits on the host
    /// or waits for nothing, as it reads the state before it next waits, and by a standby where that
    /// thread waits on the GPU, which nothing but the GPU ends, or is inside the driver or a
    /// handler. With
    /// `flight_only` (the change is only more work in flight, or what is seen complete no earlier
    /// than the work that thread waits for) a wait on the GPU needs no round, its end brings one,
    /// and a handler is watched ([`watch`](Self::watch)), as nobody waits for that work while
    /// it runs.
    fn wake(&self, state: &mut DoneState, flight_only: bool) {
        // Before `lead` is read, as a thread that goes into a handler makes that odd before it reads
        // this: one of the two finds the other.
        let handed = self.handed.load(Ordering::Relaxed);
        self.handed.store(handed + 1, Ordering::SeqCst);
        let inside = || self.lead.load(Ordering::SeqCst) & 1 == 1;
        match state.waiting {
            Waiting::Not if inside() => {
                state.asked |= !flight_only;
                if !self.watch.swap(true, Ordering::SeqCst) || !flight_only {
                    self.asked.notify_one();
                }
            }
            Waiting::Not => {}
            Waiting::Host => {
                state.waiting = Waiting::Not;
                self.changed.notify_one();
            }
            Waiting::Gpu | Waiting::Reads if flight_only => {}
            Waiting::Gpu | Waiting::Reads => {
                state.asked = true;
                self.asked.notify_one();
            }
        }
    }

    /// The turns, once the handler taken last returned, waits inside itself for another thread or
    /// began [`STAYS`] ago. Called with `rounds` held, so none is taken meanwhile.
    fn settled(&self) -> MutexGuard<'_, Turns> {
        let mut turns = lock(&self.turns);
        loop {
            let left = match turns.ahead {
                Ahead::Past => return turns,
                // Its thread needs no lock this one holds to get there.
                Ahead::Taken => None,
                Ahead::Began(at) => Some(STAYS.saturating_sub(at.elapsed())),
            };
            if left == Some(Duration::ZERO) {
                return turns;
            }
            turns.waited = true;
            turns = match left {
                None => (self.turned.wait(turns)).unwrap_or_else(PoisonError::into_inner),
                Some(left) => {
                    let woken = self.turned.wait_timeout(turns, left);
                    woken.unwrap_or_else(PoisonError::into_inner).0
                }
            };
        }
    }

    /// The number of a handler just taken, once the one before it lets it begin
    /// ([`settled`](Self::settled)). Called with `rounds` held.
    fn take_turn(&self) -> u64 {
        let mut turns = self.settled();
        turns.last += 1;
        turns.ahead = Ahead::Taken;
        turns.waited = false;
        let turn = turns.last;
        turns.inside.push(turn);
        turn
    }

    /// The handler of the number `turn` is as far as `ahead`: where it is the last one taken, the
    /// thread that waits for it looks again.
    fn turn_at(&self, turns: &mut Turns, turn: u64, ahead: Ahead) {
        if turns.last == turn {
            turns.ahead = ahead;
            if turns.waited {
                self.turned.notify_one();
            }
        }
    }

    /// The handler of the number `turn` returned.
    fn end_turn(&self, turn: u64) {
        let mut turns = lock(&self.turns);
        turns.inside.retain(|&inside| inside != turn);
        self.turn_at(&mut turns, turn, Ahead::Past);
    }

    /// Runs `run`, the program's code of the number `turn` ([`take_turn`](Self::take_turn)), with no
    /// lock held; `leads` says whether this thread leads, and is answered again as `run` returned: a
    /// standby may lead in its place by then. Where something may be held back meanwhile (`wary`), a
    /// standby watches.
    fn inside(
        &self,
        core: &Arc<Core>,
        (of, turn): (Of, u64),
        leads: bool,
        wary: Wary,
        run: impl FnOnce(),
    ) -> bool {
        let mut at = 0;
        if leads {
            at = self.lead.load(Ordering::Relaxed) + 1;
            self.lead.store(at, Ordering::SeqCst);
        }
        if self.standing.load(Ordering::SeqCst) == 0 {
            crate::device::stand_by(core);
        }
        let held = || wary.more || self.handed.load(Ordering::SeqCst) != wary.heard;
        // Under the lock, so a standby between its look at the state and its sleep is woken.
        if !leads && wary.left {
            let mut state = self.lock();
            state.asked = true;
            self.asked.notify_one();
        } else if leads && held() && !self.watch.swap(true, Ordering::SeqCst) {
            let state = self.lock();
            self.asked.notify_one();
            drop(state);
        }
        let core = Arc::as_ptr(core);
        INSIDE.set(Some(Inside { core, of, turn, at }));
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        // SAFETY: the caller's `Arc` keeps the core until this returns.
        (unsafe { &*core }.pool).meet(|at| matches!(at, crate::memory::GateAt::Taken));
        self.turn_at(&mut lock(&self.turns), turn, Ahead::Began(Instant::now()));
        run();
        INSIDE.set(None);
        self.end_turn(turn);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        // SAFETY: the caller's `Arc` keeps the core until this returns.
        (unsafe { &*core }.pool).meet(|at| matches!(at, crate::memory::GateAt::Returned));
        leads
            && (self.lead)
                .compare_exchange(at, at + 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
    }

    /// Gives the lead up, where the thread inside the handler that made [`lead`](Self::lead) `at`
    /// still leads, to whoever stands by.
    fn give_lead(&self, at: u64) {
        let mut state = self.lock();
        let gave = (self.lead).compare_exchange(at, at + 1, Ordering::SeqCst, Ordering::SeqCst);
        if gave.is_ok() {
            state.vacant = true;
            self.asked.notify_one();
        }
    }

    /// Counts one more thread of the completion side, from the thread about to start it, so that the
    /// count is not late by the time the system takes to run it; false where there are
    /// [`COMPLETION_THREADS`].
    pub(crate) fn one_more(&self, counters: &Counters) -> bool {
        (self.threads)
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |threads| {
                (threads < COMPLETION_THREADS).then_some(threads + 1)
            })
            .inspect(|_| counters.rise(Gauge::CompletionThreads))
            .is_ok()
    }

    /// One thread of the completion side less.
    pub(crate) fn one_less(&self, counters: &Counters) {
        self.threads.fetch_sub(1, Ordering::SeqCst);
        counters.fall(Gauge::CompletionThreads);
    }

    /// The calling thread, counted, joins the completion side. One that found no slot of
    /// `Gauges::threads` free takes that of the next of the side's threads that ends
    /// ([`leaves`](Self::leaves)), so the threads that stay are the ones listed.
    fn joins(&self, counters: &Counters) {
        let id = os_thread_id();
        if !counters.has_slot(id) {
            self.lock().slotless.push(id);
        }
    }

    /// The calling thread leaves the completion side as it ends.
    fn leaves(&self, counters: &Counters) {
        let id = os_thread_id();
        let mut state = self.lock();
        match state.slotless.iter().position(|&other| other == id) {
            Some(at) => {
                state.slotless.swap_remove(at);
            }
            None => {
                if let Some(next) = state.slotless.pop() {
                    counters.slot_of(id, next);
                }
            }
        }
        drop(state);
        self.one_less(counters);
    }

    /// From the submit thread: handlers it came to, in their order, each command buffer's before
    /// the submission it is in is handed over ([`submitted`](Self::submitted)) or it is ended
    /// ([`end_all`](Self::end_all)), so its completed handlers come behind them.
    pub(crate) fn tell(&self, told: &mut Vec<Told>) {
        if told.is_empty() {
            return;
        }
        let mut state = self.lock();
        state.told.append(told);
        self.wake(&mut state, false);
    }

    /// Waits until the progress semaphore reaches `value`, or the device is lost by a call of
    /// another thread's, which ends the wait within [`LOSS_POLL`]: the driver may never end one
    /// for work a fault cut off (the runtime's README, Known gaps). At a loss the driver may still
    /// run what it was given, so the caller gives nothing back by this wait's end; [`Done::wait`]
    /// is for one that does, on any thread but the submit thread, whose end it waits for. `each`
    /// runs every [`LOSS_POLL`] of the wait, with no lock held. Err: the failed call's result.
    pub(crate) fn wait_or_loss(
        &self,
        core: &Core,
        value: u64,
        mut each: impl FnMut(),
    ) -> Result<(), vk::Result> {
        let semaphores = [self.progress];
        let values = [value];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        loop {
            // SAFETY: the progress semaphore is the device's, live while the core is.
            match unsafe { (core.device).wait_semaphores(&wait, LOSS_POLL.as_nanos() as u64) } {
                Err(vk::Result::TIMEOUT) if !self.lock().lost => each(),
                Err(vk::Result::TIMEOUT) => return Ok(()),
                result => return result,
            }
        }
    }

    /// The completion thread's wait on the GPU ([`wait_or_loss`](Self::wait_or_loss)). Each
    /// [`LOSS_ASK`] of it in which nothing completed, the device is asked by a submission, whose
    /// refusal loses it. Err: the failed call's result, which loses the device.
    fn wait_gpu(&self, core: &Core, value: u64) -> Result<(), vk::Result> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        core.counters.gpu_wait(1);
        let (mut since, mut seen) = (Instant::now(), self.completed());
        let result = self.wait_or_loss(core, value, || {
            if since.elapsed() < LOSS_ASK {
                return;
            }
            since = Instant::now();
            // The wait may be for work behind the oldest, which completes meanwhile.
            let reached = self.read(core).unwrap_or(seen);
            if std::mem::replace(&mut seen, reached) != reached {
                return;
            }
            if let Some(loss) = core.settle.ask(core) {
                lose(core, LossMetBy::CompletionThread, None, || {
                    fault::report(core, loss)
                });
            }
        });
        // For the device tests: the wait fails as out of host memory once the driver's call
        // returned (`Stands::fail_gpu_waits`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if (core.stands.fail_gpu_waits)
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_ok()
        {
            return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        }
        result
    }

    /// From the submit thread: a submission passed to `vkQueueSubmit2` (`sent`). Its command
    /// buffers retire in order, each once its own progress value is reached (the submission's, or
    /// where it goes member by member its part's), each ended one with its error; its uploads and
    /// the copy-ins it took once the submission completes. One whose own value none of these has,
    /// as it ends in a command buffer's part, is still seen complete ([`Item::Part`]). An event of
    /// `watch` signals with the submission's own progress value, so a thread that waits for an
    /// earlier one is left to wait ([`wake`](Self::wake)) and reads the event as it wakes for that.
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
        let ends = |(_, pending): &Finished| pending.value == value;
        let part = uploads.is_empty() && copy_ins.is_empty() && !finished.iter().any(ends);
        core.pool.reaching.handed_over(reaching(&finished));
        let mut state = self.lock();
        let retiree = |item| Retiree {
            value,
            held,
            last: value,
            item,
        };
        if part {
            state.flight.push_back(retiree(Item::Part));
        }
        let uploads = uploads.into_iter().map(Box::new).map(Item::Upload);
        let copy_ins = copy_ins.into_iter().map(Item::CopyIn);
        (state.flight).extend(uploads.chain(copy_ins).map(retiree));
        for command in finished {
            state.fly(Retiree::command(command, held, Some(value)));
        }
        let back = state.flight.back().map(|retiree| retiree.value);
        debug_assert_eq!(
            back,
            Some(value),
            "the last value in flight is the submission's"
        );
        state.watched.extend(watch);
        self.wake(&mut state, true);
    }

    /// From a thread that saw progress `value` complete: where more than [`UPLOADS_KEPT`] uploads up
    /// to it are still in flight, gives back what they hold and their recorders, on this thread. A
    /// round of the completion side does so otherwise, and may take [`STAYS`] to begin while a
    /// handler or a listener runs, whose own calls may be what uploads. The GPU is done with each,
    /// and nothing else of the
    /// round's order depends on it: the last retiree up to `value` stays in its place, as an
    /// [`Item::Part`] where it was an upload, so the round sees the same progress. An upload the
    /// submit thread has not handed over yet stays too, for a later call or the round.
    pub(crate) fn give_back_uploads(&self, core: &Core, value: u64) {
        let mut state = self.lock();
        let reached = state
            .flight
            .partition_point(|retiree| retiree.value <= value);
        if state.uploads(reached) <= UPLOADS_KEPT {
            return;
        }
        let mut uploads = Vec::new();
        let mut at = 0;
        state.flight.retain_mut(|retiree| {
            at += 1;
            match retiree.item {
                Item::Upload(_) | Item::Part if at <= reached => {
                    uploads.push(std::mem::replace(&mut retiree.item, Item::Part));
                    at == reached
                }
                _ => true,
            }
        });
        drop(state);
        for item in uploads {
            if let Item::Upload(upload) = item {
                upload.retire(core);
            }
        }
    }

    /// [`give_back_uploads`](Self::give_back_uploads) up to the progress the semaphore reached, from
    /// a thread that waited for none of it: the reaper, as it looks at a texture released while an
    /// upload held it. The semaphore is read only where more than [`UPLOADS_KEPT`] uploads are in
    /// flight. A lost device's stay for the round.
    pub(crate) fn give_back_reached(&self, core: &Core) {
        {
            let state = self.lock();
            if state.uploads(state.flight.len()) <= UPLOADS_KEPT {
                return;
            }
        }
        if let Ok(value) = self.read(core) {
            self.give_back_uploads(core, value);
        }
    }

    /// Command buffers that retire with no submission of their own, each with its error where
    /// it ended: each retires once what it had in flight completes, at once where it had nothing
    /// in flight. One that retires no earlier than the oldest work in flight, which the thread
    /// already waits for, leaves it to wait ([`wake`](Self::wake)).
    pub(crate) fn end_all(&self, core: &Core, ended: Vec<Ended>) {
        if ended.is_empty() {
            return;
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (core.pool).meet(|at| matches!(at, crate::memory::GateAt::Ended));
        core.pool.reaching.handed_over(reaching(&ended));
        let mut state = self.lock();
        let front = state.flight.front().map(|retiree| retiree.value);
        let mut flight_only = true;
        for command in ended {
            let retiree = Retiree::command(command, false, None);
            let value = retiree.value;
            flight_only &= value > 0 && front.is_some_and(|front| front <= value);
            if value == 0 {
                state.ended.push(retiree);
            } else {
                state.fly(retiree);
            }
        }
        self.wake(&mut state, flight_only);
    }

    /// A host value of `event` may reach some of its listeners. None runs once the completion
    /// thread has ended ([`Device::quiesce`](crate::Device::quiesce)): an event left for it would
    /// hold the core, which holds this, for ever.
    pub(crate) fn fire(&self, event: Arc<EventInner>) {
        let mut state = self.lock();
        if state.over {
            return;
        }
        state.fire.push(event);
        self.wake(&mut state, false);
    }

    /// Tells the completion thread to end once nothing is in flight. The submit thread tells it
    /// as it ends, after the last command buffers it ended came here, so none comes after the
    /// thread. The thread ends then whatever a stop's deadline was: one past a quiesce's deadline
    /// ends alone, once the GPU completed what was in flight and it retired that, so nothing in
    /// flight is left holding what it used, the core among it; the teardown joins it.
    /// A thread that waits on the GPU reads the stop once that work completes, and needs no round
    /// for it.
    pub(crate) fn stop(&self) {
        let mut state = self.lock();
        state.stop = true;
        self.wake(&mut state, true);
    }
}

/// The device is lost, or a submission failed, its failing call timed as `call` where the runtime
/// timed it: the submit thread ends what it holds and every later commit, and the completion side
/// ends what is in flight once the device is idle, without waiting on the GPU again. The one way a
/// loss is told, whoever met it, with no lock of the completion side's state held. The loss's time
/// and what is read with it are kept first, before `loss`, which may ask the driver for its fault
/// report, answers it, so they are set before [`Device::loss`](crate::Device::loss) answers the loss
/// ([`Done::loss_timing`]); and the submit side has it before the completion side's state says
/// lost, so before any command buffer ends with it.
///
/// The timestamps of the command buffers in flight are read before any other call at the driver, its
/// fault report among them: a driver may refuse the read once a call of its own told it of the loss.
pub(crate) fn lose(
    core: &Core,
    by: LossMetBy,
    call: Option<Timed>,
    loss: impl FnOnce() -> DeviceLoss,
) {
    lose_with(core, by, call, Vec::new(), loss);
}

/// [`lose`], where a round took the command buffers `taken` from flight as complete before it found
/// the device lost: the loss names them first.
fn lose_with(
    core: &Core,
    by: LossMetBy,
    call: Option<Timed>,
    taken: Vec<Unfinished>,
    loss: impl FnOnce() -> DeviceLoss,
) {
    let stamps = core.done.lock().loss_seen(core, by, call, taken);
    (core.done.progress_at_loss).get_or_init(|| progress(core, &stamps));
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    core.stands.lost.store(true, Ordering::SeqCst);
    let loss = loss();
    core.work.lose(loss);
    let mut state = core.done.lock();
    state.lost = true;
    core.done.wake(&mut state, false);
}

/// How far the GPU came in the command buffer of each of `stamps`, one read of each pair
/// ([`Pair::written`]) until the driver refuses one, whose answer stands for the rest. A read of a
/// pool's whole range would take in queries of command buffers another thread retires, and resets,
/// meanwhile (`VUID-vkResetQueryPool-firstQuery-02742`).
fn progress(core: &Core, stamps: &[AtLossStamps]) -> Vec<GpuProgress> {
    let mut refused = None;
    (stamps.iter())
        .map(|&stamps| match (stamps, refused) {
            (AtLossStamps::None, _) => GpuProgress::Untimed,
            (AtLossStamps::Read(progress), _) => progress,
            (AtLossStamps::Unread(_), Some(result)) => GpuProgress::Refused(result),
            (AtLossStamps::Unread(pair), None) => pair.written(core).unwrap_or_else(|result| {
                refused = Some(result);
                GpuProgress::Refused(result)
            }),
        })
        .collect()
}

/// The timestamps of a command buffer in flight at a loss.
#[derive(Clone, Copy)]
enum AtLossStamps {
    /// No submission of it writes any.
    None,
    /// To be read.
    Unread(Pair),
    /// Read already.
    Read(GpuProgress),
}

/// A command buffer a loss names.
struct Unfinished {
    /// Its [`progress`](UnfinishedCommandBuffer::progress) not yet read.
    named: UnfinishedCommandBuffer,
    /// What that is read by.
    stamps: AtLossStamps,
}

/// What the completion side reads once, as it learns of the device's first loss
/// ([`Done::loss_timing`]).
struct AtLoss {
    /// The host time it learned of the loss.
    at: u64,
    /// Who met it.
    met_by: LossMetBy,
    /// The failing call, where the runtime timed it.
    call: Option<Timed>,
    /// `Gauges::frees_in_flight` then.
    frees_in_flight: u64,
    /// The ranges freed from [`fault::TRAIL`] before the last completion on, oldest first.
    freed: Vec<FaultRange>,
    /// The oldest [`fault::UNFINISHED`] command buffers in flight then, oldest first.
    unfinished: Vec<Unfinished>,
    /// When the reaper last destroyed pipelines before it (`Reaper::pipelines_destroyed`).
    pipelines_destroyed: Vec<u64>,
}

impl DoneState {
    /// A loss came, its failing call timed as `call` where the runtime timed it: for the first,
    /// its host time is read once, with the frees in flight, the ranges freed from
    /// [`fault::TRAIL`] before the last completion on (before the loss, where the completion
    /// thread saw none), the command buffers in flight, `taken` first, with what each holds, and the
    /// last pipelines destroyed. Answers the timestamps of the command buffers the first loss
    /// names. The device's book of ranges, the contents' creations and the
    /// reaper's times take their own locks under this one, as nothing that holds one of those
    /// takes this one.
    fn loss_seen(
        &mut self,
        core: &Core,
        met_by: LossMetBy,
        call: Option<Timed>,
        taken: Vec<Unfinished>,
    ) -> Vec<AtLossStamps> {
        let flight = &mut self.flight;
        let last_reached = self.last_reached;
        let loss = self.loss.get_or_insert_with(|| {
            let at = times::host_time();
            let stopped = last_reached.map_or(at, |(seen, _)| seen.min(at));
            let in_flight = flight.iter_mut().filter_map(Retiree::unfinished);
            AtLoss {
                at,
                met_by,
                call,
                frees_in_flight: core.counters.live(Gauge::FreesInFlight),
                freed: core.spans.freed_since(stopped.saturating_sub(fault::TRAIL)),
                unfinished: (taken.into_iter().chain(in_flight))
                    .take(fault::UNFINISHED)
                    .collect(),
                pipelines_destroyed: core.reaper.pipelines_destroyed(),
            }
        });
        (loss.unfinished.iter())
            .map(|unfinished| unfinished.stamps)
            .collect()
    }
}

/// What a command buffer's, an upload's or a copy-in's retirement gives back once its round's
/// handlers and listeners returned ([`run`](Self::run)), so no handler and no wait stands behind
/// it: its recorder, whose command pool is reset (`vkResetCommandPool`). What else a command buffer
/// used goes back once its own handlers returned, before its wait returns (`command::retire`).
#[derive(Default)]
pub(crate) struct Recycle {
    pub(crate) recorder: Option<Recorder>,
}

impl Recycle {
    /// Gives it back.
    pub(crate) fn run(self, core: &Core) {
        if let Some(recorder) = self.recorder {
            core.recorders.give_back(core, recorder);
        }
    }
}

impl Retiree {
    /// Retires it, a command buffer by its `completion`, but for its handlers and what comes after
    /// them. What anything else gives back once the round's handlers returned joins `recycles`.
    fn retire(
        self,
        core: &Core,
        completion: Completion<'_>,
        recycles: &mut Vec<Recycle>,
    ) -> Option<command::Retired> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        core.done.enter(format!(
            "retiring {} of progress {}",
            match self.item {
                Item::Command { .. } => "a command buffer",
                Item::Upload(_) => "an upload",
                Item::CopyIn(_) => "a copy-in",
                Item::Part => "a command buffer's part",
            },
            self.value
        ));
        match self.item {
            Item::Command {
                cb,
                gpu,
                handlers,
                error,
                stamps,
                reaches: _,
                committed: _,
            } => {
                return Some(command::retire(
                    core, cb, gpu, handlers, error, stamps, completion,
                ))
            }
            Item::Upload(upload) => recycles.push(upload.answer()),
            Item::CopyIn(copy_in) => recycles.push(copy_in.answer()),
            Item::Part => {}
        }
        None
    }

    /// A completed command buffer's two timestamps, where it recorded both: the read does not
    /// wait (`readback::timestamps`), so a pair a cancelled submission never wrote reads as none.
    fn stamps(&self, core: &Core) -> Option<(u64, u64)> {
        match &self.item {
            Item::Command {
                error: None,
                stamps: Some((pair, 2)),
                ..
            } => {
                // For the device tests: a lost device's answer (`Stands::lost_answers`), counted
                // as a pair read as not available is. Lavapipe's read waits for the work the tests
                // hold, where a driver answers that it wrote none.
                #[cfg(all(test, m2v_cpu_icd))]
                if core.stands.lost_answers.load(Ordering::SeqCst) {
                    core.counters.count(Metric::StampsNotAvailable);
                    return None;
                }
                // SAFETY: the pair's pool is the device's, and only this command buffer's
                // retirement resets its two queries, after this read.
                unsafe { pair.times(&core.device, &core.counters) }
            }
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
                stamps: Some((_, 2)),
                ..
            }
        )
    }

    /// The timestamps of a command buffer in flight at a loss: none for anything else.
    fn at_loss(&self) -> AtLossStamps {
        match self.item {
            Item::Command {
                stamps: Some((pair, 1..)),
                ..
            } => AtLossStamps::Unread(pair),
            _ => AtLossStamps::None,
        }
    }

    /// A command buffer in flight at the loss, as its record names it: nothing resets its timestamp
    /// queries from now on ([`Pair::at_loss`]).
    fn unfinished(&mut self) -> Option<Unfinished> {
        let unread = self.at_loss();
        let Item::Command {
            cb,
            gpu,
            committed,
            stamps,
            ..
        } = &mut self.item
        else {
            return None;
        };
        if let Some((pair, _)) = stamps {
            pair.at_loss = true;
        }
        let named = UnfinishedCommandBuffer {
            tag: cb.tag(),
            queue: cb.queue.number,
            committed: *committed,
            progress: GpuProgress::Untimed,
            pipelines: gpu.kept.held_pipelines(),
        };
        Some(Unfinished {
            named,
            stamps: unread,
        })
    }

    /// In flight at a loss: a command buffer ends with it, so nothing of it is read.
    fn lost(mut self) -> Retiree {
        if let Item::Command { error, .. } = &mut self.item {
            error.get_or_insert(CommandBufferError::DeviceLost { in_flight: true });
        }
        self
    }
}

/// The host times of a round of the completion thread's steps, which split each of its command
/// buffers' spans from their GPU end to their handlers (`Metrics::gpu_end_to_handler_steps_nanos`).
#[derive(Clone, Copy)]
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

/// A new timeline semaphore at 0.
pub(crate) fn timeline(device: &ash::Device) -> Result<vk::Semaphore, Error> {
    let mut kind = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
    // SAFETY: the device is live, and timeline semaphores are in the floor.
    unsafe { device.create_semaphore(&info, None) }.map_err(Error::vulkan("vkCreateSemaphore"))
}

/// The counter of `semaphore`, a timeline semaphore of the device, as its driver answers it.
pub(crate) fn counter(core: &Core, semaphore: vk::Semaphore) -> Result<u64, vk::Result> {
    // For the device tests: a lost device's answer (`Stands::lost_answers`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if core.stands.lost_answers.load(Ordering::SeqCst) {
        return Ok(u64::MAX);
    }
    // SAFETY: the semaphore is a timeline semaphore of the device.
    unsafe { core.device.get_semaphore_counter_value(semaphore) }
}

/// [`reached_within`] with a timeout of 0.
pub(crate) fn reached_by_wait(core: &Core, value: u64) -> Result<bool, DeviceLoss> {
    reached_within(core, value, Duration::ZERO)
}

/// Whether a host wait on the progress semaphore for `value` reports it reached within `limit`.
///
/// Err: the loss a failed wait names.
fn reached_within(core: &Core, value: u64, limit: Duration) -> Result<bool, DeviceLoss> {
    let semaphores = [core.done.progress];
    let values = [value];
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(&semaphores)
        .values(&values);
    // For the device tests: a lost device's answer (`Stands::lost_answers`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if core.stands.lost_answers.load(Ordering::SeqCst) {
        return Ok(true);
    }
    // SAFETY: the progress semaphore is the device's, live while the core is.
    match unsafe { core.device.wait_semaphores(&wait, nanos(limit)) } {
        Ok(()) => Ok(true),
        Err(vk::Result::TIMEOUT) => Ok(false),
        Err(result) => Err(DeviceLoss::of("vkWaitSemaphores")(result)),
    }
}

/// What a thread that goes into a handler knows of the rest ([`Done::inside`]).
#[derive(Clone, Copy)]
struct Wary {
    /// Something else is due or in flight.
    more: bool,
    /// Something is due of another line, which this thread leaves there: where it does not lead, the
    /// thread that does may wait on the GPU for long, so another standby takes it.
    left: bool,
    /// [`Done::handed`] as the state was last read.
    heard: u64,
}

/// What retires, with its timestamps where it wrote both, in the round that saw it complete.
struct Retiring {
    retiree: Retiree,
    stamps: Option<(u64, u64)>,
    round: Round,
}

/// A listener with the value it is told, the round's first where so marked.
struct Hears {
    listener: Listener,
    value: u64,
    first: bool,
}

/// Whose handlers run one at a time, in order.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Of {
    /// The queue at this address, which what is in its line keeps.
    Queue(usize),
    /// The device's listeners.
    Listeners,
}

/// The handler or the listener this thread is inside.
#[derive(Clone, Copy)]
struct Inside {
    /// The device whose completion side this thread is of, live until the handler returned.
    core: *const Core,
    of: Of,
    /// Its number ([`Done::take_turn`]).
    turn: u64,
    /// [`Done::lead`] as the handler began, odd, where this thread leads; else 0.
    at: u64,
}

thread_local! {
    static INSIDE: Cell<Option<Inside>> = const { Cell::new(None) };
}

/// Whether this thread is inside a handler of `queue`'s. No other handler of the queue runs, and
/// none of its command buffers completes for the program, before that one returned.
pub(crate) fn inside_one_of(queue: &Arc<QueueInner>) -> bool {
    INSIDE
        .get()
        .is_some_and(|inside| inside.of == Of::Queue(Arc::as_ptr(queue) as usize))
}

/// Before a wait of the program's for what another thread does. Inside a handler, the next handler
/// begins from now, not [`STAYS`] later, and where the handler's thread leads, whoever stands by
/// leads: what the wait is for may be the completion side's to do. Called with no lock of the
/// runtime's held.
pub(crate) fn waits_inside() {
    let Some(inside) = INSIDE.get() else {
        return;
    };
    INSIDE.set(Some(Inside { at: 0, ..inside }));
    // SAFETY: `Done::inside`, further up this thread's stack, borrows the core until the handler
    // returned, and clears `INSIDE` then.
    let done = &unsafe { &*inside.core }.done;
    done.turn_at(&mut lock(&done.turns), inside.turn, Ahead::Past);
    if inside.at != 0 {
        done.give_lead(inside.at);
    }
}

/// A queue one of whose handlers runs, or the listeners as one of them does, and what came due of
/// it meanwhile, in its order.
struct Line {
    of: Of,
    /// The queue; None for the listeners.
    queue: Option<Arc<QueueInner>>,
    /// The number of the handler that runs, or that returned and whose thread has not come back to
    /// the rounds.
    turn: u64,
    /// Each with its number among all that went behind a line, which orders them across lines.
    behind: VecDeque<(u64, Due)>,
}

/// What waits in a line.
enum Due {
    Told(Told),
    Retiring(Box<Retiring>),
    Hears(Hears),
}

impl Told {
    fn of(&self) -> Of {
        let (Told::Scheduled(cb, _) | Told::Submitted(cb, _)) = self;
        Of::queue(cb)
    }
}

impl Retiring {
    /// The line it takes its place in; None for what is no command buffer's.
    fn of(&self) -> Option<Of> {
        match &self.retiree.item {
            Item::Command { cb, .. } => Some(Of::queue(cb)),
            _ => None,
        }
    }
}

impl Of {
    fn queue(cb: &CbInner) -> Of {
        Of::Queue(Arc::as_ptr(&cb.queue) as usize)
    }
}

/// The program's code due, once what comes before it under [`Done::rounds`] is done.
enum Hand {
    Told(Told),
    Retired(Box<command::Retired>),
    Listener(Listener, u64),
}

impl Hand {
    /// The queue whose line it is in; None for a listener.
    fn queue(&self) -> Option<Arc<QueueInner>> {
        match self {
            Hand::Told(Told::Scheduled(cb, _) | Told::Submitted(cb, _)) => Some(cb.queue.clone()),
            Hand::Retired(retired) => Some(retired.queue().clone()),
            Hand::Listener(..) => None,
        }
    }

    /// Runs it. Answers what goes back once nothing more is due.
    fn run(self, core: &Core) -> Recycle {
        let recorder = match self {
            Hand::Told(Told::Scheduled(cb, handlers)) => {
                command::run_scheduled(cb, handlers);
                None
            }
            Hand::Told(Told::Submitted(cb, handlers)) => {
                command::run_submit_handlers(cb, handlers);
                None
            }
            Hand::Retired(retired) => retired.hand_over(core),
            Hand::Listener(listener, value) => {
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                core.done.enter(format!("a listener of the value {value}"));
                command::run_handler(|| listener(value));
                None
            }
        };
        Recycle { recorder }
    }
}

/// What is due, and what a round carries to the next, whichever thread runs it
/// ([`Done::rounds`]).
pub(crate) struct Rounds {
    /// What the last round took and no thread has come to, each in its order, and these in this
    /// one.
    told: VecDeque<Told>,
    retiring: VecDeque<Retiring>,
    hearing: VecDeque<Hears>,
    /// The lines that stand, and how many things went behind one.
    lines: Vec<Line>,
    lined_up: u64,
    /// A thread reads from the driver what the work it took from flight left, with the rounds let
    /// go: until it is back, whatever comes due but what the submit thread told stays in the state,
    /// so it comes behind that work.
    reading: bool,
    /// Another thread left something there meanwhile.
    passed: bool,
    /// Work was in flight as the state was last read, and [`Done::handed`] then.
    flying: bool,
    heard: u64,
    /// What goes back once nothing is due: the recorders of what retired, and the events the round
    /// is done with.
    recycles: Vec<Recycle>,
    gone: Vec<Arc<EventInner>>,
    /// The pairing of the GPU's clock with the host's: on a device with clock calibration, read as
    /// the device starts and again at a completion once the period has passed since the last; on
    /// one without, taken at its first completion and again at a completion once the period has
    /// passed.
    calibration: Option<Calibration>,
    /// The latest end timestamp of a command buffer retired, and the value of the last held
    /// group's submission whose gap was counted (`Metrics::held_start_gap_nanos`).
    last_end: Option<u64>,
    gapped: u64,
    /// The GPU runs of the members of a group sent member by member that retired before its last,
    /// in their order, with their queues: each feeds its queue's expected run as the last retires
    /// ([`Completion::expects`]). No other submission's retirees come between, its values being
    /// consecutive.
    deferred: Vec<(Arc<QueueInner>, u64)>,
    /// The latest GPU spans retired, on the host clock, under which a command buffer's span from
    /// its scheduling to its GPU start may lie (`Metrics::scheduled_to_gpu_start_behind_nanos`).
    spans: Spans,
}

impl Rounds {
    fn new() -> Rounds {
        Rounds {
            told: VecDeque::new(),
            retiring: VecDeque::new(),
            hearing: VecDeque::new(),
            lines: Vec::new(),
            lined_up: 0,
            reading: false,
            passed: false,
            flying: false,
            heard: 0,
            recycles: Vec::new(),
            gone: Vec::new(),
            calibration: None,
            last_end: None,
            gapped: 0,
            deferred: Vec::new(),
            spans: Spans::new(),
        }
    }

    /// Whether nothing is due.
    fn done(&self) -> bool {
        self.told.is_empty() && self.retiring.is_empty() && self.hearing.is_empty()
    }

    /// Whether something is due that is not in the line `of`.
    fn beside(&self, of: Of) -> bool {
        self.told.iter().any(|told| told.of() != of)
            || self
                .retiring
                .iter()
                .any(|retiring| retiring.of() != Some(of))
            || of != Of::Listeners && !self.hearing.is_empty()
    }

    /// Does what is due in its order up to the program's next code, which it answers with its line;
    /// what has its place in a line that stands goes there, and is the first due once the line's
    /// handler returned.
    fn next(&mut self, core: &Core) -> Option<(Of, Hand)> {
        loop {
            if let Some((of, turn, due)) = self.left(&core.done) {
                let hand = match due {
                    Due::Told(told) => self.tell(told),
                    Due::Retiring(retiring) => self.retire(core, *retiring),
                    Due::Hears(hears) => Some(self.hear(core, hears)),
                };
                if let Some(hand) = hand {
                    return Some((of, hand));
                }
                self.end(of, turn);
                continue;
            }
            let of = match (self.told.front(), self.retiring.front()) {
                (Some(told), _) => Some(told.of()),
                (None, Some(retiring)) => retiring.of(),
                (None, None) if self.hearing.is_empty() => return None,
                (None, None) => Some(Of::Listeners),
            };
            if let (false, Some(of)) = (self.lines.is_empty(), of) {
                if self.line_up(&core.done, of) || self.waited_out(&core.done) {
                    continue;
                }
            }
            let hand = if let Some(told) = self.told.pop_front() {
                self.tell(told)
            } else if let Some(retiring) = self.retiring.pop_front() {
                self.retire(core, retiring)
            } else {
                let hears = self.hearing.pop_front()?;
                Some(self.hear(core, hears))
            };
            if let (Some(hand), Some(of)) = (hand, of) {
                return Some((of, hand));
            }
        }
    }

    /// Whether a line has something behind a handler that returned.
    fn leaves(&self, done: &Done) -> bool {
        let turns = lock(&done.turns);
        (self.lines.iter())
            .any(|line| !line.behind.is_empty() && !turns.inside.contains(&line.turn))
    }

    /// Takes the first to have come due of what is behind handlers that returned, with its line and
    /// the number of the handler that returned. The thread that one ran on may not be back.
    fn left(&mut self, done: &Done) -> Option<(Of, u64, Due)> {
        if self.lines.iter().all(|line| line.behind.is_empty()) {
            return None;
        }
        let turns = lock(&done.turns);
        let first = (self.lines.iter_mut())
            .filter(|line| !turns.inside.contains(&line.turn))
            .filter_map(|line| Some((line.behind.front()?.0, line)))
            .min_by_key(|(at, _)| *at);
        let (_, line) = first?;
        let (_, due) = line.behind.pop_front()?;
        Some((line.of, line.turn, due))
    }

    /// Puts the first thing due, which is of the line `of`, behind what runs of it or waits there,
    /// where something does.
    fn line_up(&mut self, done: &Done, of: Of) -> bool {
        let Some(at) = self.lines.iter().position(|line| line.of == of) else {
            return false;
        };
        let line = &self.lines[at];
        if line.behind.is_empty() && !lock(&done.turns).inside.contains(&line.turn) {
            return false;
        }
        let due = if let Some(told) = self.told.pop_front() {
            Due::Told(told)
        } else if let Some(retiring) = self.retiring.pop_front() {
            Due::Retiring(Box::new(retiring))
        } else if let Some(hears) = self.hearing.pop_front() {
            Due::Hears(hears)
        } else {
            return false;
        };
        self.lined_up += 1;
        self.lines[at].behind.push_back((self.lined_up, due));
        true
    }

    /// Where something came due before what is due first, and is behind a handler that runs, waits
    /// for that one as the next handler does ([`Done::settled`]). Whether it returned.
    fn waited_out(&self, done: &Done) -> bool {
        if self.lines.iter().all(|line| line.behind.is_empty()) {
            return false;
        }
        drop(done.settled());
        self.leaves(done)
    }

    /// The handler of the number `turn` is the one that runs in the line `of`, which stands from
    /// here where it did not.
    fn stand(&mut self, of: Of, queue: Option<Arc<QueueInner>>, turn: u64) {
        if let Some(line) = self.lines.iter_mut().find(|line| line.of == of) {
            line.turn = turn;
            return;
        }
        if let Some(queue) = &queue {
            queue.in_line.store(true, Ordering::Release);
        }
        self.lines.push(Line {
            of,
            queue,
            turn,
            behind: VecDeque::new(),
        });
    }

    /// Ends the line `of`, whose handler of the number `turn` returned, where nothing is behind it
    /// and no later handler runs in it.
    fn end(&mut self, of: Of, turn: u64) {
        let ends = |line: &Line| line.of == of && line.turn == turn && line.behind.is_empty();
        if let Some(at) = self.lines.iter().position(ends) {
            if let Some(queue) = self.lines.swap_remove(at).queue {
                queue.in_line.store(false, Ordering::Release);
            }
        }
    }

    /// Handlers told; a command buffer scheduled without one is told here, for its status alone.
    fn tell(&mut self, told: Told) -> Option<Hand> {
        match told {
            Told::Scheduled(cb, handlers) if handlers.is_empty() => {
                command::run_scheduled(cb, handlers);
                None
            }
            told => Some(Hand::Told(told)),
        }
    }

    /// A listener due. The GPU's writes before the signals the listeners see are the host's first:
    /// the Shared memory the command buffers in flight may write is settled (`crate::coherence`).
    fn hear(&mut self, core: &Core, hears: Hears) -> Hand {
        if let (Some(coherence), true) = (&core.coherence, hears.first) {
            coherence.signal_seen(core);
        }
        Hand::Listener(hears.listener, hears.value)
    }

    /// Retires what `retiring` holds, a command buffer that completed with its times, its stamps
    /// placed on the host clock, up to its handlers, and all of it where it has none.
    fn retire(&mut self, core: &Core, retiring: Retiring) -> Option<Hand> {
        let Retiring {
            retiree,
            stamps,
            round,
        } = retiring;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some((start, end)) = stamps {
            lock(&core.stands.stamped).push(times::Stamped { start, end });
        }
        if let Some((start, end)) = stamps {
            // Retirees come in submission order: the first of a held group's command
            // buffers with both timestamps starts the GPU's time behind it, from the
            // latest end before it where the start is the later.
            if retiree.held && retiree.last != self.gapped {
                self.gapped = retiree.last;
                if let Some(last) = self.last_end {
                    let gap = core.ticks.span(last, start);
                    core.counters.count_by(Metric::HeldStartGapNanos, gap);
                }
            }
            if (self.last_end).is_none_or(|last| core.ticks.span(last, end) > 0) {
                self.last_end = Some(end);
            }
        }
        let gpu_run = stamps.map(|(start, end)| core.ticks.span(start, end));
        let times = (stamps.zip(gpu_run)).zip(self.calibration.as_mut()).map(
            |((stamps, run), calibration)| {
                let within = (retiree.earliest_start(run), round.seen);
                calibration.place(&core.ticks, stamps, within)
            },
        );
        let early = retiree.value < retiree.last;
        if !early {
            for (queue, run) in self.deferred.drain(..) {
                queue.ran(run);
            }
        } else if let (Item::Command { cb, .. }, Some(run)) = (&retiree.item, gpu_run) {
            self.deferred.push((cb.queue.clone(), run));
        }
        let completion = Completion {
            gpu_times: times,
            gpu_run,
            round: &round,
            spans: &self.spans,
            expects: !early,
        };
        let retired = retiree.retire(core, completion, &mut self.recycles);
        // A command buffer's GPU span joins those the later ones' spans lie under.
        if let Some(span) = times {
            self.spans.push(span);
        }
        let retired = retired?;
        if retired.calls() {
            return Some(Hand::Retired(Box::new(retired)));
        }
        let recorder = retired.hand_over(core);
        self.recycles.push(Recycle { recorder });
        None
    }
}

/// Ends the standbys where the thread that leads unwinds, which left `DoneState::over` unset.
struct Over<'a>(&'a Done);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.lock().over = true;
            self.0.asked.notify_all();
        }
    }
}

/// The completion thread, until it is stopped: it leads first.
pub(crate) fn run(core: Arc<Core>) {
    lock(&core.done.rounds).calibration = Calibration::read(&core);
    serve(&core, true);
}

/// The host thread, or a standby started for a handler that may stay, until the completion side is
/// stopped or it is not needed: it stands by first.
pub(crate) fn run_standby(core: Arc<Core>) {
    serve(&core, false);
}

/// A thread of the completion side, until that is stopped or this thread is not needed: it leads,
/// or stands by.
fn serve(core: &Arc<Core>, mut leads: bool) {
    let _over = Over(&core.done);
    core.done.joins(&core.counters);
    loop {
        if leads && lead(core) || !stand_by(core) {
            return core.done.leaves(&core.counters);
        }
        leads = true;
    }
}

/// What a round came to.
enum Turn<'a> {
    /// It did something, and more may have come since.
    Did,
    /// This thread led as the round began, and another does by now.
    Led,
    /// Nothing was due: the state it read, still locked, so no change comes between it and a wait of
    /// the caller's, and what is left.
    Idle(MutexGuard<'a, DoneState>, Left),
}

/// What is not over though nothing is due.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Left {
    /// Nothing.
    Nothing,
    /// A line stands.
    Line,
    /// Another thread reads from the driver ([`Rounds::reading`]), so what completed since stays in
    /// flight: that thread wakes the one that leads as it is back.
    Read,
}

/// Leads: rounds until one finds nothing to do, then one wait, on the GPU for the oldest work in
/// flight, or on the host with none. True once the completion side is stopped and nothing is left
/// of it, false once another thread leads.
fn lead(core: &Arc<Core>) -> bool {
    let done = &core.done;
    let (watched, fired) = loop {
        let (mut state, left) = match round(core, true) {
            Turn::Did => continue,
            Turn::Led => return false,
            Turn::Idle(state, left) => (state, left),
        };
        if state.stop && state.flight.is_empty() && left == Left::Nothing {
            // Under the lock these are taken under, so no event comes behind them (`Done::fire`).
            state.over = true;
            done.asked.notify_all();
            break (
                std::mem::take(&mut state.watched),
                std::mem::take(&mut state.fire),
            );
        }
        let front = match state.lost || left == Left::Read {
            // What is in flight at a loss is a round's, never the GPU's to end.
            true => None,
            false => state.flight.front(),
        };
        let Some(front) = front.map(|retiree| retiree.value) else {
            state.waiting = Waiting::Host;
            state = (done.changed.wait(state)).unwrap_or_else(PoisonError::into_inner);
            state.waiting = Waiting::Not;
            continue;
        };
        let value = front.max(state.behind.unwrap_or(0));
        state.waiting = Waiting::Gpu;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            state.waits_for = value;
        }
        drop(state);
        // The wait's start, which a loss at it names: how long the failing wait was in the driver
        // (`LossTiming::call_nanos`), a read at the loss alone giving its end.
        let began = times::host_time();
        let result = done.wait_gpu(core, value);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        core.counters.event_read(crate::counters::event_step::WAKE);
        let mut state = done.lock();
        state.waiting = Waiting::Not;
        drop(state);
        if let Err(result) = result {
            let nanos = times::host_time().saturating_sub(began);
            let met_free = None;
            lose(
                core,
                LossMetBy::CompletionThread,
                Some(Timed { nanos, met_free }),
                || fault::report(core, DeviceLoss::of("vkWaitSemaphores")(result)),
            );
        }
    };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    crate::encoded::at(&done.last_take);
    // Outside the lock: the last handle of an event's device may go with it.
    drop((watched, fired));
    true
}

/// Stands by: sleeps until a round is asked for, which it runs, or a handler is to be watched
/// ([`Done::watch`]). True once this thread leads in the place of one that stays inside a handler,
/// or that waits inside one ([`waits_inside`]); false once the completion side is stopped, or once
/// this thread has slept beside another for [`SPARE`], whichever of them was there first.
fn stand_by(core: &Arc<Core>) -> bool {
    let done = &core.done;
    let standing = |by: u32| done.standing.store(by, Ordering::SeqCst);
    let mut state = done.lock();
    standing(done.standing.load(Ordering::SeqCst) + 1);
    let leads = loop {
        if state.over {
            break false;
        }
        if std::mem::take(&mut state.vacant) {
            break true;
        }
        if std::mem::take(&mut state.asked) {
            standing(done.standing.load(Ordering::SeqCst) - 1);
            drop(state);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            if done.waits_on_gpu() {
                (core.pool).meet(|at| matches!(at, crate::memory::GateAt::HostRound));
            }
            // One round whatever the thread that leads does by now: it may be in the driver's report
            // of a loss. More only while it waits on the GPU or is inside a handler, as it reads
            // every change itself else.
            while matches!(round(core, false), Turn::Did) && done.away() {}
            state = done.lock();
            standing(done.standing.load(Ordering::SeqCst) + 1);
            continue;
        }
        if !state.watching && done.watch.load(Ordering::SeqCst) {
            let at = done.lead.load(Ordering::SeqCst);
            // Asked before the handler began, or after it returned: the next one asks again.
            done.watch.store(at & 1 == 1, Ordering::SeqCst);
            if at & 1 == 0 {
                if done.lead.load(Ordering::SeqCst) != at {
                    done.watch.store(true, Ordering::SeqCst);
                }
                continue;
            }
            state.watching = true;
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.watches.fetch_add(1, Ordering::SeqCst);
            let (after, slept) = (done.asked)
                .wait_timeout_while(state, done.stays(), |state| {
                    !state.over && !state.asked && !state.vacant
                })
                .unwrap_or_else(PoisonError::into_inner);
            state = after;
            state.watching = false;
            if !slept.timed_out() {
                continue;
            }
            // The same handler still runs: this thread leads now, unless it returns first.
            if (done.lead)
                .compare_exchange(at, at + 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                done.watch.store(false, Ordering::SeqCst);
                break true;
            }
            continue;
        }
        state = match done.standing.load(Ordering::SeqCst) > 1 {
            true => {
                let slept = done.asked.wait_timeout(state, SPARE);
                let (state, slept) = slept.unwrap_or_else(PoisonError::into_inner);
                let spare = slept.timed_out() && !state.asked && !state.vacant;
                if spare && done.standing.load(Ordering::SeqCst) > 1 {
                    let _state = state;
                    standing(done.standing.load(Ordering::SeqCst) - 1);
                    return false;
                }
                state
            }
            false => (done.asked.wait(state)).unwrap_or_else(PoisonError::into_inner),
        };
    };
    let left = done.standing.load(Ordering::SeqCst) - 1;
    standing(left);
    drop(state);
    if leads && left == 0 {
        crate::device::stand_by(core);
    }
    leads
}

/// A round: takes what the submit thread told, what the GPU completed and what a loss ends, and the
/// listeners due ([`due`]), then does each in turn, the program's code with no lock held. `leads`
/// says whether this thread leads.
fn round(core: &Arc<Core>, mut leads: bool) -> Turn<'_> {
    let done = &core.done;
    let led = leads;
    let mut rounds = lock(&done.rounds);
    // Something is due already where the thread that took it has not come to it: it is inside a
    // handler, or it reads from the driver.
    if rounds.done() {
        rounds = match due(core, rounds, leads) {
            Ok(rounds) => rounds,
            Err((state, left)) => return Turn::Idle(state, left),
        };
    }
    while let Some((of, hand)) = rounds.next(core) {
        let turn = done.take_turn();
        rounds.stand(of, hand.queue(), turn);
        let wary = Wary {
            more: rounds.flying || rounds.reading || !rounds.done(),
            left: rounds.beside(of),
            heard: rounds.heard,
        };
        drop(rounds);
        let mut recycle = Recycle::default();
        leads = done.inside(core, (of, turn), leads, wary, || recycle = hand.run(core));
        rounds = lock(&done.rounds);
        rounds.recycles.push(recycle);
        rounds.end(of, turn);
        // What is due is the thread's that leads by now; what is behind a line may have no other.
        if led && !leads && !rounds.leaves(done) {
            break;
        }
    }
    // Once nothing is due: the recorders go back with every handler and listener of the round
    // returned but one that stays, so none of them waited for it: their command pools reset.
    if rounds.done() {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        done.enter("dropping the events the round is done with".to_owned());
        drop(std::mem::take(&mut rounds.gone));
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        done.enter(format!("recycling {} retirees", rounds.recycles.len()));
        let recycles = std::mem::take(&mut rounds.recycles);
        for recycle in recycles {
            recycle.run(core);
        }
    }
    drop(rounds);
    if leads {
        return Turn::Did;
    }
    // The thread that leads may wait on the host for this line, at a stop.
    let mut state = done.lock();
    if state.stop {
        done.wake(&mut state, true);
    }
    match led {
        true => Turn::Led,
        false => Turn::Did,
    }
}

/// Takes what is due: the handlers the submit thread told, what the GPU completed, what a loss
/// ends, and the listeners due. Ok where there was any of that, or an event it is done with, as more
/// may have come since, with the rounds, which it let go while it read from the driver
/// ([`Rounds::reading`]); else the state it read, still locked, and what is left all the same.
/// `leads` says whether this thread leads.
fn due<'a>(
    core: &'a Arc<Core>,
    mut rounds: MutexGuard<'a, Rounds>,
    leads: bool,
) -> Result<MutexGuard<'a, Rounds>, (MutexGuard<'a, DoneState>, Left)> {
    let done = &core.done;
    let mut state = done.lock();
    rounds.told.extend(state.told.drain(..));
    if rounds.reading {
        if rounds.told.is_empty() {
            rounds.passed = true;
            return Err((state, Left::Read));
        }
        return Ok(rounds);
    }
    let mut retire = std::mem::take(&mut state.ended);
    // Those from here on retire from what was in flight, but at a loss, where that goes first.
    let ended = retire.len();
    // The last completion seen before this round's.
    let last_reached = state.last_reached;
    let fired = std::mem::take(&mut state.fire);
    let mut fire: Vec<(Listener, u64)> = Vec::new();
    // The events the round is done with, dropped with the state's lock let go: this may be an
    // event's last holder, whose listeners' closures go with it, and what they own may take any
    // lock as it goes, that one among them.
    let mut gone: Vec<Arc<EventInner>> = Vec::new();
    let mut newly_lost = None;
    // The host time the thread saw this round's completions, which no GPU time of theirs
    // passes (`Calibration::place`).
    let mut seen_at = None;
    if state.lost {
        // The signals pending never come: the host waits for them end first.
        for event in &state.watched {
            event.lose(&mut fire);
        }
        gone.append(&mut state.watched);
        if let Some(last) = state.flight.back().map(|retiree| retiree.value) {
            // Nothing is pending once the device is idle, which a lost device reaches at once:
            // what was in flight before the idle wait no longer uses what it held, a lost
            // device's wait answering as its success does for that. Its values are marked
            // completed before it retires, as the GPU's are, so what waits for them goes. One
            // submitted during the wait stays in flight for the next round's own idle wait.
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
            // Ahead of what ended with nothing in flight of its own: one committed since the
            // submit thread ended its queue's work at the loss knows of none, and its queue's
            // command buffers before it may be among these.
            drop(retire.splice(..0, state.flight.drain(..idle).map(Retiree::lost)));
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
            // device's (`Done::read`): with an event watched, whose value has no timestamps to
            // tell work that never ran, the counter is read whatever is in flight.
            let (front, back) = (front.value, back.value);
            let seen = match front == back && state.watched.is_empty() {
                true => reached_by_wait(core, front).map(|by| match by {
                    true => (done.confirm(front), None),
                    false => (0, None),
                }),
                false => done.read(core).and_then(|read| match read >= front {
                    true => reached_by_wait(core, read).map(|by| match by {
                        true => (done.confirm(read), None),
                        // Behind its counter: what an earlier wait confirmed stands.
                        false => (done.confirmed(), Some(read)),
                    }),
                    false => Ok((read, None)),
                }),
            };
            match seen {
                Ok((reached, behind)) => {
                    // The GPU may have completed a submission the submit thread has not yet
                    // handed over: its call returned, and its scheduled and submitted handlers
                    // run first. It is a later round's, its signals and its mark too: seen
                    // complete here, it would leave its queue with nothing in flight, and a
                    // command buffer with no GPU work committed next would complete before it.
                    let reached = reached.min(back);
                    let seen = times::host_time();
                    seen_at = Some(seen);
                    state.behind = behind;
                    if behind.is_some() {
                        core.counters.count(Metric::WaitsBehindCounter);
                    }
                    // Before the submit thread's mark is read (`Work::completed`).
                    let before = done.completed.fetch_max(reached, Ordering::SeqCst);
                    while (state.flight.front()).is_some_and(|retiree| retiree.value <= reached) {
                        retire.extend(state.flight.pop_front());
                    }
                    if retire.len() > ended {
                        let commands = (retire[ended..].iter())
                            .filter(|retiree| matches!(retiree.item, Item::Command { .. }))
                            .count();
                        state.cbs_in_flight -= commands as u64;
                    }
                    // A round that saw progress: its time, with the command buffers still in
                    // flight, for a loss's timing (`Done::loss_timing`). A command buffer that
                    // ended with no work of its own (`Done::end_all`) may retire at a value
                    // reached before, which is no completion.
                    if reached > before {
                        state.last_reached = Some((seen, state.cbs_in_flight));
                    }
                }
                Err(loss) => newly_lost = Some(loss),
            }
        }
        let completed = done.completed();
        gone.extend((state.watched).extract_if(.., |event| !event.observe(completed, &mut fire)));
    }
    for event in &fired {
        event.observe(done.completed(), &mut fire);
    }
    gone.extend(fired);
    rounds.flying = !state.flight.is_empty();
    rounds.heard = done.handed.load(Ordering::Relaxed);
    if newly_lost.is_some() || !retire.is_empty() || !fire.is_empty() {
        let reads = retire.iter().any(Retiree::timed);
        if reads && leads {
            state.waiting = Waiting::Reads;
        }
        if reads && !rounds.told.is_empty() {
            state.asked = true;
            done.asked.notify_one();
        }
        drop(state);
        if let Some(loss) = newly_lost {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            done.enter(format!("the loss's fault report and work.lose ({loss:?})"));
            lose(core, LossMetBy::CompletionThread, None, || {
                fault::report(core, loss)
            });
        }
        // `completed` was raised before the submit thread's mark is read (`Work::completed`):
        // what it holds goes as the completion left room. The round sees no completion until
        // it ends, so held work waits for its end.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        done.enter("work.completed".to_owned());
        core.work.completed(done.completed());
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        done.enter("pool.retired".to_owned());
        // What was released while they were in flight may go (`crate::reaching`), before the
        // pool's thread that frees it is woken.
        (core.pool.reaching).retired(retire.iter().filter_map(|retiree| match retiree.item {
            Item::Command { reaches, .. } => reaches,
            _ => None,
        }));
        core.pool.retired();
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
        //
        // The rounds are let go for it, as such a call may wait in the driver: the submit thread's
        // handlers go on meanwhile, with a standby.
        let (last, mut taken) = (rounds.calibration, None);
        let mut held = Some(rounds);
        if reads {
            if let Some(mut rounds) = held.take() {
                rounds.reading = true;
            }
            if !leads && done.standing.load(Ordering::SeqCst) == 0 {
                crate::device::stand_by(core);
            }
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            (core.pool).meet(|at| matches!(at, crate::memory::GateAt::Reading));
        }
        let seen = seen_at.unwrap_or_else(times::host_time);
        let read = times::host_time();
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        done.enter(format!("reading {} retirees' timestamps", retire.len()));
        let stamps: Vec<Option<(u64, u64)>> =
            retire.iter().map(|retiree| retiree.stamps(core)).collect();
        // Work a wait reported complete that left no timestamps did not run, or its device
        // cancelled it: the counter tells which, read only here, so a round of one value
        // whose timestamps are there makes no call for it. On a lost device what the round
        // took from flight without timestamps was in flight at the loss, and retires once
        // the device is idle, as the next round's does. Which of its timestamps are written is read
        // ahead of the counter, a call that may tell the driver of the loss ([`lose`]).
        let unrun = (retire.iter().zip(&stamps))
            .any(|(retiree, stamps)| stamps.is_none() && retiree.timed());
        let cut = |stamps: &Option<(u64, u64)>| stamps.is_none();
        let came = match unrun {
            true => {
                let stamps: Vec<_> = (retire.iter().zip(&stamps).skip(ended))
                    .map(|(retiree, stamps)| match cut(stamps) {
                        true => retiree.at_loss(),
                        false => AtLossStamps::None,
                    })
                    .collect();
                progress(core, &stamps)
            }
            false => Vec::new(),
        };
        if let Some(loss) = unrun.then(|| done.lost_by_value(core)).flatten() {
            let mut state = done.lock();
            state.last_reached = last_reached;
            drop(state);
            let taken = (retire.iter_mut().zip(&stamps).skip(ended).zip(came))
                .filter(|((_, stamps), _)| cut(stamps))
                .filter_map(|((retiree, _), came)| {
                    let stamps = AtLossStamps::Read(came);
                    (retiree.unfinished()).map(|taken| Unfinished { stamps, ..taken })
                })
                .collect();
            lose_with(core, LossMetBy::CompletionThread, None, taken, || {
                fault::report(core, loss)
            });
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
        if stamps.iter().any(Option::is_some) && last.is_none_or(|last| last.due(stamped)) {
            taken = match core.calibrated {
                Some(_) => {
                    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                    done.enter("reading the GPU clock's calibration".to_owned());
                    let read = Calibration::read(core);
                    calibrated = times::host_time();
                    read
                }
                None => {
                    let ends = stamps.iter().flatten().map(|s| s.1);
                    Calibration::seen(core, ends, seen, stamped)
                }
            };
        }
        let mut rounds = match held {
            Some(rounds) => rounds,
            None => {
                let mut rounds = lock(&done.rounds);
                rounds.reading = false;
                let passed = std::mem::take(&mut rounds.passed);
                let mut state = done.lock();
                if leads {
                    state.waiting = Waiting::Not;
                } else if passed {
                    done.wake(&mut state, false);
                }
                rounds
            }
        };
        if taken.is_some() {
            rounds.calibration = taken;
        }
        // One command buffer alone is bounded as it is placed.
        if let (Some(calibration), true) = (rounds.calibration.as_mut(), stamps.len() > 1) {
            let ends = stamps.iter().flatten().map(|&(_, end)| end);
            calibration.bound(&core.ticks, ends, seen);
        }
        let round = Round::at(seen, read, stamped, calibrated);
        let retired = retire.into_iter().zip(stamps);
        (rounds.retiring).extend(retired.map(|(retiree, stamps)| Retiring {
            retiree,
            stamps,
            round,
        }));
        let fired = fire.into_iter().enumerate();
        (rounds.hearing).extend(fired.map(|(at, (listener, value))| Hears {
            listener,
            value,
            first: at == 0,
        }));
        rounds.gone.append(&mut gone);
        return Ok(rounds);
    }
    if !gone.is_empty() || !rounds.told.is_empty() {
        drop(state);
        drop(gone);
        return Ok(rounds);
    }
    let left = match rounds.lines.is_empty() {
        true => Left::Nothing,
        false => Left::Line,
    };
    Err((state, left))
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

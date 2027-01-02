//! Events: Metal's event values, each pending GPU signal known by the progress value of the
//! submission that carries it, and the host floor of a shared event.
//!
//! **An event has no semaphore.** The submit thread puts an event's signal in the submission that
//! ends the signalling segment, which signals the device's one progress timeline
//! (`crate::complete`) at its end. The event keeps each pending signal's Metal value with that
//! submission's progress value ([`EventState::pending`]). Metal's values only rise, as the progress
//! values do, so the event's value is that of the last signal whose submission completed, however
//! far Metal's value jumps: a first signal of `u64::MAX` is one more entry. The runtime submits no
//! semaphore wait for an event (`crate::submit`'s `stage`), and gives none to another process or
//! API, so nothing on the GPU reads an event's value: a host wait on the progress timeline tells
//! it, and the completion thread needs no other semaphore for it.

use crate::command::DeviceLoss;
use crate::complete;
use crate::counters::Gauge;
use crate::device::{lock, wait_until, Core, Device};
use crate::error::{Error, Refusal};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// `MTLEvent`: a value the event's GPU signals raise, each as its submission completes (the module
/// doc).
///
/// Metal's values only rise, so a signal not above the highest value already submitted or set
/// changes nothing (an Apple M3 Max keeps the higher of two signals in either order: the
/// conformance case `event-highest-signal`): the submit thread leaves it out. A cheap handle:
/// clones share one event. It holds the device.
#[derive(Clone)]
pub struct Event {
    inner: Arc<EventInner>,
    device: Device,
}

/// `MTLSharedEvent`: an [`Event`] the host also reads, sets and waits on.
///
/// A host set raises a floor of its own beside the GPU's signals, so it never conflicts with one
/// already submitted. [`new_shared_event_handle`](Self::new_shared_event_handle) gives the handle
/// the event is opened from again.
#[derive(Clone)]
pub struct SharedEvent {
    event: Event,
}

/// `MTLSharedEventHandle`: names a [`SharedEvent`] for
/// [`Device::new_shared_event_with_handle`].
///
/// What differs: it is good in this process and on the event's own device alone, where Metal's
/// goes to another process over XPC too: a consumer that serves several programs with one
/// [`Device`] hands it from one to the other itself. It holds the event, so the event lives as
/// long as a handle of it does. It has no `label`: the consumer keeps every label.
#[derive(Clone)]
pub struct SharedEventHandle {
    event: SharedEvent,
}

/// What a listener of a shared event runs: the event's value when it fires.
pub(crate) type Listener = Box<dyn FnOnce(u64) + Send>;

/// The event itself: what command buffers and the completion thread hold.
pub(crate) struct EventInner {
    core: Arc<Core>,
    pub(crate) state: Mutex<EventState>,
    /// Signalled as the host raises the value, as a signal a host wait may need is given to a
    /// submission, and at a loss.
    changed: Condvar,
    /// The highest value the GPU's signals raised before which the Shared memory that completed
    /// segments of command buffers in flight may have written was settled for the host
    /// (`crate::coherence`); 0, and never read, where the Shared type is host-coherent.
    settled: AtomicU64,
}

pub(crate) struct EventState {
    /// The highest value of a signal handed to `vkQueueSubmit2`.
    pub(crate) submitted: u64,
    /// The host time of the commit of the command buffer whose signal that is, for the cause of a
    /// wait it ends (`crate::unsubmitted`).
    pub(crate) signaller: u64,
    /// The highest value the host set.
    pub(crate) floor: u64,
    /// The value of the last signal a round of the completion side has seen complete.
    observed: u64,
    /// The signals staged that no round has yet seen complete, oldest first: each one's
    /// submission's progress value, [`UNSUBMITTED`] until its submission is given one, and its
    /// Metal value. Both rise. One entry each, 16 bytes, which the command buffers in flight
    /// bound: no other bound applies.
    pub(crate) pending: VecDeque<(u64, u64)>,
    /// In the completion side's watch list: while signals are pending.
    pub(crate) watched: bool,
    listeners: Vec<(u64, Listener)>,
    /// The host waits asleep on [`EventInner::changed`].
    waiting: u32,
    /// For the device tests: the wakes of those waits.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    wakes: u64,
    /// The device was lost while signals were pending: they never come.
    lost: bool,
}

/// The progress value of a signal whose submission has none yet: the submit thread staged it in a
/// group that has not gone ([`EventState::submitted_at`]).
const UNSUBMITTED: u64 = u64::MAX;

/// How long a host wait for an event's value sleeps in the driver at a time, once the signal that
/// meets it is submitted, before it looks for what the driver tells it nothing of: the host's own
/// set of the value, and a loss. 10 ms, so a set seen late is late by less than a frame, and a
/// thread wakes a hundred times a second at most, only while the GPU has the signal's submission.
/// Before that the wait sleeps on the condition variable, with no limit but the caller's.
const SIGNAL_LOOK: Duration = Duration::from_millis(10);

impl Device {
    /// `newEvent`.
    ///
    /// It makes no Vulkan object, so it does not fail: the `Result` is that of every call that
    /// makes an object of the device's.
    pub fn new_event(&self) -> Result<Event, Error> {
        let core = self.core();
        core.counters.rise(Gauge::Events);
        Ok(Event {
            inner: Arc::new(EventInner {
                core: Arc::clone(core),
                state: Mutex::new(EventState {
                    submitted: 0,
                    signaller: 0,
                    floor: 0,
                    observed: 0,
                    pending: VecDeque::new(),
                    watched: false,
                    listeners: Vec::new(),
                    waiting: 0,
                    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                    wakes: 0,
                    lost: false,
                }),
                changed: Condvar::new(),
                settled: AtomicU64::new(0),
            }),
            device: self.clone(),
        })
    }

    /// `newSharedEvent`.
    ///
    /// A command buffer that waits for a value of it is `Scheduled` as it is submitted, while its
    /// commands wait on the GPU for the signaller's, as one that waits for an [`Event`]'s value
    /// is: Apple's
    /// MTLCommandBuffer.h describes `MTLCommandBufferStatusScheduled` as "All dependencies have
    /// been resolved and the command buffer has been scheduled for execution", and
    /// `encodeWaitForEvent:value:` as a command that "pauses execution of this command buffer
    /// until the specified event reaches a given value", so execution pauses after scheduling.
    /// What differs: the M3 Max (`event-wait-behind-a-running-signal`) holds a command buffer that
    /// waits for a shared event's value not yet reached at `Committed`, with no scheduled handler
    /// run, and its queue's next one with it, and holds none for an `MTLEvent`. Documented Metal
    /// states no such hold, and rt keeps none (docs/ACCEPTED-DIFFERENCES.md) but for a signal its
    /// queue holds for room
    /// ([`CommandBufferStatus::Scheduled`](crate::CommandBufferStatus::Scheduled)).
    ///
    /// It does not fail, as [`new_event`](Self::new_event) does not.
    pub fn new_shared_event(&self) -> Result<SharedEvent, Error> {
        Ok(SharedEvent {
            event: self.new_event()?,
        })
    }

    /// `newSharedEventWithHandle:`: the very event `handle` names, not a copy of its value. A
    /// value set or signalled on either is the other's, and a wait or a listener of either answers
    /// to both.
    ///
    /// Err: [`Refusal::OtherDevice`] for the handle of another device's event.
    pub fn new_shared_event_with_handle(
        &self,
        handle: &SharedEventHandle,
    ) -> Result<SharedEvent, Error> {
        if !handle.event.event.inner.is_of(self.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        Ok(handle.event.clone())
    }
}

impl Event {
    /// The event, for the command buffers that wait on it and signal it.
    pub(crate) fn inner(&self) -> &Arc<EventInner> {
        &self.inner
    }

    /// No Metal counterpart: the device the event was made on.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl Event {
    /// No Metal counterpart (`MTLEvent` has no `signaledValue`, which `MTLSharedEvent` adds):
    /// the event's value, read as [`SharedEvent::signaled_value`] reads it, for a consumer that
    /// keeps it across a process's end ([`restore_signaled_value`](Self::restore_signaled_value)).
    pub fn signaled_value(&self) -> u64 {
        let inner = &self.inner;
        let (signalled, floor) = {
            let state = lock(&inner.state);
            // A lost device answers with what was seen before the loss.
            (inner.reached(&state, None), state.floor)
        };
        if let Some(coherence) = &inner.core.coherence {
            inner.seen(coherence, signalled);
        }
        signalled.max(floor)
    }

    /// No Metal counterpart (`MTLEvent` takes no value from the host; `MTLSharedEvent`'s
    /// `setSignaledValue:` is the nearest, and does the same): raises the event's value to
    /// `value`, an earlier event's [`signaled_value`](Self::signaled_value), as the host's floor.
    /// A value not above the floor changes nothing. A later GPU signal above `value` raises the
    /// event's value as it completes, and one at or below it is left out, as after a host's set.
    /// A command buffer that waits for `value` or below goes at once, and a host wait it meets
    /// ends.
    ///
    /// What the host wrote before the call goes ahead of the command buffers that wait for
    /// `value`, committed before those writes or after them, as
    /// [`SharedEvent::set_signaled_value`] says.
    pub fn restore_signaled_value(&self, value: u64) {
        let inner = &self.inner;
        if value <= lock(&inner.state).floor {
            return;
        }
        let work = &inner.core.work;
        // What the CPU set of indirect command buffers' commands goes in an upload ahead of them
        // too.
        if let Some(indirect) = &inner.core.indirect {
            // Where it fails, what was set waits for the next commit, whose call answers it.
            let _ = indirect.encoded.upload(&inner.core);
        }
        work.host_raises();
        let reached = {
            let mut state = lock(&inner.state);
            if value <= state.floor {
                return;
            }
            state.floor = value;
            inner.wake(&mut state);
            state.listeners.iter().any(|(at, _)| *at <= value)
        };
        let core = &inner.core;
        core.work.poke();
        if reached {
            core.done.fire(Arc::clone(inner));
        }
    }
}

impl SharedEvent {
    /// `signaledValue`: the higher of the value of the last GPU signal whose submission a host wait
    /// saw complete and the host's floor. Where signals are pending past the last such wait, a read
    /// of the progress timeline's counter finds how far they are, and a wait with a timeout of 0
    /// confirms it; with none pending it makes no Vulkan call. Where the
    /// value rose since the host last saw it, the Shared memory that completed segments of command
    /// buffers in flight may have written since their last settle is flushed and invalidated first
    /// (`crate::coherence`), so the host reads what the GPU wrote before its signal.
    pub fn signaled_value(&self) -> u64 {
        self.event.signaled_value()
    }

    /// `setSignaledValue:`: raises the host's floor to `value`; a value not above it changes
    /// nothing. Segments the submit thread holds and host waits that the new value meets go on, and
    /// listeners it reaches run.
    ///
    /// Those segments see what the host wrote before the call, their command buffer's commit
    /// before the write or after it: a `replaceRegion:`, a new texture, and the commands of an
    /// indirect command buffer, encoded or reset, but for a pipeline state, primitive type,
    /// threadgroup size or barrier given to a command behind the commit of one that executes it,
    /// which is refused where it is given
    /// ([`IndirectCommandsKind::StateAfterExecution`](crate::IndirectCommandsKind::StateAfterExecution)).
    /// Where the memory for them fails, those commands wait for the next commit instead.
    pub fn set_signaled_value(&self, value: u64) {
        self.event.restore_signaled_value(value);
    }

    /// `waitUntilSignaledValue:timeoutMS:`: true once [`signaled_value`](Self::signaled_value)
    /// reaches `value`, false when `timeout` passes first.
    ///
    /// Also false once the device is lost while the signals the wait needs are pending. A wait
    /// that no submitted signal can meet is met only by the host. It waits for no handler or
    /// listener of the device that runs meanwhile, and may be made in one, for a signal of that
    /// handler's own queue too, as on Metal.
    ///
    /// A wait whose value cannot be reached any more answers false.
    ///
    /// Err: [`Refusal::WaitOnOwnThread`] in a submitted handler of the device's
    /// ([`CommandBuffer::add_submitted_handler`](crate::CommandBuffer::add_submitted_handler)) for a
    /// value not reached, with a `timeout` past zero.
    pub fn wait_until_signaled_value(&self, value: u64, timeout: Duration) -> Result<bool, Error> {
        let inner = &self.event.inner;
        let mut waits = false;
        let deadline = Instant::now().checked_add(timeout);
        let mut state = lock(&inner.state);
        loop {
            // What the GPU's signals raised the value to, where the wait is met: their writes
            // before it are the host's first.
            let met = match state.floor.max(state.observed) >= value {
                true => Some(state.observed),
                false => {
                    Some(inner.reached(&state, Some(value))).filter(|&reached| reached >= value)
                }
            };
            if let Some(signalled) = met {
                drop(state);
                if let Some(coherence) = &inner.core.coherence {
                    inner.seen(coherence, signalled);
                }
                return Ok(true);
            }
            if state.lost {
                return Ok(false);
            }
            if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
                return Ok(false);
            }
            if !std::mem::replace(&mut waits, true) {
                drop(state);
                if crate::device::on_submit_thread(&inner.core) {
                    return Err(Error::Refused(Refusal::WaitOnOwnThread));
                }
                complete::waits_inside();
                state = lock(&inner.state);
                continue;
            }
            // With its signal submitted, the wait is the driver's, not a round's of the completion
            // side, which runs handlers that may themselves wait for this thread.
            let signal = state.first_reaching(value);
            state = match signal.filter(|&progress| progress != UNSUBMITTED) {
                Some(progress) => {
                    drop(state);
                    let left = deadline.map_or(SIGNAL_LOOK, |deadline| {
                        deadline.saturating_duration_since(Instant::now())
                    });
                    let done = &inner.core.done;
                    if !done.wait_signal(&inner.core, progress, left.min(SIGNAL_LOOK)) {
                        return Ok(false);
                    }
                    lock(&inner.state)
                }
                None => {
                    state.waiting += 1;
                    let woken = wait_until(&inner.changed, state, deadline);
                    let mut state = woken.unwrap_or_else(|| lock(&inner.state));
                    state.waiting -= 1;
                    state
                }
            };
        }
    }

    /// `notifyListener:atValue:block:`: runs `listener` on the completion thread once
    /// [`signaled_value`](Self::signaled_value) reaches `value`, at once where it already has. It
    /// is handed `value`, the one asked for and not the event's then, which may have passed it, as
    /// Metal hands its block (the conformance case `shared-event-listeners`). Metal's block also
    /// receives the event; a listener captures what it needs. A signal the GPU reaches in the
    /// middle of a command buffer runs it then, not at the command buffer's end.
    ///
    /// Err: [`Error::Quiesced`] after [`Device::quiesce`], when no listener runs again.
    pub fn notify_listener(
        &self,
        value: u64,
        listener: impl FnOnce(u64) + Send + 'static,
    ) -> Result<(), Error> {
        let inner = &self.event.inner;
        let core = &inner.core;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let reached = {
            let mut state = lock(&inner.state);
            state.listeners.push((value, Box::new(listener)));
            value <= state.observed.max(state.floor)
        };
        if reached {
            core.done.fire(Arc::clone(inner));
        }
        Ok(())
    }

    /// `newSharedEventHandle`: a handle [`Device::new_shared_event_with_handle`] opens this event
    /// from.
    pub fn new_shared_event_handle(&self) -> SharedEventHandle {
        SharedEventHandle {
            event: self.clone(),
        }
    }

    /// `MTLSharedEvent` as an `MTLEvent`, for the encode calls.
    pub fn as_event(&self) -> &Event {
        &self.event
    }
}

impl EventInner {
    /// [`EventState::submitted_at`], and wakes the host waits, which may now wait for that
    /// submission.
    pub(crate) fn submitted_at(&self, value: u64) {
        let mut state = lock(&self.state);
        state.submitted_at(value);
        self.wake(&mut state);
    }

    /// Wakes the host waits, under the event's lock `state`, which each took as it went to sleep:
    /// no call where none sleeps.
    fn wake(&self, state: &mut EventState) {
        if state.waiting > 0 {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            {
                state.wakes += 1;
            }
            self.changed.notify_all();
        }
    }

    /// For the device tests: how many times it woke the host waits.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn wakes_for_test(&self) -> u64 {
        lock(&self.state).wakes
    }

    /// For the device tests: the host waits asleep on it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn waits_for_test(&self) -> u32 {
        lock(&self.state).waiting
    }

    /// Whether the event is `core`'s.
    pub(crate) fn is_of(&self, core: &Arc<Core>) -> bool {
        Arc::ptr_eq(&self.core, core)
    }

    /// Before the host sees `signalled`, a value the GPU's signals raised, on a device whose
    /// Shared type is not host-coherent: where it is above the last value settled, the Shared
    /// memory that completed segments of command buffers in flight may have written since their
    /// last settle is flushed and invalidated (`crate::coherence::Coherence::signal_seen`), then
    /// it is the value settled.
    fn seen(&self, coherence: &crate::coherence::Coherence, signalled: u64) {
        if signalled > self.settled.load(Ordering::Acquire) {
            coherence.signal_seen(&self.core);
            self.settled.fetch_max(signalled, Ordering::AcqRel);
        }
    }

    /// The value of the last signal whose submission a host wait saw complete, which a value the
    /// host sees that a GPU signal raised never passes. `state` is the event's, which the caller
    /// holds. Signals pending past the last progress value a wait confirmed ask for a read of the
    /// progress timeline's counter: the last of them it reached is waited for with a timeout of 0
    /// (the completion thread's module doc). `wanted` is a value the caller waits for: where that
    /// wait does not confirm the read, the first signal that reaches `wanted` is waited for in its
    /// place. With nothing pending past what was confirmed it makes no call. Where the read or a
    /// wait fails, as on a lost device, it is the value at what was confirmed before, so it never
    /// falls.
    pub(crate) fn reached(&self, state: &EventState, wanted: Option<u64>) -> u64 {
        // A failure confirms nothing: the calls that submit and retire find the loss themselves.
        let _ = self.confirm(state, wanted);
        state.value_at(self.core.done.confirmed())
    }

    /// [`reached`](Self::reached)'s calls, which raise what the device's host waits confirmed.
    ///
    /// Err: the read's or a wait's failure, `VK_ERROR_DEVICE_LOST` for a counter above every
    /// submission's value too (`complete::judge`).
    fn confirm(&self, state: &EventState, wanted: Option<u64>) -> Result<(), DeviceLoss> {
        let done = &self.core.done;
        let confirmed = done.confirmed();
        if (state.pending.back()).is_none_or(|&(progress, _)| progress <= confirmed) {
            return Ok(());
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.core
            .counters
            .event_read(crate::counters::event_step::READ);
        let read = state.last_at(done.read(&self.core)?);
        let wanted = wanted.and_then(|value| state.first_reaching(value));
        let first = read.filter(|&read| confirmed < read);
        let second =
            wanted.filter(|&wanted| confirmed < wanted && first.is_some_and(|f| wanted < f));
        for progress in first.into_iter().chain(second) {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            self.core
                .counters
                .event_read(crate::counters::event_step::WAIT);
            if complete::reached_by_wait(&self.core, progress)? {
                done.confirm(progress);
                return Ok(());
            }
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if first.is_some() {
            self.core
                .counters
                .event_read(crate::counters::event_step::NOT_YET);
        }
        Ok(())
    }

    /// In a round of the completion side, which a host wait told the submissions up to `progress`
    /// completed: the signals they carry are seen, and the event's value is the last one's. Takes
    /// out the listeners the event's value now reaches, each with the value it asked for. A host
    /// wait it meets is not asleep here: it waits on the driver since the signal was given to its
    /// submission ([`submitted_at`](Self::submitted_at)). Returns whether signals are still pending.
    pub(crate) fn observe(&self, progress: u64, fire: &mut Vec<(Listener, u64)>) -> bool {
        let mut state = lock(&self.state);
        state.see(progress);
        state.take_reached(fire);
        if state.pending.is_empty() {
            state.watched = false;
        }
        state.watched
    }

    /// In a round of the completion side, at a loss: the pending signals never come, so the host
    /// waits for them end. Those of the submissions a host wait confirmed came before it, and the
    /// host may have seen their value: they are taken in first, as [`observe`](Self::observe) does.
    pub(crate) fn lose(&self, fire: &mut Vec<(Listener, u64)>) {
        let mut state = lock(&self.state);
        state.see(self.core.done.confirmed());
        state.take_reached(fire);
        state.lost = true;
        state.pending.clear();
        state.watched = false;
        self.wake(&mut state);
    }
}

impl EventState {
    /// From the submit thread, as the group that carries the signals it last staged goes in the
    /// submission of progress `value`: they are pending until that submission completes. One group
    /// at a time holds signals not submitted, as a signal ends its group.
    fn submitted_at(&mut self, value: u64) {
        for (progress, _) in self.pending.iter_mut().rev() {
            if *progress != UNSUBMITTED {
                break;
            }
            *progress = value;
        }
    }

    /// From the submit thread: a signal of `value`, above every one before it, staged in a group
    /// not yet submitted, of a command buffer committed at the host time `committed`.
    pub(crate) fn staged(&mut self, value: u64, committed: u64) {
        self.submitted = value;
        self.signaller = committed;
        self.pending.push_back((UNSUBMITTED, value));
    }

    /// The submissions up to `progress` completed: the pending signals they carry are seen, and the
    /// event's value is the last one's.
    fn see(&mut self, progress: u64) {
        let seen = (self.pending).partition_point(|&(at, _)| at <= progress);
        if let Some((_, value)) = self.pending.drain(..seen).next_back() {
            self.observed = value;
        }
    }

    /// Takes out the listeners the event's value reaches, each with the value it asked for.
    fn take_reached(&mut self, fire: &mut Vec<(Listener, u64)>) {
        let value = self.observed.max(self.floor);
        fire.extend(
            (self.listeners)
                .extract_if(.., |(at, _)| *at <= value)
                .map(|(at, listener)| (listener, at)),
        );
    }

    /// The event's GPU value once every submission up to `progress` completed.
    fn value_at(&self, progress: u64) -> u64 {
        let reached = (self.pending).partition_point(|&(at, _)| at <= progress);
        (reached.checked_sub(1)).map_or(self.observed, |last| self.pending[last].1)
    }

    /// The progress value of the last pending signal at or below `progress`, where there is one.
    fn last_at(&self, progress: u64) -> Option<u64> {
        let reached = (self.pending).partition_point(|&(at, _)| at <= progress);
        (reached.checked_sub(1)).map(|last| self.pending[last].0)
    }

    /// The progress value of the first pending signal whose Metal value reaches `value`; `None`
    /// where none pending does.
    fn first_reaching(&self, value: u64) -> Option<u64> {
        let at = (self.pending).partition_point(|&(_, pending)| pending < value);
        self.pending.get(at).map(|&(progress, _)| progress)
    }
}

impl Drop for EventInner {
    fn drop(&mut self) {
        self.core.counters.fall(Gauge::Events);
    }
}

//! The cache thread: every read and write of the cache directory that no thread making a pipeline
//! state waits for (`crate::cache`). It takes up the device's pipeline cache first; then it
//! writes the lowerings the pipeline states hand it to the store, sets right the files lookups
//! leave it, marks the stage entries makes used, looks at the pipeline cache once creation is
//! quiet, writing its open part and removing parts past its bound, reads the files the
//! last run used ahead of their lookups (`crate::read_ahead`), and removes a dead generation
//! of the store a few files at a time; and it writes the open part once more as it ends. It frees
//! nothing the program dropped, which is the reaper's (`crate::reaper`), so a disk that holds a
//! read or a write back holds no such memory back.

use crate::cache::Change;
use crate::device::{lock, Core};
use crate::times::host_time;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How long after its stop the cache thread still begins a write: a device's end waits for that and
/// for the one call the disk holds. What a healthy disk takes for the 8 MiB of lowerings that may
/// wait and one part is well below it.
///
/// A device test's device waits a minute: a later one reads what it wrote, and a machine at work
/// for others has held one write back past 5 s. The tests of the bound end the thread's writes
/// themselves (`CacheThread::hurry`).
const LAST_WRITES: Duration = Duration::from_secs(if cfg!(all(test, any(m2v_gpu, m2v_cpu_icd))) {
    60
} else {
    5
});

/// What the cache thread is told.
#[derive(Default)]
pub(crate) struct CacheThread {
    state: Mutex<State>,
    changed: Condvar,
    /// Where the thread waits before it looks for what to do next, for a test.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) hold: crate::cache::Hold,
}

#[derive(Default)]
struct State {
    /// The thread ends once every change handed to it is made, and begins none from this time on,
    /// [`LAST_WRITES`] after the stop.
    stop: Option<Instant>,
    /// The deadline the stop gives the last write of the pipeline cache's open part
    /// ([`Caches::last_write`](crate::cache::Caches::last_write)): a quiesce's; None for none.
    until: Option<Instant>,
}

/// What the cache thread does next.
enum Next {
    /// Read a file ahead of its lookup.
    ReadAhead,
    /// Change the cache directory.
    Change(Change),
    /// Look at the pipeline cache, creation being quiet.
    Look,
    /// List the files this run used.
    List,
    /// Remove a few files of a dead generation.
    Remove,
    /// End: the thread was told to, and every change is made; the pipeline cache's open part is
    /// written last, by the stop's deadline.
    End(Option<Instant>),
}

impl CacheThread {
    /// Wakes the thread: to see when to look at the pipeline cache, after the first creation since
    /// its last look, or to make a change handed to it (`Caches::next_change`).
    pub(crate) fn poke(&self) {
        let _state = lock(&self.state);
        self.changed.notify_one();
    }

    /// Whether the thread was told to end.
    pub(crate) fn stopping(&self) -> bool {
        lock(&self.state).stop.is_some()
    }

    /// For the device tests: the thread, told to end, begins no write from now on.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hurry(&self) {
        lock(&self.state).stop = Some(Instant::now());
    }

    /// Tells the thread to end once every change handed to it is made, its last write of the
    /// pipeline cache's open part waiting for a creation until `until` at the latest. It begins no
    /// write past [`LAST_WRITES`]: what waits then is dropped and counted, so a disk that holds
    /// each write back holds the device's end for that long and the write under way. What is left
    /// of a dead generation waits for the next device on the directory.
    pub(crate) fn stop(&self, until: Option<Instant>) {
        let mut state = lock(&self.state);
        state.stop = Some(Instant::now() + LAST_WRITES);
        state.until = until;
        drop(state);
        self.changed.notify_one();
    }

    /// What to do next, once there is something.
    fn next(&self, core: &Core) -> Next {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.hold.pass();
        let mut state = lock(&self.state);
        loop {
            if state.stop.is_some_and(|last| Instant::now() >= last) {
                core.caches.give_up(&core.counters);
                return Next::End(state.until);
            }
            // Before the end, so a teardown writes every lowering handed over.
            if let Some(change) = core.caches.next_change() {
                return Next::Change(change);
            }
            if state.stop.is_some() {
                return Next::End(state.until);
            }
            // A creation that ends after this read sets its mark and then pokes under the lock,
            // which this thread holds until it waits.
            let now = host_time();
            let look = core.caches.look_in(now);
            if look.is_some_and(|due| due.is_zero()) {
                return Next::Look;
            }
            // Behind every write, a file at a time: a slow disk reads thousands for a minute, and
            // the lowerings handed over meanwhile are dropped past their queue's bound.
            if core.caches.is_reading_ahead() {
                return Next::ReadAhead;
            }
            let list = core.caches.list_in(now);
            if list.is_some_and(|due| due.is_zero()) {
                return Next::List;
            }
            if core.caches.is_removing() {
                return Next::Remove;
            }
            state = match look.into_iter().chain(list).min() {
                Some(due) => match self.changed.wait_timeout(state, due) {
                    Ok((state, _)) => state,
                    Err(poisoned) => poisoned.into_inner().0,
                },
                None => (self.changed.wait(state)).unwrap_or_else(PoisonError::into_inner),
            };
        }
    }
}

/// The cache thread, until it is stopped: the pipeline cache first.
pub(crate) fn run(core: Arc<Core>) {
    let caches = &core.caches;
    // SAFETY: the caches are the core's device's.
    unsafe { caches.seed(&core) };
    loop {
        match core.cache_thread.next(&core) {
            Next::ReadAhead => caches.read_ahead(),
            Next::List => caches.list_used(None),
            Next::Change(change) => caches.change(change, &core.counters),
            // SAFETY: the caches are the core's device's.
            Next::Look => unsafe { caches.look(&core.device, &core.counters) },
            Next::Remove => caches.remove_some(),
            Next::End(until) => {
                // SAFETY: the caches are the core's device's.
                unsafe { caches.last_write(&core.device, &core.counters, until) };
                caches.list_used(until);
                return;
            }
        }
    }
}

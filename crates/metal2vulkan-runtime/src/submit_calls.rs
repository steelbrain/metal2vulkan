//! The runtime's `vkQueueSubmit2` calls inside the driver, as the block-maker thread's memory
//! calls meet them.
//!
//! A driver may hold a submit made while another thread is inside `vkAllocateMemory` or
//! `vkFreeMemory` until that call returns, and hold it through calls made back to back (NVIDIA's
//! Linux driver 620.70.06 does, device-local memory included). So as each of its allocations and
//! frees returns, the block-maker thread marks the submit calls inside the driver then, and before
//! its next such call it waits until every one of them has come back ([`SubmitCalls::call`]);
//! where none is left inside, it goes straight on. A submit then waits out at most one of its
//! calls, the one it met, and what the thread made is handed on as soon as its call returned. A
//! submit never waits for the block-maker thread: its call counts itself in and out under a lock
//! held for an add, and wakes the thread only while it waits. An allocation a take waits for goes
//! straight on ([`SubmitCalls::hurry`]). A take that allocates on the
//! consumer's thread makes a single call, and waits for nothing; where that call failed for want
//! of memory, the frees of its own pass of the pool's idle memory are made as the block-maker
//! thread makes its own (`crate::memory::free_idle_inline`), as are the submit thread's ahead of
//! a retry.

use crate::counters::Counters;
use crate::device::lock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, PoisonError};

/// The device's submit calls inside the driver, the ones the block-maker thread's last memory call
/// met, and the paced `vkFreeMemory` calls inside the driver.
pub(crate) struct SubmitCalls {
    calls: Mutex<Calls>,
    /// Signalled as a call returns while a thread waits for one ([`Calls::waiting`]).
    returned: Condvar,
    /// The paced `vkFreeMemory` calls inside the driver ([`free`](Self::free)): the block-maker
    /// thread's, and those of an allocation's own pass on another thread. A driver may hold a
    /// submission made during one ([`Metrics::submissions_during_frees`]).
    ///
    /// [`Metrics::submissions_during_frees`]: crate::Metrics::submissions_during_frees
    freeing: AtomicU32,
    /// The paced `vkFreeMemory` calls begun: a submit call that sees it change from its entry to
    /// its return met a free that began beside it.
    frees_begun: AtomicU64,
    /// The device's counters: the block-maker thread's calls and its waits.
    counters: Counters,
    /// For the device tests: while set, the block-maker thread waits inside each of its frees,
    /// counted in [`freeing`](Self::freeing), before it calls `vkFreeMemory`.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    hold_frees: Mutex<bool>,
}

/// The submit calls counted in and out.
#[derive(Default)]
struct Calls {
    /// The calls that entered the driver.
    entered: u64,
    /// The calls that returned from it.
    returned: u64,
    /// The calls that had entered as the block-maker thread's last memory call returned: its
    /// next one starts once this many have returned.
    met: u64,
    /// The threads waiting for [`returned`](Self::returned) to reach a count.
    waiting: usize,
    /// The takes waiting for the unit the block-maker thread makes ([`SubmitCalls::hurry`]).
    hurried: usize,
}

/// A take that waits for the block-maker thread's allocation ([`SubmitCalls::hurry`]), until it
/// drops.
pub(crate) struct Hurry<'a>(&'a SubmitCalls);

impl Drop for Hurry<'_> {
    fn drop(&mut self) {
        lock(&self.0.calls).hurried -= 1;
    }
}

/// A submit call inside the driver: counted out as it drops, once the call returned. It holds
/// what it saw of the block-maker thread's frees as it entered.
pub(crate) struct InDriver<'a> {
    calls: &'a SubmitCalls,
    /// Whether a paced `vkFreeMemory` was inside the driver as the call entered.
    in_free: bool,
    /// [`SubmitCalls::frees_begun`] as the call entered.
    begun: u64,
}

impl InDriver<'_> {
    /// Whether a paced `vkFreeMemory` was inside the driver as the call entered.
    pub(crate) fn entered_in_free(&self) -> bool {
        self.in_free
    }

    /// After the call returned: whether it met a paced free, one it entered during or one that
    /// began beside it.
    pub(crate) fn met_free(&self) -> bool {
        self.in_free || self.calls.frees_begun.load(Relaxed) != self.begun
    }
}

impl Drop for InDriver<'_> {
    fn drop(&mut self) {
        let calls = &self.calls;
        let mut counts = lock(&calls.calls);
        counts.returned += 1;
        if counts.waiting > 0 {
            calls.returned.notify_all();
        }
    }
}

impl SubmitCalls {
    /// None inside the driver, for a new device whose counters are `counters`.
    pub(crate) fn new(counters: Counters) -> SubmitCalls {
        SubmitCalls {
            calls: Mutex::new(Calls::default()),
            returned: Condvar::new(),
            freeing: AtomicU32::new(0),
            frees_begun: AtomicU64::new(0),
            counters,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            hold_frees: Mutex::new(false),
        }
    }

    /// Counts in a `vkQueueSubmit2` call made at once after this: it is counted out as the
    /// returned guard drops, after the call returned, whatever it returned.
    pub(crate) fn enter(&self) -> InDriver<'_> {
        lock(&self.calls).entered += 1;
        InDriver {
            calls: self,
            in_free: self.freeing.load(Relaxed) > 0,
            begun: self.frees_begun.load(Relaxed),
        }
    }

    /// A take waits for the block-maker thread's allocation until the guard drops: that
    /// allocation waits for no submit call, as the take's own would not.
    pub(crate) fn hurry(&self) -> Hurry<'_> {
        let mut counts = lock(&self.calls);
        counts.hurried += 1;
        if counts.waiting > 0 {
            self.returned.notify_all();
        }
        Hurry(self)
    }

    /// On the block-maker thread, `call`, one `vkAllocateMemory`: first [`wait_out`] the submit
    /// calls the last memory call met, while no take waits for the allocation
    /// ([`hurry`](Self::hurry)), then the call, then marks the submit calls inside the driver as
    /// it returned.
    ///
    /// [`wait_out`]: Self::wait_out
    pub(crate) fn call<R>(&self, call: impl FnOnce() -> R) -> R {
        self.wait_out(|counts| counts.hurried > 0);
        let made = call();
        self.mark();
        made
    }

    /// `free`, one `vkFreeMemory`, on the block-maker thread or in an allocation's own pass on
    /// another thread: as [`call`](Self::call), counted in [`freeing`](Self::freeing) for the
    /// free's own length alone.
    pub(crate) fn free(&self, free: impl FnOnce()) {
        self.wait_out(|_| false);
        self.freeing.fetch_add(1, Relaxed);
        self.frees_begun.fetch_add(1, Relaxed);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        while crate::memory::on_block_maker() && *lock(&self.hold_frees) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        free();
        self.freeing.fetch_sub(1, Relaxed);
        self.mark();
    }

    /// Before one of the paced memory calls: waits until every submit call the last one met has
    /// returned, or until the call is `due` at once, blocking, for no longer than those calls
    /// take; with none left inside the driver, it returns at once. The call is counted in
    /// [`Metrics::maker_memory_calls`], and a wait in [`Metrics::maker_yields`] and
    /// [`Metrics::maker_yield_nanos`].
    ///
    /// [`Metrics::maker_memory_calls`]: crate::Metrics::maker_memory_calls
    /// [`Metrics::maker_yields`]: crate::Metrics::maker_yields
    /// [`Metrics::maker_yield_nanos`]: crate::Metrics::maker_yield_nanos
    fn wait_out(&self, due: impl Fn(&Calls) -> bool) {
        let mut counts = lock(&self.calls);
        let met = counts.met;
        if counts.returned >= met || due(&counts) {
            drop(counts);
            self.counters.maker_memory_call(None);
            return;
        }
        let since = crate::host_time();
        counts.waiting += 1;
        while counts.returned < met && !due(&counts) {
            counts = (self.returned.wait(counts)).unwrap_or_else(PoisonError::into_inner);
        }
        counts.waiting -= 1;
        drop(counts);
        let nanos = crate::host_time().saturating_sub(since);
        self.counters.maker_memory_call(Some(nanos));
    }

    /// As one of the paced memory calls returned: the submit calls inside the driver now are the
    /// ones the next one waits out.
    fn mark(&self) {
        let mut counts = lock(&self.calls);
        counts.met = counts.entered;
    }

    /// For the tests: whether a paced `vkFreeMemory` is inside the driver.
    #[cfg(test)]
    pub(crate) fn freeing(&self) -> bool {
        self.freeing.load(Relaxed) > 0
    }

    /// For the tests: the threads waiting for a submit call to return.
    #[cfg(test)]
    pub(crate) fn waiting(&self) -> usize {
        lock(&self.calls).waiting
    }

    /// For the device tests: holds each of the block-maker thread's frees, counted in
    /// [`freeing`](Self::freeing), while `hold` is true; an allocation's own pass on another
    /// thread is not held.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_frees(&self, hold: bool) {
        *lock(&self.hold_frees) = hold;
    }
}

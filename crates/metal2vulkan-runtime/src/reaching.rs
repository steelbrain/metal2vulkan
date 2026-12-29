//! What a release waits for before its memory, object or index goes: the command buffers
//! committed before it that may reach a resource past what they keep (`crate::command::Gpu::unbound`),
//! which may reach it with no handle of it, by address (a heap's buffers through an argument
//! buffer, a `gpuAddress` stored in memory) or through set 1 (a heap's textures and sampler states
//! by their resource IDs). Which of those resources such a command buffer reaches nothing names,
//! so every release waits for each one committed before it, as on a device-wide mark. A command
//! buffer that reaches only what it keeps is waited for by no release: what it keeps is not
//! released before it retires. A reader past what it keeps may read another block's bytes by
//! then, as on a Mac, but never memory or an object the device freed. Nothing is kept past the
//! work in flight, and no command buffer committed after the release is waited for.
//!
//! One list holds the fact ([`Reaching`]): each such command buffer joins it at its commit and
//! leaves it as the completion side retires it, the one end every command buffer comes to,
//! completed, withdrawn, abandoned, lost or stopped before it ran, once every submission that
//! carried a part of it completed. A release notes a place in the commit order ([`Wait`]), and its
//! wait is over once the list holds none at or before it.

use crate::device::lock;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// What a release waits for: every command buffer of [`Reaching`]'s committed up to this place in
/// the commit order, 0 for none. The later of two waits for every one either does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Wait(u64);

impl Wait {
    /// The place, None where there was no such command buffer yet.
    pub(crate) fn place(self) -> Option<u64> {
        (self.0 > 0).then_some(self.0)
    }

    /// Whether it waits for the one committed at `place`, of [`Reaching`]'s.
    pub(crate) fn holds(self, place: u64) -> bool {
        self.0 >= place
    }
}

/// The command buffers committed and not yet retired that may reach past what they keep.
pub(crate) struct Reaching {
    /// Each one's place in the commit order, rising, and whether the submit side is done with it:
    /// its last part is submitted, or it ended before that. No lock is taken under this one.
    list: Mutex<VecDeque<(u64, bool)>>,
    /// The first one's place, [`u64::MAX`] while there is none.
    oldest: AtomicU64,
    /// The place of the last one committed, retired since or not, 0 before the first.
    newest: AtomicU64,
}

impl Reaching {
    pub(crate) fn new() -> Reaching {
        Reaching {
            list: Mutex::default(),
            oldest: AtomicU64::new(u64::MAX),
            newest: AtomicU64::new(0),
        }
    }

    /// One is committed at `place`, under the work lock, so the places rise. It is the oldest
    /// before it is the newest: a release that notes its place finds it in the list.
    pub(crate) fn committed(&self, place: u64) {
        let mut list = lock(&self.list);
        list.push_back((place, false));
        if list.len() == 1 {
            self.oldest.store(place, Ordering::SeqCst);
        }
        self.newest.store(place, Ordering::SeqCst);
    }

    /// The submit side handed those at `places` to the completion side.
    pub(crate) fn handed_over(&self, places: impl IntoIterator<Item = u64>) {
        let mut places = places.into_iter().peekable();
        if places.peek().is_none() {
            return;
        }
        let mut list = lock(&self.list);
        for place in places {
            if let Ok(at) = list.binary_search_by_key(&place, |&(place, _)| place) {
                list[at].1 = true;
            }
        }
    }

    /// Those at `places` retire.
    pub(crate) fn retired(&self, places: impl IntoIterator<Item = u64>) {
        let mut places = places.into_iter().peekable();
        if places.peek().is_none() {
            return;
        }
        let mut list = lock(&self.list);
        for place in places {
            if let Ok(at) = list.binary_search_by_key(&place, |&(place, _)| place) {
                list.remove(at);
            }
        }
        let oldest = list.front().map_or(u64::MAX, |&(place, _)| place);
        self.oldest.store(oldest, Ordering::SeqCst);
    }

    /// What a release noted now waits for: those committed so far.
    pub(crate) fn noted(&self) -> Wait {
        Wait(self.newest.load(Ordering::SeqCst))
    }

    /// Whether none that `wait` waits for is in flight. Once true it stays so.
    pub(crate) fn over(&self, wait: Wait) -> bool {
        self.oldest.load(Ordering::SeqCst) > wait.0
    }

    /// Whether the submit side still holds one that `wait` waits for: it waits for an event's
    /// value, behind such a one, or for room.
    pub(crate) fn unsubmitted(&self, wait: Wait) -> bool {
        (lock(&self.list).iter())
            .take_while(|&&(place, _)| place <= wait.0)
            .any(|&(_, handed_over)| !handed_over)
    }

    /// For the device tests: how many are in flight.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn in_flight(&self) -> usize {
        lock(&self.list).len()
    }
}

#[cfg(test)]
mod tests {
    use super::Reaching;

    /// A wait is over once every one committed before it was noted retired, in whatever order they
    /// did, and one committed since moves nothing; what the submit side still holds is told apart
    /// from what it handed over.
    #[test]
    fn a_wait_is_over_once_what_was_committed_before_it_retired() {
        let reaching = Reaching::new();
        let none = reaching.noted();
        assert!(reaching.over(none) && none.place().is_none());
        reaching.committed(3);
        assert!(reaching.over(none), "noted before it");
        reaching.committed(5);
        let both = reaching.noted();
        assert_eq!(both.place(), Some(5));
        reaching.committed(8);
        assert!(!reaching.over(both) && reaching.unsubmitted(both));
        reaching.handed_over([5, 3]);
        assert!(!reaching.unsubmitted(both) && reaching.unsubmitted(reaching.noted()));
        reaching.retired([5]);
        assert!(!reaching.over(both), "the first is in flight");
        reaching.retired([3]);
        assert!(reaching.over(both) && !reaching.over(reaching.noted()));
        reaching.retired([8]);
        assert!(reaching.over(reaching.noted()));
        assert!(both > none && both == both.max(none));
    }
}

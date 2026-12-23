//! Short lists that forget the least recently used, a handful of entries searched in order:
//! [`LastUsed`], whose values other holders may keep past it, and a list in order of use that lets
//! go only of what no work holds ([`take_idle`]). A map of many entries, or one looked up by a key
//! it can hash with no work, is a [`Lru`](crate::kernel_map::Lru).

use std::sync::Arc;

/// The last values taken, at most `bound`, each under a key the caller compares: looked up by
/// borrowed parts of a key, which a hash would have to be built of. What it lets go it answers,
/// for the caller to drop once it holds no lock over the list: a value's drop may give the reaper
/// a job.
pub(crate) struct LastUsed<K, V> {
    bound: usize,
    /// Each with the number of its last use.
    entries: Vec<(K, V, u64)>,
    uses: u64,
}

impl<K, V: Clone> LastUsed<K, V> {
    /// An empty list of at most `bound` values.
    pub(crate) const fn new(bound: usize) -> LastUsed<K, V> {
        LastUsed {
            bound,
            entries: Vec::new(),
            uses: 0,
        }
    }

    /// The value of the first key `is` takes, now the most recently used.
    pub(crate) fn find(&mut self, is: impl Fn(&K) -> bool) -> Option<V> {
        let (_, value, used) = self.entries.iter_mut().find(|(key, _, _)| is(key))?;
        self.uses += 1;
        *used = self.uses;
        Some(value.clone())
    }

    /// The value held under `key`, now the most recently used: the one held already (another
    /// thread made it first), or `value`, kept now; and what that let go: `value` where `key` held
    /// one already, the least recently used where keeping `value` passed the bound, else nothing.
    pub(crate) fn keep(&mut self, key: K, value: V) -> (V, Option<V>)
    where
        K: PartialEq,
    {
        if let Some(held) = self.find(|k| *k == key) {
            return (held, Some(value));
        }
        self.uses += 1;
        let new = (key, value.clone(), self.uses);
        if self.entries.len() < self.bound {
            self.entries.push(new);
            return (value, None);
        }
        let least = self.entries.iter_mut().min_by_key(|(_, _, used)| *used);
        let gone = least.map(|entry| std::mem::replace(entry, new).1);
        (value, gone)
    }

    /// Forgets every value whose key `keep` does not take.
    pub(crate) fn retain(&mut self, keep: impl Fn(&K) -> bool) -> Vec<V> {
        (self.entries.extract_if(.., |(key, _, _)| !keep(key)))
            .map(|(_, value, _)| value)
            .collect()
    }

    /// The keys and values held, in no order.
    #[cfg(test)]
    pub(crate) fn each(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(key, value, _)| (key, value))
    }
}

/// Takes out of `held`, in order of use, the least recent first, the first entries whose `hold` is
/// the only one, until `room` or fewer remain or none is idle. A caller that gives a hold away
/// under the lock of its list alone calls this under that lock: what it finds with the list's
/// count alone is then idle, and stays so.
pub(crate) fn take_idle<E, T>(
    held: &mut Vec<E>,
    room: usize,
    hold: impl Fn(&E) -> &Arc<T>,
) -> Vec<E> {
    let mut excess = held.len().saturating_sub(room);
    if excess == 0 {
        return Vec::new();
    }
    let idle = held.extract_if(.., |entry| {
        let idle = excess > 0 && Arc::strong_count(hold(entry)) == 1;
        excess -= usize::from(idle);
        idle
    });
    idle.collect()
}

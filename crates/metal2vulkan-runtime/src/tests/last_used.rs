//! The short lists that forget the least recently used (`crate::last_used`), on the host.

use crate::kernel_map::MEMO_ENTRIES;
use crate::last_used::{take_idle, LastUsed};
use crate::render_pass::KEPT;
use std::sync::Arc;

/// A list filled past its bound, of a state's contents (two) and of the device's render pass
/// objects: the least recently used goes first, a find is a use, and a key kept twice keeps the
/// first value and lets the second go.
#[test]
fn a_list_holds_its_bound_and_forgets_the_least_recently_used() {
    for bound in [MEMO_ENTRIES, KEPT] {
        let mut list: LastUsed<usize, usize> = LastUsed::new(bound);
        for key in 0..bound {
            assert_eq!(list.keep(key, key), (key, None), "below {bound} none goes");
        }
        // Key 0 used again: key 1 is the least recently used.
        assert_eq!(list.find(|&key| key == 0), Some(0));
        assert_eq!(list.keep(1000, 1000), (1000, Some(1)));
        assert_eq!(list.find(|&key| key == 1), None);
        assert_eq!(list.keep(0, 7), (0, Some(7)), "the entry held stays");
        for key in 2000..2000 + 3 * bound {
            list.keep(key, key);
        }
        let mut held: Vec<usize> = list.each().map(|(&key, _)| key).collect();
        held.sort_unstable();
        assert!(held.into_iter().eq(2000 + 2 * bound..2000 + 3 * bound));
    }
}

/// What a list lets go it hands back, for the caller to drop past its lock: the least recently
/// used past the bound, and what a retain forgets. None is dropped inside.
#[test]
fn a_list_hands_back_what_it_lets_go() {
    let values: Vec<Arc<usize>> = (0..5).map(Arc::new).collect();
    let mut list: LastUsed<usize, Arc<usize>> = LastUsed::new(4);
    for value in &values[..4] {
        assert!(list.keep(**value, Arc::clone(value)).1.is_none());
    }
    let (_, out) = list.keep(4, Arc::clone(&values[4]));
    assert_eq!(out.as_deref(), Some(&0), "the least recently used");
    assert_eq!(Arc::strong_count(&values[0]), 2, "not dropped inside");
    let gone = list.retain(|key| key % 2 == 0);
    assert_eq!(gone.len(), 2, "the odd keys");
    assert!(gone
        .iter()
        .all(|value| **value % 2 == 1 && Arc::strong_count(value) == 2));
    assert_eq!(list.each().count(), 2, "2 and 4");
}

/// What nothing else holds goes, the least recently used first, until there is room: a held entry
/// stays, and where all are held none goes.
#[test]
fn a_list_lets_go_of_the_oldest_that_no_work_holds() {
    let mut list: Vec<Arc<usize>> = (0..6).map(Arc::new).collect();
    let held = [Arc::clone(&list[0]), Arc::clone(&list[2])];
    let taken = |list: &mut Vec<Arc<usize>>, room| {
        let gone = take_idle(list, room, |entry| entry);
        gone.iter().map(|entry| **entry).collect::<Vec<_>>()
    };
    assert_eq!(taken(&mut list, 6), [0usize; 0]);
    assert_eq!(taken(&mut list, 4), [1, 3]);
    assert!(list.iter().map(|entry| **entry).eq([0, 2, 4, 5]));
    assert_eq!(taken(&mut list, 0), [4, 5]);
    assert_eq!(taken(&mut list, 0), [0usize; 0]);
    drop(held);
    assert_eq!(taken(&mut list, 1), [0]);
}

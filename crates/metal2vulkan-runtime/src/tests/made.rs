//! What a [`Made`] does with a make that panics, and with calls beside a make in flight: no caller
//! is left waiting, and the value is made once.
//!
//! What a pipeline's cell and a state's variants do with their makes is `main_cells`',
//! `later_cells`' and `translate`'s.

use crate::made::{Made, WAITING};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::time::Duration;

/// A caller that waits for another's make in flight, which then panics, makes the value itself, and
/// the calls after it read that value: the panic leaves the cell as an error does.
#[test]
fn a_make_that_panics_frees_the_callers_that_wait_for_it() {
    let made = &Made::<u32>::default();
    let (started, start) = mpsc::channel();
    let (waits, waiting) = mpsc::channel();
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(move || {
            catch_unwind(AssertUnwindSafe(|| {
                made.ensure::<()>(|| {
                    started.send(()).expect("the test's channel");
                    (waiting.recv_timeout(Duration::from_secs(10))).expect("the second waits");
                    panic!("the make panics")
                })
                .copied()
            }))
        });
        start.recv().expect("the first make began");
        assert_eq!(
            made.ahead::<()>(|| panic!("one is making it")),
            Ok(None),
            "a make ahead of its need waits for none"
        );
        let second = scope.spawn(move || {
            WAITING.set(Some(waits));
            let value = made.ensure::<()>(|| Ok(7)).copied();
            WAITING.set(None);
            value
        });
        (first.join(), second.join())
    });
    assert!(first.expect("the panic is caught").is_err());
    assert_eq!(second.expect("the second caller"), Ok(7));
    assert_eq!(made.ahead::<()>(|| panic!("it is made")), Ok(None));
    assert_eq!(made.ensure::<()>(|| panic!("it is made")), Ok(&7));
}

/// A make ahead of its need after a panicking one makes the value.
#[test]
fn a_make_ahead_after_one_that_panicked_makes_the_value() {
    let mut made = Made::<u32>::default();
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        made.ahead::<()>(|| panic!("the make panics")).is_ok()
    }));
    assert!(panicked.is_err());
    assert_eq!(made.get(), None);
    assert_eq!(made.ahead::<()>(|| Ok(3)), Ok(Some(&3)));
    assert_eq!(made.take(), Some(3));
    assert_eq!(made.get(), None);
}

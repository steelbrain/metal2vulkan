//! The bytes a translation holds at once, counted by the test build's allocator.
//!
//! The allocator below counts the bytes the translation asked for, so a ledger's share of them is
//! a property of the code, not of the host. It is the global allocator of the crate's whole test
//! build, so it counts only inside `held_during`, and every other test allocates at the cost of
//! one thread-local read. Its counters are the measuring thread's own: the translation runs on its
//! caller's thread, so a measurement holds whether its test runs alone in its process (as nextest
//! runs every test) or beside others on libtest's threads (`cargo test`), whose allocations it
//! does not see.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// One thread's counts, while `held_during` measures on it.
#[derive(Clone, Copy)]
struct Counts {
    /// Whether the allocator counts this thread's allocations.
    counting: bool,
    /// The bytes live since `held_during` armed it, and their high-water mark.
    live: isize,
    peak: isize,
}

thread_local! {
    /// The calling thread's counts: a constant with no destructor, so the allocator reads it
    /// without allocating, at any point of the thread's life.
    static COUNTS: Cell<Counts> = const {
        Cell::new(Counts {
            counting: false,
            live: 0,
            peak: 0,
        })
    };
}

/// `grown` bytes allocated and `freed` released on the calling thread, while the allocator counts
/// there.
fn count(grown: usize, freed: usize) {
    let _ = COUNTS.try_with(|counts| {
        let mut now = counts.get();
        if now.counting {
            now.live += grown as isize - freed as isize;
            now.peak = now.peak.max(now.live);
            counts.set(now);
        }
    });
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            count(layout.size(), 0);
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            count(layout.size(), 0);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        count(0, layout.size());
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let grown = unsafe { System.realloc(pointer, layout, new_size) };
        if !grown.is_null() {
            count(new_size, layout.size());
        }
        grown
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// `work`'s result, and the most bytes it held at once on the calling thread beyond what was live
/// when it started.
fn measured<T>(work: impl FnOnce() -> T) -> (T, Counts) {
    let armed = Counts {
        counting: true,
        live: 0,
        peak: 0,
    };
    COUNTS.with(|counts| counts.set(armed));
    let value = work();
    let counts = COUNTS.with(|counts| {
        let mut now = counts.get();
        now.counting = false;
        counts.set(now);
        now
    });
    (value, counts)
}

/// `work`'s result, and the most bytes it held at once beyond what was live when it started (the
/// calling thread's, on which the translation runs).
pub(crate) fn held_during<T>(work: impl FnOnce() -> T) -> (T, u64) {
    let (value, counts) = measured(work);
    (value, counts.peak.max(0) as u64)
}

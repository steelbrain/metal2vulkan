// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
//! The idle rule can change while the allocation it picked stays idle. Run the pass on
//! the test's thread with the maker parked, and put the change in the unlocked wait.

use super::*;
use crate::tests::command::on_device::{within, Release as Unpark, PATIENCE};
use crate::tests::devices_of_the_cfgs_kind;
use crate::{Device, DeviceOptions, Gauges};
use std::sync::{mpsc, Barrier};
use std::thread;

fn parked(body: impl Fn(&str, &Device)) {
    let instance = crate::tests::validation::instance(&[]);
    let devices = devices_of_the_cfgs_kind(&instance);
    assert!(!devices.is_empty(), "no device of this cfg's kind");
    for (name, physical) in &devices {
        let park = Arc::new(Barrier::new(2));
        let options = DeviceOptions {
            maker: MakerTest::Park(Arc::clone(&park)),
            ..DeviceOptions::default()
        };
        let device = Device::new(physical, options).unwrap_or_else(|e| panic!("{name}: {e}"));
        park.wait();
        let unpark = Unpark::of(&park);
        let counters = device.counters();
        body(name, &device);
        device.core().pool.stop();
        drop(unpark);
        drop(device);
        within("all gauges zero after teardown", || {
            counters.gauges() == Gauges::default()
        });
    }
}

fn in_window<T: Send, U>(
    pool: &Pool,
    pass: impl FnOnce() -> T + Send,
    change: impl FnOnce() -> U,
) -> (T, U) {
    thread::scope(|scope| {
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel();
        pool.gate(GateAt::Window, (arrived, gate));
        let step = scope.spawn(pass);
        at_gate.recv_timeout(PATIENCE).expect("the retirement wait");
        let changed = change();
        drop(go);
        (step.join().expect("the pass"), changed)
    })
}

const PRIVATE: MemoryClass = MemoryClass::Private;
const LONG: u64 = ALLOCATION_LEN + ALLOCATION_LEN / 2;

fn texture(core: &Core, len: u64) -> Memory {
    core.pool
        .take(core, PRIVATE, len, u64::MAX, Site::TextureBlock)
        .expect("a texture block")
}

/// Take a different length in the window. The quiet class then needs its reserve, or
/// the idle long bytes drop below the bound. Without the take the same free must go ahead.
fn reuse(quiet: bool, changed: bool) {
    parked(|name, device| {
        let core = device.core();
        let pool = &core.pool;
        let counters = device.counters();
        let _clock = pool.hold_idle_clock();
        // Leave no idle Shared allocation for the quiet pass to pick first.
        let shared = pool
            .take(
                core,
                MemoryClass::Shared,
                ALLOCATION_LEN,
                u64::MAX,
                Site::SharedTake,
            )
            .expect("a live Shared unit");
        let len = if quiet { ALLOCATION_LEN } else { LONG };
        let target = texture(core, len);
        pool.give_back(target);
        let other = 2 * ALLOCATION_LEN;
        let count = if quiet { 1 } else { IDLE_LONG_BYTES / other };
        let others: Vec<_> = (0..count).map(|_| texture(core, other)).collect();
        for block in others {
            pool.give_back(block);
        }
        let pass = if quiet {
            Pass::Quiet
        } else {
            Pass::At(pool.stamp())
        };
        let selected = || {
            matches!(pool.rule(&pool.lock(), PRIVATE, pass),
            Rule::Free(memory, _) if memory == target.memory)
        };
        assert!(selected(), "{name}: initial candidate");
        let resident = counters.gauges().private_allocation_bytes;
        let ((), live) = in_window(
            pool,
            || {
                let (state, _) = idle_step(core, pool.lock(), pass, &mut false);
                drop(state);
            },
            || {
                let live = changed.then(|| texture(core, other));
                assert_eq!(selected(), !changed, "{name}: candidate after the take");
                assert!(pool
                    .lock()
                    .find(PRIVATE, target.memory)
                    .is_some_and(|a| a.id == target.allocation && a.live == 0));
                live
            },
        );
        let before = counters.metrics();
        let again = texture(core, len);
        let after = counters.metrics();
        let makes = after.texture_block_allocations.count - before.texture_block_allocations.count;
        let hits = after.takes_from_free_ranges - before.takes_from_free_ranges;
        let same = again.allocation == target.allocation;
        let now = counters.gauges().private_allocation_bytes;
        pool.give_back(again);
        if let Some(live) = live {
            pool.give_back(live);
        }
        pool.give_back(shared);
        println!("{name}: quiet={quiet} changed={changed} same={same} makes={makes} hits={hits}");
        assert_eq!(same, changed, "{name}: reuse the allocation the rule keeps");
        assert_eq!((makes, hits), if changed { (0, 1) } else { (1, 0) });
        assert_eq!(
            now, resident,
            "{name}: resident Private bytes after the take"
        );
        for _ in 0..count + 4 {
            let (state, step) = idle_step(core, pool.lock(), Pass::Quiet, &mut false);
            drop(state);
            if matches!(step, Idle::Wake(_)) {
                break;
            }
        }
        assert_eq!(
            counters.gauges().private_allocation_bytes,
            0,
            "{name}: fully quiet"
        );
    });
}

#[test]
fn a_quiet_free_rechecks_the_unit_reserve() {
    reuse(true, true);
}

#[test]
fn a_still_quiet_unit_is_freed() {
    reuse(true, false);
}

#[test]
fn an_over_bound_free_rechecks_the_idle_bytes() {
    reuse(false, true);
}

#[test]
fn a_still_over_bound_allocation_is_freed() {
    reuse(false, false);
}

/// A retiring allocation takes priority during the pass of a failed allocation. Its own wait
/// decides whether the pass can free anything and earn the retry of the first memory type.
fn pressure(first_pending: bool, pending: bool) {
    parked(|name, device| {
        let core = device.core();
        let pool = &core.pool;
        let counters = device.counters();
        let target = texture(core, LONG);
        let retiring = texture(core, LONG);
        pool.give_back(target);
        if first_pending {
            pool.lock()
                .find(PRIVATE, target.memory)
                .expect("first allocation")
                .wait = Wait::Progress(u64::MAX);
        }
        let before = counters.metrics();
        core.stands.fail_private.store(1, Ordering::Relaxed);
        let (made, ()) = in_window(
            pool,
            || pool.take(core, PRIVATE, LONG + GRANULE, u64::MAX, Site::TextureBlock),
            || {
                pool.give_back(retiring);
                let mut state = pool.lock();
                // Give this allocation a spill's retirement priority without changing the
                // memory type or the host and spill gauges.
                let a = state
                    .find(PRIVATE, retiring.memory)
                    .expect("second allocation");
                a.retiring = true;
                if pending {
                    a.wait = Wait::Progress(u64::MAX);
                }
                assert!(matches!(
                    pool.rule(&state, PRIVATE, Pass::Short),
                    Rule::Free(memory, Cause::Spilled) if memory == retiring.memory
                ));
            },
        );
        let after = counters.metrics();
        let retries = after.allocation_retries - before.allocation_retries;
        let successes = after.allocation_retries_made - before.allocation_retries_made;
        let kept = |id| pool.allocations(PRIVATE).iter().any(|&(a, ..)| a == id);
        let waiting = pool
            .lock()
            .find(PRIVATE, retiring.memory)
            .is_some_and(|a| matches!(a.wait, Wait::Progress(u64::MAX)));
        let local = made.as_ref().is_ok_and(|block| block.device_local);
        if let Ok(block) = made {
            pool.give_back(block);
        }
        println!("{name}: first_pending={first_pending} pending={pending} retries={retries} successes={successes}");
        assert_eq!((retries, successes), if pending { (0, 0) } else { (1, 1) });
        assert_eq!(kept(target.allocation), first_pending || pending);
        assert_eq!(kept(retiring.allocation), pending);
        assert_eq!(waiting, pending);
        assert!(pending || local, "{name}: the Private retry");
    });
}

#[test]
fn a_new_retiring_candidate_is_checked_before_the_retry() {
    pressure(false, false);
}

#[test]
fn a_new_retiring_candidate_keeps_its_own_unfinished_wait() {
    pressure(false, true);
}

#[test]
fn the_first_candidates_unfinished_wait_does_not_hold_the_new_one() {
    pressure(true, false);
}

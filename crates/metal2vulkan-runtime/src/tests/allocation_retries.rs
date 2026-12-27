//! An allocation of the pool that fails for want of memory, under a device cfg on every device of
//! the cfg's kind, through the tests' stand-ins: `Stands::fail_private` fails the Private type out
//! of device memory, `Stands::fail_shared` the Shared type out of host memory, and
//! `Stands::allocation_cap` holds the device to a count of live allocations, each before the driver
//! is called. The pool frees its idle allocations whose work completed, at once, and the
//! allocation is made in its first type once more where that free gave memory back. Each take in
//! (a) to (e) is longer than a unit, so it makes an allocation of its own on the test's thread
//! (the taker's path: it frees the idle allocations on its own thread), and (a) to (e) hold the
//! block-maker thread's makes ahead of need (`Pool::hold_ahead`), so it makes nothing beside the
//! take and no make of its own meets the stand-in. (f) is the block-maker thread's own make. Each test that
//! leaves an allocation idle holds the idle clock first (`Pool::hold_idle_clock`), so the
//! block-maker thread's idle rule never frees it by its age while the test needs it, however late
//! the test's thread runs; a call that failed for want of memory still has it freed at once. A
//! take that fails where it should go names what it met: its retry counts and whether the idle
//! allocation was still in the pool (`met`).
//!
//! - (a) A Private take whose first call fails once, with an idle allocation present: the idle one
//!   is freed, the retry goes and nothing spills.
//! - (b) Nothing idle: no retry. A Private take spills, or fails where its buffer takes no other
//!   type, and a Shared take fails with its error, as before.
//! - (c) A Shared take whose first call fails once, with an idle allocation present and the test's
//!   thread late on purpose, twice the idle age: the idle one is still idle, then freed, and the
//!   retry goes.
//! - (d) A fill of Shared takes while every call of the Shared type fails, with an idle allocation
//!   of another length present: it ends in the allocation's error, retried at most once.
//! - (e) At the device's count of allocations: with an idle allocation present, the make goes once
//!   the idle one is freed; with none idle, `Limit::MemoryAllocations`.
//! - (f) The block-maker thread's make ahead of need, set off by a take of a whole unit that lands
//!   in the Private reserve and allocates nothing itself: its first call fails once, with an idle
//!   allocation present; the thread frees the idle one in its own pass, and its retry goes.
//! - (g) As (c), with every free of the block-maker thread held (`SubmitCalls::hold_frees`), so
//!   that thread is late past any wait for it: the idle one is still freed, by the take's own
//!   pass, its free waiting out the submit calls as the block-maker thread's do
//!   (`Metrics::maker_memory_calls`), and the retry goes.
//! - (h) An ask of the block-maker thread to free every idle allocation now
//!   (`Pool::free_idle_now`), made while its pass for an earlier ask has the pool's lock dropped
//!   (`GateAt::Window`), is answered at once by its next pass, not at its next wake.
//! - (i) As (c), while the block-maker thread's free of the idle allocation is in flight, out of
//!   the pool and held inside its `vkFreeMemory` (`SubmitCalls::hold_frees`): the take's own pass
//!   finds nothing to free, waits for that free to end, and its retry goes.
//! - (j) As (i), with nothing idle, while the block-maker thread's free of memory given back to it
//!   (`Pool::give_back_loose`) is in flight, held so: the take waits for that free, and its retry
//!   goes.
//! - (k) As (i), with the block-maker thread's free let go and ended after the take's first call
//!   failed and before its own pass (`GateAt::Failed`): nothing is in flight or idle when the
//!   pass runs, and the retry goes, as that free came after the first call.
//! - (o) As (c), while the block-maker thread is inside an import's release, the consumer's own
//!   closure, held there until the take has returned: the import's free has ended, so the take
//!   waits for no such closure, and its retry goes.
//! - (p) At the device's count of allocations, with nothing idle, while the block-maker thread has
//!   freed an import's memory and not yet lowered the count (`GateAt::Counted`): the take waits
//!   for that, and its retry goes.
//! - (q) A take whose own allocation fails, as the first event of a quiet device whose
//!   block-maker thread had failed to make the class's unit: the thread makes it now.
//!
//! The block-maker thread's wakes given while its pass has the pool's lock dropped, as in (h),
//! each counted under the lock (`Pool::wake`):
//!
//! - (l) A stop, as a quiesce makes it: the thread ends as the pass does, and the quiesce answers
//!   true, with no wake after it.
//! - (m) An ask for an internal, as the parameter ring's take makes it: the next pass makes it.
//! - (n) A quiet device's thread sleeps: the count turns no pass into a busy loop.
//! - (o) The end of the last command buffer in flight wakes no thread that sleeps to the quiet time
//!   already (`Pool::ended`), and the device is quiet at the quiet time from the last end.

use crate::memory::{GateAt, Holds, Internal, Loose, Pool, IDLE_AGE_NANOS, QUIET_NANOS};
use crate::own_buffer::{OwnBuffer, OwnKind};
use crate::places::Fits;
use crate::submit_calls::SubmitCalls;
use crate::tests::command::on_device::{
    each_device, fill, finished, stocked, within, Arena, Stocked, PATIENCE,
};
use crate::tests::skips::skipped;
use crate::{
    AllocationId, Block, CommandBuffer, CommandBufferStatus, Device, Error, Limit, MemoryClass,
    Metrics, SharedEvent,
};
use ash::vk;
use std::ptr::NonNull;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// Takes a block of `class` and `len` bytes, longer than a unit, so an allocation of its own, and
/// gives it back: the allocation is idle, and the idle rule weighs it. Its number.
pub(crate) fn idle(name: &str, device: &Device, class: MemoryClass, len: u64) -> AllocationId {
    let block = (device.take_block(class, len))
        .unwrap_or_else(|error| panic!("{name}: a block to give back: {error}"));
    let (id, allocation) = (block.id, block.allocation);
    (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: a release: {error}"));
    within("the block given back", || device.core().pool.holds(id));
    allocation
}

/// The test's thread late on purpose: it sleeps twice the idle age, so what it left idle is past
/// the idle age by the clock when it goes on.
fn late() {
    thread::sleep(Duration::from_nanos(2 * IDLE_AGE_NANOS));
}

/// Whether the pool still holds `allocation` of `class`.
pub(crate) fn holds(device: &Device, class: MemoryClass, allocation: AllocationId) -> bool {
    (device.core().pool.allocations(class).iter()).any(|&(id, ..)| id == allocation)
}

/// The retries, the retries made and the idle allocations freed from `before` to now.
fn counted(device: &Device, before: &Metrics) -> (u64, u64, u64) {
    let now = device.counters().metrics();
    (
        now.allocation_retries - before.allocation_retries,
        now.allocation_retries_made - before.allocation_retries_made,
        now.allocations_freed - before.allocations_freed,
    )
}

/// The line each test prints: what it saw, and the counters from `before` to now.
fn report(name: &str, device: &Device, before: &Metrics, saw: &str) {
    let (retries, made, freed) = counted(device, before);
    println!(
        "allocation retry: {name}: {saw}: allocation_retries +{retries}, \
         allocation_retries_made +{made}, allocations_freed +{freed}"
    );
}

/// What a take that failed met, for its panic: its arm (no retry, as the pool freed nothing
/// before the take went on, or a retry whose call failed too), the counts from `before` to now,
/// and whether the pool still holds the idle allocation `allocation` of `class`.
fn met(device: &Device, before: &Metrics, class: MemoryClass, allocation: AllocationId) -> String {
    let (retries, made, freed) = counted(device, before);
    let arm = match (retries, made) {
        (0, _) => "no retry: the pool freed nothing before the take went on",
        (_, 0) => "a retry, whose call failed too",
        _ => "a retry that went",
    };
    format!(
        "{arm}; allocation_retries +{retries}, allocation_retries_made +{made}, \
         allocations_freed +{freed}; the idle allocation still in the pool: {}",
        holds(device, class, allocation)
    )
}

/// Whether `error` is the Shared stand-in's: `vkAllocateMemory` out of host memory.
fn shared_error(error: &Error) -> bool {
    matches!(
        error,
        Error::Vulkan {
            call: "vkAllocateMemory",
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        }
    )
}

/// Gives `block` back.
fn release(name: &str, device: &Device, block: Block) {
    (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: a release: {error}"));
}

/// (a) A Private take whose first call fails once out of device memory, an idle allocation of
/// another length present: the idle one is freed, the second call in the Private type goes, the
/// block is device-local and nothing spilled.
#[test]
fn a_private_allocation_out_of_memory_frees_an_idle_one_and_goes_on_its_retry() {
    each_device(|name, _, device| {
        let core = device.core();
        // The makes ahead of need held: the take alone meets the stand-in.
        let _stocked = stocked(core);
        let unit = MemoryClass::Private.block_len();
        // The idle clock held: the idle allocation stays idle until the take, however late.
        let allocation = idle(name, &device, MemoryClass::Private, 2 * unit);
        let before = device.counters().metrics();
        core.stands.fail_private.store(1, Relaxed);
        let taken = device.take_block(MemoryClass::Private, 3 * unit);
        assert_eq!(
            core.stands.fail_private.load(Relaxed),
            0,
            "{name}: the first call failed"
        );
        let block = taken.unwrap_or_else(|error| {
            let met = met(&device, &before, MemoryClass::Private, allocation);
            panic!("{name}: the take: {error}; {met}")
        });
        assert!(block.device_local, "{name}: in the Private type");
        assert_eq!(
            device.counters().gauges().spilled_bytes,
            0,
            "{name}: nothing spilled"
        );
        assert!(
            !holds(&device, MemoryClass::Private, allocation),
            "{name}: the idle allocation freed"
        );
        assert_eq!(
            counted(&device, &before),
            (1, 1, 1),
            "{name}: (retries, retries made, allocations freed)"
        );
        report(
            name,
            &device,
            &before,
            "the idle one freed, and the retry went",
        );
        release(name, &device, block);
    });
}

/// (b) Nothing idle but each class's reserve, which the idle rule keeps: no retry. A Shared take
/// whose first call fails once fails with that error; a Private one spills to the next type its
/// buffer takes, or fails out of device memory where it takes no other.
#[test]
fn an_allocation_out_of_memory_with_nothing_idle_spills_or_fails_as_before() {
    each_device(|name, _, device| {
        let core = device.core();
        // The makes ahead of need held: the takes alone meet the stand-ins.
        let _stocked = stocked(core);
        let before = device.counters().metrics();
        core.stands.fail_shared.store(1, Relaxed);
        let shared = device.take_block(MemoryClass::Shared, 2 * MemoryClass::Shared.block_len());
        assert_eq!(
            core.stands.fail_shared.load(Relaxed),
            0,
            "{name}: the Shared call failed"
        );
        match shared {
            Err(error) if shared_error(&error) => {}
            Err(error) => panic!("{name}: the Shared take: {error}"),
            Ok(_) => panic!("{name}: the Shared take went"),
        }
        core.stands.fail_private.store(1, Relaxed);
        let private = device.take_block(MemoryClass::Private, 2 * MemoryClass::Private.block_len());
        assert_eq!(
            core.stands.fail_private.load(Relaxed),
            0,
            "{name}: the Private call failed"
        );
        assert_eq!(
            counted(&device, &before),
            (0, 0, 0),
            "{name}: (retries, retries made, allocations freed)"
        );
        let spilled = match private {
            Ok(block) => {
                assert!(!block.device_local, "{name}: a spilled block");
                release(name, &device, block);
                within("the spilled block freed", || {
                    device.counters().gauges().spilled_bytes == 0
                });
                true
            }
            Err(error) if error.is_out_of_device_memory() => false,
            Err(error) => panic!("{name}: the Private take: {error}"),
        };
        report(
            name,
            &device,
            &before,
            &format!("no retry; the Shared take failed, the Private one spilled: {spilled}"),
        );
    });
}

/// (c) A Shared take whose first call fails once out of host memory, an idle allocation of another
/// length present, made with the test's thread late on purpose, twice the idle age past the
/// give-back: with the idle clock held, the idle allocation is still in the pool when the take
/// comes, past the idle age by the clock; it is freed and the second call in the Shared type goes.
#[test]
fn a_shared_allocation_out_of_memory_frees_an_idle_one_and_goes_on_its_retry() {
    each_device(|name, _, device| {
        let core = device.core();
        // The makes ahead of need held: the take alone meets the stand-in.
        let _stocked = stocked(core);
        let unit = MemoryClass::Shared.block_len();
        // The idle clock held: the idle allocation stays idle until the take, however late.
        let allocation = idle(name, &device, MemoryClass::Shared, 2 * unit);
        late();
        let age = device.counters().gauges().shared_idle_age_nanos;
        assert!(
            age >= IDLE_AGE_NANOS && holds(&device, MemoryClass::Shared, allocation),
            "{name}: the idle allocation, idle {} us, still in the pool past the idle age",
            age / 1000
        );
        let before = device.counters().metrics();
        core.stands.fail_shared.store(1, Relaxed);
        let taken = device.take_block(MemoryClass::Shared, 3 * unit);
        assert_eq!(
            core.stands.fail_shared.load(Relaxed),
            0,
            "{name}: the first call failed"
        );
        let block = taken.unwrap_or_else(|error| {
            let met = met(&device, &before, MemoryClass::Shared, allocation);
            panic!("{name}: the take: {error}; {met}")
        });
        assert!(block.contents.is_some(), "{name}: a Shared block, mapped");
        assert!(
            !holds(&device, MemoryClass::Shared, allocation),
            "{name}: the idle allocation freed"
        );
        assert_eq!(
            counted(&device, &before),
            (1, 1, 1),
            "{name}: (retries, retries made, allocations freed)"
        );
        report(
            name,
            &device,
            &before,
            "the idle one freed, and the retry went",
        );
        release(name, &device, block);
    });
}

/// (d) A fill of Shared takes of two units while every call of the Shared type fails: the first
/// lands in an idle allocation of its length, and the next, which no free range fits, ends the
/// fill with the allocation's error, retried at most once and never made, though an idle
/// allocation of another length is there to free.
#[test]
fn a_fill_past_capacity_ends_in_the_allocations_error() {
    each_device(|name, _, device| {
        let core = device.core();
        // The makes ahead of need held: the fill alone meets the stand-in.
        let _stocked = stocked(core);
        let unit = MemoryClass::Shared.block_len();
        // The idle clock held: both idle allocations stay idle until the fill, however late.
        idle(name, &device, MemoryClass::Shared, 4 * unit);
        let fit = idle(name, &device, MemoryClass::Shared, 2 * unit);
        let before = device.counters().metrics();
        core.stands.fail_shared.store(u32::MAX, Relaxed);
        let mut taken = Vec::new();
        let ended = loop {
            assert!(taken.len() < 4, "{name}: the fill never ended");
            match device.take_block(MemoryClass::Shared, 2 * unit) {
                Ok(block) => taken.push(block),
                Err(error) => break error,
            }
        };
        core.stands.fail_shared.store(0, Relaxed);
        assert!(
            shared_error(&ended),
            "{name}: the fill ended in the allocation's error: {ended}"
        );
        let landed: Vec<AllocationId> = taken.iter().map(|block| block.allocation).collect();
        assert_eq!(
            landed,
            [fit],
            "{name}: the one block, in the idle allocation"
        );
        let (retries, made, _) = counted(&device, &before);
        assert!(
            retries <= 1 && made == 0,
            "{name}: {retries} retries, {made} made"
        );
        report(
            name,
            &device,
            &before,
            "the fill ended in the allocation's error",
        );
        for block in taken {
            release(name, &device, block);
        }
    });
}

/// (e) The device at its count of live allocations (the cap set to the live count): a Private take
/// with an idle allocation present makes its allocation once the idle one is freed; again at the
/// count, with nothing idle, the take is `Limit::MemoryAllocations` at the cap.
#[test]
fn an_allocation_at_the_device_s_count_goes_once_an_idle_one_is_freed() {
    each_device(|name, _, device| {
        let core = device.core();
        // The makes ahead of need held: the take alone meets the count.
        let _stocked = stocked(core);
        let unit = MemoryClass::Private.block_len();
        let live = || {
            let blocks = device.counters().gauges().blocks;
            u32::try_from(blocks).expect("a count of allocations")
        };
        // The idle clock held: the idle allocation stays idle until the take, however late.
        let allocation = idle(name, &device, MemoryClass::Private, 2 * unit);
        let before = device.counters().metrics();
        core.stands.allocation_cap.store(live(), Relaxed);
        let taken = device.take_block(MemoryClass::Private, 3 * unit);
        let block = taken.unwrap_or_else(|error| {
            let met = met(&device, &before, MemoryClass::Private, allocation);
            panic!("{name}: the take at the count: {error}; {met}")
        });
        assert!(
            !holds(&device, MemoryClass::Private, allocation),
            "{name}: the idle allocation freed"
        );
        assert_eq!(
            counted(&device, &before),
            (1, 1, 1),
            "{name}: (retries, retries made, allocations freed)"
        );
        report(
            name,
            &device,
            &before,
            "at the count, the idle one freed, the retry went",
        );

        let before = device.counters().metrics();
        let cap = live();
        core.stands.allocation_cap.store(cap, Relaxed);
        match device.take_block(MemoryClass::Private, 4 * unit) {
            Err(Error::Limit(Limit::MemoryAllocations { max })) => {
                assert_eq!(max, cap, "{name}: the count named");
            }
            Err(error) => panic!("{name}: the take at the count, none idle: {error}"),
            Ok(_) => panic!("{name}: the take at the count, none idle, went"),
        }
        core.stands.allocation_cap.store(0, Relaxed);
        assert_eq!(
            counted(&device, &before),
            (0, 0, 0),
            "{name}: (retries, retries made, allocations freed)"
        );
        report(name, &device, &before, "at the count, none idle: the limit");
        release(name, &device, block);
    });
}

/// (f) The block-maker thread's own make: a take of a whole Private unit lands in the class's
/// reserve, a range carved with no allocation on the test's thread, and leaves the class with no
/// wholly free unit, so the block-maker thread makes one ahead of need. Its first call fails once
/// out of device memory, an idle allocation of two units present: the thread frees it in its own
/// pass, as an ask of itself would wait for its own answer, and its retry goes, the unit made in
/// the Private type with nothing spilled.
#[test]
fn the_block_maker_s_make_out_of_memory_frees_an_idle_one_in_its_own_pass() {
    each_device(|name, _, device| {
        let core = device.core();
        let _clock = stocked(core).clock;
        let unit = MemoryClass::Private.block_len();
        let reserve: Vec<AllocationId> = (core.pool.allocations(MemoryClass::Private).iter())
            .filter(|&&(_, len, live, _)| len == unit && live == 0)
            .map(|&(id, ..)| id)
            .collect();
        // The idle clock held: the idle allocation stays idle until the block-maker thread's make,
        // however late.
        let allocation = idle(name, &device, MemoryClass::Private, 2 * unit);
        let before = device.counters().metrics();
        core.stands.fail_private.store(1, Relaxed);
        let taken = device.take_block(MemoryClass::Private, unit);
        let block = taken.unwrap_or_else(|error| panic!("{name}: the unit's take: {error}"));
        within("the block-maker thread's unit made", || {
            core.pool.stocked(MemoryClass::Private)
        });
        let after = device.counters().metrics();
        assert_eq!(
            core.stands.fail_private.load(Relaxed),
            0,
            "{name}: the block-maker thread's first call failed"
        );
        assert!(
            reserve.contains(&block.allocation),
            "{name}: the take landed in the reserve {reserve:?}, not in {:?}",
            block.allocation
        );
        assert_eq!(
            (
                after.take_makes.count - before.take_makes.count,
                after.maker_makes.count - before.maker_makes.count,
            ),
            (0, 1),
            "{name}: (allocations the take made, units the block-maker thread made)"
        );
        assert!(
            !holds(&device, MemoryClass::Private, allocation),
            "{name}: the idle allocation freed"
        );
        assert_eq!(
            device.counters().gauges().spilled_bytes,
            0,
            "{name}: the unit in the Private type"
        );
        assert_eq!(
            counted(&device, &before),
            (1, 1, 1),
            "{name}: (retries, retries made, allocations freed)"
        );
        report(
            name,
            &device,
            &before,
            "the block-maker thread freed the idle one in its own pass, and its retry went",
        );
        release(name, &device, block);
    });
}

/// The block-maker thread's frees held (`SubmitCalls::hold_frees`) until this drops, at a test's
/// end or in its panic, so the device's teardown never waits on a held one.
pub(crate) struct HeldFrees<'a>(&'a SubmitCalls);

impl<'a> HeldFrees<'a> {
    pub(crate) fn new(calls: &'a SubmitCalls) -> HeldFrees<'a> {
        calls.hold_frees(true);
        HeldFrees(calls)
    }
}

impl Drop for HeldFrees<'_> {
    fn drop(&mut self) {
        self.0.hold_frees(false);
    }
}

/// (g) A Shared take whose first call fails once out of host memory, an idle allocation of
/// another length present, while every free of the block-maker thread waits until the take has
/// returned (`SubmitCalls::hold_frees`): the thread is late past any wait for its pass, however
/// long. The idle allocation is still freed before the second call, which goes in the Shared
/// type.
#[test]
fn a_shared_allocation_out_of_memory_goes_on_its_retry_while_the_block_maker_is_late() {
    each_device(|name, _, device| {
        let core = device.core();
        // The makes ahead of need held: the take alone meets the stand-in.
        let _stocked = stocked(core);
        let unit = MemoryClass::Shared.block_len();
        // The idle clock held: the idle allocation stays idle until the take, however late.
        let allocation = idle(name, &device, MemoryClass::Shared, 2 * unit);
        let before = device.counters().metrics();
        let frees = HeldFrees::new(&core.submit_calls);
        core.stands.fail_shared.store(1, Relaxed);
        let taken = device.take_block(MemoryClass::Shared, 3 * unit);
        drop(frees);
        assert_eq!(
            core.stands.fail_shared.load(Relaxed),
            0,
            "{name}: the first call failed"
        );
        let block = taken.unwrap_or_else(|error| {
            let met = met(&device, &before, MemoryClass::Shared, allocation);
            panic!("{name}: the take, the block-maker thread late: {error}; {met}")
        });
        assert!(block.contents.is_some(), "{name}: a Shared block, mapped");
        assert!(
            !holds(&device, MemoryClass::Shared, allocation),
            "{name}: the idle allocation freed"
        );
        assert_eq!(
            counted(&device, &before),
            (1, 1, 1),
            "{name}: (retries, retries made, allocations freed)"
        );
        // The take's free of the idle allocation, on the test's thread, waited out the submit
        // calls as the block-maker thread's frees do: the one paced memory call while the thread
        // makes nothing and its frees are held.
        let paced = device.counters().metrics().maker_memory_calls - before.maker_memory_calls;
        assert_eq!(paced, 1, "{name}: the take's frees paced");
        report(
            name,
            &device,
            &before,
            "the block-maker thread late, the idle one freed, and the retry went",
        );
        release(name, &device, block);
    });
}

/// (h) An ask to free every idle allocation now (`Pool::free_idle_now`) made while the block-maker
/// thread's pass for an earlier ask has the pool's lock dropped, for its look at the staging
/// regions (held there by the test's gate, `GateAt::Window`): the pass finds nothing to free and
/// answers the earlier ask, and the later one is answered at once by the thread's next pass, not
/// left for a wake that nothing here brings. Both asks wait up to the tests' patience; the later
/// one's wait is printed.
#[test]
fn an_ask_made_while_the_block_maker_s_pass_has_the_lock_dropped_is_answered_at_once() {
    each_device(|name, _, device| {
        let core = device.core();
        let pool = &core.pool;
        // The makes ahead of need held: nothing but the asks moves the pool.
        let _stocked = stocked(core);
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        pool.gate(GateAt::Window, (arrived, gate));
        thread::scope(|scope| {
            let first = scope.spawn(|| pool.free_idle_now(Instant::now() + PATIENCE));
            (at_gate.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: the first ask's pass at the gate"));
            let asks = pool.asks();
            let second = scope.spawn(|| {
                let began = Instant::now();
                (pool.free_idle_now(began + PATIENCE), began.elapsed())
            });
            within("the second ask made", || pool.asks() > asks);
            drop(go);
            let first = first.join().expect("the first ask");
            let (second, waited) = second.join().expect("the second ask");
            println!(
                "allocation retry: {name}: an ask made in the pass's window answered: {second}, \
                 after {} us",
                waited.as_micros()
            );
            assert!(first, "{name}: the first ask answered");
            assert!(
                second,
                "{name}: the ask made in the pass's window answered, after {} ms",
                waited.as_millis()
            );
        });
    });
}

/// (i) A Shared take whose first call fails once out of host memory while the block-maker thread's
/// free of the one idle allocation is in flight: the thread, asked to free every idle allocation
/// now, took it out of the pool and is held inside its free (`SubmitCalls::hold_frees`). The
/// take's own pass finds nothing to free; it waits for that free to end, which the test lets go
/// once the take waits for it (`Pool::free_waiters`) or has returned, and its second call
/// goes in the Shared type.
#[test]
fn a_shared_allocation_out_of_memory_waits_for_a_free_in_flight_and_goes_on_its_retry() {
    each_device(|name, _, device| {
        let core = device.core();
        let pool = &core.pool;
        // The makes ahead of need held: the take alone meets the stand-in.
        let _stocked = stocked(core);
        let unit = MemoryClass::Shared.block_len();
        // The idle clock held: the idle allocation is due only to the ask.
        let allocation = idle(name, &device, MemoryClass::Shared, 2 * unit);
        let before = device.counters().metrics();
        let frees = HeldFrees::new(&core.submit_calls);
        let returned = AtomicBool::new(false);
        let returned = &returned;
        thread::scope(|scope| {
            let ask = scope.spawn(|| pool.free_idle_now(Instant::now() + PATIENCE));
            within("the block-maker thread's free in flight", || {
                core.submit_calls.freeing() && !holds(&device, MemoryClass::Shared, allocation)
            });
            // The free goes on once the take waits for it, or has returned.
            let letgo = scope.spawn(move || {
                within(
                    "the take waiting for the free in flight, or returned",
                    || pool.free_waiters() > 0 || returned.load(SeqCst),
                );
                drop(frees);
            });
            core.stands.fail_shared.store(1, Relaxed);
            let taken = device.take_block(MemoryClass::Shared, 3 * unit);
            returned.store(true, SeqCst);
            letgo.join().expect("the free let go");
            assert!(
                ask.join().expect("the ask"),
                "{name}: the block-maker thread's answer"
            );
            assert_eq!(
                core.stands.fail_shared.load(Relaxed),
                0,
                "{name}: the first call failed"
            );
            let block = taken.unwrap_or_else(|error| {
                let met = met(&device, &before, MemoryClass::Shared, allocation);
                panic!("{name}: the take, a free in flight: {error}; {met}")
            });
            assert!(block.contents.is_some(), "{name}: a Shared block, mapped");
            assert_eq!(
                counted(&device, &before),
                (1, 1, 1),
                "{name}: (retries, retries made, allocations freed)"
            );
            report(
                name,
                &device,
                &before,
                "a free in flight waited for, and the retry went",
            );
            release(name, &device, block);
        });
    });
}

/// (j) A Shared take whose first call fails once out of host memory, with nothing idle, while the
/// block-maker thread's free of memory given back to it is in flight: a buffer and its own
/// allocation, given back as a parameter ring block is (`Pool::give_back_loose`), which the
/// thread took from its queue and is held inside the free of (`SubmitCalls::hold_frees`). The
/// take's own pass finds nothing to free; it waits for that free to end, which the test lets go
/// once the take waits for it (`Pool::free_waiters`) or has returned, and its second call
/// goes in the Shared type.
#[test]
fn a_shared_allocation_out_of_memory_waits_for_a_given_back_free_in_flight() {
    each_device(|name, _, device| {
        let core = device.core();
        let pool = &core.pool;
        // The makes ahead of need held: the take alone meets the stand-in.
        let _stocked = stocked(core);
        let unit = MemoryClass::Shared.block_len();
        let before = device.counters().metrics();
        let frees = HeldFrees::new(&core.submit_calls);
        let own = OwnBuffer::make(core, OwnKind::Staging, 4096).expect("a buffer");
        let loose = Loose::Buffer(own, None);
        // SAFETY: nothing uses the buffer or its memory.
        unsafe { pool.give_back_loose(loose) };
        let returned = AtomicBool::new(false);
        let returned = &returned;
        thread::scope(|scope| {
            within("the block-maker thread's free in flight", || {
                core.submit_calls.freeing()
            });
            // The free goes on once the take waits for it, or has returned.
            let letgo = scope.spawn(move || {
                within(
                    "the take waiting for the free in flight, or returned",
                    || pool.free_waiters() > 0 || returned.load(SeqCst),
                );
                drop(frees);
            });
            core.stands.fail_shared.store(1, Relaxed);
            let taken = device.take_block(MemoryClass::Shared, 3 * unit);
            returned.store(true, SeqCst);
            letgo.join().expect("the free let go");
            assert_eq!(
                core.stands.fail_shared.load(Relaxed),
                0,
                "{name}: the first call failed"
            );
            let block = taken.unwrap_or_else(|error| {
                let (retries, made, freed) = counted(&device, &before);
                panic!(
                    "{name}: the take, a given-back free in flight: {error}; allocation_retries \
                     +{retries}, allocation_retries_made +{made}, allocations_freed +{freed}"
                )
            });
            assert!(block.contents.is_some(), "{name}: a Shared block, mapped");
            assert_eq!(
                counted(&device, &before),
                (1, 1, 0),
                "{name}: (retries, retries made, allocations freed)"
            );
            report(
                name,
                &device,
                &before,
                "a given-back free in flight waited for, and the retry went",
            );
            release(name, &device, block);
        });
    });
}

/// (k) A Shared take whose first call fails once out of host memory, while the block-maker
/// thread's free of the one idle allocation, asked of it and held inside its `vkFreeMemory`
/// (`SubmitCalls::hold_frees`), is let go and ends between that failure and the take's own pass:
/// the take is held there by the test's gate (`GateAt::Failed`) until the free has ended. Its
/// pass then finds nothing idle and nothing in flight; the free ended after its first call began,
/// so its second call is made, and goes in the Shared type.
#[test]
fn a_shared_allocation_out_of_memory_retries_after_a_free_ended_before_its_pass() {
    each_device(|name, _, device| {
        let core = device.core();
        let pool = &core.pool;
        // The makes ahead of need held: the take alone meets the stand-in.
        let _stocked = stocked(core);
        let unit = MemoryClass::Shared.block_len();
        // The idle clock held: the idle allocation is due only to the ask.
        let allocation = idle(name, &device, MemoryClass::Shared, 2 * unit);
        let before = device.counters().metrics();
        let frees = HeldFrees::new(&core.submit_calls);
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        pool.gate(GateAt::Failed, (arrived, gate));
        thread::scope(|scope| {
            let ask = scope.spawn(|| pool.free_idle_now(Instant::now() + PATIENCE));
            within("the block-maker thread's free in flight", || {
                core.submit_calls.freeing() && !holds(&device, MemoryClass::Shared, allocation)
            });
            core.stands.fail_shared.store(1, Relaxed);
            let take = scope.spawn(|| device.take_block(MemoryClass::Shared, 3 * unit));
            (at_gate.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: the take at the gate after its failure"));
            // The free goes on and ends, and the block-maker thread answers, before the pass.
            drop(frees);
            assert!(
                ask.join().expect("the ask"),
                "{name}: the block-maker thread's answer"
            );
            drop(go);
            let taken = take.join().expect("the take");
            assert_eq!(
                core.stands.fail_shared.load(Relaxed),
                0,
                "{name}: the first call failed"
            );
            let block = taken.unwrap_or_else(|error| {
                let met = met(&device, &before, MemoryClass::Shared, allocation);
                panic!("{name}: the take, a free ended before its pass: {error}; {met}")
            });
            assert!(block.contents.is_some(), "{name}: a Shared block, mapped");
            assert_eq!(
                counted(&device, &before),
                (1, 1, 1),
                "{name}: (retries, retries made, allocations freed)"
            );
            report(
                name,
                &device,
                &before,
                "a free ended before the pass counted, and the retry went",
            );
            release(name, &device, block);
        });
    });
}

/// (o) A Shared take whose first call fails once out of host memory, with an idle allocation
/// present, while the block-maker thread is inside the release of an import given back, the
/// consumer's own closure, which waits until the take has returned: the take frees the idle
/// allocation and goes on its retry, waiting for no closure of the consumer's.
#[test]
fn a_shared_allocation_out_of_memory_waits_for_no_import_s_release() {
    each_device(|name, _, device| {
        let core = device.core();
        let Some(&(_, alignment)) = core.imports.host.as_ref() else {
            skipped(name, "imports no host memory");
            return;
        };
        let _stocked = stocked(core);
        let unit = MemoryClass::Shared.block_len();
        let allocation = idle(name, &device, MemoryClass::Shared, 2 * unit);
        let before = device.counters().metrics();
        let len = (64_u64 << 10).next_multiple_of(alignment);
        let layout = std::alloc::Layout::from_size_align(len as usize, alignment as usize)
            .expect("a layout of whole pages");
        // SAFETY: the layout's length is not 0.
        let pointer = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) })
            .unwrap_or_else(|| panic!("{name}: host memory"));
        let (inside, at_release) = mpsc::channel();
        let (go, word) = mpsc::channel::<()>();
        let (done, released) = mpsc::channel();
        let ends: Box<dyn FnOnce() + Send> = Box::new(move || {
            let _ = inside.send(());
            let _ = word.recv_timeout(PATIENCE);
            let _ = done.send(());
        });
        // SAFETY: the memory is the test's, freed below only once the release has run.
        let import = unsafe { device.import_host_memory(pointer, len, Some(ends)) };
        let (block, _) = import.unwrap_or_else(|error| panic!("{name}: an import: {error}"));
        drop(block);
        (at_release.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: the release"));
        core.stands.fail_shared.store(1, Relaxed);
        let (taken, returned) = thread::scope(|scope| {
            let take = scope.spawn(|| device.take_block(MemoryClass::Shared, 3 * unit));
            let deadline = Instant::now() + Duration::from_secs(5);
            while !take.is_finished() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
            let returned = take.is_finished();
            drop(go);
            (take.join().expect("the take"), returned)
        });
        (released.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: the release's end"));
        // SAFETY: allocated above with the same layout, and the import is gone.
        unsafe { std::alloc::dealloc(pointer.as_ptr(), layout) };
        assert!(
            returned,
            "{name}: the take waited for the import's release to return"
        );
        let block = taken.unwrap_or_else(|error| {
            let met = met(&device, &before, MemoryClass::Shared, allocation);
            panic!("{name}: the take, beside an import's release: {error}; {met}")
        });
        assert_eq!(
            counted(&device, &before),
            (1, 1, 1),
            "{name}: (retries, retries made, allocations freed)"
        );
        report(
            name,
            &device,
            &before,
            "beside an import's release, the retry went",
        );
        release(name, &device, block);
    });
}

/// (p) A Private take at the device's count of live allocations, with nothing idle, while the
/// block-maker thread has freed an import's memory and the count has not fallen yet, held there by
/// the test's gate (`GateAt::Counted`): the take waits for the end of that free, which comes once
/// the count has fallen, and its retry goes.
#[test]
fn an_allocation_at_the_device_s_count_waits_for_an_import_to_leave_it() {
    each_device(|name, _, device| {
        let core = device.core();
        let Some(&(_, alignment)) = core.imports.host.as_ref() else {
            skipped(name, "imports no host memory");
            return;
        };
        // The makes ahead of need held: the take alone meets the count.
        let _stocked = stocked(core);
        let len = (64_u64 << 10).next_multiple_of(alignment);
        let layout = std::alloc::Layout::from_size_align(len as usize, alignment as usize)
            .expect("a layout of whole pages");
        // SAFETY: the layout's length is not 0.
        let pointer = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) })
            .unwrap_or_else(|| panic!("{name}: host memory"));
        let (done, released) = mpsc::channel();
        let ends: Box<dyn FnOnce() + Send> = Box::new(move || {
            let _ = done.send(());
        });
        let (arrived, at_the_count) = mpsc::channel();
        let (go, gate) = mpsc::channel();
        core.pool.gate(GateAt::Counted, (arrived, gate));
        // SAFETY: the memory is the test's, freed below only once the release has run.
        let import = unsafe { device.import_host_memory(pointer, len, Some(ends)) };
        let (block, _) = import.unwrap_or_else(|error| panic!("{name}: an import: {error}"));
        drop(block);
        (at_the_count.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: the free"));
        let before = device.counters().metrics();
        let live = u32::try_from(device.counters().gauges().blocks).expect("a count");
        core.stands.allocation_cap.store(live, Relaxed);
        let unit = MemoryClass::Private.block_len();
        let taken = thread::scope(|scope| {
            let take = scope.spawn(|| device.take_block(MemoryClass::Private, 3 * unit));
            within("the take waiting for the free, or returned", || {
                core.pool.free_waiters() > 0 || take.is_finished()
            });
            drop(go);
            take.join().expect("the take")
        });
        core.stands.allocation_cap.store(0, Relaxed);
        (released.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: the release"));
        // SAFETY: allocated above with the same layout, and the import is gone.
        unsafe { std::alloc::dealloc(pointer.as_ptr(), layout) };
        let block = taken.unwrap_or_else(|error| {
            let counted = counted(&device, &before);
            panic!("{name}: the take at the count, beside an import's free: {error}; {counted:?}")
        });
        assert_eq!(
            counted(&device, &before),
            (1, 1, 0),
            "{name}: (retries, retries made, allocations freed)"
        );
        report(
            name,
            &device,
            &before,
            "at the count, beside an import's free, the retry went",
        );
        release(name, &device, block);
    });
}

/// Runs `run` while the block-maker thread is late past any wait for it: a pass of it is held with
/// the pool's lock dropped (`GateAt::Window`), having freed no allocation, as none is due at the
/// idle clock the caller holds, until `run` returns.
pub(crate) fn beside_a_late_maker<T>(name: &str, device: &Device, run: impl FnOnce() -> T) -> T {
    let pool = &device.core().pool;
    let (arrived, at_gate) = mpsc::channel();
    let (_go, gate) = mpsc::channel::<()>();
    pool.gate(GateAt::Window, (arrived, gate));
    pool.nudge();
    (at_gate.recv_timeout(PATIENCE))
        .unwrap_or_else(|_| panic!("{name}: the block-maker thread's pass at the gate"));
    run()
}

/// Wakes the block-maker thread as it drops (`Pool::nudge`): a test that ends in a panic with the
/// thread asleep through a wake it missed lets the thread go on, so the device's teardown, which
/// joins it, returns.
pub(crate) struct Nudge<'a>(pub(crate) &'a Pool);

impl Drop for Nudge<'_> {
    fn drop(&mut self) {
        self.0.nudge();
    }
}

/// A command buffer committed on `device` that waits for `event`'s value 1, which nothing
/// signals yet: the submit side holds it, and it stays in flight (`Pool::in_flight`), so the
/// block-maker thread's passes find the device in use with no quiet time ahead, and the thread
/// sleeps between them with no timeout.
fn held(name: &str, device: &Device, event: &SharedEvent) -> CommandBuffer {
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    (command_buffer.encode_wait_for_event(event.as_event(), 1))
        .unwrap_or_else(|error| panic!("{name}: a wait: {error}"));
    command_buffer.commit().expect("a commit");
    within("the held command buffer in flight", || {
        device.core().pool.in_flight() == 1
    });
    command_buffer
}

/// (l) A stop of the block-maker thread, as a quiesce or the device's teardown makes it
/// (`device::halt`), made while the thread's pass has the pool's lock dropped, for its look at the
/// staging regions (held there by the test's gate, `GateAt::Window`). A command buffer was in
/// flight as the pass began ([`held`]), so the thread would sleep with no timeout; the quiesce
/// ends that command buffer before the gate lets go, so its end's wake comes in the window too.
/// The thread ends as the pass does, and the quiesce answers true within the tests' patience,
/// not false at its deadline with the thread asleep through the stop.
#[test]
fn a_stop_made_while_the_block_maker_s_pass_has_the_lock_dropped_ends_the_thread() {
    each_device(|name, _, device| {
        let core = device.core();
        let pool = &core.pool;
        let _stocked = stocked(core);
        let event = device.new_shared_event().expect("a shared event");
        let command_buffer = held(name, &device, &event);
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        pool.gate(GateAt::Window, (arrived, gate));
        let _nudge = Nudge(pool);
        pool.nudge();
        thread::scope(|scope| {
            (at_gate.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: a pass at the gate"));
            let quiesce = scope.spawn(|| {
                let began = Instant::now();
                (device.quiesce(PATIENCE), began.elapsed())
            });
            within("the block-maker thread stopped", || pool.stopped());
            within("the held command buffer ended", || pool.in_flight() == 0);
            drop(go);
            let (idle, took) = quiesce.join().expect("the quiesce");
            println!(
                "maker wakes: {name}: a stop made in the pass's window: the quiesce answered \
                 {idle} after {} us",
                took.as_micros()
            );
            assert!(
                idle,
                "{name}: a stop made in the pass's window: the quiesce answered false after {} ms",
                took.as_millis()
            );
        });
        assert_eq!(
            command_buffer.status(),
            CommandBufferStatus::Error,
            "{name}: the held command buffer ended by the quiesce"
        );
    });
}

/// (m) An ask of the block-maker thread for an internal, as a running program's take of the
/// parameter ring makes it for the ring's next block (`Pool::ask`, `crate::ring`), made while the
/// thread's pass has the pool's lock dropped as in (l), with a command buffer in flight as the
/// pass began: the thread's next pass makes the block, at once, not at a wake that nothing here
/// brings. The ring's blocks rise by one within the tests' patience.
#[test]
fn an_internal_asked_while_the_block_maker_s_pass_has_the_lock_dropped_is_made() {
    each_device(|name, _, device| {
        let core = device.core();
        let pool = &core.pool;
        let counters = device.counters();
        let _stocked = stocked(core);
        let event = device.new_shared_event().expect("a shared event");
        let command_buffer = held(name, &device, &event);
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        pool.gate(GateAt::Window, (arrived, gate));
        let _nudge = Nudge(pool);
        pool.nudge();
        (at_gate.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: a pass at the gate"));
        let rings = counters.gauges().ring_blocks;
        assert!(
            pool.ask(Internal::RingBlock),
            "{name}: the ring's next block asked"
        );
        drop(go);
        let began = Instant::now();
        within("the ring's next block made", || {
            counters.gauges().ring_blocks > rings
        });
        println!(
            "maker wakes: {name}: an internal asked in the pass's window: made after {} us",
            began.elapsed().as_micros()
        );
        event.set_signaled_value(1);
        finished(name, &command_buffer);
    });
}

/// (n) A quiet device's block-maker thread sleeps: once its passes have freed what quiet frees
/// (`Pool::await_pass`), it begins at most one more in half a second, so no wake it counts for
/// itself turns its loop into a busy one.
#[test]
fn a_quiet_device_s_block_maker_thread_sleeps() {
    each_device(|name, _, device| {
        let pool = &device.core().pool;
        drop(stocked(device.core()));
        within("the device quiet", || pool.is_quiet());
        pool.await_pass();
        let before = pool.passes_begun();
        thread::sleep(Duration::from_millis(500));
        let passes = pool.passes_begun() - before;
        println!("maker wakes: {name}: quiet, {passes} passes begun in 500 ms");
        assert!(
            passes <= 1,
            "{name}: quiet, the block-maker thread began {passes} passes in 500 ms"
        );
    });
}

/// (o) A program that commits a command buffer and waits for it, 100 times, while the block-maker
/// thread has nothing to do: every end leaves nothing in flight, and the thread begins at most 5
/// passes in all, and two more in each quiet time the rounds take ([`QUIET_NANOS`]). The thread
/// sleeps at most that long in real time, the idle clock held or not: a pass at that wake that
/// finds a command buffer in flight sleeps to its end, whose wake begins the second. On the idle
/// clock, held through them, the device is then not quiet a millisecond short of the quiet time
/// from the last end, and quiet at it.
#[test]
fn a_block_maker_thread_with_nothing_to_do_sleeps_through_the_ends_of_command_buffers() {
    each_device(|name, _, device| {
        let core = device.core();
        let pool = &core.pool;
        let mut arena = Arena::new(&device);
        let buffer = arena.buffer();
        let queue = device.new_command_queue(4).expect("a queue");
        let round = |word: u32| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &buffer, word);
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
        };
        let held = stocked(core);
        round(1);
        pool.await_pass();
        let before = pool.passes_begun();
        let began = Instant::now();
        for word in 0..100 {
            round(word);
        }
        let took = began.elapsed();
        let passes = pool.passes_begun() - before;
        println!(
            "maker wakes: {name}: 100 command buffers committed and waited for in {took:?}: \
             {passes} passes begun"
        );
        let most = 5 + 2 * (took.as_nanos() / u128::from(QUIET_NANOS)) as u64;
        assert!(
            passes <= most,
            "{name}: the block-maker thread began {passes} passes with nothing to do in {took:?}, \
             at most {most} wanted"
        );
        held.clock.advance(QUIET_NANOS - 1_000_000);
        assert!(!pool.is_quiet(), "{name}: quiet a millisecond short");
        held.clock.advance(1_000_000);
        assert!(
            pool.is_quiet(),
            "{name}: quiet at the quiet time from the last end"
        );
    });
}

/// Gives a foreground take one change after its first miss, before its second look: the memory it
/// needs, given back, or that and a stop. A take of an entire long block or an aligned unit lands
/// in what came back, whatever it is for.
fn at_miss(class: MemoryClass, site: crate::counters::Site, len: u64, stop: bool) {
    each_device(|name, _, device| {
        let core = device.core();
        let pool = &core.pool;
        let _stocked = stocked(core);
        let image = matches!(site, crate::counters::Site::TextureBlock).then_some(Fits {
            len,
            align: 1 << 16,
            depth_stencil: false,
        });
        let holds = image.map_or(Holds::Anything, Holds::Images);
        let take = || pool.take(core, class, len, u64::MAX, site, holds);
        let first = take().expect("the block to give back");
        let before = device.counters().metrics();
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel();
        pool.gate(GateAt::Miss, (arrived, gate));
        let result = thread::scope(|scope| {
            let second = scope.spawn(take);
            at_gate.recv_timeout(PATIENCE).expect("a first miss");
            if stop {
                pool.stop();
            }
            pool.give_back(first);
            drop(go);
            second.join().expect("the take")
        });
        let after = device.counters().metrics();
        let made = after.take_makes.count - before.take_makes.count;
        let reused = after.takes_from_free_ranges - before.takes_from_free_ranges;
        let same = result.as_ref().is_ok_and(|b| {
            b.device_memory() == first.device_memory()
                && b.base() == first.base()
                && b.id != first.id
        });
        if let Ok(memory) = &result {
            pool.give_back(*memory);
        }
        println!("{name} {class:?} {len} stop={stop} made={made} reused={reused} same={same}");
        if stop {
            assert!(
                matches!(result, Err(Error::Quiesced)),
                "{name}: take after stop"
            );
        } else {
            assert!(
                same,
                "{name}: reuse the returned memory under a new block number"
            );
            assert_eq!(after.takes.count - before.takes.count, 1);
            assert_eq!(
                after.private_long_reuses - before.private_long_reuses,
                u64::from(len > class.block_len())
            );
        }
        assert_eq!(
            after.take_lock_waits.count - before.take_lock_waits.count,
            1
        );
        assert_eq!((made, reused), (0, u64::from(!stop)));
    });
}

#[test]
fn a_texture_takes_the_unit_returned_after_its_first_miss() {
    at_miss(
        MemoryClass::Private,
        crate::counters::Site::TextureBlock,
        MemoryClass::Private.block_len(),
        false,
    );
}

#[test]
fn a_texture_takes_the_long_allocation_returned_after_its_first_miss() {
    let unit = MemoryClass::Private.block_len();
    at_miss(
        MemoryClass::Private,
        crate::counters::Site::TextureBlock,
        unit + unit / 2,
        false,
    );
}

#[test]
fn a_buffer_takes_the_long_allocation_returned_after_its_first_miss() {
    at_miss(
        MemoryClass::Private,
        crate::counters::Site::PrivateTake,
        2 * MemoryClass::Private.block_len(),
        false,
    );
}

#[test]
fn a_stop_after_a_textures_first_miss_prevents_a_make_and_reuse() {
    at_miss(
        MemoryClass::Private,
        crate::counters::Site::TextureBlock,
        2 * MemoryClass::Private.block_len(),
        true,
    );
}

#[test]
fn a_stop_after_a_shared_takes_first_miss_prevents_a_make() {
    at_miss(
        MemoryClass::Shared,
        crate::counters::Site::SharedTake,
        2 * MemoryClass::Shared.block_len(),
        true,
    );
}

/// (q) A take whose own allocation fails still gives the block-maker thread its look. The class's
/// unit could not be made ahead of need, and the device is quiet, so the thread sleeps until the
/// device's next event. That event is a take which nothing held fits and whose own allocation
/// fails too: the thread wakes for it and makes the unit, with no other call after the take.
#[test]
fn a_take_that_fails_wakes_the_block_maker_for_the_make_it_owes() {
    each_device(|name, _, device| {
        let core = device.core();
        let pool = &core.pool;
        let unit = MemoryClass::Shared.block_len();
        let Stocked { clock, ahead } = stocked(core);
        drop(ahead);
        core.stands.fail_shared.store(u32::MAX, Relaxed);
        // It lands in the class's one unit, and the thread fails to make the next.
        let block = (device.take_block(MemoryClass::Shared, unit))
            .unwrap_or_else(|error| panic!("{name}: the unit's take: {error}"));
        within("the block-maker thread's make failed", || {
            pool.failed(MemoryClass::Shared)
        });
        drop(clock);
        within("the device quiet", || pool.is_quiet());
        pool.await_pass();
        // From here the device is quiet no more, however late this test or the thread runs.
        let _clock = pool.hold_idle_clock();
        let held = pool.allocations(MemoryClass::Shared).len();
        let before = device.counters().metrics();
        core.stands.fail_shared.store(1, Relaxed);
        match device.take_block(MemoryClass::Shared, unit) {
            Err(error) if shared_error(&error) => {}
            Err(error) => panic!("{name}: the second take: {error}"),
            Ok(_) => panic!("{name}: the second take went"),
        }
        within("the unit made after a take that failed", || {
            pool.stocked(MemoryClass::Shared)
        });
        // The Private class holds no block, so its unit went with the quiet and comes back too.
        let made = pool.allocations(MemoryClass::Shared).len() - held;
        assert_eq!(made, 1, "{name}: Shared units the block-maker thread made");
        report(name, &device, &before, "the take failed, the unit was made");
        release(name, &device, block);
    });
}

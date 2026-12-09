//! An allocation of the pool that fails for want of memory, under a device cfg on every device of
//! the cfg's kind, through the tests' stand-ins: `Core::fail_private` fails the Private type out
//! of device memory, `Core::fail_shared` the Shared type out of host memory, and
//! `Core::allocation_cap` holds the device to a count of live allocations, each before the driver
//! is called. The pool frees its idle allocations whose work completed, at once, and the
//! allocation is made in its first type once more where that free gave memory back. Each take in
//! (a) to (e) is longer than a unit, so it makes an allocation of its own on the test's thread
//! (the taker's path: an ask of the block-maker thread), and (a) to (e) hold the block-maker
//! thread's makes ahead of need (`Pool::hold_ahead`), so it makes nothing beside the take and no
//! make of its own meets the stand-in. (f) is the block-maker thread's own make. Each test that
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

use crate::memory::IDLE_AGE_NANOS;
use crate::tests::command::on_device::{each_device, within};
use crate::tests::labels::Label;
use crate::{AllocationId, Block, Device, Error, Limit, MemoryClass, Metrics};
use ash::vk;
use std::sync::atomic::Ordering::Relaxed;
use std::thread;
use std::time::Duration;

/// Waits until the device made its internals and holds a wholly free unit of each class, so the
/// block-maker thread makes nothing while the test runs.
fn settle(device: &Device) {
    let core = device.core();
    core.pool.await_internals();
    within("a wholly free unit in each class", || {
        core.pool.stocked(MemoryClass::Private) && core.pool.stocked(MemoryClass::Shared)
    });
}

/// Takes a block of `class` and `len` bytes, longer than a unit, so an allocation of its own, and
/// gives it back: the allocation is idle, and the idle rule weighs it. Its number.
fn idle(name: &str, device: &Device, class: MemoryClass, len: u64) -> AllocationId {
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
fn holds(device: &Device, class: MemoryClass, allocation: AllocationId) -> bool {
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
    each_device(Label::AllocationRetryPrivate, |name, _, device| {
        let core = device.core();
        settle(&device);
        let unit = MemoryClass::Private.block_len();
        // The makes ahead of need held: the take alone meets the stand-in.
        let _ahead = core.pool.hold_ahead();
        // The idle clock held: the idle allocation stays idle until the take, however late.
        let _clock = core.pool.hold_idle_clock();
        let allocation = idle(name, &device, MemoryClass::Private, 2 * unit);
        let before = device.counters().metrics();
        core.fail_private.store(1, Relaxed);
        let taken = device.take_block(MemoryClass::Private, 3 * unit);
        assert_eq!(
            core.fail_private.load(Relaxed),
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
    each_device(Label::AllocationRetryNoneIdle, |name, _, device| {
        let core = device.core();
        settle(&device);
        // The makes ahead of need held: the takes alone meet the stand-ins.
        let _ahead = core.pool.hold_ahead();
        let before = device.counters().metrics();
        core.fail_shared.store(1, Relaxed);
        let shared = device.take_block(MemoryClass::Shared, 2 * MemoryClass::Shared.block_len());
        assert_eq!(
            core.fail_shared.load(Relaxed),
            0,
            "{name}: the Shared call failed"
        );
        match shared {
            Err(error) if shared_error(&error) => {}
            Err(error) => panic!("{name}: the Shared take: {error}"),
            Ok(_) => panic!("{name}: the Shared take went"),
        }
        core.fail_private.store(1, Relaxed);
        let private = device.take_block(MemoryClass::Private, 2 * MemoryClass::Private.block_len());
        assert_eq!(
            core.fail_private.load(Relaxed),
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
    each_device(Label::AllocationRetryShared, |name, _, device| {
        let core = device.core();
        settle(&device);
        let unit = MemoryClass::Shared.block_len();
        // The makes ahead of need held: the take alone meets the stand-in.
        let _ahead = core.pool.hold_ahead();
        // The idle clock held: the idle allocation stays idle until the take, however late.
        let _clock = core.pool.hold_idle_clock();
        let allocation = idle(name, &device, MemoryClass::Shared, 2 * unit);
        late();
        let age = device.counters().gauges().shared_idle_age_nanos;
        assert!(
            age >= IDLE_AGE_NANOS && holds(&device, MemoryClass::Shared, allocation),
            "{name}: the idle allocation, idle {} us, still in the pool past the idle age",
            age / 1000
        );
        let before = device.counters().metrics();
        core.fail_shared.store(1, Relaxed);
        let taken = device.take_block(MemoryClass::Shared, 3 * unit);
        assert_eq!(
            core.fail_shared.load(Relaxed),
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
    each_device(Label::AllocationRetryFill, |name, _, device| {
        let core = device.core();
        settle(&device);
        let unit = MemoryClass::Shared.block_len();
        // The makes ahead of need held: the fill alone meets the stand-in.
        let _ahead = core.pool.hold_ahead();
        // The idle clock held: both idle allocations stay idle until the fill, however late.
        let _clock = core.pool.hold_idle_clock();
        idle(name, &device, MemoryClass::Shared, 4 * unit);
        let fit = idle(name, &device, MemoryClass::Shared, 2 * unit);
        let before = device.counters().metrics();
        core.fail_shared.store(u32::MAX, Relaxed);
        let mut taken = Vec::new();
        let ended = loop {
            assert!(taken.len() < 4, "{name}: the fill never ended");
            match device.take_block(MemoryClass::Shared, 2 * unit) {
                Ok(block) => taken.push(block),
                Err(error) => break error,
            }
        };
        core.fail_shared.store(0, Relaxed);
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
    each_device(Label::AllocationRetryCount, |name, _, device| {
        let core = device.core();
        settle(&device);
        let unit = MemoryClass::Private.block_len();
        let live = || {
            let blocks = device.counters().gauges().blocks;
            u32::try_from(blocks).expect("a count of allocations")
        };
        // The makes ahead of need held: the take alone meets the count.
        let _ahead = core.pool.hold_ahead();
        // The idle clock held: the idle allocation stays idle until the take, however late.
        let _clock = core.pool.hold_idle_clock();
        let allocation = idle(name, &device, MemoryClass::Private, 2 * unit);
        let before = device.counters().metrics();
        core.allocation_cap.store(live(), Relaxed);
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
        core.allocation_cap.store(cap, Relaxed);
        match device.take_block(MemoryClass::Private, 4 * unit) {
            Err(Error::Limit(Limit::MemoryAllocations { max })) => {
                assert_eq!(max, cap, "{name}: the count named");
            }
            Err(error) => panic!("{name}: the take at the count, none idle: {error}"),
            Ok(_) => panic!("{name}: the take at the count, none idle, went"),
        }
        core.allocation_cap.store(0, Relaxed);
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
    each_device(Label::AllocationRetryMaker, |name, _, device| {
        let core = device.core();
        settle(&device);
        let unit = MemoryClass::Private.block_len();
        let reserve: Vec<AllocationId> = (core.pool.allocations(MemoryClass::Private).iter())
            .filter(|&&(_, len, live, _)| len == unit && live == 0)
            .map(|&(id, ..)| id)
            .collect();
        // The idle clock held: the idle allocation stays idle until the block-maker thread's make,
        // however late.
        let _clock = core.pool.hold_idle_clock();
        let allocation = idle(name, &device, MemoryClass::Private, 2 * unit);
        let before = device.counters().metrics();
        core.fail_private.store(1, Relaxed);
        let taken = device.take_block(MemoryClass::Private, unit);
        let block = taken.unwrap_or_else(|error| panic!("{name}: the unit's take: {error}"));
        within("the block-maker thread's unit made", || {
            core.pool.stocked(MemoryClass::Private)
        });
        let after = device.counters().metrics();
        assert_eq!(
            core.fail_private.load(Relaxed),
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

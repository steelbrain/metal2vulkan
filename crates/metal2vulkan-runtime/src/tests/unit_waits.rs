//! A take that no free range fits while the block-maker thread makes a unit of its class
//! (`Pool::await_unit`), under a device cfg on every device of the cfg's kind: whole units taken
//! one after another land each in a unit that thread made, and none allocates on the consumer's
//! thread, a take in the middle of a pass of that thread's among them; the unit a take waits for
//! waits for no submit call inside the driver; a take lands in a unit that joined the pool after
//! the take found no range, the thread asleep again; and a take goes on with an allocation of its
//! own before that thread's first pass, while it is inside a free or the cut of an idle recorder's
//! command buffers, and where the consumer mapped no allocation of that thread's. That thread makes a
//! unit that is due before it frees memory given back. A long block goes out before that thread has
//! its pages gathered, and no thread frees its memory meanwhile. The consumer's map is told what
//! asked for each allocation and what the pool held then.

use crate::floor::image_types;
use crate::memory::{self, GateAt, Loose, MakerTest, QUIET_NANOS};
use crate::own_buffer::{OwnBuffer, OwnKind};
use crate::tests::allocation_retries::{holds, idle, HeldFrees};
use crate::tests::command::on_device::{
    each_device, each_device_with, finished, idle_clock_held, stocked, within, Arena, Release,
    Stocked, PATIENCE,
};
use crate::tests::devices_of_the_cfgs_kind;
use crate::tests::recorders::on_device::{deep, SEGMENTS};
use crate::tests::skips::skipped;
use crate::{
    AllocationId, AllocationInfo, Block, BlockMappings, Device, DeviceOptions, MakeCause,
    MemoryClass, Metrics,
};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Barrier, Mutex};
use std::thread;
use std::time::Instant;

const UNIT: u64 = MemoryClass::Shared.block_len();

/// A block of one whole unit of `class`.
fn whole(name: &str, device: &Device, class: MemoryClass) -> Block {
    (device.take_block(class, UNIT)).unwrap_or_else(|error| panic!("{name}: a {class:?}: {error}"))
}

/// The allocations made on the consumer's threads and the takes that waited for the block-maker
/// thread's unit, from `before` to now.
fn since(device: &Device, before: &Metrics) -> (u64, u64) {
    let now = device.counters().metrics();
    (
        now.consumer_allocations - before.consumer_allocations,
        now.take_unit_waits.count - before.take_unit_waits.count,
    )
}

/// Four whole units of each class taken straight after one another: the first lands in the unit
/// the class keeps, each later one begins as the block-maker thread was only just woken, and
/// lands in the unit it makes, wherever in a pass it is. None allocates on this thread, and each
/// block is the start of an allocation of its own.
#[test]
fn whole_units_taken_in_a_row_allocate_nothing_on_the_consumers_thread() {
    each_device(|name, _, device| {
        let core = device.core();
        let clock = stocked(core).clock;
        for class in [MemoryClass::Shared, MemoryClass::Private] {
            within("a wholly free unit of each class", || {
                core.pool.stocked(MemoryClass::Shared) && core.pool.stocked(MemoryClass::Private)
            });
            // The blocks of the round before are wholly free units again while the thread may still
            // make the one its last take set off: once a pass finds nothing to do it makes neither
            // class's as the takes begin.
            core.pool.await_pass();
            let before = device.counters().metrics();
            let blocks: Vec<Block> = (0..4).map(|_| whole(name, &device, class)).collect();
            let (allocated, waited) = since(&device, &before);
            let mut allocations: Vec<AllocationId> = blocks.iter().map(|b| b.allocation).collect();
            allocations.sort_unstable();
            allocations.dedup();
            println!(
                "unit_waits: {name}: {class:?}: 4 whole units in a row: {allocated} allocated on \
                 this thread, {waited} waited; the device's longest take so far {} ns",
                device.counters().metrics().takes.longest_nanos
            );
            assert_eq!(allocated, 0, "{name}: {class:?}: allocated on this thread");
            assert_eq!(allocations.len(), 4, "{name}: {class:?}: a unit a block");
            assert!(blocks.iter().all(|block| block.offset == 0), "{name}");
            for block in blocks {
                device.release_block(block).expect("a release");
            }
        }
        drop(clock);
    });
}

/// With a submit call inside the driver that the block-maker thread's last allocation met, its
/// next unit waits for that call; a take that needs the unit has it made at once, and lands in it
/// with the submit call still inside.
#[test]
fn the_unit_a_take_waits_for_waits_for_no_submit_call() {
    each_device(|name, _, device| {
        let core = device.core();
        let clock = stocked(core).clock;
        within("a wholly free unit", || {
            core.pool.stocked(MemoryClass::Shared)
        });
        let inside = core.submit_calls.enter();
        let first = whole(name, &device, MemoryClass::Shared);
        within("the next unit", || core.pool.stocked(MemoryClass::Shared));
        let second = whole(name, &device, MemoryClass::Shared);
        within("the block-maker thread to wait", || {
            core.submit_calls.waiting() == 1
        });
        let before = device.counters().metrics();
        let third = whole(name, &device, MemoryClass::Shared);
        assert_eq!(
            since(&device, &before),
            (0, 1),
            "{name}: (allocated on this thread, waited for the unit)"
        );
        drop(inside);
        for block in [first, second, third] {
            device.release_block(block).expect("a release");
        }
        drop(clock);
    });
}

/// A take that needs the next unit while the block-maker thread's pass has the pool's lock let go
/// of, past its look for such a take (held there by the test's gate, `GateAt::Window`), waits:
/// the thread makes another pass, which makes the unit, and the take allocates nothing itself.
#[test]
fn a_take_in_the_window_of_a_pass_waits_for_the_next_one() {
    each_device(|name, _, device| {
        let core = device.core();
        let clock = stocked(core).clock;
        within("a wholly free unit", || {
            core.pool.stocked(MemoryClass::Shared)
        });
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        core.pool.gate(GateAt::Window, (arrived, gate));
        core.pool.nudge();
        thread::scope(|scope| {
            (at_gate.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: a pass at the gate"));
            let first = whole(name, &device, MemoryClass::Shared);
            let before = device.counters().metrics();
            let second = scope.spawn(|| whole(name, &device, MemoryClass::Shared));
            within("the take to wait or go on", || {
                core.pool.takes_waiting() == 1 || second.is_finished()
            });
            drop(go);
            let second = second.join().expect("the take");
            assert_eq!(
                since(&device, &before),
                (0, 1),
                "{name}: (allocated on its own thread, waited for the unit)"
            );
            for block in [first, second] {
                device.release_block(block).expect("a release");
            }
        });
        drop(clock);
    });
}

/// A take finds no free range, and before it asks for the unit (held there by the test's gate,
/// `GateAt::Miss`) the block-maker thread makes one and sleeps again: the take lands in that
/// unit, waits for nothing and allocates nothing.
#[test]
fn a_take_lands_in_the_unit_made_since_it_found_no_range() {
    each_device(|name, _, device| {
        let core = device.core();
        for class in [MemoryClass::Shared, MemoryClass::Private] {
            let Stocked { clock, ahead } = stocked(core);
            let first = whole(name, &device, class);
            assert!(!core.pool.stocked(class), "{name}: {class:?}: one unit");
            let before = device.counters().metrics();
            let (arrived, at_gate) = mpsc::channel();
            let (go, gate) = mpsc::channel::<()>();
            core.pool.gate(GateAt::Miss, (arrived, gate));
            let second = thread::scope(|scope| {
                let second = scope.spawn(|| whole(name, &device, class));
                (at_gate.recv_timeout(PATIENCE))
                    .unwrap_or_else(|_| panic!("{name}: {class:?}: the take at the gate"));
                drop(ahead);
                within("the unit", || core.pool.stocked(class));
                // Answered by a pass that found nothing to do, the thread's last before it sleeps.
                core.pool.await_pass();
                drop(go);
                second.join().expect("the take")
            });
            assert_eq!(
                since(&device, &before),
                (0, 0),
                "{name}: {class:?}: (allocated on its own thread, waited for the unit)"
            );
            for block in [first, second] {
                device.release_block(block).expect("a release");
            }
            drop(clock);
        }
    });
}

/// While the block-maker thread is held before its first pass, a take that no free range fits
/// allocates on its own thread and waits for nothing: that thread makes no unit yet.
#[test]
fn a_take_before_the_block_maker_threads_first_pass_allocates_itself() {
    let instance = crate::tests::validation::instance(&[]);
    let devices = devices_of_the_cfgs_kind(&instance);
    assert!(!devices.is_empty(), "no device of this cfg's kind");
    for (name, physical) in &devices {
        let park = Arc::new(Barrier::new(2));
        let options = DeviceOptions {
            maker: MakerTest::Park(Arc::clone(&park)),
            ..DeviceOptions::default()
        };
        let device =
            Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
        park.wait();
        let release = Release::of(&park);
        // The class's first unit, made in the device's making, and then one more.
        let first = whole(name, &device, MemoryClass::Shared);
        let before = device.counters().metrics();
        let (taken, take) = mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(|| taken.send(whole(name, &device, MemoryClass::Shared)));
            let second = take.recv_timeout(PATIENCE);
            let counted = since(&device, &before);
            // The thread goes on before the check, so a take that waits ends the test in it.
            drop(release);
            assert_eq!(
                (second.is_ok(), counted),
                (true, (1, 0)),
                "{name}: (returned, (allocated on its own thread, waited for the unit))"
            );
        });
        drop(first);
    }
}

/// While the block-maker thread is inside a free, a take that no free range fits allocates on its
/// own thread and waits for nothing.
#[test]
fn a_take_beside_a_free_of_the_block_maker_thread_allocates_itself() {
    each_device(|name, _, device| {
        let core = device.core();
        let clock = stocked(core).clock;
        within("a wholly free unit", || {
            core.pool.stocked(MemoryClass::Shared)
        });
        let long = idle(name, &device, MemoryClass::Shared, 2 * UNIT);
        let frees = HeldFrees::new(&core.submit_calls);
        thread::scope(|scope| {
            let ask = scope.spawn(|| core.pool.free_idle_now(Instant::now() + PATIENCE));
            within("the block-maker thread held inside its free", || {
                core.submit_calls.freeing() && !holds(&device, MemoryClass::Shared, long)
            });
            let first = whole(name, &device, MemoryClass::Shared);
            let before = device.counters().metrics();
            let second = whole(name, &device, MemoryClass::Shared);
            let counted = since(&device, &before);
            drop(frees);
            assert!(ask.join().expect("the ask"), "{name}: the free's answer");
            assert_eq!(
                counted,
                (1, 0),
                "{name}: (allocated on this thread, waited for the unit)"
            );
            for block in [first, second] {
                device.release_block(block).expect("a release");
            }
        });
        drop(clock);
    });
}

/// Memory given back and a unit due meet the block-maker thread in one pass (held in the one before
/// by the test's gate, `GateAt::Window`): it makes the unit before its first free begins, so a take
/// that comes during the free lands in the unit, allocates nothing and waits for nothing.
#[test]
fn a_unit_that_is_due_is_made_before_memory_given_back_is_freed() {
    each_device(|name, _, device| {
        let core = device.core();
        let clock = stocked(core).clock;
        within("a wholly free unit", || {
            core.pool.stocked(MemoryClass::Shared)
        });
        let own = OwnBuffer::make(core, OwnKind::Staging, 4096).expect("a buffer");
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        core.pool.gate(GateAt::Window, (arrived, gate));
        core.pool.nudge();
        (at_gate.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: a pass at the gate"));
        let frees = HeldFrees::new(&core.submit_calls);
        // SAFETY: nothing used the buffer or its memory, and nothing will.
        unsafe { core.pool.give_back_loose(Loose::Buffer(own, None)) };
        let first = whole(name, &device, MemoryClass::Shared);
        drop(go);
        within("the block-maker thread held inside its free", || {
            core.submit_calls.freeing()
        });
        let made = core.pool.stocked(MemoryClass::Shared);
        let before = device.counters().metrics();
        let second = whole(name, &device, MemoryClass::Shared);
        let counted = since(&device, &before);
        drop(frees);
        assert_eq!(
            (made, counted),
            (true, (0, 0)),
            "{name}: (the unit made before the free, (allocated on this thread, waited for the \
             unit))"
        );
        for block in [first, second] {
            device.release_block(block).expect("a release");
        }
        drop(clock);
    });
}

/// While the block-maker thread's quiet pass is inside the driver with an idle recorder's command
/// buffers (held before them by the test's gate, `GateAt::Cut`), a take that no free range fits
/// allocates on its own thread, and returns before that cut does.
#[test]
fn a_take_beside_a_recorders_cut_allocates_itself() {
    each_device(|name, _, device| {
        let core = device.core();
        let clock = stocked(core).clock;
        let queue = device.new_command_queue(4).expect("a queue");
        // Its Shared block has the device keep the class's reserve through the quiet.
        let mut arena = Arena::new(&device);
        let buffer = arena.buffer();
        let deep = deep(&queue, &buffer, SEGMENTS);
        deep.commit().expect("a commit");
        finished(name, &deep);
        within("a wholly free unit", || {
            core.pool.stocked(MemoryClass::Shared)
        });
        // It comes back after its command buffer's wait returned.
        within("a recorder to cut", || core.recorders.over_bound());
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        core.pool.gate(GateAt::Cut, (arrived, gate));
        thread::scope(|scope| {
            let quiet = scope.spawn(|| clock.advance(QUIET_NANOS));
            (at_gate.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: the quiet pass at the gate"));
            // In the class's reserve.
            let first = whole(name, &device, MemoryClass::Shared);
            let before = device.counters().metrics();
            let second = scope.spawn(|| whole(name, &device, MemoryClass::Shared));
            within("the take to wait or go on", || {
                core.pool.takes_waiting() == 1 || second.is_finished()
            });
            let returned = second.is_finished();
            drop(go);
            let second = second.join().expect("the take");
            quiet.join().expect("the quiet pass");
            assert_eq!(
                (returned, since(&device, &before)),
                (true, (1, 0)),
                "{name}: (returned inside the cut, (allocated on its own thread, waited for the \
                 unit))"
            );
            for block in [first, second] {
                device.release_block(block).expect("a release");
            }
        });
        drop(clock);
    });
}

/// The consumer's hooks, which while `refuse` map no allocation of the block-maker thread's.
#[derive(Default)]
struct Refusing(AtomicBool);

impl BlockMappings for Refusing {
    fn map(&self, _: &AllocationInfo) -> bool {
        !(self.0.load(Relaxed) && crate::memory::on_block_maker())
    }

    fn unmap(&self, _: AllocationId) {}
}

/// Where the block-maker thread's unit is not made, as the consumer maps none of its
/// allocations, each take that no free range fits allocates on its own thread, whether it waited
/// for the unit or not.
#[test]
fn a_take_whose_unit_is_not_made_allocates_itself() {
    let hook = Arc::new(Refusing::default());
    let options = || DeviceOptions {
        block_mappings: Some(Arc::clone(&hook) as Arc<dyn BlockMappings>),
        ..DeviceOptions::default()
    };
    each_device_with(options, |name, _, device| {
        let core = device.core();
        let clock = stocked(core).clock;
        within("a wholly free unit", || {
            core.pool.stocked(MemoryClass::Shared)
        });
        hook.0.store(true, Relaxed);
        let first = whole(name, &device, MemoryClass::Shared);
        let before = device.counters().metrics();
        let blocks = [(); 3].map(|()| whole(name, &device, MemoryClass::Shared));
        let (allocated, waited) = since(&device, &before);
        hook.0.store(false, Relaxed);
        println!("unit_waits: {name}: units not made: {allocated} allocated, {waited} waited");
        assert_eq!(allocated, 3, "{name}: each take's own allocation");
        device.release_block(first).expect("a release");
        for block in blocks {
            device.release_block(block).expect("a release");
        }
        drop(clock);
    });
}

/// The consumer's hooks, which map every allocation and keep what they were told of it.
#[derive(Default)]
pub(crate) struct Told(Mutex<Vec<AllocationInfo>>);

impl Told {
    /// What `map` was told, in order.
    pub(crate) fn all(&self) -> Vec<AllocationInfo> {
        self.0.lock().expect("no hook panics").clone()
    }
}

impl BlockMappings for Told {
    fn map(&self, allocation: &AllocationInfo) -> bool {
        self.0.lock().expect("no hook panics").push(*allocation);
        true
    }

    fn unmap(&self, _: AllocationId) {}
}

/// The consumer's map is told what asked for each allocation, and how many allocations of its
/// storage mode, of how many bytes, the pool held as its make began: here, where nothing is freed,
/// those mapped before it. Each kind's first is the device's making's; the unit made for a take that
/// waits is that take's; the one that follows it is made ahead of need; and a take longer than a
/// unit makes its own.
#[test]
fn every_device_tells_the_map_what_asked_for_an_allocation_and_what_the_pool_held() {
    let told = Mutex::new(Arc::new(Told::default()));
    let options = || {
        let hook = Arc::new(Told::default());
        *told.lock().expect("no panic") = Arc::clone(&hook);
        DeviceOptions {
            block_mappings: Some(hook as Arc<dyn BlockMappings>),
            ..idle_clock_held()
        }
    };
    each_device_with(options, |name, _, device| {
        let hook = Arc::clone(&told.lock().expect("no panic"));
        let core = device.core();
        let clock = stocked(core).clock;
        core.pool.await_pass();
        let stores = core.pool.stores().count();
        let stock = hook.all();
        assert!(
            stock.len() >= stores
                && (stock[..stores].iter()).all(|made| made.make_cause == MakeCause::DeviceMade)
                && (stock[stores..].iter()).all(|made| made.make_cause != MakeCause::DeviceMade),
            "{name}: the first {stores} are the device's making's: {stock:?}"
        );
        // A take waits for the unit while the thread is past its look for such takes.
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        core.pool.gate(GateAt::Window, (arrived, gate));
        core.pool.nudge();
        let mut blocks = thread::scope(|scope| {
            (at_gate.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: a pass at the gate"));
            let first = whole(name, &device, MemoryClass::Shared);
            let second = scope.spawn(|| whole(name, &device, MemoryClass::Shared));
            within("the take to wait or go on", || {
                core.pool.takes_waiting() == 1 || second.is_finished()
            });
            drop(go);
            vec![first, second.join().expect("the take")]
        });
        within("the next unit", || core.pool.stocked(MemoryClass::Shared));
        blocks.push(
            (device.take_block(MemoryClass::Shared, UNIT + 1))
                .unwrap_or_else(|error| panic!("{name}: a long block: {error}")),
        );
        let all = hook.all();
        let causes: Vec<_> = (all[stock.len()..].iter())
            .map(|made| (made.class, made.make_cause))
            .collect();
        println!(
            "unit_waits: {name}: {} stocked, then {causes:?}",
            stock.len()
        );
        assert_eq!(
            causes,
            [MakeCause::Awaited, MakeCause::Ahead, MakeCause::Take]
                .map(|cause| (MemoryClass::Shared, cause)),
            "{name}: what asked for each allocation"
        );
        for class in [MemoryClass::Shared, MemoryClass::Private] {
            let mut before = (0, 0);
            for made in all.iter().filter(|made| made.class == class) {
                assert_eq!(
                    (made.held, made.held_len),
                    before,
                    "{name}: what the pool held of {class:?} at {made:?}"
                );
                before = (before.0 + 1, before.1 + made.len);
            }
        }
        for block in blocks {
            device.release_block(block).expect("a release");
        }
        drop(clock);
    });
}

/// The images a device's making asks the memory types of ([`image_types`]) are each offered one, and
/// where Private storage moved to the type the host can map, both that type and its first or
/// neither. Prints what the asking takes, the first time and the median of 21 more, which a device
/// whose memory types decide alone never does.
#[test]
fn a_moved_private_type_is_offered_to_each_image_the_first_one_is() {
    each_device(|name, _, device| {
        let (raw, core) = (device.raw(), device.core());
        // SAFETY: the device is live, its exports its own.
        let ask =
            || unsafe { image_types(raw.instance, raw.physical_device, raw.device, &core.exports) };
        let (own, before) = (core.memory_types.private, core.unmapped_private);
        let began = Instant::now();
        let kinds = ask();
        let first = began.elapsed();
        let mut times: Vec<_> = (0..21)
            .map(|_| {
                let began = Instant::now();
                ask();
                began.elapsed()
            })
            .collect();
        times.sort();
        println!(
            "unit_waits: {name}: images' types {kinds:x?} in {first:?}, then {:?}; {before} to {own}",
            times[10]
        );
        assert!(own == before || kinds.is_some(), "{name}: moved unasked");
        for bits in kinds.unwrap_or_default() {
            assert_ne!(bits, 0, "{name}: an image of no type");
            let offers = |index: u32| bits & 1 << index != 0;
            assert_eq!(offers(own), offers(before), "{name}: {bits:#b}");
        }
    });
}

/// A long Private block's take returns while the block-maker thread has its memory to have the
/// pages gathered (held there by the test's gate, `GateAt::Gathering`), on a device whose Private
/// memory the host can map. The block given back, a free of the idle memory on another thread waits
/// for that thread to let go of it, and ends once it did.
#[test]
fn a_long_block_goes_out_before_its_pages_are_gathered_and_is_not_freed_meanwhile() {
    each_device(|name, _, device| {
        let core = device.core();
        if !core.maps_private() {
            skipped(name, "Private memory the host cannot map");
            return;
        }
        let clock = stocked(core).clock;
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        core.pool.gate(GateAt::Gathering, (arrived, gate));
        let long = (device.take_block(MemoryClass::Private, 2 * UNIT))
            .unwrap_or_else(|error| panic!("{name}: a long block: {error}"));
        (at_gate.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: at the gate"));
        let id = long.allocation;
        device.release_block(long).expect("a release");
        within("the block to come back", || {
            (core.pool.allocations(MemoryClass::Private).iter())
                .any(|&(own, _, live, _)| own == id && live == 0)
        });
        let freed = || device.counters().metrics().allocations_freed;
        let before = freed();
        thread::scope(|scope| {
            let free = scope.spawn(|| memory::free_ahead_of_retry(core));
            within("the free to begin", || {
                !holds(&device, MemoryClass::Private, id)
            });
            thread::sleep(std::time::Duration::from_millis(50));
            assert!(!free.is_finished(), "{name}: freed under the read");
            drop(go);
            free.join().expect("the free");
        });
        assert!(freed() > before, "{name}: the long allocation freed");
        drop(clock);
    });
}

/// The memory of a long Private block freed while its byte waits in line, behind another block's
/// that the block-maker thread has to read (held there by the test's gate, `GateAt::Gathering`), is
/// freed with no wait, and its byte is never read: the thread reads the other's alone.
#[test]
fn a_long_block_freed_before_its_turn_is_never_read() {
    each_device(|name, _, device| {
        let core = device.core();
        if !core.maps_private() {
            skipped(name, "Private memory the host cannot map");
            return;
        }
        let clock = stocked(core).clock;
        let before = core.counters.gathers();
        let (arrived, at_gate) = mpsc::channel();
        let (go, gate) = mpsc::channel::<()>();
        core.pool.gate(GateAt::Gathering, (arrived, gate));
        let take = || {
            (device.take_block(MemoryClass::Private, 2 * UNIT))
                .unwrap_or_else(|error| panic!("{name}: a long block: {error}"))
        };
        let first = take();
        (at_gate.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: at the gate"));
        let second = take();
        let id = second.allocation;
        device.release_block(second).expect("a release");
        within("the block to come back", || {
            (core.pool.allocations(MemoryClass::Private).iter())
                .any(|&(own, _, live, _)| own == id && live == 0)
        });
        // The gate's sender is the scope's: a free that waits fails the test, and does not hang it.
        let go = thread::scope(move |scope| {
            let free = scope.spawn(move || memory::free_ahead_of_retry(core));
            within("the free, with no wait for the thread", || {
                free.is_finished()
            });
            go
        });
        assert!(!holds(&device, MemoryClass::Private, id), "{name}: freed");
        drop(go);
        within("the line to end", || !core.pool.gathers());
        let after = core.counters.gathers();
        let gathers = [0, 1].map(|at| after[at] - before[at]);
        assert_eq!(gathers, [2, 1], "{name}: two mapped, the first read");
        drop((first, clock));
    });
}

/// The block-maker thread reads the byte of a long Private block another thread made, which has a
/// driver gather its pages, and reads none while a `vkAllocateMemory` of any thread is inside the
/// driver. On a device whose Private memory the host cannot map the block, and every unit before it,
/// is in the first device-local type, with no byte of it mapped or read.
#[test]
fn a_long_block_is_read_once_and_not_while_a_make_runs() {
    each_device(|name, _, device| {
        let core = device.core();
        let clock = stocked(core).clock;
        let take = |what: &str| {
            let before = core.counters.gathers();
            let block = (device.take_block(MemoryClass::Private, 2 * UNIT))
                .unwrap_or_else(|error| panic!("{name}: a long block: {error}"));
            within(what, || !core.pool.gathers());
            let after = core.counters.gathers();
            (block, [0, 1].map(|at| after[at] - before[at]))
        };
        let maps = core.maps_private();
        let (own, before) = (core.memory_types.private, core.unmapped_private);
        println!("unit_waits: {name}: Private type {own}, before the gathers {before}: {maps}");
        if !maps {
            assert_eq!(own, before, "{name}: the memory type");
            let (block, _) = take("nothing handed on");
            assert_eq!(core.counters.gathers(), [0; 2], "{name}: mapped and read");
            drop((block, clock));
            return;
        }
        let make = core.counters.making();
        let (first, gathers) = take("the byte passed over");
        assert_eq!(gathers, [1, 0], "{name}: beside a make");
        drop(make);
        let (second, gathers) = take("the byte read");
        assert_eq!(gathers, [1, 1], "{name}: with no make beside it");
        drop((first, second, clock));
    });
}

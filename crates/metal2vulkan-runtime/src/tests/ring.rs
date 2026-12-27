//! The parameter ring, on every device of the cfg's kind: the block-maker thread makes the next
//! block once a take leaves fewer chunks free than a block holds, without the ring's lock, so a
//! give-back on another thread goes on meanwhile; a take that finds no chunk free while it makes
//! the block waits for it, or for a chunk given back, counted as a wait for the block-maker
//! thread; no block is made on a caller's thread; and chunks given back are taken again before
//! any further block. Where the block-maker thread makes none, a take that makes a block makes it
//! without the ring's lock, and takes that meet while it is made make one block between them. An
//! ask made once the ring has the block-maker thread's answer to the last, before the thread is
//! done with it, is answered too. Every wait of these tests is bounded: a lost step fails with
//! its message. A burst's blocks go once the ring is idle, back to its first and the one ahead
//! of it, and a ring in steady use makes and frees no block. A block the ring's own memory type has
//! no room for lies in the Shared type, behind the others, and goes back. And with no device: a
//! block whose device address Vulkan places off the ring's alignment starts every chunk on it.

use crate::ring::{chunk_starts, BLOCK, CHUNK, SPARE};

/// A block whose device address is a multiple of `placed` alone (Vulkan places a buffer's address
/// at a multiple of its memory requirements' alignment and of its usages' offset alignments,
/// which may be 4): every chunk starts at a multiple of the ring's alignment in the device address
/// space, at a multiple of `placed` in the block's buffer (so of the device's
/// `minStorageBufferOffsetAlignment`, which `placed` holds), and lies whole in the block; a block
/// at a multiple of the alignment holds [`SPARE`] chunks from its first byte, and any other one
/// fewer.
#[test]
fn a_block_placed_off_the_ring_s_alignment_starts_every_chunk_on_it() {
    let base = 1u64 << 32;
    for align in [16u64, 64, 256] {
        for placed in [1u64, 2, 4, 8, 16, 64, 256] {
            let address = base + placed;
            let (skew, chunks) = chunk_starts(address, align);
            let at = format!("align {align}, a block at {address:#x}");
            for index in 0..chunks {
                let offset = skew + index * CHUNK;
                assert_eq!(
                    (address + offset) % align,
                    0,
                    "{at}: chunk {index}'s address"
                );
                assert_eq!(
                    offset % placed.min(align),
                    0,
                    "{at}: chunk {index}'s offset"
                );
            }
            assert!(skew + chunks * CHUNK <= BLOCK, "{at}: past the block");
            let whole = SPARE as u64;
            let expected = match address % align {
                0 => (0, whole),
                _ => (skew, whole - 1),
            };
            assert_eq!((skew, chunks), expected, "{at}");
        }
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::{lock, Core};
    use crate::memory::MakerTest;
    use crate::memory::{IDLE_AGE_NANOS, IDLE_EVENTS, QUIET_NANOS};
    use crate::own_buffer::OwnKind;
    use crate::ring::{Writes, CHUNK, SPARE, SPILLED_NANOS};
    use crate::tests::command::on_device::{
        each_device, each_device_with, pass_events, stocked, within, Release, PATIENCE,
    };
    use crate::tests::skips::skipped;
    use crate::{DeviceOptions, MemoryClass};
    use std::sync::atomic::Ordering;
    use std::sync::{mpsc, Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    /// How long a take that waits is given before the test looks.
    const HOLD: Duration = Duration::from_millis(250);

    /// `chunks` chunks taken: each write of a chunk's bytes takes one of its own.
    fn taken(core: &Core, chunks: usize) -> Writes {
        let bytes = vec![7u8; CHUNK as usize];
        let mut writes = Writes::default();
        for _ in 0..chunks {
            writes.write(core, &bytes).expect("a ring write");
        }
        writes
    }

    /// One chunk taken on a thread of its own.
    fn take_one(core: &Arc<Core>) -> thread::JoinHandle<Writes> {
        let core = Arc::clone(core);
        thread::spawn(move || taken(&core, 1))
    }

    /// What `thread` returned, once it has within the tests' patience.
    fn joined(what: &str, thread: thread::JoinHandle<Writes>) -> Writes {
        within(what, || thread.is_finished());
        thread.join().unwrap_or_else(|_| panic!("{what} panicked"))
    }

    /// The test's first meeting with the thread parked at `park`, which comes within the tests'
    /// patience, and the release of that thread. The meeting waits on a thread of its own, so a
    /// thread that never parks fails the test rather than hanging it.
    fn met(what: &str, park: &Arc<Barrier>) -> Release {
        let (done, meeting) = mpsc::channel();
        let at = Arc::clone(park);
        thread::spawn(move || {
            at.wait();
            let _ = done.send(());
        });
        let meeting = meeting.recv_timeout(PATIENCE);
        meeting.unwrap_or_else(|_| panic!("timed out waiting for {what}"));
        Release::of(park)
    }

    /// The ring's blocks and free chunks, its lock free.
    fn chunks(core: &Core) -> (usize, usize) {
        core.ring.chunks().expect("the ring's lock is free")
    }

    /// The ring's blocks and free chunks once the block-maker thread has answered every ask. Where
    /// it makes none, its answer to a take's ask (`Ring::unasked`) takes the ring's lock on its own
    /// thread, at whatever time the host's scheduler runs it, so a read before that answer may
    /// find the lock held.
    fn settled(core: &Core) -> (usize, usize) {
        core.pool.await_internals();
        chunks(core)
    }

    /// The options of a device whose block-maker thread makes no internal.
    fn making_none() -> DeviceOptions {
        DeviceOptions {
            maker: MakerTest::Fail,
            ..DeviceOptions::default()
        }
    }

    #[test]
    fn the_block_maker_thread_makes_the_ring_s_next_block_ahead_of_the_takes() {
        each_device(|name, _, device| {
            let core = device.core();
            let ring = &core.ring;
            let counters = device.counters();
            // The idle clock held: no block goes idle past the idle age, and the device is never
            // quiet, however late this thread runs.
            let clock = core.pool.hold_idle_clock();
            assert_eq!(
                chunks(core),
                (1, SPARE),
                "{name}: the first block, every chunk free"
            );
            // The take that leaves fewer than a block's chunks free asks for the next block; the
            // block-maker thread is parked where it makes it.
            let park = Arc::new(Barrier::new(2));
            *lock(&ring.park) = Some(Arc::clone(&park));
            let first = taken(core, 1);
            let mut release = met("the block-maker thread's make", &park);
            *lock(&ring.park) = None;
            assert_eq!(
                ring.chunks(),
                Some((1, SPARE - 1)),
                "{name}: the ring's lock is held while a block is made"
            );
            // Every free chunk taken, one of them apart to give back while the block is made.
            let held = taken(core, SPARE - 2);
            let spare = taken(core, 1);
            assert_eq!(chunks(core), (1, 0), "{name}: every chunk taken");
            let waits = counters.metrics().maker_waits;
            let waiter = take_one(core);
            thread::sleep(HOLD);
            assert!(
                !waiter.is_finished(),
                "{name}: a take with no chunk free went on while the block is made"
            );
            // A give-back on this thread goes on while the block is made, and serves the take.
            spare.give_back(core);
            let waited = joined("the take served by the give-back", waiter);
            assert_eq!(
                counters.metrics().maker_waits,
                waits + 1,
                "{name}: the take's wait for the block-maker thread"
            );
            release.now();
            core.pool.await_internals();
            assert_eq!(chunks(core), (2, SPARE), "{name}: the block made");
            for writes in [first, held, waited] {
                writes.give_back(core);
            }
            // Chunks given back are taken again before any further block: takes that leave a
            // block's chunks free ask for none; the next take asks for one.
            let (blocks, free) = chunks(core);
            let again = taken(core, free - SPARE);
            core.pool.await_internals();
            assert_eq!(chunks(core), (blocks, SPARE), "{name}: no block asked");
            let past = taken(core, 1);
            core.pool.await_internals();
            assert_eq!(chunks(core).0, blocks + 1, "{name}: one block past");
            again.give_back(core);
            past.give_back(core);
            let site = counters.metrics().ring_block_allocations;
            assert_eq!(site.count, 0, "{name}: a block made on a caller's thread");
            drop(clock);
        });
    }

    #[test]
    fn where_the_block_maker_thread_makes_none_a_take_makes_the_block_off_the_lock() {
        each_device_with(making_none, |name, _, device| {
            let core = device.core();
            let ring = &core.ring;
            // The idle clock held: the block past does not go idle past the idle age before its
            // chunks are taken again, and the device is never quiet, however late this thread
            // runs.
            let clock = core.pool.hold_idle_clock();
            if settled(core).1 == 0 {
                taken(core, 1).give_back(core);
            }
            // Every free chunk taken, one of them apart to give back while a block is made.
            let (before, free) = settled(core);
            let held = taken(core, free - 1);
            let spare = taken(core, 1);
            assert_eq!(settled(core), (before, 0), "{name}: every chunk taken");
            let park = Arc::new(Barrier::new(2));
            *lock(&ring.park) = Some(Arc::clone(&park));
            let maker = take_one(core);
            // The take is parked where it makes the block.
            let mut release = met("the take that makes the block", &park);
            *lock(&ring.park) = None;
            assert_eq!(
                ring.chunks(),
                Some((before, 0)),
                "{name}: the ring's lock is held while a block is made"
            );
            let waiter = take_one(core);
            // A give-back on this thread goes on while the block is made.
            spare.give_back(core);
            release.now();
            let made = joined("the take that made the block", maker);
            let waited = joined("the take that met it", waiter);
            assert_eq!(
                settled(core).0,
                before + 1,
                "{name}: takes that met made one block between them"
            );
            for writes in [made, waited, held] {
                writes.give_back(core);
            }
            // A fill past the ring's chunks makes one block; chunks given back are taken again.
            let (blocks, free) = settled(core);
            let past = [
                taken(core, free),
                joined("a take past the ring's chunks", take_one(core)),
            ];
            assert_eq!(settled(core).0, blocks + 1, "{name}: one block past");
            for writes in past {
                writes.give_back(core);
            }
            let again = taken(core, settled(core).1);
            assert_eq!(
                settled(core),
                (blocks + 1, 0),
                "{name}: chunks given back are taken before a block is made"
            );
            drop(clock);
            again.give_back(core);
            let site = device.counters().metrics().ring_block_allocations;
            assert_eq!(
                site.count,
                (blocks + 1) as u64,
                "{name}: each block made on a caller's thread"
            );
        });
    }

    #[test]
    fn an_ask_made_once_the_ring_has_the_block_maker_thread_s_answer_is_answered() {
        each_device_with(making_none, |name, _, device| {
            let core = device.core();
            let ring = &core.ring;
            // The device is never quiet, however late this thread runs.
            let clock = core.pool.hold_idle_clock();
            if settled(core).1 == 0 {
                taken(core, 1).give_back(core);
            }
            let blocks = settled(core).0;
            assert!(!ring.asked(), "{name}: no ask waits");
            // The take that leaves fewer than a block's chunks free asks; the block-maker
            // thread's answer, that it makes none, is parked once the ring has it.
            let park = Arc::new(Barrier::new(2));
            *lock(&ring.park) = Some(Arc::clone(&park));
            let first = taken(core, 1);
            let mut release = met("the block-maker thread's answer", &park);
            *lock(&ring.park) = None;
            // The ring has the answer: the next take asks again, before the thread is done.
            let second = taken(core, 1);
            assert!(ring.asked(), "{name}: the second take asked");
            release.now();
            let free = settled(core).1;
            assert!(
                !ring.asked(),
                "{name}: the ask made while the block-maker thread answered the last went \
                 unanswered: a take that finds no chunk free waits for it with nothing coming"
            );
            // A take past the ring's chunks makes the block, on its own thread.
            let rest = taken(core, free);
            let past = joined("a take past the ring's chunks", take_one(core));
            assert_eq!(settled(core).0, blocks + 1, "{name}: one block past");
            for writes in [first, second, rest, past] {
                writes.give_back(core);
            }
            drop(clock);
        });
    }

    /// A burst's blocks go once passed over. With the nil buffer kept in the first block, a
    /// burst of four blocks' chunks taken at once makes blocks past them; given back, the blocks
    /// past the first, every chunk free, stay past the idle age while fewer than the idle events
    /// came, and once both have passed the block-maker thread frees them while the ring keeps
    /// more than a block's chunks free without them: back to the first block, which keeps the nil
    /// buffer, and the one ahead of it, which stay past both again. The blocks gauge falls with
    /// them, and the next take makes no block. Once the device is quiet, the one ahead goes too.
    /// The ring blocks gauge reads the ring's blocks at each step.
    #[test]
    fn the_ring_frees_a_burst_s_blocks_past_the_first_once_passed_over() {
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            // A device quiet before the hold gave back a unit of the pool, which the block-maker
            // thread makes again at whatever time it runs: the blocks gauge would count it.
            let held = stocked(core);
            let nil = core.ring.nil(core).expect("the nil buffer");
            let burst = taken(core, 4 * SPARE);
            let (peak, _) = settled(core);
            assert!(peak > 4, "{name}: the burst made {peak} blocks");
            let ring_blocks = || counters.gauges().ring_blocks;
            assert_eq!(ring_blocks(), peak as u64, "{name}: the ring blocks gauge");
            let gauge = counters.gauges().blocks;
            burst.give_back(core);
            held.clock.advance(2 * IDLE_AGE_NANOS);
            assert_eq!(
                settled(core).0,
                peak,
                "{name}: the blocks past the idle age with fewer than the idle events"
            );
            pass_events(&device, IDLE_EVENTS);
            within("the ring back to its first block and the one ahead", || {
                core.ring.chunks().is_some_and(|(blocks, _)| blocks == 2)
            });
            // Both again: no block more goes.
            held.clock.advance(2 * IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            core.pool.await_pass();
            assert_eq!(
                chunks(core),
                (2, 2 * SPARE - 1),
                "{name}: the first block, the nil buffer kept, and the one ahead"
            );
            assert_eq!(
                counters.gauges().blocks,
                gauge - (peak as u64 - 2),
                "{name}: the blocks gauge"
            );
            assert_eq!(
                ring_blocks(),
                2,
                "{name}: the ring blocks gauge once passed over"
            );
            assert_eq!(
                core.ring.nil(core).ok(),
                Some(nil),
                "{name}: the nil buffer"
            );
            let made = counters.metrics().blocks_made;
            let next = taken(core, 1);
            assert_eq!(settled(core).0, 2, "{name}: the next take's blocks");
            assert_eq!(counters.metrics().blocks_made, made, "{name}: a block made");
            next.give_back(core);
            // Quiet: the one ahead goes, the first stays.
            held.clock.advance(QUIET_NANOS);
            assert_eq!(
                (settled(core).0, core.ring.nil(core).ok()),
                (1, Some(nil)),
                "{name}: the ring's blocks once the device is quiet"
            );
            core.pool.await_pass();
            assert_eq!(ring_blocks(), 1, "{name}: the ring blocks gauge once quiet");
            drop(held);
            println!(
                "ring idle free: {name}: {peak} blocks after the burst, 2 once passed over, 1 once \
                 quiet; the next take made none"
            );
        });
    }

    /// The ring's memory type is out of device memory as its first two blocks are made: a take is
    /// served all the same, from the Shared type, and counted. Once that type has room, the next
    /// block lies in it, ahead of the two, so the takes after take its chunks. A block that
    /// spilled and lies idle goes, though a ring's own block would stay as the one ahead, but not
    /// before its ten seconds: the ring is not left in the slower memory by one full moment. A
    /// device whose ring's type is its Shared type has no other: the write fails, as it does where
    /// the Shared type fails too.
    #[test]
    fn a_ring_block_with_no_room_in_its_type_lies_in_shared_memory_for_a_while() {
        each_device_with(making_none, |name, _, device| {
            let core = device.core();
            let ring = &core.ring;
            let fails = &core.stands.fail_own[OwnKind::RingBlock.place()];
            let spills = || device.counters().metrics().ring_spills;
            let stocked = stocked(core);
            let full = |left: u32| fails.store(left, Ordering::Relaxed);
            let bytes = [7u8; 16];
            full(2);
            assert!(
                Writes::default().write(core, &bytes).is_err(),
                "{name}: a write with no room in either type"
            );
            let other = core.memory_types.ring != core.memory_type(MemoryClass::Shared);
            full(if other { 1 } else { 2 });
            let mut first = Writes::default();
            let served = first.write(core, &bytes).is_ok();
            full(0);
            assert_eq!(served, other, "{name}: a write with room in Shared");
            if !other {
                skipped(name, "the ring's own type is its Shared type");
                return;
            }
            assert_eq!((ring.spilled(), spills()), (vec![true], 1), "{name}");
            let burst = taken(core, SPARE - 1);
            full(1);
            let second = taken(core, 1);
            full(0);
            assert_eq!((ring.spilled(), spills()), (vec![true; 2], 2), "{name}");
            // Room again: the block past the two lies in the ring's own type.
            let rest = taken(core, SPARE - 1);
            let past = taken(core, 1);
            let order = vec![false, true, true];
            assert_eq!((ring.spilled(), spills()), (order.clone(), 2), "{name}");
            for writes in [first, burst, second, rest, past] {
                writes.give_back(core);
            }
            // The device in use, half a second of its clock at a time.
            let pass = |nanos: u64| {
                for _ in 0..nanos.div_ceil(QUIET_NANOS / 2) {
                    stocked.clock.advance(QUIET_NANOS / 2);
                    pass_events(&device, IDLE_EVENTS);
                }
                core.pool.await_pass();
            };
            pass(SPILLED_NANOS - QUIET_NANOS);
            assert_eq!(ring.spilled(), order, "{name}: before their ten seconds");
            pass(2 * QUIET_NANOS);
            within("the blocks that spilled gone", || ring.spilled() == [false]);
        });
    }

    /// A ring taken again at a slow device's pace keeps its blocks: a burst of three blocks'
    /// chunks, taken and given back every 300 ms of the idle clock, past the idle age each time
    /// with a few events between, makes its blocks once and frees none over ten frames. A rule of
    /// the idle age alone frees the blocks past the first two each frame, and the next frame's
    /// burst makes them again.
    #[test]
    fn the_ring_taken_again_each_slow_frame_frees_and_makes_no_block() {
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            core.pool.await_internals();
            let clock = core.pool.hold_idle_clock();
            taken(core, 3 * SPARE).give_back(core);
            let (blocks, _) = settled(core);
            let made = counters.metrics().blocks_made;
            for frame in 0..10 {
                clock.advance(300_000_000);
                pass_events(&device, 8);
                let burst = taken(core, 3 * SPARE);
                assert_eq!(
                    settled(core).0,
                    blocks,
                    "{name}: the blocks at frame {frame}"
                );
                burst.give_back(core);
            }
            assert_eq!(
                counters.metrics().blocks_made,
                made,
                "{name}: blocks made over ten slow frames"
            );
            drop(clock);
        });
    }

    /// A take that finds no chunk free while the block-maker thread has not taken up the ring's
    /// ask, the thread held inside a free (`SubmitCalls::hold_frees`), claims the ask
    /// (`Pool::claim`) and makes the block on its own thread. With the idle clock held, a Shared
    /// allocation of two units is given back and freed at the test's ask (`Pool::free_idle_now`),
    /// its free held; the ring's free chunks are taken, the take that leaves fewer than a block's
    /// asking for the next block, and then one more: it returns within the tests' patience, its
    /// block counted at the ring's site on a caller's thread
    /// (`Metrics::ring_block_allocations`), with no wait for the block-maker thread
    /// (`Metrics::maker_waits`). Without the claim it waits until the free is let go.
    #[test]
    fn a_ring_take_makes_the_block_the_block_maker_thread_has_not_taken_up() {
        use crate::tests::allocation_retries::{holds, idle, HeldFrees};
        use crate::MemoryClass;
        use std::time::Instant;
        each_device(|name, _, device| {
            let core = device.core();
            let pool = &core.pool;
            let counters = device.counters();
            let clock = stocked(core).clock;
            let unit = MemoryClass::Shared.block_len();
            let allocation = idle(name, &device, MemoryClass::Shared, 2 * unit);
            let (_, free) = chunks(core);
            let before = counters.metrics();
            let frees = HeldFrees::new(&core.submit_calls);
            thread::scope(|scope| {
                let ask = scope.spawn(|| pool.free_idle_now(Instant::now() + PATIENCE));
                within("the block-maker thread held inside its free", || {
                    core.submit_calls.freeing() && !holds(&device, MemoryClass::Shared, allocation)
                });
                let all = taken(core, free);
                assert!(
                    core.ring.asked(),
                    "{name}: the ring's next block asked of the block-maker thread"
                );
                let last = joined("the take past every free chunk", take_one(core));
                let after = counters.metrics();
                drop(frees);
                assert!(ask.join().expect("the ask"), "{name}: the free's answer");
                let made = after.ring_block_allocations.count - before.ring_block_allocations.count;
                let waits = after.maker_waits - before.maker_waits;
                println!(
                    "ring claim: {name}: {free} chunks free, then one more: {made} block(s) made \
                     on the take's thread, {waits} wait(s) for the block-maker thread"
                );
                assert_eq!(
                    (made, waits),
                    (1, 0),
                    "{name}: (blocks made on a caller's thread, waits for the block-maker thread)"
                );
                all.give_back(core);
                last.give_back(core);
            });
            drop(clock);
        });
    }
}

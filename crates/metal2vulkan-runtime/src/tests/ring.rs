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
//! of it, and a ring in steady use makes and frees no block. And with no device: a block whose device address Vulkan
//! places off the ring's alignment starts every chunk on it.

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
    use crate::memory::IDLE_AGE_NANOS;
    use crate::ring::{Writes, CHUNK, SPARE};
    use crate::tests::command::on_device::{
        each_device, each_device_with, within, Release, PATIENCE,
    };
    use crate::tests::labels::Label;
    use crate::DeviceOptions;
    use std::sync::{mpsc, Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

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
        each_device(Label::RingAhead, |name, _, device| {
            let core = device.core();
            let ring = &core.ring;
            let counters = device.counters();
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
        });
    }

    #[test]
    fn where_the_block_maker_thread_makes_none_a_take_makes_the_block_off_the_lock() {
        each_device_with(Label::RingOffTheLock, making_none, |name, _, device| {
            let core = device.core();
            let ring = &core.ring;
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
            // The idle clock held until the chunks are taken again: the block past does not reach
            // the idle age before, however late this thread runs.
            let clock = core.pool.hold_idle_clock();
            for writes in past {
                writes.give_back(core);
            }
            // The red arm (temporary): this thread late past the idle age.
            thread::sleep(Duration::from_nanos(2 * IDLE_AGE_NANOS));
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
        each_device_with(Label::RingAskInAnswer, making_none, |name, _, device| {
            let core = device.core();
            let ring = &core.ring;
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
        });
    }

    /// A burst's blocks go once the ring is idle. With the nil buffer kept in the first block, a
    /// burst of four blocks' chunks taken at once makes blocks past them; given back, the blocks
    /// past the first, every chunk free, are freed by the block-maker thread at the idle age while
    /// the ring keeps more than a block's chunks free without them: back to the first block, which
    /// keeps the nil buffer, and the one ahead of it. The blocks gauge falls with them, and the
    /// next take makes no block.
    #[test]
    fn the_ring_frees_a_burst_s_blocks_past_the_first_once_idle() {
        each_device(Label::RingIdleFree, |name, _, device| {
            let core = device.core();
            let counters = device.counters();
            core.pool.await_internals();
            let nil = core.ring.nil(core).expect("the nil buffer");
            let burst = taken(core, 4 * SPARE);
            let (peak, _) = settled(core);
            assert!(peak > 4, "{name}: the burst made {peak} blocks");
            let gauge = counters.gauges().blocks;
            burst.give_back(core);
            within("the ring back to its first block and the one ahead", || {
                core.ring.chunks().is_some_and(|(blocks, _)| blocks == 2)
            });
            // Another idle age: no block more goes.
            thread::sleep(Duration::from_nanos(2 * IDLE_AGE_NANOS));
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
                core.ring.nil(core).ok(),
                Some(nil),
                "{name}: the nil buffer"
            );
            let made = counters.metrics().blocks_made;
            let next = taken(core, 1);
            assert_eq!(settled(core).0, 2, "{name}: the next take's blocks");
            assert_eq!(counters.metrics().blocks_made, made, "{name}: a block made");
            next.give_back(core);
            println!(
                "ring idle free: {name}: {peak} blocks after the burst, 2 once idle; the next \
                 take made none"
            );
        });
    }

    /// A ring in steady use keeps its blocks. Settled at two blocks, the ring serves frames of
    /// three chunks taken and given back for six idle ages: the second block's chunks stay free
    /// all along, but the ring at its fewest keeps no more than a block's chunks free without it,
    /// so it is not freed, and no block is made again.
    #[test]
    fn the_ring_in_steady_use_frees_and_makes_no_block() {
        each_device(Label::RingSteady, |name, _, device| {
            let core = device.core();
            let counters = device.counters();
            core.pool.await_internals();
            taken(core, 1).give_back(core);
            let (blocks, _) = settled(core);
            assert_eq!(
                blocks, 2,
                "{name}: the second block, asked by the first take"
            );
            let made = counters.metrics().blocks_made;
            let end = Instant::now() + Duration::from_nanos(6 * IDLE_AGE_NANOS);
            let mut frames = 0;
            while Instant::now() < end {
                let frame = taken(core, 3);
                thread::sleep(Duration::from_millis(2));
                frame.give_back(core);
                thread::sleep(Duration::from_millis(2));
                frames += 1;
            }
            assert_eq!(
                settled(core).0,
                blocks,
                "{name}: the blocks after {frames} frames"
            );
            assert_eq!(
                counters.metrics().blocks_made,
                made,
                "{name}: blocks made over {frames} frames"
            );
        });
    }
}

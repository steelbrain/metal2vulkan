//! The idle rule (`crate::memory::idle_due`) and the quiet device (`crate::memory::QUIET_NANOS`),
//! on every device of the cfg's kind, on the idle clock the tests hold and move on
//! (`Pool::hold_idle_clock`): a long allocation taken again at a slow device's pace, with nothing
//! in flight and with work in flight, is made once and never freed; distinct long lengths in
//! rotation keep their allocations; lengths stepped through, once each or back and forth, stay
//! within the long bound; more than the idle events within the idle age free nothing; the
//! event that completes the idle events frees what was passed over, and wakes the block-maker
//! thread to do it; and a device that holds no block, quiet for the quiet time, gives back
//! everything idle, each class's reserve and the staging region included, then makes the reserves
//! again at its next event; and the quiet time runs from the device's last event, however late the
//! block-maker thread first looks at it, a read through the staging region, which wakes no one,
//! among them. While the device holds a block of the pool, each class keeps its reserve through a
//! quiet second, one unit and no more, so the take that ends the quiet, of a class that held no
//! block too, makes nothing on its thread, and gives it back once the device holds none; and the
//! first staging region stays with them, so the copy that ends the quiet makes no region. A program
//! that gives units back and takes as many again, past the idle rule each time, has no unit made
//! that no take lands in, and one that takes more makes the next unit itself.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::memory::{GateAt, ALLOCATION_LEN, IDLE_AGE_NANOS, IDLE_EVENTS, QUIET_NANOS};
    use crate::tests::command::on_device::{
        each_device, each_device_with, finished, idle_clock_held, pass_events, shared_event,
        stocked, within, Stocked, PATIENCE,
    };
    use crate::tests::draw::on_device::put;
    use crate::{
        Block, BlockId, Device, Gauges, MemoryClass, Metrics, PixelFormat, Region, StorageMode,
        Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::thread;

    const MIB: u64 = 1 << 20;

    /// A long length: past the 16 MiB unit, so a take of it makes an allocation of its own
    /// length, which serves only takes of that length.
    const LONG: u64 = 18 * MIB + 192 * 1024;

    /// A slow device's frame on the idle clock: 300 ms, past the idle age.
    const FRAME: u64 = 300_000_000;

    /// Takes a Private block of `len` bytes and gives it back, once the pool holds it given back.
    fn take_and_give_back(name: &str, device: &Device, len: u64) {
        let block = (device.take_block(MemoryClass::Private, len))
            .unwrap_or_else(|error| panic!("{name}: a Private block of {len} bytes: {error}"));
        let id = block.id;
        device.release_block(block).expect("a release");
        within("the block given back", || device.core().pool.holds(id));
    }

    /// The lengths of the pool's idle long Private allocations, in the order they were made.
    fn idle_long(device: &Device) -> Vec<u64> {
        let allocations = device.core().pool.allocations(MemoryClass::Private);
        let long = allocations
            .into_iter()
            .filter(|&(_, len, live, _)| live == 0 && len > ALLOCATION_LEN);
        long.map(|(_, len, ..)| len).collect()
    }

    /// The pool's long Private allocations made, and its idle allocations freed, from `before`
    /// to `after`.
    fn made_and_freed(before: &Metrics, after: &Metrics) -> (u64, u64) {
        let long = |metrics: &Metrics| {
            (metrics.private_makes_by_len[1..].iter())
                .map(|bucket| bucket.count)
                .sum::<u64>()
        };
        (
            long(after) - long(before),
            after.allocations_freed - before.allocations_freed,
        )
    }

    /// The idle allocations freed by why, from `before` to `after`, for a failed count's message.
    fn causes(before: &Metrics, after: &Metrics) -> String {
        let (was, is) = (before.idle_frees_by_cause, after.idle_frees_by_cause);
        format!("the idle frees by cause: {was:?} before, {is:?} after")
    }

    /// A long length taken again at a slow device's pace keeps its allocation: a Private block of
    /// [`LONG`] bytes given back and taken again every [`FRAME`] of the idle clock, ten times, the
    /// idle age passed each time but one event a frame, makes its long allocation once and frees
    /// nothing, with nothing in flight. A rule of the idle age alone frees it each frame, and the
    /// next take makes it again.
    #[test]
    fn every_device_keeps_a_long_allocation_taken_again_each_slow_frame() {
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            let clock = core.pool.hold_idle_clock();
            let before = counters.metrics();
            for _ in 0..10 {
                take_and_give_back(name, &device, LONG);
                clock.advance(FRAME);
            }
            let after = counters.metrics();
            assert_eq!(
                (
                    made_and_freed(&before, &after),
                    after.take_makes.count - before.take_makes.count
                ),
                ((1, 0), 1),
                "{name}: long makes and frees, and takes that made, over ten slow frames; {}",
                causes(&before, &after)
            );
            drop(clock);
            println!("idle: {name}: a long length taken again each 300 ms frame, made once");
        });
    }

    /// The same with a command buffer in flight throughout, held at an event's wait, and 2 s of
    /// the idle clock a frame: with work in flight the device is never quiet, and at one event a
    /// frame the long allocation is never passed over, so it is made once and never freed.
    #[test]
    fn every_device_keeps_a_long_allocation_taken_again_each_2_s_with_work_in_flight() {
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            let queue = device.new_command_queue(1).expect("a queue");
            let event = shared_event(&device);
            let held = queue.command_buffer().expect("a command buffer");
            (held.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            held.commit().expect("a commit");
            let clock = core.pool.hold_idle_clock();
            let before = counters.metrics();
            for _ in 0..3 {
                take_and_give_back(name, &device, LONG);
                clock.advance(2_000_000_000);
            }
            let after = counters.metrics();
            let quiet = core.pool.is_quiet();
            event.set_signaled_value(1);
            finished(name, &held);
            assert!(!quiet, "{name}: quiet with a command buffer in flight");
            assert_eq!(
                made_and_freed(&before, &after),
                (1, 0),
                "{name}: long makes and frees over three frames of 2 s with work in flight; {}",
                causes(&before, &after)
            );
            drop(clock);
        });
    }

    /// Distinct long lengths in rotation keep their allocations: eight Private lengths past the
    /// unit, each given back and taken again every eighth slow frame, so each is idle for eight
    /// frames of [`FRAME`] but taken again within the idle events, make eight long allocations
    /// and free none over five rotations. A rule of the idle age alone frees each before its
    /// turn comes again.
    #[test]
    fn every_device_keeps_eight_long_lengths_taken_again_in_rotation() {
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            let clock = core.pool.hold_idle_clock();
            let before = counters.metrics();
            for _ in 0..5 {
                for k in 0..8 {
                    take_and_give_back(name, &device, LONG + k * MIB);
                    clock.advance(FRAME);
                }
            }
            let after = counters.metrics();
            assert_eq!(
                made_and_freed(&before, &after),
                (8, 0),
                "{name}: long makes and frees over five rotations of eight lengths; {}",
                causes(&before, &after)
            );
            drop(clock);
        });
    }

    /// Idle long allocations of a class hold at most the long bound (`IDLE_LONG_BYTES`): with the
    /// idle clock held and no commit, so nothing is due by the idle age or the events, twenty
    /// Private blocks of lengths from 17 MiB up by 1% each, about 374 MiB in all, each an
    /// allocation of its own length, are taken and given back in turn. After each give-back's
    /// pass the class's idle long bytes are at most the bound; every free is counted over the
    /// bound; the lengths kept are the newest, so the frees took the oldest first; and the
    /// newest is never freed. Without the bound nothing is freed. None of the lengths' makes counts
    /// as memory made again (`Metrics::private_remade_after_frees`), though each comes right after a
    /// free of its class; a make of a length just freed does.
    #[test]
    fn every_device_holds_idle_long_allocations_of_stepping_lengths_under_their_bound() {
        use crate::memory::IDLE_LONG_BYTES;
        each_device_with(idle_clock_held, |name, _, device| {
            let core = device.core();
            let pool = &core.pool;
            let counters = device.counters();
            let clock = pool.hold_idle_clock();
            let before = counters.metrics();
            let idle_long = || idle_long(&device);
            let (mut lens, mut most) = (Vec::new(), 0);
            let mut len = 17 * MIB;
            for _ in 0..20 {
                take_and_give_back(name, &device, len);
                pool.await_pass();
                most = most.max(idle_long().iter().sum::<u64>());
                lens.push(len);
                len = (len + len / 100).next_multiple_of(64 << 10);
            }
            let after = counters.metrics();
            let mut kept = idle_long();
            kept.sort_unstable();
            let over = after.idle_frees_by_cause.over_bound - before.idle_frees_by_cause.over_bound;
            let freed = after.allocations_freed - before.allocations_freed;
            let all: u64 = lens.iter().sum();
            println!(
                "idle long bound: {name}: {} lengths, {} MiB in all; at most {} MiB idle long \
                 after a pass; {freed} freed, {over} over the bound; {} kept",
                lens.len(),
                all / MIB,
                most / MIB,
                kept.len()
            );
            assert!(
                most <= IDLE_LONG_BYTES,
                "{name}: {most} idle long bytes after a pass, past the bound"
            );
            assert!(over > 0, "{name}: no free over the bound");
            assert_eq!(freed, over, "{name}: the frees, each over the bound");
            assert_eq!(
                kept,
                lens[lens.len() - kept.len()..],
                "{name}: the lengths kept, the newest"
            );
            // Each length was new, so none of the makes made a freed one again, however soon after
            // a free it came.
            let remade = |metrics: &Metrics| metrics.private_remade_after_frees;
            assert_eq!(
                remade(&after) - remade(&before),
                0,
                "{name}: makes of lengths never freed counted as made again"
            );
            // A length taken again right after the pass that freed it is one: a few tries, as a
            // stalled host may let the second pass first.
            let again = (0..10).any(|_| {
                let held = idle_long();
                take_and_give_back(name, &device, len);
                len = (len + len / 100).next_multiple_of(64 << 10);
                pool.await_pass();
                let now = idle_long();
                let freed = (held.into_iter()).find(|len| !now.contains(len));
                let Some(freed) = freed else {
                    return false;
                };
                let before = counters.metrics();
                take_and_give_back(name, &device, freed);
                remade(&counters.metrics()) - remade(&before) == 1
            });
            assert!(again, "{name}: no make of a length just freed counted");
            drop(clock);
        });
    }

    /// A drag that goes back over its lengths: forty Private lengths from 17 MiB up by 1% each, 854
    /// MiB together, are taken and given back in turn, and then in the opposite order and in the
    /// first again, with the idle clock held. However often each was taken, the idle long bytes stay
    /// under 256 MiB, a number of this test's own: a wider bound turns it red. The newest is kept
    /// throughout, and all go once the idle events and the idle age have passed.
    #[test]
    fn every_device_holds_the_lengths_of_a_drag_and_back_under_256_mib() {
        const MOST: u64 = 256 * MIB;
        each_device_with(idle_clock_held, |name, _, device| {
            let pool = &device.core().pool;
            let clock = pool.hold_idle_clock();
            let next = |len: &u64| Some((len + len / 100).next_multiple_of(64 << 10));
            let lens: Vec<u64> = std::iter::successors(Some(17 * MIB), next)
                .take(40)
                .collect();
            let all: u64 = lens.iter().sum();
            let turn = |len: u64| {
                take_and_give_back(name, &device, len);
                pool.await_pass();
                idle_long(&device).iter().sum::<u64>()
            };
            let most = |held: &mut dyn Iterator<Item = u64>| held.max().expect("lengths");
            let out = most(&mut lens.iter().map(|&len| turn(len)));
            let back = most(&mut lens.iter().rev().chain(&lens).map(|&len| turn(len)));
            println!(
                "a drag and back: {name}: {} MiB in {} lengths; at most {} MiB idle long on the \
                 way out, {} MiB on the way back and out again",
                all / MIB,
                lens.len(),
                out / MIB,
                back / MIB
            );
            for (way, held) in [("out", out), ("back and out again", back)] {
                assert!(held > 0, "{name}: {way}: the newest is kept");
                assert!(held <= MOST, "{name}: {way}: {held} idle long bytes");
            }
            pass_events(&device, IDLE_EVENTS);
            clock.advance(IDLE_AGE_NANOS);
            within("every length passed over at the idle age", || {
                idle_long(&device).is_empty()
            });
            drop(clock);
        });
    }

    /// More than the idle events within the idle age free nothing: a long Private block given
    /// back stays through twice the idle events with the idle clock held, and a nanosecond short
    /// of the idle age; it goes at the idle age, counted passed over. A rule of events alone
    /// frees it the moment the events come, sooner than the idle age alone would.
    #[test]
    fn every_device_keeps_an_idle_allocation_through_more_than_the_idle_events_in_the_idle_age() {
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            let clock = core.pool.hold_idle_clock();
            let before = counters.metrics();
            take_and_give_back(name, &device, LONG);
            pass_events(&device, 2 * IDLE_EVENTS);
            core.pool.await_pass();
            clock.advance(IDLE_AGE_NANOS - 1);
            assert_eq!(
                made_and_freed(&before, &counters.metrics()).1,
                0,
                "{name}: freed within the idle age after twice the idle events"
            );
            clock.advance(1);
            within("the allocation passed over at the idle age", || {
                counters.metrics().allocations_freed > before.allocations_freed
            });
            let after = counters.metrics();
            assert_eq!(
                (
                    made_and_freed(&before, &after),
                    after.idle_frees_by_cause.passed_over - before.idle_frees_by_cause.passed_over
                ),
                ((1, 1), 1),
                "{name}: the long allocation made, freed and counted passed over"
            );
            drop(clock);
        });
    }

    /// The idle events are counted, and the one that completes them wakes the block-maker
    /// thread: a long Private block given back, the idle clock moved past the idle age, stays
    /// through one less than the idle events, takes of a small Shared block each given back at
    /// once. The next event, a command buffer committed and held at an event's wait, so that no
    /// end of it wakes the thread, has the block-maker thread free the long allocation, counted
    /// passed over.
    #[test]
    fn every_device_frees_an_idle_allocation_at_the_event_that_completes_the_idle_events() {
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            let queue = device.new_command_queue(1).expect("a queue");
            let event = shared_event(&device);
            let clock = core.pool.hold_idle_clock();
            let before = counters.metrics();
            take_and_give_back(name, &device, LONG);
            let since = core.pool.events();
            clock.advance(2 * IDLE_AGE_NANOS);
            for _ in 0..IDLE_EVENTS - 1 {
                let small = (device.take_block(MemoryClass::Shared, 4096))
                    .unwrap_or_else(|error| panic!("{name}: a small Shared block: {error}"));
                device.release_block(small).expect("a release");
            }
            core.pool.await_pass();
            assert_eq!(
                (
                    core.pool.events() - since,
                    made_and_freed(&before, &counters.metrics()).1
                ),
                (IDLE_EVENTS - 1, 0),
                "{name}: the events counted, and the frees one event short"
            );
            let held = queue.command_buffer().expect("a command buffer");
            (held.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            held.commit().expect("a commit");
            within("the free the commit's event set off", || {
                counters.metrics().allocations_freed > before.allocations_freed
            });
            event.set_signaled_value(1);
            finished(name, &held);
            let after = counters.metrics();
            assert_eq!(
                (
                    made_and_freed(&before, &after),
                    after.idle_frees_by_cause.passed_over - before.idle_frees_by_cause.passed_over
                ),
                ((1, 1), 1),
                "{name}: the long allocation freed at the idle events, counted passed over"
            );
            drop(clock);
        });
    }

    /// A 64 by 64 `RGBA8Unorm` texture of `storage` and `usage`, with no index.
    fn texture(name: &str, device: &Device, storage: StorageMode, usage: TextureUsage) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
        d.storage_mode = storage;
        d.usage = usage;
        (device.new_texture_for_views(&d))
            .unwrap_or_else(|error| panic!("{name}: a texture: {error}"))
    }

    /// A device that holds no block, quiet for the quiet time, gives back everything idle: a
    /// Private texture placed in a texture block, a copy into a Shared texture through the staging
    /// region, and a take of each class, all released with their work retired, leave the pool's
    /// allocations, the texture block's among them, and the staging region idle. With the idle
    /// clock moved a millisecond short of the quiet time from the last command buffer's end, they
    /// stay; at the quiet time the block-maker thread frees them all, each class's reserve
    /// included, each counted quiet: the allocation, texture block and staging gauges read 0, and
    /// the device holds only the zero source and the parameter ring's first block. More quiet time
    /// makes nothing. The next event, a command buffer committed, has the block-maker thread make
    /// each class's reserve again before any take, on its own thread.
    #[test]
    fn every_device_quiet_for_a_second_gives_back_everything_idle() {
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            let queue = device.new_command_queue(1).expect("a queue");
            let clock = core.pool.hold_idle_clock();
            let placed = texture(
                name,
                &device,
                StorageMode::Private,
                TextureUsage::SHADER_READ,
            );
            let copied = texture(
                name,
                &device,
                StorageMode::Shared,
                TextureUsage::RENDER_TARGET,
            );
            let bytes = vec![0x5au8; 64 * 64 * 4];
            put(&copied, 0, 0, &bytes);
            let blocks = [MemoryClass::Shared, MemoryClass::Private].map(|class| {
                (device.take_block(class, MIB))
                    .unwrap_or_else(|error| panic!("{name}: a {class:?} block: {error}"))
            });
            let command_buffer = queue.command_buffer().expect("a command buffer");
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            drop((placed, copied));
            for block in blocks {
                device.release_block(block).expect("a release");
            }
            within("everything released and retired", || {
                let gauges = counters.gauges();
                gauges.textures == 0
                    && gauges.texture_block_bytes == 0
                    && gauges.releases_waiting == 0
                    && gauges.shared_placed_bytes == 0
                    && gauges.private_placed_bytes == 0
                    && core.pool.in_flight() == 0
            });
            // A unit the block-maker thread began ahead of need while a block was held may still be
            // on its way: past a pass that found nothing more to do it is in the pool, and with
            // everything given back nothing asks for another.
            core.pool.await_pass();
            let before = counters.metrics();
            let idle = counters.gauges();
            assert!(
                idle.private_allocation_bytes > 0
                    && idle.shared_allocation_bytes > 0
                    && idle.staging_bytes > 0,
                "{name}: the idle memory before the quiet time: {idle:?}"
            );
            clock.advance(QUIET_NANOS - 1_000_000);
            let short = counters.gauges();
            assert_eq!(
                (
                    short.private_allocation_bytes,
                    short.shared_allocation_bytes,
                    short.staging_bytes,
                    core.pool.is_quiet()
                ),
                (
                    idle.private_allocation_bytes,
                    idle.shared_allocation_bytes,
                    idle.staging_bytes,
                    false
                ),
                "{name}: a millisecond short of the quiet time"
            );
            clock.advance(1_000_000);
            let quiet = counters.gauges();
            let after = counters.metrics();
            assert!(core.pool.is_quiet(), "{name}: quiet at the quiet time");
            assert_eq!(
                (
                    quiet.private_allocation_bytes,
                    quiet.shared_allocation_bytes,
                    quiet.staging_bytes,
                    quiet.texture_block_held_bytes,
                    quiet.blocks
                ),
                (0, 0, 0, 0, 2),
                "{name}: the gauges once quiet, the zero source and the ring's first block left: \
                 {quiet:?}"
            );
            let freed = after.allocations_freed - before.allocations_freed;
            assert!(
                freed >= 2
                    && after.idle_frees_by_cause.quiet - before.idle_frees_by_cause.quiet == freed,
                "{name}: {freed} allocations freed once quiet, each counted quiet: {:?}",
                after.idle_frees_by_cause
            );
            clock.advance(QUIET_NANOS);
            let later = counters.metrics();
            assert_eq!(
                (later.blocks_made, counters.gauges().blocks),
                (after.blocks_made, 2),
                "{name}: more quiet time made something"
            );
            let event = queue.command_buffer().expect("a command buffer");
            event.commit().expect("a commit");
            finished(name, &event);
            within("each class's reserve made again", || {
                core.pool.stocked(MemoryClass::Shared) && core.pool.stocked(MemoryClass::Private)
            });
            assert_eq!(
                counters.metrics().consumer_allocations,
                later.consumer_allocations,
                "{name}: the reserves made on a caller's thread"
            );
            drop(clock);
            println!(
                "idle: {name}: {freed} allocations and the staging region given back once quiet; \
                 metrics {:?}",
                counters.metrics().idle_frees_by_cause
            );
        });
    }

    /// The tests' own hold of the pool with a wholly free unit of each class ([`stocked`]) finds
    /// both where a wait for them with the clock running finds neither: on a device gone quiet
    /// with no block held, whose units the block-maker thread gave back, and after a make of the
    /// next Shared unit that failed.
    #[test]
    fn every_device_is_stocked_again_once_quiet_and_past_a_failed_make() {
        each_device(|name, _, device| {
            let core = device.core();
            let pool = &core.pool;
            let clock = pool.hold_idle_clock();
            clock.advance(QUIET_NANOS);
            assert_eq!(
                CLASSES.map(|class| pool.stocked(class)),
                [false; 2],
                "{name}: quiet, with no block held"
            );
            drop(clock);
            let held = stocked(core);
            assert_eq!(
                CLASSES.map(|class| pool.stocked(class)),
                [true; 2],
                "{name}: stocked past the quiet"
            );
            core.stands.fail_shared.store(u32::MAX, Ordering::Relaxed);
            drop(held);
            let unit = take(
                name,
                &device,
                MemoryClass::Shared,
                MemoryClass::Shared.block_len(),
            );
            pool.await_pass();
            assert!(
                pool.failed(MemoryClass::Shared) && !pool.stocked(MemoryClass::Shared),
                "{name}: the next Shared unit's make failed"
            );
            core.stands.fail_shared.store(0, Ordering::Relaxed);
            let held = stocked(core);
            assert_eq!(
                CLASSES.map(|class| pool.stocked(class)),
                [true; 2],
                "{name}: stocked past the failed make"
            );
            drop(held);
            device.release_block(unit).expect("a release");
            println!("idle: {name}: stocked again once quiet, and past a failed make");
        });
    }

    /// The quiet time runs from the device's last event, however late the block-maker thread
    /// first looks at it: a pass of the thread is held at the test gate in the idle rule's window
    /// (`crate::memory::GateAt::Window`). Meanwhile a command buffer is committed and retired, the
    /// device's last event, at the held idle clock, and the clock moves a millisecond short of the
    /// quiet time before the gate lets go, so the first pass that sees that event begins after the
    /// move. The device is not quiet then, and is quiet a millisecond later, at the quiet time from
    /// its last event, as where a pass saw that event before the clock moved.
    #[test]
    fn every_device_quiet_at_the_quiet_time_from_an_event_the_block_maker_saw_late() {
        each_device(|name, _, device| {
            let core = device.core();
            let pool = &core.pool;
            let queue = device.new_command_queue(1).expect("a queue");
            let Stocked {
                clock,
                ahead: _ahead,
            } = stocked(core);
            let held = clock.at();
            let (arrived, at_gate) = mpsc::channel();
            let (go, gate) = mpsc::channel::<()>();
            pool.gate(GateAt::Window, (arrived, gate));
            pool.nudge();
            thread::scope(|scope| {
                (at_gate.recv_timeout(PATIENCE))
                    .unwrap_or_else(|_| panic!("{name}: a pass of the block-maker at the gate"));
                let last = queue.command_buffer().expect("a command buffer");
                last.commit().expect("a commit");
                finished(name, &last);
                within("the last command buffer retired", || pool.in_flight() == 0);
                let short = scope.spawn(|| clock.advance(QUIET_NANOS - 1_000_000));
                within("the idle clock moved", || pool.clock() != held);
                drop(go);
                short.join().expect("the clock's move");
            });
            assert!(
                !pool.is_quiet(),
                "{name}: quiet a millisecond short of the quiet time"
            );
            clock.advance(1_000_000);
            assert!(pool.is_quiet(), "{name}: quiet at the quiet time");
            drop(clock);
            println!("idle: {name}: quiet at the quiet time from an event its thread saw late");
        });
    }

    /// A read through the staging region (`Texture::get_bytes`) is one of the device's events
    /// (`crate::memory::Pool::event`), and wakes no one: where it is the device's last, at the
    /// held idle clock, after a pass of the block-maker thread saw every earlier one, the device
    /// is not quiet with the clock moved a millisecond short of the quiet time from the read, and
    /// is quiet at the quiet time, though the thread's first pass after the read is the one the
    /// clock's move asks for.
    #[test]
    fn every_device_quiet_at_the_quiet_time_from_a_read_through_the_staging_region() {
        each_device(|name, _, device| {
            let pool = &device.core().pool;
            let clock = pool.hold_idle_clock();
            let read = texture(
                name,
                &device,
                StorageMode::Shared,
                TextureUsage::RENDER_TARGET,
            );
            let mut bytes = vec![0u8; 64 * 64 * 4];
            let whole = Region {
                origin: [0; 3],
                size: [64, 64, 1],
            };
            let mut get = || {
                (read.get_bytes(&mut bytes, 64 * 4, 0, whole, 0, 0))
                    .unwrap_or_else(|error| panic!("{name}: a read: {error}"))
            };
            get();
            pool.await_pass();
            let begun = pool.passes_begun();
            get();
            let passes = pool.passes_begun() - begun;
            clock.advance(QUIET_NANOS - 1_000_000);
            assert!(
                !pool.is_quiet(),
                "{name}: quiet a millisecond short of the quiet time from the read"
            );
            clock.advance(1_000_000);
            println!(
                "idle: {name}: passes of the block-maker thread begun in the read: {passes}; quiet \
                 at the quiet time from it: {}",
                pool.is_quiet()
            );
            assert!(
                pool.is_quiet(),
                "{name}: quiet at the quiet time from a read through the staging region, its \
                 last event ({passes} passes of the block-maker thread begun in the read)"
            );
            drop(clock);
        });
    }

    /// The classes a reserve is kept for.
    const CLASSES: [MemoryClass; 2] = [MemoryClass::Shared, MemoryClass::Private];

    /// A block of `len` bytes of `class`, taken.
    fn take(name: &str, device: &Device, class: MemoryClass, len: u64) -> Block {
        (device.take_block(class, len))
            .unwrap_or_else(|error| panic!("{name}: a {class:?} block of {len} bytes: {error}"))
    }

    /// Gives back `blocks`, once the pool holds each.
    fn give_back(device: &Device, blocks: impl IntoIterator<Item = Block>) {
        let ids: Vec<BlockId> = (blocks.into_iter())
            .map(|block| {
                let id = block.id;
                device.release_block(block).expect("a release");
                id
            })
            .collect();
        let pool = &device.core().pool;
        within("the blocks given back", || {
            ids.iter().all(|&id| pool.holds(id))
        });
    }

    /// While the device holds a block, of either class, each class keeps its reserve through a quiet
    /// second, so the take that ends the quiet lands in memory made ahead and makes nothing on its
    /// thread: with a block of a MiB of one class held and none of the other, each class's wholly
    /// free unit made, the block-maker thread's makes held (a make that has not ended) and the
    /// device quiet, each class's reserve stays, and a take of a whole unit of each lands in it, at
    /// its start: no take makes its allocation, none is counted at its class's take site, and no
    /// allocation is made on this thread. Under a quiet rule that frees the reserve of a class that
    /// holds no block, the held thread makes none again, and the take of that class makes its own.
    #[test]
    fn every_device_quiet_keeps_each_class_s_reserve_while_it_holds_a_block_of_either() {
        each_device(|name, _, device| {
            let core = device.core();
            let pool = &core.pool;
            let counters = device.counters();
            let unit = MemoryClass::Shared.block_len();
            // Of a store the pool keeps beside a class's first too, which is Private.
            let private = unit * (pool.stores().count() - 1) as u64;
            for holding in CLASSES {
                let held = take(name, &device, holding, MIB);
                let Stocked { clock, ahead } = stocked(core);
                clock.advance(QUIET_NANOS);
                assert!(pool.is_quiet(), "{name}: quiet at the quiet time");
                let quiet = counters.gauges();
                let before = counters.metrics();
                let whole = CLASSES.map(|class| take(name, &device, class, unit));
                let after = counters.metrics();
                let sites = |m: &Metrics| {
                    (
                        m.shared_take_allocations.count,
                        m.private_take_allocations.count,
                    )
                };
                let (sites_before, sites_after) = (sites(&before), sites(&after));
                assert_eq!(
                    (
                        (quiet.shared_reserve_bytes, quiet.private_reserve_bytes),
                        after.take_makes.count - before.take_makes.count,
                        (
                            sites_after.0 - sites_before.0,
                            sites_after.1 - sites_before.1
                        ),
                        after.consumer_allocations - before.consumer_allocations,
                        whole.each_ref().map(|block| block.offset),
                    ),
                    ((unit, private), 0, (0, 0), 0, [0, 0]),
                    "{name}: the reserves once quiet with a {holding:?} block alone held, and the \
                     takes of a whole unit that end the quiet: the takes that made their \
                     allocation, those counted at each class's take site, the allocations made on \
                     this thread, and the blocks' offsets"
                );
                drop((ahead, clock));
                give_back(&device, whole.into_iter().chain([held]));
            }
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            println!(
                "idle: {name}: each class's reserve kept through a quiet second with a block of \
                 one class held; the takes that ended the quiet made nothing"
            );
        });
    }

    /// The reserve kept through a quiet second is one unit a class, however many units the class
    /// gave back, and none once the device holds no block: with a MiB block of each class held, six
    /// blocks of a whole unit of each, each taken once the block-maker thread made its unit
    /// ahead, are given back, which leaves seven wholly free units a class. Quiet, the device frees
    /// six of each, each counted quiet, and keeps one: each class holds its held block's
    /// allocation and one wholly free unit, a unit of idle and of reserve bytes. The held blocks
    /// given back in the quiet, the device frees both allocations of each class, the reserve among
    /// them, each counted quiet, and the allocation gauges read 0. A store the pool keeps beside a
    /// class's first, which is Private and holds no block here, keeps its unit as long. At the
    /// device's drop every gauge reads 0.
    #[test]
    fn every_device_quiet_keeps_one_unit_per_class_and_none_once_it_holds_no_block() {
        each_device(|name, _, device| {
            let core = device.core();
            let pool = &core.pool;
            let counters = device.counters();
            let unit = MemoryClass::Shared.block_len();
            pool.await_internals();
            let held = CLASSES.map(|class| take(name, &device, class, MIB));
            let mut blocks = Vec::new();
            for class in CLASSES {
                for _ in 0..6 {
                    within("a unit made ahead", || pool.stocked(class));
                    blocks.push(take(name, &device, class, unit));
                }
            }
            within("each class's reserve made after its takes", || {
                CLASSES.iter().all(|&class| pool.stocked(class))
            });
            let clock = pool.hold_idle_clock();
            give_back(&device, blocks);
            let quiet_frees = || counters.metrics().idle_frees_by_cause.quiet;
            let before = quiet_frees();
            clock.advance(QUIET_NANOS);
            assert!(pool.is_quiet(), "{name}: quiet at the quiet time");
            let whole = |class: MemoryClass| {
                (pool.allocations(class).into_iter())
                    .filter(|&(_, len, live, free)| len == unit && live == 0 && free == len)
                    .count()
            };
            let kept = CLASSES.map(|class| (pool.allocations(class).len(), whole(class)));
            let beside = pool.stores().count() - CLASSES.len();
            let expected = CLASSES.map(|class| match class {
                MemoryClass::Shared => (2, 1),
                MemoryClass::Private => (2 + beside, 1 + beside),
            });
            let beside = beside as u64;
            let private = unit * (1 + beside);
            let gauges = counters.gauges();
            assert_eq!(
                (
                    kept,
                    quiet_frees() - before,
                    (gauges.shared_idle_bytes, gauges.private_idle_bytes),
                    (gauges.shared_reserve_bytes, gauges.private_reserve_bytes),
                ),
                (expected, 12, (unit, private), (unit, private)),
                "{name}: once quiet with a block of each class held, each class's allocations and \
                 wholly free units, the allocations freed quiet, and the idle and reserve bytes"
            );
            give_back(&device, held);
            pool.await_pass();
            let gauges = counters.gauges();
            assert_eq!(
                (
                    (
                        gauges.shared_allocation_bytes,
                        gauges.private_allocation_bytes
                    ),
                    quiet_frees() - before,
                ),
                ((0, 0), 16 + beside),
                "{name}: quiet with no block held: the allocation bytes and the allocations freed \
                 quiet"
            );
            drop(clock);
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            println!("idle: {name}: one unit a class kept through a quiet second, none once idle");
        });
    }

    /// What the pool did for `calls` with Shared units of 16 MiB, three of them held and the class's
    /// wholly free unit made ahead: the units made ahead, those a take made or waited for, and the
    /// allocations freed. `calls` is given a step of the idle rule: past the idle age and the idle
    /// events, and to the end of the block-maker thread's pass.
    fn units_of(
        name: &str,
        device: &Device,
        calls: impl FnOnce(&mut Vec<Block>, &dyn Fn()),
    ) -> (u64, u64, u64) {
        let class = MemoryClass::Shared;
        let core = device.core();
        let pool = &core.pool;
        pool.await_internals();
        let clock = pool.hold_idle_clock();
        let mut held = Vec::new();
        for _ in 0..3 {
            within("a unit made ahead", || pool.stocked(class));
            held.push(take(name, device, class, class.block_len()));
        }
        within("each class's unit made ahead", || {
            CLASSES.iter().all(|&class| pool.stocked(class))
        });
        pool.await_pass();
        let counted = || {
            let metrics = device.counters().metrics();
            (
                metrics.maker_makes.count,
                metrics.take_makes.count + metrics.take_unit_waits.count,
                metrics.allocations_freed,
            )
        };
        let before = counted();
        calls(&mut held, &|| {
            clock.advance(2 * IDLE_AGE_NANOS);
            pass_events(device, IDLE_EVENTS);
            pool.await_pass();
        });
        let after = counted();
        give_back(device, held);
        drop(clock);
        (after.0 - before.0, after.1 - before.1, after.2 - before.2)
    }

    /// A program that gives one unit back and takes one again, ten times, past the idle rule each
    /// time: the first time frees the unit made ahead that no take had landed in, and after it
    /// none is made and none freed. Under a rule that makes a unit whenever the class holds no
    /// wholly free one, each time makes one and frees one.
    #[test]
    fn every_device_makes_no_unit_for_a_program_that_takes_back_the_one_it_gave() {
        each_device_with(idle_clock_held, |name, _, device| {
            let unit = MemoryClass::Shared.block_len();
            let counts = units_of(name, &device, |held, step| {
                for _ in 0..10 {
                    give_back(&device, held.pop());
                    step();
                    held.push(take(name, &device, MemoryClass::Shared, unit));
                    step();
                }
            });
            println!("idle: {name}: one unit back and forth ten times: {counts:?}");
            assert_eq!(
                counts,
                (0, 0, 1),
                "{name}: the units made ahead, those a take made or waited for, and the frees, \
                 over one unit given back and taken again ten times"
            );
        });
    }

    /// The same with two units given back and taken again: the first of the two takes leaves fewer
    /// units in use than the program last needed, so one is made ahead for the second, and none
    /// after it. No take makes one, and each time makes one and frees one, the first time the one
    /// that was never used besides.
    #[test]
    fn every_device_makes_the_unit_ahead_that_a_program_taking_back_two_needs() {
        each_device_with(idle_clock_held, |name, _, device| {
            let unit = MemoryClass::Shared.block_len();
            let counts = units_of(name, &device, |held, step| {
                for _ in 0..10 {
                    let both = [held.pop(), held.pop()];
                    give_back(&device, both.into_iter().flatten());
                    step();
                    for _ in 0..2 {
                        held.push(take(name, &device, MemoryClass::Shared, unit));
                        step();
                    }
                }
            });
            println!("idle: {name}: two units back and forth ten times: {counts:?}");
            assert_eq!(
                counts,
                (10, 0, 11),
                "{name}: the units made ahead, those a take made or waited for, and the frees, \
                 over two units given back and taken again ten times"
            );
        });
    }

    /// The trade: a program that gives one unit back, takes it again and then takes three more
    /// finds none made ahead for the first of the three, which makes it on its own thread or waits
    /// for it, and one for each of the others.
    #[test]
    fn every_device_makes_units_ahead_again_once_a_program_grows() {
        each_device_with(idle_clock_held, |name, _, device| {
            let unit = MemoryClass::Shared.block_len();
            let counts = units_of(name, &device, |held, step| {
                give_back(&device, held.pop());
                step();
                for _ in 0..4 {
                    held.push(take(name, &device, MemoryClass::Shared, unit));
                    step();
                }
            });
            println!("idle: {name}: one unit back, then four taken: {counts:?}");
            assert_eq!(
                (counts.1, counts.2),
                (1, 1),
                "{name}: the takes that made a unit or waited for one, and the frees, over one \
                 unit given back and four taken ({} units made ahead)",
                counts.0
            );
        });
    }

    /// The first staging region stays through a quiet second while the device holds a block of
    /// the pool, so the copy that ends the quiet makes no region on its thread: with a Private
    /// block of a MiB held, a copy into a Shared texture through the staging region, its upload
    /// seen complete, and the device quiet, the staging bytes are still the region's, and a
    /// second copy makes no region (`Metrics::staging_region_allocations`). With every block and
    /// the texture given back and the device quiet again, the region goes: the staging bytes read
    /// 0. Under a quiet rule that frees the first region whatever the device holds, the second
    /// copy makes it again on this thread.
    #[test]
    fn every_device_quiet_keeps_the_first_staging_region_while_it_holds_a_block() {
        use crate::staging::REGION_LEN;
        each_device(|name, _, device| {
            let core = device.core();
            let pool = &core.pool;
            let counters = device.counters();
            let clock = pool.hold_idle_clock();
            let held = take(name, &device, MemoryClass::Private, MIB);
            let copied = texture(
                name,
                &device,
                StorageMode::Shared,
                TextureUsage::RENDER_TARGET,
            );
            let bytes = vec![0x5au8; 64 * 64 * 4];
            // A copy, its upload submitted and seen complete, so its span is free: an empty
            // command buffer submits no upload.
            let copy = || {
                put(&copied, 0, 0, &bytes);
                let value = core.work.flush();
                (core.done.wait(core, value))
                    .unwrap_or_else(|error| panic!("{name}: a wait: {error}"));
                within("the copy seen complete", || core.done.completed() >= value);
            };
            copy();
            clock.advance(QUIET_NANOS);
            assert!(pool.is_quiet(), "{name}: quiet at the quiet time");
            let staged = counters.gauges().staging_bytes;
            let before = counters.metrics().staging_region_allocations.count;
            copy();
            let made = counters.metrics().staging_region_allocations.count - before;
            assert_eq!(
                (staged, made),
                (REGION_LEN, 0),
                "{name}: the staging bytes once quiet with a block held, and the regions the copy \
                 that ended the quiet made"
            );
            drop(copied);
            give_back(&device, [held]);
            within("everything released and retired", || {
                let gauges = counters.gauges();
                gauges.textures == 0
                    && gauges.texture_block_bytes == 0
                    && gauges.releases_waiting == 0
                    && gauges.shared_placed_bytes == 0
                    && gauges.private_placed_bytes == 0
                    && pool.in_flight() == 0
            });
            clock.advance(QUIET_NANOS);
            assert!(pool.is_quiet(), "{name}: quiet again at the quiet time");
            assert_eq!(
                counters.gauges().staging_bytes,
                0,
                "{name}: the staging bytes once quiet with no block held"
            );
            drop(clock);
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            println!(
                "idle: {name}: the first staging region kept through a quiet second with a block \
                 held, given back with none"
            );
        });
    }
}

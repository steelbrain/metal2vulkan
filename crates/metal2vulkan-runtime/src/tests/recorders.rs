//! The device's idle recorders (`crate::record`), on every device of the cfg's kind: a burst of
//! recorders past `IDLE_MAX`, each with a command buffer recorded and a hazard table, given back,
//! leaves `WARM` idle that kept their pools' memory and their tables, and the rest up to
//! `IDLE_MAX` idle with both released; the reaper destroys those past `IDLE_MAX`. Recorders taken
//! within the warm ones are taken from them and come back among them, and the released ones record
//! again. Those that nothing took through a window of `WATCH_NANOS` release theirs too, in use and
//! on a quiet device; a program whose needs come back within one releases nothing.
//! A command buffer of many segments leaves its recorder with a command buffer for each;
//! once the device is quiet the idle recorders keep `QUIET_SPARE` past their first ones, and the
//! driver's memory behind the others goes back. A frame like the one before it makes no command
//! buffer anew, in use or after a quiet second. A completed handler's own reads and uploads of
//! textures give back their recorders, and the textures it dropped their memory, while it runs.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::device::Core;
    use crate::hazard::Access;
    use crate::memory::{GateAt, QUIET_NANOS};
    use crate::record::{self, Recorder, IDLE_MAX, QUIET_SPARE, WARM, WATCH_NANOS};
    use crate::tests::command::on_device::{
        each_device, fill, finished, pass_events, within, word, Arena,
    };
    use crate::{
        Buffer, CommandBuffer, CommandQueue, Device, Gauges, IndexClass, PixelFormat, Region,
        StorageMode, TextureDescriptor, TextureType,
    };
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    /// A resource id each recorder marks, so its hazard table holds 4,096 marks.
    const ID: u32 = 4095;

    /// `count` recorders, each with a command buffer recorded and ended, and [`ID`] marked.
    fn recorded(core: &Core, count: usize) -> Vec<Recorder> {
        (0..count)
            .map(|_| {
                let mut recorder = core.recorders.take(core).expect("a recorder");
                let buffer = recorder.next(core).expect("a command buffer");
                recorder.hazards.mark(ID, Access::Write);
                record::end(
                    &core.device,
                    buffer,
                    Some(record::Reach::Commands),
                    &[],
                    None,
                    &core.counters,
                )
                .expect("the command buffer ended");
                recorder
            })
            .collect()
    }

    fn give_back(core: &Core, recorders: Vec<Recorder>) {
        for recorder in recorders {
            core.recorders.give_back(core, recorder);
        }
    }

    /// A completed handler reads one small texture 2,000 times. Beside a handler that runs on, a
    /// round of the completion side takes what completed, at most the [`UPLOADS_KEPT`] and one that
    /// the reads keep in flight, and gives their recorders back as it ends; a round's thread that
    /// the host stops meanwhile holds those while the reads fill as many again. So the reads make at
    /// most twice that many, however many they are. Then
    /// it makes, writes and drops forty textures of 8 MiB, twice: each written whole, which waits for
    /// staging, then each written in a corner, which waits for nothing. While the handler still runs
    /// and drops small ones, the images left alive fall within those of the uploads not yet submitted
    /// (64 MiB) and of the few that completed and are kept.
    #[test]
    fn a_handler_s_reads_and_uploads_give_back_what_completed() {
        use crate::submit::{UPLOADS_KEPT, UPLOAD_BYTES};
        use std::{
            sync::mpsc,
            time::{Duration, Instant},
        };
        const LEN: u64 = 8 << 20;
        let bound = UPLOAD_BYTES + (UPLOADS_KEPT as u64 + 3) * LEN;
        each_device(|name, _, device| {
            let core = device.core();
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let texture = move |device: &Device, side: [u32; 2]| {
                let mut d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    side[0],
                    side[1],
                );
                d.storage_mode = StorageMode::Shared;
                device.new_texture(&d, Some(4096)).expect("a texture")
            };
            let region = |side: [u32; 2]| Region {
                origin: [0; 3],
                size: [side[0], side[1], 1],
            };
            let small = texture(&device, [16, 16]);
            (small.replace_region(region([16, 16]), 0, 0, (&[7; 1024][..]).into(), 64, 0))
                .expect("an upload");
            let (own, (say, said)) = (device.clone(), mpsc::channel());
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.add_completed_handler(move |_| {
                let core = own.core();
                let made = core.recorders.made();
                let mut bytes = [0; 1024];
                for _ in 0..2000 {
                    (small.get_bytes(&mut bytes, 64, 0, region([16, 16]), 0, 0)).expect("a read");
                }
                let made = core.recorders.made() - made;
                let held = || {
                    let gauges = own.counters().gauges();
                    gauges.texture_block_bytes + gauges.texture_own_bytes
                };
                let before = held();
                let texels = vec![1u8; LEN as usize];
                let side = [2048, 1024];
                let left = [side, [16, 16]].map(|filled| {
                    let row = u64::from(filled[0]) * 4;
                    let bytes = &texels[..(row * u64::from(filled[1])) as usize];
                    for _ in 0..40 {
                        let large = texture(&own, side);
                        (large.replace_region(region(filled), 0, 0, bytes.into(), row, 0))
                            .expect("an upload");
                        drop(large);
                    }
                    // The reaper gives back what completed as it looks at a later release, and the
                    // last few textures completed behind the last of the forty.
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while held() > before + bound && Instant::now() < deadline {
                        let later = texture(&own, [16, 16]);
                        (later.replace_region(
                            region([16, 16]),
                            0,
                            0,
                            (&[7; 1024][..]).into(),
                            64,
                            0,
                        ))
                        .expect("an upload");
                        drop(later);
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    held().saturating_sub(before)
                });
                let _ = say.send((made, left, bytes == [7; 1024]));
            }))
            .expect("a handler");
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            let (made, left, read) = said.recv().expect("the handler ran");
            println!(
                "{name}: 2,000 reads made {made} recorders; forty textures left {left:?} bytes"
            );
            assert!(read, "{name}: the bytes read");
            assert!(
                made <= 2 * (UPLOADS_KEPT as u64 + 1),
                "{name}: {made} recorders made"
            );
            assert!(
                left.iter().all(|&left| left <= bound),
                "{name}: {left:?} bytes held for textures dropped"
            );
            within("the recorders to come back", || {
                core.recorders.taken() == core.recorders.resets()
            });
            drop((command_buffer, queue, device));
        });
    }

    /// A burst of [`IDLE_MAX`] and 8 recorders, given back: the first [`WARM`] kept their memory and
    /// tables, the rest up to `IDLE_MAX` released both. Taking the warm ones again leaves the
    /// released ones idle, and giving them back makes them warm again; taking every idle one
    /// records into the released ones too, and their give-back leaves the same split.
    #[test]
    fn a_burst_s_recorders_past_the_warm_ones_release_their_memory() {
        each_device(|name, _, device| {
            let core = device.core();
            core.pool.await_internals();
            // No window passes for the ones nothing takes.
            let _clock = core.pool.hold_idle_clock();
            let cold = IDLE_MAX - WARM;
            give_back(core, recorded(core, IDLE_MAX + 8));
            assert_eq!(
                core.recorders.idle(),
                [(WARM, WARM), (cold, 0)],
                "{name}: the burst given back (kept, with tables; released, with tables)"
            );
            let warm = recorded(core, WARM);
            assert_eq!(
                core.recorders.idle(),
                [(0, 0), (cold, 0)],
                "{name}: the warm ones taken"
            );
            give_back(core, warm);
            assert_eq!(
                core.recorders.idle(),
                [(WARM, WARM), (cold, 0)],
                "{name}: the warm ones given back"
            );
            give_back(core, recorded(core, IDLE_MAX));
            assert_eq!(
                core.recorders.idle(),
                [(WARM, WARM), (cold, 0)],
                "{name}: every idle one taken and given back"
            );
            println!(
                "recorders burst: {name}: {} given back, {WARM} idle kept their memory, {cold} \
                 released it",
                IDLE_MAX + 8
            );
        });
    }

    /// The recorders nothing takes give their pools' memory back, and none that a take reaches
    /// within a window ([`WATCH_NANOS`]) does. A device in use takes 3 recorders at once each half
    /// second, and 20 every tenth time: none is released in four windows. Then never more than 3:
    /// two windows later the other 17 are released, each once. Then nothing: a quiet second releases
    /// none, and two windows the 3. Each released pool was begun once there and then, so its next
    /// begin needs none of the driver's memory. A burst of 20 again makes no command buffer anew and
    /// no recorder.
    #[test]
    fn recorders_nothing_takes_release_their_memory() {
        const MOST: usize = 20;
        const STEP: u64 = QUIET_NANOS / 2;
        let steps = WATCH_NANOS / STEP;
        each_device(|name, _, device| {
            let core = device.core();
            core.pool.await_internals();
            let clock = core.pool.hold_idle_clock();
            let releases = || device.counters().metrics().recorder_releases;
            let frame = |count: usize| {
                give_back(core, recorded(core, count));
                // The device stays in use: its events are never a second apart.
                pass_events(&device, 1);
                clock.advance(STEP);
                assert!(!core.pool.is_quiet(), "{name}: in use");
            };
            for step in 0..4 * steps {
                frame(if step % 10 == 0 { MOST } else { 3 });
            }
            assert_eq!(
                (core.recorders.idle(), releases()),
                ([(MOST, MOST), (0, 0)], 0),
                "{name}: {MOST} at once every {} ms (kept, released; releases)",
                10 * STEP / 1_000_000
            );
            for _ in 0..2 * steps + 2 {
                frame(3);
            }
            let left = MOST - 3;
            assert_eq!(
                (core.recorders.idle(), releases()),
                ([(3, 3), (left, 0)], left as u64),
                "{name}: 3 at once through two windows"
            );
            clock.advance(QUIET_NANOS);
            assert!(core.pool.is_quiet(), "{name}: a quiet second");
            assert_eq!(releases(), left as u64, "{name}: a quiet second");
            for _ in 0..2 {
                clock.advance(WATCH_NANOS);
            }
            assert_eq!(
                (core.recorders.idle(), releases()),
                ([(0, 0), (MOST, 0)], MOST as u64),
                "{name}: quiet through two windows"
            );
            // Each begun once behind its release, off every recording thread, so that the burst below
            // begins 20 pools that hold what a begin asks of the driver's allocator.
            assert_eq!(
                core.recorders.readied(),
                releases(),
                "{name}: pools begun behind their release"
            );
            let (anew, made) = (core.recorders.anew(), core.recorders.made());
            give_back(core, recorded(core, MOST));
            assert_eq!(core.recorders.idle(), [(MOST, MOST), (0, 0)], "{name}");
            assert_eq!(
                (
                    core.recorders.anew(),
                    core.recorders.made(),
                    core.recorders.readied()
                ),
                (anew, made, releases()),
                "{name}: command buffers and recorders made anew, and pools begun once more"
            );
            println!(
                "recorders released: {name}: of {MOST}, none in four windows of use, {left} in two \
                 of less, 3 in two of none"
            );
        });
    }

    /// Two takes beside the begin of a released pool, held at the test's gate (`GateAt::Ready`) with
    /// its recorder out of the idle ones: the first has the other idle recorder, the second makes
    /// one, and neither waits for the block-maker thread. Then the device drops with such a begin
    /// under way, and every gauge reads 0.
    #[test]
    fn a_take_beside_a_released_pool_s_begin_waits_for_nothing() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let core = device.core();
            core.pool.await_internals();
            let clock = core.pool.hold_idle_clock();
            give_back(core, recorded(core, 2));
            let held = || {
                let (arrived, at_gate) = mpsc::channel();
                let (go, gate) = mpsc::channel::<()>();
                core.pool.gate(GateAt::Ready, (arrived, gate));
                within("a released pool's begin", || {
                    clock.move_on(WATCH_NANOS);
                    at_gate.recv_timeout(Duration::from_millis(5)).is_ok()
                });
                go
            };
            let go = held();
            let made = core.recorders.made();
            let taken = recorded(core, 2);
            assert_eq!(
                (core.recorders.made() - made, core.recorders.readied()),
                (1, 0),
                "{name}: recorders made by two takes beside the begin, and pools begun by then"
            );
            drop(go);
            within("the begin", || core.recorders.readied() == 1);
            give_back(core, taken);
            let go = held();
            drop(clock);
            let teardown = thread::spawn(move || drop(device));
            // Whether the teardown waits for the begin already or comes to it later.
            thread::sleep(Duration::from_millis(5));
            drop(go);
            teardown.join().expect("the device's drop");
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            println!("recorders readied: {name}: two takes beside a begin, one recorder made");
        });
    }

    /// The mappings of a DRM render node the process holds: on RADV, two for each command buffer
    /// that recorded, among the rest. `None` where the host lists none.
    pub(crate) fn mappings() -> Option<usize> {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        Some((maps.lines().filter(|line| line.contains("/dev/dri/"))).count())
    }

    /// The segments of [`deep`]'s command buffer in the test of the quiet device's bound: more
    /// than twice what the idle recorders keep.
    pub(crate) const SEGMENTS: usize = 2 * QUIET_SPARE + 16;

    /// A command buffer of `segments` segments: each fills `buffer` with its number, from 1, and
    /// ends in a signal.
    pub(crate) fn deep(queue: &CommandQueue, buffer: &Buffer, segments: usize) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let device = command_buffer.device().expect("a device");
        let event = device.new_event().expect("an event");
        for segment in 1..=segments {
            fill(&command_buffer, buffer, segment as u32);
            (command_buffer.encode_signal_event(&event, segment as u64)).expect("a signal");
        }
        command_buffer
    }

    /// A command buffer of [`SEGMENTS`] segments leaves its recorder with as many command buffers
    /// until the device is quiet. Then the idle recorders hold [`QUIET_SPARE`] past their first
    /// ones, the gauges with them, and the process's mappings of the render node are within those
    /// and a few of a quiet device's before it. The next command buffer of as many segments
    /// records and runs again, and one dropped uncommitted on a device already quiet leaves no
    /// more either.
    #[test]
    fn a_quiet_device_s_idle_recorders_keep_few_command_buffers() {
        each_device(|name, _, device| {
            let core = device.core();
            core.pool.await_internals();
            let clock = core.pool.hold_idle_clock();
            let queue = device.new_command_queue(4).expect("a queue");
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            // Its recorder comes back after its wait returned.
            let run = |command_buffer: &CommandBuffer| {
                command_buffer.commit().expect("a commit");
                finished(name, command_buffer);
                within("every recorder idle", || {
                    core.recorders.idle_buffers().len() as u64 == core.recorders.made()
                });
            };
            let primaries = || -> Vec<usize> {
                (core.recorders.idle_buffers().iter())
                    .map(|&[primaries, _]| primaries)
                    .collect()
            };
            let gauges = || {
                let gauges = device.counters().gauges();
                [
                    gauges.recorder_command_buffers,
                    gauges.idle_recorder_command_buffers,
                ]
            };
            let one = queue.command_buffer().expect("a command buffer");
            fill(&one, &buffer, 7);
            run(&one);
            clock.advance(QUIET_NANOS);
            let before = mappings();
            for round in 0..2 {
                run(&deep(&queue, &buffer, SEGMENTS));
                assert_eq!(word(&buffer), SEGMENTS as u32, "{name}: round {round}");
                let held = primaries();
                assert!(
                    held.iter().any(|&primaries| primaries >= SEGMENTS),
                    "{name}: round {round}: a recorder holds a command buffer a segment: {held:?}"
                );
                let all = held.iter().sum::<usize>() as u64;
                assert_eq!(gauges(), [all; 2], "{name}: round {round}: the gauges");
                let deepest = mappings();
                clock.advance(QUIET_NANOS);
                let kept = primaries();
                let total = kept.iter().sum::<usize>();
                assert_eq!(
                    total,
                    held.len() + QUIET_SPARE,
                    "{name}: round {round}: once quiet: {kept:?}"
                );
                assert_eq!(gauges(), [total as u64; 2], "{name}: round {round}");
                let after = mappings();
                println!(
                    "recorders quiet: {name}: round {round}: {held:?} command buffers, then \
                     {kept:?}; render node mappings {before:?} before, {deepest:?} after the work, \
                     {after:?} once quiet"
                );
                if let (Some(before), Some(after)) = (before, after) {
                    assert!(
                        after <= before + 2 * QUIET_SPARE + 4,
                        "{name}: round {round}: render node mappings {before} before the work, \
                         {after} once quiet"
                    );
                }
            }
            let dropped = deep(&queue, &buffer, SEGMENTS);
            assert!(gauges()[0] >= SEGMENTS as u64, "{name}: one recording");
            assert!(core.pool.is_quiet(), "{name}: recording is no event");
            drop(dropped);
            within("the dropped one's recorder cut", || {
                let kept = primaries();
                let total = kept.iter().sum::<usize>();
                kept.len() as u64 == core.recorders.made()
                    && total <= kept.len() + QUIET_SPARE
                    && gauges() == [total as u64; 2]
            });
        });
    }

    /// The budget of a frame's command buffers: frames of 8 command buffers of 1, 2 and 4 segments,
    /// 4 of 8 and 1 of 32, each encoded whole before its first commit, so as many recorders are out
    /// at once. After two frames of a shape, no frame like them has the driver make a command
    /// buffer anew, neither one right behind another nor one after a quiet second.
    #[test]
    fn a_frame_like_the_last_makes_no_command_buffer_anew() {
        each_device(|name, _, device| {
            let core = device.core();
            core.pool.await_internals();
            let clock = core.pool.hold_idle_clock();
            let queue = device.new_command_queue(64).expect("a queue");
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            for (count, segments) in [(8, 1), (8, 2), (8, 4), (4, 8), (1, 32)] {
                let frame = || {
                    let before = core.recorders.anew();
                    let frame: Vec<_> = (0..count)
                        .map(|_| deep(&queue, &buffer, segments))
                        .collect();
                    for command_buffer in &frame {
                        command_buffer.commit().expect("a commit");
                    }
                    for command_buffer in &frame {
                        finished(name, command_buffer);
                    }
                    drop(frame);
                    within("every recorder idle", || {
                        core.recorders.idle_buffers().len() as u64 == core.recorders.made()
                    });
                    core.recorders.anew() - before
                };
                let first = [frame(), frame()];
                clock.advance(QUIET_NANOS);
                let after: Vec<_> = (0..4)
                    .map(|_| {
                        let quiet = frame();
                        let in_use = frame();
                        clock.advance(QUIET_NANOS);
                        assert!(core.pool.is_quiet(), "{name}: a quiet second");
                        [quiet, in_use]
                    })
                    .collect();
                println!(
                    "recorders frames: {name}: {count} command buffers of {segments} segments: \
                     {first:?} made anew by the first two frames, then {after:?}"
                );
                assert_eq!(
                    after, [[0; 2]; 4],
                    "{name}: {count} command buffers of {segments} segments: made anew by a frame \
                     after a quiet second and by the one behind it"
                );
            }
        });
    }
}

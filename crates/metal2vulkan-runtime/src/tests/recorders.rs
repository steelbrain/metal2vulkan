//! The device's idle recorders (`crate::record`), on every device of the cfg's kind: a burst of
//! recorders past `IDLE_MAX`, each with a command buffer recorded and a hazard table, given back,
//! leaves `WARM` idle that kept their pools' memory and their tables, and the rest up to
//! `IDLE_MAX` idle with both released; the reaper destroys those past `IDLE_MAX`. Recorders taken
//! within the warm ones are taken from them and come back among them, and the released ones record
//! again. A command buffer of many segments leaves its recorder with a command buffer for each;
//! once the device is quiet the idle recorders keep `QUIET_SPARE` past their first ones, and the
//! driver's memory behind the others goes back. A frame like the one before it makes no command
//! buffer anew, in use or after a quiet second.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::device::Core;
    use crate::hazard::Access;
    use crate::memory::QUIET_NANOS;
    use crate::record::{self, Recorder, IDLE_MAX, QUIET_SPARE, WARM};
    use crate::tests::command::on_device::{each_device, fill, finished, within, word, Arena};
    use crate::tests::labels::Label;
    use crate::{Buffer, CommandBuffer, CommandQueue};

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

    /// A burst of [`IDLE_MAX`] and 8 recorders, given back: the first [`WARM`] kept their memory and
    /// tables, the rest up to `IDLE_MAX` released both. Taking the warm ones again leaves the
    /// released ones idle, and giving them back makes them warm again; taking every idle one
    /// records into the released ones too, and their give-back leaves the same split.
    #[test]
    fn a_burst_s_recorders_past_the_warm_ones_release_their_memory() {
        each_device(Label::RecordersBurst, |name, _, device| {
            let core = device.core();
            core.pool.await_internals();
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
        each_device(Label::RecordersQuiet, |name, _, device| {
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
        each_device(Label::RecordersFrames, |name, _, device| {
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

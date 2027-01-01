//! Command queues, command buffers and events, under a device cfg on every device of the cfg's
//! kind: states, handlers and refusals; holds per segment; the host floor; host values racing GPU
//! signals; listeners; abandon, behind a dropped command buffer too; quiesce and its second call, with a group held for room, and with
//! threads waiting for a queue's place; teardown from a handler, waited for,
//! and with work held, which holds no handle of the device; refusals of what has started; a loss; a released block kept until its last
//! command buffer retires; a block whose last handle drops freed once its last command buffer
//! retires; a block's clones, one dropped giving nothing back, and a handle outliving its
//! device; a queue keeping the emptied records of at most 64 retired command buffers, whatever its
//! maximum; the thread gauge holding the device's six threads as it is made; a command buffer
//! joining a held group only within the group's expected GPU run; the uploads of two commits
//! whose command buffers join one submission taking the submit thread's barriers once; each
//! member of a group sent member by member signalling its own progress value, and its writes to
//! Shared memory settled as it retires there; and each command buffer
//! counted once in every stage histogram. Without a device: a push whose bytes the command buffer
//! holds is not recorded again; a queue's expected run rises to a longer run at once and halves
//! toward a shorter one; the join and send decisions of the group bound; the stage histograms'
//! bucket edges; the part of a span under the latest GPU spans, and the completion round's steps;
//! what every encoder's open and close moves held within its bound.

use crate::command::{CbState, CommandBuffer, Pushed};
use crate::complete::Round;
use crate::counters::{stage_bucket, STAGE_BUCKETS};
use crate::queue::next_run;
use crate::submit::{apart, copied_run, joins, COPY_RUN, GROUP_RUN, UNSEEN_JOINS};
use crate::times::{Spans, SPANS_KEPT};
use crate::{BlitCommandEncoder, ComputeCommandEncoder, RenderCommandEncoder};

/// What a command buffer records into is boxed once, at the command buffer's making, and its box
/// moves at every encoder's open, into the encoder, and back at its close
/// (`CommandBuffer::open_encoder` and `close_encoder`): a compute or blit encoder's as much as a
/// render encoder's. Each is held within its bound, on a 64-bit target: the box, as the command
/// buffer keeps it and as an encoder's close takes it, within a pointer's 8 bytes; an encoder's
/// open, which returns the box or the error, within the error's 120 bytes and 8; and each encoder,
/// as its making returns it, within its own size and 64 for room: a compute encoder's 448 bytes,
/// a render encoder's 2,880 and a blit encoder's 120. Raising a bound needs the harness's burst
/// rows measured first, whose many short encoders each open and close once.
#[test]
fn every_encoder_moves_what_its_command_buffer_records_into_within_its_bound() {
    /// The size of what `f` returns.
    fn returned<A, R>(_: fn(A) -> R) -> usize {
        std::mem::size_of::<R>()
    }
    /// The size of what `f` takes second.
    fn taken<A, B>(_: fn(A, B)) -> usize {
        std::mem::size_of::<B>()
    }
    /// The size of the field `f` reaches.
    fn field<S, T>(_: impl Fn(&S) -> &T) -> usize {
        std::mem::size_of::<T>()
    }
    let sizes = [
        (
            "what a command buffer records into, as the command buffer keeps it",
            field(|state: &CbState| &state.building),
            8,
        ),
        (
            "what a command buffer records into, as an encoder's close takes it",
            taken(CommandBuffer::close_encoder),
            8,
        ),
        (
            "what a command buffer records into, as an encoder's open returns it",
            returned(CommandBuffer::open_encoder),
            120 + 8,
        ),
        (
            "a compute encoder, as its making returns it",
            std::mem::size_of::<Result<ComputeCommandEncoder, crate::Error>>(),
            464 + 64,
        ),
        (
            "a render encoder, as its making returns it",
            std::mem::size_of::<Result<RenderCommandEncoder, crate::Error>>(),
            2880 + 64,
        ),
        (
            "a blit encoder, as its making returns it",
            std::mem::size_of::<Result<BlitCommandEncoder, crate::Error>>(),
            120 + 64,
        ),
    ];
    let mut past = Vec::new();
    for (name, size, bound) in sizes {
        println!("{name}: {size} bytes, within {bound}");
        if size > bound {
            past.push(format!("{name}: {size} bytes, past {bound}"));
        }
    }
    assert!(
        past.is_empty(),
        "moved at every encoder's open and close: {past:?}"
    );
}

/// A span from a scheduling to a GPU start lies under the GPU spans kept as their union clipped
/// to it, whatever order they came in: overlapping spans count once, one outside it not at all,
/// one of no length is not kept, and past `SPANS_KEPT` spans apart the oldest are no longer kept.
#[test]
fn a_span_counts_the_part_under_the_latest_gpu_spans_once() {
    let mut spans = Spans::new();
    assert_eq!(spans.covered(0, 100), 0);
    for span in [
        (10, 30),
        (20, 40),
        (60, 70),
        (90, 200),
        (50, 50),
        (300, 400),
    ] {
        spans.push(span);
    }
    // [10, 40) once, [60, 70) and [90, 100): 30 + 10 + 10.
    assert_eq!(spans.covered(0, 100), 50);
    assert_eq!(spans.covered(25, 65), 20);
    assert_eq!(spans.covered(40, 60), 0);
    assert_eq!(spans.covered(100, 100), 0);
    // One that joins three into one, out of their order.
    spans.push((65, 95));
    assert_eq!(spans.covered(0, 500), 30 + 140 + 100);
    // One earlier than them all, and one within another.
    spans.push((2, 4));
    spans.push((310, 320));
    assert_eq!(spans.covered(0, 500), 2 + 30 + 140 + 100);
    for at in 0..SPANS_KEPT as u64 {
        spans.push((1_000 + 2 * at, 1_001 + 2 * at));
    }
    assert_eq!(spans.covered(0, 1_000), 0, "the first spans no longer kept");
    let kept = SPANS_KEPT as u64;
    assert_eq!(spans.covered(1_000, 1_000 + 2 * kept), kept);
    spans.push((10, 20));
    assert_eq!(spans.covered(0, 1_000), 0, "one before every span kept");
    assert_eq!(spans.covered(0, 1_000 + 2 * kept), kept);
}

/// A command buffer's span from its GPU end to its handlers splits at the round's host times,
/// the six steps adding up to the span; a step whose later time comes first is 0.
#[test]
fn a_command_buffer_s_span_to_its_handlers_splits_at_the_round_s_steps() {
    let round = Round::at(100, 110, 130, 160);
    let steps = round.steps(90, 175, 200);
    assert_eq!(steps, [10, 10, 20, 30, 15, 25]);
    assert_eq!(steps.iter().sum::<u64>(), 200 - 90);
    let none = Round::at(100, 110, 130, 130);
    assert_eq!(none.steps(120, 140, 150), [0, 10, 20, 0, 10, 10]);
}

/// The stage histograms' bucket edges: under 2 us in bucket 0, from 2^i us to under 2^(i+1) us
/// in bucket i, and from 2^22 us on in the last.
#[test]
fn a_stage_span_lands_in_its_power_of_two_bucket() {
    let us = 1_000;
    assert_eq!(stage_bucket(0), 0);
    assert_eq!(stage_bucket(2 * us - 1), 0);
    assert_eq!(stage_bucket(2 * us), 1);
    assert_eq!(stage_bucket(4 * us - 1), 1);
    assert_eq!(stage_bucket(4 * us), 2);
    assert_eq!(stage_bucket((1 << 21) * us), 21);
    assert_eq!(stage_bucket((1 << 22) * us - 1), 21);
    assert_eq!(stage_bucket((1 << 22) * us), STAGE_BUCKETS - 1);
    assert_eq!(stage_bucket(u64::MAX), STAGE_BUCKETS - 1);
}

/// Bytes copied ahead of a command buffer add to its expected run in proportion: [`COPY_RUN`] of
/// them [`GROUP_RUN`], so no two copies whose bytes pass it go in one group.
#[test]
fn copied_bytes_count_as_a_run_in_proportion() {
    assert_eq!(copied_run(0), 0);
    assert_eq!(copied_run(COPY_RUN), GROUP_RUN);
    assert_eq!(copied_run(COPY_RUN / 4), GROUP_RUN / 4);
    let half = copied_run(COPY_RUN / 2);
    assert!(joins(half, 1, Some(half)), "two halves");
    assert!(
        !joins(half, 1, Some(copied_run(COPY_RUN / 4 * 3))),
        "past it"
    );
    assert!(copied_run(u64::MAX) > GROUP_RUN, "no wrap");
}

/// The group bound's decisions. A command buffer joins a held group only while the members'
/// expected runs and its own, summed, stay within `GROUP_RUN`; one past it goes alone, the group
/// first; one whose queue has no expected run yet goes alone; and a group that holds an unknown
/// run takes no more. At most `UNSEEN_JOINS` join while none of their queue's retires. At the
/// send the bound is tested again, at the run as it then stands: a group past it, or of an
/// unknown run, goes member by member; one member never does.
#[test]
fn a_command_buffer_joins_a_group_only_within_the_bound_tested_again_at_the_send() {
    let ms = 1_000_000;
    assert!(joins(10 * ms, 1, Some(ms)), "within the bound");
    assert!(joins(10 * ms, 1, Some(GROUP_RUN - 10 * ms)), "at the bound");
    assert!(
        !joins(10 * ms, 1, Some(GROUP_RUN - 10 * ms + 1)),
        "past it: alone"
    );
    assert!(!joins(0, 0, None), "an unknown run: alone");
    assert!(
        !joins(u64::MAX, 1, Some(1)),
        "a group holding an unknown run"
    );
    assert!(joins(0, UNSEEN_JOINS - 1, Some(1)), "below the unseen cap");
    assert!(!joins(0, UNSEEN_JOINS, Some(1)), "at the unseen cap");
    assert!(!apart(4, Some(GROUP_RUN / 4)), "within at the send");
    assert!(
        apart(4, Some(GROUP_RUN / 4 + 1)),
        "past it at the send: member by member"
    );
    assert!(apart(2, None), "an unknown run at the send");
    assert!(
        !apart(1, None) && !apart(1, Some(u64::MAX)),
        "one member is one submission"
    );
}

/// A queue's expected GPU run: its first command buffer's run; a longer run raises it at once, a
/// shorter one halves the way toward it, and the "none yet" mark (`u64::MAX`) is never a run.
#[test]
fn a_queues_expected_run_rises_at_once_and_halves_toward_a_shorter_run() {
    assert_eq!(next_run(None, 5_000), 5_000);
    assert_eq!(next_run(Some(10_000), 30_000), 30_000);
    assert_eq!(next_run(Some(30_000), 10_000), 20_000);
    assert_eq!(next_run(Some(20_000), 10_000), 15_000);
    assert_eq!(next_run(None, u64::MAX), u64::MAX - 1);
}

/// A push whose bytes the command buffer already holds from offset 0 records nothing; one that
/// changes any of them records, and keeps the held bytes past its end.
#[test]
fn a_push_of_the_bytes_a_command_buffer_holds_records_nothing() {
    let mut pushed = Pushed::default();
    assert!(pushed.needed(&[1, 2, 3, 4]), "the first push");
    assert!(!pushed.needed(&[1, 2, 3, 4]), "the same bytes again");
    assert!(!pushed.needed(&[1, 2]), "a shorter push of bytes held");
    assert!(pushed.needed(&[1, 9]), "a shorter push that changes one");
    assert!(!pushed.needed(&[1, 9, 3, 4]), "the bytes past it kept");
    assert!(pushed.needed(&[1, 9, 3, 4, 5]), "a longer push");
    assert!(Pushed::default().needed(&[1, 9]), "a new command buffer's");
}

#[test]
fn draws_push_only_words_between_the_first_and_last_change() {
    let mut pushed = Pushed::default();
    let mut push = [0; 20];
    assert_eq!(pushed.draw_range(&push), Some(0..20));
    push[9] = 1;
    assert_eq!(pushed.draw_range(&push), Some(8..12));
    assert_eq!(pushed.draw_range(&push), None);

    push[5] = 2;
    push[14] = 3;
    assert_eq!(pushed.draw_range(&push), Some(4..16));
    assert_eq!(pushed.draw_range(&push), None);

    assert_eq!(pushed.draw_range(&push[..16]), Some(0..16));
    assert_eq!(pushed.draw_range(&push), Some(0..20));
    assert!(pushed.needed(&[1; 8]));
    assert_eq!(pushed.draw_range(&push), Some(0..20));
}

/// For each length to 20 words, the words that changed, one or two of them: the run found is from the
/// first to the last, and the bytes held are the new ones after it.
#[test]
fn a_draw_pushes_from_the_first_word_changed_to_the_last() {
    for words in 1..=20 {
        for first in 0..words {
            for last in first..words {
                let mut push = vec![7; words * 4];
                let mut pushed = Pushed::default();
                assert_eq!(pushed.draw_range(&push), Some(0..words * 4));
                push[first * 4 + 3] = 8;
                push[last * 4] = 9;
                let changed = first * 4..last * 4 + 4;
                assert_eq!(pushed.draw_range(&push), Some(changed), "of {words} words");
                assert_eq!(pushed.draw_range(&push), None, "of {words} words");
            }
        }
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::buffer::BufferObject;
    use crate::coherence::Coherence;
    use crate::device::{lock, Core};
    use crate::floor::{buffer_requirements, choose, host_private, image_types, BelowFloor};
    use crate::memory::{AheadHold, GateAt, IdleClockHold};
    use crate::submit::{HoldAt, GROUP_RUN, IN_FLIGHT, UNSEEN_JOINS};
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::skips::skipped;
    use crate::tests::validation::test_name;
    use crate::{
        host_time, AllocationId, AllocationInfo, Block, BlockMappings, Buffer, CommandBuffer,
        CommandBufferError, CommandBufferStatus, CommandQueue, ComputeCommandEncoder,
        ComputePipelineState, Device, DeviceLoss, DeviceOptions, DispatchType, Error, Fence,
        Gauges, HeapRange, Instance, LoadAction, MemoryClass, Metrics, PixelFormat, Refusal,
        RenderPassDescriptor, SharedEvent, StoreAction, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use ash::vk;
    use metal2vulkan_devtools::waits::{others_cpu, threads, waited, HANGS};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    /// How long a test waits for what must happen.
    pub(crate) const PATIENCE: Duration = Duration::from_secs(60);

    /// Under this, a call given [`PATIENCE`] answered at once: it waited for nothing.
    const AT_ONCE: Duration = Duration::from_secs(5);

    /// The test's second meeting at a barrier a thread of the runtime is parked at, which releases
    /// it: made at [`now`](Self::now), or as the test unwinds, so a failed assertion releases the
    /// thread rather than leaving the device's teardown waiting for it.
    pub(crate) struct Release(Option<Arc<std::sync::Barrier>>);

    impl Release {
        /// The release of the thread parked at `park`, once the test has met it there once.
        pub(crate) fn of(park: &Arc<std::sync::Barrier>) -> Release {
            Release(Some(Arc::clone(park)))
        }

        pub(crate) fn now(&mut self) {
            if let Some(park) = self.0.take() {
                park.wait();
            }
        }
    }

    impl Drop for Release {
        fn drop(&mut self) {
            self.now();
        }
    }

    /// Parks the submit thread in the pass it is in (`GateAt::Submitting`), with a command buffer
    /// of a queue of its own closed and not yet submitted, until what is answered beside that
    /// command buffer drops: it looks at what is committed next only then, and takes in nothing
    /// that completed since the pass began.
    pub(crate) fn park_submits(device: &Device) -> (CommandBuffer, mpsc::Sender<()>) {
        let gate = || {
            let ((arrived, arrives), (go, goes)) = (mpsc::channel(), mpsc::channel());
            (device.core().pool).gate(GateAt::Submitting, (arrived, goes));
            (arrives, go)
        };
        let parker = queue(device).command_buffer().expect("a command buffer");
        (parker.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
        let mut held = gate();
        parker.commit().expect("a commit");
        loop {
            (held.0.recv_timeout(PATIENCE)).expect("the submit thread at its gate");
            if parker.status() == CommandBufferStatus::Scheduled {
                return (parker, held.1);
            }
            // One committed before it, whose pass goes on as the gate it met drops.
            held = gate();
        }
    }

    /// Resumes the submit thread as it drops (`Work::resume`): a test that paused it
    /// (`Work::pause`) lets it go however the test ends, so a call that waits on a submission
    /// returns, rather than leaving the test's scope or the device's teardown waiting for it.
    pub(crate) struct Resume<'a>(pub(crate) &'a crate::submit::Work);

    impl Drop for Resume<'_> {
        fn drop(&mut self) {
            self.0.resume();
        }
    }

    /// Sets the flag as it drops. A `thread::scope` whose threads run until a flag is set makes one
    /// before it checks anything: a check that fails there then ends them and the test, where the
    /// scope would wait for them without end.
    pub(crate) struct Ends<'a>(pub(crate) &'a AtomicBool);

    impl Drop for Ends<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// `n` of the device's events (`crate::memory::Pool::event`), as `n` command buffers committed
    /// count them: the idle rule's count (`crate::memory::IDLE_EVENTS`).
    pub(crate) fn pass_events(device: &Device, n: u64) {
        for _ in 0..n {
            device.core().pool.event(crate::host_time());
        }
    }

    /// Waits until `done`, for [`PATIENCE`] and as long after it as this process's other threads
    /// still work ([`waited`]): a CPU device's work is theirs, and a loaded host holds it up.
    #[track_caller]
    pub(crate) fn within(what: &str, mut done: impl FnMut() -> bool) {
        let (began, cpu) = (Instant::now(), others_cpu());
        let came = waited((PATIENCE, HANGS), others_cpu, |silent| {
            let deadline = Instant::now() + silent;
            while !done() {
                if Instant::now() >= deadline {
                    return None;
                }
                thread::sleep(Duration::from_millis(1));
            }
            Some(())
        });
        if came.is_none() {
            let worked = (others_cpu().zip(cpu)).map(|(now, cpu)| now.saturating_sub(cpu));
            panic!(
                "timed out waiting for {what}: in {:?} the other threads worked for {worked:?}; now: {}",
                began.elapsed(),
                threads()
            );
        }
    }

    /// The pool held with a wholly free unit in each class ([`stocked`]), until its holds drop.
    /// A test that needs the makes ahead of need to go on keeps its `clock` alone.
    pub(crate) struct Stocked<'a> {
        /// The idle clock: the device is never quiet, and what becomes idle stays.
        pub(crate) clock: IdleClockHold<'a>,
        /// The block-maker thread's makes ahead of need.
        pub(crate) ahead: AheadHold<'a>,
    }

    /// Waits until the device made its internals and holds a wholly free unit of each class, and
    /// holds the pool there, so its allocations move only with the test's own calls.
    ///
    /// The idle clock is held first. A device that holds no block, quiet for a second, gives back
    /// each class's unit and makes no other before its next event, so a wait for the units with
    /// the clock running never ends on a host that runs the test or the block-maker thread a
    /// second late. A class whose make failed (a card whose memory others hold) gets none before
    /// its next take, so a failed make is tried again.
    pub(crate) fn stocked(core: &Core) -> Stocked<'_> {
        let pool = &core.pool;
        pool.await_internals();
        let clock = pool.hold_idle_clock();
        within("a wholly free unit in each class", || {
            pool.retry_failed();
            pool.await_pass();
            pool.stocked(MemoryClass::Private) && pool.stocked(MemoryClass::Shared)
        });
        let ahead = pool.hold_ahead();
        Stocked { clock, ahead }
    }

    /// Opens each device of the cfg's kind, under the validation layer, waits for the block-maker
    /// thread's first work and the cache thread's (the pipeline cache's seed), runs `body`, which
    /// drops the device, and checks that every gauge reaches zero.
    pub(crate) fn each_device(body: impl FnMut(&str, &Instance, Device)) {
        let instance = crate::tests::validation::instance(&[]);
        on_each_device(&instance, body);
    }

    /// The options of a device whose idle clock is held from its making
    /// (`DeviceOptions::idle_clock_held`), for a test that counts what its pool made or freed.
    pub(crate) fn idle_clock_held() -> DeviceOptions {
        DeviceOptions {
            idle_clock_held: true,
            ..DeviceOptions::default()
        }
    }

    /// [`each_device`] with `options` for each device.
    pub(crate) fn each_device_with(
        options: impl Fn() -> DeviceOptions,
        body: impl FnMut(&str, &Instance, Device),
    ) {
        let instance = crate::tests::validation::instance(&[]);
        open_each_device(&instance, options, body);
    }

    /// [`each_device`], for a test whose work a Managed buffer's form decides: each device runs
    /// `body` in its own form, then, where it keeps one copy of a Managed buffer
    /// (`Device::has_unified_memory` true: an integrated GPU or a CPU device), once more opened
    /// through the two-copy view (`DeviceOptions::two_copies`), where it keeps a device copy as
    /// a discrete GPU does and `has_unified_memory` answers false. The second run's name is the
    /// device's with ", two copies" after it.
    pub(crate) fn each_device_in_both_forms(body: impl FnMut(&str, &Instance, Device)) {
        each_device_in_both_forms_with(DeviceOptions::default, body);
    }

    /// [`each_device_in_both_forms`] with `options` for each device, the two-copy view's run
    /// opened with them too.
    pub(crate) fn each_device_in_both_forms_with(
        options: impl Fn() -> DeviceOptions,
        mut body: impl FnMut(&str, &Instance, Device),
    ) {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device =
                Device::new(physical, options()).unwrap_or_else(|error| panic!("{name}: {error}"));
            let unified = device.has_unified_memory();
            run_settled(&instance, name, device, &mut body);
            if !unified {
                continue;
            }
            let view = DeviceOptions {
                two_copies: true,
                ..options()
            };
            let device =
                Device::new(physical, view).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(!device.has_unified_memory(), "{name}: two copies");
            let name = format!("{name}, two copies");
            run_settled(&instance, &name, device, &mut body);
        }
    }

    /// [`each_device`], for a test of the GPU times, which a device places in one of two forms
    /// (`times::Calibration`): [`each_device_and_without`] the clock calibration extensions, whose
    /// view pairs its clocks at completions.
    pub(crate) fn each_device_in_both_time_forms(body: impl FnMut(&str, &Instance, Device)) {
        each_device_and_without(Without::Calibration, body);
    }

    /// What a device test's second run of a device goes without ([`each_device_and_without`]):
    /// optional extensions, through the view of a device that lists none of them
    /// (`DeviceOptions::without`), or an optional feature, through that of one that does not report
    /// it (`DeviceOptions::reported`).
    #[derive(Clone, Copy)]
    pub(crate) enum Without {
        /// The clock calibration extensions (`floor::CALIBRATED_TIMESTAMP_EXTENSIONS`): the
        /// device places GPU times by its completions (`times::Calibration`).
        Calibration,
        /// `VK_EXT_shader_stencil_export`: the device takes a fragment function's `[[stencil]]`
        /// output through a colour (`crate::stencil_values`).
        StencilExport,
        /// `VK_EXT_attachment_feedback_loop_layout`: the device renders through render pass
        /// objects, and a draw reads an attachment of its pass in place through its input
        /// attachment, or through a copy (`crate::render_pass`).
        FeedbackLoop,
        /// `VK_EXT_device_generated_commands`: the device runs an indirect command buffer's
        /// commands as multi-draws over their records (`crate::indirect::Form::Draws`).
        GeneratedCommands,
        /// `VK_EXT_primitive_restart_index`: an encoder refuses a restart index of its own.
        RestartIndex,
        /// `VK_EXT_primitive_topology_list_restart`: an encoder refuses an index that lists restart at.
        ListRestart,
        /// `VK_EXT_depth_clip_control`: a pass in OpenGL mode is refused.
        DepthClipControl,
        /// `wideLines`: every line draws 1 pixel wide.
        WideLines,
        /// `fillModeNonSolid`: the triangle fill mode `Lines` is refused, and the one of raw value
        /// 2 fills.
        NonSolid,
        /// `VK_EXT_provoking_vertex`: an encoder refuses the last provoking vertex.
        ProvokingVertex,
    }

    impl Without {
        /// The extensions the view leaves out.
        fn extensions(self) -> &'static [&'static std::ffi::CStr] {
            const STENCIL_EXPORT: &[&std::ffi::CStr] = &[ash::ext::shader_stencil_export::NAME];
            const FEEDBACK_LOOP: &[&std::ffi::CStr] =
                &[ash::ext::attachment_feedback_loop_layout::NAME];
            match self {
                Without::ProvokingVertex => crate::floor::PROVOKING_VERTEX_EXTENSIONS,
                Without::Calibration => &crate::floor::CALIBRATED_TIMESTAMP_EXTENSIONS,
                Without::StencilExport => STENCIL_EXPORT,
                Without::FeedbackLoop => FEEDBACK_LOOP,
                Without::GeneratedCommands => &[crate::dgc::NAME],
                Without::WideLines | Without::NonSolid => &[],
                Without::RestartIndex => crate::floor::RESTART_INDEX_EXTENSIONS,
                Without::ListRestart => crate::floor::LIST_RESTART_EXTENSIONS,
                Without::DepthClipControl => crate::floor::DEPTH_CLIP_CONTROL_EXTENSIONS,
            }
        }

        /// What opens a device as the view.
        fn options(self) -> DeviceOptions {
            fn narrow(features: &mut crate::floor::Features) {
                features.core.wide_lines = ash::vk::FALSE;
            }
            fn solid(features: &mut crate::floor::Features) {
                features.core.fill_mode_non_solid = ash::vk::FALSE;
            }
            let reported: Option<fn(&mut crate::floor::Features)> = match self {
                Without::WideLines => Some(narrow),
                Without::NonSolid => Some(solid),
                _ => None,
            };
            DeviceOptions {
                without: self.extensions(),
                reported,
                ..DeviceOptions::default()
            }
        }

        /// What the view's run's name has after the device's.
        fn named(self) -> &'static str {
            match self {
                Without::Calibration => ", without calibration",
                Without::StencilExport => ", without stencil export",
                Without::FeedbackLoop => ", without the feedback loop",
                Without::GeneratedCommands => ", without generated commands",
                Without::RestartIndex => ", without a restart index",
                Without::ListRestart => ", without a restart in lists",
                Without::DepthClipControl => ", without a depth clip control",
                Without::WideLines => ", without wide lines",
                Without::NonSolid => ", without fill modes",
                Without::ProvokingVertex => ", without the last provoking vertex",
            }
        }

        /// Whether `device` enabled one of the extensions, or the feature.
        fn took(self, device: &Device) -> bool {
            let capabilities = &device.core().capabilities;
            match self {
                Without::WideLines => return capabilities.wide_lines,
                Without::NonSolid => {
                    return capabilities.features.core.fill_mode_non_solid == ash::vk::TRUE
                }
                _ => {}
            }
            (device.extensions().iter()).any(|name| self.extensions().contains(&name.as_c_str()))
        }
    }

    /// [`each_device`], for a test whose work an optional extension's or feature's form decides:
    /// each device runs `body` in its own form, then, where its device creation enabled one of
    /// `without`'s, once more opened through the view of a device without them
    /// ([`Without::options`]). The second run's name is the device's with
    /// [`Without::named`]'s words after it.
    pub(crate) fn each_device_and_without(
        without: Without,
        mut body: impl FnMut(&str, &Instance, Device),
    ) {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let took = without.took(&device);
            run_settled(&instance, name, device, &mut body);
            if !took {
                continue;
            }
            let device = Device::new(physical, without.options())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let name = format!("{name}{}", without.named());
            assert!(!without.took(&device), "{name}: the view enabled one");
            run_settled(&instance, &name, device, &mut body);
        }
    }

    /// What a test opens each device with ([`each_device_with`]).
    pub(crate) type Options = fn() -> DeviceOptions;

    /// The options of a device whose translator reads a `maxPushConstantsSize` of 128, Vulkan's
    /// least, in place of the device's own (`DeviceOptions::described`): its push window and its
    /// pipeline layout's push range are 128 bytes. No lab device reports under 256, so a test runs
    /// the 128-byte window on each device this way.
    pub(crate) fn push_window_128() -> DeviceOptions {
        DeviceOptions {
            described: Some(|mut description| {
                description.limits.max_push_constants_size = 128;
                description
            }),
            ..DeviceOptions::default()
        }
    }

    /// [`each_device`] on `instance`.
    pub(crate) fn on_each_device(instance: &Instance, body: impl FnMut(&str, &Instance, Device)) {
        open_each_device(instance, DeviceOptions::default, body);
    }

    /// [`each_device_with`] on `instance`.
    pub(crate) fn open_each_device(
        instance: &Instance,
        options: impl Fn() -> DeviceOptions,
        mut body: impl FnMut(&str, &Instance, Device),
    ) {
        let devices = devices_of_the_cfgs_kind(instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device =
                Device::new(physical, options()).unwrap_or_else(|error| panic!("{name}: {error}"));
            run_settled(instance, name, device, &mut body);
        }
    }

    /// Each device of the cfg's kind, read through the memory view of the refused device's shape
    /// ([`cached_types_incoherent`]), decided by the floor's choice over the view
    /// (`floor::choose`), with the buffer bits a device made with no view answers. Where the
    /// choice refuses, as it does a device whose one host-visible, host-cached buffer type also
    /// holds the parameter ring, the device's make through the view is refused with exactly that
    /// choice's refusal, which is printed. Where it chooses, the device opens through the view
    /// with the chosen types and `body` runs on it as in [`each_device_with`], given the viewed
    /// memory properties.
    pub(crate) fn each_device_under_the_view(
        mut body: impl FnMut(&str, &Instance, Device, &vk::PhysicalDeviceMemoryProperties),
    ) {
        let instance = crate::tests::validation::instance(&[]);
        let (_, vk_instance) = instance.raw();
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // SAFETY: the device is live, made with the floor's features.
            let usable = unsafe { buffer_requirements(device.raw().device) }.memory_type_bits;
            drop(device);
            // SAFETY: `physical` is one of the instance's.
            let mut memory =
                unsafe { vk_instance.get_physical_device_memory_properties(physical.raw()) };
            cached_types_incoherent(&mut memory);
            let view = DeviceOptions {
                memory: Some(cached_types_incoherent),
                ..DeviceOptions::default()
            };
            match (choose(&memory, usable), Device::new(physical, view)) {
                (Ok(types), Ok(device)) => {
                    let (raw, core) = (device.raw(), device.core());
                    let kinds = || {
                        // SAFETY: the device is live, its exports its own.
                        unsafe {
                            image_types(
                                raw.instance,
                                raw.physical_device,
                                raw.device,
                                &core.exports,
                            )
                        }
                    };
                    let types = host_private(&memory, types, device.has_unified_memory(), kinds);
                    assert_eq!(device.memory_types(), types, "{name}");
                    run_settled(&instance, name, device, |name, instance, device| {
                        body(name, instance, device, &memory)
                    });
                }
                (Err(missing), Err(Error::BelowFloor(below))) => {
                    assert_eq!(below, BelowFloor { missing }, "{name}");
                    println!("{name} under the view: {}", Error::BelowFloor(below));
                }
                (chosen, Err(error)) => panic!("{name}: {error}, where the floor chose {chosen:?}"),
                (chosen, Ok(_)) => panic!("{name}: made, where the floor chose {chosen:?}"),
            }
        }
    }

    /// A memory view (`DeviceOptions::memory`) of the shape of a device the floor refused, a Meteor
    /// Lake GPU under Mesa's Intel driver and the i915 kernel driver: `HOST_COHERENT` is taken from
    /// every type that is host-visible, host-coherent and host-cached, so no type is both cached
    /// and coherent; every other type keeps its flags.
    ///
    /// The tests reach it through two doors alone: a device opens through it only in
    /// [`each_device_under_the_view`], as the floor's choice over the view decides; and [`viewed`]
    /// reads a device's types through it. A whole test run reads every device's types so through
    /// devtools' driver shim `cached_types_incoherent_icd` (docs/VALIDATION.md).
    fn cached_types_incoherent(memory: &mut vk::PhysicalDeviceMemoryProperties) {
        use ash::vk::MemoryPropertyFlags as F;
        let all = F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED;
        let count = memory.memory_type_count as usize;
        for kind in &mut memory.memory_types[..count] {
            if kind.property_flags.contains(all) {
                kind.property_flags &= !F::HOST_COHERENT;
            }
        }
    }

    /// `memory` read through the refused device's view ([`cached_types_incoherent`]): the types a
    /// device made through devtools' `cached_types_incoherent_icd` reads.
    pub(crate) fn viewed(
        mut memory: vk::PhysicalDeviceMemoryProperties,
    ) -> vk::PhysicalDeviceMemoryProperties {
        cached_types_incoherent(&mut memory);
        memory
    }

    /// The coherence state `device` would hold if its Shared type were not host-coherent, as
    /// [`viewed`] reads it, with atoms of 64 bytes: what a command buffer given it
    /// (`Building::hold_coherence_for_test`) records is what one of such a device does.
    pub(crate) fn not_coherent(instance: &Instance, device: &Device) -> Coherence {
        let (_, vk_instance) = instance.raw();
        let physical = device.raw().physical_device;
        // SAFETY: the device's physical device is one of the instance's.
        let memory = unsafe { vk_instance.get_physical_device_memory_properties(physical) };
        (Coherence::of(&viewed(memory), device.memory_types(), 64))
            .expect("the view leaves the Shared type not coherent")
    }

    /// Runs `body` on `device` of `instance`, just made, once the block-maker thread's first work
    /// and the reaper's are done, then checks, once `body` has dropped it, that every gauge reaches
    /// zero, that no wait of the completion thread ran behind the counter it had read
    /// (`Metrics::waits_behind_counter`) and, on a device not lost meanwhile, that no pair of
    /// timestamps read as not available (`readback::timestamps`), and prints the forms it ran in
    /// under the test's name. A lost device's may: work it never ran wrote no timestamps, and the
    /// completion thread learns of such a loss by reading them (`crate::complete`).
    fn run_settled(
        instance: &Instance,
        name: &str,
        device: Device,
        body: impl FnOnce(&str, &Instance, Device),
    ) {
        // The block-maker thread's first work done, so a body's counts start from a device that
        // holds its fixed-size internals.
        device.core().pool.await_internals();
        // And the cache thread's first work: the seed makes the pipeline cache and sets
        // `pipeline_cache_bytes` (`Caches::seed`), after `Device::new` returns, so a body that
        // compares the gauges across its work starts from settled ones.
        within("the seed", || device.core().caches.is_seeded());
        let counters = device.counters();
        // The form the device places GPU times in, for a leg that names which clock calibration
        // extension each card's device took.
        let clock = match &device.core().calibrated {
            Some(calibrated) => calibrated.name().to_string_lossy().into_owned(),
            None => "completion pairings".to_owned(),
        };
        let lost = Arc::clone(&device.core().stands.lost);
        let calls = Arc::clone(&device.core().submit_calls);
        body(name, instance, device);
        within("the teardown", || counters.gauges() == Gauges::default());
        assert_eq!(calls.recording(), 0, "{name}: command buffers recording");
        let metrics = counters.metrics();
        assert_eq!(
            metrics.waits_behind_counter, 0,
            "{name}: waits behind the counter"
        );
        assert!(
            metrics.stamps_not_available == 0 || lost.load(Ordering::SeqCst),
            "{name}: {} pairs of timestamps read as not available on a device not lost",
            metrics.stamps_not_available
        );
        let test = test_name();
        let (calibrations, pairings) = (metrics.calibrations, metrics.completion_pairings);
        println!(
            "M2V-TIMES {test} {name}: GPU times by {clock}: {calibrations} calibrations, \
             {pairings} completion pairings"
        );
    }

    /// Buffers of 256 bytes in one Shared block, each zeroed.
    pub(crate) struct Arena {
        device: Device,
        block: Block,
        next: u64,
    }

    impl Arena {
        pub(crate) fn new(device: &Device) -> Arena {
            let block = device
                .take_block(MemoryClass::Shared, 1)
                .expect("a Shared block");
            Arena {
                device: device.clone(),
                block,
                next: 0,
            }
        }

        pub(crate) fn buffer(&mut self) -> Buffer {
            let buffer = self
                .device
                .new_buffer(self.block.id, self.next, 256, Some(0))
                .expect("a buffer");
            self.next += 256;
            buffer
        }
    }

    /// Records a fill of `buffer` with `word`, keeping its block.
    pub(crate) fn fill(command_buffer: &CommandBuffer, buffer: &Buffer, word: u32) {
        try_fill(command_buffer, buffer, word).expect("a fill");
    }

    /// [`fill`], with its answer.
    fn try_fill(command_buffer: &CommandBuffer, buffer: &Buffer, word: u32) -> Result<(), Error> {
        let (target, offset) = buffer.device_range();
        let size = buffer.length();
        command_buffer.record_for_test(&[buffer], |device, command| {
            // SAFETY: the command buffer is recording; the range is the buffer's, in whole
            // words.
            unsafe { device.cmd_fill_buffer(command, target, offset, size, word) };
        })
    }

    /// A buffer's first word, as the host reads it.
    pub(crate) fn word(buffer: &Buffer) -> u32 {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive and at least 4 bytes long.
        unsafe { contents.cast::<u32>().as_ptr().read_volatile() }
    }

    /// Waits for a command buffer to complete or end, and for its handlers.
    pub(crate) fn finished(name: &str, command_buffer: &CommandBuffer) {
        within(name, || {
            matches!(
                command_buffer.status(),
                CommandBufferStatus::Completed | CommandBufferStatus::Error
            )
        });
        command_buffer
            .wait_until_completed()
            .expect("a wait outside a scheduled handler");
    }

    /// `command_buffer` committed and complete with no error.
    #[track_caller]
    pub(crate) fn ran(name: &str, command_buffer: &CommandBuffer) {
        command_buffer.commit().expect("a commit");
        finished(name, command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// One compute encoder of `state` in a command buffer of its own on `queue`: `encode` binds and
    /// dispatches, every call of it answers without an error, and the command buffer [`ran`].
    #[track_caller]
    pub(crate) fn dispatched_on(
        name: &str,
        queue: &CommandQueue,
        state: &ComputePipelineState,
        encode: impl FnOnce(&mut ComputeCommandEncoder) -> Result<(), Error>,
    ) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        (encoder.set_compute_pipeline_state(state))
            .and_then(|()| encode(&mut encoder))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
    }

    /// [`dispatched_on`] a queue of its own.
    #[track_caller]
    pub(crate) fn dispatched(
        name: &str,
        device: &Device,
        state: &ComputePipelineState,
        encode: impl FnOnce(&mut ComputeCommandEncoder) -> Result<(), Error>,
    ) {
        let queue = device.new_command_queue(1).expect("a queue");
        dispatched_on(name, &queue, state, encode);
    }

    /// A Private block of `len` bytes or more, and a heap over its first `len`.
    #[track_caller]
    pub(crate) fn private_heap_of(name: &str, device: &Device, len: u64) -> (Block, HeapRange) {
        let block = (device.take_block(MemoryClass::Private, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let heap = HeapRange {
            block: block.id,
            offset: 0,
            len,
        };
        (block, heap)
    }

    /// A Private block, and a heap over all of it.
    #[track_caller]
    pub(crate) fn private_heap(name: &str, device: &Device) -> (Block, HeapRange) {
        private_heap_of(name, device, MemoryClass::Private.block_len())
    }

    /// A log the handlers write to.
    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<String>>>);

    impl Log {
        fn push(&self, line: impl Into<String>) {
            lock(&self.0).push(line.into());
        }

        fn lines(&self) -> Vec<String> {
            lock(&self.0).clone()
        }

        /// Adds handlers that log `label`'s scheduling and completion, with the status each sees.
        fn handlers(&self, label: &str, command_buffer: &CommandBuffer) {
            let (log, scheduled) = (self.clone(), format!("{label} scheduled"));
            command_buffer
                .add_scheduled_handler(move |cb| log.push(format!("{scheduled} {:?}", cb.status())))
                .expect("a scheduled handler");
            let (log, completed) = (self.clone(), format!("{label} completed"));
            command_buffer
                .add_completed_handler(move |cb| {
                    log.push(format!("{completed} {:?} {:?}", cb.status(), cb.error()))
                })
                .expect("a completed handler");
        }
    }

    /// A body of [`each_device`] starts once the cache thread has seeded the device's pipeline
    /// cache, which sets `pipeline_cache_bytes` after `Device::new` returns: with the seed made to
    /// wait 200 ms at its start, the body still finds it done, so the gauges it reads first are the
    /// ones its work starts from (an import refused under AMD's open driver read 0, then 52).
    #[test]
    fn every_device_body_starts_once_the_pipeline_cache_is_seeded() {
        let delayed = || {
            crate::cache::Caches::delay_next_seed(Duration::from_millis(200));
            DeviceOptions::default()
        };
        each_device_with(delayed, |name, _, device| {
            let caches = &device.core().caches;
            assert!(caches.is_seeded(), "{name}: the body began before the seed");
            let bytes = device.counters().gauges().pipeline_cache_bytes;
            thread::sleep(Duration::from_millis(50));
            assert_eq!(
                device.counters().gauges().pipeline_cache_bytes,
                bytes,
                "{name}: the seed's gauge"
            );
        });
    }

    /// The completion thread's host wait with a timeout of 0, which every retirement rests on
    /// (`complete::reached_by_wait`), reports the progress value the semaphore holds as reached,
    /// and a value no submission has yet signalled as not reached, at once.
    #[test]
    fn every_device_tells_a_reached_progress_value_from_one_to_come_without_blocking() {
        each_device(|name, _, device| {
            let core = Arc::clone(device.core());
            let progress = core.done.progress;
            // SAFETY: the progress semaphore is the device's.
            let held = unsafe { core.device.get_semaphore_counter_value(progress) }
                .unwrap_or_else(|error| panic!("{name}: the progress counter: {error}"));
            let wait = |value| crate::complete::reached_by_wait(&core, value);
            assert_eq!(
                wait(held),
                Ok(true),
                "{name}: the value the semaphore holds"
            );
            // Far past any value the device's own work signals while the test runs.
            let to_come = held + (1 << 32);
            let started = Instant::now();
            assert_eq!(wait(to_come), Ok(false), "{name}: a value to come");
            assert!(
                started.elapsed() < PATIENCE,
                "{name}: the wait for a value to come took {:?}",
                started.elapsed()
            );
        });
    }

    /// With a blit, a compute or a render encoder open, a command buffer takes handlers and an
    /// enqueue, as plain Metal's does and its debug layer lets it (an Apple M3 Max, macOS 27.0.1:
    /// `addScheduledHandler:` and `addCompletedHandler:` with each kind open ran in the order
    /// added, ahead of a completed handler added after `endEncoding`, and `enqueue` read
    /// `Enqueued`, each with the status `Completed` and no error at the end). A commit there stays
    /// refused, as does a handler after the commit; and a command buffer dropped uncommitted drops
    /// its handlers uncalled.
    #[test]
    fn every_device_takes_handlers_and_an_enqueue_with_an_encoder_open() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let queue = device.new_command_queue(8).expect("a queue");
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let color = device.new_texture_for_views(&d).expect("a texture");
            let mut pass = RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(color);
            pass.color_attachments[0].load_action = LoadAction::Clear;
            pass.color_attachments[0].store_action = StoreAction::Store;
            for kind in ["blit", "compute", "render"] {
                let target = arena.buffer();
                let log = Log::default();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let open = || {
                    log.handlers("open", &command_buffer);
                    let submitted = log.clone();
                    command_buffer
                        .add_submitted_handler(move |_| submitted.push("open submitted"))
                        .expect("a submitted handler");
                    command_buffer.enqueue().expect("an enqueue");
                    assert_eq!(
                        command_buffer.status(),
                        CommandBufferStatus::Enqueued,
                        "{name}: {kind}"
                    );
                    assert!(
                        matches!(
                            command_buffer.commit(),
                            Err(Error::Refused(Refusal::EncoderOpen))
                        ),
                        "{name}: {kind}: a commit"
                    );
                };
                match kind {
                    "blit" => {
                        let mut encoder =
                            command_buffer.blit_command_encoder().expect("an encoder");
                        open();
                        (encoder.fill_buffer(&target, 0..target.length(), 0x5a)).expect("a fill");
                        encoder.end_encoding();
                    }
                    "compute" => {
                        let encoder = (command_buffer
                            .compute_command_encoder(DispatchType::Serial))
                        .expect("an encoder");
                        open();
                        encoder.end_encoding();
                    }
                    _ => {
                        let encoder =
                            (command_buffer.render_command_encoder(&pass)).expect("a pass");
                        open();
                        encoder.end_encoding();
                    }
                }
                let ended = log.clone();
                command_buffer
                    .add_completed_handler(move |_| ended.push("ended completed"))
                    .expect("a completed handler");
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                // The scheduled handler and the submitted one run on two threads.
                let mut lines = log.lines();
                lines[..2].sort_unstable();
                assert_eq!(
                    lines,
                    [
                        "open scheduled Scheduled",
                        "open submitted",
                        "open completed Completed None",
                        "ended completed"
                    ],
                    "{name}: {kind}"
                );
                if kind == "blit" {
                    assert_eq!(word(&target), 0x5a5a_5a5a, "{name}: the fill ran");
                }
                assert!(
                    matches!(
                        command_buffer.add_completed_handler(|_| {}),
                        Err(Error::Refused(Refusal::Committed))
                    ),
                    "{name}: {kind}: a handler after the commit"
                );
            }
            let log = Log::default();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = command_buffer.blit_command_encoder().expect("an encoder");
            log.handlers("dropped", &command_buffer);
            encoder.end_encoding();
            drop(command_buffer);
            assert_eq!(Arc::strong_count(&log.0), 1, "{name}: its handlers dropped");
            assert_eq!(log.lines(), Vec::<String>::new(), "{name}: uncalled");
            println!("{name}: handlers and an enqueue taken with each encoder open");
        });
    }

    /// A command buffer goes through Metal's states, runs its handlers in order, and runs
    /// its commands; a queue keeps enqueue order and bounds its command buffers;
    /// Metal's refusals.
    #[test]
    fn every_device_runs_command_buffers_through_their_states_and_handlers() {
        each_device(|name, instance, device| {
            let mut arena = Arena::new(&device);
            let (a, b) = (arena.buffer(), arena.buffer());
            let queue = device.new_command_queue(64).expect("a queue");
            let log = Log::default();
            let before = device.counters().metrics();

            let first = queue.command_buffer().expect("a command buffer");
            assert_eq!(first.status(), CommandBufferStatus::NotEnqueued);
            fill(&first, &a, 0x11);
            log.handlers("first", &first);
            first.enqueue().expect("an enqueue");
            first.enqueue().expect("a second enqueue changes nothing");
            assert_eq!(first.status(), CommandBufferStatus::Enqueued);
            // Committed first, the second waits behind the first, enqueued before it.
            let second = queue.command_buffer().expect("a command buffer");
            fill(&second, &b, 0x22);
            log.handlers("second", &second);
            second.commit().expect("a commit");
            thread::sleep(Duration::from_millis(50));
            assert_eq!(second.status(), CommandBufferStatus::Committed, "{name}");
            first.commit().expect("a commit");
            finished(name, &second);
            assert_eq!(first.status(), CommandBufferStatus::Completed, "{name}");
            assert_eq!(
                (second.status(), second.error()),
                (CommandBufferStatus::Completed, None)
            );
            assert_eq!((word(&a), word(&b)), (0x11, 0x22), "{name}");
            let lines = log.lines();
            let at = |line: &str| {
                lines
                    .iter()
                    .position(|logged| logged == line)
                    .unwrap_or_else(|| panic!("{name}: no {line:?} in {lines:?}"))
            };
            assert_eq!(lines.len(), 4, "{name}: {lines:?}");
            assert!(at("first scheduled Scheduled") < at("first completed Completed None"));
            assert!(at("second scheduled Scheduled") < at("second completed Completed None"));
            assert!(at("first completed Completed None") < at("second completed Completed None"));
            let after = device.counters().metrics();
            // Each segment with commands has one barrier, at its end.
            assert_eq!(after.barriers - before.barriers, 2, "{name}");
            assert!(after.submissions > before.submissions, "{name}");

            // After commit, Metal refuses.
            let refused = |result: Result<(), Error>| {
                matches!(result, Err(Error::Refused(Refusal::Committed)))
            };
            let event = device.new_event().expect("an event");
            assert!(refused(first.commit()), "{name}");
            assert!(refused(first.enqueue()), "{name}");
            assert!(refused(first.add_completed_handler(|_| {})), "{name}");
            assert!(refused(first.add_scheduled_handler(|_| {})), "{name}");
            assert!(refused(first.encode_signal_event(&event, 1)), "{name}");
            assert!(refused(first.encode_wait_for_event(&event, 1)), "{name}");
            assert!(matches!(
                device.new_command_queue(0),
                Err(Error::Refused(Refusal::NoCommandBuffers))
            ));

            // A queue of one: the next command buffer waits until the first retires.
            let single = device.new_command_queue(1).expect("a queue");
            let held = single.command_buffer().expect("a command buffer");
            let (sent, received) = mpsc::channel();
            let waiter = {
                let single = single.clone();
                thread::spawn(move || {
                    let next = single.command_buffer().expect("a command buffer");
                    sent.send(()).expect("a send");
                    next
                })
            };
            assert!(received.recv_timeout(Duration::from_millis(50)).is_err());
            held.commit().expect("a commit");
            received.recv_timeout(PATIENCE).expect("room in the queue");
            drop(waiter.join().expect("the waiter"));

            // Another device's event is refused.
            let other = Device::new(&physical_of(instance, &device), DeviceOptions::default())
                .expect("a second device");
            let foreign = other.new_event().expect("an event");
            let local = queue.command_buffer().expect("a command buffer");
            for result in [
                local.encode_signal_event(&foreign, 1),
                local.encode_wait_for_event(&foreign, 1),
            ] {
                assert!(matches!(result, Err(Error::Refused(Refusal::OtherDevice))));
            }
            drop((local, foreign, other));
            drop((a, b, arena, queue, single, event, device));
        });
    }

    /// A queue of a maximum far past 64 keeps the emptied records of at most 64 of its retired
    /// command buffers for its next ones: of 100 live at once then completed, and of 100 dropped
    /// uncommitted. The next command buffers take those kept, and a queue of 64 keeps one for each
    /// place.
    #[test]
    fn every_device_keeps_the_records_of_64_retired_command_buffers_a_queue() {
        each_device(|name, _, device| {
            for (max, live) in [(u32::MAX, 100), (64, 64)] {
                let queue = device.new_command_queue(max).expect("a queue");
                for commits in [true, false] {
                    let what = format!("{name}, a maximum of {max}, committed: {commits}");
                    let made: Vec<_> = (0..live)
                        .map(|_| queue.command_buffer().expect("a command buffer"))
                        .collect();
                    assert_eq!(queue.live_for_test(), (live, 0), "{what}: all live");
                    if commits {
                        for command_buffer in &made {
                            command_buffer.commit().expect("a commit");
                        }
                        for command_buffer in &made {
                            finished(&what, command_buffer);
                        }
                    }
                    drop(made);
                    within(&what, || queue.live_for_test().0 == 0);
                    assert_eq!(queue.live_for_test(), (0, 64), "{what}: records kept");
                }
            }
        });
    }

    /// A command buffer made and enqueued beforehand, encoded on another thread and committed after
    /// the one enqueued behind it: two command buffers made and enqueued in order on one thread,
    /// the second encoded and committed there, then the first encoded and committed on a second
    /// thread. The second waits behind the first until the first is committed, they complete in
    /// enqueue order, and each has its own status, handlers and GPU times.
    #[test]
    fn every_device_runs_enqueued_command_buffers_in_enqueue_order_across_threads() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b) = (arena.buffer(), arena.buffer());
            let queue = queue(&device);
            let log = Log::default();
            let first = queue.command_buffer().expect("a command buffer");
            let second = queue.command_buffer().expect("a command buffer");
            first.enqueue().expect("an enqueue");
            second.enqueue().expect("an enqueue");
            log.handlers("first", &first);
            log.handlers("second", &second);
            fill(&second, &b, 2);
            second.commit().expect("a commit");
            thread::sleep(Duration::from_millis(50));
            assert_eq!(
                (first.status(), second.status()),
                (
                    CommandBufferStatus::Enqueued,
                    CommandBufferStatus::Committed
                ),
                "{name}: the second waits behind the first"
            );
            assert!(log.lines().is_empty(), "{name}: {:?}", log.lines());
            let encoder = {
                let (first, a) = (first.clone(), a.clone());
                thread::spawn(move || {
                    fill(&first, &a, 1);
                    first.commit().expect("a commit");
                })
            };
            encoder.join().expect("the encoding thread");
            waits_return(
                name,
                "enqueued across threads",
                vec![first.clone(), second.clone()],
            );
            for command_buffer in [&first, &second] {
                assert_eq!(
                    (command_buffer.status(), command_buffer.error()),
                    (CommandBufferStatus::Completed, None),
                    "{name}"
                );
            }
            assert_eq!((word(&a), word(&b)), (1, 2), "{name}");
            let lines = log.lines();
            let at = |line: &str| {
                (lines.iter().position(|logged| logged == line))
                    .unwrap_or_else(|| panic!("{name}: no {line:?} in {lines:?}"))
            };
            assert_eq!(lines.len(), 4, "{name}: {lines:?}");
            assert!(at("first scheduled Scheduled") < at("first completed Completed None"));
            assert!(at("second scheduled Scheduled") < at("second completed Completed None"));
            assert!(
                at("first completed Completed None") < at("second completed Completed None"),
                "{name}: completions in enqueue order: {lines:?}"
            );
            let times = [&first, &second].map(|cb| (cb.gpu_start_time(), cb.gpu_end_time()));
            println!("{name}: GPU start and end of the first and the second {times:?}");
            for (start, end) in times {
                assert!(0 < start && start <= end, "{name}: {times:?}");
            }
            assert!(times[0].1 <= times[1].1, "{name}: {times:?}");
            drop((first, second, a, b, arena, queue, device));
        });
    }

    /// The physical device a device was opened on, for a second device.
    pub(crate) fn physical_of(instance: &Instance, device: &Device) -> crate::PhysicalDevice {
        let raw = device.raw().physical_device;
        instance
            .physical_devices()
            .expect("the physical devices")
            .into_iter()
            .find(|physical| physical.raw() == raw)
            .expect("the device's physical device")
    }

    /// A command buffer that signals E, waits for F and works on: the host sees E and the work
    /// before it while the rest is held, and sets F, and then the rest runs. Another queue goes
    /// on meanwhile; the same queue waits behind it. Neither of the two held shows a kernel time
    /// before it is scheduled.
    #[test]
    fn every_device_holds_a_command_buffer_from_its_waiting_segment_on() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b, c, d) = (
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
            );
            let (e, f) = (shared_event(&device), shared_event(&device));
            let (queue, other) = (queue(&device), queue(&device));

            let held = queue.command_buffer().expect("a command buffer");
            fill(&held, &a, 1);
            held.encode_signal_event(e.as_event(), 1).expect("a signal");
            held.encode_wait_for_event(f.as_event(), 1).expect("a wait");
            fill(&held, &b, 2);
            let submitted = Log::default();
            let log = submitted.clone();
            held.add_submitted_handler(move |_| log.push("submitted"))
                .expect("a submitted handler");
            held.commit().expect("a commit");
            let behind = queue.command_buffer().expect("a command buffer");
            fill(&behind, &d, 4);
            behind.commit().expect("a commit");

            assert!(
                e.wait_until_signaled_value(1, PATIENCE)
                    .expect("a wait outside a scheduled handler"),
                "{name}: E reached"
            );
            assert_eq!(e.signaled_value(), 1);
            assert_eq!(word(&a), 1, "{name}: the work before the signal");
            let beside = other.command_buffer().expect("a command buffer");
            fill(&beside, &c, 3);
            beside.commit().expect("a commit");
            finished(name, &beside);
            assert_eq!(word(&c), 3, "{name}: another queue goes on");
            assert_eq!(held.status(), CommandBufferStatus::Committed, "{name}");
            assert_eq!(behind.status(), CommandBufferStatus::Committed, "{name}");
            for held in [&held, &behind] {
                let times = (held.kernel_start_time(), held.kernel_end_time());
                assert_eq!(times, (0, 0), "{name}: its kernel times while held");
            }
            assert_eq!((word(&b), word(&d)), (0, 0), "{name}: held");
            assert!(
                submitted.lines().is_empty(),
                "{name}: only the first segment went"
            );

            f.set_signaled_value(1);
            finished(name, &held);
            assert_eq!(
                submitted.lines(),
                ["submitted"],
                "{name}: both segments went"
            );
            finished(name, &behind);
            assert_eq!(
                (held.status(), behind.status()),
                (
                    CommandBufferStatus::Completed,
                    CommandBufferStatus::Completed
                )
            );
            assert_eq!((word(&b), word(&d)), (2, 4), "{name}");
            drop((a, b, c, d, arena, e, f, queue, other, device));
        });
    }

    /// The consumer's contract at the end of a device's life. A call that configures what has
    /// started refuses typed, never Ok for nothing: each call of a committed command buffer, and
    /// the release of a block already released. And with every consumer handle dropped while one
    /// command buffer is held behind a wait and another waits behind it, the device tears down
    /// and every gauge reaches zero (`each_device`). A dropped device is never handed out again:
    /// only `Device::new` makes a `Device`, and the runtime's threads hold its core, never one.
    #[test]
    fn every_device_refuses_configuration_after_start_and_tears_down_with_work_held() {
        each_device(|name, _, device| {
            let event = shared_event(&device);
            let queue = queue(&device);
            let held = queue.command_buffer().expect("a command buffer");
            held.encode_wait_for_event(event.as_event(), 1)
                .expect("a wait");
            held.commit().expect("a commit");
            let behind = queue.command_buffer().expect("a command buffer");
            behind.commit().expect("a commit");
            let committed = |call: &str, result: Result<(), Error>| {
                assert!(
                    matches!(result, Err(Error::Refused(Refusal::Committed))),
                    "{name}: {call}: {result:?}"
                );
            };
            committed("commit", held.commit());
            committed("enqueue", held.enqueue());
            committed("add_completed_handler", held.add_completed_handler(|_| {}));
            committed("add_scheduled_handler", held.add_scheduled_handler(|_| {}));
            committed(
                "encode_signal_event",
                held.encode_signal_event(event.as_event(), 2),
            );
            committed(
                "encode_wait_for_event",
                held.encode_wait_for_event(event.as_event(), 2),
            );
            committed(
                "compute_command_encoder",
                held.compute_command_encoder(DispatchType::Serial).map(drop),
            );
            let block = device
                .take_block(MemoryClass::Shared, 1)
                .expect("a Shared block");
            let id = block.id;
            device.release_block(block).expect("a release");
            assert!(
                matches!(device.new_buffer(id, 0, 256, Some(0)), Err(Error::NoSuchBlock(gone)) if gone == id),
                "{name}: a released block's number"
            );
            assert_eq!(
                held.status(),
                CommandBufferStatus::Committed,
                "{name}: held"
            );
            drop((held, behind, queue, event, device));
        });
    }

    pub(crate) fn shared_event(device: &Device) -> SharedEvent {
        device.new_shared_event().expect("a shared event")
    }

    fn queue(device: &Device) -> CommandQueue {
        device.new_command_queue(64).expect("a queue")
    }

    /// Waits for each of `command_buffers` with `wait_until_completed` on a thread of its own, and
    /// fails the test where they have not all returned within [`PATIENCE`]: a completion that never
    /// comes fails the case instead of stalling the run.
    fn waits_return(name: &str, case: &str, command_buffers: Vec<CommandBuffer>) {
        let (returned, waited) = mpsc::channel();
        thread::spawn(move || {
            for command_buffer in &command_buffers {
                command_buffer
                    .wait_until_completed()
                    .expect("a wait outside a scheduled handler");
            }
            let _ = returned.send(command_buffers);
        });
        let command_buffers = (waited.recv_timeout(PATIENCE))
            .unwrap_or_else(|_| panic!("{name}: {case}: a wait_until_completed did not return"));
        for command_buffer in &command_buffers {
            // The GPU times, as a consumer reads them once it completed: one that ran has both,
            // in order; one ended before it ran has none.
            let (start, end) = (
                command_buffer.gpu_start_time(),
                command_buffer.gpu_end_time(),
            );
            match command_buffer.error() {
                None => assert!(0 < start && start <= end, "{name}: {case}: {start}..{end}"),
                Some(_) => assert_eq!((start, end), (0, 0), "{name}: {case}"),
            }
        }
    }

    /// Every chain of command buffers with nothing for the GPU, with fence updates alone, or with
    /// an event's signal or wait alone retires: each one's completed handler runs and its
    /// `wait_until_completed` returns, and its GPU times read back, whatever comes before it on its
    /// queue or on another. The cases: an empty one committed while a group is held; an empty one
    /// as the last commit before a wait; a fence-only one between two that fill; an empty one
    /// behind another, nothing submitted behind either, and the same after work that completed;
    /// those with a second queue's commits between them; a command buffer ended `NotRun` after
    /// its first segment was submitted; and one whose only segment signals an event, then one whose
    /// only segment waits on it.
    #[test]
    fn every_device_retires_every_chain_of_empty_fence_only_and_event_only_command_buffers() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b) = (arena.buffer(), arena.buffer());
            let ran = Arc::new(AtomicUsize::new(0));
            let mut committed = 0;
            let mut commit = |command_buffer: &CommandBuffer| {
                let ran = Arc::clone(&ran);
                (command_buffer.add_completed_handler(move |_| {
                    ran.fetch_add(1, Ordering::SeqCst);
                }))
                .expect("a handler");
                command_buffer.commit().expect("a commit");
                committed += 1;
            };
            let empty = |queue: &CommandQueue| queue.command_buffer().expect("a command buffer");
            let filled = |queue: &CommandQueue, buffer: &Buffer, word: u32| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, buffer, word);
                command_buffer
            };
            let fence_only = |queue: &CommandQueue, fence: &Fence, wait: bool| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                match wait {
                    true => encoder.wait_for_fence(fence).expect("a fence wait"),
                    false => encoder.update_fence(fence).expect("a fence update"),
                }
                encoder.end_encoding();
                command_buffer
            };

            // An empty command buffer committed while its queue holds a group, waited for alone.
            let queue = self::queue(&device);
            let mut held = Vec::new();
            behind_busy(name, &device, &queue, |busy, _, _| {
                let work = filled(&queue, &a, 1);
                commit(&work);
                let nothing = empty(&queue);
                commit(&nothing);
                busy.open();
                waits_return(name, "an empty one in a held group", vec![nothing.clone()]);
                held.extend([work, nothing]);
            });
            waits_return(name, "the held group's work", held);

            // An empty command buffer as the last commit before a wait.
            let work = filled(&queue, &a, 2);
            commit(&work);
            let nothing = empty(&queue);
            commit(&nothing);
            waits_return(name, "an empty one last", vec![nothing, work]);

            // A fence-only command buffer between two that fill.
            let fence = device.new_fence();
            let before = filled(&queue, &a, 3);
            commit(&before);
            let update = fence_only(&queue, &fence, false);
            commit(&update);
            let wait = fence_only(&queue, &fence, true);
            fill(&wait, &b, 3);
            commit(&wait);
            waits_return(
                name,
                "a fence-only one between two",
                vec![update, wait, before],
            );
            assert_eq!((word(&a), word(&b)), (3, 3), "{name}");

            // An empty command buffer behind another, on a queue that never submitted, then the
            // same behind work that completed.
            let fresh = self::queue(&device);
            let (first, second) = (empty(&fresh), empty(&fresh));
            commit(&first);
            commit(&second);
            waits_return(name, "two empty ones, nothing before", vec![second, first]);
            let work = filled(&fresh, &a, 4);
            commit(&work);
            waits_return(name, "work alone", vec![work]);
            let (first, second) = (empty(&fresh), empty(&fresh));
            commit(&first);
            commit(&second);
            waits_return(name, "two empty ones behind work", vec![second, first]);

            // The same with a second queue's commits between them.
            let other = self::queue(&device);
            let other_fence = device.new_fence();
            let one = empty(&fresh);
            commit(&one);
            let work = filled(&other, &b, 5);
            commit(&work);
            let two = empty(&fresh);
            commit(&two);
            let update = fence_only(&other, &other_fence, false);
            commit(&update);
            let three = empty(&other);
            commit(&three);
            waits_return(
                name,
                "empty ones between two queues",
                vec![three, two, update, one, work],
            );

            // Ended `NotRun` after its first segment was submitted: the part after an event wait
            // the host never meets.
            let event = shared_event(&device);
            let partial = filled(&queue, &a, 6);
            partial
                .encode_wait_for_event(event.as_event(), 1)
                .expect("a wait");
            fill(&partial, &b, 6);
            commit(&partial);
            within("the part before the wait", || word(&a) == 6);
            queue.abandon();
            waits_return(
                name,
                "NotRun after a submitted segment",
                vec![partial.clone()],
            );
            assert_eq!(partial.error(), Some(CommandBufferError::NotRun), "{name}");

            // One whose only segment signals an event, then one whose only segment waits on it.
            let signal = empty(&queue);
            (signal.encode_signal_event(event.as_event(), 2)).expect("a signal");
            commit(&signal);
            let waits = empty(&queue);
            (waits.encode_wait_for_event(event.as_event(), 2)).expect("a wait");
            commit(&waits);
            waits_return(name, "event-only ones", vec![waits, signal]);

            within("every completed handler", || {
                ran.load(Ordering::SeqCst) == committed
            });
            println!("{name}: {committed} command buffers retired in every chain");
            drop((
                a,
                b,
                arena,
                event,
                fence,
                other_fence,
                queue,
                fresh,
                other,
                device,
            ));
        });
    }

    /// One given up ends `NotRun` in its place alone. In a queue of one place its place comes free
    /// again, without which the next command buffer's making never returned. In a queue where one
    /// waits on an event ahead of it, and one is committed behind the place it was enqueued at, both
    /// of those run, its handlers run after the first one's and before the second's, and what it
    /// recorded and signals does not come. A second try and a commit after it are refused.
    #[test]
    fn every_device_gives_up_a_command_buffer_in_its_place_alone() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b, c) = (arena.buffer(), arena.buffer(), arena.buffer());
            let filled = |queue: &CommandQueue, buffer: &Buffer, word: u32| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, buffer, word);
                command_buffer
            };
            let single = device.new_command_queue(1).expect("a queue of one");
            for n in 1..4 {
                filled(&single, &a, 9).give_up().expect("given up");
                let next = filled(&single, &b, n);
                next.commit().expect("a commit");
                finished(name, &next);
                assert!(word(&a) != 9 && word(&b) == n, "{name}");
            }

            let (event, own) = (shared_event(&device), shared_event(&device));
            let queue = queue(&device);
            let order = Arc::new(Mutex::new(Vec::new()));
            let told = |cb: &CommandBuffer, scheduled: u32, completed: u32| {
                let (one, two) = (Arc::clone(&order), Arc::clone(&order));
                (cb.add_scheduled_handler(move |_| lock(&one).push(scheduled))).expect("a handler");
                (cb.add_completed_handler(move |_| lock(&two).push(completed))).expect("a handler");
            };
            let before = queue.command_buffer().expect("a command buffer");
            (before.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            fill(&before, &a, 3);
            told(&before, 1, 2);
            let gone = filled(&queue, &c, 4);
            (gone.encode_signal_event(own.as_event(), 1)).expect("a signal");
            told(&gone, 3, 4);
            let behind = filled(&queue, &b, 5);
            told(&behind, 5, 6);
            before.enqueue().expect("a place");
            gone.enqueue().expect("a place");
            before.commit().expect("a commit");
            behind.commit().expect("a commit");
            gone.give_up().expect("given up");
            assert!(gone.give_up().is_err() && gone.commit().is_err(), "{name}");
            assert_eq!(gone.status(), CommandBufferStatus::Committed, "{name}");
            event.set_signaled_value(1);
            for cb in [&behind, &gone, &before] {
                finished(name, cb);
            }
            assert_eq!(gone.error(), Some(CommandBufferError::NotRun), "{name}");
            assert_eq!((before.error(), behind.error()), (None, None), "{name}");
            assert_eq!((word(&a), word(&b)), (3, 5), "{name}");
            assert_ne!(word(&c), 4, "{name}");
            assert_eq!(own.signaled_value(), 0, "{name}");
            within("every handler", || lock(&order).len() == 6);
            let told: Vec<_> = (lock(&order).iter().copied())
                .filter(|&n| ![1, 5].contains(&n))
                .collect();
            assert_eq!(told, [2, 3, 4, 6], "{name}");
            drop((a, b, c, arena, event, own, queue, single, device));
        });
    }

    /// A command buffer that takes no submission of its own sends the group its queue holds, so
    /// its completion waits only on submitted work: one with nothing for the GPU committed behind
    /// the group, and one ended `NotRun` by `abandon` while it waited behind the group on an event
    /// the host never sets. Behind the busy submissions a queue keeps in flight a fill is held (no
    /// submission of its own);
    /// each such command buffer then has the group submitted before the first busy one ends on the
    /// GPU, where a group left held goes only once that one completes. The host time the check
    /// reads is [`HOST_MARGIN`] before the busy work opens.
    #[test]
    fn every_device_sends_the_held_group_a_command_buffer_without_a_submission_retires_behind() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let event = shared_event(&device);
            let queue = queue(&device);
            let submissions = || device.counters().metrics().submissions;
            for abandoned in [false, true] {
                let case = if abandoned { "ended NotRun" } else { "empty" };
                let mut kept = Vec::new();
                behind_busy(name, &device, &queue, |busy, before, _| {
                    let work = queue_fill(&queue, &a, 1);
                    within(name, || work.status() != CommandBufferStatus::Committed);
                    let held = submissions();
                    assert_eq!(held, before + AHEAD, "{name}: {case}: the fill is held");
                    let behind = queue.command_buffer().expect("a command buffer");
                    if abandoned {
                        (behind.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
                    }
                    behind.commit().expect("a commit");
                    if abandoned {
                        queue.abandon();
                    }
                    within(name, || submissions() > held);
                    let seen = host_time();
                    thread::sleep(HOST_MARGIN);
                    busy.open();
                    let first = &busy.running()[0];
                    finished(name, first);
                    assert!(
                        first.gpu_end_time() > seen,
                        "{name}: {case}: the group went before the first busy one ended"
                    );
                    kept.extend([work, behind]);
                });
                waits_return(name, case, kept.clone());
                let errors: Vec<_> = kept.iter().map(CommandBuffer::error).collect();
                let ended = abandoned.then_some(CommandBufferError::NotRun);
                assert!(
                    errors.chunks(2).all(|pair| pair == [None, ended]),
                    "{name}: {case}: {errors:?}"
                );
            }
            println!("{name}: a command buffer without a submission sent the held group");
            drop((a, arena, event, queue, device));
        });
    }

    /// A wait the host's value meets is submitted with no semaphore wait (the semaphore never
    /// reaches it, so one would hang), and a GPU signal not above the host's value is left out.
    #[test]
    fn every_device_meets_a_wait_by_the_host_value_without_a_semaphore_wait() {
        each_device(|name, _, device| {
            let (f, e) = (shared_event(&device), shared_event(&device));
            let queue = queue(&device);

            let waiting = queue.command_buffer().expect("a command buffer");
            waiting
                .encode_wait_for_event(f.as_event(), 5)
                .expect("a wait");
            waiting.commit().expect("a commit");
            thread::sleep(Duration::from_millis(20));
            assert_eq!(waiting.status(), CommandBufferStatus::Committed, "{name}");
            f.set_signaled_value(5);
            f.set_signaled_value(3);
            assert_eq!(f.signaled_value(), 5, "{name}: the host value only rises");
            finished(name, &waiting);
            assert_eq!(waiting.status(), CommandBufferStatus::Completed, "{name}");

            e.set_signaled_value(5);
            let low = queue.command_buffer().expect("a command buffer");
            low.encode_signal_event(e.as_event(), 3).expect("a signal");
            low.encode_wait_for_event(e.as_event(), 4).expect("a wait");
            low.encode_signal_event(e.as_event(), 7).expect("a signal");
            low.commit().expect("a commit");
            finished(name, &low);
            assert_eq!(low.status(), CommandBufferStatus::Completed, "{name}");
            assert_eq!(e.signaled_value(), 7, "{name}");
            drop((f, e, queue, device));
        });
    }

    /// Host sets race GPU signals of the same values, with GPU waits on them from another queue:
    /// every command buffer completes, and the semaphore only rises (the validation layer checks
    /// each signal).
    #[test]
    fn every_device_takes_host_values_racing_gpu_signals() {
        each_device(|name, _, device| {
            let e = shared_event(&device);
            let (signals, waits) = (queue(&device), queue(&device));
            let mut live = Vec::new();
            for value in 1..=200 {
                let waiter = waits.command_buffer().expect("a command buffer");
                waiter
                    .encode_wait_for_event(e.as_event(), value)
                    .expect("a wait");
                waiter.commit().expect("a commit");
                let signaller = signals.command_buffer().expect("a command buffer");
                signaller
                    .encode_signal_event(e.as_event(), value)
                    .expect("a signal");
                thread::scope(|scope| {
                    scope.spawn(|| signaller.commit().expect("a commit"));
                    scope.spawn(|| e.set_signaled_value(value));
                });
                finished(name, &signaller);
                finished(name, &waiter);
                assert_eq!(waiter.status(), CommandBufferStatus::Completed, "{name}");
                if value % 100 == 0 {
                    let gauges = device.counters().gauges();
                    live.push((gauges.command_buffers, gauges.events));
                }
            }
            assert_eq!(
                live[0], live[1],
                "{name}: the live command buffers and events after values 100 and 200"
            );
            assert_eq!(e.signaled_value(), 200, "{name}");
            drop((e, signals, waits, device));
        });
    }

    /// A command buffer whose wait for an event's value is met only by a submitted signal not yet
    /// run (another queue's, held with every later command behind busy work) is `Scheduled` as it
    /// is submitted, its scheduled handler run, while the signal has not run, and so is the
    /// queue's next command buffer, which waits for nothing: for a plain event's value and for a
    /// shared event's alike. MTLCommandBuffer.h describes `Scheduled` as "All dependencies have
    /// been resolved and the command buffer has been scheduled for execution", and
    /// `encodeWaitForEvent:value:` as a command that "pauses execution of this command buffer until
    /// the specified event reaches a given value": execution pauses after scheduling. The M3 Max
    /// holds the shared event's waiter at `Committed` instead, an accepted difference (docs/API.md).
    #[test]
    fn every_device_schedules_a_wait_for_an_event_s_value_as_it_is_submitted() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b, c, d) = (
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
            );
            let (queue, signaller_queue) = (queue(&device), self::queue(&device));
            let log = Log::default();
            let submitted = |command_buffer: &CommandBuffer| {
                let before = device.counters().metrics().submissions;
                command_buffer.commit().expect("a commit");
                within(name, || device.counters().metrics().submissions > before);
            };
            // Commits a command buffer that waits for `event` at 1, where there is one, and fills
            // `buffer`, and returns it once its submission is counted.
            let waiting = |label: &str, event: Option<&crate::Event>, buffer: &Buffer, word| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                if let Some(event) = event {
                    (command_buffer.encode_wait_for_event(event, 1)).expect("a wait");
                }
                fill(&command_buffer, buffer, word);
                log.handlers(label, &command_buffer);
                submitted(&command_buffer);
                command_buffer
            };
            let plain = device.new_event().expect("an event");
            let shared = shared_event(&device);
            for (label, event, (buffer, next_buffer), word) in [
                ("plain", &plain, (&a, &b), 1),
                ("shared", shared.as_event(), (&c, &d), 3),
            ] {
                let busy = Busy::new(&device);
                let signaller = signaller_queue.command_buffer().expect("a command buffer");
                (signaller.encode_signal_event(event, 1)).expect("a signal");
                submitted(&signaller);
                let waiter = waiting(label, Some(event), buffer, word);
                let next_label = format!("{label} next");
                let next = waiting(&next_label, None, next_buffer, word + 1);
                // The status reads `Scheduled` a moment after the commit, as on Metal, and before the
                // first scheduled handler runs. The signal has not run: the busy work is still held.
                within(name, || log.lines().len() == 2);
                assert_eq!(
                    (waiter.status(), next.status()),
                    (
                        CommandBufferStatus::Scheduled,
                        CommandBufferStatus::Scheduled
                    ),
                    "{name}: {label}: scheduled as submitted, the signal not yet run"
                );
                assert_eq!(
                    log.lines(),
                    [
                        format!("{label} scheduled Scheduled"),
                        format!("{next_label} scheduled Scheduled")
                    ],
                    "{name}: {label}"
                );
                busy.open();
                for command_buffer in [&signaller, &waiter, &next] {
                    finished(name, command_buffer);
                }
                within(name, || log.lines().len() == 4);
                lock(&log.0).clear();
                drop(busy);
            }
            assert_eq!(
                [&a, &b, &c, &d].map(word),
                [1, 2, 3, 4],
                "{name}: every fill ran"
            );
            drop((
                a,
                b,
                c,
                d,
                arena,
                plain,
                shared,
                queue,
                signaller_queue,
                device,
            ));
        });
    }

    /// Links of a chain on two queues, each but the first waiting for the shared event's value the
    /// link before it signals, then copying the words of every link before it from that link's
    /// buffer, writing its own after them, and signalling the next, all behind busy work: each
    /// queue's expected run 1 ms, so each has room for its links (`submit::room`), every link goes
    /// to the driver and reads `Scheduled`, its scheduled handler run, before the first has run,
    /// and the submit thread holds none of them for a value. No semaphore wait is
    /// submitted for a link: once the busy work ends, the links complete in order, and each holds
    /// the words of every link before it and its own, as the barrier ending each link's commands
    /// orders the next link's after them on the device's one queue. A link waiting for a value no
    /// submitted signal promises, committed while the submit thread is parked in a scheduled
    /// handler, stays `Committed` while the links complete; once released, the thread holds it,
    /// and the host sets the value only then: the hold is counted in `Metrics::event_holds` as it
    /// goes. A value set before the thread first looks would meet the wait there, with nothing
    /// held.
    #[test]
    fn every_device_submits_a_shared_event_chain_across_two_queues_before_its_first_link_runs() {
        const LINKS: u32 = 5;
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffers: Vec<Buffer> = (0..=LINKS).map(|_| arena.buffer()).collect();
            let queues = [queue(&device), queue(&device)];
            let log = Log::default();
            let chain = shared_event(&device);
            let holds = || device.counters().metrics().event_holds;
            let before = holds();
            for queue in &queues {
                let probe = queue.command_buffer().expect("a command buffer");
                probe.queue().set_run_for_test(BODY_RUN);
            }
            // Link `link`'s commands: the words of every link before it, from the buffer of the
            // one before it, then its own word, `link + 1`, after them.
            let record = |command_buffer: &CommandBuffer, link: u32| {
                let at = link as usize;
                let (own, own_offset) = buffers[at].device_range();
                let earlier = at.checked_sub(1).map(|before| &buffers[before]);
                let kept: Vec<&Buffer> = earlier.into_iter().chain([&buffers[at]]).collect();
                let bytes = 4 * u64::from(link);
                command_buffer
                    .record_for_test(&kept, |device, command| {
                        if let Some(earlier) = earlier {
                            let (source, source_offset) = earlier.device_range();
                            let region = vk::BufferCopy::default()
                                .src_offset(source_offset)
                                .dst_offset(own_offset)
                                .size(bytes);
                            // SAFETY: the command buffer is recording outside any render pass;
                            // the regions are the buffers' own and do not overlap.
                            unsafe { device.cmd_copy_buffer(command, source, own, &[region]) };
                        }
                        // SAFETY: as above; the word is the buffer's, past the copy's words.
                        unsafe {
                            device.cmd_fill_buffer(command, own, own_offset + bytes, 4, link + 1)
                        };
                    })
                    .expect("a link's commands");
            };
            let words = |buffer: &Buffer, count: usize| -> Vec<u32> {
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive and 256 bytes long, past `count` words.
                (0..count)
                    .map(|at| unsafe { contents.cast::<u32>().as_ptr().add(at).read_volatile() })
                    .collect()
            };
            let busy = Busy::new(&device);
            let links: Vec<CommandBuffer> = (0..LINKS)
                .map(|link| {
                    let queue = &queues[link as usize % 2];
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    if link > 0 {
                        (command_buffer.encode_wait_for_event(chain.as_event(), u64::from(link)))
                            .expect("a wait");
                    }
                    record(&command_buffer, link);
                    (command_buffer.encode_signal_event(chain.as_event(), u64::from(link) + 1))
                        .expect("a signal");
                    log.handlers(&format!("link {link}"), &command_buffer);
                    command_buffer.commit().expect("a commit");
                    command_buffer
                })
                .collect();
            for (link, command_buffer) in links.iter().enumerate() {
                within(
                    &format!("{name}: link {link} scheduled while the first has not run"),
                    || command_buffer.status() == CommandBufferStatus::Scheduled,
                );
            }
            within(name, || log.lines().len() == LINKS as usize);
            assert_eq!(
                chain.signaled_value(),
                0,
                "{name}: no link has run, the busy work holding the device"
            );
            assert_eq!(holds(), before, "{name}: no link held for a value");
            // The submit thread parked: it first looks at the link committed next only once the test
            // releases it, after the links have completed, as a loaded host may run it late.
            let (parker, release) = park_submits(&device);
            // A link waiting for a value no submitted signal promises: held until the host sets
            // it.
            let last = queues[0].command_buffer().expect("a command buffer");
            let value = u64::from(LINKS) + 2;
            (last.encode_wait_for_event(chain.as_event(), value)).expect("a wait");
            record(&last, LINKS);
            last.commit().expect("a commit");
            // The first link, then the rest in order.
            busy.open();
            for command_buffer in &links {
                finished(name, command_buffer);
            }
            assert_eq!(
                chain.signaled_value(),
                u64::from(LINKS),
                "{name}: every link's signal"
            );
            assert_eq!(
                last.status(),
                CommandBufferStatus::Committed,
                "{name}: the link waiting for a value nothing promises, not yet looked at"
            );
            // The host sets the value only once the submit thread, released, holds the link for
            // it: set before the thread has looked, it meets the wait at that first look, and
            // nothing is held.
            drop(release);
            within(&format!("{name}: the link held for its value"), || {
                device.core().work.holding() == 1
            });
            chain.set_signaled_value(value);
            finished(name, &last);
            finished(name, &parker);
            let held: Vec<u64> = (holds().iter().zip(&before))
                .map(|(now, was)| now - was)
                .collect();
            assert_eq!(
                held.iter().sum::<u64>(),
                1,
                "{name}: one segment held for a value, by length {held:?}"
            );
            let completed: Vec<String> = (log.lines().into_iter())
                .filter(|line| line.contains("completed"))
                .collect();
            let expected: Vec<String> = (0..LINKS)
                .map(|link| format!("link {link} completed Completed None"))
                .collect();
            assert_eq!(completed, expected, "{name}: the links completed in order");
            for (at, buffer) in buffers.iter().enumerate() {
                assert_eq!(
                    words(buffer, at + 1),
                    (1..=at as u32 + 1).collect::<Vec<u32>>(),
                    "{name}: link {at}'s words: every link's before it, then its own"
                );
            }
            drop((
                last, parker, links, busy, buffers, arena, chain, queues, device,
            ));
        });
    }

    /// An event's signal on a queue with three submissions running waits for room with the group
    /// held there, scheduled, as a waiter takes a signal staged as submitted, and a waiter on
    /// another queue that the submit thread holds for that value waits with it: nothing more goes
    /// before the busy work ends. Then the group, the signaller and the waiter go, and the waiter
    /// ends after the signaller. For a plain event's value and for a shared event's alike; the
    /// waiter is held once, counted in `Metrics::event_holds`.
    #[test]
    fn every_device_holds_a_signal_for_room_with_its_waiter_on_another_queue() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let plain = device.new_event().expect("an event");
            let shared = shared_event(&device);
            let holds = || device.counters().metrics().event_holds.iter().sum::<u64>();
            for (label, event) in [("plain", &plain), ("shared", shared.as_event())] {
                let (grouped, signalled, waited) = (arena.buffer(), arena.buffer(), arena.buffer());
                let (signaller_queue, waiter_queue) = (queue(&device), queue(&device));
                let held_before = holds();
                behind_busy(name, &device, &signaller_queue, |busy, before, _| {
                    let sent = || device.counters().metrics().submissions - before;
                    let waiter = waiter_queue.command_buffer().expect("a command buffer");
                    (waiter.encode_wait_for_event(event, 1)).expect("a wait");
                    fill(&waiter, &waited, 3);
                    waiter.commit().expect("a commit");
                    // Committed after the waiter, so staged once the submit thread has found the
                    // waiter's value neither set nor promised: held in a group behind the busy
                    // work.
                    let held = queue_fill(&signaller_queue, &grouped, 1);
                    within(name, || held.status() != CommandBufferStatus::Committed);
                    assert_eq!(
                        (waiter.status(), sent()),
                        (CommandBufferStatus::Committed, AHEAD),
                        "{name}: {label}: the waiter held for its value, the fill in a group"
                    );
                    let signaller = signaller_queue.command_buffer().expect("a command buffer");
                    fill(&signaller, &signalled, 2);
                    (signaller.encode_signal_event(event, 1)).expect("a signal");
                    signaller.commit().expect("a commit");
                    within(name, || {
                        signaller.status() != CommandBufferStatus::Committed
                    });
                    assert_eq!(
                        (signaller.status(), waiter.status(), sent()),
                        (
                            CommandBufferStatus::Scheduled,
                            CommandBufferStatus::Committed,
                            AHEAD
                        ),
                        "{name}: {label}: the signal held for room, its waiter with it"
                    );
                    busy.open();
                    for command_buffer in [&held, &signaller, &waiter] {
                        finished(name, command_buffer);
                    }
                    assert!(
                        waiter.gpu_end_time() >= signaller.gpu_end_time(),
                        "{name}: {label}: the waiter after the signaller"
                    );
                });
                assert_eq!(
                    [&grouped, &signalled, &waited].map(word),
                    [1, 2, 3],
                    "{name}: {label}: every fill ran"
                );
                assert_eq!(
                    holds() - held_before,
                    1,
                    "{name}: {label}: the waiter held once"
                );
                drop((grouped, signalled, waited, signaller_queue, waiter_queue));
            }
            drop((arena, plain, shared, device));
        });
    }

    /// A listener runs when the GPU reaches its value in the middle of a command buffer, at once
    /// for a value already reached, and for a host value.
    #[test]
    fn every_device_runs_a_listener_when_the_gpu_reaches_its_value_mid_buffer() {
        each_device(|name, _, device| {
            let (e, f) = (shared_event(&device), shared_event(&device));
            let queue = queue(&device);
            let (sent, received) = mpsc::channel::<(u32, u64)>();
            let listen = |at: u64, label: u32| {
                let sent = sent.clone();
                e.notify_listener(at, move |value| sent.send((label, value)).expect("a send"))
                    .expect("a listener");
            };
            listen(1, 1);
            let held = queue.command_buffer().expect("a command buffer");
            held.encode_signal_event(e.as_event(), 1).expect("a signal");
            held.encode_wait_for_event(f.as_event(), 1).expect("a wait");
            held.commit().expect("a commit");
            assert_eq!(received.recv_timeout(PATIENCE), Ok((1, 1)), "{name}");
            assert_eq!(
                held.status(),
                CommandBufferStatus::Committed,
                "{name}: still held"
            );
            listen(1, 2);
            assert_eq!(
                received.recv_timeout(PATIENCE),
                Ok((2, 1)),
                "{name}: already reached"
            );
            listen(3, 3);
            f.set_signaled_value(1);
            finished(name, &held);
            assert!(received.try_recv().is_err(), "{name}: 3 is not reached");
            e.set_signaled_value(4);
            assert_eq!(
                received.recv_timeout(PATIENCE),
                Ok((3, 3)),
                "{name}: a host value past the one asked for"
            );
            drop((e, f, queue, device));
        });
    }

    /// Times, on the host clock, in both of the device's forms of GPU times (with its clock
    /// calibration and without it): the kernel start at commit precedes the kernel end at
    /// scheduling; each GPU start and end are positive, fall between `host_time` read before its
    /// commit and the host time its completed handler reads, and lie no earlier than its kernel
    /// start and kernel end, as Metal's do; one with commands spans its two timestamps' own span,
    /// one without is one time; through pairs of timestamp queries its command buffers reuse.
    /// The device's form shows in its counts: calibrations with clock calibration, pairings at
    /// completions without. (Each command buffer of one submission starting on the GPU no earlier
    /// than the one before ends is the group test's.)
    #[test]
    fn every_device_times_command_buffers_on_the_host_clock() {
        each_device_in_both_time_forms(|name, _, device| {
            let core = device.core();
            let calibrated = core.calibrated.is_some();
            lock(&core.stands.stamped).clear();
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            // Fewer places than command buffers, so pairs of queries are reused.
            let queue = device.new_command_queue(4).expect("a queue");
            // Each command buffer's index, GPU start and end, and the host time its completed
            // handler read.
            type Ends = Arc<Mutex<Vec<(usize, u64, u64, u64)>>>;
            let ends: Ends = Arc::default();
            let first = host_time();
            let mut committed = Vec::new();
            let mut before = Vec::new();
            for index in 0..24 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                // Every third has no commands.
                if index % 3 != 2 {
                    fill(&command_buffer, &buffer, index as u32);
                }
                let ends = Arc::clone(&ends);
                command_buffer
                    .add_completed_handler(move |cb| {
                        let at = host_time();
                        lock(&ends).push((index, cb.gpu_start_time(), cb.gpu_end_time(), at))
                    })
                    .expect("a completed handler");
                before.push(host_time());
                command_buffer.commit().expect("a commit");
                committed.push(command_buffer);
            }
            for command_buffer in &committed {
                finished(name, command_buffer);
            }
            let ends = lock(&ends).clone();
            let order: Vec<usize> = ends.iter().map(|(index, ..)| *index).collect();
            assert_eq!(
                order,
                (0..24).collect::<Vec<_>>(),
                "{name}: completion order"
            );
            // The two timestamps of each command buffer with commands, in retirement order.
            let mut spans = (lock(&core.stands.stamped).iter())
                .map(|pair| core.ticks.span(pair.start, pair.end))
                .collect::<Vec<_>>()
                .into_iter();
            for (((index, start, end, handled), command_buffer), before) in
                ends.iter().zip(&committed).zip(&before)
            {
                let (kernel_start, kernel_end) = (
                    command_buffer.kernel_start_time(),
                    command_buffer.kernel_end_time(),
                );
                assert!(
                    first <= kernel_start && kernel_start <= kernel_end,
                    "{name}"
                );
                assert!(
                    0 < *before && before <= start && start <= end && end <= handled,
                    "{name}: {before} {start} {end} {handled}"
                );
                assert!(
                    kernel_start <= *start && kernel_end <= *end,
                    "{name}: {index}: kernel {kernel_start}..{kernel_end}, GPU {start}..{end}"
                );
                let span = match index % 3 != 2 {
                    true => spans.next().expect("its timestamps read"),
                    false => 0,
                };
                assert_eq!(
                    end - start,
                    span,
                    "{name}: {index}: the span of {start} {end}"
                );
                assert_eq!(
                    (
                        command_buffer.gpu_start_time(),
                        command_buffer.gpu_end_time()
                    ),
                    (*start, *end),
                    "{name}"
                );
            }
            assert_eq!(
                spans.next(),
                None,
                "{name}: one span for each with commands"
            );
            let metrics = device.counters().metrics();
            let (calibrations, pairings) = (metrics.calibrations, metrics.completion_pairings);
            println!("{name}: {calibrations} calibrations, {pairings} completion pairings");
            match calibrated {
                true => assert!(calibrations >= 1 && pairings == 0, "{name}"),
                false => assert!(calibrations == 0 && pairings >= 1, "{name}"),
            }
        });
    }

    /// On a device without clock calibration, the first pairing of its clocks is taken at its
    /// first completion, and the command buffers that completion retires are placed by it: the
    /// device's first command buffer has positive GPU times, no earlier than its kernel times and
    /// no later than its completed handler, apart by its timestamps' own span, and one pairing
    /// has been taken.
    #[test]
    fn every_device_without_calibration_places_its_first_command_buffer_by_its_first_completion() {
        let options = || DeviceOptions {
            without: &crate::floor::CALIBRATED_TIMESTAMP_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            let core = device.core();
            assert!(core.calibrated.is_none(), "{name}: without calibration");
            let counters = device.counters();
            assert_eq!(
                counters.metrics().completion_pairings,
                0,
                "{name}: no pairing yet"
            );
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &buffer, 7);
            let handled: Arc<Mutex<Option<(u64, u64, u64)>>> = Arc::default();
            let read = Arc::clone(&handled);
            command_buffer
                .add_completed_handler(move |cb| {
                    let at = host_time();
                    *lock(&read) = Some((cb.gpu_start_time(), cb.gpu_end_time(), at));
                })
                .expect("a completed handler");
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(word(&buffer), 7, "{name}");
            let (start, end, at) = lock(&handled).expect("its completed handler ran");
            let (kernel_start, kernel_end) = (
                command_buffer.kernel_start_time(),
                command_buffer.kernel_end_time(),
            );
            println!(
                "{name}: the first command buffer: kernel {kernel_start}..{kernel_end}, GPU \
                 {start}..{end}, handler at {at}"
            );
            assert!(
                0 < kernel_start && kernel_start <= start && kernel_end <= end && end <= at,
                "{name}: kernel {kernel_start}..{kernel_end}, GPU {start}..{end}, handler {at}"
            );
            let stamped = lock(&core.stands.stamped).clone();
            let [pair] = stamped.as_slice() else {
                panic!("{name}: one command buffer's pair of timestamps: {stamped:?}");
            };
            assert_eq!(end - start, core.ticks.span(pair.start, pair.end), "{name}");
            assert_eq!(
                counters.metrics().completion_pairings,
                1,
                "{name}: one pairing"
            );
            assert_eq!(device.counters().metrics().calibrations, 0, "{name}");
            drop((command_buffer, queue, buffer, arena, device));
        });
    }

    /// One command buffer of [`shifted`]: the host time before its commit, and its GPU start and
    /// end.
    struct Placed {
        command_buffer: CommandBuffer,
        before: u64,
        gpu: (u64, u64),
    }

    /// Eight command buffers completed with each clock calibration read `nanos` late: each placed
    /// by its timestamps' own span, ended before its completed handler ran, and, on a device with
    /// clock calibration, at least one calibration read so. A device without one pairs at
    /// completions, which nothing shifts.
    fn shifted(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        buffer: &Buffer,
        nanos: i64,
    ) -> Vec<Placed> {
        let core = device.core();
        let calibrations = || device.counters().metrics().calibrations;
        (core.stands.calibration_shift).store(nanos, Ordering::Relaxed);
        // The first completion takes a pairing, a period after the device's own reading.
        thread::sleep(Duration::from_nanos(
            crate::times::CALIBRATION_PERIOD * 3 / 2,
        ));
        lock(&core.stands.stamped).clear();
        let read = calibrations();
        // Each command buffer's GPU start and end, and the host time its completed handler read.
        type Ends = Arc<Mutex<Vec<(u64, u64, u64)>>>;
        let ends: Ends = Arc::default();
        let committed: Vec<(CommandBuffer, u64)> = (0..8)
            .map(|index| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, buffer, index);
                let ends = Arc::clone(&ends);
                command_buffer
                    .add_completed_handler(move |cb| {
                        let at = host_time();
                        lock(&ends).push((cb.gpu_start_time(), cb.gpu_end_time(), at))
                    })
                    .expect("a completed handler");
                let before = host_time();
                command_buffer.commit().expect("a commit");
                (command_buffer, before)
            })
            .collect();
        for (command_buffer, _) in &committed {
            finished(name, command_buffer);
        }
        let ends = lock(&ends).clone();
        let spans: Vec<u64> = (lock(&core.stands.stamped).iter())
            .map(|pair| core.ticks.span(pair.start, pair.end))
            .collect();
        assert_eq!(
            (ends.len(), spans.len()),
            (8, 8),
            "{name}: every one placed"
        );
        for ((start, end, handled), span) in ends.iter().zip(&spans) {
            assert!(
                start <= end && end <= handled,
                "{name}: {start} {end} {handled}"
            );
            assert_eq!(end - start, *span, "{name}: the span of {start} {end}");
        }
        if core.calibrated.is_some() {
            assert!(calibrations() > read, "{name}: no calibration read shifted");
        }
        (committed.into_iter().zip(ends))
            .map(|((command_buffer, before), (start, end, _))| Placed {
                command_buffer,
                before,
                gpu: (start, end),
            })
            .collect()
    }

    /// A command buffer's GPU times are never later than the completion the runtime saw, by
    /// however much a pairing's host time trails its GPU tick, and stay apart by their
    /// timestamps' own span: on a device with clock calibration, each calibration here read a
    /// second late, whose placed times would fall after the completed handler ran; on one
    /// without, whose pairing is a completion seen after its end, as the device's clocks give it.
    #[test]
    fn every_device_places_gpu_times_by_the_completion_seen_and_keeps_their_span() {
        each_device_in_both_time_forms(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = device.new_command_queue(4).expect("a queue");
            let placed = shifted(name, &device, &queue, &buffer, 1_000_000_000);
            for (before, (start, end)) in placed.iter().map(|one| (one.before, one.gpu)) {
                assert!(before <= start, "{name}: {before} {start} {end}");
            }
        });
    }

    /// The command buffers of one round of the completion thread keep on the host's clock the
    /// order and the gaps they had on the GPU's, by however much the pairing that places them is
    /// late: on a device with clock calibration, each calibration here read a second late, which
    /// the first placed would move to its own end at the completion seen, and each after it
    /// again, so all would end there; on one without, whose pairing is the round's latest end, as
    /// the device's clocks give it. The completion side's rounds are held (`Done::hold_rounds`)
    /// until three command buffers have completed on the GPU, which one round then sees together, a
    /// period after the pairing before.
    #[test]
    fn every_device_keeps_the_gpus_order_among_the_command_buffers_of_a_round() {
        each_device_in_both_time_forms(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let core = device.core();
            let first = queue.command_buffer().expect("a command buffer");
            fill(&first, &buffer, 1);
            first.commit().expect("a commit");
            finished(name, &first);
            let held = core.done.hold_rounds();
            first.queue().set_run_for_test(BODY_RUN);
            core.stands
                .calibration_shift
                .store(1_000_000_000, Ordering::Relaxed);
            lock(&core.stands.stamped).clear();
            let pairings = || {
                let metrics = device.counters().metrics();
                metrics.calibrations + metrics.completion_pairings
            };
            let paired = pairings();
            let reached = || {
                // SAFETY: the progress semaphore is the device's.
                unsafe { (core.device).get_semaphore_counter_value(core.done.progress) }
                    .expect("the progress counter")
            };
            let before = reached();
            // Each a submission of its own, with a progress value of its own.
            let round: Vec<CommandBuffer> = (2..5)
                .map(|word| {
                    let submissions = || device.counters().metrics().submissions;
                    let sent = submissions();
                    let command_buffer = queue_fill(&queue, &buffer, word);
                    within("its submission", || submissions() > sent);
                    command_buffer
                })
                .collect();
            within("the three to complete on the GPU", || {
                reached() >= before + 3
            });
            // The round pairs the clocks again.
            thread::sleep(Duration::from_nanos(
                crate::times::CALIBRATION_PERIOD * 3 / 2,
            ));
            drop(held);
            for command_buffer in &round {
                finished(name, command_buffer);
            }
            assert_eq!(pairings() - paired, 1, "{name}: one round, one pairing");
            let pairs = lock(&core.stands.stamped).clone();
            let placed: Vec<(u64, u64)> = (round.iter())
                .map(|cb| (cb.gpu_start_time(), cb.gpu_end_time()))
                .collect();
            println!("{name}: a round of three: ticks {pairs:?}, placed {placed:?}");
            assert_eq!((pairs.len(), placed.len()), (3, 3), "{name}: each placed");
            for (pair, (start, end)) in pairs.iter().zip(&placed) {
                let span = core.ticks.span(pair.start, pair.end);
                assert_eq!(end - start, span, "{name}: the span of {start} {end}");
            }
            for (pairs, placed) in pairs.windows(2).zip(placed.windows(2)) {
                // From one's end to the next's start, each time a whole nanosecond.
                let ran = core.ticks.nanos(pairs[0].end, pairs[1].start);
                let gap = placed[1].0 as f64 - placed[0].1 as f64;
                assert!(
                    (gap - ran).abs() <= 2.0,
                    "{name}: {ran} ns apart on the GPU, placed {gap} ns apart: {placed:?}"
                );
            }
            drop((round, first, queue, buffer, arena, device));
        });
    }

    /// A command buffer's GPU times never begin before its kernel end, by however much a
    /// pairing's host time leads its GPU tick, and stay apart by their timestamps' own span: on a
    /// device with clock calibration, each calibration here read a second early, whose placed
    /// times would fall a second before their commits; on one without, whose pairing is a
    /// completion seen after its end, as the device's clocks give it. One an event's signal parts,
    /// whose first commands may go before it is scheduled, begins no earlier than its kernel start
    /// and ends no earlier than its kernel end.
    #[test]
    fn every_device_places_gpu_times_no_earlier_than_their_kernel_times() {
        each_device_in_both_time_forms(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = device.new_command_queue(4).expect("a queue");
            let kernel = |cb: &CommandBuffer| (cb.kernel_start_time(), cb.kernel_end_time());
            for one in shifted(name, &device, &queue, &buffer, -1_000_000_000) {
                let ((from, to), (start, end)) = (kernel(&one.command_buffer), one.gpu);
                assert!(
                    0 < from && from <= to && to <= start,
                    "{name}: kernel {from}..{to}, GPU {start}..{end}"
                );
            }
            // By a pairing of its own.
            thread::sleep(Duration::from_nanos(
                crate::times::CALIBRATION_PERIOD * 3 / 2,
            ));
            let event = shared_event(&device);
            let parted = queue.command_buffer().expect("a command buffer");
            fill(&parted, &buffer, 8);
            (parted.encode_signal_event(event.as_event(), 1)).expect("a signal");
            fill(&parted, &buffer, 9);
            parted.commit().expect("a commit");
            finished(name, &parted);
            let (from, to) = kernel(&parted);
            let (start, end) = (parted.gpu_start_time(), parted.gpu_end_time());
            assert!(
                0 < from && from <= to && from <= start && start <= end && to <= end,
                "{name}: parted: kernel {from}..{to}, GPU {start}..{end}"
            );
        });
    }

    /// The GPU's clock is paired with the host's at a completion once 100 ms have passed since the
    /// last pairing, never for each command buffer: none while the device idles, and for a burst
    /// of 32 command buffers one at its first completion and at most one more for each 100 ms it
    /// ran. A device with clock calibration also calibrates as it starts and never pairs at a
    /// completion; one without takes its first pairing at its first completion and never
    /// calibrates.
    #[test]
    fn every_device_calibrates_its_clock_once_a_period_at_a_completion() {
        each_device_in_both_time_forms(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let counters = &device.core().counters;
            let calibrated = device.core().calibrated.is_some();
            // The pairings of the device's form, and the other form's, which stay 0.
            let pairings = |counters: &crate::counters::Counters| match calibrated {
                true => counters.metrics().calibrations,
                false => counters.metrics().completion_pairings,
            };
            let others = |counters: &crate::counters::Counters| match calibrated {
                true => counters.metrics().completion_pairings,
                false => counters.metrics().calibrations,
            };
            match calibrated {
                true => within(name, || pairings(counters) >= 1),
                false => assert_eq!(pairings(counters), 0, "{name}: no completion yet"),
            }
            let at_start = pairings(counters);
            thread::sleep(Duration::from_millis(150));
            assert_eq!(
                pairings(counters),
                at_start,
                "{name}: no pairing without a completion"
            );
            let started = Instant::now();
            let burst: Vec<CommandBuffer> = (0..32)
                .map(|index| {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    fill(&command_buffer, &buffer, index);
                    command_buffer.commit().expect("a commit");
                    command_buffer
                })
                .collect();
            for command_buffer in &burst {
                finished(name, command_buffer);
            }
            let elapsed = started.elapsed();
            let added = pairings(counters) - at_start;
            let periods = elapsed.as_millis() as u64 / 100 + 1;
            assert!(
                (1..=periods).contains(&added),
                "{name}: {added} pairings for 32 command buffers in {elapsed:?}"
            );
            assert_eq!(others(counters), 0, "{name}: the other form's pairings");
            assert_eq!(word(&buffer), 31, "{name}");
            drop((burst, buffer, arena, queue, device));
        });
    }

    /// A pairing taken at a completion the thread saw late holds for its period all the same. The
    /// completion side's rounds are held (`Done::hold_rounds`) until 150 ms after the first command
    /// buffer completed on the GPU, so the device's first pairing, taken as they go on, trails
    /// that command buffer's end by as much, and the second's completion, seen soon after its end,
    /// moves the pairing's host time back by the difference. The third's completion then takes
    /// another only where 100 ms passed since the first was taken.
    #[test]
    fn every_device_without_calibration_keeps_a_pairing_its_period_though_a_completion_moves_it() {
        let options = || DeviceOptions {
            without: &crate::floor::CALIBRATED_TIMESTAMP_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            const HELD: u64 = crate::times::CALIBRATION_PERIOD * 3 / 2;
            let core = device.core();
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let held = core.done.hold_rounds();
            let submissions = counters.metrics().submissions;
            let first = queue_fill(&queue, &buffer, 1);
            within(name, || counters.metrics().submissions > submissions);
            (core.done.wait(core, core.work.progress())).expect("the first's submission");
            let completed = host_time();
            thread::sleep(Duration::from_nanos(HELD));
            let taken = Instant::now();
            drop(held);
            finished(name, &first);
            assert!(
                first.gpu_end_time() >= completed + HELD,
                "{name}: the first is placed where the thread saw it"
            );
            assert_eq!(
                counters.metrics().completion_pairings,
                1,
                "{name}: the first's"
            );
            let second = queue_fill(&queue, &buffer, 2);
            finished(name, &second);
            let third = queue_fill(&queue, &buffer, 3);
            finished(name, &third);
            let periods = taken.elapsed().as_nanos() as u64 / crate::times::CALIBRATION_PERIOD + 1;
            let pairings = counters.metrics().completion_pairings;
            println!(
                "{name}: {pairings} pairings in {:?}; GPU ends {} {} {}",
                taken.elapsed(),
                first.gpu_end_time(),
                second.gpu_end_time(),
                third.gpu_end_time()
            );
            assert!(
                (1..=periods).contains(&pairings),
                "{name}: {pairings} pairings in {:?}",
                taken.elapsed()
            );
            assert_eq!(word(&buffer), 3, "{name}");
            drop((first, second, third, queue, buffer, arena, device));
        });
    }

    /// A burst of 64 command buffers committed back to back with no wait: each submission ends at
    /// most sixteen of them, and a batch kept while three submissions run goes once they complete,
    /// with no host wait to send it.
    #[test]
    fn every_device_runs_a_burst_in_submissions_of_sixteen_at_most() {
        burst(64, 64);
    }

    /// The same burst through a queue of four places: each `command_buffer` past the fourth waits
    /// for one to retire, which sends nothing, and every command buffer completes in commit order.
    #[test]
    fn every_device_runs_a_burst_through_a_queue_of_four_places() {
        burst(64, 4);
    }

    /// `count` command buffers, each filling the same word with its index, committed back to back
    /// on a queue of `places`, then read once the last completes, which the test polls for.
    fn burst(count: u32, places: u32) {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = device.new_command_queue(places).expect("a queue");
            let before = device.counters().metrics();
            let burst: Vec<CommandBuffer> = (0..count)
                .map(|index| {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    fill(&command_buffer, &buffer, index);
                    command_buffer.commit().expect("a commit");
                    command_buffer
                })
                .collect();
            let last = burst.last().expect("a burst");
            within(name, || last.status() == CommandBufferStatus::Completed);
            for command_buffer in &burst {
                assert_eq!(
                    command_buffer.status(),
                    CommandBufferStatus::Completed,
                    "{name}"
                );
            }
            assert_eq!(word(&buffer), count - 1, "{name}");
            let submissions = device.counters().metrics().submissions - before.submissions;
            println!("{name}: {count} command buffers through {places} places in {submissions} submissions");
            assert!(
                submissions >= u64::from(count).div_ceil(crate::submit::GROUP as u64),
                "{name}: {submissions}"
            );
        });
    }

    /// A Private buffer of a whole block, for work that keeps the GPU busy.
    fn private(device: &Device) -> Buffer {
        let block = device
            .take_block(MemoryClass::Private, MemoryClass::Private.block_len())
            .expect("a Private block");
        device
            .new_buffer(block.id, 0, MemoryClass::Private.block_len(), None)
            .expect("a buffer")
    }

    /// Busy work a queue keeps in flight until the test lets it end. Ahead of it, the test submits
    /// on the runtime's `VkQueue`, under its lock, one batch of its own that waits for a timeline
    /// semaphore to reach 1, which only the host signals ([`Busy::open`]). A semaphore wait's
    /// second synchronization scope holds every command later in submission order, so each busy
    /// command buffer (a fill of a block) is submitted and in flight and does not complete before
    /// the test's checks are made, however fast the device or however loaded the host. A wait
    /// submitted before its signal is defined for a timeline semaphore, and the host signals it
    /// with `vkSignalSemaphore` (an event the host sets while a command buffer waiting on it is
    /// pending is not: `VUID-vkSetEvent-event-09543`). Dropped, it opens the work and waits for
    /// each busy command buffer and for its own batch, so a failed check does not leave the
    /// device's work waiting forever. A device test must not wait for an earlier command buffer's
    /// completion while a later raw batch, such as this gate, waits for the test's host: on a
    /// driver whose query read waits for the device's idle (lavapipe, `lvp_query.c:122`), the
    /// earlier command buffer's status and handlers trail that batch.
    pub(crate) struct Busy {
        device: Device,
        semaphore: vk::Semaphore,
        /// Signalled as the test's own batch completes.
        gate: vk::Fence,
        work: Buffer,
        running: Vec<CommandBuffer>,
    }

    impl Busy {
        pub(crate) fn new(device: &Device) -> Busy {
            let core = device.core();
            let mut timeline = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut timeline);
            // SAFETY: the device is live; the semaphore and the fence are destroyed in `drop`.
            let (semaphore, gate) = unsafe {
                (
                    (core.device.create_semaphore(&info, None)).expect("a timeline semaphore"),
                    (core
                        .device
                        .create_fence(&vk::FenceCreateInfo::default(), None))
                    .expect("a fence"),
                )
            };
            let wait = [vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .value(1)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let batch = [vk::SubmitInfo2::default().wait_semaphore_infos(&wait)];
            let queue = lock(&core.queue);
            // SAFETY: the queue is held for the call; the batch only waits.
            unsafe { core.device.queue_submit2(*queue, &batch, gate) }.expect("the gate's batch");
            drop(queue);
            Busy {
                device: device.clone(),
                semaphore,
                gate,
                work: private(device),
                running: Vec::new(),
            }
        }

        /// Commits a busy command buffer on `queue`, returned once its submission is counted, so
        /// each is a submission of its own: committed after the one before it was submitted, it
        /// cannot join that one's group. A submit thread that wakes late (a loaded host) otherwise
        /// takes two commits into one group; the queue then has a submission fewer in flight than
        /// the test counts, and holds nothing behind them.
        pub(crate) fn commit(&mut self, name: &str, queue: &CommandQueue) -> CommandBuffer {
            let device = &self.device;
            let before = device.counters().metrics().submissions;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let (target, offset) = self.work.device_range();
            // A page: the batch ahead of it holds it in flight, whatever it does, and its own GPU
            // run stays short on every device, as the queue's expected run reads it
            // (`QueueInner::ran`).
            let size = self.work.length().min(4096);
            command_buffer
                .record_for_test(&[&self.work], |device, command| {
                    // SAFETY: the command buffer is recording outside any render pass; the range
                    // is the buffer's, in whole words.
                    unsafe { device.cmd_fill_buffer(command, target, offset, size, 1) };
                })
                .expect("a fill");
            command_buffer.commit().expect("a commit");
            within(name, || device.counters().metrics().submissions > before);
            self.running.push(command_buffer.clone());
            command_buffer
        }

        /// The busy command buffers committed, in commit order.
        fn running(&self) -> &[CommandBuffer] {
            &self.running
        }

        /// Lets the busy work end: the host signals the semaphore to 1. A second call changes
        /// nothing, nor does one after the driver ended the wait by itself (KosmicKrisp's after
        /// 4 s): the validation layer takes the semaphore for signalled once the batch completed.
        pub(crate) fn open(&self) {
            let device = &self.device.core().device;
            // SAFETY: the semaphore is the device's timeline semaphore.
            let value = unsafe { device.get_semaphore_counter_value(self.semaphore) }
                .expect("the semaphore's value");
            // SAFETY: the fence is the device's, live until this value drops.
            let waited =
                unsafe { device.get_fence_status(self.gate) }.expect("the gate's batch's fence");
            if value == 0 && !waited {
                let signal = vk::SemaphoreSignalInfo::default()
                    .semaphore(self.semaphore)
                    .value(1);
                // SAFETY: only this thread signals it, and 1 is above its value.
                unsafe { device.signal_semaphore(&signal) }.expect("a host signal");
            }
        }
    }

    impl Drop for Busy {
        fn drop(&mut self) {
            self.open();
            for command_buffer in &self.running {
                command_buffer
                    .wait_until_completed()
                    .expect("a wait outside a scheduled handler");
            }
            let device = &self.device.core().device;
            // SAFETY: the gate's batch, the only one that names the semaphore, completed once the
            // fence is signalled.
            unsafe {
                (device.wait_for_fences(&[self.gate], true, u64::MAX)).expect("the gate's batch");
                device.destroy_fence(self.gate, None);
                device.destroy_semaphore(self.semaphore, None);
            }
        }
    }

    /// One segment of the next group's submission waits on the GPU for a semaphore that only the
    /// host signals (`Work::hold_next`), as this drops. For a device whose earlier completions are
    /// seen while a later batch waits, as [`Busy`] says.
    pub(crate) struct Latch {
        device: Device,
        semaphore: vk::Semaphore,
    }

    impl Latch {
        pub(crate) fn on_the_next(device: &Device, at: HoldAt) -> Latch {
            let core = device.core();
            let semaphore = crate::complete::timeline(&core.device).expect("a timeline semaphore");
            core.work.hold_next(at, semaphore, 1);
            Latch {
                device: device.clone(),
                semaphore,
            }
        }
    }

    impl Drop for Latch {
        fn drop(&mut self) {
            let core = self.device.core();
            core.work.hold_none();
            let signal = vk::SemaphoreSignalInfo::default()
                .semaphore(self.semaphore)
                .value(1);
            // SAFETY: only this signals it, a timeline semaphore of the device's, and once.
            unsafe { core.device.signal_semaphore(&signal) }.expect("a host signal");
            core.wait_idle();
            // SAFETY: no submission takes it from here on, and the device was idle since the one
            // that did went.
            unsafe { core.device.destroy_semaphore(self.semaphore, None) };
        }
    }

    /// The submissions a queue keeps in flight before it holds a group ([`IN_FLIGHT`]).
    const AHEAD: u64 = IN_FLIGHT as u64;

    /// The expected GPU run [`behind_busy`] sets on its queue: 1 ms, so up to sixteen held command
    /// buffers join one group within `submit::GROUP_RUN`.
    pub(crate) const BODY_RUN: u64 = 1_000_000;

    /// How long a test holds work, by a plain sleep, after it reads a host time that the work's GPU
    /// times must follow: 1 ms. The completion thread places GPU times on the host clock by the
    /// device's last pairing of the two clocks (`times::Calibration`), to within the calibration's
    /// deviation plus the GPU tick's drift since that pairing, taken at most
    /// `times::CALIBRATION_PERIOD` (100 ms) before; with no gap a GPU time can sit before a host
    /// time read just before its work began or ended (the README's "Queues, command buffers and
    /// events"). 1 ms is over 13 times the largest median deviation the README records (72.6 us, an
    /// Iris Xe with its GPU idle), and the two clocks would have to drift 1% over the 100 ms
    /// between pairings to use it up.
    pub(crate) const HOST_MARGIN: Duration = Duration::from_millis(1);

    /// Runs `body` with as many busy command buffers committed on `queue` as a queue keeps in
    /// flight ([`IN_FLIGHT`]), each a submission of its own ([`Busy::commit`]), so its next commit
    /// is held while they wait for the host. `body` takes the busy work, the submissions counted
    /// before it, and the progress the completion thread had seen before it
    /// (`Done::completed`): every earlier command buffer's, so the progress stays there until the
    /// body opens the busy work ([`Busy::open`]) and the completion thread sees a busy one
    /// complete, and a held group goes no earlier than that. The busy work is opened after `body`
    /// where it did not, and waited for. First a command buffer of the queue with no commands of
    /// its own runs and retires. Then the queue's expected GPU run is set to [`BODY_RUN`], the test's own input, so the command
    /// buffers held behind the busy work join one group (`submit::GROUP_RUN`) however long that
    /// command buffer's run measured on a loaded host. A group sent after the busy work opens is
    /// sent at the run its retirements leave, which a loaded host can raise past the bound: a
    /// body that counts a group's submissions sends it first (`CommandQueue::send_now`).
    pub(crate) fn behind_busy(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        body: impl FnOnce(&Busy, u64, u64),
    ) {
        let first = queue.command_buffer().expect("a command buffer");
        (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
        first.commit().expect("a commit");
        finished(name, &first);
        first.queue().set_run_for_test(BODY_RUN);
        let before = device.counters().metrics().submissions;
        let seen = device.core().done.completed();
        let mut busy = Busy::new(device);
        for _ in 0..IN_FLIGHT {
            busy.commit(name, queue);
        }
        body(&busy, before, seen);
        busy.open();
        for command_buffer in busy.running() {
            finished(name, command_buffer);
        }
    }

    /// A write on a queue with nothing running is submitted at once, so a command buffer of
    /// another queue committed after it reads the write, with no fence or event between them:
    /// every queue's submissions go to the device's one `VkQueue`, each segment ending in a barrier
    /// that reaches the commands after it. A third queue's busy work holds the GPU, so neither
    /// runs before both are submitted, and puts as many submissions in flight across the device
    /// as a queue keeps before it groups: the writer's queue groups on its own count alone.
    /// Metal's hazard tracking orders the same pair of tracked buffers where the writer's queue
    /// has nothing ahead of it, and not where its queue's own work is ahead of it (the README's
    /// "Queues, command buffers and events").
    #[test]
    fn every_device_submits_a_write_on_an_idle_queue_before_another_queues_later_read() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (written, read) = (arena.buffer(), arena.buffer());
            let (busy_queue, writer_queue, reader_queue) =
                (queue(&device), queue(&device), queue(&device));
            behind_busy(name, &device, &busy_queue, |busy, _, _| {
                let sent = || device.counters().metrics().submissions;
                let before = sent();
                let writer = queue_fill(&writer_queue, &written, 0x5a5a_5a5a);
                within(name, || sent() > before);
                let reader = reader_queue.command_buffer().expect("a command buffer");
                let mut blit = reader.blit_command_encoder().expect("an encoder");
                (blit.copy_from_buffer_to_buffer(&written, 0, &read, 0, 256)).expect("a copy");
                blit.end_encoding();
                reader.commit().expect("a commit");
                within(name, || sent() > before + 1);
                busy.open();
                finished(name, &reader);
                finished(name, &writer);
                assert_eq!((writer.error(), reader.error()), (None, None), "{name}");
            });
            assert_eq!(word(&read), 0x5a5a_5a5a, "{name}: the read sees the write");
            drop((
                written,
                read,
                arena,
                busy_queue,
                writer_queue,
                reader_queue,
                device,
            ));
        });
    }

    /// An ordinary command buffer is already scheduled while held for room. Wait for its
    /// submitted handler to commit a read on another queue, whose copy must see the fill.
    #[test]
    fn every_device_runs_a_submitted_handler_once_the_command_buffer_is_submitted() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (written, read) = (arena.buffer(), arena.buffer());
            let (writer, reader) = (queue(&device), queue(&device));
            let noted = |cb: &CommandBuffer| {
                let log = Log::default();
                log.handlers("cb", cb);
                for label in ["first", "second"] {
                    let log = log.clone();
                    cb.add_submitted_handler(move |cb| {
                        let refused = matches!(
                            cb.wait_until_completed(),
                            Err(Error::Refused(Refusal::WaitOnOwnThread))
                        );
                        log.push(format!("{label} {refused}"));
                    })
                    .unwrap();
                }
                log
            };
            let expected = [
                "cb scheduled Scheduled",
                "first true",
                "second true",
                "cb completed Completed None",
            ];
            behind_busy(name, &device, &writer, |busy, _, _| {
                let held = writer.command_buffer().unwrap();
                fill(&held, &written, 0x5a5a_5a5a);
                let log = noted(&held);
                held.commit().unwrap();
                held.wait_until_scheduled().unwrap();
                assert_eq!(
                    device.core().work.in_flight(held.queue()),
                    (IN_FLIGHT, true),
                    "{name}"
                );
                assert_eq!(log.lines(), [expected[0]], "{name}: held");
                assert!(matches!(
                    held.add_submitted_handler(|_| {}),
                    Err(Error::Refused(Refusal::Committed))
                ));

                let copy = reader.command_buffer().unwrap();
                let mut blit = copy.blit_command_encoder().unwrap();
                blit.copy_from_buffer_to_buffer(&written, 0, &read, 0, 256)
                    .unwrap();
                blit.end_encoding();
                busy.open();
                within(name, || log.lines().len() >= 2);
                copy.commit().unwrap();
                finished(name, &copy);
                finished(name, &held);
                assert_eq!(log.lines(), expected, "{name}: submitted");
                assert_eq!(word(&read), 0x5a5a_5a5a, "{name}: the reader sees the fill");
            });
            for empty in [false, true] {
                let cb = reader.command_buffer().unwrap();
                if !empty {
                    fill(&cb, &written, 0x1212_1212);
                }
                let log = noted(&cb);
                cb.commit().unwrap();
                finished(name, &cb);
                // Its scheduled handler, on another thread, may run beside them.
                let mut lines = log.lines();
                let scheduled = (lines.iter()).position(|line| line == expected[0]);
                lines.remove(scheduled.expect("its scheduled handler ran"));
                assert_eq!(lines, expected[1..], "{name}: empty {empty}");
            }
        });
    }

    /// What [`wait_split`] saw: whether the copy completed within ten seconds, and the bytes of
    /// the copy and of the buffer it copied, each as runs of one value, `(value, count)`.
    type WaitSplit = (bool, Vec<(u8, usize)>, Vec<(u8, usize)>);

    /// Metal's answer to [`wait_split`]: the copy completes while the first waits for its signal,
    /// and reads the fill before the wait and not the one after it (the conformance case
    /// event-signaller-of-a-wait, M3 Max).
    fn metal_wait_split() -> WaitSplit {
        (true, vec![(1, 128), (0, 128)], vec![(1, 128), (3, 128)])
    }

    /// On `waiting`, a command buffer fills the first half of a tracked buffer with 1, waits for a
    /// shared event's value 1, then fills the second half with 3; on `signalling`, one committed
    /// after it copies the buffer and signals that value, and with `send` the host sends it
    /// (`send_now`, as a host wait for it sends it). The submit thread, parked in a pass
    /// ([`park_submits`]), first looks at the two once both are committed and the second sent:
    /// `parked` runs once it is parked, before either is recorded, and `busy`'s work opens once it is
    /// released.
    /// Where the copy has not completed within ten seconds, the host sets the value, so both
    /// finish and the case fails instead of stalling.
    fn wait_split(
        name: &str,
        device: &Device,
        waiting: &CommandQueue,
        signalling: &CommandQueue,
        parked: impl FnOnce(),
        send: bool,
        busy: Option<&Busy>,
    ) -> WaitSplit {
        let mut arena = Arena::new(device);
        let (written, copied) = (arena.buffer(), arena.buffer());
        let event = shared_event(device);
        let (parker, release) = park_submits(device);
        parked();
        let waiter = waiting.command_buffer().expect("a command buffer");
        let mut blit = waiter.blit_command_encoder().expect("an encoder");
        (blit.fill_buffer(&written, 0..128, 1)).expect("a fill");
        blit.end_encoding();
        (waiter.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
        let mut blit = waiter.blit_command_encoder().expect("an encoder");
        (blit.fill_buffer(&written, 128..256, 3)).expect("a fill");
        blit.end_encoding();
        waiter.commit().expect("a commit");
        let signaller = signalling.command_buffer().expect("a command buffer");
        let mut blit = signaller.blit_command_encoder().expect("an encoder");
        (blit.copy_from_buffer_to_buffer(&written, 0, &copied, 0, 256)).expect("a copy");
        blit.end_encoding();
        (signaller.encode_signal_event(event.as_event(), 1)).expect("a signal");
        signaller.commit().expect("a commit");
        if send {
            signalling.send_now(&signaller);
        }
        drop(release);
        if let Some(busy) = busy {
            busy.open();
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while signaller.status() != CommandBufferStatus::Completed && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        let ran = signaller.status() == CommandBufferStatus::Completed;
        if !ran {
            event.set_signaled_value(1);
        }
        for command_buffer in [&waiter, &signaller, &parker] {
            finished(name, command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }
        let runs = |buffer: &Buffer| {
            let contents = buffer.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive and 256 bytes long, and no command writes it now.
            let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 256) };
            let mut runs: Vec<(u8, usize)> = Vec::new();
            for &byte in bytes {
                match runs.last_mut() {
                    Some((value, count)) if *value == byte => *count += 1,
                    _ => runs.push((byte, 1)),
                }
            }
            runs
        };
        (ran, runs(&copied), runs(&written))
    }

    /// [`wait_split`] on two idle queues, the copy sent: Metal submits the first command buffer
    /// at its commit, its queue having nothing ahead of it, so its hazard tracking orders the copy
    /// after the fill before the wait.
    #[test]
    fn every_device_copies_an_idle_queues_fill_before_its_wait_into_a_later_sharer_it_sends() {
        each_device(|name, _, device| {
            let (waiting, signalling) = (queue(&device), queue(&device));
            let seen = wait_split(name, &device, &waiting, &signalling, || {}, true, None);
            assert_eq!(
                seen,
                metal_wait_split(),
                "{name}: (completed, copy, buffer)"
            );
        });
    }

    /// [`wait_split`] with a third queue's busy work holding the GPU and filling the device's
    /// room ([`behind_busy`]), the copy sent: the first command buffer's queue has nothing ahead
    /// of it, so the copy still waits for its fill before the wait, as on Metal.
    #[test]
    fn every_device_copies_an_idle_queues_fill_before_its_wait_behind_busy_work() {
        each_device(|name, _, device| {
            let (busy_queue, waiting, signalling) =
                (queue(&device), queue(&device), queue(&device));
            let mut seen = None;
            behind_busy(name, &device, &busy_queue, |busy, _, _| {
                let split = wait_split(
                    name,
                    &device,
                    &waiting,
                    &signalling,
                    || {},
                    true,
                    Some(busy),
                );
                seen = Some(split);
            });
            assert_eq!(
                seen,
                Some(metal_wait_split()),
                "{name}: (completed, copy, buffer)"
            );
        });
    }

    /// [`wait_split`] where the first command buffer's queue ran one command buffer before it,
    /// held on the GPU by the busy gate ([`Busy::new`]) until the submit thread is parked, then
    /// let complete before the first is committed, so the thread has not seen it complete; the
    /// copy is not sent. The queue has nothing ahead of it, so the copy waits for its fill before
    /// the wait, as on Metal.
    #[test]
    fn every_device_copies_a_fill_before_its_wait_on_a_queue_whose_last_work_completed() {
        each_device(|name, _, device| {
            let (waiting, signalling) = (queue(&device), queue(&device));
            let busy = Busy::new(&device);
            let earlier = waiting.command_buffer().expect("a command buffer");
            (earlier.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            earlier.commit().expect("a commit");
            let completed = || {
                busy.open();
                finished(name, &earlier);
                assert_eq!(earlier.error(), None, "{name}");
            };
            let seen = wait_split(name, &device, &waiting, &signalling, completed, false, None);
            assert_eq!(
                seen,
                metal_wait_split(),
                "{name}: (completed, copy, buffer)"
            );
        });
    }

    /// The expected run of queue A of [`two_queues`]: past `GROUP_RUN` with one more behind its
    /// oldest submission, so it has room for two.
    const LONG_RUN: u64 = 20_000_000;

    /// Two queues behind the busy gate ([`Busy::new`]), so nothing they submit completes until it
    /// opens. Neither submits anything ahead of it: the submit thread takes in what completed only
    /// as a pass begins, so an earlier command buffer's submission, seen complete here, could still
    /// fill a place of A's in a pass that a loaded host leaves running. A, its expected run
    /// [`LONG_RUN`], commits five command buffers, then B, its run [`BODY_RUN`], one. Each copies
    /// the cursor's word to its own word of the log, then fills the cursor with its number, 1 to 5
    /// for A's and 6 for B's, so the log names the command buffer that ran just before each (0 for
    /// none). `encode(number, command_buffer, after)` encodes before (`after` false) and after that
    /// copy and fill. A's held work is checked before `body` runs and B commits: A1 and A2
    /// submitted, the rest each scheduled with its scheduled handler run, `held` saying whether A
    /// holds a group and how many A holds for room, not yet in a group (`Metrics::held_for_room`):
    /// A3 in a group and A4 and A5 for room, or, where A3 signals an event, A3 to A5 for room. B's
    /// is staged, or held for an event's value, before the gate opens. Returns the log of A1 to B1
    /// once each completed.
    pub(crate) fn two_queues(
        name: &str,
        device: &Device,
        held: (bool, u64),
        encode: impl Fn(u32, &CommandBuffer, bool),
        body: impl FnOnce(&CommandQueue, &[CommandBuffer]),
    ) -> Vec<u32> {
        let mut arena = Arena::new(device);
        let (log, cursor) = (arena.buffer(), arena.buffer());
        let (a, b) = (queue(device), queue(device));
        for (queue, run) in [(&a, LONG_RUN), (&b, BODY_RUN)] {
            let probe = queue.command_buffer().expect("a command buffer");
            probe.queue().set_run_for_test(run);
        }
        let busy = Busy::new(device);
        let scheduled = Arc::new(AtomicUsize::new(0));
        let logged = |queue: &CommandQueue, number: u32| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode(number, &command_buffer, false);
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let at = u64::from(number) * 4;
            (blit.copy_from_buffer_to_buffer(&cursor, 0, &log, at, 4)).expect("a copy");
            (blit.fill_buffer(&cursor, 0..4, number as u8)).expect("a fill");
            blit.end_encoding();
            encode(number, &command_buffer, true);
            let counted = Arc::clone(&scheduled);
            (command_buffer.add_scheduled_handler(move |_| {
                counted.fetch_add(1, Ordering::SeqCst);
            }))
            .expect("a handler");
            command_buffer.commit().expect("a commit");
            command_buffer
        };
        let (group, held_for_room) = held;
        let held = device.counters().metrics().held_for_room;
        let a_work: Vec<CommandBuffer> = (1..=5).map(|number| logged(&a, number)).collect();
        within(name, || scheduled.load(Ordering::SeqCst) == 5);
        let statuses: Vec<_> = a_work.iter().map(CommandBuffer::status).collect();
        assert_eq!(
            (statuses, device.core().work.in_flight(a_work[0].queue())),
            (vec![CommandBufferStatus::Scheduled; 5], (2, group)),
            "{name}: A's held work, each scheduled"
        );
        let counted = device.counters().metrics().held_for_room - held;
        assert_eq!(counted, held_for_room, "{name}: A's held for room");
        body(&a, &a_work);
        let b_work = logged(&b, 6);
        within(name, || {
            b_work.status() != CommandBufferStatus::Committed || device.core().work.holding() == 1
        });
        busy.open();
        for command_buffer in a_work.iter().chain([&b_work]) {
            finished(name, command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }
        let contents = log.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive and 256 bytes long, and no command writes it now.
        let words = |at: usize| unsafe { contents.cast::<u32>().as_ptr().add(at).read_volatile() };
        (1..=6).map(|at| words(at) & 0xff).collect()
    }

    /// Keeps the submit thread in one pass (`crate::submit`), begun before [`OnePass::new`]
    /// returns, until this drops, as a host that wakes the thread late can: it takes every commit
    /// made meanwhile, and nothing that completes. A thread of its own commits one command buffer
    /// after another, each on a new queue, so each goes at once, and the pass stands at a gate
    /// (`GateAt::Submitting`) before a submission until the next is committed.
    struct OnePass {
        stop: Arc<AtomicBool>,
        commits: Option<thread::JoinHandle<()>>,
    }

    impl OnePass {
        fn new(device: &Device) -> OnePass {
            let stop = Arc::new(AtomicBool::new(false));
            let (begun, begins) = mpsc::channel::<()>();
            let (device, stopped) = (device.clone(), Arc::clone(&stop));
            let commits = thread::spawn(move || {
                let mut last: Option<mpsc::Sender<()>> = None;
                while !stopped.load(Ordering::SeqCst) {
                    let (entered, enters) = mpsc::channel::<()>();
                    let (release, released) = mpsc::channel::<()>();
                    let next = queue(&device).command_buffer().expect("a command buffer");
                    (next.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
                    (device.core().pool).gate(GateAt::Submitting, (entered, released));
                    next.commit().expect("a commit");
                    // The gate before opens as its sender drops.
                    drop(last.replace(release));
                    enters.recv().expect("the pass at the gate");
                    let _ = begun.send(());
                }
            });
            begins.recv().expect("the pass begins");
            OnePass {
                stop,
                commits: Some(commits),
            }
        }
    }

    impl Drop for OnePass {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(Err(panic)) = self.commits.take().map(thread::JoinHandle::join) {
                if !thread::panicking() {
                    std::panic::resume_unwind(panic);
                }
            }
        }
    }

    /// [`two_queues`] finds A's work held as it says where one pass of the submit thread runs from
    /// before its first commit until that check ([`OnePass`]), so the thread takes in none of
    /// what completes meanwhile. The log is that of
    /// [`every_device_runs_a_queues_command_buffer_ahead_of_another_queues_backlog`].
    #[test]
    fn every_device_holds_a_queues_backlog_alike_in_a_pass_begun_before_it() {
        each_device(|name, _, device| {
            let pass = OnePass::new(&device);
            let encode = |_: u32, _: &CommandBuffer, _: bool| {};
            let log = two_queues(name, &device, (true, 2), encode, |_, _| drop(pass));
            assert_eq!(log, [0, 1, 6, 3, 4, 2], "{name}: the one run before each");
        });
    }

    /// One queue's command buffer committed after another queue's backlog runs ahead of all but
    /// two of it: behind A1 and A2, the two A keeps on the `VkQueue`, B1 runs, then A3 to A5.
    #[test]
    fn every_device_runs_a_queues_command_buffer_ahead_of_another_queues_backlog() {
        each_device(|name, _, device| {
            let log = two_queues(name, &device, (true, 2), |_, _, _| {}, |_, _| {});
            assert_eq!(log, [0, 1, 6, 3, 4, 2], "{name}: the one run before each");
        });
    }

    /// A host wait for A4 (here its hint, `send_now`) sends A through to it, A5 staying held: B1
    /// then runs after A4.
    #[test]
    fn every_device_sends_a_queue_through_to_a_host_waits_command_buffer() {
        each_device(|name, _, device| {
            let body = |a: &CommandQueue, a_work: &[CommandBuffer]| {
                a.send_now(&a_work[3]);
                let work = &device.core().work;
                within(name, || work.in_flight(a_work[0].queue()) == (4, true));
            };
            let log = two_queues(name, &device, (true, 2), |_, _, _| {}, body);
            assert_eq!(log, [0, 1, 2, 3, 6, 4], "{name}: the one run before each");
        });
    }

    /// The consumer's cross-queue order, a timeline: A5, held for room, signals a shared event's
    /// value that B1 waits for. B1 is held for the value until A5's signal is submitted, so it
    /// runs after A1 to A5, which complete in order: a queue's signal never completes before
    /// that queue's earlier command buffers. That order held before the room rule too, every
    /// queue then on the `VkQueue` at once: there only A's held count (`two_queues`) fails, so
    /// the test guards the order under the rule and proves none of the rule's own. The two-queue
    /// tests and the fence's carry those.
    #[test]
    fn every_device_runs_a_wait_for_a_held_queues_signal_after_all_of_that_queue() {
        each_device(|name, _, device| {
            let event = shared_event(&device);
            let encode = |number: u32, command_buffer: &CommandBuffer, after: bool| {
                match (number, after) {
                    (5, true) => command_buffer.encode_signal_event(event.as_event(), 1),
                    (6, false) => command_buffer.encode_wait_for_event(event.as_event(), 1),
                    _ => Ok(()),
                }
                .expect("an event's signal or wait")
            };
            let log = two_queues(name, &device, (true, 2), encode, |_, _| {});
            assert_eq!(log, [0, 1, 2, 3, 4, 5], "{name}: the one run before each");
        });
    }

    /// A queue whose every command buffer signals an event keeps on the `VkQueue` only what it
    /// has room for too: A1 to A5 each signal a shared event's value, their number, and A3 to A5,
    /// whose signals would each send a group at once, wait for room unstaged, so B1 runs after A1
    /// and A2 as it does behind work that signals nothing.
    #[test]
    fn every_device_runs_a_queues_command_buffer_ahead_of_another_queues_signals() {
        each_device(|name, _, device| {
            let event = shared_event(&device);
            let encode = |number: u32, command_buffer: &CommandBuffer, after: bool| {
                if number <= 5 && after {
                    let signal =
                        command_buffer.encode_signal_event(event.as_event(), number.into());
                    signal.expect("an event's signal");
                }
            };
            let log = two_queues(name, &device, (false, 3), encode, |_, _| {});
            assert_eq!(log, [0, 1, 6, 3, 4, 2], "{name}: the one run before each");
        });
    }

    /// Held work waits for room until the completion side sees a completion: with its rounds held
    /// (`Done::hold_rounds`), A1 and A2 go, room for two, and A3 is held in a group, though A1 and A2
    /// may have ended on the GPU, until a round sees them complete. An
    /// empty command buffer committed after A3 on another queue, scheduled, shows the submit
    /// thread has looked at A3.
    #[test]
    fn every_device_holds_work_for_room_until_a_round_sees_a_completion() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let (a, other) = (queue(&device), queue(&device));
            let probe = a.command_buffer().expect("a command buffer");
            probe.queue().set_run_for_test(LONG_RUN);
            drop(probe);
            let rounds = device.core().done.hold_rounds();
            let before = device.counters().metrics().submissions;
            let held: Vec<CommandBuffer> =
                (1..=3).map(|word| queue_fill(&a, &buffer, word)).collect();
            let looked = other.command_buffer().expect("a command buffer");
            looked.commit().expect("a commit");
            within(name, || looked.status() != CommandBufferStatus::Committed);
            assert_eq!(
                (
                    device.core().work.in_flight(held[0].queue()),
                    device.counters().metrics().submissions - before,
                ),
                ((2, true), 2),
                "{name}: A3 held until a round"
            );
            drop(rounds);
            for command_buffer in &held {
                finished(name, command_buffer);
            }
            assert_eq!(word(&buffer), 3, "{name}");
            drop((looked, held, buffer, arena, a, other, device));
        });
    }

    /// Command buffers of one queue committed and ready when the submit thread stages the first go
    /// with it, in one submission, as far as its group takes them: with the thread paused
    /// ([`Work::pause`](crate::submit::Work::pause)), five short command buffers (their queue's
    /// expected run [`BODY_RUN`]) are committed on a queue with nothing in flight. Resumed, the
    /// thread stages the first and, before it goes for room, each next one behind it, so the
    /// first four, as many as a group takes while none of its queue's command buffers retires
    /// ([`UNSEEN_JOINS`]), go in one submission and the fifth in a second, each command buffer
    /// at the progress value the thread gave it ([`Work::assigned`](crate::submit::Work::assigned)).
    #[test]
    fn every_device_sends_command_buffers_committed_and_ready_in_one_submission() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let probe = queue.command_buffer().expect("a command buffer");
            probe.queue().set_run_for_test(BODY_RUN);
            drop(probe);
            let (core, counters) = (device.core(), device.counters());
            let (before, given) = (counters.metrics().submissions, core.work.assigned().len());
            core.work.pause();
            let work: Vec<CommandBuffer> = (1..=5)
                .map(|word| queue_fill(&queue, &buffer, word))
                .collect();
            core.work.resume();
            for command_buffer in &work {
                finished(name, command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
            }
            let mut sizes: Vec<(u64, usize)> = Vec::new();
            for (_, value) in core.work.assigned().split_off(given) {
                match sizes.last_mut() {
                    Some((last, count)) if *last == value => *count += 1,
                    _ => sizes.push((value, 1)),
                }
            }
            let sizes: Vec<usize> = sizes.into_iter().map(|(_, count)| count).collect();
            assert_eq!(
                (sizes, counters.metrics().submissions - before),
                (vec![UNSEEN_JOINS, 5 - UNSEEN_JOINS], 2),
                "{name}: the command buffers of each submission, in order, and the submissions"
            );
            assert_eq!(word(&buffer), 5, "{name}: the last fill");
            drop((work, buffer, arena, queue, device));
        });
    }

    /// The submit thread records the barriers of the uploads a submission carries once for the
    /// submission ([`Metrics::submit_barriers`]): one barrier moves home every new texture they
    /// keep, the textures' zeroing takes one more after it
    /// ([`Metrics::texture_clear_barriers`]), and one ends the last upload. So the uploads of two
    /// commits that go in one submission count two submit barriers and one zeroing barrier fewer
    /// than in two submissions, and the barriers recorded at the calls, the rest of
    /// [`Metrics::barriers`] (the replay matrix's `encode_barriers`), do not move. Two runs on one
    /// queue, each with the submit thread paused
    /// ([`Work::pause`](crate::submit::Work::pause)): a new Private texture is made at an index
    /// and a command buffer of one fill committed, then a second texture and a second command
    /// buffer, and the thread resumes; the textures go once both retire, so the next run takes
    /// their indices again. In the first the queue's expected run is [`GROUP_RUN`], so the
    /// first command buffer's group takes no other ([`joins`](crate::submit::joins)), and each
    /// goes with its commit's upload in a submission of its own; in the second it is
    /// [`BODY_RUN`], so the thread takes the second command buffer into the first's group before
    /// it goes, and both go with both uploads in one, as the progress values the thread gave
    /// them say ([`Work::assigned`](crate::submit::Work::assigned),
    /// [`Work::ready_point`](crate::submit::Work::ready_point)).
    #[test]
    fn every_device_counts_the_upload_barriers_of_two_commits_once_in_one_submission() {
        use crate::{IndexClass, PixelFormat, StorageMode, TextureDescriptor, TextureType};
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let (core, counters) = (device.core(), device.counters());
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 16, 16);
            d.storage_mode = StorageMode::Private;
            // The submissions, the submit thread's barriers, the zeroing's and the rest.
            let read = || {
                let m = counters.metrics();
                let calls = m.barriers - m.submit_barriers - m.texture_clear_barriers;
                [
                    m.submissions,
                    m.submit_barriers,
                    m.texture_clear_barriers,
                    calls,
                ]
            };
            // One run, the queue's expected run `run`: the progress value each command buffer went
            // at, the one each commit's upload went at, and what `read` counted meanwhile.
            let pair = |run: u64| {
                let before = read();
                let given = core.work.assigned().len();
                let first = queue.command_buffer().expect("a command buffer");
                first.queue().set_run_for_test(run);
                core.work.pause();
                let paused = Resume(&core.work);
                let new = |index| {
                    (device.new_texture(&d, Some(index)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                };
                let a = new(4096);
                let a_went = core.work.ready_point();
                fill(&first, &buffer, 1);
                first.commit().expect("a commit");
                let b = new(4097);
                let b_went = core.work.ready_point();
                let second = queue.command_buffer().expect("a command buffer");
                fill(&second, &buffer, 2);
                second.commit().expect("a commit");
                drop(paused);
                for command_buffer in [&first, &second] {
                    finished(name, command_buffer);
                    assert_eq!(command_buffer.error(), None, "{name}");
                }
                let after = read();
                let went: Vec<u64> = (core.work.assigned().split_off(given).into_iter())
                    .map(|(_, value)| value)
                    .collect();
                let uploads = [&a_went, &b_went].map(|point| point.load(Ordering::Relaxed));
                drop((a, b, first, second));
                let counted = std::array::from_fn::<u64, 4, _>(|at| after[at] - before[at]);
                (went, uploads, counted)
            };
            let (went, uploads, two) = pair(GROUP_RUN);
            assert!(
                went.len() == 2 && went[0] < went[1] && uploads == [went[0], went[1]],
                "{name}: apart, the command buffers went at {went:?}, their uploads at {uploads:?}"
            );
            let (went, uploads, one) = pair(BODY_RUN);
            assert!(
                went.len() == 2 && went[0] == went[1] && uploads == [went[0]; 2],
                "{name}: joined, the command buffers went at {went:?}, their uploads at {uploads:?}"
            );
            println!(
                "ready join barriers: {name}: submissions, submit barriers, zeroing barriers and \
                 the rest: {two:?} in two submissions, {one:?} in one"
            );
            assert_eq!(
                two,
                [one[0] + 1, one[1] + 2, one[2] + 1, one[3]],
                "{name}: the submissions, submit barriers, zeroing barriers and barriers recorded \
                 at the calls of the two runs: one submission, two submit barriers and one \
                 zeroing barrier more apart, the same at the calls"
            );
            drop((buffer, arena, queue, device));
        });
    }

    /// So does one whose signal is in a later segment: each of A1 to A5 waits after its work for
    /// a value another event already holds, which ends its first segment (`encodeWaitForEvent`
    /// splits a segment with commands), then signals; A3 to A5 wait for room whole.
    #[test]
    fn every_device_holds_for_room_a_command_buffer_whose_signal_follows_a_wait() {
        each_device(|name, _, device| {
            let (gate, event) = (shared_event(&device), shared_event(&device));
            let encode = |number: u32, command_buffer: &CommandBuffer, after: bool| {
                if number <= 5 && after {
                    (command_buffer.encode_wait_for_event(gate.as_event(), 0)).expect("a wait");
                    let signal =
                        command_buffer.encode_signal_event(event.as_event(), number.into());
                    signal.expect("an event's signal");
                }
            };
            let log = two_queues(name, &device, (false, 3), encode, |_, _| {});
            assert_eq!(log, [0, 1, 6, 3, 4, 2], "{name}: the one run before each");
        });
    }

    /// A command buffer that signals an event and then waits for the answer to that signal goes
    /// once its queue has room, with nothing more committed and no host wait for it: queue A, its
    /// expected run `run` (`None` on a new queue, whose run is not known), has `ahead` submissions
    /// behind the gate, all it has room for, and holds no group, as it commits a fill, the signal of
    /// an event's 1, a wait for another event's 1 and a fill. The answer comes from queue B's
    /// command buffer, committed before the gate opens, where `by_queue`, else from a listener of
    /// the first event. The submit thread has taken all of it in before the gate opens, so what
    /// wakes it is a completion of A's alone.
    fn answered((run, ahead): (Option<u64>, usize), by_queue: bool) {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let (asks, answers) = (shared_event(&device), shared_event(&device));
            let (a, b) = (queue(&device), queue(&device));
            let asking = a.command_buffer().expect("a command buffer");
            if let Some(run) = run {
                asking.queue().set_run_for_test(run);
            }
            let mut busy = Busy::new(&device);
            for _ in 0..ahead {
                busy.commit(name, &a);
            }
            let work = &device.core().work;
            within("the submissions ahead", || {
                work.in_flight(asking.queue()) == (ahead, false)
            });
            fill(&asking, &buffer, 1);
            (asking.encode_signal_event(asks.as_event(), 1)).expect("an event's signal");
            (asking.encode_wait_for_event(answers.as_event(), 1)).expect("an event's wait");
            fill(&asking, &buffer, 2);
            let completed = Arc::new(AtomicBool::new(false));
            let completes = Arc::clone(&completed);
            (asking.add_completed_handler(move |_| completes.store(true, Ordering::SeqCst)))
                .expect("a handler");
            asking.commit().expect("a commit");
            if by_queue {
                let answering = b.command_buffer().expect("a command buffer");
                (answering.encode_wait_for_event(asks.as_event(), 1)).expect("a wait");
                (answering.encode_signal_event(answers.as_event(), 1)).expect("a signal");
                answering.commit().expect("a commit");
            } else {
                (asks.notify_listener(1, move |_| answers.set_signaled_value(1)))
                    .expect("a listener");
            }
            within("the submit thread to take the commits in", || {
                work.taken_in()
            });
            assert_eq!(asking.status(), CommandBufferStatus::Committed, "{name}");
            busy.open();
            within("the command buffer whose wait follows its signal", || {
                completed.load(Ordering::SeqCst)
            });
            finished(name, &asking);
            assert_eq!(asking.error(), None, "{name}");
        });
    }

    /// The third command buffer of a new queue, the answer a listener's.
    #[test]
    fn every_device_goes_on_for_room_with_a_wait_a_listener_of_its_own_signal_answers() {
        answered((None, 2), false);
    }

    /// The third command buffer of a new queue, the answer another queue's.
    #[test]
    fn every_device_goes_on_for_room_with_a_wait_another_queue_answers_to_its_own_signal() {
        answered((None, 2), true);
    }

    /// The fourth of a queue whose short runs give it room for three.
    #[test]
    fn every_device_goes_on_for_room_behind_three_submissions_with_a_wait_its_signal_answers() {
        answered((Some(BODY_RUN), 3), false);
    }

    /// What a queue holds for room goes without it once nothing on the device completed for the
    /// limit (200 ms here), with no fault: the queue's two submissions
    /// wait on the GPU behind the gate all the while. So go the group it holds, and a command
    /// buffer that waits for room outside a group, whose later part waits for an event's value not
    /// yet set. Two queues that each hold a group send one of them at each limit, the one
    /// committed first before the other.
    #[test]
    fn every_device_sends_what_waits_for_room_once_nothing_completed_for_the_limit() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let work = &device.core().work;
            work.room_limit.store(200, Ordering::Relaxed);
            for signals in [false, true] {
                let answer = shared_event(&device);
                let queues = [queue(&device), queue(&device)];
                let mut busy = Busy::new(&device);
                for queue in [&queues[0], &queues[0], &queues[1], &queues[1]] {
                    busy.commit(name, queue);
                }
                let given = work.assigned().len();
                // The second queue's is committed first.
                let held = [1, 0].map(|at: usize| {
                    let held = queues[at].command_buffer().expect("a command buffer");
                    fill(&held, &buffer, 1);
                    if signals {
                        let asks = shared_event(&device);
                        (held.encode_signal_event(asks.as_event(), 1)).expect("a signal");
                        (held.encode_wait_for_event(answer.as_event(), 1)).expect("a wait");
                        fill(&held, &buffer, 2);
                    }
                    held.commit().expect("a commit");
                    held
                });
                within("what waits for room to go", || {
                    held.iter()
                        .all(|held| work.in_flight(held.queue()) == (3, false))
                });
                let went: Vec<(u64, u64)> = work.assigned().split_off(given);
                if !signals {
                    let mut ordered = went.clone();
                    ordered.sort_unstable();
                    assert!(
                        went == ordered && went.len() == 2 && went[0].1 < went[1].1,
                        "{name}: each in a submission of its own, in commit order: {went:?}"
                    );
                }
                answer.set_signaled_value(1);
                busy.open();
                for held in &held {
                    finished(name, held);
                    assert_eq!(held.error(), None, "{name}: signals {signals}");
                }
            }
        });
    }

    /// A commit's wait for the submission lock is counted: one made while another thread holds
    /// the lock counts at least the time from the start of its count to the lock's release, here
    /// 20 ms or more. No clock of the test's bounds it from above.
    #[test]
    fn every_device_counts_a_commits_wait_for_the_submission_lock() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &buffer, 3);
            let held = device.core().work.lock();
            let committing = {
                let command_buffer = command_buffer.clone();
                thread::spawn(move || command_buffer.commit().expect("a commit"))
            };
            within("the commit's count", || {
                (device.core().work.counting).load(std::sync::atomic::Ordering::SeqCst)
            });
            let waiting = host_time();
            thread::sleep(Duration::from_millis(20));
            let released = host_time();
            drop(held);
            committing.join().expect("the committing thread");
            finished(name, &command_buffer);
            let metrics = device.counters().metrics();
            assert!(
                metrics.commit_lock_wait_max_nanos >= released - waiting,
                "{name}: {} counted, the lock held {} past the start of the commit's count",
                metrics.commit_lock_wait_max_nanos,
                released - waiting
            );
            assert!(metrics.commit_lock_wait_nanos >= metrics.commit_lock_wait_max_nanos);
            drop((command_buffer, buffer, arena, queue, device));
        });
    }

    /// A commit ends its command buffer's commands before it waits for the work lock, which it
    /// takes for its number in the commit order and its capture: with the lock held by the test,
    /// a commit of a command buffer with one fill, on another thread, has ended its one segment's
    /// commands (`Stands::segment_ends`) once it begins its count of the wait (`Work::counting`),
    /// and returns once the lock is let go.
    #[test]
    fn every_device_ends_a_commit_s_commands_before_it_waits_for_the_work_lock() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &buffer, 3);
            let core = device.core();
            let ends = || (core.stands.segment_ends).load(Ordering::SeqCst);
            let before = ends();
            let held = core.work.lock();
            (core.work.counting).store(false, Ordering::SeqCst);
            let committing = {
                let command_buffer = command_buffer.clone();
                thread::spawn(move || command_buffer.commit().expect("a commit"))
            };
            within("the commit's count", || {
                (core.work.counting).load(Ordering::SeqCst)
            });
            let ended = ends() - before;
            drop(held);
            committing.join().expect("the committing thread");
            finished(name, &command_buffer);
            println!("command ends before lock: {name}: {ended} segment(s) ended at the wait");
            assert_eq!(
                ended, 1,
                "{name}: the segments a commit ended before its wait for the work lock"
            );
            drop((command_buffer, buffer, arena, queue, device));
        });
    }

    /// The end of a segment's command buffer fails out of device memory, once at the split a
    /// signal makes and once at the commit: every commit of the command buffer answers it, though
    /// commands went on being encoded after, and nothing ends that `VkCommandBuffer` again. The
    /// next command buffer runs.
    #[test]
    fn every_device_refuses_the_commit_of_a_command_buffer_whose_end_failed() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b) = (arena.buffer(), arena.buffer());
            let queue = queue(&device);
            let event = device.new_event().expect("an event");
            let stands = &device.core().stands;
            let ends = || stands.segment_ends.load(Ordering::SeqCst);
            let failed = |answer: Result<(), Error>| {
                let ended = matches!(
                    answer,
                    Err(Error::Vulkan {
                        call: "vkEndCommandBuffer",
                        result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                    })
                );
                assert!(ended, "{name}: {answer:?}");
            };
            for split in [true, false] {
                let before = ends();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, &a, 1);
                stands.fail_segment_ends.store(1, Ordering::Relaxed);
                if split {
                    command_buffer
                        .encode_signal_event(&event, 1)
                        .expect("a signal");
                    failed(try_fill(&command_buffer, &a, 2));
                    fill(&command_buffer, &a, 3);
                }
                failed(command_buffer.commit());
                failed(command_buffer.commit());
                assert_eq!(ends() - before, 1, "{name}: split {split}: the ends");
                assert_eq!(
                    command_buffer.status(),
                    CommandBufferStatus::NotEnqueued,
                    "{name}: split {split}"
                );
            }
            let next = queue.command_buffer().expect("a command buffer");
            fill(&next, &b, 4);
            next.commit().expect("a commit");
            finished(name, &next);
            assert_eq!((word(&a), word(&b)), (0, 4), "{name}");
            println!("command end failed: {name}: answered at every commit");
            drop((next, event, queue, a, b, arena, device));
        });
    }

    /// The device refuses the first pool of timestamp queries, once: the command buffer that asked
    /// for it runs untimed, its GPU times 0, and one that finds no pair [`REFUSED_PERIOD`] later
    /// or after has its times. No earlier one asks.
    ///
    /// [`REFUSED_PERIOD`]: crate::times::REFUSED_PERIOD
    #[test]
    fn every_device_times_command_buffers_again_after_a_refused_query_pool() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let stamps = &device.core().stamps;
            stamps.fail.store(1, Ordering::Relaxed);
            let times = || {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, &buffer, 3);
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                let times = (
                    command_buffer.gpu_start_time(),
                    command_buffer.gpu_end_time(),
                );
                drop(command_buffer);
                times
            };
            let began = host_time();
            assert_eq!(times(), (0, 0), "{name}: the one refused its pool");
            assert_eq!(stamps.fail.load(Ordering::Relaxed), 0, "{name}");
            let refused = device.counters().metrics().untimed_command_buffers;
            within("a timed command buffer", || times() != (0, 0));
            let waited = host_time() - began;
            assert!(waited >= crate::times::REFUSED_PERIOD, "{name}: {waited}");
            let untimed = device.counters().metrics().untimed_command_buffers;
            println!(
                "command stamps refused: {name}: timed after {waited} ns, {} untimed",
                untimed - refused + 1
            );
            drop((buffer, arena, queue, device));
        });
    }

    /// A submission's wait for the runtime's queue lock and its `vkQueueSubmit2` calls are timed:
    /// one made while the test holds the lock counts at least the time from the start of its
    /// count to the lock's release, here 20 ms or more, and the calls count a time of their own,
    /// whose longest is at least their mean.
    #[test]
    fn every_device_times_its_submit_calls_and_their_wait_for_the_queue_lock() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let counters = device.counters();
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &buffer, 3);
            let asking = || (device.core().work.asking).load(std::sync::atomic::Ordering::SeqCst);
            (device.core().work.asking).store(false, std::sync::atomic::Ordering::SeqCst);
            let (waiting, released) = device.with_present_queue(|_| {
                command_buffer.commit().expect("a commit");
                within("the submission's count", asking);
                let waiting = host_time();
                thread::sleep(Duration::from_millis(20));
                (waiting, host_time())
            });
            finished(name, &command_buffer);
            // The call's time is added to the total before the longest is raised, so the wait is for
            // both: the longest falls short of the mean only between the two.
            within("the call's time", || {
                let now = counters.metrics();
                now.submit_call_nanos > before.submit_call_nanos
                    && now.submit_call_max_nanos >= now.submit_call_nanos / now.submissions
            });
            let after = counters.metrics();
            assert!(
                after.queue_lock_wait_max_nanos >= released - waiting,
                "{name}: {} counted, the lock held {} past the start of the submission's count",
                after.queue_lock_wait_max_nanos,
                released - waiting
            );
            assert!(
                after.queue_lock_wait_nanos - before.queue_lock_wait_nanos >= released - waiting,
                "{name}: the waits' total"
            );
            assert!(after.queue_lock_wait_nanos >= after.queue_lock_wait_max_nanos);
            let calls = after.submissions;
            assert!(calls > before.submissions, "{name}: a submission");
            assert!(
                after.submit_call_max_nanos > 0
                    && after.submit_call_max_nanos >= after.submit_call_nanos / calls
                    && after.submit_call_nanos >= after.submit_call_max_nanos,
                "{name}: the longest call {} against {} over {calls} calls",
                after.submit_call_max_nanos,
                after.submit_call_nanos
            );
            assert!(after.submit_calls_over_100_ms <= calls, "{name}");
            assert_eq!(command_buffer.error(), None, "{name}");
            drop((command_buffer, buffer, arena, queue, device));
        });
    }

    /// A completed handler that runs long holds no later submission its queue has room for:
    /// while one command buffer's handler stays, here parked until the test releases it, the queue's
    /// next five command buffers, each committed once the one before it went, are each submitted, as
    /// a queue with fewer than two in flight has room (`submit::room`) and the completion side sees
    /// the ones before complete. Their handlers and their completion still wait for the parked one,
    /// in order.
    #[test]
    fn every_device_submits_what_has_room_while_a_completed_handler_runs() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let counters = device.counters();
            crate::tests::blit::on_device::settled(&device);
            let park = Arc::new(std::sync::Barrier::new(2));
            let first = queue.command_buffer().expect("a command buffer");
            fill(&first, &buffer, 1);
            let parked = Arc::clone(&park);
            (first.add_completed_handler(move |_| {
                parked.wait();
                parked.wait();
            }))
            .expect("a handler");
            first.commit().expect("a commit");
            park.wait();
            let mut release = Release::of(&park);
            let before = counters.metrics().submissions;
            let later: Vec<CommandBuffer> = (0..5)
                .map(|index| {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    fill(&command_buffer, &buffer, 2 + index);
                    command_buffer.commit().expect("a commit");
                    within("the later command buffer's submission", || {
                        counters.metrics().submissions > before + u64::from(index)
                    });
                    command_buffer
                })
                .collect();
            assert!(
                later
                    .iter()
                    .all(|cb| cb.status() != CommandBufferStatus::Completed),
                "{name}: no later command buffer completes before the parked handler returns"
            );
            release.now();
            for command_buffer in &later {
                finished(name, command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
            }
            finished(name, &first);
            assert_eq!(word(&buffer), 6, "{name}: the last fill");
            drop((later, first, buffer, arena, queue, device));
        });
    }

    /// A group held behind its queue's [`IN_FLIGHT`] submissions that goes once a completion
    /// leaves fewer running counts one in `Metrics::held_starts`, and the span from the end of the
    /// busy work before it to its command buffer's start in `held_start_gap_nanos`: it is
    /// submitted only once the host has seen that work complete. A command buffer sent at once,
    /// its queue with nothing in flight, counts in neither.
    #[test]
    fn every_device_counts_a_held_group_s_start_and_not_one_sent_at_once() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let counters = device.counters();
            let held = || {
                let m = counters.metrics();
                (m.held_starts, m.held_start_gap_nanos)
            };
            let before = held();
            let at_once = queue.command_buffer().expect("a command buffer");
            fill(&at_once, &buffer, 1);
            at_once.commit().expect("a commit");
            finished(name, &at_once);
            assert_eq!(held(), before, "{name}: a command buffer sent at once");
            behind_busy(name, &device, &queue, |busy, _, _| {
                let group = queue.command_buffer().expect("a command buffer");
                fill(&group, &buffer, 2);
                group.commit().expect("a commit");
                // Staged in the held group, then the pass over: the submit thread holds the work
                // lock from the staging to the pass's end unless it submits.
                within(name, || group.status() == CommandBufferStatus::Scheduled);
                drop(device.core().work.lock());
                assert_eq!(held(), before, "{name}: nothing counted while it is held");
                // Its status is read, not waited for: a host wait would send it.
                busy.open();
                finished(name, &group);
                assert_eq!(group.error(), None, "{name}");
            });
            let (starts, gap) = held();
            assert_eq!(starts - before.0, 1, "{name}: the held group's start");
            assert!(
                gap > before.1,
                "{name}: its command buffer starts after the busy work's end"
            );
            println!(
                "{name}: the held group's command buffer started {} ns after the busy work's end",
                gap - before.1
            );
            assert_eq!(word(&buffer), 2, "{name}: the held fill");
            drop((at_once, buffer, arena, queue, device));
        });
    }

    /// Each command buffer that completes lands one count in each of the four stage histograms,
    /// and its span in each stage's sum: three committed in turn, each finished before the next,
    /// add three to each histogram, and to the sums the spans their own times give (from its
    /// commit, its kernel start, to its handlers' start, which lies before it is seen finished).
    /// In both of the device's forms of GPU times: the completion thread's steps add up to each
    /// span from a GPU end to its handlers only where that end is no later than the host time the
    /// thread saw it complete.
    #[test]
    fn every_device_counts_each_command_buffer_once_in_every_stage_histogram() {
        each_device_in_both_time_forms(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let counters = device.counters();
            crate::tests::blit::on_device::settled(&device);
            let sums = |m: crate::Metrics| {
                [
                    m.commit_to_scheduled,
                    m.scheduled_to_gpu_start,
                    m.gpu_run,
                    m.gpu_end_to_handler,
                ]
                .map(|histogram| histogram.iter().sum::<u64>())
            };
            let nanos = |m: crate::Metrics| {
                [
                    m.commit_to_scheduled_nanos,
                    m.scheduled_to_gpu_start_nanos,
                    m.gpu_run_nanos,
                    m.gpu_end_to_handler_nanos,
                ]
            };
            let before = counters.metrics();
            let mut spans = [0; 3];
            let mut handled_by = 0;
            for word in 1..=3 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, &buffer, word);
                ran(name, &command_buffer);
                let c = &command_buffer;
                let (start, end) = (c.gpu_start_time(), c.gpu_end_time());
                spans[0] += c.kernel_end_time() - c.kernel_start_time();
                spans[1] += start.saturating_sub(c.kernel_end_time());
                spans[2] += end - start;
                handled_by += host_time() - end;
            }
            let after = counters.metrics();
            // With clock calibration, the completion thread reads its first calibration as it
            // starts, before it sees any completion, so three completions seen mean it has;
            // without, the first completion took the first pairing.
            match device.core().calibrated.is_some() {
                true => assert!(
                    after.calibrations >= 1 && after.completion_pairings == 0,
                    "{name}: the completion thread's starting calibration"
                ),
                false => assert!(
                    after.calibrations == 0 && after.completion_pairings >= 1,
                    "{name}: the first completion's pairing"
                ),
            }
            let added: Vec<u64> = (sums(after).iter().zip(sums(before)))
                .map(|(a, b)| a - b)
                .collect();
            assert_eq!(added, [3; 4], "{name}: each histogram's counts added");
            let added: Vec<u64> = (nanos(after).iter().zip(nanos(before)))
                .map(|(a, b)| a - b)
                .collect();
            assert_eq!(added[..3], spans, "{name}: the stages' sums added");
            assert!(
                added[3] <= handled_by,
                "{name}: GPU end to handlers {} past its bound {handled_by}",
                added[3]
            );
            // Each end is placed no later than the round saw it, so the steps add up to the span.
            let steps = |m: &crate::Metrics| m.gpu_end_to_handler_steps_nanos.iter().sum::<u64>();
            assert_eq!(
                steps(&after) - steps(&before),
                added[3],
                "{name}: the completion thread's steps add up to GPU end to handlers"
            );
            let behind = after.scheduled_to_gpu_start_behind_nanos
                - before.scheduled_to_gpu_start_behind_nanos;
            assert!(
                behind <= added[1],
                "{name}: {behind} under earlier spans of {} from scheduling to GPU start",
                added[1]
            );
            drop((buffer, arena, queue, device));
        });
    }

    /// Commits a command buffer of one fill of `buffer` with `word` on `queue`.
    fn queue_fill(queue: &CommandQueue, buffer: &Buffer, word: u32) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, buffer, word);
        command_buffer.commit().expect("a commit");
        command_buffer
    }

    /// A group is held only while three of its queue's submissions are not seen complete, and the
    /// completion that leaves fewer sends it: a command buffer committed behind three running ones,
    /// with no later commit and no host wait, runs once the first of them completes.
    #[test]
    fn every_device_sends_a_held_group_when_a_submission_completes() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            behind_busy(name, &device, &queue, |busy, before, _| {
                let held = queue.command_buffer().expect("a command buffer");
                fill(&held, &buffer, 7);
                held.commit().expect("a commit");
                within(name, || held.status() != CommandBufferStatus::Committed);
                // Scheduled while the busy ones ran: it was held, then sent by a completion.
                let submissions = device.counters().metrics().submissions - before;
                assert_eq!(submissions, AHEAD, "{name}: held behind the busy work");
                busy.open();
                within(name, || held.status() == CommandBufferStatus::Completed);
                assert_eq!(word(&buffer), 7, "{name}");
                let after = device.counters().metrics().submissions - before;
                assert_eq!(after, AHEAD + 1, "{name}: one submission each");
            });
            drop((buffer, arena, queue, device));
        });
    }

    /// The parts of a command buffer that go at its signals, before its last part, are
    /// submissions its queue counts in flight, and the completion thread sees them complete: one
    /// command buffer that signals an event [`IN_FLIGHT`] times, a fill after each, with nothing
    /// else in flight, no later commit and no host wait, fills its queue's room with those parts,
    /// and its last part goes once the first completes. Its completed handler runs; it took one
    /// submission a part.
    #[test]
    fn every_device_completes_a_command_buffer_whose_signals_fill_its_room() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let event = shared_event(&device);
            let before = device.counters().metrics().submissions;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            for value in 1..=IN_FLIGHT as u32 {
                (command_buffer.encode_signal_event(event.as_event(), value.into()))
                    .expect("a signal");
                fill(&command_buffer, &buffer, value);
            }
            let (sender, completed) = mpsc::channel();
            (command_buffer.add_completed_handler(move |_| {
                let _ = sender.send(());
            }))
            .expect("a handler");
            command_buffer.commit().expect("a commit");
            assert!(
                completed.recv_timeout(PATIENCE).is_ok(),
                "{name}: completed with no host wait, status {:?}",
                command_buffer.status()
            );
            assert_eq!(command_buffer.status(), CommandBufferStatus::Completed);
            assert_eq!(event.signaled_value(), IN_FLIGHT as u64, "{name}");
            assert_eq!(word(&buffer), IN_FLIGHT as u32, "{name}");
            let submissions = device.counters().metrics().submissions - before;
            assert_eq!(
                submissions,
                IN_FLIGHT as u64 + 1,
                "{name}: one submission a part"
            );
            drop((command_buffer, event, buffer, arena, queue, device));
        });
    }

    /// A command buffer joins a held group only while the group's expected GPU runs, summed, stay
    /// within `GROUP_RUN`, each its queue's expected run: behind three running submissions, three
    /// fills on a queue whose command buffers ran 1 ms go as one group, and on a queue whose
    /// command buffers ran past the bound as three submissions, each held, scheduled, until the
    /// queue sends them (`send_now`), all before the busy work ends: the queue has no room for
    /// the two the group does not take (`submit::room`). The expected run is set behind the busy work as a retiring command buffer's GPU
    /// times set it (`QueueInner::ran`); the busy work retires only after the fills were sent,
    /// and the retirements move it.
    #[test]
    fn every_device_joins_a_held_group_only_within_its_expected_run() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            for (run, alone) in [(1_000_000, false), (GROUP_RUN + 1, true)] {
                let queue = queue(&device);
                behind_busy(name, &device, &queue, |busy, before, _| {
                    let probe = queue.command_buffer().expect("a command buffer");
                    probe.queue().ran(run);
                    drop(probe);
                    let held: Vec<CommandBuffer> = (1..=3)
                        .map(|word| queue_fill(&queue, &buffer, word))
                        .collect();
                    for command_buffer in &held {
                        within(name, || {
                            command_buffer.status() != CommandBufferStatus::Committed
                        });
                    }
                    let sent = || device.counters().metrics().submissions - before;
                    assert_eq!(sent(), AHEAD, "{name}: {run} ns, held behind the busy work");
                    // The held group goes before the busy work ends, at the run set here: sent
                    // once a busy one retires, it would go at the run their own runs leave.
                    queue.send_now(held.last().expect("a fill"));
                    let groups = if alone { 3 } else { 1 };
                    within(name, || sent() >= AHEAD + groups);
                    busy.open();
                    for command_buffer in &held {
                        finished(name, command_buffer);
                    }
                    assert_eq!(word(&buffer), 3, "{name}");
                    let all = device.counters().metrics().submissions - before;
                    assert_eq!(
                        all,
                        AHEAD + groups,
                        "{name}: {run} ns, submissions, the queue's expected run {:?} ns",
                        held[0].queue().expected_run()
                    );
                });
                // The busy work and the fills retired since, each moving the expected run toward
                // its own GPU run.
                let next = queue.command_buffer().expect("a command buffer");
                let expected = next.queue().expected_run().expect("an expected run");
                assert_ne!(
                    expected, run,
                    "{name}: the retirements moved the expected run"
                );
            }
            drop((buffer, arena, device));
        });
    }

    /// The bound is tested again as a held group goes, with the expected run as it then stands:
    /// three fills that joined one group behind three running submissions on a queue whose command
    /// buffers ran 1 ms go member by member, three submissions, once a run of 1 s raised the
    /// expected run before the busy work ended.
    #[test]
    fn every_device_sends_a_group_past_its_expected_run_member_by_member() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let probe = queue.command_buffer().expect("a command buffer");
            behind_busy(name, &device, &queue, |busy, before, _| {
                probe.queue().ran(1_000_000);
                let held: Vec<CommandBuffer> = (1..=3)
                    .map(|word| queue_fill(&queue, &buffer, word))
                    .collect();
                for command_buffer in &held {
                    within(name, || {
                        command_buffer.status() != CommandBufferStatus::Committed
                    });
                }
                let sent = device.counters().metrics().submissions - before;
                assert_eq!(sent, AHEAD, "{name}: the three joined one group");
                probe.queue().ran(1_000_000_000);
                busy.open();
                for command_buffer in &held {
                    finished(name, command_buffer);
                }
                assert_eq!(word(&buffer), 3, "{name}");
                let all = device.counters().metrics().submissions - before;
                assert_eq!(all, AHEAD + 3, "{name}: member by member");
            });
            drop((probe, buffer, arena, queue, device));
        });
    }

    /// A group sent member by member that ends in a command buffer's part is seen complete at its
    /// last progress value with nothing submitted after it: behind three running submissions, a
    /// fill and the first half of a second command buffer, about 10 ms of copies, which then waits
    /// for an event the host has not set, go as two submissions. The value the part signals is the
    /// group's own, which its queue keeps until it is seen, so its next commit finds room as soon
    /// as the part ends, and the queue's expected run takes the fill's run then. A fill of another
    /// queue, submitted while the group is held, shows that the submit thread has taken the second
    /// in. On lavapipe the fill retires no earlier than the copies end, so its completion thread
    /// sees both values in either case: what holds there is that the submission leaves its own
    /// value in flight (`Done::submitted`).
    #[test]
    fn every_device_sees_a_group_sent_member_by_member_complete_at_the_part_it_ends_in() {
        // The part's GPU run aimed at, and how long the completion thread is given to see it end.
        const RUN: u64 = 10_000_000;
        const SEEN: Duration = Duration::from_secs(5);
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (buffer, other) = (arena.buffer(), arena.buffer());
            let big = private(&device);
            let event = device.new_shared_event().expect("a shared event");
            let copies = halves_for(name, &queue(&device), &big, RUN);
            let (queue, elsewhere) = (queue(&device), queue(&device));
            let core = device.core();
            behind_busy(name, &device, &queue, |busy, before, _| {
                let whole = queue_fill(&queue, &buffer, 1);
                let split = halves(&queue, &big, copies);
                split
                    .encode_wait_for_event(event.as_event(), 1)
                    .expect("a wait");
                fill(&split, &buffer, 2);
                split.commit().expect("a commit");
                let count = || device.counters().metrics().submissions - before;
                let aside = queue_fill(&elsewhere, &other, 5);
                within(name, || count() == AHEAD + 1);
                // A long run seen before the group goes: it goes member by member.
                split.queue().ran(1_000_000_000);
                let retired = split.queue().retired();
                let ahead = core.work.progress();
                busy.open();
                within(name, || count() == AHEAD + 3);
                let last = core.work.progress();
                let deadline = Instant::now() + SEEN;
                while core.done.completed() < last && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(1));
                }
                let (seen, sent) = (core.done.completed(), count());
                let stall = core.done.stall(core);
                event.set_signaled_value(1);
                for command_buffer in [&whole, &split, &aside] {
                    finished(name, command_buffer);
                }
                assert_eq!(word(&buffer), 2, "{name}");
                println!(
                    "{name}: group apart: seen complete at {seen} of {last}, the values up to \
                     {ahead} ahead of the group; {} runs taken since",
                    split.queue().retired() - retired
                );
                assert_eq!(sent, AHEAD + 3, "{name}: nothing submitted behind the part");
                assert_eq!(seen, last, "{name}: the part seen complete; {stall}");
            });
            drop((buffer, other, big, event, arena, queue, elsewhere, device));
        });
    }

    /// At most `UNSEEN_JOINS` command buffers join a group while none of their queue's retires:
    /// behind three running submissions, on a queue whose command buffers ran 1 ms, that many
    /// fills and two more go as two groups before the busy work ends, each held until the queue
    /// sends them (`send_now`), the two the full group does not take scheduled while the queue
    /// has no room for them (`submit::room`). Made untimed
    /// ([`CommandQueue::untimed_command_buffer`]) on a queue that has learned no run, they go as the
    /// same two groups. Sent only once the busy work
    /// ends, the second could go member by member: the busy work's long runs, retiring, raise the
    /// expected run before or after it goes.
    #[test]
    fn every_device_joins_at_most_unseen_joins_to_a_group_while_none_retires() {
        unseen_joins(true);
    }

    #[test]
    fn every_device_joins_command_buffers_made_untimed() {
        unseen_joins(false);
    }

    fn unseen_joins(timed: bool) {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let fills = UNSEEN_JOINS as u32 + 2;
            behind_busy(name, &device, &queue, |busy, before, _| {
                let probe = queue.command_buffer().expect("a command buffer");
                match timed {
                    true => probe.queue().ran(1_000_000),
                    // As before one of its command buffers retired.
                    false => probe.queue().set_run_for_test(u64::MAX),
                }
                drop(probe);
                let held: Vec<CommandBuffer> = (1..=fills)
                    .map(|word| {
                        let command_buffer = match timed {
                            true => queue.command_buffer(),
                            false => queue.untimed_command_buffer(),
                        }
                        .expect("a command buffer");
                        fill(&command_buffer, &buffer, word);
                        command_buffer.commit().expect("a commit");
                        command_buffer
                    })
                    .collect();
                for command_buffer in &held {
                    within(name, || {
                        command_buffer.status() != CommandBufferStatus::Committed
                    });
                }
                let sent = || device.counters().metrics().submissions - before;
                assert_eq!(sent(), AHEAD, "{name}: held behind the busy work");
                let last = held.last().expect("a fill");
                queue.send_now(last);
                within(name, || sent() > AHEAD + 1);
                assert_eq!(sent(), AHEAD + 2, "{name}: two groups");
                busy.open();
                for command_buffer in &held {
                    finished(name, command_buffer);
                }
                assert_eq!(word(&buffer), fills, "{name}");
                assert_eq!(sent(), AHEAD + 2, "{name}: nothing more");
            });
            drop((buffer, arena, queue, device));
        });
    }

    /// A queue keeps three submissions in flight: behind two running ones a commit goes at once,
    /// alone, and the commit after it is held, both seen before the first busy one ends on the
    /// GPU, by a host time read [`HOST_MARGIN`] before the busy work opens. The queue's expected
    /// run is 1 ms, known: one not yet known leaves no room for a third (`submit::room`).
    #[test]
    fn every_device_keeps_three_submissions_in_flight_and_holds_the_fourth() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let probe = queue.command_buffer().expect("a command buffer");
            probe.queue().set_run_for_test(BODY_RUN);
            drop(probe);
            let submissions = || device.counters().metrics().submissions;
            let before = submissions();
            let mut busy = Busy::new(&device);
            busy.commit(name, &queue);
            busy.commit(name, &queue);
            let alone = queue_fill(&queue, &buffer, 1);
            within(name, || submissions() == before + 3);
            let held = queue_fill(&queue, &buffer, 2);
            within(name, || held.status() != CommandBufferStatus::Committed);
            let sent = submissions() - before;
            let seen = host_time();
            assert_eq!(sent, 3, "{name}: three went and the fourth was held");
            thread::sleep(HOST_MARGIN);
            busy.open();
            for command_buffer in busy.running().iter().chain([&alone, &held]) {
                finished(name, command_buffer);
            }
            assert_eq!(word(&buffer), 2, "{name}");
            assert_eq!(submissions() - before, 4, "{name}: one submission each");
            assert!(
                busy.running()[0].gpu_end_time() > seen,
                "{name}: the fourth was held before the first busy one ended"
            );
            drop((busy, buffer, arena, queue, device));
        });
    }

    /// The command buffers of one submission retire in commit order, each with its own status
    /// and GPU times: a group held behind three running submissions takes three command buffers,
    /// then one ended by an abandon while enqueued and committed after them, which sends it; they
    /// complete in that order, the ended one `NotRun` with no times. The other three, each the
    /// same work, run back to back: on the GPU's own counter each starts no earlier than the one
    /// before ends ([`starts_after`](crate::tests::gpu_span::starts_after)), where one shared end
    /// less each one's duration would overlap them, and its times are its own two timestamps'
    /// span apart. The placed times of two command buffers are not compared: a placement that
    /// moves the pairing of the clocks may overlap them (`Calibration::place`).
    #[test]
    fn every_device_retires_a_group_in_commit_order_each_with_its_own_times() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffers = [arena.buffer(), arena.buffer(), arena.buffer()];
            let work = private(&device);
            let queue = queue(&device);
            // A word written, then the whole block filled: work long enough to time.
            let member = |label: &str, log: &Log, buffer: &Buffer, word: u32| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, buffer, word);
                let (target, _) = work.device_range();
                command_buffer
                    .record_for_test(&[&work], |device, command| {
                        // SAFETY: as `busy`'s.
                        unsafe {
                            device.cmd_fill_buffer(
                                command,
                                target,
                                0,
                                MemoryClass::Private.block_len(),
                                word,
                            )
                        };
                    })
                    .expect("a fill");
                log.handlers(label, &command_buffer);
                command_buffer.commit().expect("a commit");
                command_buffer
            };
            behind_busy(name, &device, &queue, |busy, before, _| {
                let log = Log::default();
                let first = member("1", &log, &buffers[0], 1);
                let rest = [
                    member("2", &log, &buffers[1], 3),
                    member("3", &log, &buffers[2], 4),
                ];
                // Joined to the group before the abandon, which ends only what is not.
                within(name, || rest[1].status() != CommandBufferStatus::Committed);
                // All three were held while the busy ones ran, so they go as one submission.
                let submissions = device.counters().metrics().submissions - before;
                assert_eq!(submissions, AHEAD, "{name}: held behind the busy work");
                let ended = queue.command_buffer().expect("a command buffer");
                log.handlers("4", &ended);
                ended.enqueue().expect("an enqueue");
                queue.abandon();
                ended.commit().expect("a commit");
                // Sent before the busy work ends, at the run `behind_busy` set: sent once a busy
                // one retires, it would go at the run their own runs leave.
                within(name, || {
                    device.counters().metrics().submissions - before > AHEAD
                });
                busy.open();
                for command_buffer in [&first].into_iter().chain(&rest).chain([&ended]) {
                    finished(name, command_buffer);
                }
                let completed: Vec<String> = (log.lines().into_iter())
                    .filter(|line| line.contains("completed"))
                    .collect();
                assert_eq!(
                    completed,
                    [
                        "1 completed Completed None",
                        "2 completed Completed None",
                        "3 completed Completed None",
                        "4 completed Error Some(NotRun)",
                    ],
                    "{name}"
                );
                assert_eq!(
                    (word(&buffers[0]), word(&buffers[1]), word(&buffers[2])),
                    (1, 3, 4),
                    "{name}"
                );
                assert_eq!(
                    (ended.gpu_start_time(), ended.gpu_end_time()),
                    (0, 0),
                    "{name}"
                );
                let times: Vec<(u64, u64)> = [&first, &rest[0], &rest[1]]
                    .iter()
                    .map(|cb| (cb.gpu_start_time(), cb.gpu_end_time()))
                    .collect();
                for &(start, end) in &times {
                    // A later timestamp is never lower; a device may give two one value (Mesa's
                    // Apple-GPU driver does, outside a render pass).
                    assert!(0 < start && start <= end, "{name}: {times:?}");
                }
                // The last three command buffers retired with timestamps: the ended one has none.
                let core = device.core();
                let pairs = lock(&core.stands.stamped).clone();
                let pairs = &pairs[pairs.len() - times.len()..];
                for (pair, &(start, end)) in pairs.iter().zip(&times) {
                    let span = core.ticks.span(pair.start, pair.end);
                    assert_eq!(end - start, span, "{name}: {times:?}, {pairs:?}");
                }
                for pair in pairs.windows(2) {
                    assert!(
                        crate::tests::gpu_span::starts_after(&core.ticks, pair[0], pair[1]),
                        "{name}: each starts no earlier than the one before ends: {pairs:?}, placed \
                         {times:?}"
                    );
                }
                let after = device.counters().metrics().submissions - before;
                assert_eq!(after, AHEAD + 1, "{name}: one group");
            });
            drop((buffers, work, arena, queue, device));
        });
    }

    /// A command buffer recorded and dropped before its commit leaves its pair's queries as it
    /// found them, reset, and the next command buffer takes the pair again while three others of
    /// the queue run, with no second reset (the validation layer reports a reset of a query not
    /// available while work naming its pool runs), and has its own GPU times.
    #[test]
    fn every_device_takes_again_the_pair_of_a_command_buffer_that_never_ran() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            behind_busy(name, &device, &queue, |busy, _, _| {
                let running = busy.running();
                within(name, || {
                    (running.iter()).all(|command_buffer| {
                        command_buffer.status() != CommandBufferStatus::Committed
                    })
                });
                let dropped = queue.command_buffer().expect("a command buffer");
                fill(&dropped, &buffer, 4);
                drop(dropped);
                let again = queue.command_buffer().expect("a command buffer");
                // Each was submitted and none had completed when the pair was taken again.
                let statuses: Vec<_> = running.iter().map(CommandBuffer::status).collect();
                assert!(
                    statuses
                        .iter()
                        .all(|s| *s == CommandBufferStatus::Scheduled),
                    "{name}: {statuses:?}"
                );
                fill(&again, &buffer, 5);
                again.commit().expect("a commit");
                busy.open();
                finished(name, &again);
                assert_eq!(again.status(), CommandBufferStatus::Completed, "{name}");
                assert_eq!(word(&buffer), 5, "{name}");
                let (start, end) = (again.gpu_start_time(), again.gpu_end_time());
                assert!(0 < start && start <= end, "{name}: {start} {end}");
            });
            drop((buffer, arena, queue, device));
        });
    }

    /// The device's timestamp pools, made as command buffers need them: a command buffer takes
    /// none before its first record; 2,049 command buffers in flight at once, held behind the
    /// first's event wait, take the 2,048 pairs of a first pool and one of a second; once they
    /// retire, each timed, 2,049 more take the pairs given back: the second pool's 2,047 left
    /// would not hold them, and no third pool is made. The pools live until the device drops,
    /// when the gauge falls to zero.
    #[test]
    fn every_device_takes_pairs_from_timestamp_pools_it_makes_on_demand() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let pools = || device.counters().gauges().timestamp_pools;
            let queue = device.new_command_queue(4096).expect("a queue");
            let empty = queue.command_buffer().expect("a command buffer");
            assert_eq!(pools(), 0, "{name}: no pool before a record");
            for round in 0..2 {
                let gate = shared_event(&device);
                let burst: Vec<CommandBuffer> = (0..2049)
                    .map(|index| {
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        if index == 0 {
                            command_buffer
                                .encode_wait_for_event(gate.as_event(), 1)
                                .expect("a wait");
                        }
                        fill(&command_buffer, &buffer, index);
                        command_buffer.commit().expect("a commit");
                        command_buffer
                    })
                    .collect();
                println!("{name}: round {round}: 2049 in flight in {} pools", pools());
                assert_eq!(pools(), 2, "{name}: round {round}");
                gate.set_signaled_value(1);
                for command_buffer in &burst {
                    finished(name, command_buffer);
                    assert_eq!(
                        command_buffer.status(),
                        CommandBufferStatus::Completed,
                        "{name}"
                    );
                    let (start, end) = (
                        command_buffer.gpu_start_time(),
                        command_buffer.gpu_end_time(),
                    );
                    assert!(0 < start && start <= end, "{name}: {start} {end}");
                }
                assert_eq!(word(&buffer), 2048, "{name}");
            }
            assert_eq!(
                device.counters().metrics().untimed_command_buffers,
                0,
                "{name}"
            );
            empty.commit().expect("a commit");
            finished(name, &empty);
            assert_eq!(pools(), 2, "{name}");
            drop((empty, queue, buffer, arena, device));
        });
    }

    /// 300 queues live at once make no Vulkan object for their command buffers' times: each
    /// queue's command buffer runs and is timed, and their pairs come from one pool.
    #[test]
    fn every_device_times_command_buffers_of_300_live_queues_from_one_pool() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queues: Vec<CommandQueue> = (0..300).map(|_| queue(&device)).collect();
            let committed: Vec<CommandBuffer> = (queues.iter().enumerate())
                .map(|(index, queue)| {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    fill(&command_buffer, &buffer, index as u32);
                    command_buffer.commit().expect("a commit");
                    command_buffer
                })
                .collect();
            for command_buffer in &committed {
                finished(name, command_buffer);
                assert_eq!(
                    command_buffer.status(),
                    CommandBufferStatus::Completed,
                    "{name}"
                );
                let (start, end) = (
                    command_buffer.gpu_start_time(),
                    command_buffer.gpu_end_time(),
                );
                assert!(0 < start && start <= end, "{name}: {start} {end}");
            }
            assert_eq!(device.counters().gauges().timestamp_pools, 1, "{name}");
            drop((committed, queues, buffer, arena, device));
        });
    }

    /// A device that refuses a timestamp pool: with raw pools of 4,096 queries made until the
    /// device refuses one (at most 64), a command buffer that finds no pair runs untimed, its GPU
    /// times 0, and so does one whose last segment has no commands; each is counted. Where the
    /// device makes all 64 raw pools, the untimed path does not run: the command buffers are
    /// timed, and the test says which path ran.
    #[test]
    fn every_device_runs_a_command_buffer_untimed_where_no_pool_is_made() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b) = (arena.buffer(), arena.buffer());
            let raw = device.raw();
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(crate::times::POOL_QUERIES);
            let mut held = Vec::new();
            let mut refusal = None;
            while held.len() < 64 {
                // SAFETY: the info is complete; each pool is destroyed below.
                match unsafe { raw.device.create_query_pool(&info, None) } {
                    Ok(pool) => held.push(pool),
                    Err(error) => {
                        refusal = Some(error);
                        break;
                    }
                }
            }
            let queue = queue(&device);
            let before = device.counters().metrics().untimed_command_buffers;
            let event = device.new_event().expect("an event");
            let first = queue.command_buffer().expect("a command buffer");
            fill(&first, &a, 7);
            first.commit().expect("a commit");
            let second = queue.command_buffer().expect("a command buffer");
            fill(&second, &b, 8);
            second.encode_signal_event(&event, 1).expect("a signal");
            second.commit().expect("a commit");
            for command_buffer in [&first, &second] {
                finished(name, command_buffer);
                assert_eq!(
                    command_buffer.status(),
                    CommandBufferStatus::Completed,
                    "{name}"
                );
            }
            assert_eq!((word(&a), word(&b)), (7, 8), "{name}");
            let untimed = device.counters().metrics().untimed_command_buffers - before;
            let times = [&first, &second].map(|cb| (cb.gpu_start_time(), cb.gpu_end_time()));
            match refusal {
                Some(error) => {
                    println!(
                        "{name}: the untimed path ran: the device refused raw pool {} ({error}); \
                         {untimed} command buffers untimed, times {times:?}",
                        held.len() + 1
                    );
                    assert_eq!(untimed, 2, "{name}");
                    assert_eq!(times, [(0, 0), (0, 0)], "{name}");
                    assert_eq!(
                        device.counters().gauges().timestamp_pools,
                        0,
                        "{name}: no pool made"
                    );
                }
                None => {
                    println!(
                        "{name}: the untimed path did not run: the device made {} raw pools; \
                         times {times:?}",
                        held.len()
                    );
                    assert_eq!(untimed, 0, "{name}");
                    for (start, end) in times {
                        assert!(0 < start && start <= end, "{name}: {start} {end}");
                    }
                }
            }
            for pool in held {
                // SAFETY: no submission names a raw pool.
                unsafe { raw.device.destroy_query_pool(pool, None) };
            }
            drop((first, second, event, queue, a, b, arena, device));
        });
    }

    /// Command buffers made without their GPU timestamps
    /// ([`CommandQueue::untimed_command_buffer`]): one of a segment with commands, one whose last
    /// segment has none. Each does its work and completes, its GPU times 0, and is counted; the
    /// device carves no pair of queries for them and resets none. One made as Metal makes it, of
    /// the same queue after them, takes the first pair and has its times.
    #[test]
    fn every_device_runs_a_command_buffer_made_untimed_with_no_query() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b, c) = (arena.buffer(), arena.buffer(), arena.buffer());
            let queue = queue(&device);
            let core = device.core();
            let untimed = || device.counters().metrics().untimed_command_buffers;
            let (before, carved) = (untimed(), core.stamps.carved());
            let event = device.new_event().expect("an event");
            let first = queue.untimed_command_buffer().expect("a command buffer");
            fill(&first, &a, 7);
            first.commit().expect("a commit");
            let second = queue.untimed_command_buffer().expect("a command buffer");
            fill(&second, &b, 8);
            second.encode_signal_event(&event, 1).expect("a signal");
            second.commit().expect("a commit");
            for command_buffer in [&first, &second] {
                finished(name, command_buffer);
                assert_eq!(
                    command_buffer.status(),
                    CommandBufferStatus::Completed,
                    "{name}"
                );
                assert_eq!(
                    (
                        command_buffer.gpu_start_time(),
                        command_buffer.gpu_end_time()
                    ),
                    (0, 0),
                    "{name}: the GPU times of one made untimed"
                );
                assert_eq!(command_buffer.queries_reset(), None, "{name}");
            }
            assert_eq!(untimed() - before, 2, "{name}: counted");
            assert_eq!(
                core.stamps.carved(),
                carved,
                "{name}: pairs of queries carved for them"
            );
            let timed = queue.command_buffer().expect("a command buffer");
            fill(&timed, &c, 9);
            timed.commit().expect("a commit");
            finished(name, &timed);
            let (start, end) = (timed.gpu_start_time(), timed.gpu_end_time());
            assert!(0 < start && start <= end, "{name}: {start} {end}");
            assert_eq!(
                (core.stamps.carved() - carved, untimed() - before),
                (1, 2),
                "{name}: the pairs carved and the untimed after the timed one"
            );
            assert_eq!((word(&a), word(&b), word(&c)), (7, 8, 9), "{name}");
            println!("{name}: made untimed: no query of 2, then one timed: {start} {end}");
            drop((first, second, timed, event, queue, a, b, c, arena, device));
        });
    }

    /// `send_now`, the wait hint, from another thread: a command buffer held in a group behind three
    /// running submissions goes at once, and the call returns while they still run. A call for a
    /// command buffer already submitted or completed, one not committed, or another queue's makes
    /// no submission.
    #[test]
    fn every_device_sends_a_held_group_at_the_wait_hint() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = queue(&device);
            let other = device.new_command_queue(4).expect("a queue");
            behind_busy(name, &device, &queue, |busy, before, _| {
                let running = busy.running();
                let held = queue.command_buffer().expect("a command buffer");
                fill(&held, &buffer, 9);
                held.commit().expect("a commit");
                within(name, || held.status() != CommandBufferStatus::Committed);
                let submissions = device.counters().metrics().submissions - before;
                thread::scope(|scope| {
                    scope
                        .spawn(|| queue.send_now(&held))
                        .join()
                        .expect("the hint");
                });
                // Returned with the queue's work still running: it waited for none of it.
                let last = &running[running.len() - 1];
                assert_eq!(submissions, AHEAD, "{name}: held behind the busy work");
                assert_ne!(last.status(), CommandBufferStatus::Completed, "{name}");
                within(name, || {
                    device.counters().metrics().submissions - before == AHEAD + 1
                });
                // The hint for one submitted makes no submission.
                queue.send_now(last);
                busy.open();
                finished(name, &held);
                assert_eq!(word(&buffer), 9, "{name}");
                let uncommitted = queue.command_buffer().expect("a command buffer");
                for stale in [&held, &running[0], &uncommitted] {
                    queue.send_now(stale);
                }
                other.send_now(&held);
                thread::sleep(Duration::from_millis(20));
                assert_eq!(
                    device.counters().metrics().submissions - before,
                    AHEAD + 1,
                    "{name}: a stale hint makes no submission"
                );
                drop(uncommitted);
            });
            drop((buffer, arena, queue, other, device));
        });
    }

    /// Abandon ends the queue's held and unsubmitted command buffers with NotRun and runs their
    /// scheduled and completed handlers. It drops the submitted handlers uncalled. The part
    /// already submitted ran, the rest never does, and the queue goes on.
    #[test]
    fn every_device_abandons_a_queues_held_and_unsubmitted_command_buffers() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b, c, d) = (
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
            );
            let f = shared_event(&device);
            let queue = queue(&device);
            let log = Log::default();

            let held = queue.command_buffer().expect("a command buffer");
            fill(&held, &a, 1);
            held.encode_wait_for_event(f.as_event(), 1).expect("a wait");
            fill(&held, &b, 2);
            log.handlers("held", &held);
            // Its first segment runs, but the one after the wait never goes to the queue.
            // The submitted handler must not run at either the first segment or abandonment.
            let (tx, rx) = std::sync::mpsc::channel();
            held.add_submitted_handler(move |_| tx.send(()).expect("the receiver lives"))
                .expect("a submitted handler");
            let ran = log.clone();
            held.add_completed_handler(move |_| {
                if rx.try_recv() != Err(std::sync::mpsc::TryRecvError::Disconnected) {
                    ran.push("held submitted or still waiting for submission");
                }
            })
            .expect("a completed handler");
            held.commit().expect("a commit");
            let behind = queue.command_buffer().expect("a command buffer");
            fill(&behind, &c, 3);
            log.handlers("behind", &behind);
            behind.commit().expect("a commit");
            let enqueued = queue.command_buffer().expect("a command buffer");
            log.handlers("enqueued", &enqueued);
            enqueued.enqueue().expect("an enqueue");
            within("the part before the wait", || word(&a) == 1);

            queue.abandon();
            finished(name, &held);
            finished(name, &behind);
            for command_buffer in [&held, &behind] {
                assert_eq!(
                    (command_buffer.status(), command_buffer.error()),
                    (CommandBufferStatus::Error, Some(CommandBufferError::NotRun)),
                    "{name}"
                );
                // An ended command buffer has no GPU times.
                assert_eq!(
                    (
                        command_buffer.gpu_start_time(),
                        command_buffer.gpu_end_time()
                    ),
                    (0, 0),
                    "{name}"
                );
            }
            // No scheduling on this queue: retirement must end both waits.
            let (scheduled, completed) = both_waits(name, &enqueued);
            enqueued.commit().expect("a commit");
            within(name, || scheduled.is_finished() && completed.is_finished());
            scheduled.join().expect("the scheduled wait");
            completed.join().expect("the completion wait");
            assert_eq!(enqueued.error(), Some(CommandBufferError::NotRun), "{name}");
            assert_eq!(enqueued.wait_counts(), (0, 2), "{name}: both waits ended");
            let mut lines = log.lines();
            lines.sort();
            assert_eq!(
                lines,
                [
                    "behind completed Error Some(NotRun)",
                    "behind scheduled Error",
                    "enqueued completed Error Some(NotRun)",
                    "enqueued scheduled Error",
                    "held completed Error Some(NotRun)",
                    "held scheduled Error",
                ],
                "{name}"
            );

            f.set_signaled_value(1);
            let after = queue.command_buffer().expect("a command buffer");
            fill(&after, &d, 4);
            after.commit().expect("a commit");
            finished(name, &after);
            assert_eq!(after.status(), CommandBufferStatus::Completed, "{name}");
            assert_eq!(
                (word(&b), word(&c), word(&d)),
                (0, 0, 4),
                "{name}: never ran"
            );
            drop((a, b, c, d, arena, f, queue, device));
        });
    }

    /// A command buffer enqueued and dropped with no commit keeps its place in its queue and no
    /// handle of the device: with every other handle dropped, the device is torn down.
    #[test]
    fn every_device_is_torn_down_after_an_enqueued_command_buffer_is_dropped() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let queue = queue(&device);
            let enqueued = queue.command_buffer().expect("a command buffer");
            fill(&enqueued, &a, 1);
            enqueued.enqueue().expect("an enqueue");
            drop(enqueued);
            drop((a, arena, queue, device));
            within("the teardown", || counters.gauges() == Gauges::default());
            println!("enqueued and dropped: {name}: the device torn down");
        });
    }

    /// The same with a command buffer committed behind it: that one waits, as Metal's does (an
    /// Apple M3 Max, probe `enqueued_then_released.m`), until the device's teardown ends it with
    /// NotRun.
    #[test]
    fn every_device_ends_at_teardown_what_waits_behind_a_dropped_command_buffer() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let queue = queue(&device);
            let enqueued = queue.command_buffer().expect("a command buffer");
            enqueued.enqueue().expect("an enqueue");
            let behind = queue.command_buffer().expect("a command buffer");
            fill(&behind, &a, 2);
            behind.commit().expect("a commit");
            drop(enqueued);
            thread::sleep(Duration::from_millis(50));
            assert_eq!(
                (behind.status(), word(&a)),
                (CommandBufferStatus::Committed, 0),
                "{name}: it waits behind the place"
            );
            drop((a, arena, queue, device));
            finished(name, &behind);
            assert_eq!(behind.error(), Some(CommandBufferError::NotRun), "{name}");
            drop(behind);
            within("the teardown", || counters.gauges() == Gauges::default());
        });
    }

    /// Abandon after the drop: the command buffer's completed handler, which owns the last handle
    /// of a block, goes at the program's drop and not under the work lock, which the block's
    /// release takes. The abandon returns, what waited behind ends with NotRun, and the queue goes
    /// on.
    #[test]
    fn every_device_abandons_a_place_whose_command_buffer_was_dropped() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b) = (arena.buffer(), arena.buffer());
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("a Shared block");
            let queue = queue(&device);
            let enqueued = queue.command_buffer().expect("a command buffer");
            enqueued
                .add_completed_handler(move |_| drop(block))
                .expect("a completed handler");
            enqueued.enqueue().expect("an enqueue");
            let behind = queue.command_buffer().expect("a command buffer");
            fill(&behind, &a, 3);
            behind.commit().expect("a commit");
            drop(enqueued);

            let (answered, answer) = mpsc::channel();
            let abandoned = queue.clone();
            let abandons = thread::spawn(move || {
                abandoned.abandon();
                let _ = answered.send(());
            });
            if answer.recv_timeout(PATIENCE).is_err() {
                // The lock it holds is one these drops take: kept, so the test ends.
                std::mem::forget((a, b, arena, queue, device));
                panic!("{name}: the abandon still waits");
            }
            abandons.join().expect("the abandoning thread");
            finished(name, &behind);
            assert_eq!(behind.error(), Some(CommandBufferError::NotRun), "{name}");

            let after = queue.command_buffer().expect("a command buffer");
            fill(&after, &b, 4);
            after.commit().expect("a commit");
            finished(name, &after);
            assert_eq!((word(&a), word(&b)), (0, 4), "{name}: the queue goes on");
            drop((a, b, arena, queue, device));
        });
    }

    /// The consumer's hooks as these tests see them: each allocation mapped, and each unmapped
    /// with the thread its unmap ran on.
    #[derive(Default)]
    struct Hook {
        mapped: Mutex<Vec<AllocationId>>,
        unmapped: Mutex<Vec<(AllocationId, Option<String>)>>,
    }

    impl BlockMappings for Hook {
        fn map(&self, allocation: &AllocationInfo) -> bool {
            lock(&self.mapped).push(allocation.id);
            true
        }

        fn unmap(&self, allocation: AllocationId) {
            let thread = thread::current().name().map(str::to_string);
            lock(&self.unmapped).push((allocation, thread));
        }
    }

    /// Unmaps: each allocation and the name of the thread its unmap ran on.
    type Unmaps = Vec<(AllocationId, Option<String>)>;

    impl Hook {
        /// The unmaps, sorted, and what they are where each allocation mapped was unmapped once,
        /// on `thread`.
        fn unmaps(&self, thread: Option<&str>) -> (Unmaps, Unmaps) {
            let mut unmapped = lock(&self.unmapped).clone();
            unmapped.sort();
            let mut mapped: Vec<_> = (lock(&self.mapped).iter())
                .map(|&allocation| (allocation, thread.map(str::to_string)))
                .collect();
            mapped.sort();
            (unmapped, mapped)
        }
    }

    /// Quiesce, from a thread other than the one that made the device, with handles alive: held
    /// work ends NotRun with its handlers run, every allocation mapped is unmapped once on that
    /// thread, calls that need a thread are refused, memory stays mapped, and a second call
    /// answers at once with the first call's answer. A shared event then set to a value a listener
    /// waits for keeps its value and runs no listener. The last drop, on the test's thread, then
    /// frees everything without the hook: every gauge reads zero as it returns.
    #[test]
    fn every_device_quiesces_with_handles_alive() {
        use std::sync::atomic::AtomicU64;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let options = DeviceOptions {
                block_mappings: Some(hook.clone() as Arc<dyn BlockMappings>),
                ..idle_clock_held()
            };
            let device = Device::new(physical, options).expect("a device");
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let private = device
                .take_block(MemoryClass::Private, 1)
                .expect("a Private block");
            let (f, e) = (shared_event(&device), shared_event(&device));
            let heard = Arc::new(AtomicU64::new(0));
            let hears = Arc::clone(&heard);
            (e.notify_listener(5, move |value| hears.store(value, Ordering::SeqCst)))
                .expect("a listener");
            let queue = queue(&device);
            let held = queue.command_buffer().expect("a command buffer");
            fill(&held, &a, 7);
            held.encode_wait_for_event(f.as_event(), 1).expect("a wait");
            held.commit().expect("a commit");
            let open = queue.command_buffer().expect("a command buffer");
            within("the part before the wait", || word(&a) == 7);

            let quiesced = thread::scope(|scope| {
                scope
                    .spawn(|| device.quiesce(PATIENCE))
                    .join()
                    .expect("the quiescing thread")
            });
            assert!(quiesced, "{name}: idle within the timeout");
            let began = Instant::now();
            assert!(device.quiesce(PATIENCE), "{name}: the first call's answer");
            assert!(
                began.elapsed() < AT_ONCE,
                "{name}: a second call answers at once"
            );
            assert_eq!(held.error(), Some(CommandBufferError::NotRun), "{name}");
            held.wait_until_completed()
                .expect("a wait outside a scheduled handler");

            let (unmapped, mapped) = hook.unmaps(None);
            assert_eq!(
                unmapped, mapped,
                "{name}: each allocation mapped once, on the quiescing thread"
            );
            for block in [arena.block.allocation, private.allocation] {
                assert!(
                    unmapped.iter().any(|(allocation, _)| *allocation == block),
                    "{name}: {block:?}, a block's allocation"
                );
            }
            let count = unmapped.len();
            assert_eq!(word(&a), 7, "{name}: memory stays mapped");
            assert!(matches!(queue.command_buffer(), Err(Error::Quiesced)));
            assert!(matches!(
                device.take_block(MemoryClass::Shared, 1),
                Err(Error::Quiesced)
            ));
            assert!(matches!(
                device.new_buffer(private.id, 0, 64, Some(0)),
                Err(Error::Quiesced)
            ));
            assert!(matches!(open.enqueue(), Err(Error::Quiesced)));
            assert!(matches!(open.commit(), Err(Error::Quiesced)));
            assert!(matches!(e.notify_listener(1, |_| {}), Err(Error::Quiesced)));
            e.set_signaled_value(5);
            assert_eq!(e.signaled_value(), 5, "{name}: a host set after it");

            drop((a, arena, f, e, queue, held, open, device));
            let heard = heard.load(Ordering::SeqCst);
            assert_eq!(heard, 0, "{name}: no listener runs after quiesce");
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: every gauge zero as the drop returns"
            );
            assert_eq!(
                lock(&hook.unmapped).len(),
                count,
                "{name}: no unmap after quiesce"
            );
        }
    }

    /// A shared event set just after the completion thread, as a quiesce ends it, took the events
    /// left for it for the last time (`Done::last_take`): the set leaves nothing behind that take.
    /// The event keeps its value, no listener runs, and with the test's last handle every gauge
    /// reads zero.
    #[test]
    fn every_device_keeps_no_event_set_as_the_completion_thread_ends() {
        each_device(|name, _, device| {
            let event = shared_event(&device);
            let (hears, heard) = mpsc::channel::<u64>();
            (event.notify_listener(5, move |value| {
                let _ = hears.send(value);
            }))
            .expect("a listener");
            let (sets, set) = mpsc::channel::<()>();
            let late = event.clone();
            *lock(&device.core().done.last_take) = Some(Arc::new(move || {
                late.set_signaled_value(5);
                let _ = sets.send(());
            }));
            assert!(device.quiesce(PATIENCE), "{name}: idle within the timeout");
            (set.recv_timeout(PATIENCE)).expect("the set as the thread ends");
            // It holds a handle of the device.
            *lock(&device.core().done.last_take) = None;
            assert_eq!(event.signaled_value(), 5, "{name}: its value");
            assert!(heard.try_recv().is_err(), "{name}: no listener runs");
            drop((event, device));
        });
    }

    /// The last handle dropped in a handler, a completed one and a scheduled one, on the
    /// completion side: the reaper runs the teardown once the handler returns, so the block still held
    /// is unmapped there, the command buffer completes, and the instance's wait for its devices
    /// answers true once the device is destroyed, every gauge reading zero as it returns.
    /// The handler's handle is the last: `commit` gave the command buffer's up before the command
    /// buffer could complete.
    #[test]
    fn every_device_tears_down_from_a_handler() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let each = (devices.iter()).flat_map(|device| [(device, true), (device, false)]);
        for ((name, physical), completed) in each {
            let name = &match completed {
                true => format!("{name}: a completed handler"),
                false => format!("{name}: a scheduled handler"),
            };
            let hook = Arc::new(Hook::default());
            let options = DeviceOptions {
                block_mappings: Some(hook.clone() as Arc<dyn BlockMappings>),
                ..idle_clock_held()
            };
            let device = Device::new(physical, options).expect("a device");
            let counters = device.counters();
            let block = device
                .take_block(MemoryClass::Shared, 1)
                .expect("a Shared block");
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            drop(queue);
            let handles = Arc::new(AtomicUsize::new(0));
            let seen = Arc::clone(&handles);
            let last = move |_: &CommandBuffer| {
                seen.store(device.handles(), Ordering::SeqCst);
                drop(device);
            };
            match completed {
                true => command_buffer.add_completed_handler(last),
                false => command_buffer.add_scheduled_handler(last),
            }
            .expect("a handler");
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(
                handles.load(Ordering::SeqCst),
                1,
                "{name}: the handler held the last handle"
            );
            assert_eq!(command_buffer.error(), None, "{name}: it ran");
            assert!(
                instance.wait_until_devices_torn_down(PATIENCE),
                "{name}: torn down on the reaper"
            );
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: every gauge zero as the wait returns"
            );
            let (unmapped, mapped) = hook.unmaps(Some("m2v-reaper"));
            assert_eq!(
                unmapped, mapped,
                "{name}: each allocation mapped once, by the reaper"
            );
            assert!(
                unmapped
                    .iter()
                    .any(|(allocation, _)| *allocation == block.allocation),
                "{name}: the block's allocation"
            );
        }
    }

    /// The last handle of a device dropped in a completed handler of another device: its reaper runs
    /// the teardown, as in a handler of its own, so the block still held is unmapped there and no
    /// thread of the other device waits for this one's work.
    #[test]
    fn every_device_tears_down_from_another_devices_handler() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let options = DeviceOptions {
                block_mappings: Some(hook.clone() as Arc<dyn BlockMappings>),
                ..idle_clock_held()
            };
            let other = Device::new(physical, options).expect("a device");
            let counters = other.counters();
            let block = other
                .take_block(MemoryClass::Shared, 1)
                .expect("a Shared block");
            let device = Device::new(physical, idle_clock_held()).expect("a second device");
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let handles = Arc::new(AtomicUsize::new(0));
            let seen = Arc::clone(&handles);
            command_buffer
                .add_completed_handler(move |_| {
                    seen.store(other.handles(), Ordering::SeqCst);
                    drop(other);
                })
                .expect("a handler");
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(
                handles.load(Ordering::SeqCst),
                1,
                "{name}: the handler held the other device's last handle"
            );
            drop((command_buffer, queue, device));
            assert!(
                instance.wait_until_devices_torn_down(PATIENCE),
                "{name}: both devices torn down"
            );
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: every gauge of the other device zero"
            );
            let (unmapped, mapped) = hook.unmaps(Some("m2v-reaper"));
            assert_eq!(
                unmapped, mapped,
                "{name}: each allocation mapped once, by the reaper"
            );
            assert!(
                (unmapped.iter()).any(|(allocation, _)| *allocation == block.allocation),
                "{name}: the block's allocation"
            );
        }
    }

    /// Jobs given while the reaper is awake wake it no more: it takes its whole queue before it
    /// waits again. The reaper is held at a job, awake, and given 64 releases of images already
    /// gone; none of the gives wakes it, and once it goes on it does all 64 without being woken.
    #[test]
    fn every_device_wakes_the_reaper_only_while_it_sleeps() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let reaper = &device.core().reaper;
            // The reaper holds at this job until `resume` drops, at the end or in a panic.
            let (resume, parked) = mpsc::channel::<()>();
            let (entered, holding) = mpsc::channel::<()>();
            reaper.give(crate::reaper::Job::Teardown(Box::new(
                move |_: &Arc<crate::device::Core>| {
                    let _ = entered.send(());
                    let _ = parked.recv();
                },
            )));
            holding
                .recv_timeout(PATIENCE)
                .unwrap_or_else(|_| panic!("{name}: the reaper at the held job"));
            let woken = reaper.wakes.load(Ordering::Relaxed);
            for _ in 0..64 {
                reaper.give(crate::reaper::Job::Released(std::sync::Weak::new(), 0));
            }
            let given = reaper.wakes.load(Ordering::Relaxed) - woken;
            assert!(
                counters.gauges().releases_waiting >= 64,
                "{name}: the releases wait for the held reaper"
            );
            drop(resume);
            within("the reaper's releases", || {
                counters.gauges().releases_waiting == 0
            });
            let after = reaper.wakes.load(Ordering::Relaxed) - woken;
            println!("{name}: 64 releases given to the awake reaper woke it {given} times, {after} in all");
            assert_eq!(given, 0, "{name}: wakes of the awake reaper");
            assert_eq!(after, 0, "{name}: wakes once it went on");
        });
    }

    /// The last handle dropped in a scheduled handler while another queue's completed
    /// handler holds a thread of the completion side: the drop returns at once, and the reaper, which
    /// tears down, joins every other thread before anything of the device goes.
    /// While the completion thread is held, at least it and the reaper hold their slots of
    /// `Gauges::threads` (where the OS gives ids), no allocation is unmapped and the blocks live;
    /// once it is let go, the reaper unmaps each allocation and the device is destroyed, and every
    /// gauge reads zero, the reaper's slot among them, which it gives up only once it has dropped
    /// the device: it touches nothing of the device after that. Both command buffers have nothing
    /// for the GPU, so each is scheduled and completes as the submit thread reaches it.
    #[test]
    fn every_device_torn_down_in_a_handler_joins_the_others_before_destroying_what_they_reach() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let options = DeviceOptions {
                block_mappings: Some(hook.clone() as Arc<dyn BlockMappings>),
                ..idle_clock_held()
            };
            let device = Device::new(physical, options).expect("a device");
            let counters = device.counters();
            let four: Vec<u64> = (counters.gauges().threads.iter())
                .copied()
                .filter(|&id| id != 0)
                .collect();
            let alive = || {
                let now = counters.gauges().threads;
                four.iter().filter(|id| now.contains(id)).count()
            };
            let block = device
                .take_block(MemoryClass::Shared, 1)
                .expect("a Shared block");
            let held = queue(&device).command_buffer().expect("a command buffer");
            let last = queue(&device).command_buffer().expect("a command buffer");
            let (entered, inside) = mpsc::channel::<()>();
            let (release, gate) = mpsc::channel::<()>();
            let (dropped, gone) = mpsc::channel::<usize>();
            held.add_completed_handler(move |_| {
                let _ = entered.send(());
                let _ = gate.recv();
            })
            .expect("a handler");
            last.add_scheduled_handler(move |_| {
                let handles = device.handles();
                drop(device);
                let _ = dropped.send(handles);
            })
            .expect("a handler");
            held.commit().expect("a commit");
            last.commit().expect("a commit");
            let handles = (gone.recv_timeout(PATIENCE)).expect("the handler's drop returns");
            assert_eq!(handles, 1, "{name}: the handler held the last handle");
            inside
                .recv_timeout(PATIENCE)
                .expect("the completed handler holds the completion thread");
            assert!(
                alive() >= four.len().min(2),
                "{name}: the completion thread and the reaper live while the one is held"
            );
            assert!(
                lock(&hook.unmapped).is_empty(),
                "{name}: no allocation unmapped while the completion thread is held"
            );
            assert!(
                counters.gauges().blocks > 0,
                "{name}: the blocks live while the completion thread is held"
            );
            release.send(()).expect("the handler waits");
            finished(name, &held);
            finished(name, &last);
            within("the teardown", || counters.gauges() == Gauges::default());
            assert_eq!(alive(), 0, "{name}: every thread ended");
            let (unmapped, mapped) = hook.unmaps(Some("m2v-reaper"));
            assert_eq!(
                unmapped, mapped,
                "{name}: each allocation mapped once, by the reaper"
            );
            assert!(
                unmapped
                    .iter()
                    .any(|(allocation, _)| *allocation == block.allocation),
                "{name}: the block's allocation"
            );
        }
    }

    /// Quiesce in a scheduled handler answers false at once: the completion side, which runs the
    /// handler, is not waited for, nor is what the GPU runs. Its
    /// deadline is ten times the test's patience, so an answer within that patience was not the
    /// deadline's. The command buffer still completes, and the device then tears down.
    #[test]
    fn every_device_answers_false_to_a_quiesce_in_a_scheduled_handler() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &a, 9);
            let (answered, answer) = mpsc::channel();
            let quiescing = device.clone();
            command_buffer
                .add_scheduled_handler(move |_| {
                    let _ = answered.send(quiescing.quiesce(PATIENCE * 10));
                })
                .expect("a handler");
            command_buffer.commit().expect("a commit");
            let idle =
                (answer.recv_timeout(PATIENCE)).expect("the handler's answer, before its deadline");
            assert!(!idle, "{name}: false in a scheduled handler");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}: it ran");
            assert_eq!(word(&a), 9, "{name}");
            assert!(!device.quiesce(PATIENCE), "{name}: a later call's answer");
            drop((a, arena, queue, command_buffer, device));
            within("the teardown", || counters.gauges() == Gauges::default());
        });
    }

    /// Quiesce in the scheduled handler of a command buffer its queue holds, with no room for it:
    /// the submit thread submits what is ready before it ends ([`Device::quiesce`]), and the call
    /// waits for none of what the GPU runs. So the held command
    /// buffer runs and completes, and its completed handler with it, and the device tears down with
    /// nothing left.
    #[test]
    fn every_device_runs_a_held_command_buffer_whose_scheduled_handler_quiesces() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let queue = queue(&device);
            behind_busy(name, &device, &queue, |busy, _, _| {
                let held = queue.command_buffer().expect("a command buffer");
                fill(&held, &a, 9);
                let (answered, answer) = mpsc::channel();
                let quiescing = device.clone();
                held.add_scheduled_handler(move |_| {
                    let _ = answered.send(quiescing.quiesce(PATIENCE * 10));
                })
                .expect("a handler");
                let (completed, completion) = mpsc::channel();
                held.add_completed_handler(move |held| {
                    let _ = completed.send(held.error());
                })
                .expect("a handler");
                held.commit().expect("a commit");
                let idle = (answer.recv_timeout(PATIENCE))
                    .expect("the handler's answer, before its deadline");
                assert!(!idle, "{name}: false in a scheduled handler");
                busy.open();
                assert_eq!(
                    completion.recv_timeout(PATIENCE),
                    Ok(None),
                    "{name}: the held command buffer ran, its completed handler with it"
                );
                finished(name, &held);
                assert_eq!(word(&a), 9, "{name}: its fill");
            });
            drop((a, arena, queue, device));
            within("the teardown", || counters.gauges() == Gauges::default());
        });
    }

    /// Two threads wait in [`CommandQueue::command_buffer`] for the one place of a queue whose
    /// command buffer is never committed. Quiesce ends both waits: each call returns
    /// [`Error::Quiesced`], as every later call that needs a runtime thread does.
    #[test]
    fn every_device_ends_the_waits_for_a_queue_s_place_at_a_quiesce() {
        const WAITERS: u32 = 2;
        each_device(|name, _, device| {
            let counters = device.counters();
            let queue = device.new_command_queue(1).expect("a queue");
            let open = queue.command_buffer().expect("a command buffer");
            let (answered, answers) = mpsc::channel();
            let waiters: Vec<_> = (0..WAITERS)
                .map(|_| {
                    let (queue, answered) = (queue.clone(), answered.clone());
                    thread::spawn(move || {
                        let _ = answered.send(queue.command_buffer().err());
                    })
                })
                .collect();
            within("both threads' waits", || {
                queue.waiting_for_test() == WAITERS
            });
            assert!(device.quiesce(PATIENCE), "{name}: idle within the timeout");
            for _ in 0..WAITERS {
                let answer = (answers.recv_timeout(PATIENCE))
                    .unwrap_or_else(|_| panic!("{name}: a thread still waits past the quiesce"));
                assert!(
                    matches!(answer, Some(Error::Quiesced)),
                    "{name}: {answer:?}"
                );
            }
            for waiter in waiters {
                waiter.join().expect("a waiting thread");
            }
            drop((open, queue, device));
            within("the teardown", || counters.gauges() == Gauges::default());
        });
    }

    /// A drop after a late quiesce joins the thread the quiesce left running before anything that
    /// thread can reach goes (the device, the instance, a queue): the shape of a process that ends
    /// with a runtime thread still running. With the completion thread held in a completed
    /// handler (the command buffer retired, so its work holds no device handle and the test's are
    /// the last), a quiesce with no time to wait answers false at once and leaves that thread
    /// running, its slot of `Gauges::threads` held (its thread id, where the OS gives one), and a
    /// second call answers false at once. The device's last handle, dropped on another thread, has not returned half a second later, the
    /// blocks live, and the thread holds its slot; once the handler lets it go, the drop returns,
    /// every gauge reads zero and no thread of the device's holds a slot. Under the validation
    /// layer, as every device test.
    #[test]
    fn every_device_dropped_after_a_late_quiesce_joins_the_late_thread_first() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let four: Vec<u64> = (counters.gauges().threads.iter())
                .copied()
                .filter(|&id| id != 0)
                .collect();
            let alive = || {
                let now = counters.gauges().threads;
                four.iter().filter(|id| now.contains(id)).count()
            };
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &a, 5);
            let (release, gate) = mpsc::channel::<()>();
            let (entered, inside) = mpsc::channel::<()>();
            command_buffer
                .add_completed_handler(move |_| {
                    let _ = entered.send(());
                    let _ = gate.recv();
                })
                .expect("a handler");
            command_buffer.commit().expect("a commit");
            inside
                .recv_timeout(PATIENCE)
                .expect("the handler holds the completion thread");
            assert!(
                !device.quiesce(Duration::ZERO),
                "{name}: no time to wait, an answer at once"
            );
            let began = Instant::now();
            assert!(!device.quiesce(PATIENCE), "{name}: the first call's answer");
            assert!(
                began.elapsed() < AT_ONCE,
                "{name}: a second call answers at once"
            );
            assert!(
                alive() >= four.len().min(1),
                "{name}: the held thread is left running"
            );
            let (dropped, gone) = mpsc::channel::<()>();
            let dropping = thread::spawn(move || {
                drop((a, arena, queue, device));
                let _ = dropped.send(());
            });
            assert!(
                gone.recv_timeout(Duration::from_millis(500)).is_err(),
                "{name}: the drop waits for the held thread"
            );
            assert!(
                counters.gauges().blocks > 0,
                "{name}: the blocks live while the held thread runs"
            );
            assert!(alive() >= four.len().min(1), "{name}: the held thread runs");
            release.send(()).expect("the handler waits");
            (gone.recv_timeout(PATIENCE)).expect("the drop returns once the held thread ended");
            dropping.join().expect("the dropping thread");
            finished(name, &command_buffer);
            drop(command_buffer);
            within("the teardown", || counters.gauges() == Gauges::default());
            assert_eq!(alive(), 0, "{name}: every thread ended");
        });
    }

    /// A second quiesce while the first still runs answers false at once; once the first has
    /// answered true, a later call answers true at once; and the last handle, dropped on the test's
    /// thread after that answer, tears the device down in that drop: every gauge reads zero as it
    /// returns. The first waits for the completion thread, which a completed handler holds.
    #[test]
    fn every_device_answers_a_second_quiesce_at_once() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &a, 6);
            let (release, gate) = mpsc::channel::<()>();
            let (entered, inside) = mpsc::channel::<()>();
            command_buffer
                .add_completed_handler(move |_| {
                    let _ = entered.send(());
                    let _ = gate.recv();
                })
                .expect("a handler");
            command_buffer.commit().expect("a commit");
            inside
                .recv_timeout(PATIENCE)
                .expect("the handler holds the completion thread");
            let first = thread::scope(|scope| {
                let first = scope.spawn(|| device.quiesce(PATIENCE));
                within("the first quiesce to start", || device.core().closed());
                let began = Instant::now();
                assert!(
                    !device.quiesce(PATIENCE),
                    "{name}: false while the first runs"
                );
                assert!(began.elapsed() < AT_ONCE, "{name}: at once");
                release.send(()).expect("the handler waits");
                first.join().expect("the quiescing thread")
            });
            assert!(first, "{name}: idle once the handler returned");
            let began = Instant::now();
            assert!(device.quiesce(PATIENCE), "{name}: the first call's answer");
            assert!(began.elapsed() < AT_ONCE, "{name}: at once");
            finished(name, &command_buffer);
            assert_eq!(word(&a), 6, "{name}");
            drop((a, arena, queue, command_buffer, device));
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: every gauge zero as the drop returns"
            );
        });
    }

    /// Nothing the runtime keeps for itself counts as a handle of the device: a command buffer
    /// held by an event wait keeps a buffer, a texture and a sampler state, and once the test
    /// drops its handles of them, of the queue and of the command buffer, the device's handles are
    /// the test's two (the device and the event). The test's last drop, the command buffer then
    /// free to run, tears the device down in that drop, with no wait: every gauge reads zero as it
    /// returns, and the instance's wait for its devices, with nothing pending, answers true at
    /// once.
    #[test]
    fn every_device_counts_nothing_a_command_buffer_keeps_as_a_handle() {
        use crate::{
            IndexClass, PixelFormat, SamplerDescriptor, TextureDescriptor, TextureType,
            TextureUsage,
        };
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default()).expect("a device");
            let counters = device.counters();
            let event = shared_event(&device);
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let texture = device.new_texture_for_views(&d).expect("a texture");
            let _grant = (device.grant_indices(IndexClass::Sampler, 1, 1)).expect("an index");
            let state =
                (device.new_sampler_state(&SamplerDescriptor::new(), 1)).expect("a sampler state");
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            fill(&command_buffer, &a, 1);
            (command_buffer.keep_for_test(&[&texture], &[&state])).expect("kept");
            command_buffer.commit().expect("a commit");
            drop((a, arena, texture, state, queue, command_buffer));
            assert_eq!(
                device.handles(),
                2,
                "{name}: the test's device and event, and nothing the command buffer keeps"
            );
            event.set_signaled_value(1);
            drop((event, device));
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: every gauge zero as the drop returns"
            );
            let began = Instant::now();
            assert!(
                instance.wait_until_devices_torn_down(PATIENCE),
                "{name}: nothing pending"
            );
            assert!(began.elapsed() < AT_ONCE, "{name}: at once");
        }
    }

    /// Command buffers of one queue, each made of the record of the one retired before it, keep a
    /// buffer, a texture and a sampler state anew: one reference of each while one records and
    /// runs, however often it uses them, and none once it has retired.
    #[test]
    fn every_device_keeps_an_object_again_in_a_command_buffer_of_a_used_record() {
        use crate::kept::Handle;
        use crate::{
            IndexClass, PixelFormat, SamplerDescriptor, TextureDescriptor, TextureType,
            TextureUsage,
        };
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let texture = device.new_texture_for_views(&d).expect("a texture");
            let _grant = (device.grant_indices(IndexClass::Sampler, 1, 1)).expect("an index");
            let state =
                (device.new_sampler_state(&SamplerDescriptor::new(), 1)).expect("a sampler state");
            let counts = || {
                [
                    Arc::strong_count(Handle::object(&a)),
                    Arc::strong_count(Handle::object(&texture)),
                    Arc::strong_count(Handle::object(&state)),
                ]
            };
            let idle = counts();
            let kept = idle.map(|count| count + 1);
            let queue = queue(&device);
            for turn in 0..3 {
                let records = queue.live_for_test().1;
                assert_eq!(records, usize::from(turn > 0), "{name}: the used record");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                for uses in 1..=3 {
                    // No command: the test's raw fills of one buffer would lie in no order.
                    (command_buffer.record_for_test(&[&a], |_, _| ())).expect("kept");
                    (command_buffer.keep_for_test(&[&texture], &[&state])).expect("kept");
                    assert_eq!(counts(), kept, "{name}, turn {turn}: {uses} uses");
                }
                ran(name, &command_buffer);
                drop(command_buffer);
                let what = format!("{name}, turn {turn}: the objects given back");
                within(&what, || {
                    counts() == idle && queue.live_for_test() == (0, 1)
                });
            }
        });
    }

    /// An event's last holder may be the completion thread, whose drop of it drops the closures of
    /// the listeners its value never reached, and what they own: a value here that sets another
    /// shared event as it drops, which takes the completion side's lock. The thread holds no lock
    /// then: the other event's listener runs. The event is given to the thread with no value
    /// reached, as a host value's call gives it where another round ran the listener it was
    /// given for.
    #[test]
    fn every_device_drops_an_unreached_listener_with_no_lock_held() {
        struct Sets(SharedEvent, u64);
        impl Drop for Sets {
            fn drop(&mut self) {
                self.0.set_signaled_value(self.1);
            }
        }
        each_device(|name, _, device| {
            let (event, other) = (shared_event(&device), shared_event(&device));
            let (hears, heard) = mpsc::channel();
            other
                .notify_listener(5, move |value| {
                    let _ = hears.send(value);
                })
                .expect("a listener");
            let sets = Sets(other.clone(), 5);
            (event.notify_listener(1, move |_| drop(sets))).expect("a listener");
            // The rounds are held while the test drops its handle.
            let rounds = device.core().done.hold_rounds();
            (device.core().done).fire(Arc::clone(event.as_event().inner()));
            drop(event);
            assert!(heard.try_recv().is_err(), "{name}: nothing set it yet");
            drop(rounds);
            let Ok(value) = heard.recv_timeout(PATIENCE) else {
                // The thread waits for itself: a teardown would wait for it.
                std::mem::forget((other, device));
                panic!("{name}: the other event's listener never ran");
            };
            assert_eq!(value, 5, "{name}");
            drop((other, device));
        });
    }

    /// The last handle dropped in a listener: in the listener, the instance's wait for its
    /// devices answers false at once; while the listener holds the handle, it answers false once
    /// its timeout passes, and `Gauges::handles_out` reads 1; once the listener drops the handle,
    /// the reaper tears the device down, the wait answers true, and every gauge reads zero as it
    /// returns.
    #[test]
    fn every_device_torn_down_from_a_listener_is_waited_for() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default()).expect("a device");
            let counters = device.counters();
            let event = shared_event(&device);
            let (release, gate) = mpsc::channel::<()>();
            let (answered, answer) = mpsc::channel::<(bool, Duration)>();
            let waiting = Instance::clone(&instance);
            let held = device.clone();
            event
                .notify_listener(1, move |_| {
                    let began = Instant::now();
                    let own = waiting.wait_until_devices_torn_down(PATIENCE);
                    let _ = answered.send((own, began.elapsed()));
                    let _ = gate.recv();
                    drop(held);
                })
                .expect("a listener");
            event.set_signaled_value(1);
            let (own, took) = (answer.recv_timeout(PATIENCE)).expect("the listener's answer");
            assert!(
                !own && took < AT_ONCE,
                "{name}: false at once in the listener"
            );
            drop((event, device));
            assert!(
                !instance.wait_until_devices_torn_down(Duration::from_millis(100)),
                "{name}: false while the listener holds a handle"
            );
            assert_eq!(counters.gauges().handles_out, 1, "{name}: a handle is out");
            release.send(()).expect("the listener waits");
            assert!(
                instance.wait_until_devices_torn_down(PATIENCE),
                "{name}: torn down on the reaper"
            );
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: every gauge zero as the wait returns"
            );
        }
    }

    /// In a scheduled handler: the command buffer reads Scheduled with its kernel times set, and each
    /// call answers as it does elsewhere: a commit, an upload, a readback, the objects that take an
    /// upload, a wait for another queue's command buffer. A wait for what its own queue does only once
    /// the handler returned is `WaitOnOwnThread`.
    #[test]
    fn every_device_runs_each_call_in_a_scheduled_handler() {
        use crate::{PixelFormat, Region, TextureDescriptor, TextureType, TextureUsage};
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b) = (arena.buffer(), arena.buffer());
            let private = device
                .take_block(MemoryClass::Private, 4096)
                .expect("a Private block");
            let shared = device
                .take_block(MemoryClass::Shared, 4096)
                .expect("a Shared block");
            let event = shared_event(&device);
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let texture = device.new_texture_for_views(&d).expect("a texture");
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &a, 3);
            let other = queue.command_buffer().expect("a command buffer");
            fill(&other, &b, 4);
            let later = queue.command_buffer().expect("a command buffer");
            let (answered, answers) = mpsc::channel();
            let beside = self::queue(&device)
                .command_buffer()
                .expect("a command buffer");
            fill(&beside, &b, 9);
            let (in_device, in_other, in_later, in_event, in_texture, in_beside) = (
                device.clone(),
                other.clone(),
                later.clone(),
                event.clone(),
                texture.clone(),
                beside.clone(),
            );
            let private_id = private.id;
            let shared_id = shared.id;
            let copy = (!device.has_unified_memory()).then_some((private_id, 2048));
            command_buffer
                .add_scheduled_handler(move |own| {
                    let refused = |result: Result<(), Error>| -> String { format!("{result:?}") };
                    let region = Region {
                        origin: [0, 0, 0],
                        size: [1, 1, 1],
                    };
                    let mut bytes = [0_u8; 4];
                    let lines = vec![
                        ("status", format!("{:?}", own.status())),
                        (
                            "kernel times",
                            format!(
                                "{}",
                                own.kernel_start_time() > 0
                                    && own.kernel_end_time() >= own.kernel_start_time()
                            ),
                        ),
                        ("commit beside", refused(in_beside.commit())),
                        (
                            "wait_until_scheduled beside",
                            refused(in_beside.wait_until_scheduled()),
                        ),
                        (
                            "wait_until_completed beside",
                            refused(in_beside.wait_until_completed()),
                        ),
                        ("commit", refused(in_other.commit())),
                        ("wait_until_scheduled", refused(own.wait_until_scheduled())),
                        ("wait_until_completed", refused(own.wait_until_completed())),
                        (
                            "wait_until_signaled_value",
                            refused(
                                in_event
                                    .wait_until_signaled_value(1, Duration::ZERO)
                                    .map(drop),
                            ),
                        ),
                        (
                            "replace_region",
                            refused(in_texture.replace_region(
                                region,
                                0,
                                0,
                                crate::HostBytes::from(&[0; 4][..]),
                                4,
                                4,
                            )),
                        ),
                        (
                            "get_bytes",
                            refused(in_texture.get_bytes(&mut bytes, 4, 4, region, 0, 0)),
                        ),
                        (
                            "zero_block_range",
                            refused(in_device.zero_block_range(private_id, 0, 0)),
                        ),
                        (
                            "new_managed_buffer",
                            refused(
                                (in_device.new_managed_buffer((shared_id, 1024), copy, 64, 0))
                                    .map(drop),
                            ),
                        ),
                        (
                            "new_buffer zeroed in a Private block",
                            refused(in_device.new_buffer(private_id, 0, 64, Some(0)).map(drop)),
                        ),
                        (
                            "new_buffer in a Private block, not zeroed",
                            refused(in_device.new_buffer(private_id, 64, 64, None).map(drop)),
                        ),
                        (
                            "new_buffer zeroed in a Shared block",
                            refused(in_device.new_buffer(shared_id, 0, 64, Some(0)).map(drop)),
                        ),
                        ("enqueue", refused(in_later.enqueue())),
                        (
                            "new_texture_for_views",
                            refused(in_device.new_texture_for_views(&d).map(drop)),
                        ),
                    ];
                    let _ = answered.send(lines);
                })
                .expect("a handler");
            command_buffer.commit().expect("a commit");
            let lines = answers
                .recv_timeout(PATIENCE)
                .expect("the handler's answers");
            let refusal = format!(
                "{:?}",
                Err::<(), Error>(Error::Refused(Refusal::WaitOnOwnThread))
            );
            for (call, answer) in &lines {
                let want = match *call {
                    "status" => format!("{:?}", CommandBufferStatus::Scheduled),
                    "kernel times" => "true".to_string(),
                    "wait_until_scheduled" | "wait_until_completed" => refusal.clone(),
                    _ => "Ok(())".to_string(),
                };
                assert_eq!(*answer, want, "{name}: {call}");
            }
            assert_eq!(lines.len(), 18, "{name}: {lines:?}");
            finished(name, &command_buffer);
            assert_eq!(later.status(), CommandBufferStatus::Enqueued, "{name}");
            finished(name, &other);
            later
                .commit()
                .expect("a commit of the one the handler enqueued");
            finished(name, &later);
            assert_eq!((word(&a), word(&b)), (3, 4), "{name}");
            assert!(event
                .wait_until_signaled_value(0, Duration::ZERO)
                .expect("a wait outside a scheduled handler"));
        });
    }

    /// In a completed handler, a wait for what its queue does only once it returned is refused with
    /// `WaitOnOwnThread`, and one already met answers at once: the handler's own command buffer has
    /// completed. A command buffer asked of the handler's full queue is refused there and in a
    /// scheduled handler. A wait for an event's value ends at its timeout, and in a listener one for
    /// what a queue does ends once it did.
    #[test]
    fn every_device_refuses_in_a_handler_each_wait_its_own_queue_would_have_to_end() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let event = shared_event(&device);
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &a, 5);
            let held = queue.command_buffer().expect("a command buffer");
            let answer = |result: Result<(), Error>| format!("{result:?}");
            let shortly = Duration::from_millis(20);
            let (answered, answers) = mpsc::channel();
            let (in_answered, in_queue) = (answered.clone(), queue.clone());
            command_buffer
                .add_scheduled_handler(move |_| {
                    let made = in_queue.command_buffer().map(drop);
                    let _ = in_answered.send(vec![("scheduled: a full queue", answer(made))]);
                })
                .expect("a handler");
            let (in_answered, in_queue, in_held, in_event) =
                (answered.clone(), queue.clone(), held.clone(), event.clone());
            command_buffer
                .add_completed_handler(move |own| {
                    let waited = |value| in_event.wait_until_signaled_value(value, shortly);
                    let made = in_queue.command_buffer();
                    let lines = vec![
                        (
                            "completed: own completed",
                            answer(own.wait_until_completed()),
                        ),
                        (
                            "completed: own scheduled",
                            answer(own.wait_until_scheduled()),
                        ),
                        (
                            "completed: held completed",
                            answer(in_held.wait_until_completed()),
                        ),
                        (
                            "completed: held scheduled",
                            answer(in_held.wait_until_scheduled()),
                        ),
                        ("completed: value 0", format!("{:?}", waited(0))),
                        ("completed: value 1", format!("{:?}", waited(1))),
                        (
                            "completed: value 1 at once",
                            format!(
                                "{:?}",
                                in_event.wait_until_signaled_value(1, Duration::ZERO)
                            ),
                        ),
                        ("completed: room", format!("{:?}", made.as_ref().map(drop))),
                        (
                            "completed: a full queue",
                            answer(in_queue.command_buffer().map(drop)),
                        ),
                    ];
                    drop(made);
                    let _ = in_answered.send(lines);
                })
                .expect("a handler");
            command_buffer.commit().expect("a commit");
            let mut lines = answers
                .recv_timeout(PATIENCE)
                .expect("the scheduled answers");
            lines.extend(
                answers
                    .recv_timeout(PATIENCE)
                    .expect("the completed answers"),
            );
            finished(name, &command_buffer);
            let beside = self::queue(&device)
                .command_buffer()
                .expect("a command buffer");
            fill(&beside, &a, 6);
            let (in_queue, in_beside, in_done, in_event) = (
                queue.clone(),
                beside.clone(),
                command_buffer.clone(),
                event.clone(),
            );
            event
                .notify_listener(1, move |_| {
                    let waited = |value| in_event.wait_until_signaled_value(value, shortly);
                    let made = in_queue.command_buffer();
                    let lines = vec![
                        ("listener: value 1", format!("{:?}", waited(1))),
                        ("listener: value 2", format!("{:?}", waited(2))),
                        ("listener: beside committed", answer(in_beside.commit())),
                        (
                            "listener: beside scheduled",
                            answer(in_beside.wait_until_scheduled()),
                        ),
                        (
                            "listener: beside completed",
                            answer(in_beside.wait_until_completed()),
                        ),
                        (
                            "listener: done completed",
                            answer(in_done.wait_until_completed()),
                        ),
                        ("listener: room", format!("{:?}", made.as_ref().map(drop))),
                    ];
                    drop(made);
                    let _ = answered.send(lines);
                })
                .expect("a listener");
            event.set_signaled_value(1);
            lines.extend(
                answers
                    .recv_timeout(PATIENCE)
                    .expect("the listener's answers"),
            );
            let refusal = answer(Err(Error::Refused(Refusal::WaitOnOwnThread)));
            for (call, got) in &lines {
                let want = match *call {
                    "completed: own completed"
                    | "completed: own scheduled"
                    | "completed: room"
                    | "listener: beside committed"
                    | "listener: beside scheduled"
                    | "listener: beside completed"
                    | "listener: done completed"
                    | "listener: room" => "Ok(())".to_string(),
                    "completed: value 0" | "listener: value 1" => "Ok(true)".to_string(),
                    "completed: value 1" | "completed: value 1 at once" | "listener: value 2" => {
                        "Ok(false)".to_string()
                    }
                    _ => refusal.clone(),
                };
                assert_eq!(*got, want, "{name}: {call}");
            }
            assert_eq!(lines.len(), 17, "{name}: {lines:?}");
            // Outside a handler the same waits answer as before.
            assert_eq!(word(&a), 6, "{name}");
            assert_eq!(held.status(), CommandBufferStatus::NotEnqueued, "{name}");
            let more = queue.command_buffer().expect("room outside a handler");
            assert!(event
                .wait_until_signaled_value(1, Duration::ZERO)
                .expect("a wait outside a handler"));
            drop((more, held, beside, command_buffer, queue, event));
        });
    }

    /// At a loss the consumer reports, its own `vkQueuePresentKHR`'s (`Device::report_loss`): a
    /// host wait for a pending signal ends false; the command buffer in flight ends DeviceLost in
    /// flight, the held one and every later commit DeviceLost not in flight; the device names the
    /// reported call and result, none before it, and keeps them through a second report of
    /// another call; the device tears down, and a new device opens, names no loss, and runs work.
    #[test]
    fn every_device_ends_its_work_at_a_reported_loss_and_a_new_device_opens() {
        let first = DeviceLoss {
            call: "vkQueuePresentKHR",
            result: vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        };
        let second = DeviceLoss {
            call: "vkAcquireNextImageKHR",
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            fault: None,
        };
        each_device(|name, instance, device| {
            assert_eq!(device.loss(), None, "{name}: no loss before the loss");
            let (f, g) = (shared_event(&device), shared_event(&device));
            let queue = queue(&device);
            let other = self::queue(&device);
            // In flight: held with every later command behind busy work.
            let busy = Busy::new(&device);
            let in_flight = queue.command_buffer().expect("a command buffer");
            in_flight
                .encode_signal_event(g.as_event(), 1)
                .expect("a signal");
            let before = device.counters().metrics().submissions;
            in_flight.commit().expect("a commit");
            let held = other.command_buffer().expect("a command buffer");
            held.encode_wait_for_event(f.as_event(), 1).expect("a wait");
            held.commit().expect("a commit");
            // Submitted, and `Committed` while the value it waits for is not reached.
            within("the submission", || {
                device.counters().metrics().submissions > before
            });
            let waiting = thread::scope(|scope| {
                let waiter = scope.spawn(|| {
                    g.wait_until_signaled_value(1, PATIENCE)
                        .expect("a wait outside a scheduled handler")
                });
                thread::sleep(Duration::from_millis(20));
                device.report_loss(first.clone());
                waiter.join().expect("the waiter")
            });
            assert!(
                !waiting,
                "{name}: a wait for a pending signal ends at the loss"
            );
            assert_eq!(
                device.loss(),
                Some(first.clone()),
                "{name}: the reported loss"
            );
            device.report_loss(second.clone());
            assert_eq!(
                device.loss(),
                Some(first.clone()),
                "{name}: a second report keeps the first's cause"
            );

            busy.open();
            finished(name, &in_flight);
            finished(name, &held);
            let late = queue.command_buffer().expect("a command buffer");
            late.commit().expect("a commit");
            finished(name, &late);
            for (command_buffer, in_flight) in [(&in_flight, true), (&held, false), (&late, false)]
            {
                assert_eq!(
                    command_buffer.error(),
                    Some(CommandBufferError::DeviceLost { in_flight }),
                    "{name}"
                );
            }
            let physical = physical_of(instance, &device);
            drop((busy, f, g, queue, other, device));

            let device = Device::new(&physical, DeviceOptions::default()).expect("a new device");
            assert_eq!(device.loss(), None, "{name}: the new device's loss");
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let a = arena.buffer();
            let queue = self::queue(&device);
            let after = queue.command_buffer().expect("a command buffer");
            fill(&after, &a, 9);
            after.commit().expect("a commit");
            finished(name, &after);
            assert_eq!(
                (after.status(), word(&a)),
                (CommandBufferStatus::Completed, 9)
            );
            drop((a, arena, queue, device));
            within("the new device's teardown", || {
                counters.gauges() == Gauges::default()
            });
        });
    }

    /// A reported loss is taken as given, whatever its result: a report of `SUCCESS` ends the
    /// device's work as any loss does, the device names it, and a later commit ends DeviceLost not
    /// in flight.
    #[test]
    fn every_device_takes_a_reported_loss_as_given_whatever_its_result() {
        let report = DeviceLoss {
            call: "vkQueuePresentKHR",
            result: vk::Result::SUCCESS,
            fault: None,
        };
        each_device(|name, _, device| {
            let queue = queue(&device);
            device.report_loss(report.clone());
            assert_eq!(
                device.loss(),
                Some(report.clone()),
                "{name}: the reported loss"
            );
            let late = queue.command_buffer().expect("a command buffer");
            late.commit().expect("a commit");
            finished(name, &late);
            assert_eq!(
                late.error(),
                Some(CommandBufferError::DeviceLost { in_flight: false }),
                "{name}"
            );
            drop((late, queue, device));
        });
    }

    /// A block released while a command buffer that uses it is held stays out of the pool until
    /// that command buffer retires.
    #[test]
    fn every_device_keeps_a_released_block_until_its_last_command_buffer_retires() {
        each_device(|name, _, device| {
            let block = device
                .take_block(MemoryClass::Private, 1)
                .expect("a Private block");
            let buffer = device
                .new_buffer(block.id, 0, 4096, None)
                .expect("a buffer");
            let f = shared_event(&device);
            let queue = queue(&device);
            let held = queue.command_buffer().expect("a command buffer");
            fill(&held, &buffer, 5);
            held.encode_wait_for_event(f.as_event(), 1).expect("a wait");
            held.commit().expect("a commit");
            drop(buffer);
            let id = block.id;
            device.release_block(block).expect("a release");
            thread::sleep(Duration::from_millis(50));
            let pool = &device.core().pool;
            assert!(!pool.holds(id), "{name}: back while in use");
            f.set_signaled_value(1);
            finished(name, &held);
            within("the block's return", || pool.holds(id));
            drop((f, queue, device));
        });
    }

    /// A block whose last handle drops, with no `release_block`, while a held command buffer uses
    /// it: its number names nothing at once, and the block stays out of the pool until the
    /// command buffer completes, then comes back to it.
    #[test]
    fn every_device_gives_back_a_dropped_block_once_its_last_command_buffer_retires() {
        each_device(|name, _, device| {
            let f = shared_event(&device);
            let queue = queue(&device);
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("a Shared block");
            let id = block.id;
            let buffer = (device.new_buffer(id, 0, 4096, None)).expect("a buffer");
            let held = queue.command_buffer().expect("a command buffer");
            fill(&held, &buffer, 5);
            held.encode_wait_for_event(f.as_event(), 1).expect("a wait");
            held.commit().expect("a commit");
            drop((buffer, block));
            assert!(
                matches!(device.new_buffer(id, 0, 256, None), Err(Error::NoSuchBlock(gone)) if gone == id),
                "{name}: the dropped block's number"
            );
            thread::sleep(Duration::from_millis(50));
            let pool = &device.core().pool;
            assert!(!pool.holds(id), "{name}: back while in use");
            f.set_signaled_value(1);
            finished(name, &held);
            within("the dropped block's return", || pool.holds(id));
            drop((f, queue, device));
        });
    }

    /// Clones of a block's handle share one claim: dropping one of two gives nothing back, and
    /// the block's number still names it; releasing the other gives it back. A handle that
    /// outlives its device finds its block freed by the teardown, every gauge zero, and its drop
    /// does nothing.
    #[test]
    fn every_device_gives_back_a_block_at_its_last_clone_and_frees_it_at_teardown() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let pool = &device.core().pool;
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("a Shared block");
            let id = block.id;
            let clone = block.clone();
            drop(block);
            thread::sleep(Duration::from_millis(50));
            assert!(
                !pool.holds(id),
                "{name}: back with one of two clones dropped"
            );
            let buffer = (device.new_buffer(clone.id, 0, 256, None))
                .unwrap_or_else(|error| panic!("{name}: the clone's number: {error}"));
            drop(buffer);
            device.release_block(clone).expect("a release");
            within("the block back at its last clone", || pool.holds(id));

            let kept = (device
                .take_block(MemoryClass::Shared, 2 * MemoryClass::Shared.block_len()))
            .expect("a long block");
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
            drop(kept);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: a handle dropped after the teardown"
            );
        });
    }

    /// The variable that makes [`teardown_child`] a consumer of the shape it names.
    const TEARDOWN_CHILD: &str = "M2V_TEARDOWN_CHILD";

    /// The child of `every_device_ends_its_teardown_before_the_process_exits`, run in a process of
    /// its own: a consumer that makes a device, drops every handle it holds, and returns from
    /// `main`, which exits the process. In the shape `listener`, a shared event's listener holds a
    /// handle of the device, and the host value that runs it is set before the consumer's drops:
    /// where the listener's drop is the last, the reaper tears the device down, and the consumer
    /// waits for that ([`Instance::wait_until_devices_torn_down`]) before it drops the instance.
    /// In the shape `kept`, a committed command buffer keeps a buffer of the device, and the
    /// consumer calls nothing: what the command buffer keeps holds no handle of the device, so the
    /// consumer's drop is the last and tears the device down in that drop. It reports whether the
    /// wait answered false or any gauge was still above zero as it returned. Without its variable,
    /// it does nothing.
    #[test]
    fn teardown_child() {
        let Ok(shape) = std::env::var(TEARDOWN_CHILD) else {
            return;
        };
        let instance = crate::tests::validation::bare(&[]);
        let (_, physical) = (devices_of_the_cfgs_kind(&instance).into_iter().next())
            .expect("a device of this cfg's kind");
        let device = Device::new(&physical, DeviceOptions::default()).expect("a device");
        let counters = device.counters();
        match shape.as_str() {
            "listener" => {
                let event = shared_event(&device);
                let held = device.clone();
                event
                    .notify_listener(1, move |_| drop(held))
                    .expect("a listener");
                event.set_signaled_value(1);
            }
            "kept" => {
                let mut arena = Arena::new(&device);
                let a = arena.buffer();
                let command_buffer = (queue(&device).command_buffer()).expect("a command buffer");
                fill(&command_buffer, &a, 1);
                command_buffer.commit().expect("a commit");
            }
            _ => panic!("{shape}: no such shape"),
        }
        drop((device, physical));
        let torn = shape != "listener" || instance.wait_until_devices_torn_down(PATIENCE);
        drop(instance);
        let live = !torn || counters.gauges() != Gauges::default();
        println!("M2V teardown child: live at return {live}");
    }

    /// In processes of their own, eight at a time, a consumer makes a device, drops every handle
    /// it holds and returns from `main` ([`teardown_child`], each shape): each exits 0, its wait,
    /// where it waits, answering true, and with every gauge at zero as it returned. `M2V_TEARDOWN_RUNS` runs each shape that many times (16 by
    /// default).
    #[test]
    fn every_device_ends_its_teardown_before_the_process_exits() {
        let runs: usize = std::env::var("M2V_TEARDOWN_RUNS")
            .ok()
            .and_then(|runs| runs.parse().ok())
            .unwrap_or(16);
        let executable = std::env::current_exe().expect("the test executable");
        let mut failed = Vec::new();
        for shape in ["listener", "kept"] {
            let (mut clean, mut live, mut died) = (0, 0, Vec::new());
            let mut left = runs;
            while left > 0 {
                let children: Vec<_> = (0..left.min(8))
                    .map(|_| {
                        std::process::Command::new(&executable)
                            .args([
                                "--exact",
                                "tests::command::on_device::teardown_child",
                                "--nocapture",
                                "--test-threads=1",
                            ])
                            .env(TEARDOWN_CHILD, shape)
                            .env_remove("VK_INSTANCE_LAYERS")
                            .stdout(std::process::Stdio::piped())
                            .stderr(std::process::Stdio::piped())
                            .spawn()
                            .expect("a child")
                    })
                    .collect();
                left -= children.len();
                for child in children {
                    let output = child.wait_with_output().expect("the child's output");
                    let text = format!(
                        "{}{}",
                        String::from_utf8_lossy(&output.stdout),
                        String::from_utf8_lossy(&output.stderr)
                    );
                    if !output.status.success() {
                        println!("M2V teardown {shape}: {:?}\n{text}", output.status);
                        died.push(format!("{:?}", output.status));
                    } else if text.contains("live at return false") {
                        clean += 1;
                    } else if text.contains("live at return true") {
                        live += 1;
                    } else {
                        println!("M2V teardown {shape}: no report\n{text}");
                        died.push("no report".to_string());
                    }
                }
            }
            println!(
                "M2V teardown {shape}: {clean} clean, {live} live at return, {} died of {runs}: \
                 {died:?}",
                died.len()
            );
            if clean != runs {
                failed.push(shape);
            }
        }
        assert!(failed.is_empty(), "shapes with a run not clean: {failed:?}");
    }

    /// A command buffer with nothing for the GPU takes no submission. Committed behind busy work
    /// on its queue and before more, it completes between them, its completed handler between
    /// theirs, its GPU start and end equal and at the busy one's end; committed alone, it
    /// completes at once, its times equal and not before its commit. Metal reports both so. In
    /// both of the device's forms of GPU times.
    #[test]
    fn every_device_completes_an_empty_command_buffer_without_a_submission() {
        each_device_in_both_time_forms(|name, _, device| {
            let work = private(&device);
            let queue = queue(&device);
            let log = Log::default();
            let before = device.counters().metrics().submissions;
            let logged = |label: &'static str, command_buffer: &CommandBuffer| {
                let log = log.clone();
                command_buffer
                    .add_completed_handler(move |_| log.push(label))
                    .expect("a completed handler");
            };
            // Each fill after a barrier on the one before it, which writes the same bytes.
            let fills = |command_buffer: &CommandBuffer| {
                let (target, offset) = work.device_range();
                let size = work.length();
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                let dependency = vk::DependencyInfo::default().memory_barriers(&barrier);
                command_buffer
                    .record_for_test(&[&work], |device, command| {
                        for word in 0..64 {
                            if word > 0 {
                                // SAFETY: recording, outside any render pass.
                                unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
                            }
                            // SAFETY: the command buffer is recording; the range is the
                            // buffer's, in whole words.
                            unsafe { device.cmd_fill_buffer(command, target, offset, size, word) };
                        }
                    })
                    .expect("fills");
            };
            let first = queue.command_buffer().expect("a command buffer");
            fills(&first);
            logged("first", &first);
            let empty = queue.command_buffer().expect("a command buffer");
            logged("empty", &empty);
            let last = queue.command_buffer().expect("a command buffer");
            fills(&last);
            logged("last", &last);
            for command_buffer in [&first, &empty, &last] {
                command_buffer.commit().expect("a commit");
            }
            for command_buffer in [&first, &empty, &last] {
                finished(name, command_buffer);
            }
            assert_eq!(log.lines(), ["first", "empty", "last"], "{name}");
            let submissions = device.counters().metrics().submissions - before;
            assert_eq!(submissions, 2, "{name}: the empty one took no submission");
            let (start, end) = (empty.gpu_start_time(), empty.gpu_end_time());
            assert_eq!(start, end, "{name}: equal times");
            assert!(
                start > 0 && start >= first.gpu_end_time(),
                "{name}: {start}"
            );
            // Scheduled in order: its kernel start is no earlier than the first's kernel end, and
            // the last's no earlier than its own.
            for (before, after) in [(&first, &empty), (&empty, &last)] {
                let (end, start) = (before.kernel_end_time(), after.kernel_start_time());
                assert!(start >= end, "{name}: kernel start {start} before {end}");
            }
            assert_eq!(empty.status(), CommandBufferStatus::Completed, "{name}");
            let alone = queue.command_buffer().expect("a command buffer");
            alone.commit().expect("a commit");
            finished(name, &alone);
            let (start, end) = (alone.gpu_start_time(), alone.gpu_end_time());
            assert_eq!(start, end, "{name}: equal times alone");
            let kernel_end = alone.kernel_end_time();
            assert!(
                start >= kernel_end,
                "{name}: alone {start} before {kernel_end}"
            );
            println!("{name}: an empty command buffer completed in order with no submission");
            drop((first, empty, last, alone, work, queue, device));
        });
    }

    /// `Gauges::threads` holds the device's six threads (its reaper, cache, block-maker,
    /// submit, completion and host threads) as `Device::new` returns, with no wait: each thread
    /// holds its slot before its start returns.
    #[test]
    fn every_device_counts_its_six_threads_as_it_is_made() {
        each_device(|name, _, device| {
            let threads = device.counters().gauges().threads;
            let held = threads.iter().filter(|&&id| id != 0).count();
            assert_eq!(held, 6, "{name}: {threads:?}");
        });
    }

    /// A stream of command buffers with nothing for the GPU leaves nothing behind: 10,000
    /// committed, none waited for until the last, take no submission, the live command buffers
    /// never pass the queue's 64, and every gauge is back where it was once they retire. Each
    /// one's completed handler runs, in commit order, seeing it completed with its GPU start and
    /// end equal and nonzero.
    #[test]
    fn every_device_keeps_its_gauges_flat_under_ten_thousand_empty_commits() {
        each_device(|name, _, device| {
            let queue = queue(&device);
            let counters = device.counters();
            // The block-maker thread has made its ready blocks: the gauges hold still. The idle clock
            // is held from here: a standby started for a handler that ran on ends a second after it,
            // and a device quiet for that second gives the ready blocks back.
            crate::tests::blit::on_device::settled(&device);
            let clock = stocked(device.core()).clock;
            let (gauges, submissions) = (counters.gauges(), counters.metrics().submissions);
            // Handlers run so far, and those that ran out of commit order or saw a command buffer
            // not completed or with other times.
            let (ran, wrong) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            let mut last = None;
            for at in 0..10_000 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let (ran, wrong) = (Arc::clone(&ran), Arc::clone(&wrong));
                command_buffer
                    .add_completed_handler(move |done| {
                        let (start, end) = (done.gpu_start_time(), done.gpu_end_time());
                        let right = ran.fetch_add(1, Ordering::SeqCst) == at
                            && done.status() == CommandBufferStatus::Completed
                            && start == end
                            && start > 0;
                        if !right {
                            wrong.fetch_add(1, Ordering::SeqCst);
                        }
                    })
                    .expect("a completed handler");
                command_buffer.commit().expect("a commit");
                let live = counters.gauges().command_buffers;
                assert!(
                    live <= gauges.command_buffers + 64,
                    "{name}: {live} live at {at}"
                );
                last = Some(command_buffer);
            }
            finished(name, &last.take().expect("the last"));
            // As many threads, the completion side's maybe others: a loaded host may run one of these
            // handlers for long enough that a standby leads in its thread's place.
            let now = || {
                let mut now = counters.gauges();
                let held = |ids: &[u64]| ids.iter().filter(|&&id| id != 0).count();
                if held(&now.threads) == held(&gauges.threads) {
                    now.threads = gauges.threads;
                }
                now
            };
            let deadline = Instant::now() + PATIENCE;
            while now() != gauges && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(now(), gauges, "{name}: the gauges once retired");
            assert_eq!(
                counters.metrics().submissions,
                submissions,
                "{name}: a submission"
            );
            assert_eq!(
                (ran.load(Ordering::SeqCst), wrong.load(Ordering::SeqCst)),
                (10_000, 0),
                "{name}: handlers run, and those out of order, not completed or with other times"
            );
            drop(clock);
            drop((queue, device));
        });
    }

    /// The command buffers of a group share submit infos where no event signal separates them,
    /// and record what they record alone. A mix of a fill whose segment's end barrier reaches
    /// commands, a Shared fill whose end barrier reaches the host, an event's signal (which ends
    /// its group) and a wait for it, and between them a command buffer with nothing for the GPU
    /// (no timestamps, no info) records the same barriers, passes and bytes copied and leaves the
    /// same words committed behind three busy submissions, held in groups, as committed one at a
    /// time. The groups pass two submit infos for the mix's four command buffers with commands:
    /// one for the fills up to the signal, which ends the group, and one for the waiter, in the
    /// next. One at a time passes one each. The busy work is held by the host until the submit thread has staged
    /// the whole mix: a completion seen sooner would send the held group with what it had staged
    /// by then, which splits it where the completion happened to arrive.
    #[test]
    fn every_device_shares_submit_infos_within_a_group_and_records_what_it_records_alone() {
        each_device(|name, _, device| {
            let queue = queue(&device);
            let mut arena = Arena::new(&device);
            let (a, b) = (arena.buffer(), arena.buffer());
            // An `MTLEvent`: its waiter is scheduled once staged, where a shared event's stays
            // `Committed` until the value is reached, which the busy work holds back here.
            let event = device.new_event().expect("an event");
            let counters = device.counters();
            // The mix, each command buffer handed to `commit` as it is made: the fills write
            // `base + 1..=3` into `a` and `value` into every byte of `b`.
            let mix = |base: u32, value: u8, signal: u64, commit: &dyn Fn(&CommandBuffer)| {
                let first = queue.command_buffer().expect("a command buffer");
                fill(&first, &a, base + 1);
                commit(&first);
                let shared = queue.command_buffer().expect("a command buffer");
                let mut encoder = shared.blit_command_encoder().expect("an encoder");
                encoder.fill_buffer(&b, 0..256, value).expect("a fill");
                encoder.end_encoding();
                commit(&shared);
                let signals = queue.command_buffer().expect("a command buffer");
                fill(&signals, &a, base + 2);
                signals
                    .encode_signal_event(&event, signal)
                    .expect("a signal");
                commit(&signals);
                // After the signal, which sent the group: one committed while a group is held
                // would send it at once and end the group there.
                let empty = queue.command_buffer().expect("a command buffer");
                commit(&empty);
                let waits = queue.command_buffer().expect("a command buffer");
                waits.encode_wait_for_event(&event, signal).expect("a wait");
                fill(&waits, &a, base + 3);
                commit(&waits);
                vec![first, shared, signals, empty, waits]
            };
            let deterministic = || {
                let m = counters.metrics();
                (m.barriers, m.passes, m.bytes_copied)
            };
            let infos = || counters.metrics().submit_infos;
            let bytes = |buffer: &Buffer| {
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive and 256 bytes long, and no command writes it now.
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), 256) }.to_vec()
            };

            // Behind three busy submissions the host holds: the mix is held in groups, counted
            // before any of the busy work can complete.
            let signal = 1;
            let mut kept = Vec::new();
            let mut counted = None;
            let mark = infos();
            behind_busy(name, &device, &queue, |busy, submitted, _| {
                // The busy ones are submitted and counted, one submit info each, before the mix's
                // counts start: `behind_busy` runs the body once they are committed, which may be
                // before the submit thread counts them.
                within(name, || {
                    let m = counters.metrics();
                    m.submissions >= submitted + AHEAD && m.submit_infos >= mark + AHEAD
                });
                let (before, infos_before) = (deterministic(), infos());
                let grouped = mix(10, 0x5a, signal, &|command_buffer| {
                    command_buffer.commit().expect("a commit")
                });
                // The held group goes once the completion thread has seen a busy one complete,
                // which then sends what the submit thread had staged of the mix so far: the split
                // turns on when the completion arrives. So the busy work is opened once every one
                // of the mix is staged (no longer `Committed`): a commit returns before the submit
                // thread stages it, and one it stages after a completion goes with fewer than three
                // in flight.
                for command_buffer in &grouped {
                    within(name, || {
                        command_buffer.status() != CommandBufferStatus::Committed
                    });
                }
                busy.open();
                for command_buffer in busy.running().iter().chain(&grouped) {
                    finished(name, command_buffer);
                    assert_eq!(command_buffer.error(), None, "{name}");
                }
                counted = Some((before, (deterministic(), infos() - infos_before)));
                kept.extend(grouped);
            });
            let (before, in_groups) = counted.expect("the mix counted behind running work");
            let grouped_words = (word(&a), bytes(&b));

            // One at a time, each complete before the next is made.
            let (before_alone, infos_alone) = (deterministic(), infos());
            let alone = mix(10, 0x5a, signal + 1, &|command_buffer| {
                command_buffer.commit().expect("a commit");
                finished(name, command_buffer);
            });
            let one_at_a_time = (deterministic(), infos() - infos_alone);
            let delta = |(after, _): ((u64, u64, u64), u64), (b, p, c): (u64, u64, u64)| {
                (after.0 - b, after.1 - p, after.2 - c)
            };
            assert_eq!(
                delta(in_groups, before),
                delta(one_at_a_time, before_alone),
                "{name}: barriers, passes and bytes copied, in groups and one at a time"
            );
            assert_eq!(
                grouped_words,
                (word(&a), bytes(&b)),
                "{name}: the words, in groups and one at a time"
            );
            assert_eq!((word(&a), bytes(&b)), (13, vec![0x5a; 256]), "{name}");
            assert_eq!(
                in_groups.1, 2,
                "{name}: submit infos for four command buffers with commands, in groups"
            );
            assert_eq!(
                one_at_a_time.1, 4,
                "{name}: one submit info each, one at a time"
            );
            println!(
                "{name}: the mix passed {} submit infos in groups",
                in_groups.1
            );
            drop((kept, alone, a, b, arena, event, queue, device));
        });
    }

    /// A group that goes member by member signals each member's own progress value: the short
    /// member A ahead of the long member L retires at a value of its own, above the busy work's
    /// last and below L's, which is the group's last, so A's completion can be seen at its own end
    /// and not at L's. The values are the ones the submit thread gave the members
    /// ([`Work::assigned`](crate::submit::Work::assigned)), read with no clock: a host thread
    /// that watched the progress semaphore for A's value before L's end missed it on llvmpipe
    /// under a loaded CPU, and the specification bounds a signal's visibility only from below. A
    /// GPU wait on a host-set event cannot hold L open instead: "Events signaled by the host must
    /// be signaled before the command buffer waits on those events" (6.6, events). Each device
    /// prints when A's handler began against L's GPU end.
    #[test]
    fn every_device_signals_each_member_of_a_group_sent_apart() {
        use std::sync::atomic::AtomicU64;
        // L's GPU run aimed at: a span in `Metrics::gpu_end_to_handler`'s bucket 13.
        const TARGET: u64 = 10_000_000;
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let small = arena.buffer();
            let big = private(&device);
            // L's copies, from eight copies' run on this device.
            let queue = queue(&device);
            let copies = halves_for(name, &queue, &big, TARGET);
            let core = device.core();
            let a = queue.command_buffer().expect("a command buffer");
            fill(&a, &small, 1);
            let handled = Arc::new(AtomicU64::new(0));
            let stamp = Arc::clone(&handled);
            (a.add_completed_handler(move |_| stamp.store(host_time(), Ordering::SeqCst)))
                .expect("a handler");
            let l = halves(&queue, &big, copies);
            let (mut held_at, mut sent, mut before) = (0, 0, 0);
            behind_busy(name, &device, &queue, |busy, submitted, _| {
                for command_buffer in [&a, &l] {
                    command_buffer.commit().expect("a commit");
                }
                for command_buffer in [&a, &l] {
                    within(name, || {
                        command_buffer.status() != CommandBufferStatus::Committed
                    });
                }
                let count = || device.counters().metrics().submissions - submitted;
                assert_eq!(count(), AHEAD, "{name}: A and L held in one group");
                held_at = core.work.progress();
                before = core.work.assigned().len();
                // A long run seen before the group goes: it goes member by member.
                l.queue().ran(1_000_000_000);
                busy.open();
                finished(name, &a);
                finished(name, &l);
                sent = count() - AHEAD;
            });
            let last = core.work.progress();
            let given = core.work.assigned().split_off(before);
            let (a_end, l_end) = (a.gpu_end_time(), l.gpu_end_time());
            let after = |at: u64| at as i64 - a_end as i64;
            println!(
                "{name}: from A's GPU end, L's GPU end at {} ns, A's handler at {} ns; the busy \
                 work's last value {held_at}, the group's {last}; given, place and value: {given:?}",
                after(l_end),
                after(handled.load(Ordering::SeqCst)),
            );
            assert_eq!(sent, 2, "{name}: A and L, a submission each");
            let [(a_seq, a_value), (l_seq, l_value)] = given[..] else {
                panic!("{name}: the group's members as it went: {given:?}");
            };
            assert!(
                a_seq < l_seq,
                "{name}: A, then L, in the commit order: {given:?}"
            );
            assert!(
                held_at < a_value && a_value < l_value && l_value == last,
                "{name}: A retires at {a_value}, L at {l_value}: want the busy work's {held_at} \
                 < A's < L's = the group's {last}"
            );
            drop((a, l, queue, small, big, arena, device));
        });
    }

    /// A command buffer of `copies` copies of `big`'s first half to its second, each after a
    /// barrier on the copy before it, so its GPU run grows with `copies`.
    fn halves(queue: &CommandQueue, big: &Buffer, copies: u64) -> CommandBuffer {
        let half = big.length() / 2;
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let (target, offset) = big.device_range();
        command_buffer
            .record_for_test(&[big], |device, command| {
                let region = [vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(offset + half)
                    .size(half)];
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                let dependency = vk::DependencyInfo::default().memory_barriers(&barrier);
                for copy in 0..copies {
                    if copy > 0 {
                        // SAFETY: recording, outside any render pass.
                        unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
                    }
                    // SAFETY: recording; the two halves are the buffer's and apart.
                    unsafe { device.cmd_copy_buffer(command, target, target, &region) };
                }
            })
            .expect("the copies");
        command_buffer
    }

    /// The copies of [`halves`] of `big` that run about `target` ns on `queue`'s device, from
    /// eight copies' run there, the second of two.
    fn halves_for(name: &str, queue: &CommandQueue, big: &Buffer, target: u64) -> u64 {
        const SIZING: u64 = 8;
        let mut run = 1;
        for _ in 0..2 {
            let eight = halves(queue, big, SIZING);
            eight.commit().expect("a commit");
            finished(name, &eight);
            run = (eight.gpu_end_time() - eight.gpu_start_time()).max(1);
        }
        let copies = (target * SIZING).div_ceil(run).clamp(1, 4096);
        println!(
            "{name}: {SIZING} copies of {} bytes ran {run} ns: {copies} copies",
            big.length() / 2
        );
        copies
    }

    /// A member of a group sent member by member that completes before the group's last leaves
    /// its queue's expected run and retirement count as they stood (`QueueInner::ran`): its run
    /// feeds them as the last retires, where one signal for the group fed them, so what the
    /// submit thread joins and parts meanwhile reads what it read then. A's handler, after A's
    /// retirement, sees them as they stood; L's, after the last's, sees the count two higher and
    /// the run A's handler saw fed A's GPU run and then L's (`queue::next_run`), each the span of
    /// its own timestamps: values the runtime recorded, so the check holds however long the runs
    /// took on a loaded device.
    #[test]
    fn every_device_feeds_an_early_members_run_to_its_queue_as_the_last_retires() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (first, second) = (arena.buffer(), arena.buffer());
            let queue = queue(&device);
            let a = queue.command_buffer().expect("a command buffer");
            fill(&a, &first, 1);
            let l = queue.command_buffer().expect("a command buffer");
            fill(&l, &second, 2);
            let seen = Arc::new(Mutex::new(Vec::new()));
            for command_buffer in [&a, &l] {
                let (seen, inner) = (Arc::clone(&seen), Arc::clone(command_buffer.queue()));
                (command_buffer.add_completed_handler(move |_| {
                    lock(&seen).push((inner.retired(), inner.expected_run()));
                }))
                .expect("a handler");
            }
            behind_busy(name, &device, &queue, |busy, submitted, _| {
                for command_buffer in [&a, &l] {
                    command_buffer.commit().expect("a commit");
                }
                for command_buffer in [&a, &l] {
                    within(name, || {
                        command_buffer.status() != CommandBufferStatus::Committed
                    });
                }
                let count = || device.counters().metrics().submissions - submitted;
                assert_eq!(count(), AHEAD, "{name}: A and L held in one group");
                // A long run seen before the group goes: it goes member by member.
                l.queue().ran(1_000_000_000);
                busy.open();
                finished(name, &a);
                finished(name, &l);
                assert_eq!(count() - AHEAD, 2, "{name}: A and L, a submission each");
            });
            let seen = lock(&seen).clone();
            let &[(a_retired, Some(a_run)), (l_retired, Some(l_run))] = seen.as_slice() else {
                panic!("{name}: A's and L's handlers, each with an expected run: {seen:?}");
            };
            println!(
                "{name}: at A's handler {a_retired} retired and a run of {a_run} ns expected, at \
                 L's {l_retired} and {l_run} ns"
            );
            assert_eq!(
                l_retired,
                a_retired + 2,
                "{name}: A's run fed its queue as L retired"
            );
            // After A's handler the queue took A's run, then L's, each its timestamps' own span
            // (`QueueInner::ran`): from the run A's handler saw, exactly the run L's sees,
            // whatever the GPU times came to.
            let fed = |run: u64, command_buffer: &CommandBuffer| {
                let span =
                    (command_buffer.gpu_end_time()).saturating_sub(command_buffer.gpu_start_time());
                super::next_run(Some(run), span)
            };
            assert_eq!(
                l_run,
                fed(fed(a_run, &a), &l),
                "{name}: A's run, then L's, fed after A's handler"
            );
            drop((a, l, queue));
            drop((first, second, arena, device));
        });
    }

    /// A member of a group sent member by member that completes before the group's last has its
    /// writes to Shared memory settled as it retires at its own progress value, before its status
    /// reads completed and its handlers run (`crate::coherence`): A fills one Shared buffer, then L
    /// fills another. Where the device holds a coherence state, L's submission waits on the GPU
    /// ([`Latch`]) until the test has seen A complete, and the invalidates since the group was held
    /// are A's one, over A's buffer's atoms, at A's handler and at A's status, and A's and L's two,
    /// over both buffers' atoms, at L's handler; each handler reads its own fill. Where the device
    /// holds none, it makes no flush or invalidate, and nothing holds L (lavapipe retires A with
    /// it). Each device runs it as it reads its types and, under `m2v_gpu`, through the refused
    /// device's view ([`cached_types_incoherent`]), which builds the state, as the floor's choice
    /// over the view decides ([`each_device_under_the_view`]): a device whose one host-visible,
    /// host-cached buffer type also holds the parameter ring is refused under the view, and that
    /// refusal is printed.
    #[test]
    fn every_device_settles_an_early_members_shared_writes_at_its_own_completion() {
        each_device(early_member_settles);
        if cfg!(m2v_gpu) {
            each_device_under_the_view(|name, instance, device, _| {
                early_member_settles(name, instance, device)
            });
        }
    }

    /// [`every_device_settles_an_early_members_shared_writes_at_its_own_completion`] on `device`.
    fn early_member_settles(name: &str, _: &Instance, device: Device) {
        let atom = (device.core().coherence.as_ref()).map(|coherence| coherence.atom);
        let counters = device.counters();
        let mut arena = Arena::new(&device);
        let (first, second) = (arena.buffer(), arena.buffer());
        // The first fill of each, so the group's meet no first use.
        let warm = queue(&device);
        let once = warm.command_buffer().expect("a command buffer");
        fill(&once, &first, 0);
        fill(&once, &second, 0);
        once.commit().expect("a commit");
        finished(name, &once);
        // From `before` to `after`: the flushes, their bytes, the invalidates, their bytes, and
        // the calls that failed.
        let calls = |before: &Metrics, after: &Metrics| {
            [
                after.shared_flushes - before.shared_flushes,
                after.shared_flushed_bytes - before.shared_flushed_bytes,
                after.shared_invalidates - before.shared_invalidates,
                after.shared_invalidated_bytes - before.shared_invalidated_bytes,
                after.shared_coherence_failures - before.shared_coherence_failures,
            ]
        };
        let queue = queue(&device);
        let a = queue.command_buffer().expect("a command buffer");
        fill(&a, &first, 0x5a5a_5a5a);
        let l = queue.command_buffer().expect("a command buffer");
        fill(&l, &second, 0xa5a5_a5a5);
        // At each handler, on the completion thread: the metrics and its buffer's first word.
        let seen = Arc::new(Mutex::new(Vec::new()));
        for (command_buffer, buffer) in [(&a, &first), (&l, &second)] {
            let (seen, buffer, counters) = (Arc::clone(&seen), buffer.clone(), counters.clone());
            (command_buffer.add_completed_handler(move |_| {
                let metrics = counters.metrics();
                lock(&seen).push((metrics, word(&buffer)));
            }))
            .expect("a handler");
        }
        let (mut held, mut at_status) = (Metrics::default(), Metrics::default());
        behind_busy(name, &device, &queue, |busy, submitted, _| {
            for command_buffer in [&a, &l] {
                command_buffer.commit().expect("a commit");
            }
            for command_buffer in [&a, &l] {
                within(name, || {
                    command_buffer.status() != CommandBufferStatus::Committed
                });
            }
            let count = || counters.metrics().submissions - submitted;
            assert_eq!(count(), AHEAD, "{name}: A and L held in one group");
            // A long run seen before the group goes: it goes member by member.
            l.queue().ran(1_000_000_000);
            held = counters.metrics();
            let latch = (atom.is_some()).then(|| Latch::on_the_next(&device, HoldAt::Last));
            busy.open();
            finished(name, &a);
            at_status = counters.metrics();
            if latch.is_some() {
                assert_eq!(
                    (lock(&seen).len(), l.status()),
                    (1, CommandBufferStatus::Scheduled),
                    "{name}: A's handler ran, and L waits on the GPU"
                );
            }
            drop(latch);
            finished(name, &l);
            assert_eq!(count() - AHEAD, 2, "{name}: A and L, a submission each");
        });
        let seen = lock(&seen).clone();
        let &[(at_a, a_word), (at_l, l_word)] = seen.as_slice() else {
            panic!("{name}: A's and L's handlers: {seen:?}");
        };
        let (a_calls, status_calls, l_calls) = (
            calls(&held, &at_a),
            calls(&held, &at_status),
            calls(&held, &at_l),
        );
        println!(
            "{name}: atom {atom:?}; flushes, flushed bytes, invalidates, invalidated bytes and \
             failures since the group was held: at A's handler {a_calls:?}, at A's status \
             {status_calls:?}, at L's handler {l_calls:?}"
        );
        assert_eq!(
            (a_word, l_word),
            (0x5a5a_5a5a, 0xa5a5_a5a5),
            "{name}: each handler reads its own fill"
        );
        if atom.is_none() {
            for (at, calls) in [
                ("A's handler", a_calls),
                ("A's status", status_calls),
                ("L's handler", l_calls),
            ] {
                assert_eq!(calls, [0; 5], "{name}: no coherence state, no call at {at}");
            }
        } else {
            // A block starts at a multiple of 64 KiB and the atom is a power of two of at most
            // 256, so each 256-byte buffer of the arena is whole atoms of its own.
            let one = first.length();
            assert_eq!(
                a_calls[2..],
                [1, one, 0],
                "{name}: at A's handler, A's writes invalidated as A retired, ahead of L's"
            );
            assert_eq!(
                status_calls[2..],
                [1, one, 0],
                "{name}: at A's status, A's writes invalidated"
            );
            assert_eq!(
                l_calls[2..],
                [2, 2 * one, 0],
                "{name}: at L's handler, A's writes and L's invalidated"
            );
        }
        drop((a, l, queue));
        drop((first, second, once, warm, arena, device));
    }

    /// A completion that cannot leave room pokes no submit pass (`Work::completed`): while a
    /// queue holds X behind a group sent member by member, S, A and L, and one more submission,
    /// Y, the members ahead of the group's last complete without poking the submit thread, and
    /// the last's completion, which leaves room, pokes it once. A second gate ([`Busy::new`]),
    /// submitted on the device's one `VkQueue` after the busy work and ahead of the group, which
    /// goes only once the busy work is seen complete, keeps the group and Y from running until
    /// X's hold has been asserted, so no completion past the busy work's comes before it, however
    /// fast the device or however loaded the host. The hold is staged where the completion thread
    /// sees the whole busy work complete behind the gate. Where it does not, the gate opens and the
    /// hold and the poke are skipped, said with the completion side's state: lavapipe's timestamp
    /// read of a busy command buffer, in the round that retires it, does not return while its queue
    /// waits on the gate's semaphore, so under `m2v_cpu_icd` nothing waits for the stage. S's and
    /// L's copies are sized to about 10 ms each, A is a fill.
    #[test]
    fn every_device_pokes_the_submit_thread_for_a_completion_that_leaves_room() {
        use std::sync::atomic::AtomicU64;
        // S's and L's GPU run aimed at.
        const RUN: u64 = 10_000_000;
        // How long the completion thread is given to see the busy work complete behind the gate.
        const SEEN: Duration = match cfg!(m2v_cpu_icd) {
            true => Duration::ZERO,
            false => PATIENCE,
        };
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (first, second, third) = (arena.buffer(), arena.buffer(), arena.buffer());
            let (one, two) = (private(&device), private(&device));
            let sizing = queue(&device);
            let copies = halves_for(name, &sizing, &one, RUN);
            let core = device.core();
            let queue = queue(&device);
            let s = halves(&queue, &one, copies);
            let a = queue.command_buffer().expect("a command buffer");
            fill(&a, &first, 1);
            let l = halves(&queue, &two, copies);
            let at_last = Arc::new(AtomicU64::new(0));
            let (stamp, inner) = (Arc::clone(&at_last), Arc::clone(core));
            (l.add_completed_handler(move |_| {
                stamp.store(inner.work.pokes.load(Ordering::SeqCst), Ordering::SeqCst);
            }))
            .expect("a handler");
            let y = queue.command_buffer().expect("a command buffer");
            fill(&y, &second, 2);
            let x = queue.command_buffer().expect("a command buffer");
            fill(&x, &third, 3);
            let (mut before, mut seen, mut staged) = (0, (0, 0), false);
            behind_busy(name, &device, &queue, |busy, submitted, _| {
                for command_buffer in [&s, &a, &l] {
                    command_buffer.commit().expect("a commit");
                }
                for command_buffer in [&s, &a, &l] {
                    within(name, || {
                        command_buffer.status() != CommandBufferStatus::Committed
                    });
                }
                let count = || device.counters().metrics().submissions - submitted;
                assert_eq!(count(), AHEAD, "{name}: S, A and L held in one group");
                let busy_last = core.work.progress();
                // A long run seen before the group goes: it goes member by member.
                l.queue().ran(1_000_000_000);
                // Submitted while the group is held, so ahead of it. Its batch's fence follows the
                // busy work, so it is made just before the busy work opens: dropped by a failed
                // check, it never waits for a fence the busy work's closed gate holds.
                let gate = Busy::new(&device);
                busy.open();
                let deadline = Instant::now() + SEEN;
                while core.done.completed() < busy_last && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(1));
                }
                staged = core.done.completed() >= busy_last;
                if !staged {
                    skipped(
                        name,
                        format_args!(
                            "the hold not staged: the busy work's last value {busy_last} not seen \
                             complete behind the gate in {SEEN:?}; {}",
                            core.done.stall(core)
                        ),
                    );
                    gate.open();
                }
                within(name, || count() == AHEAD + 3);
                y.commit().expect("a commit");
                within(name, || count() == AHEAD + 4);
                x.commit().expect("a commit");
                within(name, || x.status() != CommandBufferStatus::Committed);
                before = core.work.pokes.load(Ordering::SeqCst);
                // A round raises what the completion thread has seen before it pokes: behind the
                // gate it sees no further than the busy work, so S's round, and every round after
                // it, pokes after `before` was read.
                seen = (core.done.completed(), busy_last);
                if staged {
                    assert!(
                        seen.0 <= busy_last,
                        "{name}: seen complete at {} past the busy work's {busy_last} behind the \
                         gate",
                        seen.0
                    );
                    assert_eq!(count(), AHEAD + 4, "{name}: X held behind the group and Y");
                    gate.open();
                }
                for command_buffer in [&s, &a, &l, &y, &x] {
                    finished(name, command_buffer);
                }
            });
            if staged {
                let poked = at_last.load(Ordering::SeqCst) - before;
                println!(
                    "{name}: X held with {} seen complete behind the gate, the busy work's last \
                     {}; {poked} pokes of the submit thread from X's hold to L's handler",
                    seen.0, seen.1
                );
                assert_eq!(
                    poked, 1,
                    "{name}: the group's last completion alone poked it"
                );
            }
            drop((s, a, l, y, x, queue));
            drop((first, second, third, one, two, sizing, arena, device));
        });
    }

    /// Nor does a round that fires a listener and saw nothing complete (`Work::completed`): while a
    /// queue holds X behind its busy work, a listener for a value its event has already runs at
    /// once without poking the submit thread. Whether held work goes depends on the signals staged
    /// and on the host's value, which wakes the thread itself.
    #[test]
    fn every_device_pokes_no_submit_pass_for_a_listener_with_no_room_left() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let target = arena.buffer();
            let held = queue(&device);
            let event = shared_event(&device);
            event.set_signaled_value(1);
            // The queue's expected run, known before the gate holds its work, so three
            // submissions of it go (`behind_busy`, whose own first command buffer would wait for
            // the gate).
            let first = held.command_buffer().expect("a command buffer");
            (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            first.commit().expect("a commit");
            finished(name, &first);
            first.queue().set_run_for_test(BODY_RUN);
            let core = device.core();
            let mut busy = Busy::new(&device);
            for _ in 0..IN_FLIGHT {
                busy.commit(name, &held);
            }
            let x = held.command_buffer().expect("a command buffer");
            fill(&x, &target, 1);
            x.commit().expect("a commit");
            within(name, || x.status() != CommandBufferStatus::Committed);
            let sent = || device.counters().metrics().submissions;
            let ahead = sent();
            let pokes = || core.work.pokes.load(Ordering::SeqCst);
            let poked = pokes();
            let (heard, hears) = mpsc::channel();
            (event.notify_listener(1, move |value| {
                let _ = heard.send(value);
            }))
            .expect("a listener");
            let value =
                (hears.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: the listener"));
            assert_eq!(value, 1, "{name}: the event's value");
            assert_eq!(pokes() - poked, 0, "{name}: the listener's round");
            assert_eq!(sent(), ahead, "{name}: X held");
            busy.open();
            finished(name, &x);
            println!("{name}: a listener's round poked no submit pass, X held");
            drop((first, x, busy, event, held, target, arena, device));
        });
    }

    /// A commit wakes the submit thread where it sleeps, and makes no call for one that is awake
    /// (`Work::wake`): it takes the command buffer all the same.
    #[test]
    fn every_device_wakes_the_submit_thread_for_a_commit_only_where_it_sleeps() {
        each_device(|name, _, device| {
            let queue = queue(&device);
            let work = &device.core().work;
            let commit = || {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                (command_buffer.record_for_test(&[], |_, _| {})).expect("its commands");
                let before = work.wakes.load(Ordering::SeqCst);
                command_buffer.commit().expect("a commit");
                (command_buffer, work.wakes.load(Ordering::SeqCst) - before)
            };
            work.pause();
            let resume = Resume(work);
            let (first, asleep) = commit();
            drop(resume);
            finished(name, &first);
            let (parker, go) = park_submits(&device);
            let (second, awake) = commit();
            drop(go);
            for command_buffer in [&parker, &second] {
                finished(name, command_buffer);
            }
            assert_eq!(
                (asleep, awake),
                (1, 0),
                "{name}: the wakes of a commit that meets the thread asleep, and awake"
            );
            drop((first, parker, second, queue, device));
        });
    }

    /// Commits that come at every moment of the submit thread's way to sleep are each taken: a wake
    /// spared for a thread about to sleep would leave its command buffer for good.
    #[test]
    fn every_device_takes_each_commit_made_as_the_submit_thread_goes_to_sleep() {
        const TURNS: u32 = 2_000;
        each_device(|name, _, device| {
            thread::scope(|threads| {
                for nth in 0..2 {
                    let queue = queue(&device);
                    threads.spawn(move || {
                        for turn in 0..TURNS {
                            let command_buffer = queue.command_buffer().expect("a command buffer");
                            command_buffer.commit().expect("a commit");
                            // No sleep between them, which the thread's own would be over by.
                            let began = Instant::now();
                            while command_buffer.status() != CommandBufferStatus::Completed
                                && began.elapsed() < Duration::from_millis(1)
                            {
                                thread::yield_now();
                            }
                            finished(name, &command_buffer);
                            for _ in 0..(turn * (nth + 1)) % 509 {
                                std::hint::spin_loop();
                            }
                        }
                    });
                }
            });
            println!("{name}: {TURNS} commits on each of two threads, each taken");
            drop(device);
        });
    }

    /// Start both waits before the commit. Wait for each thread with a deadline before joining.
    fn both_waits(
        name: &str,
        cb: &CommandBuffer,
    ) -> (thread::JoinHandle<()>, thread::JoinHandle<()>) {
        let (s, c) = (cb.clone(), cb.clone());
        let scheduled = thread::spawn(move || s.wait_until_scheduled().expect("scheduled"));
        let completed = thread::spawn(move || c.wait_until_completed().expect("completed"));
        within(name, || cb.wait_counts().0 == 2);
        (scheduled, completed)
    }

    /// Neither wait needs a notification at enqueue or commit. Each needs one once its own
    /// handlers have returned. Hold each handler until its sender drops, even on a panic.
    #[test]
    fn every_device_wakes_a_wait_begun_before_the_commit() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let written = arena.buffer();
            let queue = queue(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &written, 7);
            let (schedule, first) = mpsc::channel::<()>();
            let (finish, last) = mpsc::channel::<()>();
            command_buffer
                .add_scheduled_handler(move |_| {
                    let _ = first.recv();
                })
                .expect("a scheduled handler");
            command_buffer
                .add_completed_handler(move |_| {
                    let _ = last.recv();
                })
                .expect("a completed handler");

            let (scheduled, completed) = both_waits(name, &command_buffer);
            command_buffer.enqueue().expect("an enqueue");
            command_buffer.commit().expect("a commit");
            within(name, || {
                command_buffer.status() == CommandBufferStatus::Scheduled
            });
            let scheduling = command_buffer.wait_counts();
            drop(schedule);
            within(name, || {
                scheduled.is_finished() && command_buffer.status() == CommandBufferStatus::Completed
            });
            scheduled.join().expect("the scheduled wait");
            let completing = command_buffer.wait_counts();
            drop(finish);
            within(name, || completed.is_finished());
            completed.join().expect("the completion wait");
            let done = command_buffer.wait_counts();
            assert_eq!(
                (scheduling, completing, done),
                ((2, 0), (1, 1), (0, 2)),
                "{name}: (threads waiting, notifications) at each handler and after both"
            );
            assert_eq!(word(&written), 7, "{name}: the write done");
            drop((command_buffer, queue));
            drop((written, arena, device));
        });
    }
}

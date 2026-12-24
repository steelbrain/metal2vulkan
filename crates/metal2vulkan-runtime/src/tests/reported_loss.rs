//! A loss the consumer reports (`Device::report_loss`) on a device whose driver still runs, under
//! a device cfg on every device of the cfg's kind: the runtime's waits on what the driver was
//! given end as the driver answers them, never at the loss alone, so nothing that work uses goes
//! back while the driver still runs it. The completion thread's idle wait at the loss, whose first
//! call fails (the tests' stand-in, `Stands::fail_waits`), is made again, and a command buffer in
//! flight ends only once the driver is done with it; a host wait for an upload in flight, a
//! texture's `get_bytes`, returns only once its copy is done; and the hand-overs of memory another
//! API shares that a submission in flight carries, its acquire and its release, keep that memory
//! and their recorder until then, as do those of a submission whose own calls lose the device.
//! The submit thread's own wait, ahead of the second try of a submission that failed for want of
//! memory, holds nothing back, and ends at the loss.
//! A call that records an upload the loss drops answers the loss, never the bytes no copy wrote;
//! one whose upload a stop drops, that the device stopped; and a command buffer committed on the
//! lost device beside a quiesce ends as every other does.
//! (A block over several dma-bufs whose bind waits in the driver is `dma_bufs`'s.)
//!
//! The GPU work stays pending while the test looks: a [`Busy`] gate submitted ahead of it holds
//! every later command of the device's one `VkQueue` until the test opens it.

use crate::device::lock;
use crate::tests::command::on_device::{
    each_device, fill, finished, shared_event, within, Arena, Busy, PATIENCE,
};
use crate::tests::failed_records::exported;
use crate::tests::labels::Label;
use crate::tests::skips::skipped;
use crate::{
    Buffer, ClearColor, CommandBuffer, CommandBufferError, CommandBufferStatus, CommandQueue,
    Device, DeviceLoss, Error, IndexClass, Limit, LoadAction, PixelFormat, Region,
    RenderPassDescriptor, StorageMode, StoreAction, TextureDescriptor, TextureType, TextureUsage,
};
use ash::vk;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

/// How long a test watches for a call that is not to return, or a command buffer that is not to
/// end, yet.
const QUIET: Duration = Duration::from_millis(500);

/// The loss the consumer reports: its own present's.
fn loss() -> DeviceLoss {
    DeviceLoss {
        call: "vkQueuePresentKHR",
        result: vk::Result::ERROR_DEVICE_LOST,
        fault: None,
    }
}

fn done(command_buffer: &CommandBuffer) -> bool {
    matches!(
        command_buffer.status(),
        CommandBufferStatus::Completed | CommandBufferStatus::Error
    )
}

/// A fill held on the GPU behind the gate, then the consumer's report of a loss, with the
/// completion thread's idle wait made to fail once: the call is made, and fails, yet the fill does
/// not end while the gate holds it, as what it used would go back while the driver still runs it.
/// Once the gate opens it ends DeviceLost in flight. Where it ends first, the gate stays shut and
/// a handle of the device is kept (the gate's), so the driver never runs the fill over what went
/// back and no teardown waits for it, as the test fails.
#[test]
fn a_failed_idle_wait_after_a_reported_loss_is_made_again() {
    each_device(Label::ReportedLossIdleWait, |name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = device.new_command_queue(4).expect("a queue");
        let busy = Busy::new(&device);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, &target, 1);
        let before = device.counters().metrics().submissions;
        command_buffer.commit().expect("a commit");
        within(name, || device.counters().metrics().submissions > before);
        let core = device.core();
        core.stands.fail_waits.store(1, Relaxed);
        device.report_loss(loss());
        within("the idle wait's failed call", || {
            core.stands.fail_waits.load(Relaxed) == 0
        });
        std::thread::sleep(QUIET);
        if done(&command_buffer) {
            std::mem::forget(busy);
            panic!("{name}: the fill ended at the reported loss while the gate holds it");
        }
        busy.open();
        finished(name, &command_buffer);
        assert_eq!(
            command_buffer.error(),
            Some(CommandBufferError::DeviceLost { in_flight: true }),
            "{name}"
        );
        println!("reported loss: {name}: the idle wait made again; the fill ended past the gate");
        drop((command_buffer, busy, queue, target, arena, device));
    });
}

/// A Shared texture's `get_bytes`, its copy submitted behind the gate, then the consumer's report
/// of a loss: the read does not return while the gate holds its copy, as its staging span would
/// go back with the copy still to write it. Once the gate opens it returns, the bytes read or the
/// loss answered, which is printed.
#[test]
fn a_wait_for_an_upload_after_a_reported_loss_waits_for_the_upload() {
    each_device(Label::ReportedLossUploadWait, |name, _, device| {
        let side = 64;
        let len = u64::from(side) * u64::from(side) * 4;
        (device.grant_indices(IndexClass::Texture, 4096, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, side, side);
        d.storage_mode = StorageMode::Shared;
        let texture =
            (device.new_texture(&d, Some(4096))).unwrap_or_else(|error| panic!("{name}: {error}"));
        // What the device and the texture's making left pending goes and completes, so the
        // next submission is the read's.
        let core = device.core();
        let value = core.work.flush();
        (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let counters = device.counters();
        let submitted = counters.metrics().submissions;
        let busy = Busy::new(&device);
        let (send, receive) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            let mut bytes = vec![0; len as usize];
            let region = Region {
                origin: [0; 3],
                size: [side, side, 1],
            };
            let _ =
                send.send(texture.get_bytes(&mut bytes, u64::from(side * 4), len, region, 0, 0));
        });
        within("the read's submission", || {
            counters.metrics().submissions > submitted
        });
        device.report_loss(loss());
        let early = receive.recv_timeout(QUIET);
        assert!(
            early.is_err(),
            "{name}: the read returned at the reported loss while the gate holds its copy: \
             {early:?}"
        );
        busy.open();
        let answer =
            (receive.recv_timeout(PATIENCE)).expect("the read returns once the gate opens");
        reader.join().expect("the reader");
        println!("reported loss: {name}: the read waited for its copy, then answered {answer:?}");
        drop((busy, device));
    });
}

/// A submission that fails once for want of memory behind a fill the gate holds on the GPU, and the
/// consumer's report of a loss while the submit thread waits for that fill before its second try:
/// the thread goes on, and ends its work at the loss, while the gate still holds the fill. Nothing
/// else could end that wait on a driver that tells no waiter of a loss. Once the gate opens each
/// command buffer ends.
#[test]
fn a_retry_s_wait_for_the_work_before_it_ends_at_a_reported_loss() {
    each_device(Label::ReportedLossRetryWait, |name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = device.new_command_queue(4).expect("a queue");
        let mut busy = Busy::new(&device);
        let ahead = busy.commit(name, &queue);
        let core = device.core();
        let before = device.counters().metrics().submit_retries;
        core.stands.fail_submits.store(1, Relaxed);
        let retried = queue.command_buffer().expect("a command buffer");
        fill(&retried, &target, 1);
        retried.commit().expect("a commit");
        within("the submission's second try", || {
            device.counters().metrics().submit_retries > before
        });
        device.report_loss(loss());
        within("the submit thread to end its work at the loss", || {
            core.work.lock().submits_no_more()
        });
        assert!(!done(&ahead), "{name}: the gate holds the fill ahead");
        busy.open();
        for command_buffer in [&ahead, &retried] {
            finished(name, command_buffer);
        }
        assert!(
            matches!(retried.error(), Some(CommandBufferError::DeviceLost { .. })),
            "{name}: {:?}",
            retried.error()
        );
        drop((ahead, retried, busy, queue, target, arena, device));
    });
}

/// A command buffer of `queue` that fills `buffer`, by a blit, so its submission hands over the
/// memory another API shares under it.
fn filled(name: &str, queue: &CommandQueue, buffer: &Buffer) -> CommandBuffer {
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
    (encoder.fill_buffer(buffer, 0..buffer.length(), 0x3c))
        .unwrap_or_else(|error| panic!("{name}: a fill: {error}"));
    encoder.end_encoding();
    command_buffer
}

/// A buffer over the whole of an exported block, made and ready, its handles dropped, so the
/// buffer alone holds it, or None where the device exports none; with what the runtime had
/// pending gone and complete, so every recorder taken is back.
fn shared_with_another_api(name: &str, device: &Device) -> Option<Buffer> {
    const LEN: u64 = 1 << 16;
    let handle = exported(name, device)?;
    let (block, _export) = (device.new_exported_block(handle, LEN))
        .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
    (block.wait_until_ready())
        .unwrap_or_else(|error| panic!("{name}: {handle:?}: the making: {error}"));
    let buffer = (device.new_buffer(block.id, 0, LEN, None))
        .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
    let recorders = &device.core().recorders;
    within("every recorder to come back", || {
        recorders.taken() == recorders.resets()
    });
    Some(buffer)
}

/// The acquires and the releases of memory another API shares, as counted.
fn hand_overs(device: &Device) -> [u64; 2] {
    let metrics = device.counters().metrics();
    [metrics.external_acquires, metrics.external_releases]
}

/// A fill of an exported block in flight behind the gate, its acquire and its release pending
/// around it, then the consumer's report of a loss, the last handle of the block dropped, and the
/// completion thread in its idle wait: while the gate holds them, the fill does not end, no
/// recorder of theirs goes back to have its command pool reset under the command buffers pending in
/// it, and the export lives. A second fill of the block, on a queue of its own (one's command
/// buffers end in their order), held at an event's value that never comes, is handed over by
/// nothing: the submit thread ends it, and it retires before the idle wait, its
/// own recorder with it, where the completion thread takes it before it learns of the loss, or
/// after that wait. Once the gate opens, the fill ends DeviceLost in flight and the held one not in
/// flight, every recorder comes back, the hand-overs' one among them, and the export goes.
#[test]
fn a_reported_loss_keeps_what_pending_hand_overs_use_until_they_are_done() {
    pending_hand_overs_at_a_loss(Label::ReportedLossHandOver, false);
}

/// The same where the held fill retires before the completion thread learns of the loss, the order
/// a completion thread that wakes late at a report leaves to chance.
#[test]
fn a_held_command_buffer_ended_ahead_of_the_idle_wait_leaves_pending_hand_overs_whole() {
    pending_hand_overs_at_a_loss(Label::ReportedLossHeldFirst, true);
}

/// Where `held_first`, the submit thread learns of the loss, and the held fill retires, before the
/// report reaches the completion thread.
fn pending_hand_overs_at_a_loss(label: Label, held_first: bool) {
    each_device(label, |name, _, device| {
        let Some(buffer) = shared_with_another_api(name, &device) else {
            return;
        };
        let core = device.core();
        let queues = [(); 2].map(|()| device.new_command_queue(4).expect("a queue"));
        let event = shared_event(&device);
        let busy = Busy::new(&device);
        let before = hand_overs(&device);
        let submissions = device.counters().metrics().submissions;
        let in_flight = filled(name, &queues[0], &buffer);
        in_flight.commit().expect("a commit");
        within("the fill's submission", || {
            device.counters().metrics().submissions > submissions
        });
        let held = queues[1].command_buffer().expect("a command buffer");
        (held.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
        let mut encoder = held.blit_command_encoder().expect("an encoder");
        (encoder.fill_buffer(&buffer, 0..buffer.length(), 0x5a))
            .unwrap_or_else(|error| panic!("{name}: a fill: {error}"));
        encoder.end_encoding();
        held.commit().expect("a commit");
        drop(buffer);
        let handed = || {
            let now = hand_overs(&device);
            [now[0] - before[0], now[1] - before[1]]
        };
        assert_eq!(handed(), [1, 1], "{name}: the fill's acquire and release");
        let resets = core.recorders.resets();
        if held_first {
            core.work.lose(loss());
            // Once it returns, what the held fill used went back.
            finished(name, &held);
        }
        core.stands.fail_waits.store(1, Relaxed);
        device.report_loss(loss());
        within("the idle wait's failed call", || {
            core.stands.fail_waits.load(Relaxed) == 0
        });
        std::thread::sleep(QUIET);
        // The held fill's recorder, of command buffers never submitted, comes back with it.
        let held_ended = done(&held);
        if held_ended {
            finished(name, &held);
        }
        let kept = (
            done(&in_flight),
            core.recorders.resets() - resets,
            device.counters().gauges().exports,
        );
        if kept != (false, u64::from(held_ended), 1) || (held_first && !held_ended) {
            std::mem::forget(busy);
            panic!(
                "{name}: at the reported loss, while the gate holds the hand-overs, the held fill \
                 ended {held_ended}: (the fill in flight ended, recorders back, exports) {kept:?}"
            );
        }
        busy.open();
        finished(name, &in_flight);
        finished(name, &held);
        for (command_buffer, in_flight) in [(&in_flight, true), (&held, false)] {
            assert_eq!(
                command_buffer.error(),
                Some(CommandBufferError::DeviceLost { in_flight }),
                "{name}"
            );
        }
        within("every recorder to come back", || {
            core.recorders.taken() == core.recorders.resets()
        });
        assert_eq!(handed(), [1, 1], "{name}: nothing handed over since");
        let counters = device.counters();
        drop((in_flight, held));
        within("the export to go", || counters.gauges().exports == 0);
        println!(
            "reported loss: {name}: two hand-overs pending kept their block and recorder, the held \
             fill ended ahead of the idle wait: {held_ended}"
        );
        drop((busy, event, queues, device));
    });
}

/// A fill of an exported block whose submission's calls all fail out of memory
/// (`Stands::fail_submits`), which loses the device: its acquire and its release, recorded and never
/// submitted, give back their recorder and what they hold, and the export goes.
#[test]
fn a_submission_that_loses_the_device_gives_back_its_hand_overs() {
    each_device(Label::ReportedLossHandOverSubmission, |name, _, device| {
        let Some(buffer) = shared_with_another_api(name, &device) else {
            return;
        };
        let core = device.core();
        let queue = device.new_command_queue(4).expect("a queue");
        let before = hand_overs(&device);
        let command_buffer = filled(name, &queue, &buffer);
        drop(buffer);
        // The first call, the retry's and the one of the runtime's work alone.
        core.stands.fail_submits.store(3, Relaxed);
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert!(
            matches!(
                command_buffer.error(),
                Some(CommandBufferError::DeviceLost { .. })
            ),
            "{name}: {:?}",
            command_buffer.error()
        );
        let lost = device.loss().map(|loss| (loss.call, loss.result));
        assert_eq!(
            lost,
            Some(("vkQueueSubmit2", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)),
            "{name}: the loss"
        );
        let now = hand_overs(&device);
        assert_eq!(
            [now[0] - before[0], now[1] - before[1]],
            [1, 1],
            "{name}: the fill's acquire and release, recorded"
        );
        within("every recorder to come back", || {
            core.recorders.taken() == core.recorders.resets()
        });
        let counters = device.counters();
        drop(command_buffer);
        within("the export to go", || counters.gauges().exports == 0);
        println!("reported loss: {name}: two hand-overs never submitted gave back what they held");
        drop((queue, device));
    });
}

/// The contents of a multisample texture cleared and waited for, exported before the loss and
/// after it: the second export's copies are recorded into an upload the submit thread drops, so it
/// answers the loss, and `into` keeps its bytes.
#[test]
fn an_export_after_a_reported_loss_answers_the_loss() {
    each_device(Label::ReportedLossExport, |name, _, device| {
        let side = 16;
        let mut d = TextureDescriptor::new(
            TextureType::Type2DMultisample,
            PixelFormat::RGBA8Unorm,
            side,
            side,
        );
        (d.storage_mode, d.sample_count) = (StorageMode::Private, 4);
        d.usage = TextureUsage::RENDER_TARGET;
        let texture =
            (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut pass = RenderPassDescriptor::default();
        let color = &mut pass.color_attachments[0];
        color.texture = Some(texture.clone());
        color.load_action = LoadAction::Clear;
        color.clear_color = ClearColor::new(1.0, 0.0, 1.0, 0.0);
        color.store_action = StoreAction::Store;
        (command_buffer.render_command_encoder(&pass))
            .unwrap_or_else(|error| panic!("{name}: a pass: {error}"))
            .end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}: the clear");
        let info = match texture.contents_info() {
            Ok(info) => info.unwrap_or_else(|| panic!("{name}: nothing to save")),
            Err(Error::Limit(Limit::TextureContentsSamples { .. })) => {
                skipped(name, "no contents of 4 samples");
                return;
            }
            Err(error) => panic!("{name}: {error}"),
        };
        let mut into = vec![0xa5; info.largest_piece as usize];
        let len = (texture.export_contents(0, &mut into))
            .unwrap_or_else(|error| panic!("{name}: before the loss: {error}"));
        assert!(
            (into[..len as usize].chunks(4)).all(|texel| texel == [0xff, 0, 0xff, 0]),
            "{name}: the clear's texels"
        );
        device.report_loss(loss());
        into.fill(0xa5);
        let answer = texture.export_contents(0, &mut into);
        assert!(
            matches!(
                answer,
                Err(Error::Vulkan {
                    result: vk::Result::ERROR_DEVICE_LOST,
                    ..
                })
            ),
            "{name}: after the loss: {answer:?}"
        );
        assert!(into.iter().all(|&byte| byte == 0xa5), "{name}: no byte");
        println!("reported loss: {name}: an export after it answers {answer:?}");
        drop((command_buffer, texture, queue, device));
    });
}

/// An upload the submit thread drops as the device stops, and the wait for it: the wait answers
/// that the device stopped, not that the upload's copies ran.
#[test]
fn a_wait_for_an_upload_a_stop_dropped_answers_the_stop() {
    each_device(Label::ReportedStopUploadWait, |name, _, device| {
        let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
        let texture =
            (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let whole = Region {
            origin: [0; 3],
            size: [4, 4, 1],
        };
        (texture.replace_region(whole, 0, 0, (&[0x5a_u8; 64][..]).into(), 16, 0))
            .unwrap_or_else(|error| panic!("{name}: a host write: {error}"));
        let core = device.core();
        assert!(core.work.pending().0 > 0, "{name}: an upload owed");
        assert!(device.quiesce(PATIENCE), "{name}: the GPU is idle");
        assert_eq!(core.work.pending().0, 0, "{name}: the stop dropped it");
        let answer = core.done.wait(core, core.work.flush());
        assert!(matches!(answer, Err(Error::Quiesced)), "{name}: {answer:?}");
        println!("reported loss: {name}: an upload a stop dropped: {answer:?}");
        drop((texture, device));
    });
}

/// A command buffer committed on a lost device, its commit held just after it let the work lock go
/// while a quiesce on another thread runs to its end: it ends all the same.
#[test]
fn a_commit_on_a_lost_device_beside_a_quiesce_ends() {
    each_device(
        Label::ReportedLossCommitBesideAQuiesce,
        |name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            device.report_loss(loss());
            let work = &device.core().work;
            let (at, reached) = mpsc::channel();
            let (go, held) = mpsc::channel::<()>();
            let held = Mutex::new(held);
            *lock(&work.commit_let_go) = Some(Arc::new(move || {
                let _ = at.send(());
                // Let go by the test, or as it unwinds.
                let _ = lock(&held).recv();
            }));
            std::thread::scope(|threads| {
                let go = go;
                let commit = threads.spawn(|| command_buffer.commit());
                (reached.recv_timeout(PATIENCE)).expect("the commit lets the work lock go");
                assert!(device.quiesce(PATIENCE), "{name}: the GPU is idle");
                drop(go);
                (commit.join().expect("the commit"))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            });
            finished(name, &command_buffer);
            assert_eq!(
                command_buffer.error(),
                Some(CommandBufferError::DeviceLost { in_flight: false }),
                "{name}"
            );
            println!("reported loss: {name}: a commit beside a quiesce ended");
            drop((command_buffer, queue, device));
        },
    );
}

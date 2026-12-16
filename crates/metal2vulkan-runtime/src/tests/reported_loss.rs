//! A loss the consumer reports (`Device::report_loss`) on a device whose driver still runs, under
//! a device cfg on every device of the cfg's kind: the runtime's waits on what the driver was
//! given end as the driver answers them, never at the loss alone, so nothing that work uses goes
//! back while the driver still runs it. The completion thread's idle wait at the loss, whose first
//! call fails (the tests' stand-in, `Core::fail_waits`), is made again, and a command buffer in
//! flight ends only once the driver is done with it; a host wait for an upload in flight, a
//! texture's `get_bytes`, returns only once its copy is done. (A block over several dma-bufs
//! whose bind waits in the driver is `dma_bufs`'s.)
//!
//! The GPU work stays pending while the test looks: a [`Busy`] gate submitted ahead of it holds
//! every later command of the device's one `VkQueue` until the test opens it.

use crate::tests::command::on_device::{
    each_device, fill, finished, within, Arena, Busy, PATIENCE,
};
use crate::tests::labels::Label;
use crate::{
    CommandBuffer, CommandBufferError, CommandBufferStatus, DeviceLoss, IndexClass, PixelFormat,
    Region, StorageMode, TextureDescriptor, TextureType,
};
use ash::vk;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc;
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
        core.fail_waits.store(1, Relaxed);
        device.report_loss(loss());
        within("the idle wait's failed call", || {
            core.fail_waits.load(Relaxed) == 0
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

//! A wait of the runtime's whose call fails for want of memory, under a device cfg on every device
//! of the cfg's kind, through the tests' stand-ins for that failure (`Core::fail_wakes`,
//! `Core::fail_waits`): a wake of the completion thread whose `vkSignalSemaphore` fails is owed,
//! and the next wake of any kind delivers it; a host wait on what the GPU has pending whose call
//! fails is made again, so it returns only once the GPU is done: the device's idle wait, the
//! consumer's (`Device::wait_idle`), which answers false where its timeout passed first, and a
//! restoring make's wait for its batch, whose write-back of the host's bytes so never runs after
//! the make returns.
//!
//! The GPU work stays pending while the test looks: a [`Busy`] gate submitted ahead of it holds
//! every later command of the device's one `VkQueue` until the test opens it.

use crate::tests::command::on_device::{
    each_device, fill, finished, shared_event, within, Arena, Busy, PATIENCE,
};
use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
use crate::tests::labels::Label;
use crate::texture::TextureObject;
use crate::{
    CommandBuffer, CommandBufferStatus, CommandQueue, Device, IndexClass, PixelFormat,
    TextureDescriptor, TextureType, TextureUsage,
};
use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::sync::{mpsc, Arc};
use std::time::Duration;

/// How long a test watches for a call that is not to return, or a listener that is not to run,
/// yet.
const QUIET: Duration = Duration::from_millis(500);

fn queue(device: &Device) -> CommandQueue {
    device.new_command_queue(64).expect("a queue")
}

/// Commits `command_buffer` and returns once its submission is counted.
fn submitted(name: &str, device: &Device, command_buffer: &CommandBuffer) {
    let before = device.counters().metrics().submissions;
    command_buffer.commit().expect("a commit");
    within(name, || device.counters().metrics().submissions > before);
}

fn done(command_buffer: &CommandBuffer) -> bool {
    matches!(
        command_buffer.status(),
        CommandBufferStatus::Completed | CommandBufferStatus::Error
    )
}

/// With a fill in flight behind the gate, the completion thread waits on the GPU for the progress
/// semaphore. A listener posted at a value the host already set is the thread's to run, and the
/// wake that tells it fails: the listener does not run. A second fill's commit, whose own wake is
/// for more work in flight alone, which a thread waiting for the progress semaphore needs no wake
/// for, delivers the owed one: the listener runs while the gate still holds both fills.
#[test]
fn a_failed_wake_is_owed_to_the_next_wake() {
    each_device(Label::FailedWakeOwed, |name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let event = shared_event(&device);
        let queue = queue(&device);
        let busy = Busy::new(&device);
        let first = queue.command_buffer().expect("a command buffer");
        fill(&first, &target, 1);
        submitted(name, &device, &first);
        let core = device.core();
        within(name, || core.done.gpu_wait().is_some());
        event.set_signaled_value(1);
        core.fail_wakes.store(1, Relaxed);
        let (send, receive) = mpsc::channel();
        (event.notify_listener(1, move |value| {
            let _ = send.send(value);
        }))
        .expect("a listener");
        assert_eq!(
            core.fail_wakes.load(Relaxed),
            0,
            "{name}: the listener's wake was tried, and failed"
        );
        assert!(
            receive.recv_timeout(QUIET).is_err(),
            "{name}: the listener ran with its wake failed"
        );
        let second = queue.command_buffer().expect("a command buffer");
        fill(&second, &target, 2);
        submitted(name, &device, &second);
        assert_eq!(
            receive.recv_timeout(PATIENCE),
            Ok(1),
            "{name}: the second commit's wake delivered the owed one"
        );
        assert!(
            !done(&first) && !done(&second),
            "{name}: the gate still holds both fills"
        );
        busy.open();
        finished(name, &first);
        finished(name, &second);
        drop((first, second, busy, queue, event, target, arena, device));
    });
}

/// With a fill in flight behind the gate, the device's idle wait, whose first call fails, does not
/// return while the gate holds the fill, and returns once it opens.
#[test]
fn a_failed_idle_wait_is_made_again() {
    each_device(Label::FailedIdleWait, |name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = queue(&device);
        let busy = Busy::new(&device);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, &target, 1);
        submitted(name, &device, &command_buffer);
        let core = Arc::clone(device.core());
        core.fail_waits.store(1, Relaxed);
        let (send, receive) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            core.wait_idle();
            let _ = send.send(());
        });
        assert!(
            receive.recv_timeout(QUIET).is_err(),
            "{name}: the idle wait returned while the gate held the fill"
        );
        assert_eq!(
            device.core().fail_waits.load(Relaxed),
            0,
            "{name}: the idle wait's first call failed"
        );
        assert!(
            !done(&command_buffer),
            "{name}: the gate still holds the fill"
        );
        busy.open();
        (receive.recv_timeout(PATIENCE)).expect("the idle wait returns once the gate opens");
        waiter.join().expect("the waiting thread");
        finished(name, &command_buffer);
        drop((command_buffer, busy, queue, target, arena, device));
    });
}

/// With a texture's upload in flight behind the gate, [`Device::wait_idle`], whose first call of
/// the driver's wait fails, answers false at its timeout, as the upload still runs, and true once
/// the gate opened.
#[test]
fn a_failed_device_idle_wait_is_made_again() {
    each_device(Label::FailedDeviceIdleWait, |name, _, device| {
        let first = IndexClass::Texture.range().start;
        (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
        let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 16, 16);
        let busy = Busy::new(&device);
        // Its zeroing and its move home are the upload.
        let texture =
            (device.new_texture(&d, Some(first))).unwrap_or_else(|error| panic!("{name}: {error}"));
        let core = device.core();
        core.fail_waits.store(1, Relaxed);
        let before = device.counters().metrics().submissions;
        let idle = device.wait_idle(QUIET);
        assert_eq!(
            core.fail_waits.load(Relaxed),
            0,
            "{name}: the wait's first call failed"
        );
        assert_eq!(
            device.counters().metrics().submissions - before,
            1,
            "{name}: the upload went, behind the gate"
        );
        assert!(
            matches!(idle, Ok(false)),
            "{name}: {idle:?} while the gate held the upload"
        );
        busy.open();
        let idle = device.wait_idle(PATIENCE);
        assert!(matches!(idle, Ok(true)), "{name}: {idle:?} past the gate");
        drop((texture, busy, device));
    });
}

/// A texture made in place over host memory's import, on a device that makes one so (an
/// integrated or CPU device whose external image query offers its linear image for host memory's
/// handle): its restore, the save of the bytes under its image, its move home and their
/// write-back, goes in a batch of the runtime's own behind the gate, and the make's wait for that
/// batch fails at its first call. The make does not return while the gate holds the batch, so no
/// write-back runs after it returns; once the gate opens it returns the texture in place, counted
/// as one restoring make with its pair of copies, and the pages hold the host's bytes. A make in
/// place first, before the gate, shows the device makes one; elsewhere the test is not run.
#[test]
fn a_failed_restore_wait_is_made_again() {
    each_device(Label::FailedRestoreWait, |name, _, device| {
        let Some(alignment) = (device.core().imports.host.as_ref()).map(|(_, at)| *at) else {
            println!("failed restore wait: {name}: imports no host memory; not run");
            return;
        };
        let (width, height) = (16, 4);
        let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let pitch = (u64::from(width) * 4).next_multiple_of(answer);
        let len = (pitch * u64::from(height)).next_multiple_of(alignment);
        let (pointer, mapping) = host_memory(len, alignment);
        let (release, released) = releasing();
        // SAFETY: the memory is the test's, allocated until it frees it after the import's
        // release.
        let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
            .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
        let buffer = (device.new_buffer(import.id, 0, len, None)).expect("a buffer");
        let first = IndexClass::Texture.range().start;
        (device.grant_indices(IndexClass::Texture, first, 2)).expect("a grant");
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, width, height);
        d.usage = TextureUsage::SHADER_READ;
        match buffer.new_texture_in_place(&d, Some(first), 0, pitch) {
            Ok(texture) => drop(texture),
            Err(error) => {
                println!("failed restore wait: {name}: no texture in place ({error}); not run");
                drop((buffer, import));
                wait_until(&device, "the release", || released.load(SeqCst));
                free(mapping);
                return;
            }
        }
        let busy = Busy::new(&device);
        let counters = device.counters();
        let before = counters.metrics();
        let core = Arc::clone(device.core());
        core.fail_waits.store(1, Relaxed);
        let (send, receive) = mpsc::channel();
        let maker = {
            let buffer = buffer.clone();
            std::thread::spawn(move || {
                let _ = send.send(buffer.new_texture_in_place(&d, Some(first + 1), 0, pitch));
            })
        };
        let early = (receive.recv_timeout(QUIET)).map(|made| made.err());
        assert!(
            early.is_err(),
            "{name}: the make returned while the gate held its restore: {early:?}"
        );
        assert_eq!(
            core.fail_waits.load(Relaxed),
            0,
            "{name}: the restore wait's first call failed"
        );
        busy.open();
        let texture = (receive.recv_timeout(PATIENCE))
            .expect("the make returns once the gate opens")
            .unwrap_or_else(|error| panic!("{name}: the make: {error}"));
        maker.join().expect("the making thread");
        let after = counters.metrics();
        assert!(texture.copied_over().is_none(), "{name}: in place");
        assert_eq!(
            (
                after.restoring_makes - before.restoring_makes,
                after.over_copies_host_memory_restore - before.over_copies_host_memory_restore,
            ),
            (1, 2),
            "{name}: one restoring make, its save and write-back counted"
        );
        for at in 0..len as usize {
            // SAFETY: `at` is inside the imported memory, which the test still maps.
            let byte = unsafe { pointer.add(at).read_volatile() };
            assert_eq!(byte, (at * 7) as u8, "{name}: byte {at} after the restore");
        }
        drop((texture, busy, buffer, import));
        wait_until(&device, "the release", || released.load(SeqCst));
        drop(device);
        free(mapping);
        println!(
            "failed restore wait: {name}: the make waited through its failed first call for the \
             gate, then returned the texture in place, the host's bytes kept"
        );
    });
}

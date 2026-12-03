//! A wait of the runtime's whose call fails for want of memory, under a device cfg on every device
//! of the cfg's kind, through the tests' stand-ins for that failure (`Core::fail_wakes`,
//! `Core::fail_waits`): a wake of the completion thread whose `vkSignalSemaphore` fails is owed,
//! and the next wake of any kind delivers it; a host wait on what the GPU has pending whose call
//! fails is made again, so it returns only once the GPU is done.
//!
//! The GPU work stays pending while the test looks: a [`Busy`] gate submitted ahead of it holds
//! every later command of the device's one `VkQueue` until the test opens it.

use crate::tests::command::on_device::{
    each_device, fill, finished, shared_event, within, Arena, Busy, PATIENCE,
};
use crate::{CommandBuffer, CommandBufferStatus, CommandQueue, Device};
use std::sync::atomic::Ordering::Relaxed;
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
    each_device("failed_wake_owed", |name, _, device| {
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
    each_device("failed_idle_wait", |name, _, device| {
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

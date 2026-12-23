//! A value of the runtime's own timelines above every one its submissions were given is a lost
//! device, never progress (`complete::judge`). Under a device cfg, on every device of the cfg's
//! kind, work the GPU has not run ends `DeviceLost`, never completed, once the device's semaphores
//! answer as a lost device's driver may: each wait with success, each counter 2^64-1. The device is
//! live and the answers are the tests' stand-in (`Core::lost_answers`); a gate ahead of the work
//! holds it on the GPU, so none of it ran.

use crate::complete::judge;
use crate::DeviceLoss;
use ash::vk;

/// The loss a value no submission was given is.
const LOST: DeviceLoss = DeviceLoss {
    call: "vkGetSemaphoreCounterValue",
    result: vk::Result::ERROR_DEVICE_LOST,
    fault: None,
};

#[test]
fn a_value_above_every_submission_s_is_a_lost_device() {
    for (submitted, read) in [(0, 0), (7, 0), (7, 6), (7, 7), (u64::MAX, u64::MAX)] {
        assert_eq!(judge(submitted, read), Ok(read), "{read} of {submitted}");
    }
    for (submitted, read) in [(0, 1), (7, 8), (0, u64::MAX), (7, u64::MAX)] {
        assert_eq!(judge(submitted, read), Err(LOST), "{read} of {submitted}");
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::LOST;
    use crate::tests::command::on_device::{
        each_device, fill, finished, shared_event, within, Arena, Busy,
    };
    use crate::tests::labels::Label;
    use crate::{CommandBufferError, CommandBufferStatus};
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    use std::sync::Arc;
    use std::time::Duration;

    /// `count` command buffers, each a submission of its own held behind a gate, each signalling
    /// a shared event where `signals`; then the semaphores answer as a lost device's, and a
    /// listener a host value reaches asks for a round, while the completion thread waits on the
    /// GPU. The device is lost, and with the
    /// gate still shut no command buffer completed and the event has none of their values. Past
    /// the gate each ends `DeviceLost` in flight, and a host wait for their progress answers the
    /// loss.
    fn ends_lost(label: Label, count: u32, signals: bool) {
        each_device(label, |name, _, device| {
            let core = device.core();
            let mut arena = Arena::new(&device);
            let (event, waker) = (shared_event(&device), shared_event(&device));
            let heard = Arc::new(AtomicU64::new(0));
            let hears = Arc::clone(&heard);
            (event.notify_listener(1, move |value| hears.store(value, SeqCst)))
                .expect("a listener");
            waker.notify_listener(1, |_| ()).expect("a listener");
            let busy = Busy::new(&device);
            let held: Vec<_> = (1..=count)
                .map(|at| {
                    let queue = device.new_command_queue(1).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    fill(&command_buffer, &arena.buffer(), at);
                    if signals {
                        (command_buffer.encode_signal_event(event.as_event(), u64::from(at)))
                            .expect("a signal");
                    }
                    command_buffer.commit().expect("a commit");
                    within("the submission", || {
                        core.done.command_buffers_in_flight() == u64::from(at)
                    });
                    command_buffer
                })
                .collect();
            let progress = core.work.progress();

            core.lost_answers.store(true, SeqCst);
            waker.set_signaled_value(1);
            let completed = || {
                (held.iter())
                    .filter(|held| held.status() == CommandBufferStatus::Completed)
                    .count()
            };
            within("the loss, or a completion", || {
                device.loss().is_some() || completed() > 0
            });
            let seen = (device.loss(), completed(), event.signaled_value());
            // A failure keeps the gate shut and a handle of the device, so no teardown waits for
            // work that already went back.
            if seen != (Some(LOST), 0, 0) || heard.load(SeqCst) != 0 {
                std::mem::forget(busy);
                panic!(
                    "{name}: with the gate shut, the loss, the command buffers completed and the \
                     event's value: {seen:?}; its listener heard {}",
                    heard.load(SeqCst)
                );
            }

            busy.open();
            for command_buffer in &held {
                finished(name, command_buffer);
                assert_eq!(
                    command_buffer.error(),
                    Some(CommandBufferError::DeviceLost { in_flight: true }),
                    "{name}"
                );
            }
            assert_eq!(event.signaled_value(), 0, "{name}: the event's value");
            assert_eq!(heard.load(SeqCst), 0, "{name}: its listener");
            assert!(
                !(event.wait_until_signaled_value(1, Duration::ZERO)).expect("a wait"),
                "{name}: a host wait for the event"
            );
            assert!(
                core.done.wait(core, progress).is_err(),
                "{name}: a host wait for the progress a lost device's semaphore reads as reached"
            );
            println!("lost progress: {name}: {count} in flight ended DeviceLost");
            drop((held, event, waker, busy, arena));
        });
    }

    /// One progress value in flight: the wait on it is the round's one call, and its command
    /// buffer's missing timestamps have the counter read.
    #[test]
    fn a_command_buffer_a_lost_device_reports_complete_ends_lost() {
        ends_lost(Label::LostProgressOne, 1, false);
    }

    /// One that signals an event too, whose count is the lost device's as well.
    #[test]
    fn an_event_s_signal_a_lost_device_reports_reached_is_not() {
        ends_lost(Label::LostProgressEvent, 1, true);
    }

    /// Two progress values in flight: the round reads the counter first.
    #[test]
    fn command_buffers_a_lost_device_reports_complete_end_lost() {
        ends_lost(Label::LostProgressTwo, 2, false);
    }
}

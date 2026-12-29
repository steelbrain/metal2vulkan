//! A value of the runtime's own timelines above every one its submissions were given is a lost
//! device, never progress (`complete::judge`). Under a device cfg, on every device of the cfg's
//! kind, work the GPU has not run ends `DeviceLost`, never completed, once the device's semaphores
//! answer as a lost device's driver may: each wait with success, each counter 2^64-1. The device is
//! live and the answers are the tests' stand-in (`Stands::lost_answers`); a gate ahead of the work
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
    use crate::{CommandBufferError, CommandBufferStatus, GpuProgress, LossMetBy};
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    use std::sync::Arc;
    use std::time::Duration;

    /// What has a round ask what the GPU reached.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum By {
        /// A listener a host value reaches, while the completion thread waits on the GPU.
        Listener,
        /// The completion thread's wait on the GPU alone, which the driver answers with success.
        Wait,
    }

    /// Whether the command buffers signal a shared event, which has a listener for the first of
    /// their values or none.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Signals {
        None,
        Heard,
        Unheard,
    }

    /// `count` command buffers, each a submission of its own held behind a gate, each signalling
    /// a shared event as `signals` says; then the semaphores answer as a lost device's, and `by` has
    /// a round ask. The device is lost, and with the gate still shut no command buffer completed,
    /// the event has none of their values and its listener has heard none. Past the gate each ends
    /// `DeviceLost` in flight, and a host wait for their progress answers the loss.
    fn ends_lost(count: u32, signals: Signals, by: By) {
        each_device(|name, _, device| {
            let core = device.core();
            let mut arena = Arena::new(&device);
            let (event, waker) = (shared_event(&device), shared_event(&device));
            let heard = Arc::new(AtomicU64::new(0));
            let hears = Arc::clone(&heard);
            if signals != Signals::Unheard {
                (event.notify_listener(1, move |value| hears.store(value, SeqCst)))
                    .expect("a listener");
            }
            waker.notify_listener(1, |_| ()).expect("a listener");
            let busy = Busy::new(&device);
            let held: Vec<_> = (1..=count)
                .map(|at| {
                    let queue = device.new_command_queue(1).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    fill(&command_buffer, &arena.buffer(), at);
                    if signals != Signals::None {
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

            // In its wait already, so the stand-in's answer is that wait's.
            within("the completion thread's wait", || {
                core.done.gpu_wait().is_some()
            });
            core.stands.lost_answers.store(true, SeqCst);
            if by == By::Listener {
                waker.set_signaled_value(1);
            }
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

            // One the round took as complete before it found the device lost among them.
            let timing = device.loss_timing().expect("the loss's timing");
            let named = timing.unfinished;

            busy.open();
            assert_eq!(
                named.iter().map(|cb| cb.progress).collect::<Vec<_>>(),
                vec![GpuProgress::NotBegun; count as usize],
                "{name}: each in flight at the loss, none begun"
            );
            assert_eq!(timing.met_by, LossMetBy::CompletionThread, "{name}");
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
            println!("lost progress: {name}: {count} in flight ended DeviceLost, met by {by:?}");
            drop((held, event, waker, busy, arena));
        });
    }

    /// One progress value in flight: the wait on it is the round's one call, and its command
    /// buffer's missing timestamps have the counter read.
    #[test]
    fn a_command_buffer_a_lost_device_reports_complete_ends_lost() {
        ends_lost(1, Signals::None, By::Listener);
    }

    /// One that signals an event too, whose count is the lost device's as well.
    #[test]
    fn an_event_s_signal_a_lost_device_reports_reached_is_not() {
        ends_lost(1, Signals::Heard, By::Listener);
    }

    /// Two progress values in flight: the round reads the counter first.
    #[test]
    fn command_buffers_a_lost_device_reports_complete_end_lost() {
        ends_lost(2, Signals::None, By::Listener);
    }

    /// The driver answers the completion thread's own wait with success and nothing else asks for
    /// a round, one value in flight: the wait's answer alone is no completion.
    #[test]
    fn a_value_a_lost_device_answers_the_wait_for_is_not_reached() {
        ends_lost(1, Signals::None, By::Wait);
    }

    /// The same with a signal of an event: its value is not raised, and its listener does not hear.
    #[test]
    fn an_event_s_signal_a_lost_device_answers_the_wait_for_is_not() {
        ends_lost(1, Signals::Heard, By::Wait);
    }

    /// The same with an event nobody listens to: the completion side follows each event with a
    /// signal submitted, heard or not, so the round reads the counter for it too.
    #[test]
    fn a_signal_nobody_hears_a_lost_device_answers_the_wait_for_is_not() {
        ends_lost(1, Signals::Unheard, By::Wait);
    }

    /// The same with two values in flight, the wait for the first.
    #[test]
    fn two_values_a_lost_device_answers_the_wait_for_are_not_reached() {
        ends_lost(2, Signals::None, By::Wait);
    }

    /// The same with two, each a signal of the event.
    #[test]
    fn two_signals_a_lost_device_answers_the_wait_for_are_not() {
        ends_lost(2, Signals::Heard, By::Wait);
    }

    /// A shared event's value a GPU signal raised, which the host has read before the completion
    /// thread took the signal in, stays at the device's loss: the consumer's report, or the
    /// semaphores' answers (`answered`). The rounds are held from before the
    /// signal until past the loss (`Done::hold_rounds`). Then a host wait for that value answers true and its listener
    /// has run with it, and neither for the signal still behind a gate.
    fn keeps_a_value_seen(answered: bool) {
        each_device(|name, _, device| {
            let core = device.core();
            let mut arena = Arena::new(&device);
            let filled = arena.buffer();
            let event = shared_event(&device);
            let heard = [(); 2].map(|()| Arc::new(AtomicU64::new(0)));
            for (value, heard) in [5, 6].into_iter().zip(&heard) {
                let hears = Arc::clone(heard);
                (event.notify_listener(value, move |value| hears.store(value, SeqCst)))
                    .expect("a listener");
            }
            let queue = device.new_command_queue(4).expect("a queue");
            let rounds = core.done.hold_rounds();
            let signals = |value: u64| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, &filled, 7);
                (command_buffer.encode_signal_event(event.as_event(), value)).expect("a signal");
                command_buffer.commit().expect("a commit");
                command_buffer
            };
            let first = signals(5);
            within("the signal", || event.signaled_value() == 5);
            let busy = Busy::new(&device);
            let second = signals(6);
            within("the submission", || {
                core.done.command_buffers_in_flight() == 2
            });
            match answered {
                true => core.stands.lost_answers.store(true, SeqCst),
                false => device.report_loss(LOST),
            }
            let at_loss = event.signaled_value();
            drop(rounds);
            within("the loss", || device.loss().is_some());
            busy.open();
            for command_buffer in [&first, &second] {
                finished(name, command_buffer);
            }
            assert_eq!(at_loss, 5, "{name}: the value at the loss, the rounds held");
            assert_eq!(event.signaled_value(), 5, "{name}: the value past the loss");
            for (value, met) in [(5, true), (6, false)] {
                let waited = event.wait_until_signaled_value(value, Duration::ZERO);
                assert_eq!(waited.expect("a wait"), met, "{name}: a wait for {value}");
            }
            within("the listener", || heard[0].load(SeqCst) == 5);
            assert_eq!(heard[1].load(SeqCst), 0, "{name}: the other listener");
            println!("lost progress: {name}: a value seen stays");
            drop((first, second, queue, event, busy, arena));
        });
    }

    #[test]
    fn a_value_the_host_saw_stays_at_a_loss_the_consumer_reports() {
        keeps_a_value_seen(false);
    }

    #[test]
    fn a_value_the_host_saw_stays_at_a_loss_the_semaphores_answer() {
        keeps_a_value_seen(true);
    }
}

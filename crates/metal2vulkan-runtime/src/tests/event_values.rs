//! An event's values, under a device cfg on every device of the cfg's kind: a signal not above
//! the highest value known is left out, whichever queue it is on; the host's value of a shared
//! event reads at once below a GPU signal still pending, and a host value above a pending GPU
//! signal stays the event's value once that signal lands; the largest value is kept, and values
//! any distance apart; many signals pending at once each wait for their own submission; a value
//! the host sees is one a host wait confirmed, a steady value asking for no Vulkan call, and the
//! completion thread sleeps on the GPU for a value still to come; a signal, or a command buffer
//! with nothing for the GPU, behind earlier work in flight wakes that thread for nothing; and a
//! shared event's listeners run off the posting thread, one at a time, in the order posted.
//!
//! The GPU signals stay pending while the test reads the values: a [`Busy`] gate submitted ahead
//! of them holds every later command of the device's one `VkQueue` until the test opens it.

use crate::device::lock;
use crate::tests::command::on_device::{
    each_device, fill, finished, physical_of, shared_event, within, Arena, Busy, PATIENCE,
};
use crate::tests::completion_threads::submitted;
use crate::{
    Buffer, CommandBuffer, CommandBufferStatus, CommandQueue, Device, DeviceOptions, Error, Event,
    Refusal, SharedEvent,
};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{mpsc, Arc};
use std::time::Duration;

fn queue(device: &Device) -> CommandQueue {
    device.new_command_queue(64).expect("a queue")
}

/// A command buffer of `queue` whose one command is a signal of `event` to `value`, submitted.
fn signal(
    name: &str,
    device: &Device,
    queue: &CommandQueue,
    event: &Event,
    value: u64,
) -> CommandBuffer {
    let command_buffer = queue.command_buffer().expect("a command buffer");
    (command_buffer.encode_signal_event(event, value)).expect("a signal");
    submitted(name, device, &command_buffer);
    command_buffer
}

/// `event`'s signals submitted and not yet seen, oldest first: each one's submission's progress
/// value and its Metal value, all as of one moment, as the submit thread may add one at any time.
fn pending_signals(event: &Event) -> Vec<(u64, u64)> {
    (lock(&event.inner().state).pending.iter())
        .copied()
        .collect()
}

/// The values of [`pending_signals`].
fn pending(event: &Event) -> Vec<u64> {
    (pending_signals(event).into_iter())
        .map(|(_, value)| value)
        .collect()
}

/// The value the GPU's signals raised `event` to, as a host wait confirmed it, no host set in it.
fn signalled(event: &Event) -> u64 {
    let state = lock(&event.inner().state);
    event.inner().reached(&state, None)
}

/// The holds for an event's value the submit thread made, of every length.
fn holds(device: &Device) -> u64 {
    device.counters().metrics().event_holds.iter().sum()
}

/// The value the GPU's signals raised the event to and the event's value, once the completion side
/// has seen every signal submitted.
fn settled(name: &str, event: &SharedEvent) -> (u64, u64) {
    within(name, || pending(event.as_event()).is_empty());
    (signalled(event.as_event()), event.signaled_value())
}

/// Metal's values reach no timeline semaphore, so they may lie any distance apart, whatever the
/// device's `maxTimelineSemaphoreValueDifference` (`VUID-VkSubmitInfo2-semaphore-03883`; Vulkan
/// lets it be as low as 2,147,483,647), which the validation layer checks of every signal: a first
/// signal of 2^40 and one of 3 · 2^40 each raise the event to their value, and the progress
/// timeline, the one semaphore of the device's submissions, moves by the submissions alone.
#[test]
fn values_far_apart_move_the_progress_timeline_by_the_submissions_alone() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let work = &device.core().work;
        for value in [1u64 << 40, 3 << 40] {
            let before = work.progress();
            let command_buffer = signal(name, &device, &queue, event.as_event(), value);
            finished(name, &command_buffer);
            assert_eq!(settled(name, &event), (value, value), "{name}: the value");
            assert!(work.progress() - before < 1 << 10, "{name}: the timeline");
        }
        drop((queue, event, device));
    });
}

/// A lower signal does not move the event's value. Metal keeps the highest value signalled: the
/// conformance case `event-highest-signal`, recorded on an Apple M3 Max under macOS 27.0.1, reads 7
/// after 7 then 4 and after 4 then 7. After a 7, a 4 on another queue is left out, and a 9 raises
/// the value.
#[test]
fn a_lower_signal_does_not_move_the_value() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        let (first, second) = (queue(&device), queue(&device));
        let mut kept = Vec::new();
        for (queue, value, after) in [(&first, 7, 7), (&second, 4, 7), (&first, 9, 9)] {
            let command_buffer = signal(name, &device, queue, event.as_event(), value);
            finished(name, &command_buffer);
            assert_eq!(
                settled(name, &event),
                (after, after),
                "{name}: after the signal of {value}"
            );
            kept.push(command_buffer);
        }
        drop((kept, first, second, event, device));
    });
}

/// A host set between two GPU signals is the floor alone, and only a GPU signal above it raises the
/// value again: after a GPU 7, a host set of 2^40 reads 2^40 with the GPU's value still 7, a GPU
/// signal of 2^40 - 1, below the host's value, is left out, and one of 2^40 + 1 raises both.
#[test]
fn a_gpu_signal_below_a_host_set_is_left_out() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let seven = signal(name, &device, &queue, event.as_event(), 7);
        finished(name, &seven);
        assert_eq!(settled(name, &event), (7, 7), "{name}");
        event.set_signaled_value(1 << 40);
        assert_eq!(settled(name, &event), (7, 1 << 40), "{name}");
        let below = signal(name, &device, &queue, event.as_event(), (1 << 40) - 1);
        finished(name, &below);
        assert_eq!(
            settled(name, &event),
            (7, 1 << 40),
            "{name}: the signal below the host's value left out"
        );
        let above = signal(name, &device, &queue, event.as_event(), (1 << 40) + 1);
        finished(name, &above);
        assert_eq!(
            settled(name, &event),
            ((1 << 40) + 1, (1 << 40) + 1),
            "{name}"
        );
        drop((seven, below, above, queue, event, device));
    });
}

/// A host wait for a value no signal names is met by the first pending signal above it, and one at
/// or below the host's value at once: with GPU signals of 7 and 9 pending behind the gate, a wait
/// for 8 is not met while the GPU is held, and a wait for it on another thread is met once the 9
/// lands; a host set of 30 then meets a wait for 25 at once, with the GPU's value still 9.
#[test]
fn a_host_wait_is_met_by_a_later_signal_or_by_the_host_value() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let busy = Busy::new(&device);
        let seven = signal(name, &device, &queue, event.as_event(), 7);
        let nine = signal(name, &device, &queue, event.as_event(), 9);
        assert_eq!(pending(event.as_event()), [7, 9], "{name}");
        let held = event.wait_until_signaled_value(8, Duration::from_millis(100));
        assert!(!held.expect("a wait"), "{name}: the GPU held");
        let waiter = {
            let event = event.clone();
            std::thread::spawn(move || event.wait_until_signaled_value(8, PATIENCE))
        };
        busy.open();
        let met = waiter.join().expect("the waiting thread");
        assert!(met.expect("a wait"), "{name}: met by the 9");
        finished(name, &seven);
        finished(name, &nine);
        assert_eq!(settled(name, &event), (9, 9), "{name}");
        event.set_signaled_value(30);
        let at_once = event.wait_until_signaled_value(25, Duration::ZERO);
        assert!(at_once.expect("a wait"), "{name}: met by the host's value");
        assert_eq!(settled(name, &event), (9, 30), "{name}");
        drop((seven, nine, busy, queue, event, device));
    });
}

/// While no round of the completion side runs (`Done::hold_rounds`), a host wait on another thread is met by the GPU's signal as it lands: one
/// begun after the signal was submitted, and one begun before its commit. With the GPU held, a
/// wait is met by the host's set, and one for a later signal ends false at a loss the consumer
/// reports. Each ends with the rounds still held.
#[test]
fn a_host_wait_is_met_while_no_round_runs() {
    each_device(|name, _, device| {
        let [submitted_first, waited_first, set, never] = [(); 4].map(|()| shared_event(&device));
        // A queue for each signal: while no round runs no submission is seen complete, and a queue
        // holds its third for room.
        let queues = [(); 4].map(|()| queue(&device));
        let [one, two, three, four] = &queues;
        let rounds = device.core().done.hold_rounds();
        let wait = |event: &SharedEvent| {
            let (event, (answers, answered)) = (event.clone(), mpsc::channel());
            std::thread::spawn(move || {
                let _ = answers.send(event.wait_until_signaled_value(1, PATIENCE));
            });
            // Asleep before what ends it comes.
            std::thread::sleep(Duration::from_millis(50));
            move |what: &str| match answered.recv_timeout(PATIENCE / 2) {
                Ok(met) => met.expect("a wait outside a handler"),
                Err(_) => panic!("{name}: {what}, no round running"),
            }
        };

        let busy = Busy::new(&device);
        let first = signal(name, &device, one, submitted_first.as_event(), 1);
        let ends = wait(&submitted_first);
        busy.open();
        assert!(ends("a signal submitted before the wait"), "{name}");

        let ends = wait(&waited_first);
        let second = signal(name, &device, two, waited_first.as_event(), 1);
        assert!(ends("a signal committed after the wait began"), "{name}");

        let held = Busy::new(&device);
        let third = signal(name, &device, three, set.as_event(), 1);
        let ends = wait(&set);
        set.set_signaled_value(1);
        assert!(ends("a host's set, the signal held"), "{name}");

        let fourth = signal(name, &device, four, never.as_event(), 1);
        let ends = wait(&never);
        device.report_loss(crate::DeviceLoss {
            call: "vkQueuePresentKHR",
            result: ash::vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
        assert!(!ends("a reported loss, the signal held"), "{name}");

        held.open();
        drop(rounds);
        for command_buffer in [&first, &second, &third, &fourth] {
            finished(name, command_buffer);
        }
        println!("{name}: four host waits ended with no round run");
        drop((first, second, third, fourth, busy, held));
        drop((submitted_first, waited_first, set, never, queues, device));
    });
}

/// Many signals pending at once each stand behind their own submission. One command buffer signals
/// k · 2^32 for k from 1 to 256, a fill after each so each signal ends a segment of its own, which
/// the submit thread stages as its queue's room allows: behind the gate the first signals are
/// pending, in order, their submissions' progress values rising, with nothing reached (how many,
/// 200 ms after the first submission, is printed), and once the GPU runs the event reads
/// 256 · 2^32.
#[test]
fn many_pending_signals_each_wait_for_their_own_submission() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let spacer = arena.buffer();
        let event = shared_event(&device);
        let queue = queue(&device);
        let busy = Busy::new(&device);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let values: Vec<u64> = (1..=256).map(|k| k << 32).collect();
        for &value in &values {
            (command_buffer.encode_signal_event(event.as_event(), value)).expect("a signal");
            fill(&command_buffer, &spacer, 0);
        }
        submitted(name, &device, &command_buffer);
        std::thread::sleep(Duration::from_millis(200));
        let held = pending_signals(event.as_event());
        println!(
            "{name}: {} of 256 signals pending behind the gate after 200 ms",
            held.len()
        );
        assert!(!held.is_empty(), "{name}: the first signals");
        let read: Vec<u64> = held.iter().map(|&(_, value)| value).collect();
        assert_eq!(read, values[..held.len()], "{name}: in order");
        assert!(
            held.is_sorted_by(|before, after| before.0 < after.0),
            "{name}: each behind a later submission: {held:?}"
        );
        assert_eq!(signalled(event.as_event()), 0, "{name}");
        busy.open();
        finished(name, &command_buffer);
        assert_eq!(settled(name, &event), (256 << 32, 256 << 32), "{name}");
        drop((command_buffer, busy, queue, event, spacer, arena, device));
    });
}

/// After a signal of 7, a lower one (4, on another queue) and an equal one (7) change nothing:
/// Metal's maximum makes them no-ops (measured), so one signal is pending, nothing is reached
/// while the GPU is held, and once it runs the event's value is 7.
#[test]
fn a_signal_not_above_what_is_known_is_dropped() {
    each_device(|name, _, device| {
        let event = device.new_event().expect("an event");
        let (first, second) = (queue(&device), queue(&device));
        let busy = Busy::new(&device);
        let signals: Vec<CommandBuffer> = [(&first, 7), (&second, 4), (&first, 7)]
            .into_iter()
            .map(|(queue, value)| signal(name, &device, queue, &event, value))
            .collect();
        assert_eq!(
            pending(&event),
            [7],
            "{name}: the lower and the equal left out"
        );
        assert_eq!(signalled(&event), 0, "{name}: nothing reached yet");
        busy.open();
        for command_buffer in &signals {
            finished(name, command_buffer);
        }
        assert_eq!(signalled(&event), 7, "{name}");
        within(name, || pending(&event).is_empty());
        drop((signals, busy, first, second, event, device));
    });
}

/// A shared event's host value takes effect at once and is never the GPU's: with a GPU
/// signal of 7 pending, a set of 5 reads 5, and lower and equal sets change nothing (measured). A
/// wait the host's value reached goes to the GPU with no hold, though the GPU signal above it is
/// pending; a wait for 6, which only the pending 7 reaches, completes after it. Once the GPU runs,
/// the value is 7.
#[test]
fn the_host_floor_takes_effect_at_once_and_is_never_the_gpu_s() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (written, met, above) = (arena.buffer(), arena.buffer(), arena.buffer());
        let event = shared_event(&device);
        let (first, second) = (queue(&device), queue(&device));
        let busy = Busy::new(&device);
        let signaller = first.command_buffer().expect("a command buffer");
        fill(&signaller, &written, 7);
        (signaller.encode_signal_event(event.as_event(), 7)).expect("a signal");
        submitted(name, &device, &signaller);
        assert_eq!(pending(event.as_event()), [7], "{name}");
        // A host set below the pending GPU signal: the value is 5 now.
        event.set_signaled_value(5);
        assert_eq!(event.signaled_value(), 5, "{name}");
        // Lower and equal sets change nothing.
        event.set_signaled_value(3);
        event.set_signaled_value(5);
        assert_eq!(event.signaled_value(), 5, "{name}");
        assert_eq!(signalled(event.as_event()), 0, "{name}: never the GPU's");
        let held = holds(&device);
        // A wait the host's value reached goes, though a GPU signal above it is pending.
        let waiter = |value: u64, buffer: &Buffer, word: u32| {
            let command_buffer = second.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(event.as_event(), value)).expect("a wait");
            fill(&command_buffer, buffer, word);
            submitted(name, &device, &command_buffer);
            command_buffer
        };
        let at_floor = waiter(5, &met, 5);
        // One above it: only the GPU's seven reaches it.
        let past_floor = waiter(6, &above, 6);
        assert_eq!(holds(&device), held, "{name}: neither wait held");
        assert_eq!(event.signaled_value(), 5, "{name}: the GPU held");
        busy.open();
        for command_buffer in [&signaller, &at_floor, &past_floor] {
            finished(name, command_buffer);
        }
        assert!(
            past_floor.gpu_end_time() >= signaller.gpu_end_time(),
            "{name}: the wait for 6 after the signal of 7"
        );
        // The GPU's seven lands above the floor.
        assert_eq!(event.signaled_value(), 7, "{name}");
        drop((signaller, at_floor, past_floor, busy, first, second));
        drop((written, met, above, arena, event, device));
    });
}

/// A host value set above a pending GPU signal reaches every wait below it at once, and stays the
/// event's value once that signal lands: with a GPU signal of 7 pending, a set of 9 reads 9, a host
/// wait for 5 is met at once, and once the GPU's seven lands the value is still 9.
#[test]
fn a_host_set_above_a_pending_signal_reaches_every_wait_below_it() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let busy = Busy::new(&device);
        let signaller = signal(name, &device, &queue, event.as_event(), 7);
        assert_eq!(pending(event.as_event()), [7], "{name}");
        event.set_signaled_value(9);
        assert_eq!(event.signaled_value(), 9, "{name}");
        assert!(
            (event.wait_until_signaled_value(5, Duration::ZERO))
                .expect("a wait outside a scheduled handler"),
            "{name}: reached at once"
        );
        busy.open();
        finished(name, &signaller);
        assert_eq!(signalled(event.as_event()), 7, "{name}: the GPU's seven");
        assert_eq!(
            event.signaled_value(),
            9,
            "{name}: the value stays at the floor"
        );
        drop((signaller, busy, queue, event, device));
    });
}

/// The largest value is kept: a signal of `u64::MAX` reaches the event, which reads it, a second
/// is left out, and a host set of it changes nothing. Metal's values are `uint64_t` (MTLEvent.h's
/// `signaledValue`), and no semaphore takes one, so no limit of the device's bears on it.
#[test]
fn the_largest_value_is_kept() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let first = signal(name, &device, &queue, event.as_event(), u64::MAX);
        finished(name, &first);
        assert_eq!(event.signaled_value(), u64::MAX, "{name}");
        let second = signal(name, &device, &queue, event.as_event(), u64::MAX);
        finished(name, &second);
        within(name, || pending(event.as_event()).is_empty());
        event.set_signaled_value(u64::MAX);
        assert_eq!(event.signaled_value(), u64::MAX, "{name}");
        assert_eq!(signalled(event.as_event()), u64::MAX, "{name}");
        drop((first, second, queue, event, device));
    });
}

/// A value the host sees that a GPU signal raised is one a host wait confirmed: the counter read
/// finds it and a wait with a timeout of 0 confirms it (`EventInner::reached`). With no signal
/// pending, a read makes no Vulkan call: 1,000 reads of a value the GPU reached make no counter
/// read and no wait. With a signal pending behind the [`Busy`] gate, the completion thread waits on
/// the GPU for its submission: over 200 ms it does not return from that wait, and a host read finds
/// it not reached. The counts are printed.
#[test]
fn a_value_the_host_sees_is_one_a_host_wait_confirmed() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let counters = device.counters();
        let first = signal(name, &device, &queue, event.as_event(), 5);
        finished(name, &first);
        assert!(
            (event.wait_until_signaled_value(5, PATIENCE)).expect("a wait outside a handler"),
            "{name}"
        );
        // A steady event: every read finds the value confirmed.
        let before = counters.event_reads();
        for _ in 0..1000 {
            assert_eq!(event.signaled_value(), 5, "{name}");
        }
        let steady = counters.event_reads();
        assert_eq!(
            (steady.reads - before.reads, steady.waits - before.waits),
            (0, 0),
            "{name}: counter reads and waits for 1,000 reads of a steady value"
        );
        // A signal pending: the completion thread waits on the GPU for its submission.
        let busy = Busy::new(&device);
        let later = 1 << 40;
        let second = signal(name, &device, &queue, event.as_event(), later);
        let held = pending_signals(event.as_event());
        let &[(progress, value)] = &held[..] else {
            panic!("{name}: one signal pending: {held:?}");
        };
        assert_eq!(value, later, "{name}");
        within(name, || device.core().done.gpu_wait() == Some(progress));
        let idle = counters.event_reads();
        std::thread::sleep(Duration::from_millis(200));
        let after = counters.event_reads();
        println!(
            "{name}: a pending signal, 200 ms: {} wake-ups of the completion thread; since the \
             device opened {after:?}",
            after.wakes - idle.wakes
        );
        assert_eq!(
            after.wakes, idle.wakes,
            "{name}: the completion thread returned from its GPU wait with nothing reached"
        );
        assert_eq!(event.signaled_value(), 5, "{name}: the GPU held");
        assert_eq!(
            counters.event_reads().reads,
            after.reads + 1,
            "{name}: a read of an event with a signal pending reads the counter"
        );
        busy.open();
        finished(name, &second);
        assert!(
            (event.wait_until_signaled_value(later, PATIENCE)).expect("a wait outside a handler"),
            "{name}"
        );
        assert_eq!(event.signaled_value(), later, "{name}");
        drop((first, second, busy, queue, event, device));
    });
}

/// The completion thread's returns from its GPU wait while `body` commits work behind a command
/// buffer in flight that the [`Busy`] gate holds, and 200 ms after it. The thread already waits for
/// the gated one, so nothing committed behind it can retire or be seen first.
fn wakes_behind(name: &str, device: &Device, queue: &CommandQueue, body: impl FnOnce()) -> u64 {
    let mut arena = Arena::new(device);
    let gated = queue.command_buffer().expect("a command buffer");
    fill(&gated, &arena.buffer(), 1);
    submitted(name, device, &gated);
    within(name, || device.core().done.gpu_wait().is_some());
    let before = device.counters().event_reads().wakes;
    body();
    std::thread::sleep(Duration::from_millis(200));
    device.counters().event_reads().wakes - before
}

/// A signal submitted behind earlier work in flight leaves the completion thread in its wait: the
/// signal completes no earlier than that work, and the thread reads the event's signals as it wakes
/// for it. The listener still runs, once, with the value, when the gate opens.
#[test]
fn a_signal_behind_work_in_flight_wakes_no_thread() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let (send, receive) = mpsc::channel();
        (event.notify_listener(5, move |value| {
            let _ = send.send(value);
        }))
        .expect("a listener");
        let busy = Busy::new(&device);
        let mut signals = None;
        let wakes = wakes_behind(name, &device, &queue, || {
            signals = Some(signal(name, &device, &queue, event.as_event(), 5));
        });
        println!(
            "{name}: a signal behind work in flight: {wakes} wake-ups of the completion thread"
        );
        assert_eq!(
            wakes, 0,
            "{name}: wake-ups for a signal that cannot have completed"
        );
        assert_eq!(event.signaled_value(), 0, "{name}: the GPU held");
        busy.open();
        assert_eq!(
            receive.recv_timeout(PATIENCE),
            Ok(5),
            "{name}: the listener"
        );
        finished(name, signals.as_ref().expect("the signal's command buffer"));
        assert_eq!(event.signaled_value(), 5, "{name}");
        drop((signals, busy, queue, event, device));
    });
}

/// A command buffer with nothing for the GPU, committed behind one of its queue's in flight,
/// leaves the completion thread in its wait: it retires with that one, behind it. One committed
/// with nothing in flight completes at once.
#[test]
fn a_command_buffer_with_nothing_for_the_gpu_behind_work_in_flight_wakes_no_thread() {
    each_device(|name, _, device| {
        let queue = queue(&device);
        let alone = queue.command_buffer().expect("a command buffer");
        alone.commit().expect("a commit");
        finished(name, &alone);
        let busy = Busy::new(&device);
        let empty = queue.command_buffer().expect("a command buffer");
        let submissions = device.counters().metrics().submissions;
        let wakes = wakes_behind(name, &device, &queue, || empty.commit().expect("a commit"));
        println!(
            "{name}: nothing for the GPU behind work in flight: {wakes} wake-ups of the completion \
             thread"
        );
        assert_eq!(
            wakes, 0,
            "{name}: wake-ups for one that retires behind work in flight"
        );
        assert_eq!(
            device.counters().metrics().submissions - submissions,
            1,
            "{name}: it takes no submission"
        );
        assert_ne!(
            empty.status(),
            CommandBufferStatus::Completed,
            "{name}: the GPU held"
        );
        busy.open();
        finished(name, &empty);
        assert_eq!(empty.error(), None, "{name}");
        drop((alone, empty, busy, queue, device));
    });
}

/// Each value a GPU signal raises is confirmed by a host wait before the host first sees it, never
/// taken from the counter read alone: for each of three signals, run in turn, once the event reads
/// the signal's value, a host wait has reported its submission's progress value reached
/// (`Done::confirmed`), and the reads made at most one wait each time, none where the completion
/// thread's own came first. The counts are printed.
#[test]
fn each_value_a_gpu_signal_raises_is_confirmed_by_a_wait_before_the_host_sees_it() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let counters = device.counters();
        let core = device.core();
        for value in [3, 9, 20] {
            let before = (counters.event_reads().waits, core.work.progress());
            let busy = Busy::new(&device);
            let command_buffer = signal(name, &device, &queue, event.as_event(), value);
            let held = pending_signals(event.as_event());
            let &[(progress, _)] = &held[..] else {
                panic!("{name}: one signal pending: {held:?}");
            };
            assert!(progress > before.1, "{name}: a submission of its own");
            assert!(core.done.confirmed() < progress, "{name}: the GPU held");
            busy.open();
            within(name, || event.signaled_value() == value);
            assert!(core.done.confirmed() >= progress, "{name}: confirmed first");
            let waits = counters.event_reads().waits - before.0;
            println!("{name}: the signal of {value}: seen after {waits} waits of the reads'");
            assert!(waits <= 1, "{name}: {waits} waits");
            finished(name, &command_buffer);
        }
        drop((queue, event, device));
    });
}

/// The notifications of a shared event's listeners run off the posting thread, one at a time and in
/// the order posted. They may take more than one thread: where a listener is kept from its thread
/// for 10 ms, as on a loaded host, a standby runs the ones after it.
#[test]
fn the_first_notification_starts_the_thread() {
    each_device(|name, _, device| {
        let event = shared_event(&device);
        event.set_signaled_value(1);
        let (send, receive) = mpsc::channel();
        let running = Arc::new(AtomicBool::new(false));
        for n in 0..8u32 {
            let (send, running) = (send.clone(), Arc::clone(&running));
            (event.notify_listener(1, move |_| {
                let beside = running.swap(true, SeqCst);
                std::thread::yield_now();
                running.store(false, SeqCst);
                let _ = send.send((n, std::thread::current().id(), beside));
            }))
            .expect("a listener");
        }
        let ran: Vec<_> = (0..8)
            .map(|_| receive.recv_timeout(PATIENCE).expect("a notification"))
            .collect();
        let order: Vec<u32> = ran.iter().map(|&(n, ..)| n).collect();
        assert_eq!(order, (0..8).collect::<Vec<_>>(), "{name}");
        let posting = std::thread::current().id();
        for (n, thread, beside) in ran {
            assert_ne!(
                thread, posting,
                "{name}: listener {n} on the posting thread"
            );
            assert!(!beside, "{name}: listener {n} beside another");
        }
        drop((event, device));
    });
}

/// The event a device opens from a shared event's handle is that event: a host's value on one and
/// a GPU signal of the other reach both, a listener of the first hears a value set on the second,
/// and the handle keeps the event once every other handle of it is gone. Another device's handle
/// is refused.
#[test]
fn an_event_opened_from_its_handle_is_that_event() {
    each_device(|name, instance, device| {
        let event = shared_event(&device);
        event.set_signaled_value(7);
        let handle = event.new_shared_event_handle();
        let opened = device
            .new_shared_event_with_handle(&handle)
            .expect("the event of the handle");
        assert_eq!(opened.signaled_value(), 7, "{name}: the value it had");

        let (heard, hears) = mpsc::channel();
        event
            .notify_listener(11, move |value| {
                let _ = heard.send(value);
            })
            .expect("a listener");
        opened.set_signaled_value(11);
        assert_eq!(event.signaled_value(), 11, "{name}: set on the opened one");
        assert_eq!(
            hears.recv_timeout(PATIENCE),
            Ok(11),
            "{name}: heard on the first"
        );

        let queue = queue(&device);
        let command_buffer = signal(name, &device, &queue, event.as_event(), 20);
        finished(name, &command_buffer);
        assert!(
            (opened.wait_until_signaled_value(20, PATIENCE)).expect("a wait"),
            "{name}: signalled on the first"
        );

        let other = Device::new(&physical_of(instance, &device), DeviceOptions::default())
            .expect("a second device");
        assert!(
            matches!(
                other.new_shared_event_with_handle(&handle),
                Err(Error::Refused(Refusal::OtherDevice))
            ),
            "{name}: another device's handle"
        );

        drop((event, opened));
        let kept = device
            .new_shared_event_with_handle(&handle)
            .expect("the event its handle kept");
        assert_eq!(kept.signaled_value(), 20, "{name}: kept by the handle");
        drop((kept, handle, command_buffer, queue, other, device));
    });
}

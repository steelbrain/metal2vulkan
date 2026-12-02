//! An event's values, under a device cfg on every device of the cfg's kind: a signal not above
//! the highest value known is left out, whichever queue it is on; the host's value of a shared
//! event reads at once below a GPU signal still pending and never signals the semaphore, and a
//! host value above a pending GPU signal stays the event's value once that signal lands; the
//! largest value is kept; a value the host sees is one a host wait confirmed, each value a GPU
//! signal raises confirmed by exactly one wait before the host first sees it, a steady value
//! asking for no wait and the completion thread waiting on the GPU, not spinning, for a value
//! still to come; and a shared event's listeners run on one thread, not the posting one, in the
//! order posted. The event's semaphore counts its signals: a signal Metal's value leaves out
//! (lower, or below the host's value) does not move it, each other moves it by one however far
//! Metal's value jumps, and many pending at once take consecutive counts.
//!
//! The GPU signals stay pending while the test reads the values: a [`Busy`] gate submitted ahead
//! of them holds every later command of the device's one `VkQueue` until the test opens it.

use crate::device::lock;
use crate::tests::command::on_device::{
    each_device, fill, finished, shared_event, within, Arena, Busy, PATIENCE,
};
use crate::{Buffer, CommandBuffer, CommandQueue, Device, Event, SharedEvent};
use std::sync::mpsc;
use std::time::Duration;

fn queue(device: &Device) -> CommandQueue {
    device.new_command_queue(64).expect("a queue")
}

/// Commits `command_buffer` and returns once its submission is counted.
fn submitted(name: &str, device: &Device, command_buffer: &CommandBuffer) {
    let before = device.counters().metrics().submissions;
    command_buffer.commit().expect("a commit");
    within(name, || device.counters().metrics().submissions > before);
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

/// The values of `event`'s signals submitted and not yet seen, lowest first.
fn pending(event: &Event) -> Vec<u64> {
    lock(&event.inner().state).pending.iter().copied().collect()
}

/// The value of `event`'s semaphore a host wait confirmed: an `MTLEvent`'s value, which no host
/// call sets.
fn counter(event: &Event) -> u64 {
    (event.inner().reached(None)).expect("the semaphore's value")
}

/// The device's `maxTimelineSemaphoreValueDifference`: how far a timeline semaphore's signal or
/// wait may lie from its value and from every signal and wait pending on it.
fn timeline_limit(device: &Device) -> u64 {
    let core = device.core();
    let mut vulkan12 = ash::vk::PhysicalDeviceVulkan12Properties::default();
    let mut properties = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut vulkan12);
    // SAFETY: the physical device is the instance's and of Vulkan 1.3, which defines the
    // structure, and both structures live through the call.
    unsafe {
        (core.instance.vk()).get_physical_device_properties2(core.physical, &mut properties);
    }
    vulkan12.max_timeline_semaphore_value_difference
}

/// The holds for an event's value the submit thread made, of every length.
fn holds(device: &Device) -> u64 {
    device.counters().metrics().event_holds.iter().sum()
}

/// The value of `event`'s semaphore as a counter read finds it, with no host wait.
fn on_semaphore(device: &Device, event: &Event) -> u64 {
    // SAFETY: the semaphore is a timeline semaphore of the device, live while `event` is.
    unsafe { (device.core().device).get_semaphore_counter_value(event.inner().semaphore) }
        .expect("the semaphore's counter")
}

/// The event's value and its semaphore's, once the completion thread has seen every signal
/// submitted.
fn settled(name: &str, device: &Device, event: &SharedEvent) -> (u64, u64) {
    within(name, || pending(event.as_event()).is_empty());
    (
        event.signaled_value(),
        on_semaphore(device, event.as_event()),
    )
}

/// The event's semaphore counts the event's signals, not Metal's values, so no signal lies further
/// from the semaphore's value than the signals pending on it, whatever the device's
/// `maxTimelineSemaphoreValueDifference` (`VUID-VkSubmitInfo2-semaphore-03883`; Vulkan lets it be
/// as low as 2,147,483,647): a first signal of 2^40 is the semaphore's 1, and one of 3 · 2^40 its
/// 2, while the event reads Metal's values.
#[test]
fn the_semaphore_counts_signals_not_values() {
    each_device("event_signals_counted", |name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        for (value, signals) in [(1u64 << 40, 1), (3 << 40, 2)] {
            let command_buffer = signal(name, &device, &queue, event.as_event(), value);
            finished(name, &command_buffer);
            assert_eq!(
                settled(name, &device, &event),
                (value, signals),
                "{name}: the event's value and its semaphore's"
            );
        }
        drop((queue, event, device));
    });
}

/// A lower signal moves neither the event's value nor its semaphore. Metal keeps the highest value
/// signalled: the conformance case `event-highest-signal`, recorded on an Apple M3 Max under macOS
/// 27.0.1, reads 7 after 7 then 4 and after 4 then 7. After a 7, a 4 on another queue is left out,
/// and a 9 is the semaphore's second signal.
#[test]
fn a_lower_signal_moves_neither_the_value_nor_the_semaphore() {
    each_device("event_lower_signal", |name, _, device| {
        let event = shared_event(&device);
        let (first, second) = (queue(&device), queue(&device));
        let mut kept = Vec::new();
        for (queue, value, after) in [
            (&first, 7, (7, 1)),
            (&second, 4, (7, 1)),
            (&first, 9, (9, 2)),
        ] {
            let command_buffer = signal(name, &device, queue, event.as_event(), value);
            finished(name, &command_buffer);
            assert_eq!(
                settled(name, &device, &event),
                after,
                "{name}: after the signal of {value}"
            );
            kept.push(command_buffer);
        }
        drop((kept, first, second, event, device));
    });
}

/// A host set between two GPU signals leaves the semaphore where it is, and the next GPU signal
/// above it moves it by one: after a GPU 7, a host set of 2^40 reads 2^40 with the semaphore at 1,
/// a GPU signal of 2^40 - 1, below the host's value, is left out, and one of 2^40 + 1 is the
/// semaphore's 2, where Metal's values would move it from 7 to 2^40 + 1.
#[test]
fn a_host_set_between_two_gpu_signals_moves_the_semaphore_by_one() {
    each_device("event_host_set_between", |name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let seven = signal(name, &device, &queue, event.as_event(), 7);
        finished(name, &seven);
        assert_eq!(settled(name, &device, &event), (7, 1), "{name}");
        event.set_signaled_value(1 << 40);
        assert_eq!(settled(name, &device, &event), (1 << 40, 1), "{name}");
        let below = signal(name, &device, &queue, event.as_event(), (1 << 40) - 1);
        finished(name, &below);
        assert_eq!(
            settled(name, &device, &event),
            (1 << 40, 1),
            "{name}: the signal below the host's value left out"
        );
        let above = signal(name, &device, &queue, event.as_event(), (1 << 40) + 1);
        finished(name, &above);
        assert_eq!(settled(name, &device, &event), ((1 << 40) + 1, 2), "{name}");
        drop((seven, below, above, queue, event, device));
    });
}

/// A host wait for a value no signal names is met by the first pending signal above it, and one at
/// or below the host's value at once: with GPU signals of 7 and 9 pending behind the gate, a wait
/// for 8 is not met while the GPU is held, and a wait for it on another thread is met once the 9
/// lands; a host set of 30 then meets a wait for 25 at once, with the semaphore still at 2.
#[test]
fn a_host_wait_is_met_by_a_later_signal_or_by_the_host_value() {
    each_device("event_host_waits", |name, _, device| {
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
        assert_eq!(settled(name, &device, &event), (9, 2), "{name}");
        event.set_signaled_value(30);
        let at_once = event.wait_until_signaled_value(25, Duration::ZERO);
        assert!(at_once.expect("a wait"), "{name}: met by the host's value");
        assert_eq!(settled(name, &device, &event), (30, 2), "{name}");
        drop((seven, nine, busy, queue, event, device));
    });
}

/// Many signals pending at once each take the next count. One command buffer signals k · 2^32 for
/// k from 1 to 256, a fill after each so each signal ends a segment of its own, which the submit
/// thread stages as its queue's room allows: behind the gate the first signals are pending, in
/// order, with the semaphore at 0 (how many, 200 ms after the first submission, is printed), and
/// once the GPU runs the semaphore reads 256 and the event 256 · 2^32.
#[test]
fn many_pending_signals_each_take_the_next_count() {
    each_device("event_many_pending", |name, _, device| {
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
        let held = pending(event.as_event());
        println!(
            "{name}: {} of 256 signals pending behind the gate after 200 ms",
            held.len()
        );
        assert!(
            !held.is_empty() && held[..] == values[..held.len()],
            "{name}: the first signals, in order: {held:?}"
        );
        assert_eq!(on_semaphore(&device, event.as_event()), 0, "{name}");
        busy.open();
        finished(name, &command_buffer);
        assert_eq!(settled(name, &device, &event), (256 << 32, 256), "{name}");
        drop((command_buffer, busy, queue, event, spacer, arena, device));
    });
}

/// After a signal of 7, a lower one (4, on another queue) and an equal one (7) change nothing:
/// Metal's maximum makes them no-ops (measured), so one signal is pending, nothing is reached
/// while the GPU is held, and once it runs the event's value is 7. The validation layer checks
/// that the semaphore only rises.
#[test]
fn a_signal_not_above_what_is_known_is_dropped() {
    each_device("event_signal_dropped", |name, _, device| {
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
        assert_eq!(counter(&event), 0, "{name}: nothing reached yet");
        busy.open();
        for command_buffer in &signals {
            finished(name, command_buffer);
        }
        assert_eq!(counter(&event), 7, "{name}");
        within(name, || pending(&event).is_empty());
        drop((signals, busy, first, second, event, device));
    });
}

/// A shared event's host value takes effect at once and never on the semaphore: with a GPU
/// signal of 7 pending, a set of 5 reads 5, and lower and equal sets change nothing (measured). A
/// wait the host's value reached goes to the GPU with no hold, though the GPU signal above it is
/// pending; a wait for 6, which only the pending 7 reaches, completes after it. Once the GPU runs,
/// the value is 7.
#[test]
fn the_host_floor_takes_effect_at_once_and_never_on_the_semaphore() {
    each_device("event_host_floor", |name, _, device| {
        let mut arena = Arena::new(&device);
        let (signalled, met, above) = (arena.buffer(), arena.buffer(), arena.buffer());
        let event = shared_event(&device);
        let (first, second) = (queue(&device), queue(&device));
        let busy = Busy::new(&device);
        let signaller = first.command_buffer().expect("a command buffer");
        fill(&signaller, &signalled, 7);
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
        assert_eq!(
            counter(event.as_event()),
            0,
            "{name}: never on the semaphore"
        );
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
        drop((signalled, met, above, arena, event, device));
    });
}

/// A host value set above a pending GPU signal reaches every wait below it at once, and stays the
/// event's value once that signal lands: with a GPU signal of 7 pending, a set of 9 reads 9, a host
/// wait for 5 is met at once, and once the GPU's seven reaches the semaphore the value is still 9.
#[test]
fn a_host_set_above_a_pending_signal_reaches_every_wait_below_it() {
    each_device("event_host_above", |name, _, device| {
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
        assert_eq!(counter(event.as_event()), 7, "{name}: the GPU's seven");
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
/// `signaledValue`). The validation layer checks the semaphore's signal of it, which Vulkan bounds
/// by the device's `maxTimelineSemaphoreValueDifference` from the semaphore's value
/// (`VUID-VkSubmitInfo2-semaphore-03883`). So it runs only where that limit covers the jump from
/// 0 to `u64::MAX`, and prints the limit; on a device whose limit is lower (Vulkan lets it be as
/// low as 2,147,483,647) it prints that it did not run and checks nothing.
#[test]
fn the_largest_value_is_kept() {
    each_device("event_largest_value", |name, _, device| {
        let limit = timeline_limit(&device);
        if limit < u64::MAX {
            println!("{name}: not run: the device's limit is {limit}");
            return;
        }
        println!("{name}: the device's limit is {limit}");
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
        assert_eq!(counter(event.as_event()), u64::MAX, "{name}");
        drop((first, second, queue, event, device));
    });
}

/// A value the host sees that a GPU signal raised is one a host wait confirmed: the counter read
/// finds it and a wait with a timeout of 0 confirms it (`EventInner::reached`). On a steady event,
/// a value read at or below the one confirmed asks for no wait: 1,000 reads of a value the GPU
/// reached make at most one wait. With a signal pending behind the [`Busy`] gate, the event is
/// watched and the completion thread waits on the GPU for it: over 200 ms it does not return from
/// that wait, and a read none confirmed there ("not yet") leaves it waiting, not spinning. The
/// counts are printed.
#[test]
fn a_value_the_host_sees_is_one_a_host_wait_confirmed() {
    each_device("event_confirmed_reads", |name, _, device| {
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
        let (reads, waits) = (steady.reads - before.reads, steady.waits - before.waits);
        println!("{name}: a steady event: {reads} reads, {waits} waits");
        assert!(reads >= 1000, "{name}: {reads} reads");
        assert!(
            waits <= 1,
            "{name}: {waits} waits for 1,000 reads of a steady value"
        );
        // A signal pending: the completion thread waits on the GPU for it.
        let busy = Busy::new(&device);
        // A value no progress value of the device's reaches, so the GPU wait's values name it
        // alone, and within the device's limit of the event's value 5 (at least 2^31 - 1).
        let later = 5 + timeline_limit(&device).min(1 << 40);
        let second = signal(name, &device, &queue, event.as_event(), later);
        assert_eq!(pending(event.as_event()), [later], "{name}");
        within(name, || {
            (device.core().done.gpu_wait()).is_some_and(|values| values.contains(&later))
        });
        let idle = counters.event_reads();
        std::thread::sleep(Duration::from_millis(200));
        let after = counters.event_reads();
        println!(
            "{name}: a pending signal, 200 ms: {} wake-ups of the completion thread, {} not yet \
             on it ({} in all); since the device opened {:?}",
            after.wakes - idle.wakes,
            after.not_yet_completing - idle.not_yet_completing,
            after.not_yet - idle.not_yet,
            after
        );
        assert_eq!(
            after.wakes, idle.wakes,
            "{name}: the completion thread returned from its GPU wait with nothing reached"
        );
        assert_eq!(event.signaled_value(), 5, "{name}: the GPU held");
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

/// Each value a GPU signal raises is confirmed by one host wait before the host first sees it
/// (`EventInner::reached`), never taken from the counter read alone. For each of three signals,
/// run in turn: once its command buffer completed and the completion thread took the value in (no
/// signal pending, so neither thread reads the value as new again), `signaledValue` reads the
/// value, and one wait was made since the signal was committed, on whichever thread read the value
/// first. A second read of a value is the cost test's
/// ([`a_value_the_host_sees_is_one_a_host_wait_confirmed`]). The counts are printed.
#[test]
fn each_value_a_gpu_signal_raises_is_confirmed_by_one_wait_before_the_host_sees_it() {
    each_device("event_value_confirmed_once", |name, _, device| {
        let event = shared_event(&device);
        let queue = queue(&device);
        let counters = device.counters();
        for value in [3, 9, 20] {
            let before = counters.event_reads().waits;
            let command_buffer = signal(name, &device, &queue, event.as_event(), value);
            finished(name, &command_buffer);
            within(name, || pending(event.as_event()).is_empty());
            let seen = event.signaled_value();
            let waits = counters.event_reads().waits - before;
            println!("{name}: the signal of {value}: seen as {seen}, after {waits} waits");
            assert_eq!(
                (seen, waits),
                (value, 1),
                "{name}: the value a signal raised, and the waits that confirmed it before the \
                 host saw it"
            );
        }
        drop((queue, event, device));
    });
}

/// The notifications of a shared event's listeners run off the posting thread, on one thread for
/// them all, in the order posted.
#[test]
fn the_first_notification_starts_the_thread() {
    each_device("event_listener_order", |name, _, device| {
        let event = shared_event(&device);
        event.set_signaled_value(1);
        let (send, receive) = mpsc::channel();
        for n in 0..8u32 {
            let send = send.clone();
            (event.notify_listener(1, move |_| {
                let _ = send.send((n, std::thread::current().id()));
            }))
            .expect("a listener");
        }
        let ran: Vec<_> = (0..8)
            .map(|_| receive.recv_timeout(PATIENCE).expect("a notification"))
            .collect();
        let order: Vec<u32> = ran.iter().map(|&(n, _)| n).collect();
        assert_eq!(order, (0..8).collect::<Vec<_>>(), "{name}");
        let thread = ran[0].1;
        assert_ne!(thread, std::thread::current().id(), "{name}");
        assert!(
            ran.iter().all(|&(_, id)| id == thread),
            "{name}: one thread"
        );
        drop((event, device));
    });
}

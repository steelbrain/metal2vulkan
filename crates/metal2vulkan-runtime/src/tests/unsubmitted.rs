//! The longest wait of a command buffer from its commit to its scheduling
//! (`Metrics::longest_unsubmitted_nanos`, `Metrics::longest_unsubmitted_at` and
//! `Metrics::longest_unsubmitted_cause`). Without a device: the longest wait is kept with the host
//! time of its commit and its cause, a wait still running that the submit thread looks at again
//! grows its own record, a wait no longer than the longest changes none of them and asks for no
//! cause, and the cause is the one that took the most of the wait (`crate::unsubmitted`). Under a
//! device cfg, on every device of the cfg's kind: a wait made of each cause names it.

use crate::counters::Counters;
use crate::unsubmitted::{cause, By, Since, Spent};
use crate::UnsubmittedCause as Cause;

/// The longest, its commit's time and its cause, as a read of the counters gives them.
fn longest(counters: &Counters) -> (u64, u64, Cause) {
    let m = counters.metrics();
    (
        m.longest_unsubmitted_nanos,
        m.longest_unsubmitted_at,
        m.longest_unsubmitted_cause,
    )
}

/// Waits in milliseconds of host time: the longest is the one committed at 10 ms, looked at
/// still waiting at 12 ms and scheduled at 15 ms, kept with its commit's 10 ms through a shorter
/// wait after it and one of the same length.
#[test]
fn the_longest_wait_keeps_its_commit_time() {
    const MS: u64 = 1_000_000;
    let counters = Counters::new();
    let unasked = || -> Cause { panic!("a wait no longer than the longest asks for no cause") };
    assert_eq!(longest(&counters), (0, 0, Cause::None));
    counters.unsubmitted_for(MS, 3 * MS, || Cause::Other);
    assert_eq!(longest(&counters), (2 * MS, MS, Cause::Other));
    counters.unsubmitted_for(10 * MS, 12 * MS, unasked);
    assert_eq!(longest(&counters), (2 * MS, MS, Cause::Other));
    counters.unsubmitted_for(10 * MS, 15 * MS, || Cause::Handler);
    assert_eq!(longest(&counters), (5 * MS, 10 * MS, Cause::Handler));
    counters.unsubmitted_for(20 * MS, 21 * MS, unasked);
    counters.unsubmitted_for(30 * MS, 35 * MS, unasked);
    assert_eq!(longest(&counters), (5 * MS, 10 * MS, Cause::Handler));
}

/// Waits of 100: each cause that took more than half of one is its cause; one that took less than
/// what no cause covers is not; what was spent before the commit counts for none; an event's hold
/// goes to the two sides of its signaller's commit, the later side first where the command buffer
/// was committed within it.
#[test]
fn the_cause_is_the_one_that_took_the_most_of_the_wait() {
    let none = Since::default();
    let spent = |by: By, nanos: u64| {
        let mut spent = Spent::default();
        spent.add(by, nanos);
        spent
    };
    for (by, answer) in [
        (By::Signaller, Cause::EventHeld),
        (By::NoSignaller, Cause::EventUncommitted),
        (By::Memory, Cause::Memory),
        (By::Submission, Cause::Submission),
        (By::Handler, Cause::Handler),
    ] {
        assert_eq!(cause(100, &none, &spent(by, 60)), answer);
        assert_eq!(cause(100, &none, &spent(by, 40)), Cause::Other);
        let since = Since {
            spent: spent(by, 60),
            behind: 0,
        };
        assert_eq!(cause(100, &since, &spent(by, 60)), Cause::Other);
        let since = Since { behind: 60, ..none };
        assert_eq!(cause(100, &since, &spent(by, 40)), Cause::Uncommitted);
        assert_eq!(cause(100, &since, &Spent::default()), Cause::Uncommitted);
    }
    let two = spent(By::Handler, 30).with(&spent(By::Submission, 45));
    assert_eq!(cause(100, &none, &two), Cause::Submission);

    let hold = |signaller: Option<u64>| {
        let mut spent = Spent::default();
        spent.hold(1000, 1100, signaller);
        spent
    };
    assert_eq!(cause(100, &none, &hold(None)), Cause::EventUncommitted);
    assert_eq!(cause(100, &none, &hold(Some(900))), Cause::EventHeld);
    assert_eq!(cause(100, &none, &hold(Some(1020))), Cause::EventHeld);
    assert_eq!(
        cause(100, &none, &hold(Some(1080))),
        Cause::EventUncommitted
    );
    // Committed at 1080, after the signaller: all of its wait is the signaller's.
    assert_eq!(cause(20, &none, &hold(Some(1070))), Cause::EventHeld);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::Cause;
    use crate::tests::command::on_device::{
        each_device, fill, finished, shared_event, within, Arena, PATIENCE,
    };
    use crate::tests::labels::Label;
    use crate::{Buffer, CommandBuffer, CommandBufferStatus, CommandQueue, Device};
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    use std::sync::mpsc;
    use std::time::Duration;

    /// How long each test makes a command buffer wait: past what any wait of the device's making
    /// takes.
    const HELD: Duration = Duration::from_millis(400);

    fn queue(device: &Device) -> CommandQueue {
        device.new_command_queue(64).expect("a queue")
    }

    /// A command buffer of `queue` that fills `target`, not committed.
    fn filling(queue: &CommandQueue, target: &Buffer) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, target, 1);
        command_buffer
    }

    /// Checks that the longest wait is at least `held` long and names `cause`; prints it.
    fn names(name: &str, device: &Device, held: Duration, cause: Cause) {
        let m = device.counters().metrics();
        let longest = Duration::from_nanos(m.longest_unsubmitted_nanos);
        println!(
            "{name}: the longest wait is {longest:?}, {:?}",
            m.longest_unsubmitted_cause
        );
        assert_eq!(m.longest_unsubmitted_cause, cause, "{name}: {longest:?}");
        assert!(longest >= held, "{name}: {longest:?} of {held:?}");
    }

    /// With `waiting` committed and not scheduled for [`HELD`] so far, a command buffer of another
    /// queue has the submit thread look at it, and its wait so far names `cause`.
    fn names_so_far(
        name: &str,
        device: &Device,
        target: &Buffer,
        waiting: &CommandBuffer,
        cause: Cause,
    ) {
        std::thread::sleep(HELD);
        let looks = filling(&queue(device), target);
        looks.commit().expect("a commit");
        finished(name, &looks);
        let longest = || device.counters().metrics().longest_unsubmitted_nanos;
        within(name, || u128::from(longest()) >= HELD.as_nanos());
        assert_eq!(waiting.status(), CommandBufferStatus::Committed, "{name}");
        names(name, device, HELD, cause);
    }

    /// A command buffer waits for an event's value that nothing committed signals: a signaller
    /// committed later, then, for longer, the host, which sets it.
    #[test]
    fn a_wait_for_a_signal_not_committed_names_it() {
        each_device(Label::UnsubmittedEvent, |name, _, device| {
            let mut arena = Arena::new(&device);
            let target = arena.buffer();
            let (queues, event) = ([queue(&device), queue(&device)], shared_event(&device));
            let wait = |value: u64| {
                let waiter = queues[0].command_buffer().expect("a command buffer");
                (waiter.encode_wait_for_event(event.as_event(), value)).expect("a wait");
                fill(&waiter, &target, 1);
                waiter.commit().expect("a commit");
                waiter
            };
            let first = wait(1);
            names_so_far(name, &device, &target, &first, Cause::EventUncommitted);
            let signaller = filling(&queues[1], &target);
            (signaller.encode_signal_event(event.as_event(), 1)).expect("a signal");
            signaller.commit().expect("a commit");
            finished(name, &first);
            names(name, &device, HELD, Cause::EventUncommitted);

            let second = wait(2);
            std::thread::sleep(2 * HELD);
            event.set_signaled_value(2);
            finished(name, &second);
            names(name, &device, 2 * HELD, Cause::EventUncommitted);
            drop((
                first, signaller, second, queues, event, target, arena, device,
            ));
        });
    }

    /// A command buffer waits for a value whose signalling command buffer is committed right after
    /// it and waits itself, for another event the host sets.
    #[test]
    fn a_wait_for_a_signaller_that_waits_names_it() {
        each_device(Label::UnsubmittedEventHeld, |name, _, device| {
            let mut arena = Arena::new(&device);
            let target = arena.buffer();
            let queues = [queue(&device), queue(&device)];
            let events = [shared_event(&device), shared_event(&device)];
            let waiter = queues[0].command_buffer().expect("a command buffer");
            (waiter.encode_wait_for_event(events[0].as_event(), 1)).expect("a wait");
            fill(&waiter, &target, 1);
            let signaller = queues[1].command_buffer().expect("a command buffer");
            (signaller.encode_wait_for_event(events[1].as_event(), 1)).expect("a wait");
            fill(&signaller, &target, 1);
            (signaller.encode_signal_event(events[0].as_event(), 1)).expect("a signal");
            waiter.commit().expect("a commit");
            signaller.commit().expect("a commit");
            names_so_far(name, &device, &target, &waiter, Cause::EventHeld);
            events[1].set_signaled_value(1);
            finished(name, &waiter);
            names(name, &device, HELD, Cause::EventHeld);
            drop((waiter, signaller, queues, events, target, arena, device));
        });
    }

    /// A command buffer committed behind one enqueued and not yet committed.
    #[test]
    fn a_wait_behind_one_not_committed_names_it() {
        each_device(Label::UnsubmittedBehind, |name, _, device| {
            let mut arena = Arena::new(&device);
            let target = arena.buffer();
            let queue = queue(&device);
            let (ahead, behind) = (filling(&queue, &target), filling(&queue, &target));
            ahead.enqueue().expect("an enqueue");
            behind.commit().expect("a commit");
            names_so_far(name, &device, &target, &behind, Cause::Uncommitted);
            ahead.commit().expect("a commit");
            finished(name, &behind);
            names(name, &device, HELD, Cause::Uncommitted);
            drop((ahead, behind, queue, target, arena, device));
        });
    }

    /// A command buffer committed while another's scheduled handler runs.
    #[test]
    fn a_wait_behind_a_scheduled_handler_names_it() {
        each_device(Label::UnsubmittedHandler, |name, _, device| {
            let mut arena = Arena::new(&device);
            let target = arena.buffer();
            let queues = [queue(&device), queue(&device)];
            let (send, receive) = mpsc::channel();
            let first = filling(&queues[0], &target);
            (first.add_scheduled_handler(move |_| {
                let _ = send.send(());
                std::thread::sleep(2 * HELD);
            }))
            .expect("a handler");
            first.commit().expect("a commit");
            receive.recv_timeout(PATIENCE).expect("the handler began");
            let second = filling(&queues[1], &target);
            second.commit().expect("a commit");
            finished(name, &second);
            finished(name, &first);
            names(name, &device, HELD, Cause::Handler);
            drop((first, second, queues, target, arena, device));
        });
    }

    /// A command buffer committed while the submit thread is inside another's `vkQueueSubmit2`,
    /// which returns late (`Stands::late_submits`); with `failed`, that call answers out of memory
    /// first and is made again.
    fn behind_a_submission(name: &str, device: &Device, failed: bool) {
        let mut arena = Arena::new(device);
        let target = arena.buffer();
        let queues = [queue(device), queue(device)];
        let core = device.core();
        let before = device.counters().metrics().submissions_during_frees;
        core.work.asking.store(false, SeqCst);
        core.stands
            .late_submits
            .store(2 * HELD.as_millis() as u64, Relaxed);
        core.stands.fail_submits.store(u32::from(failed), Relaxed);
        let first = filling(&queues[0], &target);
        first.commit().expect("a commit");
        within(name, || core.work.asking.load(SeqCst));
        let second = filling(&queues[1], &target);
        second.commit().expect("a commit");
        finished(name, &second);
        finished(name, &first);
        core.stands.late_submits.store(0, Relaxed);
        // A call that met a free of the runtime's own names memory, failed or not.
        let freed = device.counters().metrics().submissions_during_frees > before;
        let cause = match failed || freed {
            true => Cause::Memory,
            false => Cause::Submission,
        };
        names(name, device, HELD, cause);
        drop((first, second, queues, target, arena));
    }

    #[test]
    fn a_wait_behind_a_submission_names_it() {
        each_device(Label::UnsubmittedSubmission, |name, _, device| {
            behind_a_submission(name, &device, false);
        });
    }

    #[test]
    fn a_wait_behind_a_submission_short_of_memory_names_it() {
        each_device(Label::UnsubmittedMemory, |name, _, device| {
            behind_a_submission(name, &device, true);
        });
    }
}

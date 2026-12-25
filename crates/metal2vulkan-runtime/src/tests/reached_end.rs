//! `CommandBuffer::reached_end`: whether the GPU passed a command buffer's end, ahead of its status.
//! Under a device cfg, on every device of the cfg's kind. Where Shared memory is not host-coherent,
//! what the call settles is counted by `crate::tests::coherence`.

use crate::tests::command::on_device::{
    each_device, fill, finished, shared_event, within, word, Arena, Busy, PATIENCE,
};
use crate::{CommandBufferError, CommandBufferStatus};
use std::sync::atomic::Ordering::SeqCst;
use std::sync::mpsc;

/// How often a call that is to answer false is asked again.
const AGAIN: u32 = 50;

/// The completed handler of a queue's first command buffer stays inside until the test lets it go,
/// so its second one's status cannot read completed: with the second one's fill done on the GPU,
/// the call answers true, and the host reads the fill's bytes. Before the commit, and while the GPU
/// is held ahead of both, it answers false.
#[test]
fn a_command_buffer_s_end_is_seen_while_an_earlier_one_s_handler_runs() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let filled = arena.buffer();
        let queue = device.new_command_queue(4).expect("a queue");
        let (inside, entered) = mpsc::channel();
        let (leave, left) = mpsc::channel::<()>();
        let first = queue.command_buffer().expect("a command buffer");
        fill(&first, &arena.buffer(), 1);
        first
            .add_completed_handler(move |_| {
                inside.send(()).expect("the test waits");
                // The test's end drops the sender, which lets a failed one go too.
                let _ = left.recv();
            })
            .expect("a handler");
        let second = queue.command_buffer().expect("a command buffer");
        fill(&second, &filled, 0x51);
        let uncommitted = second.reached_end();
        let busy = Busy::new(&device);
        first.commit().expect("a commit");
        second.commit().expect("a commit");
        within("both in flight", || {
            device.core().done.command_buffers_in_flight() == 2
        });
        let held = (0..AGAIN).any(|_| second.reached_end());
        busy.open();
        entered.recv_timeout(PATIENCE).expect("the first's handler");
        within("the second's end", || second.reached_end());
        let seen = (second.status(), word(&filled), second.reached_end());
        leave.send(()).expect("the handler waits");
        finished(name, &second);
        assert!(!uncommitted, "{name}: before the commit");
        assert!(!held, "{name}: while the GPU is held ahead of it");
        assert_ne!(
            seen.0,
            CommandBufferStatus::Completed,
            "{name}: the status behind the handler"
        );
        assert_eq!(seen.1, 0x51, "{name}: the fill, as the end was seen");
        assert!(seen.2, "{name}: asked again, still behind the handler");
        assert_eq!(second.error(), None, "{name}");
        assert!(second.reached_end(), "{name}: once completed");
        println!("reached end: {name}: seen at {:?}", seen.0);
        drop(busy);
    });
}

/// A command buffer whose first segment the GPU ran, and whose second waits for an event's value
/// only the host sets: the call answers false until the host sets it, then true with the second
/// segment's bytes, before the completion side's next round.
#[test]
fn a_segment_behind_an_event_is_no_end() {
    each_device(|name, _, device| {
        let core = device.core();
        let mut arena = Arena::new(&device);
        let (ahead, behind) = (arena.buffer(), arena.buffer());
        let event = shared_event(&device);
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, &ahead, 1);
        (command_buffer.encode_signal_event(event.as_event(), 1)).expect("a signal");
        (command_buffer.encode_wait_for_event(event.as_event(), 2)).expect("a wait");
        fill(&command_buffer, &behind, 2);
        let rounds = core.done.hold_rounds();
        command_buffer.commit().expect("a commit");
        within("the first segment", || event.signaled_value() == 1);
        let early = (0..AGAIN).any(|_| command_buffer.reached_end());
        event.set_signaled_value(2);
        within("the end", || command_buffer.reached_end());
        let seen = (command_buffer.status(), word(&behind));
        drop(rounds);
        finished(name, &command_buffer);
        assert!(!early, "{name}: behind the event");
        assert_ne!(seen.0, CommandBufferStatus::Completed, "{name}: the status");
        assert_eq!(seen.1, 2, "{name}: the fill behind the event");
        assert_eq!(command_buffer.error(), None, "{name}");
    });
}

/// Work a gate holds, so none of it ran, once the device's semaphores answer as a lost device's
/// driver may, each wait with success and each counter 2^64-1 (`Stands::lost_answers`): the call
/// answers false, also once a round took the wait's answer for the progress it names, and true only
/// as the command buffer has ended with the loss.
#[test]
fn a_lost_device_s_answer_is_no_end() {
    each_device(|name, _, device| {
        let core = device.core();
        let mut arena = Arena::new(&device);
        let busy = Busy::new(&device);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, &arena.buffer(), 1);
        // From before the commit, so no thread waits on the GPU, past the stand-in's answers.
        let rounds = core.done.hold_rounds();
        command_buffer.commit().expect("a commit");
        within("the submission", || {
            core.done.command_buffers_in_flight() == 1
        });
        core.stands.lost_answers.store(true, SeqCst);
        let answered = (0..AGAIN).any(|_| command_buffer.reached_end());
        core.done.confirm(core.work.progress());
        let confirmed = (0..AGAIN).any(|_| command_buffer.reached_end());
        drop(rounds);
        within("the loss", || device.loss().is_some());
        busy.open();
        finished(name, &command_buffer);
        assert!(!answered, "{name}: by the wait's answer");
        assert!(!confirmed, "{name}: by what a round took it for");
        assert_eq!(
            command_buffer.error(),
            Some(CommandBufferError::DeviceLost { in_flight: true }),
            "{name}"
        );
        assert!(command_buffer.reached_end(), "{name}: once ended");
        drop(busy);
    });
}

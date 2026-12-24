//! What a command buffer that ends in a synchronize leaves as it was: when it is submitted, with
//! what, and in which order. The submit thread ends its Vulkan command buffer (`crate::agreed`), and
//! nothing waits for that. Under a device cfg, on every device of the cfg's kind in both forms.
//!
//! With the GPU held by another queue's work: one committed on an idle queue is submitted at once;
//! one that waits for an event not yet signalled stays committed, and holds no other queue's; three
//! committed behind a queue's running work are scheduled at once, go in one submission as the queue
//! is sent, and retire in their commit order; the one that waited goes once, as the host signals.

use crate::tests::command::on_device::{
    behind_busy, each_device_in_both_forms, finished, shared_event, within,
};
use crate::tests::managed::on_device::new_managed;
use crate::{Buffer, CommandBuffer, CommandBufferStatus, CommandQueue, MemoryClass, Resource};

const LEN: u64 = 256;

/// A command buffer of `queue` that fills `buffer` with `value` and ends in its synchronize.
fn ending(queue: &CommandQueue, buffer: &Buffer, value: u8) -> CommandBuffer {
    let command_buffer = queue.command_buffer().expect("a command buffer");
    record(&command_buffer, buffer, value);
    command_buffer
}

fn record(command_buffer: &CommandBuffer, buffer: &Buffer, value: u8) {
    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
    (encoder.fill_buffer(buffer, 0..LEN, value)).expect("a fill");
    (encoder.synchronize_resource(Resource::Buffer(buffer))).expect("a synchronize");
    encoder.end_encoding();
}

#[test]
fn a_command_buffer_that_ends_in_a_synchronize_is_submitted_when_and_as_any_other() {
    each_device_in_both_forms(|name, _, device| {
        let cpu = (device.take_block(MemoryClass::Shared, 1)).expect("a Shared block");
        let buffers: Vec<Buffer> = (0..5)
            .map(|i| (new_managed(&device, cpu.id, i * LEN, LEN, 0)).expect("a Managed buffer"))
            .collect();
        let new_queue = || device.new_command_queue(16).expect("a queue");
        let (busy_queue, idle, waiting) = (new_queue(), new_queue(), new_queue());
        let event = shared_event(&device);
        let core = device.core();
        let sent = || device.counters().metrics().submissions;
        let mut committed = Vec::new();
        behind_busy(name, &device, &busy_queue, |busy, _, _| {
            let (before, given) = (sent(), core.work.assigned().len());

            // Held at its wait, and holding nothing else.
            let held = waiting.command_buffer().expect("a command buffer");
            (held.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            record(&held, &buffers[0], 1);
            held.commit().expect("a commit");

            // An idle queue's goes at its commit, with the GPU held and `held` waiting.
            let alone = ending(&idle, &buffers[1], 2);
            alone.commit().expect("a commit");
            within("the idle queue's submission", || sent() > before);
            assert_eq!(sent() - before, 1, "{name}: the idle queue's alone");
            assert_eq!(
                held.status(),
                CommandBufferStatus::Committed,
                "{name}: held"
            );

            // Behind the busy queue's work: scheduled now, submitted as one.
            let group: Vec<CommandBuffer> = (0..3u8)
                .map(|i| ending(&busy_queue, &buffers[usize::from(2 + i)], 3 + i))
                .collect();
            for member in &group {
                member.commit().expect("a commit");
            }
            for member in &group {
                within("its scheduling", || {
                    member.status() == CommandBufferStatus::Scheduled
                });
            }
            assert_eq!(sent() - before, 1, "{name}: the three are held for room");
            busy_queue.send_now(&group[2]);
            within("the group", || sent() > before + 1);
            assert_eq!(sent() - before, 2, "{name}: the three go as one");

            event.set_signaled_value(1);
            within("the held one", || sent() > before + 2);
            assert_eq!(sent() - before, 3, "{name}: it goes once");
            // The commit order is held, alone, then the three; the held one goes last.
            let went = core.work.assigned().split_off(given);
            let seqs: Vec<u64> = went.iter().map(|&(seq, _)| seq - went[4].0).collect();
            assert_eq!(seqs, [1, 2, 3, 4, 0], "{name}: the order they went in");
            assert!(
                went.is_sorted_by_key(|&(_, value)| value),
                "{name}: the order they retire in: {went:?}"
            );
            println!("late_ends: {name}: 3 submissions, order {seqs:?}");
            busy.open();
            committed.extend([held, alone].into_iter().chain(group));
        });
        for command_buffer in &committed {
            finished(name, command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }
        for (buffer, value) in buffers.iter().zip(1u8..) {
            let contents = buffer.contents().expect("the consumer's bytes");
            // SAFETY: the buffer is as long, and its command buffer completed.
            let held = unsafe { std::slice::from_raw_parts(contents.as_ptr(), LEN as usize) };
            assert_eq!(held, [value; LEN as usize], "{name}: buffer {value}");
        }
        drop((committed, buffers, busy_queue, idle, waiting, event));
        (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
    });
}

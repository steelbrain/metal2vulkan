//! Commands recorded behind a commit (`crate::later`), under a device cfg on every device of the
//! cfg's kind: they are recorded once the command buffer's own part before them completed, and run
//! between it and what is encoded after them; the hold is the submit thread's, which sleeps; another
//! queue goes on meanwhile, but for a wait on a fence the held command buffer updates; signals,
//! status, times and handlers are the whole command buffer's; two of one wait make one trip; what is
//! refused leaves the rest; a loss ends the held rest, and a device that closes does not; and the
//! device holds no more for many of them than for a few, however each ends.
//!
//! The GPU work of a first part stays pending while a test looks: a [`Busy`] gate submitted ahead of
//! it holds every later command of the device's one `VkQueue` until the test opens it.

use crate::error::{Error, Refusal};
use crate::kept::Handle as _;
use crate::later::Later;
use crate::tests::command::on_device::{
    each_device, fill, finished, shared_event, stocked, within, word, Arena, Busy,
};
use crate::{
    Buffer, CommandBuffer, CommandBufferError, CommandBufferStatus, CommandQueue, Device,
    DeviceLoss, Gauges, IndirectCommandType, RefusedExecution,
};
use ash::vk;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long a test watches for what is not to come yet.
const QUIET: Duration = Duration::from_millis(20);

fn queue(device: &Device) -> CommandQueue {
    device.new_command_queue(8).expect("a queue")
}

fn begun(queue: &CommandQueue) -> CommandBuffer {
    queue.command_buffer().expect("a command buffer")
}

/// Runs `round` 200 times, each of which leaves nothing in flight: the device holds after the last
/// what it held after the 100th, by every gauge. How many recorders take turns, and whether the
/// ring keeps the block ahead, is the host's timing, as a wait returns before its recorder goes
/// back: those two are held to a few more, where one left behind a round would be 100 recorders or
/// some ring blocks.
///
/// The gauges are read once the submit thread has written that nothing waits for it, and the
/// block-maker that no release waits behind such work: each writes its gauge as it last looked, the
/// submit thread at the end of its pass, by when a fast GPU has run what the pass submitted and the
/// test goes on. They are read once the completion side is two threads again too, whichever two: on
/// a loaded host a handler runs for long enough that a standby leads in its thread's place, and one
/// of the three ends a second later. So the threads are held by how many the device lists, not by
/// their ids.
pub(crate) fn rounds_hold_alike(name: &str, device: &Device, mut round: impl FnMut(u32)) {
    let core = device.core();
    let held = stocked(core);
    let gauges = || {
        let all = core.counters.gauges();
        let turns = (all.ring_blocks, all.idle_recorder_command_buffers);
        let rest = Gauges {
            threads: all.threads.map(|id| u64::from(id != 0)),
            blocks: all.blocks - all.ring_blocks,
            ring_blocks: 0,
            recorder_command_buffers: all.recorder_command_buffers - turns.1,
            idle_recorder_command_buffers: 0,
            shared_idle_age_nanos: 0,
            private_idle_age_nanos: 0,
            ..all
        };
        (rest, turns)
    };
    let mut hundredth = None;
    for at in 1..=200 {
        round(at);
        if at % 100 == 0 {
            within("what the rounds held to go back", || {
                let all = core.counters.gauges();
                (all.command_buffers, all.unsubmitted_command_buffers) == (0, 0)
                    && (all.releases_behind_unsubmitted, all.unfreed_bytes) == (0, 0)
                    && all.completion_threads == 2
                    && core.recorders.idle_buffers().len() as u64 == core.recorders.made()
            });
        }
        if at == 100 {
            hundredth = Some(gauges());
        }
    }
    let (at_100, (rings, recorders)) = hundredth.expect("100 rounds");
    let since = Instant::now();
    while gauges().0 != at_100 && since.elapsed().as_secs() < 20 {
        std::thread::yield_now();
    }
    let (at_200, turns) = gauges();
    assert_eq!(at_200, at_100, "{name}: rounds 200 and 100");
    assert!(
        turns.0 <= rings + 1 && turns.1 <= recorders + 4,
        "{name}: ring blocks and idle command buffers of rounds 200 and 100: {turns:?}, {:?}",
        (rings, recorders)
    );
    drop(held);
}

/// The types of the commands each part here is said to execute.
const TYPES: IndirectCommandType = IndirectCommandType::DRAW_MESH_THREADS;

/// Leaves what `record` records behind `command_buffer`'s part so far, where it `waits` for that.
fn leave(
    command_buffer: &CommandBuffer,
    waits: bool,
    record: impl FnOnce(&CommandBuffer) -> Result<(), Error> + Send + 'static,
) {
    let core = Arc::clone(command_buffer.device().expect("open").core());
    let aside = command_buffer.queue().aside(&core);
    let record = move |into: &CommandBuffer, _: u64| record(into);
    let later = Later::new(waits, TYPES, aside, Box::new(record));
    let left = command_buffer.building(|building| {
        let at = building.leaves_segment()?;
        building.leave_later(at, later);
        Ok(())
    });
    left.expect("a part to be recorded later");
}

/// Copies the first word of `from` to `to`, in a blit encoder of `command_buffer`.
fn copy(command_buffer: &CommandBuffer, from: &crate::Buffer, to: &crate::Buffer) {
    let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
    (blit.copy_from_buffer_to_buffer(from, 0, to, 0, 4)).expect("a copy");
    blit.end_encoding();
}

/// The first part writes a word, what is recorded behind it fills another buffer with that word and
/// one, and the last part copies that: each reads what the one before it wrote. The command buffer
/// is one: a handler runs once, after all of it, and its GPU times hold every part.
#[test]
fn every_device_records_what_the_gpu_wrote_once_its_own_part_completed() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let [first, then, last] = [(); 3].map(|()| arena.buffer());
        let queue = queue(&device);
        let before = device.counters().metrics();
        let handled = Arc::new(AtomicUsize::new(0));
        let command_buffer = begun(&queue);
        fill(&command_buffer, &first, 41);
        let into = (first.clone(), then.clone());
        leave(&command_buffer, true, move |later| {
            fill(later, &into.1, word(&into.0) + 1);
            Ok(())
        });
        copy(&command_buffer, &then, &last);
        let count = Arc::clone(&handled);
        (command_buffer.add_completed_handler(move |done| {
            assert_eq!(done.status(), CommandBufferStatus::Completed);
            count.fetch_add(1, SeqCst);
        }))
        .expect("a handler");
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        assert_eq!(
            [&first, &then, &last].map(word),
            [41, 42, 42],
            "{name}: each part's words"
        );
        assert_eq!(handled.load(SeqCst), 1, "{name}: one handler, once");
        let (start, end) = (
            command_buffer.gpu_start_time(),
            command_buffer.gpu_end_time(),
        );
        assert!(start > 0 && end >= start, "{name}: times {start} to {end}");
        let after = device.counters().metrics();
        assert_eq!(
            after.submissions - before.submissions,
            2,
            "{name}: the first part, then the rest"
        );
    });
}

/// While the gate holds the first part, nothing is recorded, the thread sleeps, a command buffer of
/// another queue committed later is submitted, and one that waits on a fence the held one updates in
/// its last part is not; that one then reads the update's write. The first part's signal comes ahead
/// of the recording, the last part's behind it.
#[test]
fn every_device_holds_its_own_queue_and_a_fence_s_waiter_alone() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let [first, then, read, other] = [(); 4].map(|()| arena.buffer());
        let [a, b, c] = [(); 3].map(|()| queue(&device));
        let (event, fence) = (shared_event(&device), device.new_fence());
        let recorded = Arc::new(AtomicU64::new(0));
        let busy = Busy::new(&device);
        let held = begun(&a);
        fill(&held, &first, 7);
        (held.encode_signal_event(event.as_event(), 1)).expect("a signal");
        fill(&held, &first, 8);
        let (seen, signalled, into) = (Arc::clone(&recorded), event.clone(), then.clone());
        leave(&held, true, move |later| {
            seen.store(1 + signalled.signaled_value(), SeqCst);
            fill(later, &into, 9);
            Ok(())
        });
        let mut blit = held.blit_command_encoder().expect("an encoder");
        blit.fill_buffer(&other, 0..4, 0x11).expect("a fill");
        blit.update_fence(&fence).expect("an update");
        blit.end_encoding();
        (held.encode_signal_event(event.as_event(), 2)).expect("a signal");
        held.commit().expect("a commit");
        let waiter = begun(&b);
        let mut blit = waiter.blit_command_encoder().expect("an encoder");
        blit.wait_for_fence(&fence).expect("a wait");
        (blit.copy_from_buffer_to_buffer(&other, 0, &read, 0, 4)).expect("a copy");
        blit.end_encoding();
        waiter.commit().expect("a commit");
        let apart = begun(&c);
        fill(&apart, &arena.buffer(), 1);
        apart.commit().expect("a commit");
        within("another queue's submission", || {
            apart.status() == CommandBufferStatus::Scheduled
        });
        let work = &device.core().work;
        let pokes = work.pokes.load(SeqCst);
        std::thread::sleep(QUIET);
        assert_eq!(work.pokes.load(SeqCst), pokes, "{name}: the thread sleeps");
        for (what, one) in [("the held", &held), ("the fence's waiter", &waiter)] {
            assert_eq!(
                one.status(),
                CommandBufferStatus::Committed,
                "{name}: {what} is held"
            );
        }
        assert_eq!(recorded.load(SeqCst), 0, "{name}: nothing recorded yet");
        busy.open();
        for one in [&held, &waiter, &apart] {
            finished(name, one);
            assert_eq!(one.error(), None, "{name}");
        }
        assert_eq!(
            recorded.load(SeqCst),
            2,
            "{name}: recorded past the first signal and ahead of the second"
        );
        assert_eq!([&then, &read].map(word), [9, 0x1111_1111], "{name}");
        within("the last signal", || event.signaled_value() == 2);
    });
}

/// A second part that needs what the first one's wait brought waits for nothing: it is recorded in
/// the same pass, and the command buffer is two submissions still.
#[test]
fn every_device_records_two_parts_of_one_wait_in_one_trip() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let [first, then, last] = [(); 3].map(|()| arena.buffer());
        let queue = queue(&device);
        let before = device.counters().metrics().submissions;
        let command_buffer = begun(&queue);
        fill(&command_buffer, &first, 3);
        for (waits, into, more) in [(true, &then, 1), (false, &last, 2)] {
            let (from, into) = (first.clone(), into.clone());
            leave(&command_buffer, waits, move |later| {
                fill(later, &into, word(&from) + more);
                Ok(())
            });
            fill(&command_buffer, &arena.buffer(), 1);
        }
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        assert_eq!([&then, &last].map(word), [4, 5], "{name}");
        assert_eq!(
            device.counters().metrics().submissions - before,
            2,
            "{name}: one trip"
        );
    });
}

/// What is refused as it is recorded runs nothing, the error is the command buffer's to answer, and
/// the rest of the command buffer runs.
#[test]
fn every_device_runs_the_rest_of_a_command_buffer_whose_later_part_is_refused() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let [first, then, last] = [(); 3].map(|()| arena.buffer());
        let queue = queue(&device);
        let command_buffer = begun(&queue);
        fill(&command_buffer, &first, 5);
        let into = then.clone();
        leave(&command_buffer, true, move |later| {
            fill(later, &into, 6);
            Err(Error::Refused(Refusal::NoPipeline))
        });
        fill(&command_buffer, &last, 7);
        let busy = Busy::new(&device);
        command_buffer.commit().expect("a commit");
        assert!(
            command_buffer.take_refused_executions().is_empty(),
            "{name}: nothing is refused while the part before it runs"
        );
        drop(busy);
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        assert_eq!([&first, &then, &last].map(word), [5, 0, 7], "{name}");
        assert!(
            matches!(
                command_buffer.take_refused_executions()[..],
                [RefusedExecution {
                    command_types: TYPES,
                    error: Error::Refused(Refusal::NoPipeline)
                }]
            ),
            "{name}: the refusal is kept"
        );
    });
}

/// Parts that are recorded, that hold nothing for the GPU, that are refused once they recorded, and
/// that the device's memory fails: the queue's places, the recorders, the ring's chunks and every
/// other thing live are as many after 200 as after 100, and none once the device is gone. The queue
/// has places for 8, so one kept a round would stop it.
#[test]
fn every_device_holds_no_more_after_200_later_parts_than_after_100() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let [first, then, last] = [(); 3].map(|()| arena.buffer());
        let queue = queue(&device);
        rounds_hold_alike(name, &device, |round| {
            let command_buffer = begun(&queue);
            fill(&command_buffer, &first, 5);
            let into = then.clone();
            leave(&command_buffer, true, move |later| {
                if round % 4 == 0 {
                    return Ok(());
                }
                fill(later, &into, 6);
                match round % 4 {
                    1 => Ok(()),
                    2 => Err(Error::Refused(Refusal::NoPipeline)),
                    _ => Err(Error::Vulkan {
                        call: "vkAllocateMemory",
                        result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                    }),
                }
            });
            fill(&command_buffer, &last, 7);
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            let failed = (round % 4 == 3).then_some(CommandBufferError::OutOfMemory);
            assert_eq!(command_buffer.error(), failed, "{name}: round {round}");
            let refused = command_buffer.take_refused_executions().len();
            assert_eq!(
                refused,
                usize::from(round % 4 == 2),
                "{name}: round {round}"
            );
        });
    });
}

/// A loss while the first part runs ends the command buffer as one in flight, with nothing recorded
/// behind it; what it held goes back, as every gauge at zero says once the device is gone.
#[test]
fn every_device_ends_a_later_part_at_a_loss() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let queue = queue(&device);
        let recorded = Arc::new(AtomicBool::new(false));
        let busy = Busy::new(&device);
        let before = device.counters().metrics().submissions;
        let command_buffer = begun(&queue);
        fill(&command_buffer, &arena.buffer(), 5);
        let ran = Arc::clone(&recorded);
        leave(&command_buffer, true, move |_| {
            ran.store(true, SeqCst);
            Ok(())
        });
        fill(&command_buffer, &arena.buffer(), 7);
        command_buffer.commit().expect("a commit");
        within("the first part's submission", || {
            device.counters().metrics().submissions > before
        });
        device.report_loss(DeviceLoss {
            call: "vkQueuePresentKHR",
            result: vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
        busy.open();
        finished(name, &command_buffer);
        assert_eq!(
            command_buffer.error(),
            Some(CommandBufferError::DeviceLost { in_flight: true }),
            "{name}"
        );
        assert!(!recorded.load(SeqCst), "{name}: nothing is recorded");
    });
}

/// The program's last handles drop while the first part is held: the device ends once the whole
/// command buffer ran.
#[test]
fn every_device_runs_a_held_part_before_it_closes() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let queue = queue(&device);
        let ended = Arc::new(Mutex::new(None));
        let command_buffer = begun(&queue);
        let buffers = [(); 3].map(|()| arena.buffer());
        fill(&command_buffer, &buffers[0], 5);
        // As the runtime's own recordings hold a buffer: with no handle of the program's device.
        let own = Device::aside(device.core(), device.program());
        let into = Buffer::of(Arc::clone(buffers[1].object()), own);
        leave(&command_buffer, true, move |later| {
            // The close comes meanwhile.
            std::thread::sleep(QUIET);
            fill(later, &into, 6);
            Ok(())
        });
        fill(&command_buffer, &buffers[2], 7);
        let told = Arc::clone(&ended);
        (command_buffer.add_completed_handler(move |done| {
            *told.lock().expect("the end") = Some((done.status(), done.error()));
        }))
        .expect("a handler");
        command_buffer.commit().expect("a commit");
        drop((command_buffer, buffers, arena, queue, device));
        assert_eq!(
            *ended.lock().expect("the end"),
            Some((CommandBufferStatus::Completed, None)),
            "{name}: all of it ran before the device ended"
        );
    });
}

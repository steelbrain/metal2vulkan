//! The rt side's queue probes ([`crate::queue_orders`]).

use super::events::{fill, of_rt, read, settled, status, HandlerLog, Raise};
use super::{waited_for, RtSide};
use crate::case::Answer;
use crate::event_orders::{Status, COMPLETION, HELD_FOR};
use crate::queue_orders::{
    DuringAHandler, EnqueueOrder, FarEventValues, HeldTimes, Told, BOUND, FAR_VALUES, FILL, FILLS,
};
use metal2vulkan_runtime as rt;
use std::sync::mpsc;

/// Which of the command buffer's four times are above 0.
fn told(command_buffer: &rt::CommandBuffer) -> Told {
    [
        command_buffer.kernel_start_time(),
        command_buffer.kernel_end_time(),
        command_buffer.gpu_start_time(),
        command_buffer.gpu_end_time(),
    ]
    .map(|time| time > 0)
}

impl RtSide<'_> {
    /// [`crate::case::Side::enqueue_order`].
    pub(super) fn enqueue_order_probe(&mut self) -> Answer<EnqueueOrder> {
        let queue = self.own_queue()?;
        let bytes = self.scratch(rt::MemoryClass::Shared, FILL)?;
        let log = HandlerLog::new();
        let mut made = Vec::new();
        for (name, byte) in [("first", 1), ("second", 2)] {
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            command_buffer.enqueue().map_err(of_rt)?;
            fill(&command_buffer, &bytes, 0..FILL, byte)?;
            (command_buffer.add_completed_handler(log.handler(name))).map_err(of_rt)?;
            made.push(command_buffer);
        }
        let [first, second] = &made[..] else {
            unreachable!("two command buffers were made")
        };
        second.commit().map_err(of_rt)?;
        let second_before_the_first_commit = status(second);
        first.commit().map_err(of_rt)?;
        log.wait_for("second", COMPLETION);
        log.wait_for("first", COMPLETION);
        Ok(EnqueueOrder {
            second_before_the_first_commit,
            handlers: log.names(),
            bytes: read(&bytes, FILL)?,
        })
    }

    /// [`crate::case::Side::waits_during_a_handler`].
    pub(super) fn waits_during_a_handler_probe(&mut self) -> Answer<DuringAHandler> {
        let (queue, other) = (self.own_queue()?, self.own_queue()?);
        let scratch = self.scratch(rt::MemoryClass::Private, FILL)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let earlier = queue.command_buffer().map_err(of_rt)?;
        fill(&earlier, &scratch, 0..FILL, 1)?;
        let later = queue.command_buffer().map_err(of_rt)?;
        fill(&later, &scratch, 0..FILL, 2)?;
        let (entered, entering) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        (later.add_completed_handler(move |own: &rt::CommandBuffer| {
            let _ = entered.send(status(own));
            let _ = released.recv_timeout(COMPLETION);
        }))
        .map_err(of_rt)?;
        earlier.commit().map_err(of_rt)?;
        later.commit().map_err(of_rt)?;
        let inside_the_handler =
            (entering.recv_timeout(COMPLETION)).unwrap_or(Status::NeverSettled);
        let earlier_wait = waited_for(&earlier, BOUND).is_some();
        let signalling = other.command_buffer().map_err(of_rt)?;
        (signalling.encode_signal_event(event.as_event(), 1)).map_err(of_rt)?;
        signalling.commit().map_err(of_rt)?;
        let event_wait = (event.wait_until_signaled_value(1, BOUND)).map_err(of_rt)?;
        let _ = release.send(());
        settled(&later, COMPLETION);
        Ok(DuringAHandler {
            earlier_wait,
            event_wait,
            inside_the_handler,
        })
    }

    /// [`crate::case::Side::far_event_values`].
    pub(super) fn far_event_values_probe(&mut self) -> Answer<FarEventValues> {
        let (signalling, waiting) = (self.own_queue()?, self.own_queue()?);
        let bytes = self.scratch(rt::MemoryClass::Shared, FILLS)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let mut answers = FarEventValues {
            signaled: Vec::new(),
            waiting: Vec::new(),
            bytes: Vec::new(),
        };
        for (at, value) in (0u8..).zip(FAR_VALUES) {
            let held = waiting.command_buffer().map_err(of_rt)?;
            (held.encode_wait_for_event(event.as_event(), value)).map_err(of_rt)?;
            let from = u64::from(at) * FILL;
            fill(&held, &bytes, from..from + FILL, at + 1)?;
            held.commit().map_err(of_rt)?;
            let signal = signalling.command_buffer().map_err(of_rt)?;
            (signal.encode_signal_event(event.as_event(), value)).map_err(of_rt)?;
            signal.commit().map_err(of_rt)?;
            settled(&signal, COMPLETION);
            answers.waiting.push(settled(&held, COMPLETION));
            answers.signaled.push(event.signaled_value());
        }
        answers.bytes = read(&bytes, FILLS)?;
        Ok(answers)
    }

    /// [`crate::case::Side::held_times`].
    pub(super) fn held_times_probe(&mut self) -> Answer<HeldTimes> {
        let queue = self.own_queue()?;
        let scratch = self.scratch(rt::MemoryClass::Private, FILL)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        (command_buffer.encode_wait_for_event(event.as_event(), 1)).map_err(of_rt)?;
        fill(&command_buffer, &scratch, 0..FILL, 1)?;
        command_buffer.commit().map_err(of_rt)?;
        let raise = Raise(&event);
        std::thread::sleep(HELD_FOR);
        let (held, while_held) = (status(&command_buffer), told(&command_buffer));
        drop(raise);
        settled(&command_buffer, COMPLETION);
        Ok(HeldTimes {
            held,
            while_held,
            once_completed: told(&command_buffer),
        })
    }
}

//! The rt side's queue probes ([`crate::queue_orders`]).

use super::events::{fill, of_rt, read, settled, status, HandlerLog, Raise};
use super::{waited_for, RtSide};
use crate::case::Answer;
use crate::event_orders::{Status, COMPLETION, HELD_FOR};
use crate::queue_orders::{
    BehindAHandler, DuringAHandler, EncodersTime, EnqueueOrder, FarEventValues, HeldTimes, Met,
    Told, BOUND, ENCODERS, FAR_VALUES, FILL, FILLS, FILLS_AHEAD, PAUSE, RUNNING_BYTES,
    RUNNING_FILLS, RUNNING_TRIES,
};
use metal2vulkan_runtime as rt;
use std::sync::mpsc;
use std::time::Instant;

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

    /// [`crate::case::Side::status_behind_a_handler`].
    pub(super) fn status_behind_a_handler_probe(&mut self) -> Answer<BehindAHandler> {
        let queue = self.own_queue()?;
        let bytes = self.scratch(rt::MemoryClass::Shared, FILL)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let first = queue.command_buffer().map_err(of_rt)?;
        fill(&first, &bytes, 0..FILL, 1)?;
        let (entered, entering) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        (first.add_completed_handler(move |own: &rt::CommandBuffer| {
            let _ = entered.send(status(own));
            let _ = released.recv_timeout(COMPLETION);
        }))
        .map_err(of_rt)?;
        let second = queue.command_buffer().map_err(of_rt)?;
        fill(&second, &bytes, 0..FILL, 2)?;
        (second.encode_signal_event(event.as_event(), 1)).map_err(of_rt)?;
        let (called, calls) = mpsc::channel();
        (second.add_completed_handler(move |_: &rt::CommandBuffer| {
            let _ = called.send(());
        }))
        .map_err(of_rt)?;
        first.commit().map_err(of_rt)?;
        let first_in_its_handler =
            (entering.recv_timeout(COMPLETION)).unwrap_or(Status::NeverSettled);
        second.commit().map_err(of_rt)?;
        let signalled = (event.wait_until_signaled_value(1, BOUND)).map_err(of_rt)?;
        let ran = signalled && read(&bytes, FILL)? == vec![2; FILL as usize];
        std::thread::sleep(HELD_FOR);
        let while_held = status(&second);
        let handler_called = calls.try_recv().is_ok();
        let _ = release.send(());
        settled(&second, COMPLETION);
        Ok(BehindAHandler {
            first_in_its_handler,
            ran,
            while_held,
            handler_called,
            released: status(&second),
        })
    }

    /// [`crate::case::Side::waits_during_a_handler`].
    pub(super) fn waits_during_a_handler_probe(&mut self) -> Answer<DuringAHandler> {
        let (queue, other) = (self.own_queue()?, self.own_queue()?);
        let scratch = self.scratch(rt::MemoryClass::Private, FILL)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let both_ran = self.on.device.new_shared_event().map_err(of_rt)?;
        let long = self.scratch(rt::MemoryClass::Private, RUNNING_BYTES)?;
        let first = queue.command_buffer().map_err(of_rt)?;
        fill(&first, &scratch, 0..FILL, 3)?;
        let (held, holding) = mpsc::channel();
        let (go, gone) = mpsc::channel::<()>();
        (first.add_completed_handler(move |_: &rt::CommandBuffer| {
            let _ = held.send(());
            let _ = gone.recv_timeout(COMPLETION);
        }))
        .map_err(of_rt)?;
        let earlier = queue.command_buffer().map_err(of_rt)?;
        fill(&earlier, &scratch, 0..FILL, 1)?;
        let later = queue.command_buffer().map_err(of_rt)?;
        fill(&later, &scratch, 0..FILL, 2)?;
        (later.encode_signal_event(both_ran.as_event(), 1)).map_err(of_rt)?;
        let (entered, entering) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        (later.add_completed_handler(move |own: &rt::CommandBuffer| {
            let _ = entered.send(status(own));
            let _ = released.recv_timeout(COMPLETION);
        }))
        .map_err(of_rt)?;
        first.commit().map_err(of_rt)?;
        let _ = holding.recv_timeout(COMPLETION);
        earlier.commit().map_err(of_rt)?;
        later.commit().map_err(of_rt)?;
        let _ = both_ran.wait_until_signaled_value(1, COMPLETION);
        let _ = go.send(());
        let inside_the_handler =
            (entering.recv_timeout(COMPLETION)).unwrap_or(Status::NeverSettled);
        let earlier_wait = waited_for(&earlier, BOUND).is_some();
        let signalling = other.command_buffer().map_err(of_rt)?;
        for _ in 0..FILLS_AHEAD {
            fill(&signalling, &long, 0..RUNNING_BYTES, 1)?;
        }
        (signalling.encode_signal_event(event.as_event(), 1)).map_err(of_rt)?;
        signalling.commit().map_err(of_rt)?;
        let asked = Instant::now();
        let event_wait = (event.wait_until_signaled_value(1, BOUND)).map_err(of_rt)?
            && asked.elapsed() < BOUND / 2;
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
        let once_completed = told(&command_buffer);
        let long = self.scratch(rt::MemoryClass::Private, RUNNING_BYTES)?;
        let scheduled = Status::read("Scheduled");
        let mut in_the_scheduled_handler = (Status::NeverSettled, Told::default());
        let mut while_running = None;
        for _ in 0..RUNNING_TRIES {
            let running = queue.command_buffer().map_err(of_rt)?;
            for _ in 0..RUNNING_FILLS {
                fill(&running, &long, 0..RUNNING_BYTES, 1)?;
            }
            let (entered, entering) = mpsc::channel();
            (running.add_scheduled_handler(move |own: &rt::CommandBuffer| {
                let _ = entered.send((status(own), told(own)));
            }))
            .map_err(of_rt)?;
            running.commit().map_err(of_rt)?;
            if let Ok(read) = entering.recv_timeout(COMPLETION) {
                in_the_scheduled_handler = read;
            }
            let (before, read, after) = (status(&running), told(&running), status(&running));
            settled(&running, COMPLETION);
            if before == scheduled && after == scheduled {
                while_running = Some(read);
                break;
            }
        }
        Ok(HeldTimes {
            held,
            while_held,
            once_completed,
            in_the_scheduled_handler,
            while_running,
        })
    }

    /// [`crate::case::Side::encoders_time`].
    pub(super) fn encoders_time_probe(&mut self) -> Answer<EncodersTime> {
        let queue = self.own_queue()?;
        let bytes = self.scratch(rt::MemoryClass::Private, FILL)?;
        let half = |command_buffer: &rt::CommandBuffer| -> Answer<()> {
            (0..ENCODERS / 2).try_for_each(|_| fill(command_buffer, &bytes, 0..FILL, 1))
        };
        let moment_amid = |pause| {
            std::thread::sleep(pause);
            let moment = rt::host_time();
            std::thread::sleep(pause);
            moment
        };
        let met = |command_buffer: &rt::CommandBuffer, moment| {
            settled(command_buffer, COMPLETION);
            Met {
                start: command_buffer.gpu_start_time(),
                end: command_buffer.gpu_end_time(),
                moment,
            }
        };
        let reached = self.on.device.new_shared_event().map_err(of_rt)?;
        let go_on = self.on.device.new_shared_event().map_err(of_rt)?;
        let held = queue.command_buffer().map_err(of_rt)?;
        half(&held)?;
        (held.encode_signal_event(reached.as_event(), 1)).map_err(of_rt)?;
        (held.encode_wait_for_event(go_on.as_event(), 1)).map_err(of_rt)?;
        half(&held)?;
        held.commit().map_err(of_rt)?;
        let raise = Raise(&go_on);
        (reached.wait_until_signaled_value(1, COMPLETION)).map_err(of_rt)?;
        let moment = moment_amid(HELD_FOR / 2);
        drop(raise);
        let held = met(&held, moment);
        let paused = queue.command_buffer().map_err(of_rt)?;
        half(&paused)?;
        let moment = moment_amid(PAUSE);
        half(&paused)?;
        paused.commit().map_err(of_rt)?;
        Ok(EncodersTime::of(held, met(&paused, moment)))
    }
}

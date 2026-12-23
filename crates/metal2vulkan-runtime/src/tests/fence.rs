//! Fences, under a device cfg on every device of the cfg's kind: an encoder waiting on a fence
//! after another command buffer's encoder updated it sees that command buffer's writes, and the
//! fence calls of a compute and a blit encoder record no device work (the same submissions,
//! barriers, bytes copied and passes as the same work without them). Across queues: a fence any
//! queue's encoders update and wait on is taken; a wait on another queue goes after an update the
//! submit thread holds in a group, a wait with nothing for the GPU completes after it, and so does
//! a wait held at an event while an update committed after it is held so, a render encoder's
//! wait among them, and a wait on the update of a command buffer abandoned after that part of it
//! joined a group, or that waits for room unscheduled, a later part of it waiting for an event; a
//! wait does not wait for an update held at an event wait or behind an
//! uncommitted enqueue, as on an M3 Max, nor on a fence never updated.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::submit::{GROUP_RUN, IN_FLIGHT};
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{
        behind_busy, each_device, finished, two_queues, within, word, Busy, BODY_RUN,
    };
    use crate::tests::draw::on_device::{pass, target};
    use crate::tests::labels::Label;
    use crate::{
        Buffer, BufferLayout, CommandBuffer, CommandBufferStatus, CommandQueue, Device,
        DispatchType, Fence, MemoryClass, Metrics, PixelFormat, SharedEvent, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };
    use std::thread;
    use std::time::Duration;

    /// `command_buffer` committed and complete with no error.
    fn run(name: &str, command_buffer: &CommandBuffer) {
        command_buffer.commit().expect("a commit");
        finished(name, command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// The submissions, barriers, bytes copied and passes from `before` to `after`.
    fn delta(before: &Metrics, after: &Metrics) -> [u64; 4] {
        [
            after.submissions - before.submissions,
            after.barriers - before.barriers,
            after.bytes_copied - before.bytes_copied,
            after.passes - before.passes,
        ]
    }

    #[test]
    fn every_device_orders_a_wait_after_an_update_and_records_nothing_for_either() {
        each_device(Label::Fences, |name, _, device| {
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let filled = (device.new_buffer(block.id, 0, 64, None)).expect("a buffer");
            let out = (device.new_buffer(block.id, 256, 64, None)).expect("a buffer");
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let texture = device.new_texture_for_views(&d).expect("a texture");
            let queue = device.new_command_queue(4).expect("a queue");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: 16,
                bytes_per_image: 0,
            };
            let counters = device.counters();
            // The first command buffer fills `filled` and updates the fence from a blit and a
            // compute encoder; the second waits on it from both, then copies `filled` through the
            // texture into `out`. Both are committed with the submit thread paused, so it finds
            // both committed whatever the timing: a group that goes for room takes the command
            // buffers already committed and ready behind it (`submit::WorkState::takes_next`), so
            // a pair committed while the thread runs would make one submission or two by timing
            // alone. Their queue's expected GPU run is then set to `BODY_RUN`, the test's own
            // input: the second joins the first's group only while their runs, summed, stay
            // within `GROUP_RUN` (`submit::joins`), and a group past it goes member by member
            // (`submit::apart`), so the run the queue's timestamps measured, which a loaded host
            // can raise past half the bound, would make one submission or two by load alone.
            let pair = |value: u8, fence: Option<&Fence>| {
                let first = queue.command_buffer().expect("a command buffer");
                let mut blit = first.blit_command_encoder().expect("an encoder");
                blit.fill_buffer(&filled, 0..64, value).expect("a fill");
                if let Some(fence) = fence {
                    blit.update_fence(fence).expect("an update");
                }
                blit.end_encoding();
                let mut compute =
                    (first.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                if let Some(fence) = fence {
                    compute.update_fence(fence).expect("an update");
                }
                compute.end_encoding();
                let second = queue.command_buffer().expect("a command buffer");
                let mut compute =
                    (second.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                if let Some(fence) = fence {
                    compute.wait_for_fence(fence).expect("a wait");
                }
                compute.end_encoding();
                let mut blit = second.blit_command_encoder().expect("an encoder");
                if let Some(fence) = fence {
                    blit.wait_for_fence(fence).expect("a wait");
                }
                let size = [4, 4, 1];
                (blit.copy_from_buffer(&filled, layout, size, &texture, TexturePlace::default()))
                    .expect("a copy");
                (blit.copy_from_texture_to_buffer(
                    &texture,
                    TexturePlace::default(),
                    size,
                    &out,
                    layout,
                ))
                .expect("a copy");
                blit.end_encoding();
                let work = &device.core().work;
                work.pause();
                first.queue().set_run_for_test(BODY_RUN);
                first.commit().expect("a commit");
                second.commit().expect("a commit");
                work.resume();
                for command_buffer in [&first, &second] {
                    finished(name, command_buffer);
                    assert_eq!(command_buffer.error(), None, "{name}");
                }
            };
            // Once to move the texture home, outside the counts.
            pair(1, None);
            let fence = device.new_fence();
            settled(&device);
            let before = counters.metrics();
            pair(0x5a, Some(&fence));
            let with = delta(&before, &counters.metrics());
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the command buffer that wrote the buffer completed, and its writes reach
            // the host.
            let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 64) };
            assert!(
                bytes.iter().all(|&b| b == 0x5a),
                "{name}: the wait sees the fill"
            );
            settled(&device);
            // The run a loaded host measured of the fenced pair (lavapipe at 128 bits under the
            // suite's load): past half `GROUP_RUN`, which would part the pair without the fence.
            // The pair sets its own run as it commits, so this one decides nothing.
            let probe = queue.command_buffer().expect("a command buffer");
            probe.queue().set_run_for_test(GROUP_RUN / 2 + 1);
            drop(probe);
            let before = counters.metrics();
            pair(0x5b, None);
            let without = delta(&before, &counters.metrics());
            assert_eq!(
                with, without,
                "{name}: submissions, barriers, bytes copied and passes with the fence and without"
            );
            other_queue(name, &device, &queue);
        });
    }

    /// A fence `queue` used first is taken by another queue's encoders, a compute encoder's wait
    /// and a blit encoder's update, and so is one another queue used first.
    fn other_queue(name: &str, device: &Device, queue: &CommandQueue) {
        let fence = device.new_fence();
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        blit.update_fence(&fence).expect("the first queue's update");
        blit.end_encoding();
        run(name, &command_buffer);
        let second = device.new_command_queue(1).expect("a queue");
        let command_buffer = second.command_buffer().expect("a command buffer");
        let mut compute =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        compute
            .wait_for_fence(&fence)
            .expect("a compute encoder of a second queue waits");
        compute.end_encoding();
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        blit.update_fence(&fence)
            .expect("a blit encoder of a second queue updates");
        let own = device.new_fence();
        blit.update_fence(&own)
            .expect("a fence the second queue used first");
        blit.end_encoding();
        run(name, &command_buffer);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        blit.wait_for_fence(&own)
            .expect("the first queue waits on the second's fence");
        blit.end_encoding();
        run(name, &command_buffer);
    }

    /// Two buffers in one Shared block: what queue A writes, filled with 0 from the host, and
    /// where queue B copies it, filled with 0x11.
    fn written_and_copy(device: &Device) -> (Buffer, Buffer) {
        let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
        let written = (device.new_buffer(block.id, 0, 64, None)).expect("a buffer");
        let copy = (device.new_buffer(block.id, 256, 64, None)).expect("a buffer");
        for (buffer, value) in [(&written, 0), (&copy, 0x11)] {
            let contents = buffer.contents().expect("a Shared buffer");
            // SAFETY: no command buffer uses the buffer yet, and it is 64 bytes long.
            unsafe { contents.as_ptr().write_bytes(value, 64) };
        }
        (written, copy)
    }

    /// On `queue`: fills `written` with 0x5a and updates `fence`, committed.
    fn update(queue: &CommandQueue, written: &Buffer, fence: &Fence) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        blit.fill_buffer(written, 0..64, 0x5a).expect("a fill");
        blit.update_fence(fence).expect("an update");
        blit.end_encoding();
        command_buffer.commit().expect("a commit");
        command_buffer
    }

    /// On `queue`: waits for `event`'s value 1 where one is given, then on `fence`, then copies
    /// `written` into `copy`, not yet committed.
    fn wait(
        queue: &CommandQueue,
        written: &Buffer,
        copy: &Buffer,
        fence: &Fence,
        event: Option<&SharedEvent>,
    ) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        if let Some(event) = event {
            (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("an event wait");
        }
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        blit.wait_for_fence(fence).expect("a wait");
        (blit.copy_from_buffer_to_buffer(written, 0, copy, 0, 64)).expect("a copy");
        blit.end_encoding();
        command_buffer
    }

    /// Waits until `command_buffer` joined a submission or a group: it is no longer committed.
    fn staged(name: &str, command_buffer: &CommandBuffer) {
        within(name, || {
            command_buffer.status() != CommandBufferStatus::Committed
        });
    }

    /// An update on queue A held in a group behind as many busy submissions of A as it keeps in
    /// flight, which wait for the host, and a wait on queue B, which has nothing in flight:
    /// `body` commits both and returns them, the update first. Once the busy work is let go, the
    /// wait completes, the update having completed before it.
    fn behind_held_update(
        name: &str,
        device: &Device,
        body: impl FnOnce(&CommandQueue, &CommandQueue) -> (CommandBuffer, CommandBuffer),
    ) {
        let a = device.new_command_queue(8).expect("a queue");
        let b = device.new_command_queue(8).expect("a queue");
        behind_busy(name, device, &a, |busy, _, _| {
            let (updater, waiter) = body(&a, &b);
            busy.open();
            finished(name, &waiter);
            assert!(
                matches!(
                    updater.status(),
                    CommandBufferStatus::Completed | CommandBufferStatus::Error
                ),
                "{name}: the update ended before the wait: {:?}",
                updater.status()
            );
            finished(name, &updater);
        });
    }

    /// An update on queue A that the submit thread holds in a group, behind A's submissions in
    /// flight, which Metal would have submitted at its commit: a wait on queue B committed after
    /// it, staged at once as B has nothing in flight, reads its write. Without the held group
    /// going first, the wait's submission goes ahead of it and reads the words before the fill.
    #[test]
    fn every_device_orders_a_wait_on_another_queue_after_an_update_held_in_a_group() {
        each_device(Label::FenceGroup, |name, _, device| {
            let (written, copy) = written_and_copy(&device);
            let fence = device.new_fence();
            behind_held_update(name, &device, |a, b| {
                let updater = update(a, &written, &fence);
                staged(name, &updater);
                let waiter = wait(b, &written, &copy, &fence, None);
                waiter.commit().expect("a commit");
                staged(name, &waiter);
                (updater, waiter)
            });
            assert_eq!(word(&copy), 0x5a5a_5a5a, "{name}: the wait reads the fill");
        });
    }

    /// A wait on queue B held at a shared event's value, committed before an update on queue A
    /// that then joins a group A holds, and released after: Metal evaluates a wait at its kernel
    /// submission, which comes once the event's value is reached, so it waits for the update
    /// submitted by then. The held group goes first and the wait reads the update's write.
    #[test]
    fn every_device_orders_a_wait_released_from_an_event_after_an_update_held_in_a_group_since() {
        each_device(Label::FenceGroupLater, |name, _, device| {
            let (written, copy) = written_and_copy(&device);
            let fence = device.new_fence();
            let event = device.new_shared_event().expect("a shared event");
            behind_held_update(name, &device, |a, b| {
                let waiter = wait(b, &written, &copy, &fence, Some(&event));
                waiter.commit().expect("a commit");
                let updater = update(a, &written, &fence);
                staged(name, &updater);
                event.set_signaled_value(1);
                staged(name, &waiter);
                (updater, waiter)
            });
            assert_eq!(word(&copy), 0x5a5a_5a5a, "{name}: the wait reads the fill");
        });
    }

    /// A wait on queue B from a render encoder, whose command buffer then copies what queue A's
    /// update wrote in a blit encoder that waits on nothing: the render encoder's wait orders the
    /// command buffer after the update A holds in a group.
    #[test]
    fn every_device_orders_a_render_encoders_wait_on_another_queue_after_an_update_held_in_a_group()
    {
        each_device(Label::FenceGroupRender, |name, _, device| {
            let (written, copy) = written_and_copy(&device);
            let fence = device.new_fence();
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            behind_held_update(name, &device, |a, b| {
                let updater = update(a, &written, &fence);
                staged(name, &updater);
                let waiter = b.command_buffer().expect("a command buffer");
                let mut render =
                    (waiter.render_command_encoder(&pass(&color, None))).expect("an encoder");
                render.wait_for_fence(&fence).expect("a wait");
                render.end_encoding();
                let mut blit = waiter.blit_command_encoder().expect("an encoder");
                (blit.copy_from_buffer_to_buffer(&written, 0, &copy, 0, 64)).expect("a copy");
                blit.end_encoding();
                waiter.commit().expect("a commit");
                staged(name, &waiter);
                (updater, waiter)
            });
            assert_eq!(word(&copy), 0x5a5a_5a5a, "{name}: the copy reads the fill");
        });
    }

    /// An update on queue A in a command buffer held for room, not yet in a group, scheduled,
    /// which Metal would have submitted at its commit: a wait on queue B committed after it, B
    /// having nothing in flight, has A go through to the update first, so the wait runs after it
    /// (`two_queues`: A4 updates, B1 waits). Without that, B1 runs after A2.
    #[test]
    fn every_device_orders_a_wait_on_another_queue_after_an_update_held_for_room() {
        each_device(Label::FenceRoom, |name, _, device| {
            let fence = device.new_fence();
            let encode = |number: u32, command_buffer: &CommandBuffer, after: bool| {
                if let (4, true) | (6, false) = (number, after) {
                    let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                    match after {
                        true => blit.update_fence(&fence),
                        false => blit.wait_for_fence(&fence),
                    }
                    .expect("a fence's update or wait");
                    blit.end_encoding();
                }
            };
            let log = two_queues(name, &device, (true, 2), encode, |_, _| {});
            assert_eq!(log, [0, 1, 2, 3, 6, 4], "{name}: the one run before each");
        });
    }

    /// An update on queue A in a command buffer that waits for room and is not scheduled for it, as
    /// it goes on past a wait for an event's value that nothing set: a wait on queue B, committed
    /// after it, runs after the update all the same. B has nothing in flight; or it has no room
    /// either, and its command buffer, which signals an event, is scheduled while it waits for
    /// room, which B then has before A; or a command buffer that signals an event, scheduled while
    /// it waits for room, lies ahead of the update on A.
    #[test]
    fn every_device_orders_a_wait_after_an_update_for_room_whose_later_part_waits_for_an_event() {
        each_device(Label::FenceRoomUnscheduled, |name, _, device| {
            for (full, behind) in [(false, false), (true, false), (false, true)] {
                let (written, copy) = written_and_copy(&device);
                let (rest, other) = written_and_copy(&device);
                let fence = device.new_fence();
                let [first, asks, answers, after] =
                    [(); 4].map(|()| device.new_shared_event().expect("a shared event"));
                let a = device.new_command_queue(8).expect("a queue");
                let b = device.new_command_queue(8).expect("a queue");
                let mut busy = Busy::new(&device);
                for queue in [&b, &b, &a, &a].into_iter().skip(if full { 0 } else { 2 }) {
                    busy.commit(name, queue);
                }

                let ahead = behind.then(|| {
                    let ahead = a.command_buffer().expect("a command buffer");
                    let mut blit = ahead.blit_command_encoder().expect("an encoder");
                    blit.fill_buffer(&other, 0..64, 1).expect("a fill");
                    blit.end_encoding();
                    (ahead.encode_signal_event(first.as_event(), 1)).expect("an event's signal");
                    ahead.commit().expect("a commit");
                    staged(name, &ahead);
                    ahead
                });
                let updater = a.command_buffer().expect("a command buffer");
                let mut blit = updater.blit_command_encoder().expect("an encoder");
                blit.fill_buffer(&written, 0..64, 0x5a).expect("a fill");
                blit.update_fence(&fence).expect("an update");
                blit.end_encoding();
                (updater.encode_signal_event(asks.as_event(), 1)).expect("an event's signal");
                (updater.encode_wait_for_event(answers.as_event(), 1)).expect("an event's wait");
                let mut blit = updater.blit_command_encoder().expect("an encoder");
                blit.fill_buffer(&rest, 0..64, 1).expect("a fill");
                blit.end_encoding();
                updater.commit().expect("a commit");
                within(name, || device.core().work.taken_in());

                let waiter = wait(&b, &written, &copy, &fence, None);
                if full {
                    (waiter.encode_signal_event(after.as_event(), 1)).expect("an event's signal");
                }
                waiter.commit().expect("a commit");
                staged(name, &waiter);
                busy.open();
                finished(name, &waiter);
                assert_eq!(
                    word(&copy),
                    0x5a5a_5a5a,
                    "{name}: the wait reads the fill, B full: {full}, one held ahead of the update: \
                     {behind}"
                );
                answers.set_signaled_value(1);
                finished(name, &updater);
                assert_eq!(updater.error(), None, "{name}");
                if let Some(ahead) = &ahead {
                    finished(name, ahead);
                }
            }
        });
    }

    /// A wait on a fence no encoder updated waits for nothing, while queue A holds in a group an
    /// update of another fence: on queue B, a command buffer with work after the wait goes in one
    /// submission of its own, A's group staying held, and on a third queue an encoder that only
    /// waits on it completes at once. The submissions are counted first, with no round of the
    /// completion thread run since the wait's commit: a command buffer with nothing for the GPU
    /// retires in one.
    #[test]
    fn every_device_runs_a_wait_on_a_fence_never_updated_at_once() {
        each_device(Label::FenceNeverUpdated, |name, _, device| {
            let (written, copy) = written_and_copy(&device);
            let updated = device.new_fence();
            let never = device.new_fence();
            let counters = device.counters();
            let a = device.new_command_queue(8).expect("a queue");
            let b = device.new_command_queue(8).expect("a queue");
            let c = device.new_command_queue(8).expect("a queue");
            behind_busy(name, &device, &a, |busy, _, _| {
                let work = &device.core().work;
                let updater = update(&a, &written, &updated);
                staged(name, &updater);
                let waiter = wait(&b, &written, &copy, &never, None);
                assert_eq!(
                    (
                        work.in_flight(updater.queue()),
                        work.in_flight(waiter.queue())
                    ),
                    ((IN_FLIGHT, true), (0, false)),
                    "{name}: A's busy work in flight and its group held, nothing of B's"
                );
                let (before, rounds) = (counters.metrics(), device.core().pool.rounds());
                waiter.commit().expect("a commit");
                staged(name, &waiter);
                thread::sleep(Duration::from_millis(50));
                // Nothing is seen complete behind the busy work: each queue's submissions since
                // are all in flight, and the rest are the runtime's own uploads sent alone.
                let after = counters.metrics();
                let all = after.submissions - before.submissions;
                let (a_sent, a_held) = work.in_flight(updater.queue());
                let a_sent = a_sent.saturating_sub(IN_FLIGHT) as u64;
                let b_sent = work.in_flight(waiter.queue()).0 as u64;
                let alone = all.saturating_sub(a_sent + b_sent);
                let own = after.runtime_command_buffers - before.runtime_command_buffers;
                let rounds = device.core().pool.rounds() - rounds;
                assert_eq!(
                    (all, b_sent, a_sent, a_held, alone, own, rounds),
                    (1, 1, 0, true, 0, 0, 0),
                    "{name}: after the wait's commit, the submissions: all of them; B's, the \
                     wait's; A's group's, and whether A still holds it; the runtime's own uploads \
                     sent alone; the runtime's own command buffers in them (uploads, copy-ins); \
                     and the completion thread's rounds"
                );
                let empty = c.command_buffer().expect("a command buffer");
                let mut compute =
                    (empty.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                compute.wait_for_fence(&never).expect("a wait");
                compute.end_encoding();
                run(name, &empty);
                busy.open();
                finished(name, &waiter);
                finished(name, &updater);
            });
        });
    }

    /// A wait on queue B with nothing for the GPU (an encoder that only waits) after an update on
    /// queue A held in a group: it completes no sooner than the update, as Metal's does (job
    /// m3-max-52194: its completed handler 0.11 to 0.16 ms after the update's GPU end on an M3
    /// Max). It takes no submission, so without the fence it would complete at once.
    #[test]
    fn every_device_completes_an_empty_wait_on_another_queue_after_the_update() {
        each_device(Label::FenceEmptyWait, |name, _, device| {
            let (written, _) = written_and_copy(&device);
            let fence = device.new_fence();
            behind_held_update(name, &device, |a, b| {
                let updater = update(a, &written, &fence);
                staged(name, &updater);
                let waiter = b.command_buffer().expect("a command buffer");
                let mut compute =
                    (waiter.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                compute.wait_for_fence(&fence).expect("a wait");
                compute.end_encoding();
                waiter.commit().expect("a commit");
                thread::sleep(Duration::from_millis(50));
                assert_ne!(
                    waiter.status(),
                    CommandBufferStatus::Completed,
                    "{name}: the wait, before the update ran"
                );
                (updater, waiter)
            });
        });
    }

    /// An update on queue A in the first part of a command buffer that part of which joined the
    /// group A holds and the rest of which waits at an event nothing signals, as A is abandoned:
    /// the part goes, behind A's busy work. A wait on queue B with nothing for the GPU, committed
    /// after, completes no sooner than the part.
    #[test]
    fn every_device_completes_an_empty_wait_after_the_update_an_abandoned_command_buffer_sent() {
        each_device(Label::FenceEndedUpdate, |name, _, device| {
            let (written, _) = written_and_copy(&device);
            let (fence, never) = (
                device.new_fence(),
                device.new_shared_event().expect("event"),
            );
            let submissions = || device.counters().metrics().submissions;
            behind_held_update(name, &device, |a, b| {
                let updater = a.command_buffer().expect("a command buffer");
                let mut blit = updater.blit_command_encoder().expect("an encoder");
                blit.fill_buffer(&written, 0..64, 0x5a).expect("a fill");
                blit.update_fence(&fence).expect("an update");
                blit.end_encoding();
                (updater.encode_wait_for_event(never.as_event(), 1)).expect("an event wait");
                let mut blit = updater.blit_command_encoder().expect("an encoder");
                blit.fill_buffer(&written, 0..64, 0x6b).expect("a fill");
                blit.end_encoding();
                updater.commit().expect("a commit");
                let work = &device.core().work;
                within("the first part in the group held", || {
                    work.in_flight(updater.queue()) == (IN_FLIGHT, true)
                });
                let before = submissions();
                a.abandon();
                within("the group sent", || submissions() > before);
                let waiter = b.command_buffer().expect("a command buffer");
                let mut compute =
                    (waiter.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                compute.wait_for_fence(&fence).expect("a wait");
                compute.end_encoding();
                waiter.commit().expect("a commit");
                thread::sleep(Duration::from_millis(50));
                assert_ne!(
                    waiter.status(),
                    CommandBufferStatus::Completed,
                    "{name}: the wait, before the update ran"
                );
                (updater, waiter)
            });
        });
    }

    /// Metal's rule, measured on an M3 Max under macOS 27.0.1 (probe
    /// `cross_queue_fence_held_update.m` in the conformance crate, jobs m3-max-52186 and
    /// m3-max-52188): a wait binds to the updates already submitted, and an update in a command
    /// buffer Metal holds is not waited for. So a wait on queue B committed after an update on
    /// queue A held at a shared event's wait, or behind a command buffer of A enqueued and not
    /// committed, completes while the update is held, without its write, and the update runs
    /// once let go. Holding the wait behind it instead would end in a deadlock Metal does not
    /// have: with A waiting for an event that a command buffer B commits after the wait
    /// signals, every one of the three completes, the wait first.
    #[test]
    fn every_device_runs_a_wait_on_another_queue_before_an_update_held_at_an_event_or_an_enqueue() {
        each_device(Label::FenceHeld, |name, _, device| {
            let a = device.new_command_queue(8).expect("a queue");
            let b = device.new_command_queue(8).expect("a queue");
            let enqueued = a.command_buffer().expect("a command buffer");
            for held in ["an event", "an enqueue", "an event B signals"] {
                let (written, copy) = written_and_copy(&device);
                let fence = device.new_fence();
                let event = device.new_shared_event().expect("a shared event");
                let updater = a.command_buffer().expect("a command buffer");
                match held {
                    "an enqueue" => enqueued.enqueue().expect("an enqueue"),
                    _ => {
                        (updater.encode_wait_for_event(event.as_event(), 1)).expect("an event wait")
                    }
                }
                let mut blit = updater.blit_command_encoder().expect("an encoder");
                blit.fill_buffer(&written, 0..64, 0x5a).expect("a fill");
                blit.update_fence(&fence).expect("an update");
                blit.end_encoding();
                updater.commit().expect("a commit");
                let waiter = wait(&b, &written, &copy, &fence, None);
                match held {
                    "an event B signals" => {
                        waiter.commit().expect("a commit");
                        let signal = b.command_buffer().expect("a command buffer");
                        (signal.encode_signal_event(event.as_event(), 1)).expect("a signal");
                        run(name, &signal);
                        finished(name, &waiter);
                        assert_eq!(waiter.error(), None, "{name}");
                    }
                    _ => {
                        run(name, &waiter);
                        assert_eq!(
                            updater.status(),
                            CommandBufferStatus::Committed,
                            "{name}: held at {held}, the update waits"
                        );
                    }
                }
                assert_eq!(word(&copy), 0, "{name}: held at {held}, the wait ran first");
                match held {
                    "an event" => event.set_signaled_value(1),
                    "an enqueue" => enqueued.commit().expect("a commit"),
                    _ => {}
                }
                finished(name, &updater);
                assert_eq!(
                    (updater.error(), word(&written)),
                    (None, 0x5a5a_5a5a),
                    "{name}: held at {held}, the update ran once let go"
                );
            }
            finished(name, &enqueued);
        });
    }
}

//! A lost device's fault report keeps the driver's addresses as reported, the instruction pointers
//! apart from the accesses, each list in the driver's order, and places them among the runtime's
//! ranges. A queue's record keeps its last commits, each with the first and last states it set.
//! Under a device cfg, the report names each queue's last command buffers and the pipeline states
//! they set, and the device's own read names them too, after a loss without a fault report.

use crate::fault::{
    split, Binds, FaultAddress, RangeKind, Recent, Spans, BINDS_KEPT, FREED, RECENT,
};
use crate::{BlockId, BoundState};
use ash::vk::{self, DeviceFaultAddressInfoEXT, DeviceFaultAddressTypeEXT as Kind, Handle};

#[test]
fn instruction_pointers_stay_apart_from_accesses_as_reported() {
    let at = |kind, address, precision| FaultAddress {
        kind,
        address,
        precision,
    };
    // An RTX 3090's report of a read through a freed buffer's address (job m3-max-62203), and a
    // write after it.
    let reported = [
        at(Kind::INSTRUCTION_POINTER_FAULT, 0xdefdfeb950, 0x10),
        at(Kind::READ_INVALID, 0xdef63a3000, 0x1000),
        at(Kind::WRITE_INVALID, 0xdef63a5123, 0x1000),
    ];
    let infos = reported.map(|a| DeviceFaultAddressInfoEXT {
        address_type: a.kind,
        reported_address: a.address,
        address_precision: a.precision,
    });
    let (accesses, instructions) = split(&infos);
    assert_eq!(
        accesses,
        reported[1..],
        "the accesses, in order, as reported"
    );
    assert_eq!(
        instructions,
        reported[..1],
        "the instruction pointer, as reported"
    );
}

/// Two opaque handles' surface allocations, blocks of no buffer and address 0, are not noted: an
/// address in their first bytes lies in no range, and a later range is placed as noted.
#[test]
fn a_block_of_no_buffer_is_placed_nowhere() {
    let spans = Spans::default();
    spans.made(
        vk::Buffer::null(),
        0,
        0x180_0000,
        RangeKind::Export(BlockId(1)),
    );
    spans.made(
        vk::Buffer::null(),
        0,
        0x260_0000,
        RangeKind::Export(BlockId(2)),
    );
    spans.made(
        vk::Buffer::from_raw(7),
        0x4000_0000,
        0x10_0000,
        RangeKind::Import,
    );
    let place = spans.place(
        &FaultAddress {
            kind: Kind::READ_INVALID,
            address: 0x10_0000,
            precision: 0x1000,
        },
        0,
    );
    assert_eq!(
        (place.holders.len(), place.below),
        (0, None),
        "no range at address 0"
    );
    assert_eq!(
        place.above.map(|range| (range.kind, range.address)),
        Some((RangeKind::Import, 0x4000_0000)),
        "the import above"
    );
    spans.freed(vk::Buffer::null(), 0, None);
    assert!(spans.freed_kept().is_empty(), "nothing of no buffer freed");
}

/// The device's book of its ranges keeps the last [`FREED`] freed, the oldest dropped first, and
/// places an address among the ranges that meet its bytes, the live ones first, then the freed
/// ones newest first, with the nearest range wholly below and wholly above them.
#[test]
fn an_address_is_placed_among_the_live_and_the_last_freed_ranges() {
    const MIB: u64 = 1 << 20;
    const BASE: u64 = 0x1000_0000;
    let spans = Spans::default();
    let buffer = vk::Buffer::from_raw;
    // Three past the bound, each of 1 MiB at its own address, freed with 2 in flight.
    let made = FREED as u64 + 3;
    for n in 0..made {
        spans.made(buffer(n + 1), BASE + n * MIB, MIB, RangeKind::Import);
        spans.freed(buffer(n + 1), 2, None);
    }
    let kept = spans.freed_kept();
    assert_eq!(kept.len(), FREED, "the freed ranges kept, at the bound");
    assert_eq!(kept[0].address, BASE + 3 * MIB, "the oldest three dropped");
    // A live range over the newest freed one's bytes, and one far above.
    let newest = BASE + (made - 1) * MIB;
    spans.made(buffer(made + 1), newest, 2 * MIB, RangeKind::RingBlock);
    spans.made(
        buffer(made + 2),
        0x9000_0000,
        MIB,
        RangeKind::Export(BlockId(9)),
    );
    spans.freed(buffer(made + 100), 0, None);
    let at = |address, precision| FaultAddress {
        kind: Kind::READ_INVALID,
        address,
        precision,
    };
    let place = spans.place(&at(newest + 0x1234, 0x1000), 0);
    let holders: Vec<_> = (place.holders.iter())
        .map(|range| (range.kind, range.address, range.freed.map(|f| f.in_flight)))
        .collect();
    assert_eq!(
        holders,
        [
            (RangeKind::RingBlock, newest, None),
            (RangeKind::Import, newest, Some(2)),
        ],
        "the live range, then the freed one"
    );
    let below = place
        .below
        .map(|range| (range.address, range.freed.is_some()));
    assert_eq!(below, Some((newest - MIB, true)), "the freed one below");
    let above = place.above.map(|range| (range.kind, range.freed));
    assert_eq!(
        above,
        Some((RangeKind::Export(BlockId(9)), None)),
        "the live one above, by its block's number"
    );
    let line = place.to_string();
    assert!(
        line.starts_with(&format!(
            "{:#x}: in parameter ring block [{newest:#x}, +0x200000) made ",
            newest + 0x1234
        )),
        "{line}"
    );
    assert!(
        line.contains(", freed 0.000 s before with 2 command buffers in flight;"),
        "{line}"
    );
    assert!(
        line.contains("; nearest above: export block 9 [0x90000000, +0x100000) made "),
        "{line}"
    );
    let outside = spans.place(&at(0x100, 0), 0);
    assert_eq!(
        (outside.precision, outside.holders.len(), outside.below),
        (1, 0, None),
        "no range meets it, and none lies below"
    );
    assert_eq!(
        outside.above.map(|range| range.address),
        Some(BASE + 3 * MIB),
        "the oldest kept lies above"
    );
    assert!(
        (outside.to_string())
            .starts_with("0x100: in none of the runtime's ranges; nearest above: import"),
        "{outside}"
    );
}

/// A queue's record keeps its last [`RECENT`] commits, oldest dropped first, each with how many
/// states it set, the first [`BINDS_KEPT`] and the last [`BINDS_KEPT`] after them, each by its
/// kind. A retirement marks its own commit only: a slot an earlier commit retired in reads as not
/// retired once a later commit takes it.
#[test]
fn a_queue_keeps_its_last_commits_with_their_first_and_last_states() {
    let recent = Recent::default();
    let commits = RECENT as u64 + 3;
    let mut marks = Vec::new();
    for n in 0..commits {
        let binds = Binds::default();
        for tag in 0..n {
            binds.set(tag, tag % 3 == 0);
        }
        marks.push(recent.committed(0x100 + n, 1_000 + n, &binds));
    }
    // In the queue's order, all but the last two.
    for &mark in &marks[..marks.len() - 2] {
        recent.retired(mark);
    }
    recent.retired(0);
    let mut read = Vec::new();
    recent.read(7, 2_000, &mut read);
    read.sort_by_key(|(mark, _)| *mark);
    let state = |tag: u64| match tag % 3 {
        0 => BoundState::Render(tag),
        _ => BoundState::Compute(tag),
    };
    let kept = BINDS_KEPT as u64;
    let want: Vec<_> = (commits - RECENT as u64..commits)
        .map(|n| {
            let first: Vec<_> = (0..n.min(kept)).map(state).collect();
            let last: Vec<_> = (kept.max(n.saturating_sub(kept))..n).map(state).collect();
            (
                7,
                0x100 + n,
                1_000 + n,
                n < commits - 2,
                n,
                first,
                last,
                2_000,
            )
        })
        .collect();
    let got: Vec<_> = (read.iter())
        .map(|(_, cb)| {
            let c = cb.clone();
            (
                c.queue,
                c.tag,
                c.committed,
                c.retired,
                c.binds,
                c.first,
                c.last,
                c.at,
            )
        })
        .collect();
    assert_eq!(got, want);
    let last = read.last().expect("the last commit").1.to_string();
    assert_eq!(
        last,
        "command buffer 0x10a of queue 7, committed 0.000 s before, not retired; 10 pipeline \
         states set; first render 0x0, compute 0x1, compute 0x2, render 0x3; last render 0x6, \
         compute 0x7, compute 0x8, render 0x9"
    );
}

/// Under a device cfg, on every device of the cfg's kind: the fault report's record of each
/// queue's last command buffers, read as the report reads it and as the device's own read does.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::fault::{recent, BINDS_KEPT, RECENT};
    use crate::tests::command::on_device::{each_device, finished, shared_event, Arena};
    use crate::tests::compute::on_device::step;
    use crate::tests::draw::on_device::{descriptor, examples, pass, run, state, target};
    use crate::tests::labels::Label;
    use crate::{BoundState, CommandBufferError, DeviceLoss, DispatchType, PixelFormat};
    use crate::{RecentCommandBuffer, TextureUsage};
    use ash::vk;

    /// The binds the record keeps of `set`, the states set in order: the first [`BINDS_KEPT`],
    /// then the last [`BINDS_KEPT`] of those after them.
    fn kept(set: &[BoundState]) -> (Vec<BoundState>, Vec<BoundState>) {
        let first = set.len().min(BINDS_KEPT);
        let last = first.max(set.len().saturating_sub(BINDS_KEPT));
        (set[..first].to_vec(), set[last..].to_vec())
    }

    /// What a test compares of one command buffer the record names.
    fn seen(cb: &RecentCommandBuffer) -> (u64, u64, Vec<BoundState>, Vec<BoundState>, bool) {
        (
            cb.tag,
            cb.binds,
            cb.first.clone(),
            cb.last.clone(),
            cb.retired,
        )
    }

    /// Each queue keeps its last [`RECENT`] command buffers committed, each by its tag, its commit
    /// time and whether it retired, with the pipeline states its encoders set (by kind and tag;
    /// the same state set again is no bind): how many, the first [`BINDS_KEPT`] and the last
    /// [`BINDS_KEPT`] after them. A command buffer held at an event wait is not retired until the
    /// wait is met. A commit after a loss, which ends at once, is not recorded.
    #[test]
    fn each_queue_names_its_last_command_buffers_and_the_states_they_set() {
        each_device(Label::FaultRecent, |name, _, device| {
            let mut arena = Arena::new(&device);
            let x = arena.buffer();
            let states = [step(&device), step(&device), step(&device)];
            for (at, state) in states.iter().enumerate() {
                state.set_tag(0xa + at as u64);
            }
            let queue = device.new_command_queue(16).expect("a queue");
            let other = device.new_command_queue(4).expect("a queue");
            // Two past the ring, the i-th setting i + 2 states, each another than the one before.
            let mut expected = Vec::new();
            for i in 0..RECENT as u64 + 2 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                command_buffer.set_tag(0x100 + i);
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_buffer(Some(&x), 0, 0).expect("a buffer");
                let mut set = Vec::new();
                for j in 0..i as usize + 2 {
                    let at = j % states.len();
                    for _ in 0..2 {
                        (encoder.set_compute_pipeline_state(&states[at])).expect("a state");
                    }
                    (encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])).expect("a dispatch");
                    set.push(BoundState::Compute(0xa + at as u64));
                }
                encoder.end_encoding();
                run(name, &command_buffer);
                expected.push((0x100 + i, set));
            }
            // A render state and a compute state on the other queue, where `llvm-as` assembles
            // the render fixture.
            let mut want = Vec::new();
            let drawn = examples().map(|library| {
                let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
                let drawn = state(name, &device, &d);
                drawn.set_tag(0xd);
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = other.command_buffer().expect("a command buffer");
                command_buffer.set_tag(0x200);
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (encoder.set_render_pipeline_state(&drawn)).expect("a state");
                encoder.end_encoding();
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                (encoder.set_compute_pipeline_state(&states[0])).expect("a state");
                encoder.end_encoding();
                run(name, &command_buffer);
                let first = vec![BoundState::Render(0xd), BoundState::Compute(0xa)];
                want.push((0x200, 2, first, Vec::new(), true));
                (drawn, color)
            });
            // Held at a wait for a value not yet set.
            let event = shared_event(&device);
            let held = other.command_buffer().expect("a command buffer");
            held.set_tag(0x201);
            held.encode_wait_for_event(event.as_event(), 1)
                .expect("a wait");
            let mut encoder =
                (held.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_buffer(Some(&x), 0, 0).expect("a buffer");
            (encoder.set_compute_pipeline_state(&states[1])).expect("a state");
            (encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])).expect("a dispatch");
            encoder.end_encoding();
            held.commit().expect("a commit");
            want.push((0x201, 1, vec![BoundState::Compute(0xb)], Vec::new(), false));

            let report = recent(device.core());
            for cb in &report {
                println!("{name}: {cb}");
            }
            let of = |high: u64| -> Vec<&RecentCommandBuffer> {
                (report.iter()).filter(|cb| cb.tag >> 8 == high).collect()
            };
            let (first, second) = (of(1), of(2));
            assert_eq!(
                report.len(),
                first.len() + second.len(),
                "{name}: {report:?}"
            );
            assert_eq!(first.len(), RECENT, "{name}: the queue's last {RECENT}");
            let named: Vec<_> = first.iter().map(|cb| seen(cb)).collect();
            let want_first: Vec<_> = (expected[2..].iter())
                .map(|(tag, set)| {
                    let (head, tail) = kept(set);
                    (*tag, set.len() as u64, head, tail, true)
                })
                .collect();
            assert_eq!(named, want_first, "{name}: the first queue");
            let named: Vec<_> = second.iter().map(|cb| seen(cb)).collect();
            assert_eq!(named, want, "{name}: the other queue");
            assert!(
                first.iter().all(|cb| cb.queue == first[0].queue)
                    && second.iter().all(|cb| cb.queue == second[0].queue)
                    && first[0].queue != second[0].queue,
                "{name}: each queue's own number: {report:?}"
            );
            assert!(
                (report.windows(2)).all(|pair| pair[0].committed <= pair[1].committed),
                "{name}: in commit order: {report:?}"
            );
            let line = report.last().expect("the held one").to_string();
            assert!(
                line.starts_with("command buffer 0x201 of queue ") && line.contains("not retired"),
                "{name}: {line}"
            );

            event.set_signaled_value(1);
            finished(name, &held);
            assert!(
                recent(device.core()).iter().all(|cb| cb.retired),
                "{name}: each retired"
            );
            device.report_loss(DeviceLoss {
                call: "vkQueuePresentKHR",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            });
            let late = queue.command_buffer().expect("a command buffer");
            late.set_tag(0x300);
            late.commit().expect("a commit");
            finished(name, &late);
            assert_eq!(
                late.error(),
                Some(CommandBufferError::DeviceLost { in_flight: false }),
                "{name}"
            );
            assert!(
                recent(device.core()).iter().all(|cb| cb.tag != 0x300),
                "{name}: a commit after the loss is not recorded"
            );
            drop((
                drawn, states, x, arena, event, held, late, queue, other, device,
            ));
        });
    }

    /// Each type's tag reads back what it or any clone of it was given, 0 until then. The
    /// device's own read of its record names each queue's last command buffers committed by
    /// their tags and the states they set, before any loss and after a loss whose report carries
    /// no fault report, as every loss does on a device without `VK_EXT_device_fault`: then it
    /// names those committed up to the loss, and none after it.
    #[test]
    fn a_device_names_its_last_command_buffers_after_a_loss_without_a_fault_report() {
        each_device(Label::FaultRecentRead, |name, _, device| {
            let mut arena = Arena::new(&device);
            let x = arena.buffer();
            let compute = step(&device);
            assert_eq!(
                compute.tag(),
                0,
                "{name}: a compute state's tag until given"
            );
            compute.clone().set_tag(0xc0);
            assert_eq!(
                (compute.tag(), compute.clone().tag()),
                (0xc0, 0xc0),
                "{name}"
            );
            let queue = device.new_command_queue(4).expect("a queue");
            assert_eq!(
                device.recent_command_buffers(),
                Vec::new(),
                "{name}: none yet"
            );

            let first = queue.command_buffer().expect("a command buffer");
            assert_eq!(first.tag(), 0, "{name}: a command buffer's tag until given");
            first.clone().set_tag(0x400);
            assert_eq!((first.tag(), first.clone().tag()), (0x400, 0x400), "{name}");
            let mut encoder =
                (first.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_buffer(Some(&x), 0, 0).expect("a buffer");
            (encoder.set_compute_pipeline_state(&compute)).expect("a state");
            (encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])).expect("a dispatch");
            encoder.end_encoding();
            run(name, &first);
            let mut want = vec![(0x400, 1, vec![BoundState::Compute(0xc0)], Vec::new(), true)];
            // A render state, where `llvm-as` assembles the render fixture.
            let drawn = examples().map(|library| {
                let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
                let drawn = state(name, &device, &d);
                assert_eq!(drawn.tag(), 0, "{name}: a render state's tag until given");
                drawn.clone().set_tag(0xd0);
                assert_eq!((drawn.tag(), drawn.clone().tag()), (0xd0, 0xd0), "{name}");
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                command_buffer.set_tag(0x401);
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (encoder.set_render_pipeline_state(&drawn)).expect("a state");
                encoder.end_encoding();
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                (encoder.set_compute_pipeline_state(&compute)).expect("a state");
                encoder.end_encoding();
                run(name, &command_buffer);
                let set = vec![BoundState::Render(0xd0), BoundState::Compute(0xc0)];
                want.push((0x401, 2, set, Vec::new(), true));
                (drawn, color)
            });
            let named: Vec<_> = device.recent_command_buffers().iter().map(seen).collect();
            assert_eq!(named, want, "{name}: before the loss");

            device.report_loss(DeviceLoss {
                call: "vkQueuePresentKHR",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            });
            let loss = device.loss().expect("the loss");
            assert!(loss.fault.is_none(), "{name}: no fault report: {loss:?}");
            let late = queue.command_buffer().expect("a command buffer");
            late.set_tag(0x402);
            late.commit().expect("a commit");
            finished(name, &late);
            let report = device.recent_command_buffers();
            for cb in &report {
                println!("{name}: after the loss: {cb}");
            }
            let named: Vec<_> = report.iter().map(seen).collect();
            assert_eq!(named, want, "{name}: after the loss");
            let line = report[0].to_string();
            assert!(
                line.starts_with("command buffer 0x400 of queue ")
                    && line.ends_with("1 pipeline states set; first compute 0xc0"),
                "{name}: {line}"
            );
            drop((drawn, compute, x, arena, first, late, queue, device));
        });
    }
}

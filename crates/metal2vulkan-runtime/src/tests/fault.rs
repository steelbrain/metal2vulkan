//! A lost device's fault report keeps the driver's addresses as reported, the instruction pointers
//! apart from the accesses, each list in the driver's order, and places them among the runtime's
//! ranges. A queue's record keeps its last commits, each with the first and last states it set,
//! and how each retired: completed, or ended with its error. A lost device's timing names its
//! last completion before the loss. Under a device cfg, the report names each queue's last command
//! buffers and the pipeline states they set, each piece of a cut pass its own, and the device's own
//! read names them too, after a loss without a fault report; at a loss the record says how each
//! command buffer ended, and the device's timing names the completion thread's last completion and
//! the command buffers then in flight.

use crate::fault::{
    split, Binds, FaultAddress, RangeKind, Recent, Spans, BINDS_KEPT, FREED, RECENT,
};
use crate::{BlockId, BoundState, CommandBufferError, LossMetBy, LossTiming};
use crate::{FaultRange, HeldKernel, HeldPipeline, PipelineCreation, PipelinePart, RangeFreed};
use crate::{GpuProgress, UnfinishedCommandBuffer};
use ash::vk::{self, DeviceFaultAddressInfoEXT, DeviceFaultAddressTypeEXT as Kind, Handle};
use metal2vulkan::cache::SEMANTICS_VERSION;
use metal2vulkan::pipeline::KernelBuffers;

#[test]
fn instruction_pointers_stay_apart_from_accesses_as_reported() {
    let at = |kind, address, precision| FaultAddress {
        kind,
        address,
        precision,
    };
    // An RTX 3090's report of a read through a freed buffer's address, and a write after it.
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
/// kind. A retirement marks its own commit only, with its error: a slot an earlier commit retired
/// in, with an error or none, reads as not retired and with no error once a later commit takes it.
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
    // In the queue's order, all but the last two, every other one ended.
    let ended = |n: u64| (n % 2 == 1).then_some(CommandBufferError::NotRun);
    for (n, &mark) in (0..).zip(&marks[..marks.len() - 2]) {
        recent.retired(mark, ended(n));
    }
    recent.retired(0, Some(CommandBufferError::OutOfMemory));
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
            let retired = n < commits - 2;
            (
                7,
                0x100 + n,
                1_000 + n,
                retired,
                ended(n).filter(|_| retired),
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
                c.error,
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

/// A retirement keeps its error, each of [`CommandBufferError`]'s: read back, each command buffer
/// retired with the error it ended with, None where it completed, and its line says "completed"
/// or "ended" with the error. One not retired has none, and its line says so.
#[test]
fn a_retirement_keeps_the_error_it_ended_with() {
    let recent = Recent::default();
    let errors = [
        None,
        Some(CommandBufferError::DeviceLost { in_flight: false }),
        Some(CommandBufferError::DeviceLost { in_flight: true }),
        Some(CommandBufferError::NotRun),
        Some(CommandBufferError::InvalidResource),
        Some(CommandBufferError::OutOfMemory),
    ];
    let mut want = Vec::new();
    for (n, error) in (0..).zip(errors) {
        let mark = recent.committed(0x600 + n, 1_000, &Binds::default());
        recent.retired(mark, error);
        want.push((0x600 + n, true, error));
    }
    recent.committed(0x6ff, 1_000, &Binds::default());
    want.push((0x6ff, false, None));
    assert!(want.len() <= RECENT, "every commit kept");
    let mut read = Vec::new();
    recent.read(1, 1_000, &mut read);
    read.sort_by_key(|(mark, _)| *mark);
    let got: Vec<_> = (read.iter())
        .map(|(_, cb)| (cb.tag, cb.retired, cb.error))
        .collect();
    assert_eq!(got, want);
    let lines: Vec<String> = read.iter().map(|(_, cb)| cb.to_string()).collect();
    let line = |tag: &str, how: &str| {
        format!(
            "command buffer {tag} of queue 1, committed 0.000 s before, {how}; 0 pipeline states \
             set"
        )
    };
    let hows = [
        "completed",
        "ended DeviceLost { in_flight: false }",
        "ended DeviceLost { in_flight: true }",
        "ended NotRun",
        "ended InvalidResource",
        "ended OutOfMemory",
        "not retired",
    ];
    let tags = [
        "0x600", "0x601", "0x602", "0x603", "0x604", "0x605", "0x6ff",
    ];
    let want: Vec<String> = (tags.iter().zip(hows))
        .map(|(tag, how)| line(tag, how))
        .collect();
    assert_eq!(lines, want);
}

/// A lost device's timing says how long before the loss the completion thread last saw a
/// completion, in seconds to the millisecond, and how many command buffers were then in flight,
/// or that it saw none; how long the failing call was in the driver, to the microsecond, and,
/// for a `vkQueueSubmit2`, whether a free of the runtime's ran beside it, or that the runtime did
/// not time it; the frees in flight; and each range freed in the second before the loss, oldest
/// first, its ages counted back from the loss, or that none was.
#[test]
fn a_loss_timing_names_the_last_completion_the_failing_call_and_the_frees_before_the_loss() {
    let range = |kind, address, made, at, waited_for| FaultRange {
        kind,
        address,
        len: 0x10000,
        made,
        freed: Some(RangeFreed {
            at,
            in_flight: 2,
            waited_for,
        }),
    };
    let held = |state, creations| HeldPipeline {
        state: Some(state),
        functions: [None; 3],
        kernel: None,
        creations,
    };
    let mut buffers = KernelBuffers::default();
    (buffers.read_only, buffers.written, buffers.reloaded) = (4, 3, 1);
    let kernel = HeldPipeline {
        kernel: Some(HeldKernel {
            buffers,
            bound: true,
        }),
        ..held(BoundState::Compute(0x7), Vec::new())
    };
    let made = |part, began, cache_hit: Option<bool>| PipelineCreation {
        part,
        began,
        nanos: 17_400_000,
        in_flight: 2,
        cache_hit,
        thread: cache_hit.map(|_| "worker-1".to_owned()),
    };
    let seen = LossTiming {
        at: 7_000_000_000,
        met_by: LossMetBy::SubmitThread,
        last_completion: Some(4_655_000_000),
        in_flight: 3,
        call_nanos: Some(125_000),
        call_met_free: Some(true),
        frees_in_flight: 1,
        freed: vec![
            range(
                RangeKind::Import,
                0x4000_0000,
                6_000_000_000,
                6_500_000_000,
                None,
            ),
            range(
                RangeKind::Export(BlockId(4)),
                0x5000_0000,
                1_000_000_000,
                6_880_000_000,
                Some(17),
            ),
        ],
        unfinished: vec![
            UnfinishedCommandBuffer {
                tag: 0x13,
                queue: 2,
                committed: 6_000_000_000,
                progress: GpuProgress::Begun,
                pipelines: vec![
                    kernel.clone(),
                    held(
                        BoundState::Render(0x2a),
                        vec![
                            made(PipelinePart::Library, 5_900_000_000, Some(false)),
                            made(PipelinePart::Link, 5_950_000_000, None),
                        ],
                    ),
                ],
            },
            UnfinishedCommandBuffer {
                tag: 0,
                queue: 1,
                committed: 6_250_000_000,
                progress: GpuProgress::NotBegun,
                pipelines: Vec::new(),
            },
        ],
        pipelines_destroyed: vec![5_000_000_000, 6_500_000_000],
    };
    assert_eq!(
        seen.to_string(),
        "the completion thread last saw a completion 2.345 s before the loss, with 3 command \
         buffers in flight then; the submit thread met the loss; the failing call returned it \
         after 0.000125 s in the driver, \
         while a free of the runtime's ran; 1 frees in flight at the loss; 2 ranges freed from \
         1 s before the last completion on, oldest first: import [0x40000000, +0x10000) made 1.000 s before, \
         freed 0.500 s before with 2 command buffers in flight; export block 4 [0x50000000, \
         +0x10000) made 6.000 s before, freed 0.120 s before with 2 command buffers \
         in flight, after command buffer 17 retired; 2 command buffers in flight at the loss, \
         oldest first: 0x13 of queue 2, committed 1.000 s before, begun and not ended, 2 pipelines, last made: render \
         0x2a (link 1.050 s before in 0.017400 s, beside 2 others, on a thread without a name; library 1.100 s \
         before in 0.017400 s, compiled, beside 2 others, on worker-1); 0x0 of queue 1, committed 0.750 s before, \
         not begun, 0 pipelines; 1 kernels in flight, of translator VERSION: compute 0x7 [7 buffers bound, 4 read only, \
         3 written, 1 loaded again after a store]; the last pipelines destroyed 2.000 s, 0.500 s before"
            .replace(
                "VERSION",
                &format!("{}/{SEMANTICS_VERSION}", env!("CARGO_PKG_VERSION"))
            )
    );
    for (progress, said) in [
        (GpuProgress::Ended, "ended"),
        (
            GpuProgress::Refused(vk::Result::ERROR_DEVICE_LOST),
            "the driver gave no timestamps (ERROR_DEVICE_LOST)",
        ),
        (GpuProgress::Untimed, "without timestamps"),
    ] {
        assert_eq!(progress.to_string(), said);
    }
    let waited = LossTiming {
        met_by: LossMetBy::CompletionThread,
        call_nanos: Some(2_000_100_000),
        call_met_free: None,
        frees_in_flight: 0,
        freed: Vec::new(),
        unfinished: Vec::new(),
        pipelines_destroyed: Vec::new(),
        ..seen.clone()
    };
    assert_eq!(
        waited.to_string(),
        "the completion thread last saw a completion 2.345 s before the loss, with 3 command \
         buffers in flight then; the completion thread met the loss; the failing call returned it \
         after 2.000100 s in the driver; 0 \
         frees in flight at the loss; no range freed from 1 s before the last completion on; no \
         command buffer in flight at the loss; no pipeline destroyed"
    );
    let none = LossTiming {
        at: 7_000_000_000,
        met_by: LossMetBy::Consumer,
        last_completion: None,
        in_flight: 0,
        call_nanos: None,
        call_met_free: None,
        frees_in_flight: 0,
        freed: Vec::new(),
        unfinished: Vec::new(),
        pipelines_destroyed: Vec::new(),
    };
    assert_eq!(
        none.to_string(),
        "the completion thread saw no completion before the loss; the consumer reported the \
         loss; the runtime did not time the \
         failing call; 0 frees in flight at the loss; no range freed from 1 s before the loss on; \
         no command buffer in flight at the loss; no pipeline destroyed"
    );
}

/// A loss names each kernel in flight once, whatever command buffers hold it and whichever variant
/// of it ran, with how it uses its buffers; the first 32 of them, and how many more there are; and
/// nothing of kernels where no command buffer in flight holds one.
#[test]
fn a_loss_timing_names_each_kernel_in_flight_once() {
    let mut buffers = KernelBuffers::default();
    (buffers.read_only, buffers.written, buffers.reloaded) = (1, 2, 0);
    let of = |state, function, bound| HeldPipeline {
        state,
        functions: [Some([function; 32]), None, None],
        kernel: Some(HeldKernel { buffers, bound }),
        creations: Vec::new(),
    };
    let render = HeldPipeline {
        kernel: None,
        ..of(Some(BoundState::Render(0x2a)), 9, true)
    };
    let holding = |pipelines| UnfinishedCommandBuffer {
        tag: 0,
        queue: 1,
        committed: 0,
        progress: GpuProgress::Begun,
        pipelines,
    };
    let line = |unfinished| {
        let timing = LossTiming {
            at: 0,
            met_by: LossMetBy::Consumer,
            last_completion: None,
            in_flight: 0,
            call_nanos: None,
            call_met_free: None,
            frees_in_flight: 0,
            freed: Vec::new(),
            unfinished,
            pipelines_destroyed: Vec::new(),
        };
        let line = timing.to_string();
        let end = line
            .strip_suffix("; no pipeline destroyed")
            .expect("the end");
        end.split_once(" kernels in flight, ")
            .map(|(before, kernels)| {
                let count = before.rsplit("; ").next().expect("the count");
                format!("{count}: {kernels}")
            })
    };
    assert_eq!(line(vec![holding(vec![render.clone()])]), None);

    let version = format!(
        "of translator {}/{SEMANTICS_VERSION}: ",
        env!("CARGO_PKG_VERSION")
    );
    let compute = |tag, function, bound| of(Some(BoundState::Compute(tag)), function, bound);
    let twice = vec![
        holding(vec![render, compute(1, 1, true), of(None, 1, true)]),
        holding(vec![
            compute(1, 1, true),
            compute(1, 2, false),
            of(None, 3, true),
        ]),
    ];
    let bound = "[3 buffers bound, 1 read only, 2 written, 0 loaded again after a store]";
    let address = bound.replace("bound", "by address");
    assert_eq!(
        line(twice),
        Some(format!(
            "3: {version}compute 0x1 {bound}, compute 0x1 {address}, a kernel's variant {bound}"
        ))
    );

    let many = (0..40).map(|n| compute(n, 1, true)).collect();
    let many = line(vec![holding(many)]).expect("kernels");
    assert!(many.starts_with("40: "), "{many}");
    assert!(
        many.ends_with(&format!("compute 0x1f {bound}, and 8 more")),
        "{many}"
    );

    buffers.loaded_pointers = true;
    let loaded = HeldKernel {
        buffers,
        bound: false,
    };
    assert_eq!(
        loaded.to_string(),
        "3 buffers by address, 1 read only, 2 written, 0 loaded again after a store, and memory by \
         loaded pointers"
    );
}

/// The book's freed ranges since a host time are those whose free came at it or later, oldest
/// first; a live range is none of them.
#[test]
fn the_ranges_freed_since_a_time_are_the_newest_freed() {
    let spans = Spans::default();
    let buffer = vk::Buffer::from_raw;
    for n in 1..=3 {
        spans.made(buffer(n), n << 20, 1 << 20, RangeKind::Import);
    }
    spans.freed(buffer(1), 0, None);
    let since = crate::host_time();
    spans.freed(buffer(2), 1, None);
    let freed = spans.freed_since(since);
    assert_eq!(
        freed.iter().map(|range| range.address).collect::<Vec<_>>(),
        [2 << 20],
        "the one freed since, not the one freed before it or the live one"
    );
    assert_eq!(spans.freed_since(0).len(), 2, "both freed since 0");
}

/// Under a device cfg, on every device of the cfg's kind: the fault report's record of each
/// queue's last command buffers, read as the report reads it and as the device's own read does.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::fault::{recent, RangeKind, BINDS_KEPT, RECENT, TRAIL};
    use crate::memory::GateAt;
    use crate::tests::allocation_retries::HeldFrees;
    use crate::tests::command::on_device::{
        each_device, fill, finished, ran, shared_event, within, Arena, Busy, PATIENCE,
    };
    use crate::tests::compute::on_device::step;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::draw::on_device::{descriptor, examples, pass, state, target};
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::skips::skipped;
    use crate::{host_time, BoundState, CommandBufferError, DeviceLoss, DispatchType};
    use crate::{
        Buffer, CommandBuffer, ComputePipelineState, GpuProgress, LossMetBy, PipelinePart,
    };
    use crate::{
        ComputePipelineDescriptor, DeviceOptions, FunctionDescriptor, Gauges, Library, StageSource,
    };
    use crate::{Device, TextureUsage};
    use crate::{PassCut, PixelFormat, RecentCommandBuffer};
    use ash::vk;
    use metal2vulkan::cache::SEMANTICS_VERSION;
    use metal2vulkan_devtools::llvm_assemble_text;
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    /// Waits up to [`PATIENCE`] for `done`; past it, fails naming `what` and what the submit and
    /// completion threads hold.
    fn waited(name: &str, device: &Device, what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + PATIENCE;
        while !done() {
            if Instant::now() >= deadline {
                let core = device.core();
                panic!(
                    "{name}: timed out waiting for {what}; the submit thread: {}; the completion \
                     thread: {}",
                    core.work.stall(),
                    core.done.stall(core)
                );
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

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
        each_device(|name, _, device| {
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
                ran(name, &command_buffer);
                expected.push((0x100 + i, set));
            }
            // A render state and a compute state on the other queue.
            let mut want = Vec::new();
            let drawn = {
                let library = examples();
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
                ran(name, &command_buffer);
                let first = vec![BoundState::Render(0xd), BoundState::Compute(0xa)];
                want.push((0x200, 2, first, Vec::new(), true));
                (drawn, color)
            };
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

    /// Each piece of a cut pass (`RenderCommandEncoder::continue_in`) names the state its draws
    /// draw through, the second one though it was set in the first alone.
    #[test]
    fn each_piece_of_a_cut_pass_names_the_state_it_draws_through() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let drawn = state(name, &device, &d);
            drawn.set_tag(0xd);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(2).expect("a queue");
            let pieces = [0x100, 0x101].map(|tag| {
                let piece = queue.command_buffer().expect("a command buffer");
                piece.set_tag(tag);
                piece
            });
            let mut encoder = (pieces[0].render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_render_pipeline_state(&drawn)).expect("a state");
            let answer = encoder.continue_in(&pieces[1]);
            assert!(matches!(answer, Ok(PassCut::Cut)), "{name}: {answer:?}");
            encoder.end_encoding();
            for piece in &pieces {
                ran(name, piece);
            }
            let named: Vec<_> = recent(device.core()).iter().map(seen).collect();
            let want =
                [0x100, 0x101].map(|tag| (tag, 1, vec![BoundState::Render(0xd)], Vec::new(), true));
            assert_eq!(named, want, "{name}: each piece's state");
        });
    }

    /// Each type's tag reads back what it or any clone of it was given, 0 until then. The
    /// device's own read of its record names each queue's last command buffers committed by
    /// their tags and the states they set, before any loss and after a loss whose report carries
    /// no fault report, as every loss does on a device without `VK_EXT_device_fault`: then it
    /// names those committed up to the loss, and none after it.
    #[test]
    fn a_device_names_its_last_command_buffers_after_a_loss_without_a_fault_report() {
        each_device(|name, _, device| {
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
            ran(name, &first);
            let mut want = vec![(0x400, 1, vec![BoundState::Compute(0xc0)], Vec::new(), true)];
            // A render state.
            let drawn = {
                let library = examples();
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
                ran(name, &command_buffer);
                let set = vec![BoundState::Render(0xd0), BoundState::Compute(0xc0)];
                want.push((0x401, 2, set, Vec::new(), true));
                (drawn, color)
            };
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

    /// A command buffer with no GPU work is no completion of the device's. It retires behind its
    /// queue's last work, at that work's progress value. Here the submit thread is held as it hands
    /// it over, until that work has completed and retired: the last completion the loss's timing
    /// names is that work's, not the later end of the one with no work.
    #[test]
    fn a_command_buffer_that_ends_without_work_is_no_last_completion() {
        each_device(|name, _, device| {
            let core = device.core();
            let mut arena = Arena::new(&device);
            let x = arena.buffer();
            let queue = device.new_command_queue(4).expect("a queue");
            let busy = Busy::new(&device);
            let works = queue.command_buffer().expect("a command buffer");
            fill(&works, &x, 1);
            works.commit().expect("a commit");
            waited(
                name,
                &device,
                "the submission of the one that works",
                || core.done.command_buffers_in_flight() == 1,
            );
            let ((arrived, arrives), (go, goes)) = (mpsc::channel(), mpsc::channel::<()>());
            core.pool.gate(GateAt::Ended, (arrived, goes));
            let empty = queue.command_buffer().expect("a command buffer");
            empty.commit().expect("a commit");
            (arrives.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: the submit thread at its gate"));
            busy.open();
            finished(name, &works);
            let completed = host_time();
            go.send(()).expect("the submit thread at its gate");
            finished(name, &empty);
            assert_eq!((works.error(), empty.error()), (None, None), "{name}");
            device.report_loss(DeviceLoss {
                call: "vkQueuePresentKHR",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            });
            let timing = device.loss_timing().expect("the loss's timing");
            println!("{name}: {timing}");
            let last = timing
                .last_completion
                .expect("a completion before the loss");
            assert!(
                last <= completed,
                "{name}: the last completion at {last}, {} ns after the one that worked had retired",
                last - completed
            );
            assert_eq!(timing.in_flight, 0, "{name}: none in flight then");
            drop((busy, works, empty, x, arena, queue, device));
        });
    }

    /// At a loss, the record says how each command buffer retired: the one that completed
    /// before it says so, the one in flight at it ended `DeviceLost` in flight, and the one held at
    /// an event wait ended `DeviceLost` not in flight, each with its error. The device's loss
    /// timing, None before the loss, names the loss's host time, between the host times read
    /// around the report, and the completion thread's last completion before it, between the
    /// first gate's opening and the completion thread's seeing that command buffer's progress
    /// value, with the command buffers then in flight: the one held on the GPU behind a second
    /// gate. The loss comes once the completion thread has seen that value, not once the command
    /// buffer has retired: on lavapipe the round that saw it stays in its read of the timestamps
    /// until the second gate opens.
    #[test]
    fn a_lost_device_names_how_its_command_buffers_ended_and_its_last_completion() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (x, y) = (arena.buffer(), arena.buffer());
            let queue = device.new_command_queue(4).expect("a queue");
            let other = device.new_command_queue(4).expect("a queue");
            assert_eq!(device.loss_timing(), None, "{name}: none before the loss");
            // Each a submission of its own behind a gate of its own, in this order on the GPU's
            // queue: the first gate, the command buffer that completes, the second gate, the one
            // in flight at the loss. Each is waited for until the completion side counts it in
            // flight, the count the loss's timing reads: the metric counts a submission before
            // its `vkQueueSubmit2`, and a first gate opened between the two let the thread see the
            // one complete with the other not yet counted.
            let submitted = |command_buffer: &CommandBuffer, in_flight: u64, what: &str| {
                command_buffer.commit().expect("a commit");
                waited(name, &device, what, || {
                    device.core().done.command_buffers_in_flight() == in_flight
                });
            };
            let first_gate = Busy::new(&device);
            let completed = queue.command_buffer().expect("a command buffer");
            completed.set_tag(0x700);
            fill(&completed, &x, 1);
            submitted(&completed, 1, "the submission of the one that completes");
            let completes_at = device.core().work.progress();
            let second_gate = Busy::new(&device);
            let in_flight = other.command_buffer().expect("a command buffer");
            in_flight.set_tag(0x701);
            fill(&in_flight, &y, 2);
            submitted(
                &in_flight,
                2,
                "the submission of the one in flight at the loss",
            );
            // Held at a wait for a value not yet set.
            let event = shared_event(&device);
            let held = queue.command_buffer().expect("a command buffer");
            held.set_tag(0x702);
            held.encode_wait_for_event(event.as_event(), 1)
                .expect("a wait");
            held.commit().expect("a commit");

            let opened = host_time();
            first_gate.open();
            waited(
                name,
                &device,
                "the one that completes seen complete",
                || device.core().done.completed() >= completes_at,
            );
            let seen = host_time();
            assert_eq!(device.loss_timing(), None, "{name}: none before the loss");
            let reported = host_time();
            device.report_loss(DeviceLoss {
                call: "vkQueuePresentKHR",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            });
            let returned = host_time();
            let timing = device.loss_timing().expect("the loss's timing");
            println!("{name}: {timing}");
            assert!(
                (reported..=returned).contains(&timing.at),
                "{name}: the loss at {} not within the report's {reported}..={returned}",
                timing.at
            );
            let last = timing
                .last_completion
                .expect("a completion before the loss");
            assert!(
                (opened..=seen).contains(&last),
                "{name}: the last completion at {last} not within {opened}..={seen}"
            );
            assert_eq!(
                timing.in_flight, 1,
                "{name}: the one behind the second gate in flight then"
            );
            let line = timing.to_string();
            let head = format!(
                "the completion thread last saw a completion {:.3} s before the loss, with 1 \
                 command buffers in flight then; the consumer reported the loss; the runtime did \
                 not time the failing call; ",
                (timing.at - last) as f64 / 1e9
            );
            assert!(line.starts_with(&head), "{name}: {line}");
            assert_eq!(
                (timing.call_nanos, timing.call_met_free),
                (None, None),
                "{name}: a reported loss's call is not the runtime's to time"
            );

            second_gate.open();
            finished(name, &completed);
            assert_eq!(completed.error(), None, "{name}: completed");
            finished(name, &in_flight);
            finished(name, &held);
            assert_eq!(
                device.loss_timing(),
                Some(timing.clone()),
                "{name}: the timing stays as the loss left it"
            );
            let report = device.recent_command_buffers();
            for cb in &report {
                println!("{name}: after the loss: {cb}");
            }
            let of = |tag: u64| {
                let cb = (report.iter().find(|cb| cb.tag == tag))
                    .unwrap_or_else(|| panic!("{name}: {tag:#x} in the record: {report:?}"));
                (cb.retired, cb.error, cb.to_string())
            };
            for (tag, error, how) in [
                (0x700, None, ", completed; "),
                (
                    0x701,
                    Some(CommandBufferError::DeviceLost { in_flight: true }),
                    ", ended DeviceLost { in_flight: true }; ",
                ),
                (
                    0x702,
                    Some(CommandBufferError::DeviceLost { in_flight: false }),
                    ", ended DeviceLost { in_flight: false }; ",
                ),
            ] {
                let (retired, got, line) = of(tag);
                assert_eq!((retired, got), (true, error), "{name}: {line}");
                assert!(line.contains(how), "{name}: {line}");
            }
            drop((
                first_gate,
                second_gate,
                completed,
                in_flight,
                held,
                event,
                x,
                y,
                arena,
                queue,
                other,
                device,
            ));
        });
    }

    /// A loss names every command buffer in flight at it, however many were committed on its queue
    /// since: here more than a queue's record keeps. They are of two queues, oldest first, each by its tag, its queue and its commit's time,
    /// with each pipeline it holds: the state's tag, and the driver calls that made it, each by
    /// its time and its thread. The one that completed before the loss is not among them. With
    /// them, when pipelines were last destroyed.
    #[test]
    fn a_lost_device_names_each_command_buffer_in_flight_and_how_its_pipelines_were_made() {
        each_device(|name, _, device| {
            const COMMITTED: u64 = RECENT as u64 + 4;
            let mut arena = Arena::new(&device);
            let x = arena.buffer();
            let queues = [(); 2].map(|()| device.new_command_queue(64).expect("a queue"));
            let dispatched = |of: usize, tag: u64, state: &ComputePipelineState| {
                let command_buffer = queues[of].command_buffer().expect("a command buffer");
                command_buffer.set_tag(tag);
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_buffer(Some(&x), 0, 0).expect("a buffer");
                (encoder.set_compute_pipeline_state(state)).expect("a state");
                (encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])).expect("a dispatch");
                encoder.end_encoding();
                command_buffer
            };
            // One pipeline destroyed.
            let before = host_time();
            let gone = step(&device);
            ran(name, &dispatched(0, 0x800, &gone));
            drop(gone);
            waited(name, &device, "a pipeline's free", || {
                !device.core().reaper.pipelines_destroyed().is_empty()
            });
            let destroyed = host_time();
            // One state made on a thread of its own, one on this one.
            let compute = thread::Builder::new()
                .name("the maker".to_owned())
                .spawn({
                    let (device, x) = (device.clone(), x.clone());
                    let queue = queues[0].clone();
                    move || {
                        let state = step(&device);
                        state.set_tag(0xc0);
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut encoder = (command_buffer
                            .compute_command_encoder(DispatchType::Serial))
                        .expect("an encoder");
                        encoder.set_buffer(Some(&x), 0, 0).expect("a buffer");
                        (encoder.set_compute_pipeline_state(&state)).expect("a state");
                        (encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])).expect("a dispatch");
                        encoder.end_encoding();
                        command_buffer.commit().expect("a commit");
                        (command_buffer.wait_until_completed()).expect("a wait");
                        state
                    }
                })
                .expect("a thread")
                .join()
                .expect("the maker");
            let library = examples();
            let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
            let drawn = state(name, &device, &d);
            drawn.set_tag(0xd0);
            drawn
                .finish_pipeline()
                .expect("the render state's pipeline");
            let made = host_time();
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            waited(name, &device, "every one complete", || {
                device.core().done.command_buffers_in_flight() == 0
            });

            let gate = Busy::new(&device);
            let held: Vec<_> = (0..COMMITTED)
                .map(|n| {
                    // The oldest on a queue of its own, then the rest on the other: past a
                    // queue's record.
                    let command_buffer = dispatched(usize::from(n > 0), 0x900 + n, &compute);
                    if n == 0 {
                        let mut encoder = (command_buffer
                            .render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                        (encoder.set_render_pipeline_state(&drawn)).expect("a state");
                        encoder.end_encoding();
                    }
                    command_buffer.commit().expect("a commit");
                    // A queue has room for two at the least; the later ones wait for room.
                    if n < 3 {
                        waited(name, &device, "a submission", || {
                            device.core().done.command_buffers_in_flight() == n + 1
                        });
                    }
                    command_buffer
                })
                .collect();
            let committed = host_time();
            device.report_loss(DeviceLoss {
                call: "vkQueuePresentKHR",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            });
            let timing = device.loss_timing().expect("the loss's timing");
            println!("{name}: {timing}");
            let recorded = device.recent_command_buffers();
            assert!(
                !recorded.iter().any(|cb| cb.tag == 0x901),
                "{name}: the queue's record keeps its last {RECENT}: {recorded:?}"
            );
            let tags: Vec<u64> = timing.unfinished.iter().map(|cb| cb.tag).collect();
            let oldest = (0..tags.len() as u64)
                .map(|n| 0x900 + n)
                .collect::<Vec<_>>();
            assert!(
                tags.len() >= 3 && tags == oldest,
                "{name}: each in flight, oldest first: {tags:x?}"
            );
            let numbers = [0, 1].map(|n: usize| timing.unfinished[n].queue);
            assert_ne!(numbers[0], numbers[1], "{name}: two queues");
            for cb in &timing.unfinished {
                assert!(
                    (made..=committed).contains(&cb.committed),
                    "{name}: {cb:?} committed within {made}..={committed}"
                );
                let kernel = (cb.pipelines.iter())
                    .find(|held| held.state == Some(BoundState::Compute(0xc0)))
                    .unwrap_or_else(|| panic!("{name}: the kernel's state: {cb:?}"));
                assert!(!kernel.creations.is_empty(), "{name}: {cb:?}");
                for call in &kernel.creations {
                    assert_eq!(
                        call.thread.as_deref(),
                        Some("the maker"),
                        "{name}: {call:?}"
                    );
                    assert_eq!(call.part, PipelinePart::Whole, "{name}: {call:?}");
                    assert!(
                        call.began >= destroyed && call.began + call.nanos <= made,
                        "{name}: {call:?} within {destroyed}..={made}"
                    );
                }
            }
            let render = (timing.unfinished[0].pipelines.iter())
                .find(|held| held.state == Some(BoundState::Render(0xd0)))
                .unwrap_or_else(|| panic!("{name}: the render state: {:?}", timing.unfinished[0]));
            assert!(render.functions[0].is_some(), "{name}: {render:?}");
            let libraries = device.core().capabilities.pipeline_libraries;
            let last = render.creations.last().expect("a creation");
            assert_eq!(
                last.part,
                match libraries {
                    true => PipelinePart::Link,
                    false => PipelinePart::Whole,
                },
                "{name}: {render:?}"
            );
            assert_eq!(timing.unfinished[1].pipelines.len(), 1, "{name}: one state");
            assert!(
                (timing.pipelines_destroyed.iter()).any(|at| (before..=destroyed).contains(at)),
                "{name}: {:?} within {before}..={destroyed}",
                timing.pipelines_destroyed
            );

            gate.open();
            for command_buffer in &held {
                finished(name, command_buffer);
            }
            drop((held, gate, compute, drawn, color, x, arena, queues, device));
        });
    }

    /// A kernel that reads its buffer 0, stores to its buffer 1 and loads from there again, and
    /// writes its buffer 2: each thread's own words.
    const AGAIN: &str = r#"; Owned synthetic kernel.
source_filename = "again.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @again(ptr addrspace(2) %c, ptr addrspace(1) %a, ptr addrspace(1) %b, i32 %i) {
  %z = zext i32 %i to i64
  %x = load i32, ptr addrspace(2) %c, align 4
  %at = getelementptr inbounds i32, ptr addrspace(1) %a, i64 %z
  store i32 %x, ptr addrspace(1) %at, align 4
  %far = getelementptr inbounds i32, ptr addrspace(1) %at, i64 32
  %y = load i32, ptr addrspace(1) %far, align 4
  %bt = getelementptr inbounds i32, ptr addrspace(1) %b, i64 %z
  store i32 %y, ptr addrspace(1) %bt, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!20}
!air.language_version = !{!21}
!0 = !{ptr @again, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"c"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// A loss's line names a kernel in flight by its state's tag, with how it uses its buffers, on
    /// a device that compiled the kernel and on one that took it from the cache directory.
    #[test]
    fn a_loss_names_how_each_kernel_in_flight_uses_its_buffers() {
        let library = Library::from_air(&llvm_assemble_text(AGAIN)).expect("the library");
        let function = library.function("again").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let dir = std::env::temp_dir().join(format!("m2v-rt-uses-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            for (round, translated) in [(1, 0), (0, 1)].into_iter().enumerate() {
                let options = DeviceOptions {
                    pipeline_cache_dir: Some(dir.clone()),
                    ..DeviceOptions::default()
                };
                let device = Device::new(physical, options)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let state = (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
                state.set_tag(0xa6);
                let counters = device.counters();
                let metrics = counters.metrics();
                assert_eq!(
                    (metrics.translations, metrics.translations_loaded),
                    translated,
                    "{name}: device {round}'s lowerings"
                );
                let mut arena = Arena::new(&device);
                let buffers = [(); 3].map(|()| arena.buffer());
                let queue = device.new_command_queue(4).expect("a queue");
                let gate = Busy::new(&device);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                for (n, buffer) in (0..).zip(&buffers) {
                    encoder.set_buffer(Some(buffer), 0, n).expect("a buffer");
                }
                (encoder.set_compute_pipeline_state(&state)).expect("a state");
                (encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])).expect("a dispatch");
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                waited(name, &device, "a submission", || {
                    device.core().done.command_buffers_in_flight() == 1
                });
                lost(&device);
                let line = device.loss_timing().expect("the loss's timing").to_string();
                println!("{name}: {line}");
                let bound = !state.inner.compiled.whole.interface.views.is_empty();
                let want = format!(
                    "; 1 kernels in flight, of translator {}/{SEMANTICS_VERSION}: compute 0xa6 [3 \
                     buffers {}, 1 read only, 2 written, 1 loaded again after a store]; ",
                    env!("CARGO_PKG_VERSION"),
                    if bound { "bound" } else { "by address" },
                );
                assert!(line.contains(&want), "{name}: device {round}: {line}");
                gate.open();
                finished(name, &command_buffer);
                drop((command_buffer, gate, state, buffers, arena, queue, device));
                // The teardown ends once the reaper wrote what it was given.
                within("the teardown", || counters.gauges() == Gauges::default());
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A loss the consumer reports of `device`.
    fn lost(device: &Device) {
        device.report_loss(DeviceLoss {
            call: "vkQueuePresentKHR",
            result: vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
    }

    /// How far the GPU had come in each command buffer `device`'s loss names, oldest first.
    fn progress(device: &Device) -> Vec<GpuProgress> {
        let timing = device.loss_timing().expect("the loss's timing");
        (timing.unfinished.iter()).map(|cb| cb.progress).collect()
    }

    /// `count` fills of `x`, each on a queue of its own and handed to the completion side, past
    /// a few that completed, whose timestamp queries they take again.
    fn in_flight(
        name: &str,
        device: &Device,
        x: &Buffer,
        count: u64,
        gate: impl FnOnce(),
    ) -> Vec<CommandBuffer> {
        let queues: Vec<_> = (0..count)
            .map(|_| device.new_command_queue(1).expect("a queue"))
            .collect();
        for queue in &queues {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, x, 1);
            ran(name, &command_buffer);
        }
        waited(name, device, "every one complete", || {
            device.core().done.command_buffers_in_flight() == 0
        });
        gate();
        (queues.iter().zip(1..))
            .map(|(queue, n)| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, x, 2);
                command_buffer.commit().expect("a commit");
                waited(name, device, "a submission", || {
                    device.core().done.command_buffers_in_flight() == n
                });
                command_buffer
            })
            .collect()
    }

    /// Behind a gate, no command buffer in flight at a loss has a timestamp written, though each
    /// takes queries an earlier one wrote: the GPU had begun none of them. A CPU device is not
    /// asked, as its call waits for the gate (`Stands::loss_reads_ask`).
    #[test]
    fn a_loss_says_the_gpu_had_not_begun_what_a_gate_holds() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let x = arena.buffer();
            let mut busy = None;
            let held = in_flight(name, &device, &x, 3, || busy = Some(Busy::new(&device)));
            lost(&device);
            assert_eq!(progress(&device), [GpuProgress::NotBegun; 3], "{name}");
            let met_by = device.loss_timing().map(|timing| timing.met_by);
            assert_eq!(met_by, Some(LossMetBy::Consumer), "{name}");
            drop(busy);
            for command_buffer in &held {
                finished(name, command_buffer);
            }
            println!("loss progress: {name}: not begun behind the gate");
            drop((held, x, arena, device));
        });
    }

    /// Work the GPU ended that the runtime has not yet seen complete has both its timestamps, by
    /// the driver's own answer: the loss says it had ended. Its command buffer ends as lost all the
    /// same.
    #[test]
    fn a_loss_says_the_gpu_had_ended_what_the_runtime_had_not_yet_seen_complete() {
        each_device(|name, _, device| {
            let core = device.core();
            core.stands.loss_reads_ask.store(true, SeqCst);
            let mut arena = Arena::new(&device);
            let x = arena.buffer();
            let mut rounds = None;
            let held = in_flight(name, &device, &x, 2, || {
                rounds = Some(core.done.hold_rounds());
            });
            let submitted = core.work.progress();
            waited(name, &device, "the GPU's end", || {
                crate::complete::reached_by_wait(core, submitted).expect("a wait")
            });
            lost(&device);
            let seen = progress(&device);
            drop(rounds);
            for command_buffer in &held {
                finished(name, command_buffer);
            }
            assert_eq!(seen, [GpuProgress::Ended; 2], "{name}");
            println!("loss progress: {name}: ended and not yet seen complete");
            drop((held, x, arena, device));
        });
    }

    /// Of the command buffers in flight at a loss, the driver says of the first that both its
    /// timestamps are written, of the second its start alone, of the third neither, and refuses the
    /// fourth's read (the tests' stand-in, `Stands::loss_reads`): it gave no timestamps of that
    /// one and of the fifth, for which it is not asked. A later loss changes nothing.
    #[test]
    fn a_loss_tells_the_command_buffer_the_gpu_was_in_from_those_it_had_not_begun() {
        each_device(|name, _, device| {
            let core = device.core();
            let mut arena = Arena::new(&device);
            let x = arena.buffer();
            let mut busy = None;
            let held = in_flight(name, &device, &x, 5, || busy = Some(Busy::new(&device)));
            let refused = vk::Result::ERROR_DEVICE_LOST;
            let answers = [
                Ok((true, true)),
                Ok((true, false)),
                Ok((false, false)),
                Err(refused),
                Ok((true, true)),
            ];
            lock(&core.stands.loss_reads).extend(answers);
            lost(&device);
            let want = [
                GpuProgress::Ended,
                GpuProgress::Begun,
                GpuProgress::NotBegun,
                GpuProgress::Refused(refused),
                GpuProgress::Refused(refused),
            ];
            assert_eq!(progress(&device), want, "{name}");
            let left = lock(&core.stands.loss_reads).len();
            assert_eq!(left, 1, "{name}: the driver is not asked past its refusal");
            lost(&device);
            assert_eq!(progress(&device), want, "{name}: after a later loss");
            let line = device.loss_timing().expect("the loss's timing").to_string();
            assert!(
                line.contains(" before, begun and not ended, ")
                    && line
                        .contains(" before, the driver gave no timestamps (ERROR_DEVICE_LOST), "),
                "{name}: {line}"
            );
            drop(busy);
            for command_buffer in &held {
                finished(name, command_buffer);
            }
            println!("loss progress: {name}: {line}");
            drop((held, x, arena, device));
        });
    }

    /// The seconds a lost device's timing line says its failing call was in the driver, where
    /// it says so.
    fn call_seconds(line: &str) -> Option<f64> {
        let (_, after) = line.split_once("; the failing call returned it after ")?;
        after.split_once(" s in the driver")?.0.parse().ok()
    }

    /// A loss at the submit thread's `vkQueueSubmit2` with no fault report: the call answers an
    /// unknown error (the tests' stand-in, `Stands::fail_submits` and `Stands::submit_result`),
    /// which is tried once, as a call short of memory would wait for the free first, while the
    /// block-maker thread is held inside the `vkFreeMemory` of a host import given back just before
    /// (`SubmitCalls::hold_frees`). The device's loss timing line names the completion thread's
    /// last completion before the loss, how long the failing call was in the driver, that it met
    /// that free, the frees in flight at the loss, and the import's range, by its address and
    /// length, among those freed in the second before the loss.
    #[test]
    fn a_lost_device_s_line_names_its_failing_submit_the_frees_and_the_ranges_freed_before_it() {
        each_device(|name, _, device| {
            let core = device.core();
            let Some(alignment) = (core.imports.host.as_ref()).map(|(_, at)| *at) else {
                skipped(name, "imports no host memory");
                return;
            };
            let mut arena = Arena::new(&device);
            let x = arena.buffer();
            let queue = device.new_command_queue(4).expect("a queue");
            let completed = queue.command_buffer().expect("a command buffer");
            fill(&completed, &x, 1);
            ran(&format!("{name}: completed"), &completed);

            let held = HeldFrees::new(&core.submit_calls);
            let len = (64u64 << 10).next_multiple_of(alignment);
            let (pointer, mapping) = host_memory(len, alignment);
            let (release, released) = releasing();
            // SAFETY: the memory is the test's, freed only once the release ran.
            let (block, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let address = buffer.gpu_address();
            let dropped = host_time();
            drop((buffer, block));
            waited(name, &device, "the import's free, held", || {
                core.submit_calls.freeing()
                    && (core.spans.freed_kept().iter()).any(|range| range.address == address)
            });

            // A loss that comes later than the ranges' window after the free, which came after the
            // last completion.
            thread::sleep(Duration::from_nanos(TRAIL) + Duration::from_millis(50));

            let unknown = vk::Result::ERROR_UNKNOWN;
            core.stands.submit_result.store(unknown.as_raw(), Relaxed);
            core.stands.fail_submits.store(1, Relaxed);
            let failed = queue.command_buffer().expect("a command buffer");
            fill(&failed, &x, 2);
            failed.commit().expect("a commit");
            finished(name, &failed);
            assert_eq!(
                core.stands.fail_submits.load(Relaxed),
                0,
                "{name}: one call failed"
            );
            assert_eq!(
                device.loss(),
                Some(DeviceLoss {
                    call: "vkQueueSubmit2",
                    result: unknown,
                    fault: None,
                }),
                "{name}: lost at the call, with no fault report"
            );
            assert!(
                matches!(failed.error(), Some(CommandBufferError::DeviceLost { .. })),
                "{name}: {:?}",
                failed.error()
            );
            let lost = host_time();
            let timing = device.loss_timing().expect("the loss's timing");
            let line = timing.to_string();
            println!("{name}: {line}");
            assert!(
                line.starts_with("the completion thread last saw a completion "),
                "{name}: {line}"
            );
            assert_eq!(
                timing.call_met_free,
                Some(true),
                "{name}: the failing call entered the driver during the held free"
            );
            assert!(
                timing.frees_in_flight >= 1,
                "{name}: the held free in flight: {line}"
            );
            let import = (timing.freed.iter())
                .find(|range| range.address == address)
                .unwrap_or_else(|| panic!("{name}: the import among the freed: {line}"));
            let freed = import.freed.expect("freed");
            assert!(
                import.kind == RangeKind::Import
                    && import.len == len
                    && (dropped..=lost).contains(&freed.at)
                    && timing.at >= freed.at,
                "{name}: the import, {len:#x} bytes, freed after {dropped} and before the loss at \
                 {}: {import:?}",
                timing.at
            );
            let seconds =
                call_seconds(&line).unwrap_or_else(|| panic!("{name}: no call's time: {line}"));
            assert!(
                seconds < PATIENCE.as_secs_f64(),
                "{name}: {seconds} s: {line}"
            );
            assert!(
                line.contains(" s in the driver, while a free of the runtime's ran; "),
                "{name}: {line}"
            );
            assert!(
                line.contains(" frees in flight at the loss; "),
                "{name}: {line}"
            );
            let range = format!("import [{address:#x}, +{len:#x}) made ");
            assert!(line.contains(&range), "{name}: no {range:?} in {line}");

            drop(held);
            wait_until(&device, "the import's release", || released.load(SeqCst));
            free(mapping);
            drop((completed, failed, queue, x, arena, device));
        });
    }

    /// A loss at the completion thread's GPU wait: a command buffer held on the GPU behind a gate,
    /// the completion thread waiting on the GPU for it, and the wait made to fail as out of host
    /// memory once it returns (the tests' stand-in, `Stands::fail_gpu_waits`), when the gate opens
    /// some 100 ms after. The device's loss timing line says how long the failing wait was in the
    /// driver: at least half of the time between the stand-in's arming and the gate's opening, and
    /// no longer than from the command buffer's commit to the loss.
    #[test]
    fn a_lost_device_s_line_names_how_long_its_failing_gpu_wait_blocked() {
        each_device(|name, _, device| {
            let core = device.core();
            let mut arena = Arena::new(&device);
            let x = arena.buffer();
            let queue = device.new_command_queue(4).expect("a queue");
            let gate = Busy::new(&device);
            let held = queue.command_buffer().expect("a command buffer");
            fill(&held, &x, 1);
            let before = device.counters().metrics().submissions;
            let committed = host_time();
            held.commit().expect("a commit");
            waited(name, &device, "its submission", || {
                device.counters().metrics().submissions > before
            });
            waited(
                name,
                &device,
                "the completion thread's GPU wait for it",
                || core.done.gpu_wait().is_some(),
            );
            core.stands.fail_gpu_waits.store(1, Relaxed);
            let armed = host_time();
            thread::sleep(Duration::from_millis(100));
            let opened = host_time();
            gate.open();
            finished(name, &held);
            assert_eq!(
                core.stands.fail_gpu_waits.load(Relaxed),
                0,
                "{name}: the wait failed"
            );
            let loss = device.loss().expect("the loss");
            assert_eq!(
                (loss.call, loss.result),
                ("vkWaitSemaphores", vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                "{name}"
            );
            assert_eq!(
                held.error(),
                Some(CommandBufferError::DeviceLost { in_flight: true }),
                "{name}"
            );
            let timing = device.loss_timing().expect("the loss's timing");
            let line = timing.to_string();
            println!("{name}: {line}");
            assert_eq!(timing.call_met_free, None, "{name}: a wait's");
            let nanos = timing.call_nanos.expect("the wait's time");
            let said = call_seconds(&line).unwrap_or_else(|| panic!("{name}: {line}"));
            assert!(
                (said - nanos as f64 / 1e9).abs() <= 1e-6,
                "{name}: the line's figure is the field's, {nanos} ns: {line}"
            );
            let seconds =
                call_seconds(&line).unwrap_or_else(|| panic!("{name}: no call's time: {line}"));
            let (held_for, longest) = (
                (opened - armed) as f64 / 1e9,
                (timing.at - committed) as f64 / 1e9,
            );
            assert!(
                held_for / 2.0 <= seconds && seconds <= longest,
                "{name}: {seconds} s, held {held_for} s, at most {longest} s: {line}"
            );
            assert!(
                !line.contains(", while a"),
                "{name}: a wait meets no free: {line}"
            );
            drop((gate, held, queue, x, arena, device));
        });
    }
}

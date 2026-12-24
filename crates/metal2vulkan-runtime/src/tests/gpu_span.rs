//! A command buffer's GPU span holds its own work: what goes ahead of it in the queue, the Managed
//! buffers' copy-ins in its own submission and the command buffers committed before it, is outside
//! `gpu_start_time..gpu_end_time`, as a Mac reports it (an upload sits between a command buffer's
//! scheduling and its GPU start there).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
use std::time::Duration;

use crate::times::{Stamped, Ticks};

/// Whether the pair of `later`, a command buffer, starts at or after that of `earlier`, another
/// one, ends, on the GPU's counter and across its wrap ([`Ticks::nanos`]): equal stamps count as
/// after.
pub(crate) fn starts_after(ticks: &Ticks, earlier: Stamped, later: Stamped) -> bool {
    ticks.nanos(earlier.end, later.start) >= 0.0
}

/// [`starts_after`] holds for a start after the earlier one's end, at it, and past the counter's
/// wrap, and fails for a start before it, the case the device test exists to catch.
#[test]
fn a_start_before_the_earlier_end_fails_the_ordering() {
    let ticks = Ticks::new(52.083_332, 36);
    let top = (1u64 << 36) - 1;
    let pair = |start, end| Stamped { start, end };
    let earlier = pair(900, 1000);
    assert!(starts_after(&ticks, earlier, pair(1053, 1100)));
    assert!(starts_after(&ticks, earlier, pair(1000, 1100)));
    assert!(!starts_after(&ticks, earlier, pair(999, 1100)));
    assert!(starts_after(&ticks, pair(top - 20, top - 10), pair(5, 9)));
    assert!(!starts_after(&ticks, pair(0, 5), pair(top - 10, top - 5)));
}

/// The most times [`settled`] measures.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
const MEASURES: usize = 8;

/// The shortest of the times `once` answers, asked again until the two shortest lie within a quarter
/// of each other, at most [`MEASURES`] times. Other work on the host or the GPU makes a time longer
/// and never shorter, so one stalled answer does not stand for the work.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) fn settled(mut once: impl FnMut() -> Duration) -> Duration {
    let (mut least, mut next) = (once(), Duration::MAX);
    for _ in 1..MEASURES {
        if next <= least + least / 4 {
            break;
        }
        let took = once();
        (least, next) = (least.min(took), next.min(least.max(took)));
    }
    least
}

/// A stall in one answer, or in most of them, is not what [`settled`] answers, and it asks no more
/// than its bound.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn a_stalled_time_does_not_stand_for_the_work() {
    let of = |millis: &[u64]| {
        let mut asked = 0;
        let least = settled(|| {
            asked += 1;
            Duration::from_millis(millis[asked - 1])
        });
        (least.as_millis(), asked)
    };
    assert_eq!(of(&[10, 11]), (10, 2));
    assert_eq!(of(&[3000, 10, 11]), (10, 3));
    assert_eq!(of(&[10, 3000, 11]), (10, 3));
    assert_eq!(of(&[3000, 900, 400, 10, 200, 11]), (10, 6));
    assert_eq!(of(&[1280, 640, 320, 160, 80, 40, 20, 10]), (10, MEASURES));
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::device::lock;
    use crate::tests::command::on_device::{
        each_device, each_device_in_both_forms, finished, ran, Arena,
    };
    use crate::tests::compute::on_device::step;
    use crate::tests::managed::on_device::new_managed;
    use crate::tests::skips::other_form;
    use crate::{
        Buffer, CommandBuffer, CommandBufferStatus, CommandQueue, ComputePipelineState, Device,
        DispatchType, MemoryClass,
    };
    use std::time::{Duration, Instant};

    /// The words of a long command buffer's buffer, each dispatch's grid: 64 MiB.
    pub(crate) const WORDS: u32 = 1 << 24;

    /// The most dispatches a long command buffer holds, on the fastest device.
    pub(crate) const MOST: u64 = 20_000;

    /// The dispatches whose time from commit to completion sizes a long command buffer: enough
    /// that the commit's and the completion's own latency are a small part of it.
    const PROBE: u64 = 64;

    /// The bytes of the Managed range named ahead of the short command buffer: 256 MiB, which a
    /// Thunderbolt link copies in about 130 ms.
    const NAMED: u64 = 256 << 20;

    /// Nanoseconds a copy of [`NAMED`] bytes takes at least: 268 GB each second, more than a
    /// device's link or a unified device's memory copies.
    const LEAST_COPY: u64 = 1_000_000;

    /// A Private buffer of [`WORDS`] words.
    pub(crate) fn words(device: &Device) -> Buffer {
        let length = u64::from(WORDS) * 4;
        let block = (device.take_block(MemoryClass::Private, length)).expect("a Private block");
        (device.new_buffer(block.id, 0, length, None)).expect("a buffer")
    }

    /// A command buffer of `queue` of `count` dispatches of `state` over `buffer`, `threads` each
    /// ([`WORDS`] for a long one), in one serial encoder, so each waits for the one before it.
    pub(crate) fn long(
        queue: &CommandQueue,
        state: &ComputePipelineState,
        buffer: &Buffer,
        count: u64,
        threads: u32,
    ) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(state).expect("a state");
        encoder.set_buffer(Some(buffer), 0, 0).expect("a buffer");
        for _ in 0..count {
            (encoder.dispatch_threads([threads, 1, 1], [threads.min(256), 1, 1]))
                .expect("a dispatch");
        }
        encoder.end_encoding();
        command_buffer
    }

    /// The host time [`PROBE`] dispatches of [`long`] over [`WORDS`] take on `queue`'s device from
    /// their commit to their completion, [`settled`](super::settled) (a command buffer's GPU times
    /// cannot tell it: Vulkan lets a timestamp be written at any stage logically later than the one
    /// named, so a command buffer's start and end may read as one instant, as KosmicKrisp's do for
    /// one compute encoder's work). A first command buffer of one dispatch runs before it, so
    /// nothing a first use waits for is timed.
    pub(crate) fn probed(
        name: &str,
        queue: &CommandQueue,
        state: &ComputePipelineState,
        buffer: &Buffer,
    ) -> Duration {
        let first = long(queue, state, buffer, 1, WORDS);
        first.commit().expect("a commit");
        finished(name, &first);
        super::settled(|| {
            let probe = long(queue, state, buffer, PROBE, WORDS);
            let began = Instant::now();
            probe.commit().expect("a commit");
            finished(name, &probe);
            let took = began.elapsed();
            assert_eq!(
                probe.status(),
                CommandBufferStatus::Completed,
                "{name}: the probe's status, its error {:?}",
                probe.error()
            );
            took
        })
    }

    /// The dispatches that take about `nanos`, where [`PROBE`] of them take `took`.
    pub(crate) fn dispatches_in(nanos: u64, took: Duration) -> u64 {
        let took = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
        (nanos * PROBE).div_ceil(took.max(1)).clamp(8, MOST)
    }

    /// The dispatches of [`long`] over [`WORDS`] that take about `nanos` on `queue`'s device
    /// ([`probed`]).
    pub(crate) fn dispatches_for(
        name: &str,
        queue: &CommandQueue,
        state: &ComputePipelineState,
        buffer: &Buffer,
        nanos: u64,
    ) -> u64 {
        dispatches_in(nanos, probed(name, queue, state, buffer))
    }

    /// A Managed buffer's copy-in is outside the GPU span of the command buffer it goes ahead of:
    /// a command buffer of one small dispatch over a Managed buffer whose [`NAMED`] bytes were
    /// named before its commit starts at least [`LEAST_COPY`] after the host time its submission
    /// was made (its kernel end), the copy lying between the two. A start written before the
    /// copy-in puts the copy inside the span and lies next to the kernel end. The span's length is
    /// printed and not compared: beside other work on the GPU a short command buffer's span
    /// stretches past its copy-in's while its start stays after the copy-in's end. Only where the
    /// Managed buffer has a device copy.
    #[test]
    fn every_device_leaves_a_copy_in_out_of_the_gpu_span_it_goes_ahead_of() {
        each_device_in_both_forms(|name, _, device| {
            if device.has_unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let cpu = (device.take_block(MemoryClass::Shared, NAMED))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, NAMED, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = step(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            // A first command buffer, so the timed one meets no first use.
            let warm = long(&queue, &state, &managed, 1, 64);
            warm.commit().expect("a commit");
            finished(name, &warm);
            (managed.did_modify_range(0, NAMED)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let short = long(&queue, &state, &managed, 1, 64);
            ran(name, &short);
            let after = (short.gpu_start_time()).saturating_sub(short.kernel_end_time());
            println!(
                "copy-in outside the span: {name}: command buffer {} us, its start {} us after \
                 its kernel end, the copy-in between them",
                (short.gpu_end_time() - short.gpu_start_time()) / 1000,
                after / 1000,
            );
            assert!(
                after >= LEAST_COPY,
                "{name}: the command buffer starts {after} ns after its kernel end, less than its \
                 copy-in of {NAMED} bytes takes"
            );
            drop((warm, short, managed, queue));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A command buffer starts on the GPU no earlier than the one committed before it on its queue
    /// ends, on the GPU's own counter ([`starts_after`](super::starts_after)): a long command
    /// buffer (about 60 ms of dispatches) and a short one committed at once after it. Their placed
    /// times may overlap where a placement moves the pairing of the clocks (`Calibration::place`).
    #[test]
    fn every_device_starts_a_command_buffer_after_the_one_before_it_ends() {
        each_device(|name, _, device| {
            let state = step(&device);
            let buffer = words(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let count = dispatches_for(name, &queue, &state, &buffer, 60_000_000);
            let mut arena = Arena::new(&device);
            let small = arena.buffer();
            let first = long(&queue, &state, &buffer, count, WORDS);
            let second = long(&queue, &state, &small, 1, 64);
            first.commit().expect("a commit");
            second.commit().expect("a commit");
            finished(name, &first);
            finished(name, &second);
            let core = device.core();
            let pairs = lock(&core.stands.stamped).clone();
            let &[.., earlier, later] = pairs.as_slice() else {
                panic!("{name}: two command buffers' timestamps: {pairs:?}");
            };
            let after = core.ticks.nanos(earlier.end, later.start);
            println!(
                "start after the one before: {name}: first {}..{}, second {}..{}, its start {after} \
                 ns after the first's end ({count} dispatches)",
                first.gpu_start_time(),
                first.gpu_end_time(),
                second.gpu_start_time(),
                second.gpu_end_time()
            );
            assert!(
                super::starts_after(&core.ticks, earlier, later),
                "{name}: the second starts {} ns before the first ends",
                -after
            );
            drop((first, second, small, arena, buffer, queue));
        });
    }
}

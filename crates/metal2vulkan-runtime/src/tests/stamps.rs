//! Command buffers' GPU times across queues, under the GPU cfg on every GPU: a short command
//! buffer reports its completion, with its GPU times, while a long one of another queue committed
//! after it still runs.
//!
//! Not under the CPU device cfg: lavapipe's read of a query pool's results waits for the whole
//! device to idle (`lvp_GetQueryPoolResults`, with or without the wait flag), so there the short
//! one's completion waits for the long one.

use crate::tests::command::on_device::{each_device, finished, within, Arena, Busy};
use crate::tests::compute::on_device::step;
use crate::tests::gpu_span::on_device::{dispatches_in, long, probed, words, MOST, WORDS};
use crate::{host_time, CommandBufferStatus, ComputePipelineState, Device};
use std::sync::{Arc, Mutex};

/// The GPU time the long command buffer is sized to, in nanoseconds: far past the time a
/// completion takes to reach its handler, so on a device whose timestamps are read apart the
/// long one is still running when the short one's handler runs.
const LONG_NS: u64 = 250_000_000;

/// The least GPU time of the long command buffer that says anything of the short one's handler, in
/// nanoseconds: one that ran for less is made again, longer.
const LEAST_NS: u64 = 100_000_000;

/// The most times the two command buffers run.
const TURNS: usize = 6;

/// The most times longer than the last a long command buffer is made: timestamps that read as no
/// time at all size no run of many seconds.
const MOST_GROWTH: u64 = 32;

/// When a command buffer's completed handler ran, on the host clock, with the GPU times it
/// read there, and the handlers' order.
#[derive(Default)]
struct Reports {
    order: Vec<&'static str>,
    short: Option<(u64, u64, u64)>,
}

/// What one run of the two command buffers answered: the handlers' [`Reports`] and the long one's
/// GPU start and end.
struct Turn {
    order: Vec<&'static str>,
    at: u64,
    short: (u64, u64),
    long: (u64, u64),
}

/// A short command buffer on one queue, then one of `count` dispatches on another, both submitted
/// behind a batch that waits for the host ([`Busy`]), which then opens it.
fn turn(name: &str, device: &Device, state: &ComputePipelineState, count: u64) -> Turn {
    let buffer = words(device);
    let (short_queue, long_queue) = (
        device.new_command_queue(4).expect("a queue"),
        device.new_command_queue(4).expect("a queue"),
    );
    // Both command buffers are made before the batch that holds the queue's work, so nothing they
    // make waits behind it.
    let reports = Arc::new(Mutex::new(Reports::default()));
    let mut arena = Arena::new(device);
    let small = arena.buffer();
    let short = long(&short_queue, state, &small, 1, 64);
    let reported = Arc::clone(&reports);
    (short.add_completed_handler(move |done| {
        let at = host_time();
        let mut reports = reported.lock().expect("the reports");
        reports.order.push("short");
        reports.short = Some((at, done.gpu_start_time(), done.gpu_end_time()));
    }))
    .expect("a handler");
    let long = long(&long_queue, state, &buffer, count, WORDS);
    let reported = Arc::clone(&reports);
    (long.add_completed_handler(move |_| reported.lock().expect("the reports").order.push("long")))
        .expect("a handler");
    let busy = Busy::new(device);
    for command_buffer in [&short, &long] {
        command_buffer.commit().expect("a commit");
        within(name, || {
            command_buffer.status() == CommandBufferStatus::Scheduled
        });
    }
    busy.open();
    finished(name, &short);
    finished(name, &long);
    within(name, || {
        reports.lock().expect("the reports").order.len() == 2
    });
    let reports = reports.lock().expect("the reports");
    let (at, start, end) = reports.short.expect("the short one's report");
    Turn {
        order: reports.order.clone(),
        at,
        short: (start, end),
        long: (long.gpu_start_time(), long.gpu_end_time()),
    }
}

/// A command buffer's GPU times are its own, not every queue's: a short command buffer
/// committed on one queue, then a long one (about [`LONG_NS`] of GPU time) on another, both
/// submitted before either runs ([`turn`]), so the short one runs first and completes while the
/// long one runs. The short one's completed handler, with its GPU times, runs before the long
/// one's GPU end, and before the long one's handler. A driver whose timestamps become readable
/// only once every queue's work, or all the work submitted after them, completes holds the short
/// one's completion until the long one ends, which a program sees as a stall of one queue behind
/// another's frame.
///
/// The long one's size comes from a probe's host time ([`probed`]), and then from its own run: one
/// that ended less than [`LEAST_NS`] after the short one, as a stalled probe sizes it, judges
/// nothing and is made again by what it ran, at least twice as long.
#[test]
fn every_device_reports_a_short_command_buffer_while_a_long_one_after_it_runs() {
    each_device(|name, _, device| {
        let state = step(&device);
        let took = {
            let queue = device.new_command_queue(4).expect("a queue");
            probed(name, &queue, &state, &words(&device))
        };
        let mut count = dispatches_in(LONG_NS, took);
        for turns in 1.. {
            let seen = turn(name, &device, &state, count);
            // From the short one's end: the long one's own start and end may read as one instant.
            let ran = (seen.long.1).saturating_sub(seen.short.1);
            let told = format!(
                "{name}: short handler at {}, its GPU {}..{}; long GPU {}..{}, {} us past the \
                 short one's ({count} dispatches, turn {turns}; the probe took {} us)",
                seen.at,
                seen.short.0,
                seen.short.1,
                seen.long.0,
                seen.long.1,
                ran / 1000,
                took.as_micros()
            );
            println!("{told}");
            if ran < LEAST_NS && count < MOST && turns < TURNS {
                let sized = (count * LONG_NS).div_ceil(ran.max(1));
                count = sized.clamp(count * 2, count * MOST_GROWTH).min(MOST);
                continue;
            }
            assert!(ran >= LEAST_NS, "too short a long one to judge by: {told}");
            let (start, end) = seen.short;
            assert!(
                start > 0 && end >= start,
                "the short one's GPU times in its handler: {told}"
            );
            assert!(
                seen.at < seen.long.1,
                "the short one's handler ran {} us after the long one's GPU end: {told}",
                (seen.at - seen.long.1) / 1000
            );
            assert_eq!(seen.order, ["short", "long"], "the handlers' order: {told}");
            break;
        }
    });
}

//! How a wait for a command buffer ends that does not return by itself, on a CPU device alone: work
//! that keeps a card for seconds holds up what else the machine draws.

use super::events::{fill, status, Raise};
use super::{waited_for, waited_within, RtDevice, RtSide, WAIT};
use crate::device::Venues;
use crate::event_orders::Status;
use metal2vulkan_devtools::waits::{process_cpu, HANGS};
use metal2vulkan_runtime as rt;
use std::time::{Duration, Instant};

/// How often the waits here look again.
const SILENT: Duration = Duration::from_secs(1);

/// The bytes one fill writes, and how many of them take a CPU some seconds.
const FILLED: u64 = 16 << 20;
const FILLS: u32 = 4000;

/// A command buffer held by an event nobody raises gives the process no work: the wait for it ends
/// after one period, and so would a hung device's.
#[test]
fn a_wait_for_what_never_comes_ends_at_its_bound() {
    let device = RtDevice::open(Venues::Cpu).unwrap();
    let side = RtSide::new(&device);
    let event = device.device().new_shared_event().unwrap();
    let held = side.own_queue().unwrap().command_buffer().unwrap();
    (held.encode_wait_for_event(event.as_event(), 1)).unwrap();
    held.commit().unwrap();
    let raise = Raise(&event);
    let began = Instant::now();
    assert_eq!(waited_for(&held, SILENT), None);
    let took = began.elapsed();
    assert!(took >= SILENT && took < HANGS, "{took:?}");
    drop(raise);
    assert_eq!(waited_for(&held, WAIT).as_deref(), Some("Completed"));
}

/// Work that keeps the process busy past the bound is waited for, and given up once the process had
/// the most CPU time a wait allows, as a shader that never ends would have.
#[test]
fn a_wait_for_work_ends_by_the_cpu_time_it_took() {
    let device = RtDevice::open(Venues::Cpu).unwrap();
    let side = RtSide::new(&device);
    let queue = side.own_queue().unwrap();
    let buffer = side.scratch(rt::MemoryClass::Private, FILLED).unwrap();
    let long = || {
        let long = queue.command_buffer().unwrap();
        for at in 0..FILLS {
            fill(&long, &buffer, 0..FILLED, at as u8).unwrap();
        }
        long.commit().unwrap();
        long
    };
    let short = Duration::from_millis(100);
    let most = Duration::from_millis(500);
    let work = long();
    let before = process_cpu().unwrap();
    assert_eq!(waited_within(&work, (short, most)), None);
    let spent = process_cpu().unwrap().saturating_sub(before);
    assert!(spent >= most, "{spent:?}");
    assert_ne!(status(&work), Status::read("Completed"));
    // The same wait with the time every wait has goes on over its periods to the work's end.
    let began = Instant::now();
    assert_eq!(waited_for(&work, short).as_deref(), Some("Completed"));
    assert!(began.elapsed() > short, "{:?}", began.elapsed());
}

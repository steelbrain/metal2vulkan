//! How a wait for a command buffer ends that does not return by itself, on a CPU device alone: work
//! that keeps a card for seconds holds up what else the machine draws.

use super::events::{fill, status, Raise};
use super::{waited_for, waited_within, RtDevice, RtSide, WAIT};
use crate::device::Venues;
use crate::event_orders::Status;
use metal2vulkan_devtools::waits::{process_cpu, HANGS};
use metal2vulkan_runtime as rt;
use std::time::{Duration, Instant};

/// The bound of the wait for what never comes.
const SILENT: Duration = Duration::from_secs(1);

/// The bytes one fill writes, and how many of them are one work: 47 GiB written.
const FILLED: u64 = 16 << 20;
const FILLS: u32 = 3000;

/// How often the waits for work look again, and the CPU time after which the first gives up: small
/// parts of what one work takes, so that on a quick machine too each ends with work left.
const SHORT: Duration = Duration::from_millis(20);
const MOST: Duration = Duration::from_millis(30);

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
/// the most CPU time a wait allows, as a shader that never ends would have. A host with more to do
/// than it has CPUs may give the process none for a period, and the wait then ends as one for what
/// never comes: it is asked again.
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
    let work = long();
    let asked = Instant::now();
    loop {
        let before = process_cpu().unwrap();
        assert_eq!(waited_within(&work, (SHORT, MOST)), None);
        let spent = process_cpu().unwrap().saturating_sub(before);
        if spent >= MOST {
            break;
        }
        assert!(asked.elapsed() < HANGS, "{spent:?}");
    }
    assert_ne!(status(&work), Status::read("Completed"));
    // The same wait with the time every wait has goes on over its periods, here to the end of a work
    // of its own.
    let work = long();
    let asked = Instant::now();
    let mut longest = Duration::ZERO;
    let ended = loop {
        let began = Instant::now();
        let ended = waited_for(&work, SHORT);
        longest = longest.max(began.elapsed());
        if ended.is_some() {
            break ended;
        }
        assert!(asked.elapsed() < HANGS, "{longest:?}");
    };
    assert_eq!(ended.as_deref(), Some("Completed"));
    assert!(longest >= 2 * SHORT, "{longest:?}");
}

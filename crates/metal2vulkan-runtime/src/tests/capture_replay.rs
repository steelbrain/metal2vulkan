//! A block's address taken again on a later device ([`Device::take_block_replayed`],
//! [`Block::capture_info`](crate::Block::capture_info)), under a device cfg, on every device of the
//! cfg's kind: on a device that reports `bufferDeviceAddressCaptureReplay`, blocks of both classes
//! captured on one device are taken again at their device addresses on the next device of the same
//! physical device, after the first is torn down; a replay that cannot land at its capture's
//! address fails with
//! `Limit::ReplayAddress`, leaves the block-maker thread making allocations ahead of need again and
//! frees what it made; a replay frees the idle allocations whose device addresses its own takes,
//! of either class, and no other; a capture whose block is no block of the pool is refused
//! (`Refusal::ReplayRange`) with nothing made; and a device without
//! `bufferDeviceAddressCaptureReplay` answers no capture and refuses every replay
//! (`Limit::NoCaptureReplay`). And the wait a consumer makes before it reads the device's memory
//! out ([`Device::wait_idle`]): false at its timeout while a command buffer is held, true once it
//! retired, `Error::Quiesced` after a quiesce. And an event's value kept across it
//! ([`Event::restore_signaled_value`](crate::Event::restore_signaled_value)): read back as set, a
//! wait for it met at once, and the next GPU signal above it valid usage, its value reached.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::counters::Site;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::{
        BlockCaptureInfo, Device, DeviceOptions, Error, Gauges, Limit, MemoryClass, Refusal,
    };
    use std::thread;
    use std::time::{Duration, Instant};

    /// How long the block-maker thread has to make a unit ahead of need: it makes one in
    /// milliseconds on every device of the matrix.
    const PATIENCE: Duration = Duration::from_secs(30);

    fn wait_until(name: &str, what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + PATIENCE;
        while !done() {
            assert!(
                Instant::now() < deadline,
                "{name}: timed out waiting for {what}"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// A replay whose capture names the device address of a live Private allocation, as a Shared
    /// unit's first block with no opaque address, cannot land there: the device holds that
    /// address, so it fails with `Limit::ReplayAddress`, the address it was given another. It is
    /// made with the last block number the pool has left, so a replay that takes a second number
    /// fails before that. Then the block-maker thread makes the Shared class's next unit once a
    /// take breaks its last wholly free one, and the device's gauges are all zero after its
    /// teardown: no allocation of the replay is left behind.
    #[test]
    fn every_device_makes_ahead_again_and_leaks_nothing_after_a_replay_that_misses() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            core.pool.await_internals();
            let counters = device.counters();
            let class = MemoryClass::Shared;
            let len = class.block_len();
            wait_until(name, "the Shared unit made ahead", || {
                core.pool.stocked(class)
            });
            let private = (device.take_block(MemoryClass::Private, 1))
                .unwrap_or_else(|error| panic!("{name}: a Private block: {error}"));
            let held = private
                .gpu_address
                .and_then(|address| address.checked_sub(private.offset))
                .unwrap_or_else(|| panic!("{name}: the Private block's address"));
            let capture = BlockCaptureInfo {
                class,
                alloc_len: len,
                offset: 0,
                len: 2 << 20,
                gpu_address: held,
                opaque_buffer_address: 0,
                opaque_memory_address: 0,
            };
            let numbers = core.pool.number_next(u32::MAX - 1);
            let replayed = core.pool.take_replayed(core, capture, Site::take(class));
            core.pool.number_next(numbers);
            println!(
                "capture_replay: {name}: the replay at a live allocation's address answered {:?}",
                replayed.as_ref().map(|memory| memory.address)
            );
            match replayed {
                Err(Error::Limit(Limit::ReplayAddress { wanted, address })) => {
                    assert_eq!(wanted, held, "{name}: the address the replay wanted");
                    assert_ne!(
                        address, held,
                        "{name}: a live allocation's address given again"
                    );
                }
                Err(error) => panic!("{name}: the replay failed otherwise: {error}"),
                Ok(memory) => panic!(
                    "{name}: the replay answered a block at {:#x} for a capture at {held:#x}",
                    memory.address
                ),
            }
            // The class's wholly free unit taken whole: the block-maker thread makes the next.
            let whole = (device.take_block(class, len))
                .unwrap_or_else(|error| panic!("{name}: a Shared block of 16 MiB: {error}"));
            wait_until(name, "the Shared unit made ahead after the replay", || {
                core.pool.stocked(class)
            });
            drop((whole, private));
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            println!(
                "capture_replay: {name}: the block-maker thread made ahead again after the \
                 replay, gauges zero after teardown"
            );
        }
    }

    /// A capture whose block is no block of the pool (of no bytes, past its allocation's end,
    /// off the granule, below its device address) is refused before anything is made; and on a
    /// device without `bufferDeviceAddressCaptureReplay`, a block answers no capture and
    /// `Device::take_block_replayed` refuses with `Limit::NoCaptureReplay`.
    #[test]
    fn every_device_refuses_a_capture_that_is_no_block_of_the_pool() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            let class = MemoryClass::Shared;
            let len = class.block_len();
            let at = 1u64 << 40;
            let made = counters.metrics().blocks_made;
            for (what, offset, bytes, alloc_len, gpu_address) in [
                ("of no bytes", 0, 0, len, at),
                (
                    "past its allocation's end",
                    len - (64 << 10),
                    2 << 20,
                    len,
                    at,
                ),
                ("off the granule", 4096, 2 << 20, len, at),
                ("below its device address", 2 << 20, 2 << 20, len, 4096),
            ] {
                let capture = BlockCaptureInfo {
                    class,
                    alloc_len,
                    offset,
                    len: bytes,
                    gpu_address,
                    opaque_buffer_address: 0,
                    opaque_memory_address: 0,
                };
                match core.pool.take_replayed(core, capture, Site::take(class)) {
                    Err(Error::Refused(Refusal::ReplayRange { .. })) => {}
                    Err(error) => panic!("{name}: a capture {what}: {error}"),
                    Ok(_) => panic!("{name}: a capture {what} answered a block"),
                }
            }
            assert_eq!(
                counters.metrics().blocks_made,
                made,
                "{name}: an allocation made for a refused capture"
            );
            let block = (device.take_block(class, 1))
                .unwrap_or_else(|error| panic!("{name}: a Shared block: {error}"));
            match device.buffer_device_address_capture_replay() {
                true => assert!(block.capture_info().is_some(), "{name}: a block's capture"),
                false => {
                    assert_eq!(
                        block.capture_info(),
                        None,
                        "{name}: a capture with no feature"
                    );
                    let capture = BlockCaptureInfo {
                        class,
                        alloc_len: len,
                        offset: 0,
                        len: 2 << 20,
                        gpu_address: at,
                        opaque_buffer_address: 0,
                        opaque_memory_address: 0,
                    };
                    match device.take_block_replayed(capture) {
                        Err(Error::Limit(Limit::NoCaptureReplay)) => {}
                        Err(error) => panic!("{name}: a replay with no feature: {error}"),
                        Ok(_) => panic!("{name}: a replay with no feature answered a block"),
                    }
                }
            }
            println!(
                "capture_replay: {name}: captures that are no block of the pool refused; \
                 bufferDeviceAddressCaptureReplay {}",
                device.buffer_device_address_capture_replay()
            );
            drop(block);
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
        }
    }

    /// The allocations of both classes, by number.
    fn allocations(device: &Device) -> Vec<crate::AllocationId> {
        let pool = &device.core().pool;
        [MemoryClass::Private, MemoryClass::Shared]
            .into_iter()
            .flat_map(|class| pool.allocations(class))
            .map(|(id, ..)| id)
            .collect()
    }

    /// A replay frees the idle allocations whose device addresses its allocation takes, and no
    /// other: a Private replay at the device address of the device's idle Shared unit, the class's
    /// reserve, which the idle rule never frees and the replay cannot take as its own (another
    /// class), frees that unit before its make, whatever the make answers, and every other
    /// allocation of the device stays.
    #[test]
    fn every_device_frees_the_idle_allocation_whose_addresses_a_replay_takes_and_no_other() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            core.pool.await_internals();
            let counters = device.counters();
            let len = MemoryClass::Shared.block_len();
            let idle = core.pool.idle_ranges(MemoryClass::Shared);
            let [(target, ref range)] = idle[..] else {
                panic!("{name}: the Shared class's one idle unit, not {idle:?}");
            };
            let at = range.start;
            let before = allocations(&device);
            let class = MemoryClass::Private;
            let capture = BlockCaptureInfo {
                class,
                alloc_len: len,
                offset: 0,
                len: 2 << 20,
                gpu_address: at,
                opaque_buffer_address: 0,
                opaque_memory_address: 0,
            };
            let replayed = core.pool.take_replayed(core, capture, Site::take(class));
            println!(
                "capture_replay: {name}: the Private replay at the idle Shared unit's address \
                 answered {:?}",
                replayed.as_ref().map(|memory| memory.address)
            );
            let after = allocations(&device);
            match replayed {
                Ok(memory) => {
                    assert_eq!(memory.address, at, "{name}: the replayed block's address");
                    core.pool.give_back(memory);
                }
                Err(Error::Limit(Limit::ReplayAddress { wanted, .. })) => {
                    assert_eq!(wanted, at, "{name}: the address the replay wanted")
                }
                Err(error) => panic!("{name}: the replay failed otherwise: {error}"),
            }
            assert!(
                !after.contains(&target),
                "{name}: the idle Shared unit at the replay's address was not freed"
            );
            let kept: Vec<_> = before.iter().filter(|&&id| id != target).collect();
            assert!(
                kept.iter().all(|id| after.contains(id)),
                "{name}: a replay freed an allocation it does not take the addresses of: \
                 {before:?} before, {after:?} after"
            );
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            println!(
                "capture_replay: {name}: the replay freed the one idle allocation at its \
                 addresses and kept {} others",
                kept.len()
            );
        }
    }

    /// `Device::wait_idle` waits on the runtime's own completion: on an idle device it answers
    /// true at once; with a command buffer held on a shared event's value, false at its timeout,
    /// the command buffer still in flight; once the host sets the value, true with nothing in
    /// flight; after a quiesce, `Error::Quiesced`.
    #[test]
    fn every_device_waits_idle_until_its_held_command_buffer_retires() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let queue = device.new_command_queue(2).expect("a queue");
            let idle = |timeout: Duration| {
                (device.wait_idle(timeout)).unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            assert!(idle(PATIENCE), "{name}: a device with nothing committed");
            let release = device.new_shared_event().expect("an event");
            let held = queue.command_buffer().expect("a command buffer");
            (held.encode_wait_for_event(release.as_event(), 1)).expect("a wait");
            held.commit().expect("a commit");
            let started = Instant::now();
            assert!(
                !idle(Duration::from_millis(200)),
                "{name}: idle with a command buffer held on an event's value"
            );
            let waited = started.elapsed();
            assert!(
                waited >= Duration::from_millis(200) && core.pool.in_flight() == 1,
                "{name}: the wait answered after {waited:?}, {} in flight",
                core.pool.in_flight()
            );
            release.set_signaled_value(1);
            assert!(idle(PATIENCE), "{name}: the held command buffer released");
            assert_eq!(core.pool.in_flight(), 0, "{name}: in flight once idle");
            drop((held, queue, release));
            assert!(device.quiesce(PATIENCE), "{name}: a quiesce");
            match device.wait_idle(PATIENCE) {
                Err(Error::Quiesced) => {}
                other => panic!("{name}: a wait after a quiesce answered {other:?}"),
            }
            println!(
                "capture_replay: {name}: wait_idle false after {waited:?} while held, true once \
                 released, Quiesced after a quiesce"
            );
        }
    }

    /// An event's value restored on a new event is its value at once, a lower one changes
    /// nothing, a command buffer that waits for it goes at once, and one that then signals past
    /// it reaches its value: the semaphore, which counts GPU signals, is never signalled from the
    /// host, so the GPU's signal is its next count (the validation layer's log is empty, which a
    /// host signal to the Metal value breaks: `VUID-VkSubmitInfo2-semaphore-03882`).
    #[test]
    fn every_device_restores_an_event_s_value_below_its_next_gpu_signal() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(2).expect("a queue");
            let event = device.new_event().expect("an event");
            event.restore_signaled_value(10);
            assert_eq!(event.signaled_value(), 10, "{name}: the restored value");
            event.restore_signaled_value(4);
            assert_eq!(event.signaled_value(), 10, "{name}: a lower value restored");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(&event, 10)).expect("a wait");
            (command_buffer.encode_signal_event(&event, 11)).expect("a signal");
            command_buffer.commit().expect("a commit");
            (command_buffer.wait_until_completed()).expect("its completion");
            assert_eq!(
                event.signaled_value(),
                11,
                "{name}: the GPU's signal past it"
            );
            println!(
                "capture_replay: {name}: an event restored at 10 read 10, then 11 after a GPU \
                 signal"
            );
        }
    }

    /// On a device that reports `bufferDeviceAddressCaptureReplay`: blocks of both classes, at
    /// offsets past their allocations' first byte and in a long allocation of their own, captured
    /// on one device, are taken again on the next device of the same physical device, once the
    /// first is torn down and in the reverse order, each at its capture's device address, class,
    /// length and offset; a take after them lands, and the block-maker thread makes ahead again.
    /// A device without the feature answers no capture (the refusal test checks it) and is named
    /// and passed over.
    #[test]
    fn every_device_with_capture_replay_takes_captured_blocks_again_at_their_addresses() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let first = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            if !first.buffer_device_address_capture_replay() {
                println!(
                    "capture_replay: {name}: no bufferDeviceAddressCaptureReplay, no replay across \
                     devices"
                );
                continue;
            }
            let takes = [
                (MemoryClass::Shared, 1 << 20),
                (MemoryClass::Shared, 3 << 20),
                (MemoryClass::Private, 1 << 20),
                (MemoryClass::Private, 2 << 20),
                (MemoryClass::Shared, 20 << 20),
            ];
            let blocks: Vec<crate::Block> = (takes.iter())
                .map(|&(class, len)| {
                    (first.take_block(class, len))
                        .unwrap_or_else(|error| panic!("{name}: a {class:?} block: {error}"))
                })
                .collect();
            let captures: Vec<BlockCaptureInfo> = (blocks.iter())
                .map(|block| {
                    let capture = (block.capture_info())
                        .unwrap_or_else(|| panic!("{name}: block {:?}'s capture", block.id));
                    assert_eq!(
                        (Some(capture.gpu_address), capture.offset, capture.len),
                        (block.gpu_address, block.offset, block.len),
                        "{name}: the capture of block {:?}",
                        block.id
                    );
                    capture
                })
                .collect();
            assert!(
                captures.iter().any(|capture| capture.offset > 0),
                "{name}: no block past its allocation's first byte: {captures:?}"
            );
            let first_counters = first.counters();
            drop(blocks);
            drop(first);
            assert_eq!(
                first_counters.gauges(),
                Gauges::default(),
                "{name}: the first device's gauges after its teardown"
            );
            let second = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: the second device: {error}"));
            let counters = second.counters();
            let replayed: Vec<crate::Block> = (captures.iter().rev())
                .map(|&capture| {
                    let block = (second.take_block_replayed(capture)).unwrap_or_else(|error| {
                        panic!("{name}: the replay of {capture:?}: {error}")
                    });
                    assert_eq!(
                        (block.gpu_address, block.class, block.len, block.offset),
                        (
                            Some(capture.gpu_address),
                            capture.class,
                            capture.len,
                            capture.offset
                        ),
                        "{name}: the replayed block of {capture:?}"
                    );
                    block
                })
                .collect();
            let after = (second.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: a take after the replays: {error}"));
            wait_until(name, "a Shared unit made ahead after the replays", || {
                second.core().pool.stocked(MemoryClass::Shared)
            });
            println!(
                "capture_replay: {name}: bufferDeviceAddressCaptureReplay true; {} blocks taken \
                 again at their device addresses on a second device: {:?}",
                replayed.len(),
                (captures.iter())
                    .map(|capture| (capture.class, capture.gpu_address, capture.offset))
                    .collect::<Vec<_>>()
            );
            drop((replayed, after));
            drop(second);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
        }
    }
}

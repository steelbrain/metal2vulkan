//! A block's address taken again on a later device ([`Device::take_block_replayed`],
//! [`Block::capture_info`](crate::Block::capture_info)), under a device cfg, on every device of the
//! cfg's kind: a replay that cannot land at its capture's address leaves the block-maker thread
//! making allocations ahead of need again and frees what it made.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::counters::Site;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::{BlockCaptureInfo, Device, DeviceOptions, Gauges, MemoryClass};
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
    /// address. It is made with the last block number the pool has left, so a replay that takes a
    /// second number fails after it began. However it ends, the block-maker thread makes the
    /// Shared class's next unit once a take breaks its last wholly free one, and the device's
    /// gauges are all zero after its teardown: no allocation of the replay is left behind.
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
            if let Ok(memory) = replayed {
                core.pool.give_back(memory);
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
}

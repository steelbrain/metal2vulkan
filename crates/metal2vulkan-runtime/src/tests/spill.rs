//! The Private spill: under a device cfg, on every device of the cfg's kind, with the Private
//! type's allocations made to fail as out of device memory (the tests' stand-in for a full
//! device): a Private block goes to the next memory type its buffer takes, reports itself not
//! device-local and counts its bytes as spilled until it is freed; where the buffer takes no other
//! type, the take fails with the allocation's error. While the pool's Private blocks spill, a
//! texture takes no texture block (an allocation of its own, itself spilled where the image takes
//! another type, else the allocation's error), and Metal's two-copy rule holds for a Managed
//! buffer: where the device is not unified, its device copy, which the consumer places in a Private
//! block it takes while the pool's Private blocks spill, is in another memory type, its bytes
//! counted in `Gauges::managed_spilled_bytes` while it lives. A spilled allocation that no take
//! landed in goes back once a device-local one is idle beside it. Every gauge reads zero after
//! teardown.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::memory::{IDLE_AGE_NANOS, IDLE_EVENTS};
    use crate::tests::command::on_device::{
        each_device_in_both_forms_with, each_device_with, idle_clock_held,
    };
    use crate::tests::compute::on_device::WORDS;
    use crate::tests::labels::Label;
    use crate::tests::managed::on_device::two_copy_rule;
    use crate::tests::skips::skipped;
    use crate::{MemoryClass, PixelFormat, TextureDescriptor, TextureType, TextureUsage};
    use std::sync::atomic::Ordering::Relaxed;
    use std::thread;
    use std::time::{Duration, Instant};

    fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(120);
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// The allocation the block-maker thread made ahead of need while the device was full, a
    /// spilled one that no take landed in, goes back by the idle rule once the device has memory
    /// again and a device-local allocation of its class is idle beside it: that one is the class's
    /// reserve, and the next take of a unit is device-local.
    #[test]
    fn every_device_gives_back_a_spilled_reserve_once_a_device_local_one_is_idle() {
        each_device_with(Label::SpillReserve, idle_clock_held, |name, _, device| {
            let core = device.core();
            let counters = device.counters();
            let unit = MemoryClass::Private.block_len();
            let clock = core.pool.hold_idle_clock();
            let take = |len| {
                (device.take_block(MemoryClass::Private, len))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let release = |block| {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            wait_until("a wholly free unit in each class", || {
                core.pool.stocked(MemoryClass::Private) && core.pool.stocked(MemoryClass::Shared)
            });
            core.stands.fail_private.store(1, Relaxed);
            match device.take_block(MemoryClass::Private, unit + 1) {
                Ok(block) => release(block),
                Err(error) if error.is_out_of_device_memory() => {
                    skipped(name, "no other memory type to spill to");
                    return;
                }
                Err(error) => panic!("{name}: a spilled block: {error}"),
            }
            // A small block holds the first unit, so the class holds a block throughout; the
            // second is made ahead behind it, and a block takes it whole on the full device.
            let kept = take(1);
            wait_until("a second unit, and nothing spilled", || {
                core.pool.stocked(MemoryClass::Private) && counters.gauges().spilled_bytes == 0
            });
            core.stands.fail_private.store(u32::MAX, Relaxed);
            let whole = take(unit);
            assert!(whole.device_local, "{name}: the second unit");
            wait_until("the pool's spilled allocation", || {
                core.pool.stocked(MemoryClass::Private) && counters.gauges().spilled_bytes == unit
            });
            // The device has memory again.
            core.stands.fail_private.store(0, Relaxed);
            let id = whole.id;
            release(whole);
            wait_until("the unit given back", || core.pool.holds(id));
            // Both bounds of the idle rule pass, the idle age on the clock held.
            for _ in 0..=IDLE_EVENTS {
                core.pool.event(crate::host_time());
            }
            clock.advance(2 * IDLE_AGE_NANOS);
            let spilled = counters.gauges().spilled_bytes;
            let next = take(unit);
            println!(
                "spill reserve: {name}: {spilled} bytes spilled once the device-local unit was \
                 idle; the next unit device-local: {}",
                next.device_local
            );
            assert_eq!(spilled, 0, "{name}: the spilled unit is still held");
            assert!(next.device_local, "{name}: the next unit");
            release(next);
            release(kept);
        });
    }

    #[test]
    fn every_device_spills_private_memory_out_of_device_memory() {
        each_device_in_both_forms_with(Label::Spill, idle_clock_held, |name, _, device| {
            let core = device.core();
            let counters = device.counters();
            wait_until("a wholly free unit in each class", || {
                core.pool.stocked(MemoryClass::Private) && core.pool.stocked(MemoryClass::Shared)
            });

            // A Private block longer than an allocation, which makes its own in the call, whose
            // device-local allocation fails.
            core.stands.fail_private.store(1, Relaxed);
            let spilled =
                device.take_block(MemoryClass::Private, MemoryClass::Private.block_len() + 1);
            assert_eq!(
                core.stands.fail_private.load(Relaxed),
                0,
                "{name}: the failure ran"
            );
            let spills = match spilled {
                Ok(block) => {
                    assert!(!block.device_local, "{name}: a spilled block");
                    assert_eq!(counters.gauges().spilled_bytes, block.len, "{name}");
                    (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
                    wait_until("the spilled block freed", || {
                        counters.gauges().spilled_bytes == 0
                    });
                    true
                }
                Err(error) if error.is_out_of_device_memory() => false,
                Err(error) => panic!("{name}: a spilled block: {error}"),
            };
            if !spills {
                skipped(name, "a Private block spills to no other memory");
                return;
            }

            // Every Private-type allocation fails from here: the first allocation, made before, is
            // device-local; the next, which the block-maker thread makes once a block takes the
            // first whole, spills.
            core.stands.fail_private.store(u32::MAX, Relaxed);
            let plain = (device.take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(plain.device_local, "{name}: the first allocation");
            wait_until("the pool's spilled allocation", || {
                core.pool.stocked(MemoryClass::Private)
                    && counters.gauges().spilled_bytes >= MemoryClass::Private.block_len()
            });

            // A texture takes no texture block in it.
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 512, 512);
            d.usage = TextureUsage::RENDER_TARGET;
            let texture = match device.new_texture_for_views(&d) {
                Ok(texture) => Some(texture),
                Err(error) if error.is_out_of_device_memory() => None,
                Err(error) => panic!("{name}: a texture: {error}"),
            };
            assert_eq!(core.places.blocks(), 0, "{name}: no texture block");

            // A Managed buffer keeps two copies where the device is not unified, its device copy
            // spilled and counted.
            let spilled = if device.has_unified_memory() {
                0
            } else {
                (WORDS * 4) as u64
            };
            two_copy_rule(name, &device, |_| {
                assert_eq!(
                    counters.gauges().managed_spilled_bytes,
                    spilled,
                    "{name}: the Managed buffer's spilled bytes"
                );
            });
            wait_until("the Managed buffer's device copy freed", || {
                counters.gauges().managed_spilled_bytes == 0
            });
            core.stands.fail_private.store(0, Relaxed);
            println!(
                "spill: {name}: a texture of its own while blocks spill: {}; gauges {:?}",
                texture.is_some(),
                counters.gauges()
            );
            drop(texture);
            device
                .release_block(plain)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }
}

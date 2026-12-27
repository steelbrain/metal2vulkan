//! The user-space instructions the making of a buffer in a block the consumer holds, and the drop
//! of its last handle, retire on the calling thread: a program that keeps its own ring of memory
//! makes a buffer for each range it hands to Metal, many a frame.
//!
//! Under a device cfg, on every device of the cfg's kind, in an optimised build where the kernel
//! offers the counter (`crate::tests::budget`), on a device opened without the validation layer:
//! each is counted over buffers made and dropped 64 at a time, a Shared one and a Managed one,
//! and held to lavapipe's bars on a CPU device.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::{Buffer, MemoryClass};

    /// The buffers of a round, and a buffer's bytes.
    const BUFFERS: u64 = 64;
    const BYTES: u64 = 256;
    /// The rounds run, the first few uncounted.
    const ROUNDS: usize = 24;

    /// The most instructions the making of a buffer and the drop of its last handle may retire, a
    /// Shared one's and a Managed one's: lavapipe's counts in the lavapipe image (llvmpipe, LLVM
    /// 23.1.1, 128 bits, on an AMD Zen 4), plus 50, as `small_draws`' bars. They hold where the
    /// device's type is a CPU's.
    const MOST: [(&str, u64, u64); 2] = [("a Shared", 564, 308), ("a Managed", 651, 308)];

    /// [`MOST`], each count the least of the rounds counted.
    #[test]
    fn every_device_makes_and_drops_a_buffer_within_the_instruction_budget() {
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let block = |class| (device.take_block(class, BUFFERS * BYTES)).expect("a block");
            let shared = block(MemoryClass::Shared);
            let copies = (!device.has_unified_memory()).then(|| block(MemoryClass::Private));
            let copy = |at| copies.as_ref().map(|copies| (copies.id, at));
            let (_, vk_instance) = instance.raw();
            // SAFETY: the device's physical device is one of the instance's.
            let properties =
                unsafe { vk_instance.get_physical_device_properties(device.core().physical) };
            let held = properties.device_type == ash::vk::PhysicalDeviceType::CPU;
            for (managed, (what, most_made, most_dropped)) in [false, true].into_iter().zip(MOST) {
                let make = |k: u64| match managed {
                    false => device.new_buffer(shared.id, k * BYTES, BYTES, None),
                    true => {
                        device.new_managed_buffer((shared.id, k * BYTES), copy(k * BYTES), BYTES, 0)
                    }
                };
                let mut buffers: Vec<Buffer> = Vec::with_capacity(BUFFERS as usize);
                let (mut made, mut dropped) = (u64::MAX, u64::MAX);
                for round in 0..ROUNDS {
                    let each = |k| make(k).unwrap_or_else(|error| panic!("{name}: {error}"));
                    let makes = counter.measure(|| buffers.extend((0..BUFFERS).map(each)));
                    let drops = counter.measure(|| buffers.clear());
                    if round >= 4 {
                        made = made.min(makes.expect("a count").1 / BUFFERS);
                        dropped = dropped.min(drops.expect("a count").1 / BUFFERS);
                    }
                }
                println!(
                    "{name}: user-space instructions {what} buffer: {made} to make (the bar \
                     {most_made}), {dropped} to drop (the bar {most_dropped}){}",
                    if held { "" } else { "; no bar on this device" }
                );
                crate::tests::budget::measured(name);
                assert!(
                    !held || (made <= most_made && dropped <= most_dropped),
                    "{name}: {what} buffer took {made} instructions to make and {dropped} to \
                     drop, over {most_made} or {most_dropped}"
                );
            }
        });
    }
}

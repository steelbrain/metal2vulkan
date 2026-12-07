//! Constant-space buffer arguments that a device binds as uniform buffers
//! (`DeviceProfile::binds_constant_buffers`), under a device cfg on every device of the cfg's
//! kind whose profile binds them so. The harness's `constant_reads` folds 64 entries of a 64 KiB
//! table into one word a thread. Its table is bound at an offset of the device's
//! `maxUniformBufferRange`, rounded up to 256 bytes, in a buffer that runs 64 KiB past it, so no
//! uniform range holds the binding:
//!
//! - the kernel the runtime lowers runs the variant that reads the table through a storage view,
//!   made at the dispatch (`Metrics::translations_at_encode` rises by one), and writes the folds
//!   the host computes;
//! - the same kernel compiled by the consumer (`StageSource::Compiled`) under the descriptor's own
//!   lowering inputs writes those folds too.
//!
//! A second test compiles that kernel to read its constant-space arguments through uniform
//! buffers (`LoweringInputs::uniform_constant_buffers`): its state's make is refused, naming the
//! table's index (`KernelInputKind::UniformConstantBuffer`).
//!
//! A third binds the table to a buffer over all of a dma-buf import (Linux) of a fresh memfd's
//! zeros: of a length off 64 bytes, whose rounded uniform range could read past the import, the
//! dispatch runs the storage variant, made there; of a multiple of 64, the uniform view, with
//! none made. Each writes the folds of a zero table. A device that imports no dma-buf, or a host
//! without `/dev/udmabuf`, is skipped, visibly.
//!
//! A device that binds no constant-space argument as a uniform buffer, or whose
//! `maxUniformBufferRange` is past 256 MiB, is skipped, visibly. `llvm-as` assembles the function;
//! without it the test skips visibly.
//!
//! With no device, on the limits of a device of Vulkan's least `maxUniformBufferRange`, 16384
//! bytes, a `set_bytes` copy over a copy changes a dispatch's facts (`Bases::copy_changes_facts`)
//! where a uniform view holds one of the two copies and not the other; on a device whose range is
//! 64 KiB or more, a uniform view holds every copy, so such a copy changes nothing.

use crate::encoder::Bases;

/// The limits of a device of Vulkan's least `maxUniformBufferRange`.
const LEAST: Bases = Bases {
    storage: 64,
    uniform: 64,
    range: 16_384,
    granule: 64,
};

/// A copy changes the facts where a uniform view holds it and not the slot's old copy, or the
/// reverse, as `storage_constants` decides at the dispatch: 100 bytes then 20000 bytes at one slot
/// take the storage variant at the second dispatch, not a uniform descriptor past the range.
#[test]
fn a_copy_past_the_uniform_range_changes_the_dispatch_facts() {
    for (held, length, changes) in [
        (100, 20_000, true),
        (20_000, 100, true),
        (100, 16_384, false),
        // Rounded up to 64 bytes, 16448: past the range.
        (100, 16_385, true),
        (16_385, 65_536, false),
        (0, 100, false),
    ] {
        assert_eq!(
            LEAST.copy_changes_facts(held, length),
            changes,
            "{held} bytes, then {length}"
        );
    }
    for range in [65_536, u64::from(u32::MAX)] {
        let wide = Bases { range, ..LEAST };
        for (held, length) in [(0, 65_536), (100, 65_473), (65_536, 100)] {
            assert!(
                !wide.copy_changes_facts(held, length),
                "range {range}: {held} bytes, then {length}"
            );
        }
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::library;
    use crate::tests::no_constexpr_samplers;
    use crate::{
        Buffer, ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, Error,
        FunctionDescriptor, Gap, KernelInputKind, MemoryClass, StageSource,
    };
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::fixtures_dir;

    /// The bytes of the table `constant_reads` reads: 4,096 `uint4`s.
    const TABLE: u64 = 65_536;
    /// Threads, one fold each.
    const THREADS: u32 = 1024;
    /// The most `maxUniformBufferRange` a run allocates a buffer past.
    const MOST: u64 = 256 << 20;

    /// Word `i` of the table.
    fn entry(i: u32) -> u32 {
        i.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995
    }

    /// Thread `index`'s fold, as `constant_reads` makes it.
    fn fold(index: u32) -> u32 {
        let mut folded = index;
        for i in 0..64 {
            let at = 4 * ((index + i * 67) & 4095);
            let [x, y, z, w] = [0, 1, 2, 3].map(|c| entry(at + c));
            folded = (folded ^ x ^ y).wrapping_add(z ^ w);
        }
        folded
    }

    /// A Shared buffer of `len` bytes in a block of its own.
    fn shared(name: &str, device: &Device, len: u64) -> Buffer {
        let block = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (device.new_buffer(block.id, 0, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The words one dispatch of `state` writes, its table `table` bound at `offset`.
    fn folds(
        name: &str,
        device: &Device,
        state: &ComputePipelineState,
        (table, offset): (&Buffer, u64),
    ) -> Vec<u32> {
        let destination = shared(name, device, u64::from(THREADS) * 4);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(state).expect("a state");
        encoder
            .set_buffer(Some(table), offset, 0)
            .expect("the table");
        (encoder.set_buffer(Some(&destination), 0, 1)).expect("the destination");
        (encoder.dispatch_threads([THREADS, 1, 1], [64, 1, 1]))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        let contents = (destination.contents())
            .expect("a Shared buffer")
            .cast::<u32>();
        (0..THREADS as usize)
            // SAFETY: the buffer is alive and holds `THREADS` words, and its work completed.
            .map(|index| unsafe { contents.as_ptr().add(index).read_volatile() })
            .collect()
    }

    /// A table bound past the device's uniform range: the kernel the runtime lowers reads it
    /// through its storage variant, made at the dispatch, and the kernel the consumer compiled
    /// reads it too; both write the host's folds.
    #[test]
    fn every_device_reads_a_constant_table_bound_past_its_uniform_range() {
        let Some(workloads) = library(&fixtures_dir().join("harness/workloads.ll")) else {
            return;
        };
        let want: Vec<u32> = (0..THREADS).map(fold).collect();
        each_device("constant_views", |name, _, device| {
            let translator = device.translator();
            let profile = translator.profile();
            let range = u64::from(profile.limits().max_uniform_buffer_range);
            if !profile.binds_constant_buffers() || range > MOST {
                println!(
                    "SKIPPED: {name}: binds constant buffers: {}, maxUniformBufferRange {range}",
                    profile.binds_constant_buffers()
                );
                return;
            }
            let offset = range.next_multiple_of(256);
            let table = shared(name, &device, offset + TABLE);
            let contents = (table.contents()).expect("a Shared buffer").cast::<u32>();
            for i in 0..(TABLE / 4) as u32 {
                let at = (offset / 4) as usize + i as usize;
                // SAFETY: the word lies in the buffer, which no GPU work uses yet.
                unsafe { contents.as_ptr().add(at).write_volatile(entry(i)) };
            }
            let function = workloads.function("constant_reads").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let lowered = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let at_encode = || device.counters().metrics().translations_at_encode;
            let before = at_encode();
            let read = folds(name, &device, &lowered, (&table, offset));
            assert!(
                read == want,
                "{name}: the folds of the kernel the runtime lowers"
            );
            assert_eq!(
                at_encode(),
                before + 1,
                "{name}: its storage variant, made at the dispatch"
            );
            let StageSource::Function(function) = &descriptor.kernel else {
                unreachable!("a Function descriptor");
            };
            let mut compiled = descriptor.clone();
            compiled.kernel = StageSource::Compiled(
                (translator.compile_function(
                    function,
                    &descriptor.lowering_inputs(),
                    &Budget::standard(),
                ))
                .unwrap_or_else(|error| panic!("{name}: {error}")),
            );
            let consumer = (device.new_compute_pipeline_state(&compiled, no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let read = folds(name, &device, &consumer, (&table, offset));
            let wrong = (read.iter().zip(&want)).filter(|(a, b)| a != b).count();
            assert!(
                wrong == 0,
                "{name}: {wrong} of {THREADS} folds wrong, of the kernel the consumer compiled"
            );
            println!("{name}: maxUniformBufferRange {range}: both kernels read the table past it");
        });
    }

    /// The kernel compiled by the consumer to read its constant-space arguments through uniform
    /// buffers: no variant reads them through storage buffers, so its state's make is refused,
    /// naming the table's index.
    #[test]
    fn every_device_refuses_a_compiled_kernel_reading_constants_through_uniform_buffers() {
        let Some(workloads) = library(&fixtures_dir().join("harness/workloads.ll")) else {
            return;
        };
        each_device("constant_views_refused", |name, _, device| {
            let translator = device.translator();
            if !translator.profile().binds_constant_buffers() {
                println!("SKIPPED: {name}: binds no constant buffer as a uniform buffer");
                return;
            }
            let function = workloads.function("constant_reads").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let StageSource::Function(function) = &descriptor.kernel else {
                unreachable!("a Function descriptor");
            };
            let mut inputs = descriptor.lowering_inputs();
            inputs.uniform_constant_buffers = true;
            let mut compiled = descriptor.clone();
            compiled.kernel = StageSource::Compiled(
                (translator.compile_function(function, &inputs, &Budget::standard()))
                    .unwrap_or_else(|error| panic!("{name}: {error}")),
            );
            let made = device.new_compute_pipeline_state(&compiled, no_constexpr_samplers);
            let refused = matches!(
                made,
                Err(Error::Unsupported(Gap::KernelInput {
                    kind: KernelInputKind::UniformConstantBuffer { index: 0 }
                }))
            );
            assert!(refused, "{name}: the make: {:?}", made.err());
            println!("{name}: a kernel compiled to read constants through uniform buffers refused");
        });
    }

    /// The table in a buffer over all of a dma-buf import, of a fresh memfd's zeros: an import of
    /// a length off 64 bytes takes the storage variant at the dispatch, one of a multiple of 64
    /// the uniform view.
    #[cfg(target_os = "linux")]
    #[test]
    fn every_device_reads_constants_in_memory_off_64_bytes_through_a_storage_view() {
        use crate::tests::import::on_device::dma_buf;
        let Some(workloads) = library(&fixtures_dir().join("harness/workloads.ll")) else {
            return;
        };
        // A zero table leaves each thread's fold its index.
        let want: Vec<u32> = (0..THREADS).collect();
        each_device("constant_views_unpadded", |name, _, device| {
            if !device.translator().profile().binds_constant_buffers() {
                println!("SKIPPED: {name}: binds no constant buffer as a uniform buffer");
                return;
            }
            let function = workloads.function("constant_reads").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let at_encode = || device.counters().metrics().translations_at_encode;
            // Below every device's `maxUniformBufferRange` (16 KiB at least), so only the length
            // decides.
            for (len, made) in [(4096 + 40, 1), (4096, 0)] {
                let Some((fd, _memfd)) = dma_buf(8192) else {
                    println!("SKIPPED: {name}: no /dev/udmabuf here");
                    return;
                };
                let block = match device.import_dma_buf(fd, len, None) {
                    Ok((block, _)) => block,
                    // No import of a dma-buf of host pages here, of any length.
                    Err(Error::Limit(
                        error @ (crate::Limit::NoImport { .. }
                        | crate::Limit::ImportType { .. }
                        | crate::Limit::ImportCoherence { .. }),
                    )) => {
                        println!("SKIPPED: {name}: imports no dma-buf of host pages: {error}");
                        return;
                    }
                    // A length below the buffer's memory requirements: no import of it, so no
                    // memory of that length a view could reach on this device.
                    Err(Error::Limit(crate::Limit::ImportAlignment { alignment, .. }))
                        if made == 1 =>
                    {
                        println!(
                            "{name}: an import of {len} bytes refused (requirements {alignment})"
                        );
                        continue;
                    }
                    Err(error) => panic!("{name}: {len} bytes: {error}"),
                };
                let table = (device.new_buffer(block.id, 0, len, None))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let before = at_encode();
                let read = folds(name, &device, &state, (&table, 0));
                assert!(
                    read == want,
                    "{name}: {len} bytes: the folds of a zero table"
                );
                assert_eq!(
                    at_encode(),
                    before + made,
                    "{name}: {len} bytes: the storage variants made at the dispatch"
                );
            }
            println!("{name}: imports off 64 bytes read through a storage view, where made");
        });
    }
}

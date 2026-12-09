//! Constant-space buffer arguments that a device binds as uniform buffers
//! (`DeviceProfile::binds_constant_buffers`), under a device cfg on every device of the cfg's
//! kind whose profile binds them so. The constant-view fixture's `cv_fields`
//! (`constant_views/constant_views`) folds eight `uint4` entries of the first 16 KiB of a table,
//! each at a constant index, into one word a thread, so the kernel the runtime lowers reads the
//! table through a uniform view whose descriptor starts at the bind address. Every table but the
//! first below lies within 64 KiB of its buffer's start, so a uniform range of the device's
//! (`maxUniformBufferRange`, 64 KiB on some) holds it from the buffer's first byte, the form
//! before the view started at the bind address:
//!
//! - bound at 256 bytes in a buffer that runs past the device's `maxUniformBufferRange` from
//!   there, so no uniform range holds the binding, the kernel the runtime lowers runs the variant
//!   that reads the table through a storage view, made at the dispatch
//!   (`Metrics::translations_at_encode` rises by one), and writes the folds the host computes; the
//!   same kernel compiled by the consumer (`StageSource::Compiled`) under the descriptor's own
//!   lowering inputs writes those folds too;
//! - a second dispatch that moves only the table's bind offset, from 0 to 1024 bytes, writes a
//!   descriptor set of its own (`Metrics::buffer_sets_written` rises by two over the two
//!   dispatches) and writes the folds at its offset, with no variant made;
//! - bound at half the device's uniform base alignment (`DeviceProfile::uniform_base_alignment`),
//!   a multiple of 16 that no uniform descriptor starts at, the dispatch runs the storage variant,
//!   made there, and writes the folds at that offset. A device whose uniform base alignment is 16
//!   is skipped, visibly;
//! - bound 4 bytes past its buffer's start, below its `uint4` argument's alignment of 16, the
//!   dispatch runs the variant that reaches the table at its address, made there, and writes the
//!   folds at that offset: the dispatch checks a uniform view's address against its argument's
//!   alignment (`Interface::uniform_masks`), as it checks a pushed one's.
//!
//! A further test compiles that kernel to read its constant-space arguments through uniform
//! buffers (`LoweringInputs::uniform_constant_buffers`): its state's make is refused, naming the
//! table's index (`KernelInputKind::UniformConstantBuffer`).
//!
//! Another binds the table to a buffer over all of a dma-buf import (Linux) of a fresh memfd's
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
    use crate::tests::labels::Label;
    use crate::tests::no_constexpr_samplers;
    use crate::{
        Buffer, ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, Error,
        FunctionDescriptor, Gap, KernelInputKind, Library, MemoryClass, StageSource,
    };
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::fixtures_dir;

    /// The bytes of the table `cv_fields` reads: 1,024 `uint4`s, Vulkan's least
    /// `maxUniformBufferRange`.
    const TABLE: u64 = 16_384;
    /// Threads, one fold each.
    const THREADS: u32 = 1024;
    /// The most `maxUniformBufferRange` a run allocates a buffer past.
    const MOST: u64 = 256 << 20;
    /// The entries `cv_fields` folds, in its order.
    const FIELDS: [u32; 8] = [0, 1, 2, 3, 67, 256, 511, 1023];

    /// The fixture's library, or None where `llvm-as` is missing.
    fn fixture() -> Option<Library> {
        library(&fixtures_dir().join("constant_views/constant_views.ll"))
    }

    /// Word `i` of a table buffer.
    fn entry(i: u32) -> u32 {
        i.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995
    }

    /// Thread `index`'s fold, as `cv_fields` makes it, of the table at byte `offset` of a buffer
    /// whose words are [`entry`]'s.
    fn fold(index: u32, offset: u64) -> u32 {
        let first = (offset / 4) as u32;
        FIELDS.iter().fold(index, |folded, &k| {
            let at = first + 4 * k;
            let [x, y, z, w] = [0, 1, 2, 3].map(|c| entry(at + c));
            (folded ^ x ^ y).wrapping_add(z ^ w)
        })
    }

    /// Every thread's fold of the table at `offset`.
    fn want(offset: u64) -> Vec<u32> {
        (0..THREADS).map(|index| fold(index, offset)).collect()
    }

    /// A Shared buffer of `len` bytes in a block of its own.
    fn shared(name: &str, device: &Device, len: u64) -> Buffer {
        let block = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (device.new_buffer(block.id, 0, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// A Shared buffer of `len` bytes whose words are [`entry`]'s.
    fn table(name: &str, device: &Device, len: u64) -> Buffer {
        let table = shared(name, device, len);
        let contents = (table.contents()).expect("a Shared buffer").cast::<u32>();
        for i in 0..(len / 4) as u32 {
            // SAFETY: the word lies in the buffer, which no GPU work uses yet.
            unsafe { contents.as_ptr().add(i as usize).write_volatile(entry(i)) };
        }
        table
    }

    /// The state of `cv_fields` the runtime lowers.
    fn lowered(name: &str, device: &Device, library: &Library) -> ComputePipelineState {
        let function = library.function("cv_fields").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The words the last of the dispatches of `state` writes, one dispatch per offset of
    /// `offsets` in one encoder, its table `table` bound at the first and moved to each next
    /// (`set_buffer_offset`), nothing else changed.
    fn folds(
        name: &str,
        device: &Device,
        state: &ComputePipelineState,
        (table, offsets): (&Buffer, &[u64]),
    ) -> Vec<u32> {
        let destination = shared(name, device, u64::from(THREADS) * 4);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(state).expect("a state");
        (encoder.set_buffer(Some(table), offsets[0], 0)).expect("the table");
        (encoder.set_buffer(Some(&destination), 0, 1)).expect("the destination");
        for (i, &offset) in offsets.iter().enumerate() {
            if i > 0 {
                (encoder.set_buffer_offset(offset, 0)).expect("the table's offset");
            }
            (encoder.dispatch_threads([THREADS, 1, 1], [64, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
        }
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

    /// Whether `device` binds constant-space arguments as uniform buffers, printing the skip
    /// where it does not.
    fn binds(name: &str, device: &Device) -> bool {
        let binds = device.translator().profile().binds_constant_buffers();
        if !binds {
            println!("SKIPPED: {name}: binds no constant buffer as a uniform buffer");
        }
        binds
    }

    /// A table in a buffer that runs past the device's uniform range from its bind offset: the
    /// kernel the runtime lowers reads it through its storage variant, made at the dispatch, and
    /// the kernel the consumer compiled reads it too; both write the host's folds.
    #[test]
    fn every_device_reads_a_constant_table_bound_past_its_uniform_range() {
        let Some(fixture) = fixture() else {
            return;
        };
        each_device(Label::ConstantViews, |name, _, device| {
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
            let offset = 256;
            let table = table(name, &device, offset + range + TABLE);
            let want = want(offset);
            let lowered = lowered(name, &device, &fixture);
            let at_encode = || device.counters().metrics().translations_at_encode;
            let before = at_encode();
            let read = folds(name, &device, &lowered, (&table, &[offset]));
            assert!(
                read == want,
                "{name}: the folds of the kernel the runtime lowers"
            );
            assert_eq!(
                at_encode(),
                before + 1,
                "{name}: its storage variant, made at the dispatch"
            );
            let function = fixture.function("cv_fields").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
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
            let read = folds(name, &device, &consumer, (&table, &[offset]));
            let wrong = (read.iter().zip(&want)).filter(|(a, b)| a != b).count();
            assert!(
                wrong == 0,
                "{name}: {wrong} of {THREADS} folds wrong, of the kernel the consumer compiled"
            );
            println!("{name}: maxUniformBufferRange {range}: both kernels read the table past it");
        });
    }

    /// A second dispatch that moves only the table's bind offset writes a set of its own, whose
    /// uniform descriptor starts at the new bind address, and reads the table there.
    #[test]
    fn every_device_writes_a_set_where_only_a_constant_table_s_offset_moves() {
        let Some(fixture) = fixture() else {
            return;
        };
        let offsets = [0, 1024];
        each_device(Label::ConstantViewsMoved, |name, _, device| {
            if !binds(name, &device) {
                return;
            }
            let table = table(name, &device, offsets[1] + TABLE);
            let state = lowered(name, &device, &fixture);
            let metrics = || device.counters().metrics();
            let before = metrics();
            let read = folds(name, &device, &state, (&table, &offsets));
            let after = metrics();
            assert!(
                read == want(offsets[1]),
                "{name}: the folds of the table at its second offset"
            );
            assert_eq!(
                after.buffer_sets_written - before.buffer_sets_written,
                2,
                "{name}: the sets the two dispatches wrote"
            );
            assert_eq!(
                after.translations_at_encode, before.translations_at_encode,
                "{name}: a variant made at a dispatch"
            );
            println!("{name}: a moved constant table read through a set of its own");
        });
    }

    /// A table bound 4 bytes past its buffer's start, below its `uint4` argument's alignment of
    /// 16, which plain Metal runs: the dispatch checks the uniform view's address against that
    /// alignment, though no field pushes the slot's bind offset (`Interface::uniform_masks`), so
    /// it runs the variant that reaches the table at its address, made there, held to 4
    /// (`LoweringInputs::word_bound_buffers`), and reads the table at it. A check that missed
    /// the slot would run the storage variant, which takes the argument's alignment and refuses
    /// the binding (`Refusal::BufferOffsetAlignment`).
    #[test]
    fn every_device_reads_a_constant_table_bound_below_its_alignment_at_its_address() {
        let Some(fixture) = fixture() else {
            return;
        };
        each_device(Label::ConstantViewsWordBound, |name, _, device| {
            if !binds(name, &device) {
                return;
            }
            let offset = 4;
            let table = table(name, &device, offset + TABLE);
            let state = lowered(name, &device, &fixture);
            let at_encode = || device.counters().metrics().translations_at_encode;
            let before = at_encode();
            let read = folds(name, &device, &state, (&table, &[offset]));
            assert!(read == want(offset), "{name}: the folds at offset {offset}");
            assert_eq!(
                at_encode(),
                before + 1,
                "{name}: the variant that reaches the table at its address, made at the dispatch"
            );
            println!("{name}: a constant table at offset {offset} read at its address");
        });
    }

    /// A table bound at half the device's uniform base alignment, where no uniform descriptor
    /// starts: the dispatch runs the storage variant, made there, and reads the table at it.
    #[test]
    fn every_device_reads_a_constant_table_off_its_uniform_alignment_through_a_storage_view() {
        let Some(fixture) = fixture() else {
            return;
        };
        each_device(Label::ConstantViewsOffAlignment, |name, _, device| {
            if !binds(name, &device) {
                return;
            }
            let base = device.translator().profile().uniform_base_alignment();
            if base <= 16 {
                println!("SKIPPED: {name}: a uniform base alignment of {base}");
                return;
            }
            let offset = base / 2;
            let table = table(name, &device, offset + TABLE);
            let state = lowered(name, &device, &fixture);
            let at_encode = || device.counters().metrics().translations_at_encode;
            let before = at_encode();
            let read = folds(name, &device, &state, (&table, &[offset]));
            assert!(read == want(offset), "{name}: the folds at offset {offset}");
            assert_eq!(
                at_encode(),
                before + 1,
                "{name}: the storage variant, made at the dispatch"
            );
            println!("{name}: a constant table at offset {offset} read through a storage view");
        });
    }

    /// The kernel compiled by the consumer to read its constant-space arguments through uniform
    /// buffers: no variant reads them through storage buffers, so its state's make is refused,
    /// naming the table's index.
    #[test]
    fn every_device_refuses_a_compiled_kernel_reading_constants_through_uniform_buffers() {
        let Some(fixture) = fixture() else {
            return;
        };
        each_device(Label::ConstantViewsRefused, |name, _, device| {
            if !binds(name, &device) {
                return;
            }
            let translator = device.translator();
            let function = fixture.function("cv_fields").expect("the kernel");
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
        let Some(fixture) = fixture() else {
            return;
        };
        // A zero table leaves each thread's fold its index.
        let want: Vec<u32> = (0..THREADS).collect();
        each_device(Label::ConstantViewsUnpadded, |name, _, device| {
            if !binds(name, &device) {
                return;
            }
            let state = lowered(name, &device, &fixture);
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
                let read = folds(name, &device, &state, (&table, &[0]));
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

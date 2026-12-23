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
//! - moved in one encoder between offsets a uniform view starts at and offsets it does not, in the
//!   device's own form and on the device described with a raised storage range (below), each
//!   dispatch reads the table at its own offset;
//! - bound at half the device's uniform base alignment (`DeviceProfile::uniform_base_alignment`),
//!   a multiple of 16 that no uniform descriptor starts at, the dispatch runs the storage variant,
//!   made there, and writes the folds at that offset. A device whose uniform base alignment is 16
//!   is skipped, visibly;
//! - bound 4 bytes past its buffer's start, below its `uint4` argument's alignment of 16, the
//!   dispatch runs the variant that reaches the table at its address, made there, and writes the
//!   folds at that offset: the dispatch checks a uniform view's address against its argument's
//!   alignment (`Interface::uniform_masks`), as it checks a pushed one's.
//!
//! `cv_narrow`, whose two constant-space arguments hold fields of 16 and 8 bits, reads them in the
//! device's own form and on the device described with that raised range, each argument a buffer of
//! its own bytes and a `setBytes` copy, and writes the words the host computes with no variant
//! made; its table ends 2 bytes into a word, which the kernel reads whole.
//!
//! A further test compiles `cv_fields` to read its constant-space arguments through uniform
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
//! `maxUniformBufferRange` is past 256 MiB, is skipped, visibly.
//!
//! A consumer's upload chunk, a Managed buffer of 64 KiB made as a consumer makes its slab (its
//! device copy, where the device keeps one, holding the consumer's bytes from the make), in the
//! device's own form, with one copy and with two, and again, a liberty, on the device described
//! with its `maxStorageBufferRange` raised to `u32::MAX` so that it binds constant-space arguments
//! as uniform buffers where its other answers allow (lavapipe's 128 MiB range alone keeps it from
//! them): zeros at the make, a commit naming another buffer, then `setBytes`-like puts at 256-byte
//! steps, then `didModifyRange:` of the chunk from its start to the end of the last put, then ten
//! parts, each a command buffer of its own committed once the one before completed, each binding
//! the chunk at two rising offsets, the last at 5632 and 6400, as two constant-space arguments a
//! kernel reads at constant offsets (word 11 of the second). Every part reads its puts, as Metal
//! owes a command buffer committed after the bytes it accesses are noted (`MTLBuffer.h`,
//! `didModifyRange:`), and no variant is made at a dispatch.
//!
//! A table the GPU writes and a kernel then reads through a uniform view, dispatch after dispatch,
//! on the device described with that raised range: `cv_fields` folds the table, a second dispatch
//! of it writes the table's first 4 KiB from another table, and a third folds the table again, in
//! turn eight times, in one serial encoder and with an encoder a dispatch. Each fold reads the
//! words the dispatch before it wrote, as Metal's serial encoders order them, with no variant made
//! at a dispatch. It does not show that the barrier between them names the uniform read: with a
//! barrier that did not, the validation layer reported nothing and lavapipe read the new words.
//!
//! With no device, the barrier between two dispatches makes the writes before it visible to uniform
//! reads, which Vulkan's shader read access leaves out. And on the limits of a device of Vulkan's
//! least `maxUniformBufferRange`, 16384 bytes, a `set_bytes` copy over a copy changes a dispatch's
//! facts (`Bases::copy_changes_facts`) where a uniform view holds one of the two copies and not the
//! other; on a device whose range is 64 KiB or more, a uniform view holds every copy, so such a
//! copy changes nothing.

use crate::encoder::Bases;
use crate::record::{memory_barrier, Reach};
use ash::vk;

/// The barrier between dispatches reaches a uniform view's reads, `VK_ACCESS_2_UNIFORM_READ_BIT`,
/// as well as the storage and sampled reads `VK_ACCESS_2_SHADER_READ_BIT` names (Vulkan 1.4,
/// section 7.1.3), whether or not the dispatch after it is indirect.
#[test]
fn the_barrier_between_dispatches_reaches_uniform_reads() {
    let reads = vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::UNIFORM_READ;
    for indirect in [false, true] {
        let barrier = memory_barrier(Reach::Dispatches { indirect });
        assert!(
            barrier.dst_access_mask.contains(reads),
            "indirect {indirect}: access {:#x}",
            barrier.dst_access_mask.as_raw()
        );
    }
}

/// The limits of a device of Vulkan's least `maxUniformBufferRange`.
const LEAST: Bases = Bases {
    storage: 64,
    uniform: 64,
    range: 16_384,
    granule: 64,
    unit: 4,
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
    use crate::tests::command::on_device::{
        dispatched, dispatched_on, each_device, each_device_in_both_forms,
        each_device_in_both_forms_with, each_device_with, ran,
    };
    use crate::tests::draw::on_device::library;
    use crate::tests::no_constexpr_samplers;
    use crate::tests::skips::skipped;
    use crate::{
        Buffer, ComputePipelineDescriptor, ComputePipelineState, Device, DeviceOptions,
        DispatchType, Error, FunctionDescriptor, Gap, KernelInputKind, Library, MemoryClass,
        StageSource,
    };
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble_text};

    /// The bytes of the table `cv_fields` reads: 1,024 `uint4`s, Vulkan's least
    /// `maxUniformBufferRange`.
    const TABLE: u64 = 16_384;
    /// Threads, one fold each.
    const THREADS: u32 = 1024;
    /// The most `maxUniformBufferRange` a run allocates a buffer past.
    const MOST: u64 = 256 << 20;
    /// The entries `cv_fields` folds, in its order.
    const FIELDS: [u32; 8] = [0, 1, 2, 3, 67, 256, 511, 1023];

    /// The fixture's library.
    fn fixture() -> Library {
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
        fold_words(index, |word| entry(first + word))
    }

    /// Thread `index`'s fold, as `cv_fields` makes it, of the table whose word `i` is `word(i)`.
    fn fold_words(index: u32, word: impl Fn(u32) -> u32) -> u32 {
        FIELDS.iter().fold(index, |folded, &k| {
            let [x, y, z, w] = [0, 1, 2, 3].map(|c| word(4 * k + c));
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
        state_of(name, device, library, "cv_fields")
    }

    /// The state of `kernel` the runtime lowers.
    fn state_of(
        name: &str,
        device: &Device,
        library: &Library,
        kernel: &str,
    ) -> ComputePipelineState {
        let function = library.function(kernel).expect("the kernel");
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
        dispatched(name, device, state, |encoder| {
            encoder.set_buffer(Some(table), offsets[0], 0)?;
            encoder.set_buffer(Some(&destination), 0, 1)?;
            for (i, &offset) in offsets.iter().enumerate() {
                if i > 0 {
                    encoder.set_buffer_offset(offset, 0)?;
                }
                encoder.dispatch_threads([THREADS, 1, 1], [64, 1, 1])?;
            }
            Ok(())
        });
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
            skipped(name, "binds no constant buffer as a uniform buffer");
        }
        binds
    }

    /// A table in a buffer that runs past the device's uniform range from its bind offset: the
    /// kernel the runtime lowers reads it through its storage variant, made at the dispatch, and
    /// the kernel the consumer compiled reads it too; both write the host's folds.
    #[test]
    fn every_device_reads_a_constant_table_bound_past_its_uniform_range() {
        let fixture = fixture();
        each_device(|name, _, device| {
            let translator = device.translator();
            let profile = translator.profile();
            let range = u64::from(profile.limits().max_uniform_buffer_range);
            if !profile.binds_constant_buffers() || range > MOST {
                skipped(
                    name,
                    format_args!(
                        "binds constant buffers: {}, maxUniformBufferRange {range}",
                        profile.binds_constant_buffers()
                    ),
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
        let fixture = fixture();
        let offsets = [0, 1024];
        each_device(|name, _, device| {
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

    /// The folds of a table whose bind offset alone moves, dispatch after dispatch of one encoder,
    /// between offsets its argument's alignment and a uniform view take and offsets they do not:
    /// each of the dispatches reads the table at its own offset, whichever variant the one before
    /// it ran.
    fn moved_back(name: &str, device: &Device, library: &Library) {
        let base = device
            .translator()
            .profile()
            .uniform_base_alignment()
            .max(64);
        let offsets = [0, 1024, 4, 0, base / 2, 2048, 1028, base, 0];
        let table = table(name, device, 2048 + TABLE);
        let state = lowered(name, device, library);
        for last in 0..offsets.len() {
            let read = folds(name, device, &state, (&table, &offsets[..=last]));
            assert!(
                read == want(offsets[last]),
                "{name}: the folds at the last of {:?}",
                &offsets[..=last]
            );
        }
        println!(
            "{name}: uniform views {}: a constant table read at each of {offsets:?} it moved to",
            device.core().constant_views
        );
    }

    /// [`moved_back`] in the device's own form.
    #[test]
    fn every_device_reads_a_constant_table_at_each_offset_it_moves_to() {
        let fixture = fixture();
        each_device(|name, _, device| {
            moved_back(name, &device, &fixture);
        });
    }

    /// [`moved_back`] on the device described as [`storage_range_raised`] says, which binds the
    /// table as a uniform buffer where its other answers allow.
    #[test]
    fn every_device_reads_a_table_at_each_offset_it_moves_to_through_uniform_views() {
        let fixture = fixture();
        each_device_with(storage_range_raised, |name, _, device| {
            moved_back(name, &device, &fixture);
        });
    }

    /// `cv_narrow`'s struct: a `half` 3.5, the `ushort` 0x8003, a word, the `uchar` 0xc8, the
    /// `char` -100, the `short` -30000, a `bool` that is true, 3 bytes of padding, two `half`s of
    /// 2.0 and 0.5, 4 bytes of padding, and three `half`s of 1.5, -4.0 and 2.25.
    fn narrow_fields() -> [u8; 32] {
        let mut bytes = [0; 32];
        bytes[0..2].copy_from_slice(&0x4300_u16.to_le_bytes());
        bytes[2..4].copy_from_slice(&0x8003_u16.to_le_bytes());
        bytes[4..8].copy_from_slice(&0x9e37_79b9_u32.to_le_bytes());
        bytes[8] = 0xc8;
        bytes[9..10].copy_from_slice(&(-100_i8).to_le_bytes());
        bytes[10..12].copy_from_slice(&(-30_000_i16).to_le_bytes());
        bytes[12] = 1;
        bytes[16..20].copy_from_slice(&0x3800_4000_u32.to_le_bytes());
        bytes[24..28].copy_from_slice(&0xc400_3e00_u32.to_le_bytes());
        bytes[28..30].copy_from_slice(&0x4080_u16.to_le_bytes());
        bytes
    }

    /// `cv_narrow`'s table: 5 `ushort`s, 10 bytes, so its last word is half inside it.
    const NARROW_TABLE: [u16; 5] = [0x1111, 0xfedc, 0x3333, 0x4444, 0xa5c3];

    /// Thread `index`'s word, as `cv_narrow` makes it of [`narrow_fields`] and [`NARROW_TABLE`].
    fn narrow_word(index: u32) -> u32 {
        let folded = index.wrapping_mul(0x8003).wrapping_add(0x9e37_79b9);
        let folded = (folded ^ 0xc8).wrapping_add(-100_i32 as u32);
        let folded = (folded ^ -30_000_i32 as u32).wrapping_add(u32::from(NARROW_TABLE[1]));
        let folded = (folded ^ u32::from(NARROW_TABLE[4])).wrapping_add(28);
        let folded = (folded ^ 0x3800_4000).wrapping_add(0xc400_3e00);
        !folded.wrapping_add(18)
    }

    /// `cv_narrow`, whose two constant-space arguments hold fields of 16 and 8 bits, over each
    /// bound as a buffer of its own bytes and as a `setBytes` copy: each thread's word is the
    /// host's, and no variant is made at a dispatch. The table's last entry is the first half of a
    /// word that runs 2 bytes past the table's end, which a uniform view, read in words, holds
    /// whole.
    fn narrow_case(name: &str, device: &Device, library: &Library) {
        let state = state_of(name, device, library, "cv_narrow");
        let table: Vec<u8> = (NARROW_TABLE.iter())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let held = |bytes: &[u8]| {
            let buffer = shared(name, device, bytes.len() as u64);
            let contents = buffer.contents().expect("a Shared buffer").cast::<u8>();
            for (i, &byte) in bytes.iter().enumerate() {
                // SAFETY: the byte lies in the buffer, which no GPU work uses yet.
                unsafe { contents.as_ptr().add(i).write_volatile(byte) };
            }
            buffer
        };
        let buffers = [held(&narrow_fields()), held(&table)];
        let at_encode = || device.counters().metrics().translations_at_encode;
        let before = at_encode();
        for copied in [false, true] {
            let destination = shared(name, device, u64::from(THREADS) * 4);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            for (index, (buffer, bytes)) in
                (0..).zip(buffers.iter().zip([&narrow_fields()[..], &table]))
            {
                match copied {
                    true => encoder.set_bytes(bytes, index),
                    false => encoder.set_buffer(Some(buffer), 0, index),
                }
                .unwrap_or_else(|error| panic!("{name}: argument {index}: {error}"));
            }
            (encoder.set_buffer(Some(&destination), 0, 2)).expect("the destination");
            (encoder.dispatch_threads([THREADS, 1, 1], [64, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let contents = (destination.contents())
                .expect("a Shared buffer")
                .cast::<u32>();
            for index in 0..THREADS {
                // SAFETY: the buffer is alive and holds `THREADS` words, and its work completed.
                let word = unsafe { contents.as_ptr().add(index as usize).read_volatile() };
                assert_eq!(
                    word,
                    narrow_word(index),
                    "{name}: thread {index}'s word, the arguments copied: {copied}"
                );
            }
        }
        assert_eq!(at_encode(), before, "{name}: a variant made at a dispatch");
        println!(
            "{name}: uniform views {}: narrow fields of constant arguments read",
            device.core().constant_views
        );
    }

    /// [`narrow_case`] in the device's own form.
    #[test]
    fn every_device_reads_narrow_fields_of_constant_arguments() {
        let fixture = fixture();
        each_device(|name, _, device| {
            narrow_case(name, &device, &fixture);
        });
    }

    /// [`narrow_case`] on the device described as [`storage_range_raised`] says, which binds both
    /// arguments as uniform buffers where its other answers allow.
    #[test]
    fn every_device_reads_narrow_fields_through_uniform_views() {
        let fixture = fixture();
        each_device_with(storage_range_raised, |name, _, device| {
            if !binds(name, &device) {
                return;
            }
            narrow_case(name, &device, &fixture);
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
        let fixture = fixture();
        each_device(|name, _, device| {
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
        let fixture = fixture();
        each_device(|name, _, device| {
            if !binds(name, &device) {
                return;
            }
            let base = device.translator().profile().uniform_base_alignment();
            if base <= 16 {
                skipped(name, format_args!("a uniform base alignment of {base}"));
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
        let fixture = fixture();
        each_device(|name, _, device| {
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
        let fixture = fixture();
        // A zero table leaves each thread's fold its index.
        let want: Vec<u32> = (0..THREADS).collect();
        each_device(|name, _, device| {
            if !binds(name, &device) {
                return;
            }
            let state = lowered(name, &device, &fixture);
            let at_encode = || device.counters().metrics().translations_at_encode;
            // Below every device's `maxUniformBufferRange` (16 KiB at least), so only the length
            // decides.
            for (len, made) in [(4096 + 40, 1), (4096, 0)] {
                let Some((fd, _memfd)) = dma_buf(8192) else {
                    skipped(name, "no /dev/udmabuf here");
                    return;
                };
                let block = match device.import_dma_buf((fd, len), len, None) {
                    Ok((block, _)) => block,
                    // No import of a dma-buf of host pages here, of any length.
                    Err(Error::Limit(
                        error @ (crate::Limit::NoImport { .. }
                        | crate::Limit::ImportType { .. }
                        | crate::Limit::ImportCoherence { .. }),
                    )) => {
                        skipped(
                            name,
                            format_args!("imports no dma-buf of host pages: {error}"),
                        );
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

    /// A kernel written for this test, as AIR text (no MSL source): its two constant-space
    /// arguments read at constant offsets, `head` at its word 0 and `params` at its words 0 and
    /// 11, the three words stored at `out[0..3]`.
    const CHUNK_WORDS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @chunk_words(ptr addrspace(2) noundef readonly %head, ptr addrspace(2) noundef readonly %params, ptr addrspace(1) %out, i32 %t) {
entry:
  %h = load i32, ptr addrspace(2) %head, align 4
  %w0 = load i32, ptr addrspace(2) %params, align 4
  %p11 = getelementptr inbounds i32, ptr addrspace(2) %params, i64 11
  %w11 = load i32, ptr addrspace(2) %p11, align 4
  store i32 %h, ptr addrspace(1) %out, align 4
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  store i32 %w0, ptr addrspace(1) %q1, align 4
  %q2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 2
  store i32 %w11, ptr addrspace(1) %q2, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @chunk_words, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"head"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"params"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
"#;

    /// The upload chunk: a Managed buffer of 64 KiB, a consumer's slab of `setBytes` puts.
    const CHUNK: u64 = 64 << 10;
    /// Each part's bind offsets of `head` and `params` in the chunk, one dispatch a part.
    const PARTS: [(u64, u64); 10] = [
        (0, 512),
        (768, 1280),
        (1792, 2304),
        (1792, 2304),
        (1792, 2304),
        (1792, 2304),
        (3328, 3840),
        (4096, 4608),
        (4864, 5376),
        (5632, 6400),
    ];
    /// The bytes of each put at a part's `head` offset.
    const HEAD_PUT: u64 = 448;
    /// The bytes of each put at a part's `params` offset: a 176-byte struct.
    const PARAMS_PUT: u64 = 176;
    /// The other puts, of 256 bytes each, between the parts' own.
    const OTHER_PUTS: [u64; 3] = [2560, 2816, 3072];
    /// The end of the last put: the chunk's written extent.
    const WRITTEN: u64 = 6400 + PARAMS_PUT;

    /// The word the puts write at byte `at` of the chunk: never 0.
    fn put_word(at: u64) -> u32 {
        0x5a00_0000 | (at / 4) as u32
    }

    /// Writes `bytes` bytes at byte `at` of `chunk`'s consumer bytes: zeros where `zeros`, else
    /// the puts' words ([`put_word`]).
    fn put(chunk: &Buffer, at: u64, bytes: u64, zeros: bool) {
        let contents = chunk
            .contents()
            .expect("the consumer's bytes")
            .cast::<u32>();
        for word in (at..at + bytes).step_by(4) {
            let value = if zeros { 0 } else { put_word(word) };
            // SAFETY: the word lies in the chunk, and no GPU work reads it meanwhile.
            unsafe { (contents.as_ptr().add((word / 4) as usize)).write_volatile(value) };
        }
    }

    /// The words each of [`PARTS`] read, one command buffer each, committed and completed in
    /// turn, from a chunk made the way a consumer makes its slab (its consumer bytes at 64 KiB in
    /// a Shared block, and its device copy, where the device keeps one, at 64 KiB in a Private
    /// block, the copy holding the consumer's bytes from the make), zeros at the make, one
    /// commit naming another buffer before the puts, then every put, then `didModifyRange:` of
    /// the chunk from its start to the end of the last put ([`WRITTEN`]).
    fn chunk_reads(name: &str, device: &Device, state: &ComputePipelineState) -> Vec<[u32; 3]> {
        let cpu = (device.take_block(MemoryClass::Shared, 2 * CHUNK))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let copy = match device.has_unified_memory() {
            true => None,
            false => Some(
                (device.take_block(MemoryClass::Private, 2 * CHUNK))
                    .unwrap_or_else(|error| panic!("{name}: {error}")),
            ),
        };
        let at = copy.as_ref().map(|copy| (copy.id, CHUNK));
        let chunk = (device.new_managed_buffer((cpu.id, CHUNK), at, CHUNK, CHUNK))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        put(&chunk, 0, CHUNK, true);
        let queue = device.new_command_queue(1).expect("a queue");
        let out = shared(name, device, 16 * PARTS.len() as u64);
        let dispatch = |head: (&Buffer, u64), params: (&Buffer, u64), at: u64| {
            dispatched_on(name, &queue, state, |encoder| {
                encoder.set_buffer(Some(head.0), head.1, 0)?;
                encoder.set_buffer(Some(params.0), params.1, 1)?;
                encoder.set_buffer(Some(&out), at, 2)?;
                encoder.dispatch_threads([1, 1, 1], [1, 1, 1])
            });
        };
        // A commit before the puts that names another buffer: it takes the make's copy of the
        // chunk's first bytes, zeros.
        let other = shared(name, device, 256);
        dispatch((&other, 0), (&other, 0), 0);
        for &(head, params) in &PARTS {
            put(&chunk, head, HEAD_PUT, false);
            put(&chunk, params, PARAMS_PUT, false);
        }
        for at in OTHER_PUTS {
            put(&chunk, at, 256, false);
        }
        (chunk.did_modify_range(0, WRITTEN)).unwrap_or_else(|error| panic!("{name}: {error}"));
        for (part, &(head, params)) in PARTS.iter().enumerate() {
            dispatch((&chunk, head), (&chunk, params), 16 * part as u64);
        }
        let contents = out.contents().expect("a Shared buffer").cast::<u32>();
        (0..PARTS.len())
            .map(|part| {
                // SAFETY: the buffer is alive, holds the part's three words, and its work
                // completed.
                [0, 1, 2].map(|k| unsafe { contents.as_ptr().add(4 * part + k).read_volatile() })
            })
            .collect()
    }

    /// The words a part reads where its arguments read the puts.
    fn put_reads((head, params): (u64, u64)) -> [u32; 3] {
        [put_word(head), put_word(params), put_word(params + 44)]
    }

    /// The chunk on `device`, its puts noted to their end: every part reads its puts, as Metal
    /// owes a command buffer committed after `didModifyRange:` of the bytes it accesses
    /// (`MTLBuffer.h`), and no variant is made at a dispatch.
    fn chunk_case(name: &str, device: &Device, library: &Library) {
        let function = library.function("chunk_words").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let core = device.core();
        let form = match (core.constant_views, device.has_unified_memory()) {
            (true, false) => "uniform views, two copies",
            (true, true) => "uniform views, one copy",
            (false, false) => "storage, two copies",
            (false, true) => "storage, one copy",
        };
        let metrics = || device.counters().metrics();
        let before = metrics();
        let noted = chunk_reads(name, device, &state);
        let after = metrics();
        let wrong: Vec<usize> = (0..PARTS.len())
            .filter(|&part| noted[part] != put_reads(PARTS[part]))
            .collect();
        for &part in &wrong {
            println!(
                "{name}: {form}: noted to {WRITTEN}: part {part} read {:08x?}, the puts {:08x?}",
                noted[part],
                put_reads(PARTS[part])
            );
        }
        assert!(
            wrong.is_empty(),
            "{name}: {form}: parts {wrong:?} of a chunk noted to its end read other words"
        );
        assert_eq!(
            after.translations_at_encode, before.translations_at_encode,
            "{name}: {form}: a variant made at a dispatch"
        );
        println!(
            "{name}: {form}: noted to {WRITTEN}: every part read its puts, word 11 at 6444 {:08x}; \
             {} bytes captured",
            noted[9][2],
            after.managed_bytes_captured - before.managed_bytes_captured
        );
    }

    /// The assembled [`CHUNK_WORDS`].
    fn chunk_library() -> Library {
        Library::from_air(&llvm_assemble_text(CHUNK_WORDS)).expect("the library")
    }

    /// A consumer's upload chunk in the device's own form, with one copy and with two: each part
    /// a command buffer of its own reads the puts noted before its commit.
    #[test]
    fn every_device_reads_a_managed_chunk_s_noted_puts_through_constant_arguments() {
        let library = chunk_library();
        each_device_in_both_forms(|name, _, device| {
            chunk_case(name, &device, &library);
        });
    }

    /// The options of a device whose translator reads a `maxStorageBufferRange` of
    /// `u32::MAX` in place of the device's own (`DeviceOptions::described`), which binds a
    /// kernel's buffer arguments and its constant-space arguments through descriptors
    /// (`DeviceProfile::binds_constant_buffers`) where the device's other answers allow: a
    /// device whose range is below 2 GiB, lavapipe's among them, runs the uniform views so.
    /// Every buffer the test binds is far below the device's own range.
    fn storage_range_raised() -> DeviceOptions {
        DeviceOptions {
            described: Some(|mut description| {
                description.limits.max_storage_buffer_range = u32::MAX;
                description
            }),
            ..DeviceOptions::default()
        }
    }

    /// [`every_device_reads_a_managed_chunk_s_noted_puts_through_constant_arguments`] through
    /// uniform views. A liberty: the device is described with its `maxStorageBufferRange` raised
    /// to `u32::MAX` ([`storage_range_raised`]), which no device reports; with it a device whose
    /// own range alone keeps it from binding constant-space arguments as uniform buffers,
    /// lavapipe's 128 MiB, binds them so, as a discrete GPU's runtime does.
    #[test]
    fn every_device_reads_a_managed_chunk_s_noted_puts_through_uniform_views() {
        let library = chunk_library();
        each_device_in_both_forms_with(storage_range_raised, |name, _, device| {
            if !binds(name, &device) {
                return;
            }
            chunk_case(name, &device, &library);
        });
    }

    /// A table a dispatch writes between two dispatches that read it through a uniform view, over
    /// and over: each read sees the write before it, in one serial encoder, and with an encoder a
    /// dispatch, where the writing encoder's end owes the barrier the next one's dispatch pays.
    #[test]
    fn every_device_reads_what_a_dispatch_wrote_through_a_uniform_view() {
        const ROUNDS: u64 = 8;
        const FOLDS: u64 = THREADS as u64 * 4;
        let fixture = fixture();
        each_device_with(storage_range_raised, |name, _, device| {
            if !binds(name, &device) {
                return;
            }
            let state = lowered(name, &device, &fixture);
            // The bind offset of the source table a round's write folds.
            let from = |round: u64| 1024 * round;
            let source = table(name, &device, from(ROUNDS) + TABLE);
            for encoder_a_dispatch in [false, true] {
                let written = table(name, &device, TABLE);
                let out = shared(name, &device, (ROUNDS + 1) * FOLDS);
                // Each dispatch's table and destination, with their offsets.
                let mut dispatches = vec![((&written, 0), (&out, 0))];
                for round in 1..=ROUNDS {
                    dispatches.push(((&source, from(round)), (&written, 0)));
                    dispatches.push(((&written, 0), (&out, round * FOLDS)));
                }
                let before = device.counters().metrics();
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let runs = match encoder_a_dispatch {
                    true => 1,
                    false => dispatches.len(),
                };
                for run in dispatches.chunks(runs) {
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    encoder.set_compute_pipeline_state(&state).expect("a state");
                    for &((table, at), (destination, to)) in run {
                        (encoder.set_buffer(Some(table), at, 0)).expect("the table");
                        (encoder.set_buffer(Some(destination), to, 1)).expect("the destination");
                        (encoder.dispatch_threads([THREADS, 1, 1], [64, 1, 1]))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                    }
                    encoder.end_encoding();
                }
                ran(name, &command_buffer);
                let after = device.counters().metrics();
                let contents = out.contents().expect("a Shared buffer").cast::<u32>();
                let wrong: Vec<u64> = (0..=ROUNDS)
                    .filter(|&round| {
                        // The round's table: its first words the folds its write made.
                        let word = |i: u32| match round > 0 && i < THREADS {
                            true => fold(i, from(round)),
                            false => entry(i),
                        };
                        (0..THREADS).any(|index| {
                            let at = (round * u64::from(THREADS)) as usize + index as usize;
                            // SAFETY: the word lies in the buffer, whose work completed.
                            let read = unsafe { contents.as_ptr().add(at).read_volatile() };
                            read != fold_words(index, word)
                        })
                    })
                    .collect();
                println!(
                    "{name}: a table written between reads: an encoder a dispatch \
                     {encoder_a_dispatch}: uniform views {}, {} hazard barriers, {} at an \
                     encoder's end, rounds wrong {wrong:?}",
                    device.core().constant_views,
                    after.dispatch_hazard_barriers - before.dispatch_hazard_barriers,
                    after.dispatch_encoder_end_barriers - before.dispatch_encoder_end_barriers,
                );
                assert_eq!(
                    after.translations_at_encode, before.translations_at_encode,
                    "{name}: a variant made at a dispatch"
                );
                assert!(
                    wrong.is_empty(),
                    "{name}: an encoder a dispatch {encoder_a_dispatch}: rounds {wrong:?} read \
                     other words"
                );
            }
        });
    }
}

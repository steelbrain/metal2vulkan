//! Large textures over a buffer, under a device cfg on every device of the cfg's kind: an
//! `RGBA8Unorm` texture of 4032x3024 texels at the device's own pitch over a Shared, a Managed and
//! a Private buffer in a block of its own, taken for buffers alone and longer than the pool's unit.
//! Kernels write a slow gradient, one colour and noise, bytes a driver compresses and bytes it does
//! not, through the buffer and through the texture, in turn over the same memory, and count through
//! both the texels that are not the ones written: none is, whichever way they went in and came out,
//! with 128 MiB of other memory written between, so that the device's caches let the texels go.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::floor::DriverBug;
    use crate::tests::command::on_device::{dispatched_on, each_device, each_device_with};
    use crate::tests::copy_over::on_device::{fill_with, run};
    use crate::tests::draw::on_device::{first_words, kernel_state, library, write};
    use crate::texture::TextureObject;
    use crate::{
        Buffer, Device, DeviceOptions, IndexClass, MemoryClass, PixelFormat, StorageMode,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use ash::vk;
    use metal2vulkan_devtools::fixtures_dir;

    const WIDTH: u32 = 4032;
    const HEIGHT: u32 = 3024;
    /// The other memory written between a write and its count: more than a GPU's last cache holds.
    const BETWEEN: u64 = 128 << 20;

    /// What each picture reads wrong in every direction over a buffer of each of `storages`, in
    /// device-local memory where it is not Shared, in blocks taken for buffers alone where
    /// `buffers`: a line for each that did.
    fn wrong_over(
        name: &str,
        device: &Device,
        storages: &[StorageMode],
        buffers: bool,
    ) -> Vec<String> {
        let kernels = library(&fixtures_dir().join("forms").join("large_overs.ll"));
        let state = |entry| kernel_state(device, &kernels, entry);
        let written = [state("rows_written"), state("texels_written")];
        let counted = [state("rows_counted"), state("texels_counted")];
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let answer = (device.minimum_linear_texture_alignment(d.pixel_format))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let pitch = (4 * u64::from(WIDTH)).next_multiple_of(answer);
        let len = pitch * u64::from(HEIGHT);
        let take = |class, len| {
            match buffers {
                true => device.take_buffer_block(class, len),
                false => device.take_block(class, len),
            }
            .unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let words = take(MemoryClass::Shared, 256);
        let between = (device.take_block(MemoryClass::Private, BETWEEN))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let buffer = |block, at, len| {
            (device.new_buffer(block, at, len, None)).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let (how, wrong) = (buffer(words.id, 0, 16), buffer(words.id, 16, 8));
        let others = buffer(between.id, 0, BETWEEN);
        let queue = device.new_command_queue(4).expect("a queue");
        let (mut seed, mut bad) = (0, Vec::new());
        for (index, storage) in (4096..).zip(storages.iter().copied()) {
            let block = take(
                match storage {
                    StorageMode::Private => MemoryClass::Private,
                    _ => MemoryClass::Shared,
                },
                len,
            );
            let over: Buffer = match storage {
                StorageMode::Managed => {
                    crate::tests::managed::on_device::new_managed(device, block.id, 0, len, 0)
                        .unwrap_or_else(|e| panic!("{name}: {storage:?}: {e}"))
                }
                _ => buffer(block.id, 0, len),
            };
            let spilled = device.counters().gauges().spilled_bytes;
            assert_eq!(spilled, 0, "{name}: {storage:?}: in the host's memory");
            let texture = (over.new_texture(&d, Some(index), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {storage:?}: {e}"));
            let copied = texture.copied_over().is_some() || texture.managed_over().is_some();
            println!(
                "large overs: {name}: {storage:?}: {len} bytes, rows {pitch} apart, {}",
                if copied {
                    "an image of its own"
                } else {
                    "in place"
                }
            );
            let dispatch = |state, buffers: &[&Buffer]| {
                dispatched_on(name, &queue, state, |encoder| {
                    for (index, buffer) in (0..).zip(buffers) {
                        encoder.set_buffer(Some(buffer), 0, index)?;
                    }
                    encoder.set_texture(Some(&texture), 0)?;
                    encoder.dispatch_threads([WIDTH, HEIGHT, 1], [16, 16, 1])
                });
            };
            for (kind, holds) in (0u32..).zip(["a gradient", "one colour", "noise"]) {
                for (into, out) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    seed += 1;
                    let words = [(pitch / 4) as u32, kind, seed, 0];
                    write(&how, &words.map(u32::to_le_bytes).concat());
                    write(&wrong, &[0; 8]);
                    dispatch(&written[into], &[&how, &over]);
                    run(name, &queue, |cb| fill_with(cb, &others, seed as u8));
                    dispatch(&counted[out], &[&how, &wrong, &over]);
                    let count = first_words(&wrong, 1)[0];
                    let line = format!(
                        "{storage:?}, {holds}, {} to {}: {count} wrong texels",
                        ["buffer", "texture"][into],
                        ["buffer", "texture"][out]
                    );
                    println!("large overs: {name}: {line}");
                    if count > 0 {
                        bad.push(line);
                    }
                }
            }
            drop((texture, over));
            (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        drop((how, wrong, others, queue));
        for block in [words, between] {
            (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        bad
    }

    #[test]
    fn every_device_reads_a_large_texture_and_its_buffer_as_the_other_wrote_them() {
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 3)).expect("a grant");
            let storages = [
                StorageMode::Shared,
                StorageMode::Managed,
                StorageMode::Private,
            ];
            let bad = wrong_over(name, &device, &storages, true);
            assert!(bad.is_empty(), "{name}: {bad:#?}");
        });
    }

    /// The driver-bug row `AliasCompression` on memory a card is known to compress under the buffer
    /// and not under the image: the device's own rows for capture and replay lifted, so its pool
    /// makes that memory, and its host-visible device memory read as of the Private type's heap,
    /// whatever its own size, so blocks for buffers alone take it. The pictures read right in such
    /// blocks. In Private blocks for anything, which the row does not mend, what they read is
    /// printed and not judged: on an RTX 2080 the gradient reads wrong there. The state is that
    /// card's stand-in for the one the row is for, an RTX 40's ordinary memory, and is not it.
    #[test]
    fn a_device_that_compresses_one_side_reads_right_in_blocks_for_buffers_alone() {
        let options = || DeviceOptions {
            lifted_bugs: &[DriverBug::CaptureReplay],
            driver_bugs: &[DriverBug::AliasCompression],
            memory: Some(|memory| {
                let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
                let types = &mut memory.memory_types[..memory.memory_type_count as usize];
                let first = (types.iter())
                    .find(|kind| kind.property_flags.contains(local))
                    .map_or(0, |kind| kind.heap_index);
                (types.iter_mut())
                    .filter(|kind| kind.property_flags.contains(local))
                    .for_each(|kind| kind.heap_index = first);
            }),
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            assert!(device.core().buffer_memory.is_some(), "{name}: kept apart");
            (device.grant_indices(IndexClass::Texture, 4096, 2)).expect("a grant");
            let replays = device.buffer_device_address_capture_replay();
            let private = [StorageMode::Private];
            let without = wrong_over(name, &device, &private, false);
            println!(
                "large overs: {name}: capture and replay {replays}: in a block for anything: {:?}",
                without
            );
            let both = [StorageMode::Managed, StorageMode::Private];
            let bad = wrong_over(name, &device, &both, true);
            assert!(bad.is_empty(), "{name}: {bad:#?}");
        });
    }
}

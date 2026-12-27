//! An import of a dma-buf of a device's own memory, which the host never maps
//! (`Device::import_dma_buf`, `crate::import::dma_buf_type`), under a device cfg on every device of
//! the cfg's kind. One device exports a block of its Private type as a dma-buf, as a video
//! decoder's driver does, and a second one of the same GPU imports it: where the fd's query offers
//! no type the host maps, the import is Private and each submission that uses it hands it over
//! (`crate::handed`). Each device then writes and the other reads, in turn, twice, through a buffer
//! over the block and through a texture over that buffer. A zeroed buffer in the block holds zeros.
//! Elsewhere the import is Shared, or refused by the rule at the query. Memory the second device
//! takes afterwards holds what is written to it.

#[cfg(all(target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
mod on_device {
    use crate::tests::command::on_device::{each_device, physical_of, ran};
    use crate::tests::draw::on_device::{bytes_of, write, Buffers};
    use crate::tests::skips::skipped;
    use crate::tests::surface::on_device::exports;
    use crate::{
        BlitCommandEncoder, Buffer, BufferLayout, CommandQueue, Device, DeviceOptions, Error,
        ExportHandle, IndexClass, Limit, MemoryClass, PixelFormat, StorageMode, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };
    use ash::vk::MemoryPropertyFlags as Flags;

    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 8;
    /// A page, sixteen, and two lengths past a mebibyte, one of them a page past it.
    const LENS: [u64; 4] = [4 << 10, 64 << 10, (1 << 20) + (4 << 10), 6 << 20];

    /// Runs `encode` in a command buffer of its own on `queue`, and waits for it.
    fn run(name: &str, queue: &CommandQueue, encode: impl FnOnce(&mut BlitCommandEncoder)) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        encode(&mut encoder);
        encoder.end_encoding();
        ran(name, &command_buffer);
    }

    fn pattern(len: u64, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|at| (at % 251) as u8 ^ (at >> 8) as u8 ^ seed)
            .collect()
    }

    fn wrong(got: &[u8], want: &[u8]) -> usize {
        got.iter().zip(want).filter(|(a, b)| a != b).count()
    }

    /// Copies `len` bytes of `from` into `to`.
    fn copied(name: &str, queue: &CommandQueue, (from, to): (&Buffer, &Buffer), len: u64) {
        run(name, queue, |encoder| {
            (encoder.copy_from_buffer_to_buffer(from, 0, to, 0, len))
                .unwrap_or_else(|error| panic!("{name}: a copy: {error}"));
        });
    }

    #[test]
    fn a_dma_buf_of_device_memory_is_private_and_each_side_reads_the_other_s_write() {
        each_device(|name, instance, device| {
            if !exports(&device, ExportHandle::DmaBuf) {
                skipped(name, "exports no dma-buf");
                return;
            }
            let other = (Device::new(&physical_of(instance, &device), DeviceOptions::default()))
                .unwrap_or_else(|error| panic!("{name}: a second device: {error}"));
            // SAFETY: the physical device is the instance's.
            let memory = unsafe {
                let raw = other.raw();
                (raw.instance).get_physical_device_memory_properties(raw.physical_device)
            };
            // The device-local types the host does not map.
            let alone = (memory.memory_types_as_slice().iter().enumerate())
                .filter(|(_, kind)| {
                    let flags = kind.property_flags;
                    flags.contains(Flags::DEVICE_LOCAL) && !flags.contains(Flags::HOST_VISIBLE)
                })
                .fold(0u32, |bits, (index, _)| bits | 1 << index);
            let first = IndexClass::Texture.range().start;
            (other.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            // Those with no flag, which tell nothing.
            let bare = (memory.memory_types_as_slice().iter().enumerate())
                .filter(|(_, kind)| kind.property_flags.is_empty())
                .fold(0u32, |bits, (index, _)| bits | 1 << index);
            for len in LENS {
                passed(
                    &format!("{name}, {len} bytes"),
                    (&device, &other),
                    [alone, bare],
                    len,
                );
                later(name, &other);
            }
        });
    }

    /// Memory `device` takes after an import holds what is written to it, of the Private type and
    /// of the Shared one.
    fn later(name: &str, device: &Device) {
        const LEN: u64 = 1 << 20;
        let queue = device.new_command_queue(1).expect("a queue");
        let sent = pattern(LEN, 0x5a);
        let [from, between, to] = [
            MemoryClass::Shared,
            MemoryClass::Private,
            MemoryClass::Shared,
        ]
        .map(|class| {
            let block = (device.take_block(class, LEN))
                .unwrap_or_else(|error| panic!("{name}: memory after an import: {error}"));
            (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer")
        });
        write(&from, &sent);
        copied(name, &queue, (&from, &between), LEN);
        copied(name, &queue, (&between, &to), LEN);
        assert_eq!(
            wrong(&bytes_of(&to), &sent),
            0,
            "{name}: memory after an import"
        );
    }

    /// One dma-buf of `len` bytes of `device`'s own memory, imported by `other`, whose device-local
    /// types the host does not map are `alone` and whose types without a flag are `bare`: each
    /// writes and the other reads, twice.
    fn passed(name: &str, (device, other): (&Device, &Device), [alone, bare]: [u32; 2], len: u64) {
        let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let (block, export) = (device.new_exported_block(ExportHandle::DmaBuf, len))
            .unwrap_or_else(|error| panic!("{name}: the export: {error}"));
        ok(block.wait_until_ready());
        let theirs = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
        let from = export.memory_type;
        // The memory's whole length, which the exporter's driver may have rounded up.
        let imported = other.import_dma_buf((export.handle, export.size), export.size, None);
        let (import, taken) = match imported {
            Ok(import) => import,
            Err(Error::Limit(Limit::ImportType {
                offered, listed, ..
            })) => {
                println!(
                    "device_dma_buf: {name}: a dma-buf of type {from} refused: offered \
                     {offered:#x}, listed {listed:#x}"
                );
                assert!(
                    offered & !bare == 0
                        || offered & !(alone | bare) != 0
                        || listed >> (offered & !bare).trailing_zeros() & 1 == 0,
                    "{name}: a dma-buf of device memory alone refused: offered {offered:#x}, \
                     listed {listed:#x}"
                );
                return;
            }
            Err(Error::Limit(Limit::ImportCoherence { .. })) => {
                println!("device_dma_buf: {name}: refused for the Shared type's coherence");
                return;
            }
            Err(error) => panic!("{name}: the import: {error}"),
        };
        let private = alone >> taken & 1 == 1;
        let class = match private {
            true => MemoryClass::Private,
            false => MemoryClass::Shared,
        };
        assert_eq!((import.class, import.contents), (class, None), "{name}");
        let ours = (other.new_buffer(import.id, 0, len, None)).expect("a buffer");

        let first = IndexClass::Texture.range().start;
        let format = PixelFormat::RGBA8Unorm;
        let row = (other.minimum_linear_texture_alignment(format))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .max(u64::from(WIDTH) * 4);
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, HEIGHT);
        d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        d.storage_mode = match private {
            true => StorageMode::Private,
            false => StorageMode::Shared,
        };
        let texture = (ours.new_texture(&d, Some(first), 0, row))
            .unwrap_or_else(|error| panic!("{name}: a texture over the import: {error}"));
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
        };
        let size = [WIDTH, HEIGHT, 1];
        let texels = row * u64::from(HEIGHT);

        let (queue, others) = (
            device.new_command_queue(4).expect("a queue"),
            other.new_command_queue(4).expect("a queue"),
        );
        let (mut held, mut other_held) = (
            Buffers::sized(device, 2 * len),
            Buffers::sized(other, 2 * len),
        );
        let zeros = vec![0u8; len as usize];
        let [staged, read] = [(); 2].map(|()| held.of(device, &zeros[..]));
        let [other_staged, other_read] = [(); 2].map(|()| other_held.of(other, &zeros[..]));
        let before = other.counters().metrics();
        for round in 0..2u8 {
            // The exporter writes, and the importer reads: the bytes, then the texels.
            let sent = pattern(len, 0x35 + round);
            write(&staged, &sent);
            copied(name, &queue, (&staged, &theirs), len);
            if private {
                ok(import.external_writes_done());
            }
            copied(name, &others, (&ours, &other_read), len);
            assert_eq!(wrong(&bytes_of(&other_read), &sent), 0, "{name}: {round}");
            write(&other_read, &zeros);
            run(name, &others, |encoder| {
                let place = TexturePlace::default();
                ok(encoder.copy_from_texture_to_buffer(&texture, place, size, &other_read, layout));
            });
            let seen = bytes_of(&other_read);
            for y in 0..u64::from(HEIGHT) {
                let at = (y * row) as usize..(y * row) as usize + WIDTH as usize * 4;
                assert_eq!(
                    wrong(&seen[at.clone()], &sent[at]),
                    0,
                    "{name}: {round}: row {y} of the texture"
                );
            }
            // The importer writes, texels through the texture and the bytes past them through
            // the buffer, and the exporter reads.
            let answer = pattern(len, 0xa1 + round);
            write(&other_staged, &answer);
            run(name, &others, |encoder| {
                let place = TexturePlace::default();
                ok(encoder.copy_from_buffer(&other_staged, layout, size, &texture, place));
            });
            if len > texels {
                run(name, &others, |encoder| {
                    ok(encoder.copy_from_buffer_to_buffer(
                        &other_staged,
                        texels,
                        &ours,
                        texels,
                        len - texels,
                    ));
                });
            }
            ok(block.external_writes_done());
            copied(name, &queue, (&theirs, &read), len);
            let seen = bytes_of(&read);
            for y in 0..u64::from(HEIGHT) {
                let at = (y * row) as usize..(y * row) as usize + WIDTH as usize * 4;
                assert_eq!(wrong(&seen[at.clone()], &answer[at]), 0, "{name}: {round}");
            }
            let past = texels as usize..;
            let missed = wrong(&seen[past.clone()], &answer[past]);
            assert_eq!(missed, 0, "{name}: {round}: bytes past the texels");
        }
        let after = other.counters().metrics();
        let [acquired, released, copies] = [
            after.external_acquires - before.external_acquires,
            after.external_releases - before.external_releases,
            after.over_copies - before.over_copies,
        ];
        // Every submission of the importer's hands Private memory over, whichever way it reaches
        // it. A Shared import stays the runtime's once its image is.
        let handed = match private {
            true => acquired >= 8 && acquired == released,
            false => released == 0,
        };
        assert!(handed, "{name}: {acquired} acquires, {released} releases");
        if private {
            // A buffer whose bytes Metal zeroes: the GPU fills them, as the host reaches none.
            let zeroed = (other.new_buffer(import.id, 0, len, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: a zeroed buffer: {error}"));
            copied(name, &others, (&zeroed, &other_read), len);
            let left = wrong(&bytes_of(&other_read), &zeros);
            assert_eq!(left, 0, "{name}: bytes of a zeroed buffer");
        }
        println!(
            "device_dma_buf: {name}: a dma-buf of type {from} imported into type {taken}, \
             {class:?}: 2 rounds, {acquired} acquires, {released} releases, {copies} copies of the \
             texture"
        );
    }
}

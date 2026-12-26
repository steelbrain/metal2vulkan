//! Tiled textures made before their bytes are at hand (`Device::new_tiled_texture`,
//! `Texture::set_tiled_source`), under a device cfg, on every device of the cfg's kind. Metal makes
//! a tiled texture over a buffer whose bytes it holds, so no Metal program sees the calls: what
//! holds is that each use reads what a tiled texture over the guest's one buffer reads
//! (`tests/tiled_copies.rs`), and what the runtime holds and refuses meanwhile.
//!
//! - A command buffer that uses two such textures, one through a view too, is refused at its commit
//!   while either was given no bytes (`TiledSourceCause::Never`), lists each once, and commits once
//!   both are named, from two places and pitches of one buffer. It waits for an event first: the
//!   CPU's writes before the signal are read. The consumer's handles of the buffer and its block
//!   went before the commit: an import's release has not run while the command buffer waits, and
//!   runs once it retired. Two fills, and none at a later use.
//! - Bytes named again before any use replace the ones named before, whose import's release runs
//!   with nothing submitted. After a use, a CPU write alone is not seen, and bytes named again are.
//! - Two imports of the same pages, by the host's pointer and by a dma-buf each: a command buffer
//!   that waits for an event, its texture's bytes named through one import, reads what another
//!   queue's command buffer, committed after it, wrote through the other before it signalled; and
//!   so does a use behind such a write on one queue.
//! - Bytes named in the buffer a command buffer before the use wrote are read as written, on one
//!   queue, and across two with an event.
//! - Contents given one (`Texture::import_contents`) serve its first use with no fill, and
//!   `Texture::import_nothing` has it need its bytes named again.
//! - `replace_region` and `get_bytes` of the first level, `did_modify_data`, and a naming for a
//!   texture made otherwise are refused, each by its cause; so are a Private buffer, rows past the
//!   buffer or off a texel and another device's buffer, which leave the bytes named before. A level
//!   past the first is read from the image.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished, physical_of, ran};
    use crate::tests::copy_over::on_device::{blit, run};
    use crate::tests::draw::on_device::write;
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::private_overs::on_device::rows;
    use crate::tests::skips::skipped;
    use crate::tests::surface::on_device::exports;
    use crate::tests::texture_contents::{restore, save};
    use crate::{
        Block, Buffer, CommandBuffer, CommandQueue, Device, DeviceOptions, DispatchType, Error,
        ExportHandle, IndexClass, MemoryClass, PixelFormat, Refusal, Region, Resource,
        ResourceUsage, StorageMode, Texture, TextureDescriptor, TextureType, TextureUsage,
        TiledSourceCause,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    const WIDTH: u32 = 16;
    const HEIGHT: u32 = 4;
    const ROW: u64 = WIDTH as u64 * 4;
    const TEXELS: usize = (ROW * HEIGHT as u64) as usize;
    const LEN: u64 = 65_536;
    const INDEX: u32 = 4096;
    /// The second texture's place in the buffer: its offset and pitch.
    const SECOND: (u64, u64) = (4096 + 12, 3 * ROW + 4);

    fn descriptor() -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        d.usage = TextureUsage::SHADER_READ;
        d
    }

    fn whole() -> Region {
        Region {
            origin: [0; 3],
            size: [WIDTH, HEIGHT, 1],
        }
    }

    /// Bytes of `seed` over a whole buffer.
    fn bytes(seed: u8) -> Vec<u8> {
        (0..LEN).map(|i| (i % 251) as u8 ^ seed).collect()
    }

    /// A device's queue, and textures to read into.
    struct Reads {
        queue: CommandQueue,
        into: Vec<Texture>,
    }

    impl Reads {
        fn new(name: &str, device: &Device) -> Reads {
            (device.grant_indices(IndexClass::Texture, INDEX, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = descriptor();
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Shared;
            let into = || device.new_texture_for_views(&d).expect("a texture");
            Reads {
                queue: device.new_command_queue(4).expect("a queue"),
                into: (0..3).map(|_| into()).collect(),
            }
        }

        /// The texels of the `at`th texture read into.
        fn texels(&self, at: usize) -> Vec<u8> {
            let mut texels = vec![0; TEXELS];
            (self.into[at].image_bytes(&mut texels, ROW, whole(), 0, 0)).expect("its texels");
            texels
        }

        /// `texture`'s texels as the GPU reads them, by a command buffer of their own.
        fn read(&self, name: &str, texture: &Texture) -> Vec<u8> {
            run(name, &self.queue, |command_buffer| {
                blit(command_buffer, texture, &self.into[0])
            });
            self.texels(0)
        }
    }

    fn tiled(device: &Device, index: u32) -> Texture {
        (device.new_tiled_texture(&descriptor(), Some(index))).expect("a tiled texture")
    }

    /// A Shared block of the pool's, and a buffer over it that holds `bytes`.
    fn pooled(device: &Device, bytes: &[u8]) -> (Block, Buffer) {
        let block = (device.take_block(MemoryClass::Shared, LEN)).expect("a Shared block");
        let buffer = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
        write(&buffer, bytes);
        (block, buffer)
    }

    /// Host memory of the test's own, imported, and the flag its release sets.
    struct Import {
        held: Option<(Block, Buffer)>,
        released: Arc<AtomicBool>,
        memory: (std::ptr::NonNull<u8>, std::alloc::Layout),
    }

    impl Import {
        /// Of `bytes`; `None`, said, where the device imports no host memory.
        fn of(name: &str, device: &Device, bytes: &[u8]) -> Option<Import> {
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                skipped(name, "imports no host memory");
                return None;
            };
            let len = LEN.next_multiple_of(alignment);
            let (pointer, memory) = host_memory(len, alignment);
            let (release, released) = releasing();
            // SAFETY: the memory stays allocated until `end`, after the release.
            let (block, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let buffer = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
            write(&buffer, bytes);
            Some(Import {
                held: Some((block, buffer)),
                released,
                memory,
            })
        }

        fn buffer(&self) -> &Buffer {
            &self.held.as_ref().expect("held yet").1
        }

        fn released(&self) -> bool {
            self.released.load(Ordering::SeqCst)
        }

        fn end(mut self, device: &Device) {
            drop(self.held.take());
            wait_until(device, "the import's release", || self.released());
            free(self.memory);
        }
    }

    #[track_caller]
    fn refused<T>(name: &str, what: &str, answer: Result<T, Error>, cause: TiledSourceCause) {
        match answer {
            Err(Error::Refused(Refusal::TiledTextureSource { cause: named })) => {
                assert_eq!(named, cause, "{name}: {what}")
            }
            Err(error) => panic!("{name}: {what}: {error}"),
            Ok(_) => panic!("{name}: {what}: not refused"),
        }
    }

    /// Encodes a blit that fills `buffer` with `value`.
    fn fill(command_buffer: &CommandBuffer, buffer: &Buffer, value: u8) {
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        (encoder.fill_buffer(buffer, 0..LEN, value)).expect("a fill");
        encoder.end_encoding();
    }

    #[test]
    fn every_device_commits_a_tiled_texture_once_its_bytes_are_named() {
        each_device(|name, _, device| {
            let reads = Reads::new(name, &device);
            let [first, second] = [INDEX, INDEX + 1].map(|index| tiled(&device, index));
            let view = (first.new_texture_view(
                PixelFormat::RGBA8Unorm,
                TextureType::Type2D,
                0..1,
                0..1,
                Some(INDEX + 2),
            ))
            .expect("a view");
            let before = device.counters().metrics().tiled_fills;
            let event = device.new_shared_event().expect("a shared event");
            let command_buffer = reads.queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            (encoder.use_resource(Resource::Texture(&view), ResourceUsage::READ))
                .expect("a declaration");
            encoder.end_encoding();
            blit(&command_buffer, &first, &reads.into[0]);
            blit(&command_buffer, &second, &reads.into[1]);
            let listed = || {
                (command_buffer.tiled_textures_without_source())
                    .expect("a list")
                    .len()
            };
            assert_eq!(listed(), 2, "{name}: each once");
            refused(
                name,
                "a commit",
                command_buffer.commit(),
                TiledSourceCause::Never,
            );
            let (old, new) = (bytes(0x11), bytes(0x2d));
            let mut import = Import::of(name, &device, &old);
            let (block, buffer) = match &mut import {
                Some(import) => import.held.take().expect("held"),
                None => pooled(&device, &old),
            };
            first.set_tiled_source(&buffer, 0, ROW).expect("its bytes");
            assert_eq!(listed(), 1, "{name}: the one left");
            refused(
                name,
                "a second",
                command_buffer.commit(),
                TiledSourceCause::Never,
            );
            let (offset, pitch) = SECOND;
            (second.set_tiled_source(&buffer, offset, pitch)).expect("its bytes");
            assert_eq!(listed(), 0, "{name}: none left");
            command_buffer
                .commit()
                .expect("a commit once both are named");
            // The CPU's writes until the signal are the fills'.
            write(&buffer, &new);
            // Every handle of the consumer's goes while the command buffer waits.
            drop((block, buffer));
            std::thread::sleep(Duration::from_millis(50));
            if let Some(import) = &import {
                assert!(!import.released(), "{name}: released while a use waits");
            }
            event.set_signaled_value(1);
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(reads.texels(0), rows(&new, ROW), "{name}: the first");
            let placed = rows(&new[offset as usize..], pitch);
            assert_eq!(reads.texels(1), placed, "{name}: the second");
            drop(command_buffer);
            if let Some(import) = import {
                import.end(&device);
            }
            assert_eq!(reads.read(name, &first), rows(&new, ROW), "{name}: again");
            let fills = device.counters().metrics().tiled_fills - before;
            assert_eq!(fills, 2, "{name}: one fill a texture");
        });
    }

    #[test]
    fn every_device_takes_the_bytes_named_last() {
        each_device(|name, _, device| {
            let reads = Reads::new(name, &device);
            let texture = tiled(&device, INDEX);
            let before = device.counters().metrics().tiled_fills;
            let (a, b, c) = (bytes(0x11), bytes(0x22), bytes(0x33));
            // Named and never read: gone at the next naming, with nothing submitted.
            let unread = Import::of(name, &device, &a);
            if let Some(import) = &unread {
                (texture.set_tiled_source(import.buffer(), 0, ROW)).expect("its bytes");
            }
            let (_block, buffer) = pooled(&device, &b);
            (texture.set_tiled_source(&buffer, 0, ROW)).expect("its bytes");
            if let Some(import) = unread {
                import.end(&device);
            }
            assert_eq!(reads.read(name, &texture), rows(&b, ROW), "{name}: B");
            write(&buffer, &c);
            assert_eq!(reads.read(name, &texture), rows(&b, ROW), "{name}: a copy");
            (texture.set_tiled_source(&buffer, 0, ROW)).expect("its bytes");
            assert_eq!(reads.read(name, &texture), rows(&c, ROW), "{name}: C");
            let fills = device.counters().metrics().tiled_fills - before;
            assert_eq!(fills, 2, "{name}: one a naming that was read");
        });
    }

    /// Reads a texture whose bytes `view` names behind a GPU write through `other`: across two
    /// queues with an event, the reader committed first, then on one queue.
    fn reads_what_the_other_wrote(
        name: &str,
        device: &Device,
        what: &str,
        (view, other): (&Buffer, &Buffer),
    ) {
        let reads = Reads::new(name, device);
        let texture = tiled(device, INDEX);
        let writer = device.new_command_queue(4).expect("a queue");
        let event = device.new_event().expect("an event");
        (texture.set_tiled_source(view, 0, ROW)).expect("its bytes");
        let reader = reads.queue.command_buffer().expect("a command buffer");
        reader.encode_wait_for_event(&event, 1).expect("a wait");
        blit(&reader, &texture, &reads.into[0]);
        reader.commit().expect("a commit");
        run(name, &writer, |command_buffer| {
            fill(command_buffer, other, 0x5a);
            command_buffer
                .encode_signal_event(&event, 1)
                .expect("a signal");
        });
        finished(name, &reader);
        assert_eq!(
            reads.texels(0),
            [0x5a; TEXELS],
            "{name}: {what}: two queues"
        );
        (texture.set_tiled_source(view, 0, ROW)).expect("its bytes");
        let written = reads.queue.command_buffer().expect("a command buffer");
        fill(&written, other, 0x77);
        written.commit().expect("a commit");
        assert_eq!(
            reads.read(name, &texture),
            [0x77; TEXELS],
            "{name}: {what}: one queue"
        );
        println!("tiled_sources: {name}: {what}: both read");
    }

    #[test]
    fn every_device_fills_from_the_buffer_the_gpu_wrote() {
        each_device(|name, _, device| {
            let (_block, buffer) = pooled(&device, &bytes(0x11));
            reads_what_the_other_wrote(name, &device, "one buffer", (&buffer, &buffer));
        });
    }

    #[test]
    fn every_device_fills_through_one_import_what_the_gpu_wrote_through_another() {
        each_device(|name, _, device| {
            let Some(import) = Import::of(name, &device, &bytes(0x11)) else {
                return;
            };
            let (pointer, layout) = import.memory;
            // SAFETY: the memory stays allocated until `end`, after this import went.
            let again = unsafe { device.import_host_memory(pointer, layout.size() as u64, None) };
            match again {
                Ok((block, _)) => {
                    let other = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
                    let both = (import.buffer(), &other);
                    reads_what_the_other_wrote(name, &device, "two imports by pointer", both);
                    drop((block, other));
                    assert!(
                        (device.wait_idle(Duration::from_secs(60))).expect("a wait"),
                        "{name}: idle"
                    );
                }
                Err(_) => skipped(name, "takes no second import of one address range"),
            }
            import.end(&device);
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn every_device_fills_through_one_dma_buf_what_the_gpu_wrote_through_another() {
        use crate::tests::import::on_device::{memfd, udmabuf};
        use crate::Limit;
        each_device(|name, _, device| {
            if device.core().imports.dma_buf.is_none() {
                return skipped(name, "imports no dma-buf");
            }
            let pages = memfd(LEN);
            let mut imports = Vec::new();
            for _ in 0..2 {
                let Some(fd) = udmabuf(&pages, 0, LEN) else {
                    return skipped(name, "no /dev/udmabuf here");
                };
                match device.import_dma_buf((fd, LEN), LEN, None) {
                    Ok((block, _)) => {
                        let buffer = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
                        imports.push((block, buffer));
                    }
                    Err(Error::Limit(Limit::ImportType { .. } | Limit::ImportCoherence { .. })) => {
                        return skipped(name, "no type taken for the dma-buf");
                    }
                    Err(error) => panic!("{name}: an import: {error}"),
                }
            }
            let both = (&imports[0].1, &imports[1].1);
            reads_what_the_other_wrote(name, &device, "two dma-bufs of the same pages", both);
        });
    }

    #[test]
    fn every_device_saves_and_restores_a_tiled_texture_with_its_bytes_to_come() {
        each_device(|name, _, device| {
            let idle = || {
                let idle = device.wait_idle(Duration::from_secs(60)).expect("a wait");
                assert!(idle, "{name}: idle");
            };
            let reads = Reads::new(name, &device);
            let (_block, buffer) = pooled(&device, &bytes(0x11));
            let [from, to] = [INDEX, INDEX + 1].map(|index| tiled(&device, index));
            idle();
            assert!(from.contents_info().expect("an answer").is_none(), "{name}");
            (from.set_tiled_source(&buffer, 0, ROW)).expect("its bytes");
            assert!(from.contents_info().expect("an answer").is_none(), "{name}");
            let texels = reads.read(name, &from);
            idle();
            let (info, pieces) = save(name, &from);
            restore(name, &to, &info, &pieces);
            let before = device.counters().metrics().tiled_fills;
            assert_eq!(reads.read(name, &to), texels, "{name}: the contents given");
            let fills = device.counters().metrics().tiled_fills - before;
            assert_eq!(fills, 0, "{name}: nothing owed over them");
            idle();
            to.import_nothing().expect("a restore of nothing");
            assert!(to.contents_info().expect("an answer").is_none(), "{name}");
            let command_buffer = reads.queue.command_buffer().expect("a command buffer");
            blit(&command_buffer, &to, &reads.into[0]);
            refused(
                name,
                "a commit",
                command_buffer.commit(),
                TiledSourceCause::Never,
            );
            (to.set_tiled_source(&buffer, 0, ROW)).expect("its bytes");
            ran(name, &command_buffer);
            assert_eq!(reads.texels(0), texels, "{name}: its bytes");
        });
    }

    #[test]
    fn every_device_refuses_what_a_tiled_texture_s_bytes_to_come_do_not_take() {
        each_device(|name, instance, device| {
            let reads = Reads::new(name, &device);
            let mut d = descriptor();
            d.mipmap_level_count = 2;
            let texture = (device.new_tiled_texture(&d, Some(INDEX))).expect("a tiled texture");
            let a = bytes(0x11);
            let (_block, buffer) = pooled(&device, &a);
            (texture.set_tiled_source(&buffer, 0, ROW)).expect("its bytes");
            let mut texels = vec![0x5a; TEXELS];
            let bytes_cause = TiledSourceCause::Bytes;
            refused(
                name,
                "replace_region",
                texture.replace_region(whole(), 0, 0, texels.as_slice().into(), ROW, 0),
                bytes_cause,
            );
            refused(
                name,
                "get_bytes",
                texture.get_bytes(&mut texels, ROW, 0, whole(), 0, 0),
                bytes_cause,
            );
            refused(
                name,
                "did_modify_data",
                texture.did_modify_data(),
                TiledSourceCause::Modified,
            );
            let over = (buffer.new_tiled_texture(&descriptor(), Some(INDEX + 1), 0, ROW))
                .expect("a tiled texture over the buffer");
            for other in [&over, &reads.into[0]] {
                refused(
                    name,
                    "a naming for another texture",
                    other.set_tiled_source(&buffer, 0, ROW),
                    TiledSourceCause::Texture,
                );
            }
            let gpu = (device.take_block(MemoryClass::Private, LEN)).expect("a Private block");
            // An exported block is Private too: no buffer whose memory each submission hands over
            // (`Memory::handed_family`) is ever named, after the encodes that note one.
            let export = (ExportHandle::ALL.into_iter()).find(|&handle| exports(&device, handle));
            let exported = export.map(|handle| {
                (device.new_exported_block(handle, LEN)).unwrap_or_else(|error| {
                    panic!("{name}: an exported block, {handle:?}: {error}");
                })
            });
            let blocks = [Some(&gpu), exported.as_ref().map(|(block, _)| block)];
            for block in blocks.into_iter().flatten() {
                let private = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
                assert!(
                    matches!(
                        texture.set_tiled_source(&private, 0, ROW),
                        Err(Error::Refused(Refusal::TiledTextureNotShared {
                            storage_mode: StorageMode::Private
                        }))
                    ),
                    "{name}: a Private buffer"
                );
            }
            let last = LEN - ROW * u64::from(HEIGHT);
            for (offset, pitch) in [(last + 4, ROW), (0, ROW - 4), (0, ROW + 2), (2, ROW)] {
                assert!(
                    matches!(
                        texture.set_tiled_source(&buffer, offset, pitch),
                        Err(Error::Refused(Refusal::BufferTextureLayout { .. }))
                    ),
                    "{name}: rows {pitch} apart from {offset}"
                );
            }
            let other = (Device::new(&physical_of(instance, &device), DeviceOptions::default()))
                .expect("a second device");
            let (theirs, foreign) = pooled(&other, &bytes(0x44));
            assert!(
                matches!(
                    texture.set_tiled_source(&foreign, 0, ROW),
                    Err(Error::Refused(Refusal::OtherDevice))
                ),
                "{name}: another device's buffer"
            );
            drop((theirs, foreign, other));
            // The bytes named before the refused calls are the first use's.
            assert_eq!(reads.read(name, &texture), rows(&a, ROW), "{name}: kept");
            let half = Region {
                origin: [0; 3],
                size: [WIDTH / 2, HEIGHT / 2, 1],
            };
            let mut level = vec![0; TEXELS / 4];
            (texture.get_bytes(&mut level, ROW / 2, 0, half, 1, 0)).expect("a level");
            assert_ne!(level, [0; TEXELS / 4], "{name}: the second level's texels");
        });
    }
}

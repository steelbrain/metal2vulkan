//! A restoring make whose restore goes in the same submission as a group's command buffers, under
//! a device cfg, on every device of the cfg's kind whose texture over host memory's import is in
//! place (`Device::import_host_memory`, `Device::has_unified_memory`): the make waits for the
//! restore's upload alone, not for the group's command buffers behind it.
//!
//! The test pauses the submit thread (`Work::pause`), commits a fill of a buffer of its own, and
//! makes a texture in place over the import on a thread of its own, whose restore is flushed and
//! waits for the thread (`Work::flushing`). The fill's segment then waits on the GPU for a
//! timeline semaphore that the test signals only once the make has returned
//! (`Work::hold_next`), and the thread passes again: it sends the fill's group and the restore's
//! upload in one submission. The make must return while the fill has not completed. A make that
//! waits for the group's command buffers would wait for ever, so the test gives it ten seconds,
//! then signals the semaphore and fails.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::Core;
    use crate::tests::command::on_device::each_device;
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::texture::TextureObject;
    use crate::{
        CommandBufferStatus, IndexClass, MemoryClass, PixelFormat, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use ash::vk;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    const WIDTH: u32 = 16;
    const HEIGHT: u32 = 4;

    /// How long the make may take once the submit thread passes again.
    const MAKE: Duration = Duration::from_secs(10);

    /// The test's semaphore, which the fill's segment waits for: signalled, and the submit thread
    /// passing again, on every way out, so a failed test still lets the fill run and the device
    /// close.
    struct Held<'a> {
        core: &'a Core,
        semaphore: vk::Semaphore,
        signalled: bool,
    }

    impl Held<'_> {
        fn signal(&mut self) {
            if self.signalled {
                return;
            }
            self.signalled = true;
            let info = vk::SemaphoreSignalInfo::default()
                .semaphore(self.semaphore)
                .value(1);
            // SAFETY: the semaphore is the test's, a timeline at 0 that no queue signals.
            unsafe { self.core.device.signal_semaphore(&info) }.expect("a host signal");
        }
    }

    impl Drop for Held<'_> {
        fn drop(&mut self) {
            self.core.work.resume();
            self.signal();
        }
    }

    #[test]
    fn each_device_returns_from_a_restoring_make_ahead_of_a_groups_command_buffers() {
        each_device("restore_batch", |name, _, device| {
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                println!("restore_batch: {name}: imports no host memory; skipped");
                return;
            };
            if !device.has_unified_memory() {
                println!("restore_batch: {name}: not unified memory, so no restore; skipped");
                return;
            }
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = (u64::from(WIDTH) * 4).next_multiple_of(answer);
            let len = (pitch * u64::from(HEIGHT)).next_multiple_of(alignment);
            let (pointer, mapping) = host_memory(len, alignment);
            let (release, released) = releasing();
            // SAFETY: the memory is the test's, allocated until it frees it after the import's
            // release.
            let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let buffer = (device.new_buffer(import.id, 0, len, None)).expect("a buffer");
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ;
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 2)).expect("a grant");
            // A make with nothing held: the device takes the texture in place, so a make restores.
            let probe = (buffer.new_texture(&d, Some(first), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: a make: {error}"));
            if probe.copied_over().is_some() {
                println!("restore_batch: {name}: the texture is the counted copy; skipped");
                drop((probe, buffer, import));
                wait_until(&device, "the release", || released.load(Ordering::SeqCst));
                free(mapping);
                return;
            }
            drop(probe);
            let block = (device.take_block(MemoryClass::Shared, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let filled = (device.new_buffer(block.id, 0, 256, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let core = device.core();
            let semaphore = crate::event::timeline(&core.device).expect("a semaphore");
            let mut held = Held {
                core,
                semaphore,
                signalled: false,
            };
            core.work.hold_next(semaphore, 1);
            core.work.pause();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            (encoder.fill_buffer(&filled, 0..256, 7))
                .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            let (sent, made) = mpsc::channel();
            let status = std::thread::scope(|scope| {
                let (buffer, d) = (&buffer, &d);
                // Whether the texture is in place, so the make restored.
                scope.spawn(move || {
                    let made = buffer.new_texture(d, Some(first + 1), 0, pitch);
                    let in_place = made.map(|texture| texture.copied_over().is_none());
                    let _ = sent.send(in_place.map_err(|error| error.to_string()));
                });
                let deadline = Instant::now() + MAKE;
                while !core.work.flushing() {
                    if Instant::now() >= deadline {
                        // The make, waiting, ends once the thread passes again.
                        core.work.resume();
                        held.signal();
                        panic!("{name}: the make flushed no restore within {MAKE:?}");
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                core.work.resume();
                let in_place = match made.recv_timeout(MAKE) {
                    Ok(made) => made.unwrap_or_else(|error| panic!("{name}: the make: {error}")),
                    Err(_) => {
                        held.signal();
                        panic!(
                            "{name}: the make did not return within {MAKE:?} while the fill's \
                             command buffer, in the same submission as its restore, waited for \
                             the test's semaphore: it waited for the group's command buffers"
                        );
                    }
                };
                assert!(
                    in_place,
                    "{name}: the texture in place, so the make restored"
                );
                command_buffer.status()
            });
            println!(
                "restore_batch: {name}: the restoring make returned with the fill's command buffer \
                 {status:?}"
            );
            assert_ne!(
                status,
                CommandBufferStatus::Completed,
                "{name}: the make returned ahead of the group's command buffer"
            );
            held.signal();
            command_buffer
                .wait_until_completed()
                .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            assert_eq!(command_buffer.error(), None, "{name}: the fill");
            drop(held);
            // SAFETY: the one wait on the semaphore, the fill's, completed with its command buffer.
            unsafe { core.device.destroy_semaphore(semaphore, None) };
            drop((queue, filled, block, buffer, import));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            free(mapping);
        });
    }
}

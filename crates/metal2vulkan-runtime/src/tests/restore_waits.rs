//! A restoring make's waits in the device's metrics (`Metrics::restoring_makes` and the fields
//! after it), under a device cfg, on every device of the cfg's kind whose texture over host
//! memory's import is in place (`Device::import_host_memory`, `Device::has_unified_memory`).
//!
//! A make without a fence counts its wait for its restore and no wait before it; a fenced make
//! counts its wait for the GPU work already submitted too. Neither goes with uploads that use
//! memory another API shares, so neither counts among the shared makes. A make whose restore goes
//! ahead of a group's command buffers with such an upload, a new buffer's zero fill in an
//! exported block (`Device::new_exported_block`), counts among them, its wait in theirs: the test
//! pauses the submit thread (`Work::pause`), commits a fill of a buffer of its own, makes the
//! buffer in the export, and makes the texture on a thread of its own, whose restore is flushed
//! (`Work::flushing`), and the thread passes again, sending the three in one submission.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Block, Buffer, Device, ExportHandle, IndexClass, MemoryClass, Metrics, PixelFormat,
        RestoreFence, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use std::alloc::Layout;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    const WIDTH: u32 = 16;
    const HEIGHT: u32 = 4;

    /// The length of the export the shared test makes a buffer in.
    const LEN: u64 = 1 << 16;

    /// How long the make may take once the submit thread passes again.
    const MAKE: Duration = Duration::from_secs(10);

    /// A fence that counts its calls.
    #[derive(Default)]
    struct Counted {
        calls: u32,
    }

    impl RestoreFence for Counted {
        fn before(&mut self) -> Result<(), &'static str> {
            self.calls += 1;
            Ok(())
        }

        fn after(&mut self) {
            self.calls += 1;
        }
    }

    /// A buffer over host memory's import whose textures are in place, so each make restores.
    struct Over {
        buffer: Buffer,
        import: Block,
        d: TextureDescriptor,
        pitch: u64,
        first: u32,
        released: Arc<AtomicBool>,
        mapping: (NonNull<u8>, Layout),
    }

    impl Over {
        /// The import and its buffer, with `makes` texture indices granted, where the device
        /// imports host memory and takes a texture over it in place; `None`, said, elsewhere.
        fn new(test: &str, name: &str, device: &Device, makes: u32) -> Option<Over> {
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                println!("{test}: {name}: imports no host memory; skipped");
                return None;
            };
            if !device.has_unified_memory() {
                println!("{test}: {name}: not unified memory, so no restore; skipped");
                return None;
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
            (device.grant_indices(IndexClass::Texture, first, makes)).expect("a grant");
            let over = Over {
                buffer,
                import,
                d,
                pitch,
                first,
                released,
                mapping,
            };
            if over.make(0).copied_over().is_some() {
                println!("{test}: {name}: the texture is the counted copy; skipped");
                over.end(device);
                return None;
            }
            Some(over)
        }

        /// A texture over the buffer at the `at`th index granted.
        fn make(&self, at: u32) -> Texture {
            (self
                .buffer
                .new_texture(&self.d, Some(self.first + at), 0, self.pitch))
            .unwrap_or_else(|error| panic!("a make: {error}"))
        }

        /// Gives up the buffer and the import, and frees the memory once the import's release
        /// came.
        fn end(self, device: &Device) {
            let Over {
                buffer,
                import,
                released,
                mapping,
                ..
            } = self;
            drop((buffer, import));
            wait_until(device, "the release", || released.load(Ordering::SeqCst));
            free(mapping);
        }
    }

    /// What the restoring makes counted between `before` and `after`: the makes, their drain and
    /// restore waits' nanoseconds, the submissions they waited for, the shared makes and their
    /// waits' nanoseconds.
    fn restores(before: &Metrics, after: &Metrics) -> [u64; 6] {
        [
            after.restoring_makes - before.restoring_makes,
            after.restoring_make_drain_nanos - before.restoring_make_drain_nanos,
            after.restoring_make_wait_nanos - before.restoring_make_wait_nanos,
            after.restoring_make_wait_submissions - before.restoring_make_wait_submissions,
            after.restoring_makes_shared - before.restoring_makes_shared,
            after.restoring_make_shared_wait_nanos - before.restoring_make_shared_wait_nanos,
        ]
    }

    #[test]
    fn each_device_counts_a_restoring_makes_waits() {
        each_device(Label::RestoreWaits, |name, _, device| {
            let Some(over) = Over::new("restore_waits", name, &device, 3) else {
                return;
            };
            let start = device.counters().metrics();
            let plain = over.make(1);
            let between = device.counters().metrics();
            let [makes, drain, wait, submissions, shared, shared_wait] = restores(&start, &between);
            println!(
                "restore_waits: {name}: a make without a fence: {makes} make, drain {drain} ns, \
                 wait {wait} ns for {submissions} submissions, {shared} shared ({shared_wait} ns)"
            );
            assert_eq!(makes, 1, "{name}: the make counted");
            assert_eq!(drain, 0, "{name}: a make without a fence drains nothing");
            assert!(wait > 0, "{name}: the make's wait counted");
            assert!(submissions >= 1, "{name}: its own submission among them");
            assert_eq!((shared, shared_wait), (0, 0), "{name}: no shared upload");
            let mut fence = Counted::default();
            let fenced = (over.buffer).new_texture_in_place_fenced(
                &over.d,
                Some(over.first + 2),
                0,
                over.pitch,
                &mut fence,
            );
            let fenced = fenced.unwrap_or_else(|error| panic!("{name}: a fenced make: {error}"));
            assert_eq!(fence.calls, 2, "{name}: the fence's two calls");
            let end = device.counters().metrics();
            let [makes, drain, wait, submissions, shared, shared_wait] = restores(&between, &end);
            println!(
                "restore_waits: {name}: a fenced make: {makes} make, drain {drain} ns, wait \
                 {wait} ns for {submissions} submissions, {shared} shared ({shared_wait} ns)"
            );
            assert_eq!(makes, 1, "{name}: the fenced make counted");
            assert!(drain > 0, "{name}: the fenced make's drain counted");
            assert!(wait > 0, "{name}: the fenced make's wait counted");
            assert!(submissions >= 1, "{name}: its own submission among them");
            assert_eq!((shared, shared_wait), (0, 0), "{name}: no shared upload");
            drop((plain, fenced));
            over.end(&device);
        });
    }

    #[test]
    fn each_device_counts_a_restoring_make_behind_shared_memory() {
        each_device(Label::RestoreWaitsShared, |name, _, device| {
            let Some(over) = Over::new("restore_waits_shared", name, &device, 2) else {
                return;
            };
            let Some(handle) = (ExportHandle::ALL.into_iter())
                .find(|&handle| device.new_exported_block(handle, LEN).is_ok())
            else {
                println!("restore_waits_shared: {name}: exports no handle; skipped");
                over.end(&device);
                return;
            };
            let (export, _handle) = (device.new_exported_block(handle, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Its making goes now, so the submission the test looks at carries none.
            (export.wait_until_ready()).unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let filled = (device.new_buffer(block.id, 0, 256, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let core = device.core();
            let start = device.counters().metrics();
            core.work.pause();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            (encoder.fill_buffer(&filled, 0..256, 7))
                .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            // Zeroed by a GPU fill, an upload that holds the export.
            let zeroed = (device.new_buffer(export.id, 0, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: a buffer in the export: {error}"));
            let (sent, made) = mpsc::channel();
            std::thread::scope(|scope| {
                let (buffer, d, index, pitch) = (&over.buffer, &over.d, over.first + 1, over.pitch);
                // Whether the texture is in place, so the make restored.
                scope.spawn(move || {
                    let made = buffer.new_texture(d, Some(index), 0, pitch);
                    let in_place = made.map(|texture| texture.copied_over().is_none());
                    let _ = sent.send(in_place.map_err(|error| error.to_string()));
                });
                let deadline = Instant::now() + MAKE;
                while !core.work.flushing() {
                    if Instant::now() >= deadline {
                        core.work.resume();
                        panic!("{name}: the make flushed no restore within {MAKE:?}");
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                core.work.resume();
                let in_place = (made.recv_timeout(MAKE))
                    .unwrap_or_else(|_| panic!("{name}: the make did not return within {MAKE:?}"))
                    .unwrap_or_else(|error| panic!("{name}: the make: {error}"));
                assert!(
                    in_place,
                    "{name}: the texture in place, so the make restored"
                );
            });
            let end = device.counters().metrics();
            let [makes, _, wait, submissions, shared, shared_wait] = restores(&start, &end);
            println!(
                "restore_waits_shared: {name}: {makes} make, wait {wait} ns for {submissions} \
                 submissions, {shared} shared ({shared_wait} ns)"
            );
            assert_eq!(makes, 1, "{name}: the make counted");
            assert_eq!(
                shared, 1,
                "{name}: the make's restore went ahead of the fill's command buffer with the \
                 export's zero fill, which signals no value of its own"
            );
            assert!(shared_wait > 0, "{name}: its wait counted");
            assert_eq!(
                shared_wait, wait,
                "{name}: the one make's wait is the shared one's"
            );
            command_buffer
                .wait_until_completed()
                .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            assert_eq!(command_buffer.error(), None, "{name}: the fill");
            drop((queue, filled, block, zeroed, export));
            over.end(&device);
        });
    }
}

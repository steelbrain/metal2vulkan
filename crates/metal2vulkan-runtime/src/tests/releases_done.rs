//! [`Gauges::releases_waiting`](crate::Gauges::releases_waiting) counts a release until it is
//! done, under a device cfg on every device of the cfg's kind: an object the reaper thread is
//! given counts until the reaper has freed it, and a host import given back counts until the
//! block-maker thread has freed it and run its release; and a texture's image that an upload holds
//! past the texture's release counts until the upload retired and the image is freed. Each thread is
//! held while the test reads: the reaper in its look at the pipeline cache, the block-maker parked
//! before its first work, the completion thread in a listener. So
//! a read of no release waiting with no command buffer live, which the harness's churn rows and
//! the replay player's settled reads take for every release done, comes after the frees.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::memory::MakerTest;
    use crate::tests::command::on_device::{shared_event, within, Release as Unpark, PATIENCE};
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::import::on_device::{free, host_memory, releasing};
    use crate::tests::skips::skipped;
    use crate::{
        Device, DeviceOptions, IndexClass, PixelFormat, StorageMode, TextureDescriptor, TextureType,
    };
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::channel;
    use std::sync::{Arc, Barrier};

    /// The reaper held in its look at the pipeline cache until this drops, so a failed assertion
    /// lets it go on and the device's teardown does not wait for it.
    struct LookHeld<'a>(&'a crate::cache::Hold);

    impl Drop for LookHeld<'_> {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    /// A texture view dropped with nothing in flight and no release waiting goes to the reaper
    /// thread at once. Held in its look at the pipeline cache, the reaper has not freed it: the
    /// textures gauge still counts the view, and its release counts as waiting. Let go, the
    /// reaper frees it, and the view and its release leave the gauges together.
    #[test]
    fn every_device_counts_a_view_the_reaper_has_not_freed_as_a_release_waiting() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = (Device::new(physical, DeviceOptions::default()))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let counters = device.counters();
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
            d.storage_mode = StorageMode::Private;
            let texture =
                (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            let view = texture.new_texture_view(
                PixelFormat::RGBA8Unorm,
                TextureType::Type2D,
                0..1,
                0..1,
                Some(2),
            );
            let view = view.unwrap_or_else(|error| panic!("{name}: a view: {error}"));
            // A command buffer completed after them carries and retires what their making left
            // in flight.
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            command_buffer.commit().expect("a commit");
            command_buffer.wait_until_completed().expect("a wait");
            drop(command_buffer);
            within("nothing in flight or waiting", || {
                let gauges = counters.gauges();
                gauges.command_buffers == 0 && gauges.releases_waiting == 0
            });
            let caches = &device.core().caches;
            caches.look_hold.hold();
            let held = LookHeld(&caches.look_hold);
            // A creation's end has the reaper look at the cache once creation is quiet.
            drop(crate::cache::creation(device.core(), None));
            within("the reaper's look", || caches.look_hold.waiting());
            let before = counters.gauges();
            drop(view);
            let after = counters.gauges();
            assert_eq!(
                (after.textures, after.releases_waiting),
                (before.textures, before.releases_waiting + 1),
                "{name}: a view the reaper has not freed (textures, releases waiting)"
            );
            drop(held);
            within("the reaper's free", || {
                let gauges = counters.gauges();
                gauges.textures + 1 == before.textures
                    && gauges.releases_waiting == before.releases_waiting
            });
            println!(
                "releases_done: {name}: a view queued for the reaper counted as waiting until freed"
            );
            drop((texture, queue, device));
        }
    }

    /// A texture released while the upload of its move home, complete on the GPU, still holds its
    /// image: the completion thread, held in a listener, has not retired the upload, so the image
    /// lives and the textures gauge counts it, and with no command buffer live and the reaper
    /// through every job given it, its release counts as waiting. Let go, the thread retires the
    /// upload, and the image and its release leave the gauges together.
    #[test]
    fn every_device_counts_an_image_its_upload_still_holds_as_a_release_waiting() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = (Device::new(physical, DeviceOptions::default()))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (core, counters) = (device.core(), device.counters());
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (entered, inside) = channel::<()>();
            let (resume, parked) = channel::<()>();
            let event = shared_event(&device);
            event
                .notify_listener(1, move |_| {
                    let _ = entered.send(());
                    let _ = parked.recv();
                })
                .expect("a listener");
            event.set_signaled_value(1);
            (inside.recv_timeout(PATIENCE)).expect("the listener");
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
            d.storage_mode = StorageMode::Private;
            let texture =
                (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            // The upload completes on the GPU; only the completion thread retires it.
            let value = core.work.flush();
            (core.done.wait(core, value)).expect("the upload");
            within("the reaper", || core.reaper.idle());
            let before = counters.gauges();
            drop(texture);
            within("the reaper", || core.reaper.idle());
            let after = counters.gauges();
            assert_eq!(
                (after.command_buffers, after.textures),
                (0, before.textures),
                "{name}: the upload holds the image (command buffers, textures)"
            );
            assert_eq!(
                after.releases_waiting,
                before.releases_waiting + 1,
                "{name}: the release of an image its upload holds"
            );
            drop(resume);
            within("the image's free", || {
                let gauges = counters.gauges();
                gauges.textures + 1 == before.textures
                    && gauges.releases_waiting == before.releases_waiting
            });
            println!("releases_done: {name}: an image its upload held counted as waiting");
            drop((event, device));
        }
    }

    /// A host import given back goes to the block-maker thread to free. Parked before its first
    /// work, the thread has not freed it: the imports gauge still counts it, its release has not
    /// run, and it counts as waiting. Let go, the thread frees it and runs the release, and the
    /// import and its release leave the gauges together. A device that imports no host memory
    /// says so.
    #[test]
    fn every_device_counts_an_import_the_block_maker_has_not_freed_as_a_release_waiting() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let park = Arc::new(Barrier::new(2));
            let options = DeviceOptions {
                maker: MakerTest::Park(Arc::clone(&park)),
                ..DeviceOptions::default()
            };
            let device =
                Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
            let counters = device.counters();
            // Parked before its first work.
            park.wait();
            let mut unpark = Unpark::of(&park);
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                unpark.now();
                skipped(name, "imports no host memory");
                continue;
            };
            let len = (64u64 << 10).next_multiple_of(alignment);
            let (pointer, mapping) = host_memory(len, alignment);
            let (release, released) = releasing();
            let before = counters.gauges();
            // SAFETY: the memory is the test's, mapped until it unmaps it after the release.
            let (block, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            drop(block);
            let after = counters.gauges();
            assert!(
                !released.load(Ordering::SeqCst),
                "{name}: the import's release ran with the block-maker thread parked"
            );
            assert_eq!(
                (after.imports, after.releases_waiting),
                (before.imports + 1, before.releases_waiting + 1),
                "{name}: an import the block-maker thread has not freed (imports, releases waiting)"
            );
            unpark.now();
            within("the block-maker's free", || {
                let gauges = counters.gauges();
                released.load(Ordering::SeqCst)
                    && gauges.imports == before.imports
                    && gauges.releases_waiting == before.releases_waiting
            });
            free(mapping);
            println!("releases_done: {name}: an import given back counted as waiting until freed");
            drop(device);
        }
    }
}

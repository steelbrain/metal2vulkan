//! Exports, under a device cfg, on every device of the cfg's kind: each handle the device exports
//! gives a Private block of its own, counted live in `Gauges::exports` and its allocation's bytes
//! in `Gauges::export_bytes` until its memory is freed, released to the other API once at its
//! making (`Block::wait_until_ready`), which rt writes twice, each submission acquiring and
//! releasing it, and whose handle a second device of the same physical device imports, reading rt's
//! second bytes through it and writing the whole block, which rt's next submission acquires and
//! reads (`Block::external_writes_done` records nothing); the mark and the wait of a block that is
//! not exported are refused; each handle the device does not export is refused typed; an exported
//! block holds no image (a texture over a buffer in it is the counted copy, and a heap texture in
//! it is refused, but a `Stencil8` one, an image of its own); and submissions beside 64 live
//! exports, whose cost the harness's own row `export_submit_cost` times.
//!
//! The second device stands in for the other API (a video decoder): a device of another instance
//! cannot run under the validation layer, whose log is one file per test process
//! (`crate::tests::validation`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::buffer::BufferObject;
    use crate::tests::command::on_device::{each_device, ran, within};
    use crate::tests::failed_records::exported;
    use crate::tests::surface::on_device::{bytes_of, exports, fill, shared, Other};
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, Device, Error, ExportHandle, Gap, HeapRange, IndexClass, Instance, Limit,
        MemoryClass, Metrics, PixelFormat, Refusal, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage,
    };
    use ash::vk;
    use vk::ExternalMemoryFeatureFlags as F;

    /// The length of each export the tests make.
    const LEN: u64 = 1 << 20;

    /// Whether `device`'s physical device lists `extensions` and says a buffer of the runtime's
    /// usage has `feature` for `handle` (`vkGetPhysicalDeviceExternalBufferProperties`): the
    /// driver's own answer, asked apart from the runtime's (`crate::export::Exports`,
    /// `crate::import::Imports`).
    pub(crate) fn buffers_answer(
        instance: &Instance,
        device: &Device,
        extensions: &[&std::ffi::CStr],
        handle: vk::ExternalMemoryHandleTypeFlags,
        feature: F,
    ) -> bool {
        let physical = device.core().physical;
        // SAFETY: `physical` is a physical device of this instance.
        let listed = unsafe {
            instance
                .vk()
                .enumerate_device_extension_properties(physical)
        }
        .expect("the device extensions");
        let lists = |name| (listed.iter()).any(|p| p.extension_name_as_c_str() == Ok(name));
        if !extensions.iter().all(|&name| lists(name)) {
            return false;
        }
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(crate::floor::BUFFER_USAGE)
            .handle_type(handle);
        let mut properties = vk::ExternalBufferProperties::default();
        // SAFETY: as above, on a device of Vulkan 1.1 or later, and the structures live through the
        // call.
        unsafe {
            instance
                .vk()
                .get_physical_device_external_buffer_properties(physical, &info, &mut properties)
        };
        (properties
            .external_memory_properties
            .external_memory_features)
            .contains(feature)
    }

    /// Each handle the device exports gives a Private block of its own, counted live in
    /// `Gauges::exports`, whose making releases it to the other API's queue family once: the
    /// wait for it (`Block::wait_until_ready`, counted in `Metrics::surface_waits`) returns with
    /// no command buffer committed, the one release counted and no acquire. rt fills it in one
    /// command buffer, then fills it again in a second, each submission acquiring it from the
    /// other API's queue family at its head and releasing it at its end (counted); a second
    /// device of the same physical device imports it and reads rt's second bytes from it once
    /// both have completed; the second device then fills the whole block and releases it,
    /// `Block::external_writes_done` records nothing (no count), and the blit that reads the
    /// other API's bytes acquires and releases the block in its own submission. The gauge is back
    /// once the block is given back. The mark and the wait of a taken block are
    /// `Refusal::NotExported`. The handles it exports are those its driver says it does
    /// ([`buffers_answer`]). Each handle it does not export is `Limit::NoExport`, and a dma-buf
    /// on a device without the foreign queue family `Limit::ExportType`.
    #[test]
    fn every_device_exports_each_offered_handle_and_refuses_the_rest() {
        each_device(|name, instance, device| {
            let counters = device.counters();
            let taken = (device.take_block(MemoryClass::Private, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            match taken.external_writes_done() {
                Err(Error::Refused(Refusal::NotExported { block })) if block == taken.id => {}
                other => panic!("{name}: an acquire of a taken block: {other:?}"),
            }
            match taken.wait_until_ready() {
                Err(Error::Refused(Refusal::NotExported { block })) if block == taken.id => {}
                other => panic!("{name}: the wait of a taken block: {other:?}"),
            }
            drop(taken);
            for handle in ExportHandle::ALL {
                // Every other test asks the runtime's answer, so it is held to the driver's here.
                let extensions: &[&std::ffi::CStr] = match handle {
                    ExportHandle::OpaqueFd => &[c"VK_KHR_external_memory_fd"],
                    ExportHandle::DmaBuf => &[
                        c"VK_KHR_external_memory_fd",
                        c"VK_EXT_external_memory_dma_buf",
                    ],
                    ExportHandle::OpaqueWin32 => &[c"VK_KHR_external_memory_win32"],
                };
                assert_eq!(
                    device.core().exports.offers(handle),
                    buffers_answer(instance, &device, extensions, handle.vk(), F::EXPORTABLE),
                    "{name}: {handle:?}: whether the device exports it, by the runtime and by \
                     its driver"
                );
                if !exports(&device, handle) {
                    match device.new_exported_block(handle, LEN) {
                        Err(Error::Limit(Limit::NoExport { handle: refused }))
                            if refused == handle && !device.core().exports.offers(handle) => {}
                        Err(Error::Limit(Limit::ExportType {
                            handle: refused,
                            listed: None,
                        })) if refused == handle => {}
                        other => panic!("{name}: {handle:?}: {other:?}"),
                    }
                    println!("export: {name}: {handle:?} not exported, refused typed");
                    continue;
                }
                let handed = |m: &Metrics| [m.external_acquires, m.external_releases];
                let (before, start) = (counters.gauges(), handed(&counters.metrics()));
                let (block, export) = (device.new_exported_block(handle, LEN))
                    .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
                assert_eq!(
                    (block.class, block.len, block.offset, block.contents),
                    (MemoryClass::Private, LEN, 0, None),
                    "{name}: {handle:?}"
                );
                assert!(export.size >= LEN, "{name}: {handle:?}: {}", export.size);
                let gauges = counters.gauges();
                assert_eq!(
                    (gauges.exports, gauges.export_bytes),
                    (before.exports + 1, before.export_bytes + export.size),
                    "{name}: {handle:?}: the export and its allocation's bytes counted"
                );

                // The block's making releases it to the other API once, with no command buffer
                // committed: the wait has its submission go.
                let delta = |before: [u64; 2]| {
                    let after = handed(&counters.metrics());
                    [after[0] - before[0], after[1] - before[1]]
                };
                let waits = counters.metrics().surface_waits;
                (block.wait_until_ready())
                    .unwrap_or_else(|error| panic!("{name}: {handle:?}: the wait: {error}"));
                assert_eq!(
                    counters.metrics().surface_waits,
                    waits + 1,
                    "{name}: {handle:?}: the wait, counted"
                );
                assert_eq!(
                    delta(start),
                    [0, 1],
                    "{name}: {handle:?}: the making's one release and no acquire"
                );

                // rt writes the block twice, each submission acquiring and releasing it, and the
                // other API reads its bytes.
                let buffer = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
                let queue = device.new_command_queue(4).expect("a queue");
                let writes = handed(&counters.metrics());
                for (low, high) in [(0x11, 0x22), (0x5a, 0xa5)] {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                    (encoder.fill_buffer(&buffer, 0..LEN / 2, low))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    (encoder.fill_buffer(&buffer, LEN / 2..LEN, high))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                }
                assert_eq!(
                    delta(writes),
                    [2, 2],
                    "{name}: {handle:?}: each write's submission acquires and releases the block"
                );

                // The other API imports the handle, acquires the memory and reads rt's bytes.
                let other = Other::new(name, instance, &device, handle, export);
                let (_theirs_block, theirs) = shared(&other.device, other.import.len);
                other.read(name, &theirs, false);
                let wrong = (bytes_of(&theirs)[..LEN as usize].iter().enumerate())
                    .find(|&(at, &byte)| byte != if (at as u64) < LEN / 2 { 0x5a } else { 0xa5 });
                assert_eq!(
                    wrong, None,
                    "{name}: {handle:?}: the import read rt's bytes"
                );

                // The other API writes the whole block and releases it; rt acquires it and a
                // blit reads the other API's bytes.
                fill(&theirs, |bytes| bytes.fill(0x3c));
                other.write(name, &theirs);
                let marked = handed(&counters.metrics());
                (block.external_writes_done())
                    .unwrap_or_else(|error| panic!("{name}: {handle:?}: the mark: {error}"));
                assert_eq!(
                    delta(marked),
                    [0, 0],
                    "{name}: {handle:?}: external_writes_done records nothing"
                );
                let (_mine_block, mine) = shared(&device, LEN);
                let back = queue.command_buffer().expect("a command buffer");
                let mut encoder = back.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_buffer_to_buffer(&buffer, 0, &mine, 0, LEN))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                ran(name, &back);
                assert_eq!(
                    delta(marked),
                    [1, 1],
                    "{name}: {handle:?}: the read's submission acquires and releases the block"
                );
                let wrong = (bytes_of(&mine).iter().enumerate()).find(|&(_, &byte)| byte != 0x3c);
                assert_eq!(
                    wrong, None,
                    "{name}: {handle:?}: rt read the other API's bytes"
                );
                drop(back);
                drop(other);
                drop((queue, buffer, block));
                // The exports gauges fall with the export's memory, as the Blocks gauge does; the
                // Blocks gauge also moves with what the block-maker thread makes beside the test
                // (the pool's units, the parameter ring's next block), so only these are read.
                within("the export's free", || {
                    let gauges = counters.gauges();
                    (gauges.exports, gauges.export_bytes) == (before.exports, before.export_bytes)
                });
                println!(
                    "release: {name}: {handle:?} written and released twice, no acquire between, \
                     the second write read by a second device"
                );
                println!(
                    "export: {name}: {handle:?} exported ({} bytes, type {}), imported by a second \
                     device, read back, written there, acquired, read by rt, freed",
                    LEN, device.core().memory_type(MemoryClass::Private)
                );
            }
        });
    }

    /// No image is made in an exported block's memory, which is dedicated to its buffer
    /// (`VUID-vkBindImageMemory-memory-10926`): a texture over a buffer in it is the counted copy,
    /// and a heap texture in it is `Gap::HeapTexture`, but a `Stencil8` one, an image of its own.
    #[test]
    fn an_exported_block_holds_no_image() {
        each_device(|name, _, device| {
            let Some(handle) = exported(name, &device) else {
                return;
            };
            let (block, _export) = (device.new_exported_block(handle, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let d = {
                let mut d =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 8);
                d.usage = TextureUsage::SHADER_READ;
                d.storage_mode = crate::StorageMode::Private;
                d
            };
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: LEN,
            };
            match device.new_heap_texture(&d, None, heap, 0) {
                Err(Error::Unsupported(Gap::HeapTexture { .. })) => {}
                Err(error) => panic!("{name}: a heap texture in an export: {error}"),
                Ok(_) => panic!("{name}: a heap texture made in an export"),
            }
            let mut stencil = d;
            stencil.pixel_format = PixelFormat::Stencil8;
            let own = (device.new_heap_texture_for_views(&stencil, heap, 0))
                .unwrap_or_else(|error| panic!("{name}: a stencil in an export's heap: {error}"));
            assert!(own.placed_memory().is_some(), "{name}: a place of its own");
            drop(own);
            let pitch = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .max(256);
            let buffer = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let texture = (buffer.new_texture(&d, Some(first), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: a texture over the export: {error}"));
            assert!(texture.copied_over().is_some(), "{name}: copied");
            // A read of the texture copies the buffer in, counted.
            let before = device.counters().metrics().over_copies;
            let out_block = (device.take_block(MemoryClass::Shared, 64 * 4 * 8))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = (device.new_buffer(out_block.id, 0, 64 * 4 * 8, Some(0))).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: 64 * 4,
                bytes_per_image: 0,
            };
            (encoder.copy_from_texture_to_buffer(
                &texture,
                TexturePlace::default(),
                [64, 8, 1],
                &out,
                layout,
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let copies = device.counters().metrics().over_copies - before;
            assert!(copies > 0, "{name}: the copy in, counted");
        });
    }

    /// Submissions beside 64 live exports (the consumer's cap of surface caches): a small fill
    /// submitted on the presenting queue, waited for by a fence, with no export and with 64 live,
    /// in rounds that take turns, the exports counted live in `Gauges::exports` and their
    /// allocations' bytes in `Gauges::export_bytes`, and freed between rounds. What the exports
    /// cost each submission is the harness's own row `export_submit_cost`, timed alone without
    /// the validation layer.
    #[test]
    fn every_device_submits_beside_64_live_exports() {
        const EXPORTS: usize = 64;
        const SUBMITS: usize = 4;
        const ROUNDS: usize = 2;
        each_device(|name, _, device| {
            let Some(handle) = exported(name, &device) else {
                return;
            };
            let raw = device.raw();
            let ash = raw.device;
            let target = (device.take_block(MemoryClass::Private, 1 << 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let target = (device.new_buffer(target.id, 0, 1 << 16, None)).expect("a buffer");
            let (vk_target, offset) = target.device_range();
            let pool_info =
                vk::CommandPoolCreateInfo::default().queue_family_index(raw.queue_family_index);
            // SAFETY: the family is the device's.
            let pool = unsafe { ash.create_command_pool(&pool_info, None) }.expect("a pool");
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: the pool is live.
            let command = unsafe { ash.allocate_command_buffers(&allocate) }.expect("a command")[0];
            // SAFETY: the command buffer is new; the buffer is held until the pool goes.
            unsafe {
                ash.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                    .expect("a begin");
                ash.cmd_fill_buffer(command, vk_target, offset, 256, 7);
                ash.end_command_buffer(command).expect("an end");
            }
            // SAFETY: the device is live.
            let fence = unsafe { ash.create_fence(&vk::FenceCreateInfo::default(), None) }
                .expect("a fence");
            let submits = || {
                for _ in 0..SUBMITS {
                    let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
                    let submit = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
                    device.with_present_queue(|queue| {
                        // SAFETY: the command buffer is executable and not pending (the fence
                        // waited for its last submission); the queue is held.
                        unsafe { ash.queue_submit2(queue, &submit, fence) }.expect("a submit")
                    });
                    // SAFETY: the fence was submitted.
                    unsafe {
                        ash.wait_for_fences(&[fence], true, u64::MAX)
                            .expect("a wait");
                        ash.reset_fences(&[fence]).expect("a reset");
                    }
                }
            };
            for _ in 0..ROUNDS {
                submits();
                let exports: Vec<_> = (0..EXPORTS)
                    .map(|_| (device.new_exported_block(handle, 1 << 16)).expect("an export"))
                    .collect();
                let bytes = exports.iter().map(|(_, export)| export.size).sum::<u64>();
                let gauges = device.counters().gauges();
                assert_eq!(
                    (gauges.exports, gauges.export_bytes),
                    (EXPORTS as u64, bytes),
                    "{name}"
                );
                submits();
                drop(exports);
                within("the exports' frees", || {
                    let gauges = device.counters().gauges();
                    (gauges.exports, gauges.export_bytes) == (0, 0)
                });
            }
            // SAFETY: nothing is pending.
            unsafe {
                ash.destroy_fence(fence, None);
                ash.destroy_command_pool(pool, None);
            }
            drop(target);
            println!(
                "export: {name}: {handle:?}: {ROUNDS} rounds of {SUBMITS} submits with no export \
                 and with {EXPORTS} live"
            );
        });
    }
}

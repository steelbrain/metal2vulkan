//! Exports, under a device cfg, on every device of the cfg's kind: each handle the device exports
//! gives a Private block of its own, counted live in `Gauges::exports` and its allocation's bytes
//! in `Gauges::export_bytes` until its memory is freed, its make timed whole and by step (`Metrics::export_makes`, `export_allocations`,
//! `export_handles`, `export_claims`: one call each, of the allocation's bytes, the steps within
//! the whole), released to the other API once at its making (`Block::wait_until_ready`), which rt
//! writes twice, each submission acquiring and releasing it, and whose handle a second device of
//! the same physical device imports, reading rt's second bytes through it and writing the whole
//! block, which rt's next submission acquires and reads (`Block::external_writes_done` records
//! nothing); the mark and the wait of a block that is not exported are refused; each handle the
//! device does not export is
//! refused typed; an exported block holds no image (a texture
//! over a buffer in it is the counted copy, and a heap texture in it is refused); and submissions
//! beside 64 live exports, whose cost the harness's own row `export_submit_cost` times.
//!
//! The second device stands in for the other API (a video decoder): a device of another instance
//! cannot run under the validation layer, whose log is one file per test process
//! (`crate::tests::validation`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::buffer::BufferObject;
    use crate::tests::command::on_device::{each_device, finished, within};
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, Device, Error, Export, ExportHandle, Gap, HeapRange, IndexClass, Limit,
        MemoryClass, Metrics, PixelFormat, Refusal, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage, Timed,
    };
    use ash::vk;

    /// The length of each export the tests make.
    const LEN: u64 = 1 << 20;

    /// Whether `device` enabled `name`.
    fn enabled(device: &Device, name: &std::ffi::CStr) -> bool {
        device.extensions().iter().any(|n| n.as_c_str() == name)
    }

    /// A barrier of the whole of `buffer` that moves it from queue family `from` to `to`: a
    /// release where `to` is another API's, after every command's writes, and an acquire where
    /// `from` is, before every command's reads and writes. Each side's other masks are ignored
    /// (the spec's queue family ownership transfer), and are none.
    fn transfer(
        buffer: vk::Buffer,
        from: u32,
        to: u32,
        release: bool,
    ) -> vk::BufferMemoryBarrier2<'static> {
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let barrier = vk::BufferMemoryBarrier2::default()
            .src_queue_family_index(from)
            .dst_queue_family_index(to)
            .buffer(buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        match release {
            true => barrier
                .src_stage_mask(all)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE),
            false => barrier
                .dst_stage_mask(all)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE),
        }
    }

    /// Records `barrier` into `command`.
    ///
    /// # Safety
    ///
    /// `command` is recording on `device`, and the barrier's buffer is live.
    unsafe fn record(
        device: &ash::Device,
        command: vk::CommandBuffer,
        barrier: vk::BufferMemoryBarrier2<'_>,
    ) {
        let barriers = [barrier];
        let dependency = vk::DependencyInfo::default().buffer_memory_barriers(&barriers);
        // SAFETY: the caller's.
        unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
    }

    /// The other API's buffer: `export`'s memory imported into `device` as a buffer of `len`
    /// bytes made as the exporting block's buffer is, bound to an allocation dedicated to it, as
    /// an import of an opaque handle must be (`VUID-VkMemoryDedicatedAllocateInfo-buffer-01879`).
    fn import(
        device: &Device,
        handle: ExportHandle,
        export: Export,
        len: u64,
    ) -> (vk::Buffer, vk::DeviceMemory) {
        let raw = device.raw();
        let ash = raw.device;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle.vk());
        let info = vk::BufferCreateInfo::default()
            .size(len)
            .usage(crate::floor::BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: the device's buffers import the handle, as they export it.
        let buffer = unsafe { ash.create_buffer(&info, None) }.expect("the import's buffer");
        // SAFETY: the buffer is live.
        let needs = unsafe { ash.get_buffer_memory_requirements(buffer) };
        if handle != ExportHandle::DmaBuf {
            assert_eq!(
                needs.size, export.size,
                "the import's buffer is the export's"
            );
        }
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        #[cfg(unix)]
        let memory = {
            use std::os::fd::{AsRawFd, IntoRawFd};
            let types = match handle {
                ExportHandle::DmaBuf => {
                    let fds = ash::khr::external_memory_fd::Device::new(raw.instance, ash);
                    let mut properties = vk::MemoryFdPropertiesKHR::default();
                    // SAFETY: the fd is a dma-buf the device exported.
                    unsafe {
                        fds.get_memory_fd_properties(
                            handle.vk(),
                            export.handle.as_raw_fd(),
                            &mut properties,
                        )
                    }
                    .expect("the dma-buf's memory types");
                    properties.memory_type_bits
                }
                _ => 1 << export.memory_type,
            };
            let types = types & needs.memory_type_bits;
            let index = match types & (1 << export.memory_type) {
                0 => types.trailing_zeros(),
                _ => export.memory_type,
            };
            assert!(index < 32, "the import takes a type the buffer lists");
            let fd = export.handle.into_raw_fd();
            let mut import = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(handle.vk())
                .fd(fd);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(index)
                .push_next(&mut import)
                .push_next(&mut dedicated)
                .push_next(&mut flags);
            // SAFETY: an import of the fd, of the size and a type the buffer takes, dedicated to
            // it; a successful import owns the fd.
            unsafe { ash.allocate_memory(&info, None) }.expect("the import")
        };
        #[cfg(windows)]
        let memory = {
            use std::os::windows::io::AsRawHandle;
            let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
                .handle_type(handle.vk())
                .handle(export.handle.as_raw_handle() as vk::HANDLE);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(export.memory_type)
                .push_next(&mut import)
                .push_next(&mut dedicated)
                .push_next(&mut flags);
            // SAFETY: an import of the NT handle, of the export's size and type, dedicated to the
            // buffer; the import does not own the handle, which `export` closes as it drops.
            unsafe { ash.allocate_memory(&info, None) }.expect("the import")
        };
        // SAFETY: the memory is the buffer's dedicated allocation.
        unsafe { ash.bind_buffer_memory(buffer, memory, 0) }.expect("the import's binding");
        (buffer, memory)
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
    /// `Refusal::NotExported`. Each handle it does not export is `Limit::NoExport`, and a dma-buf
    /// on a device without the foreign queue family `Limit::ExportType`.
    #[test]
    fn every_device_exports_each_offered_handle_and_refuses_the_rest() {
        let test = Label::Export;
        each_device(test, |name, instance, device| {
            let counters = device.counters();
            let foreign = enabled(&device, ash::ext::queue_family_foreign::NAME);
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
            let mut exported = 0;
            for handle in ExportHandle::ALL {
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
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
                let before = counters.gauges();
                // The make whole, its allocation, its handle's export and its claim.
                let timed = |m: &Metrics| {
                    [
                        m.export_makes,
                        m.export_allocations,
                        m.export_handles,
                        m.export_claims,
                    ]
                };
                let made_metrics = counters.metrics();
                let made = timed(&made_metrics);
                let (block, export) = (device.new_exported_block(handle, LEN))
                    .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
                let steps: Vec<Timed> = (timed(&counters.metrics()).iter().zip(made))
                    .map(|(after, before)| {
                        assert_eq!(
                            (after.count - before.count, after.bytes - before.bytes),
                            (1, export.size),
                            "{name}: {handle:?}: one timed call of the allocation's bytes"
                        );
                        assert!(after.longest_nanos >= after.total_nanos - before.total_nanos);
                        Timed {
                            total_nanos: after.total_nanos - before.total_nanos,
                            ..*after
                        }
                    })
                    .collect();
                let nanos = |at: usize| steps[at].total_nanos;
                assert!(
                    nanos(1) + nanos(2) + nanos(3) <= nanos(0),
                    "{name}: {handle:?}: the steps within the make: {steps:?}"
                );
                println!(
                    "export: {name}: {handle:?}: make {} ns of {} bytes: allocation {} ns, handle {} ns, claim {} ns; longest make {} ns of {} bytes, made {}",
                    nanos(0),
                    export.size,
                    nanos(1),
                    nanos(2),
                    nanos(3),
                    steps[0].longest_nanos,
                    steps[0].longest_bytes,
                    steps[0].longest_made,
                );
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
                let handed = |m: &Metrics| [m.external_acquires, m.external_releases];
                let delta = |before: [u64; 2]| {
                    let after = handed(&counters.metrics());
                    [after[0] - before[0], after[1] - before[1]]
                };
                let (waits, start) = (counters.metrics().surface_waits, handed(&made_metrics));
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
                    command_buffer.commit().expect("a commit");
                    finished(name, &command_buffer);
                    assert_eq!(command_buffer.error(), None, "{name}");
                }
                assert_eq!(
                    delta(writes),
                    [2, 2],
                    "{name}: {handle:?}: each write's submission acquires and releases the block"
                );
                let external = handle.family();

                // The other API imports the handle, acquires the memory and reads rt's bytes.
                let physical = (devices_of_the_cfgs_kind(instance).into_iter())
                    .map(|(_, physical)| physical)
                    .find(|physical| physical.raw() == device.raw().physical_device)
                    .expect("the device's physical device");
                let other = Device::new(&physical, Default::default())
                    .unwrap_or_else(|error| panic!("{name}: the second device: {error}"));
                let (imported, memory) = import(&other, handle, export, LEN);
                let out_block = (other.take_block(MemoryClass::Shared, LEN))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let out = (other.new_buffer(out_block.id, 0, LEN, None)).expect("a buffer");
                let (out_buffer, out_offset) = out.device_range();
                let other_family = other.raw().queue_family_index;
                let other_queue = other.new_command_queue(4).expect("a queue");
                let read = other_queue.command_buffer().expect("a command buffer");
                read.record_for_test(&[&out], |raw, command| {
                    let copy = [vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: out_offset,
                        size: LEN,
                    }];
                    // SAFETY: the command buffer is recording; the import lives until the test
                    // frees it after the wait, and the Shared buffer is held.
                    unsafe {
                        record(
                            raw,
                            command,
                            transfer(imported, external, other_family, false),
                        );
                        raw.cmd_copy_buffer(command, imported, out_buffer, &copy);
                    }
                })
                .expect("the read");
                read.commit().expect("a commit");
                finished(name, &read);
                assert_eq!(read.error(), None, "{name}");
                let contents = out.contents().expect("Shared");
                // SAFETY: the buffer's bytes, which no command writes any more.
                let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), LEN as usize) };
                let wrong = (bytes.iter().enumerate())
                    .find(|&(at, &byte)| byte != if (at as u64) < LEN / 2 { 0x5a } else { 0xa5 });
                assert_eq!(
                    wrong, None,
                    "{name}: {handle:?}: the import read rt's bytes"
                );

                // The other API writes the whole block and releases it; rt acquires it and a
                // blit reads the other API's bytes.
                let write = other_queue.command_buffer().expect("a command buffer");
                write
                    .record_for_test(&[], |raw, command| {
                        // SAFETY: the command buffer is recording; the import lives until the
                        // test frees it after the wait.
                        unsafe {
                            raw.cmd_fill_buffer(command, imported, 0, LEN, 0x3c3c_3c3c);
                            record(
                                raw,
                                command,
                                transfer(imported, other_family, external, true),
                            );
                        }
                    })
                    .expect("the write");
                write.commit().expect("a commit");
                finished(name, &write);
                assert_eq!(write.error(), None, "{name}");
                let marked = handed(&counters.metrics());
                (block.external_writes_done())
                    .unwrap_or_else(|error| panic!("{name}: {handle:?}: the mark: {error}"));
                assert_eq!(
                    delta(marked),
                    [0, 0],
                    "{name}: {handle:?}: external_writes_done records nothing"
                );
                let mine_block = (device.take_block(MemoryClass::Shared, LEN))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mine = (device.new_buffer(mine_block.id, 0, LEN, None)).expect("a buffer");
                let back = queue.command_buffer().expect("a command buffer");
                let mut encoder = back.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_buffer_to_buffer(&buffer, 0, &mine, 0, LEN))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                back.commit().expect("a commit");
                finished(name, &back);
                assert_eq!(back.error(), None, "{name}");
                assert_eq!(
                    delta(marked),
                    [1, 1],
                    "{name}: {handle:?}: the read's submission acquires and releases the block"
                );
                let contents = mine.contents().expect("Shared");
                // SAFETY: the buffer's bytes, which no command writes any more.
                let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), LEN as usize) };
                let wrong = (bytes.iter().enumerate()).find(|&(_, &byte)| byte != 0x3c);
                assert_eq!(
                    wrong, None,
                    "{name}: {handle:?}: rt read the other API's bytes"
                );
                drop((
                    back,
                    mine,
                    mine_block,
                    write,
                    read,
                    other_queue,
                    out,
                    out_block,
                ));
                // SAFETY: nothing uses the import any more.
                unsafe {
                    other.raw().device.destroy_buffer(imported, None);
                    other.raw().device.free_memory(memory, None);
                }
                drop(other);

                drop((queue, buffer, block));
                // The exports gauges fall with the export's memory, as the Blocks gauge does; the
                // Blocks gauge also moves with what the block-maker thread makes beside the test
                // (the pool's units, the parameter ring's next block), so only these are read.
                within("the export's free", || {
                    let gauges = counters.gauges();
                    (gauges.exports, gauges.export_bytes) == (before.exports, before.export_bytes)
                });
                exported += 1;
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
            println!("M2V-MATRIX metric {test}/handles_exported {exported}");
        });
    }

    /// No image is made in an exported block's memory, which is dedicated to its buffer
    /// (`VUID-vkBindImageMemory-memory-10926`): a texture over a buffer in it is the counted copy,
    /// and a heap texture in it is `Gap::HeapTexture`.
    #[test]
    fn an_exported_block_holds_no_image() {
        let test = Label::ExportImage;
        each_device(test, |name, _, device| {
            let Some(handle) = (ExportHandle::ALL.into_iter())
                .find(|&handle| device.new_exported_block(handle, LEN).is_ok())
            else {
                println!("export: {name}: exports no handle");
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
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let copies = device.counters().metrics().over_copies - before;
            assert!(copies > 0, "{name}: the copy in, counted");
            println!("M2V-MATRIX metric {test}/over_copies {copies}");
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
        each_device(Label::ExportSubmits, |name, _, device| {
            let Some(handle) = (ExportHandle::ALL.into_iter()).find(|&handle| {
                device.core().exports.offers(handle)
                    && (!handle.foreign() || enabled(&device, ash::ext::queue_family_foreign::NAME))
            }) else {
                println!("export: {name}: exports no handle");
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

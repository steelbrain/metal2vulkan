//! An exported surface's release points (`Surface::wait_for_release`), under a device cfg on
//! Linux, on every device of the cfg's kind, over a dma-buf plane of the device's own modifiers
//! (`surface_modifiers`), which a second device of the same physical device imports as the other
//! API:
//!
//! - the stand-in writes a picture into the plane in a submission that signals a binary
//!   semaphore, exported as a sync file; given to the surface, it is waited for by the acquire at
//!   the head of rt's next read of the plane, which reads the picture exactly; the submit info
//!   that command buffer heads waits for the imported semaphore at every stage; and
//!   `Metrics::surface_release_waits` counts one wait;
//! - two sync files given before a use merge into one (`Metrics::surface_release_merges`), which
//!   the next use waits for once, and the use after it waits for nothing;
//! - a command buffer whose only use of the surface is a bind of its plane, in a render pass that
//!   draws nothing, waits for the release point at its acquire, and the read after it reads the
//!   picture and waits for nothing;
//! - rt's use of the surface waits for nothing of the other API's unless a release point is
//!   given: it completes while the stand-in's queue is held on a timeline the host has not yet
//!   signalled;
//! - a file that is not a sync file is refused, `Error::Fd`;
//! - a release point whose import answers out of memory once (`Core::fail_sync_file_imports`) is
//!   imported again after a free of the pool's idle allocations and waited for, the device alive,
//!   one retry counted (`Metrics::record_retries`);
//! - on a lost device, a release point is answered with the device's loss and none is held;
//! - a copy-form surface (an opaque fd at a pitch multiple of 4096) waits for its release point at
//!   the acquire of its block, ahead of every read of the block's bytes, a second device
//!   importing the block as the other API;
//! - each call asks the kernel once (`release::MERGE_CALLS`): the first by its file's merge with
//!   itself, a second by the merge with the pending one, which also refuses a file that is not a
//!   sync file, the pending one kept and still waited for;
//! - the other way, the other API may access the surface once the completed handler of rt's
//!   command buffer that wrote it runs, with no fence of the runtime's: the stand-in, started by
//!   the handler's word, reads rt's write exactly.
//!
//! A sync file is made only of fences that exist, so no test holds one pending on the host's
//! word: a semaphore's export as a sync file needs every signal it depends on submitted
//! (`VUID-VkSemaphoreGetFdInfoKHR-handleType-03254`). Where the device's export answers `-1`, no
//! sync file, the first test has nothing to give and ends there; the others run.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::buffer::BufferObject;
    use crate::device::lock;
    use crate::tests::command::on_device::{each_device, finished, PATIENCE};
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::labels::Label;
    use crate::tests::surface::on_device::{bytes_of, fill, import, shared, transfer, Other};
    use crate::tests::surface_modifiers::on_device::{
        asked, differ, listed, offers, picture, plane, StandIn,
    };
    use crate::{
        BufferLayout, CommandQueue, Device, DeviceLoss, Error, ExportHandle, IndexClass, Limit,
        LoadAction, PixelFormat, RenderPassDescriptor, Surface, SurfaceForm, SurfaceSpec, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use ash::vk;
    use std::os::fd::{FromRawFd, OwnedFd};
    use std::sync::atomic::Ordering::Relaxed;

    /// The plane's side.
    const SIDE: [u32; 2] = [64, 64];

    /// The plane's bytes, packed.
    const LEN: u64 = (SIDE[0] * SIDE[1] * 4) as u64;

    /// The plane's rows in a buffer, packed from its start.
    const PACKED: BufferLayout = BufferLayout {
        offset: 0,
        bytes_per_row: (SIDE[0] * 4) as u64,
        bytes_per_image: 0,
    };

    /// Whether the device's binary semaphores export a sync file.
    fn exports_sync_files(device: &Device) -> bool {
        let raw = device.raw();
        let info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        let mut properties = vk::ExternalSemaphoreProperties::default();
        // SAFETY: the physical device is the instance's.
        unsafe {
            raw.instance
                .get_physical_device_external_semaphore_properties(
                    raw.physical_device,
                    &info,
                    &mut properties,
                )
        };
        (properties.external_semaphore_features)
            .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
    }

    /// A submission of the stand-in's: what it made, destroyed once its fence has signalled.
    struct Submitted {
        device: Device,
        pool: vk::CommandPool,
        semaphores: Vec<vk::Semaphore>,
        fence: vk::Fence,
    }

    impl Submitted {
        /// Waits for the submission.
        fn finish(self) {
            let ash = self.device.raw().device;
            // SAFETY: the fence was submitted.
            unsafe { ash.wait_for_fences(&[self.fence], true, u64::MAX) }.expect("a fence wait");
        }
    }

    impl Drop for Submitted {
        fn drop(&mut self) {
            let ash = self.device.raw().device;
            // SAFETY: the fence was submitted; once it signals nothing uses what the submission
            // made.
            unsafe {
                ash.wait_for_fences(&[self.fence], true, u64::MAX)
                    .expect("a fence wait");
                for &semaphore in &self.semaphores {
                    ash.destroy_semaphore(semaphore, None);
                }
                ash.destroy_fence(self.fence, None);
                ash.destroy_command_pool(self.pool, None);
            }
        }
    }

    /// The stand-in's write of `bytes` into the plane, between its acquire from the foreign queue
    /// family and its release to it, in a submission of its own that signals `count` binary
    /// semaphores, each exported as a sync file ([`signalled`]).
    fn write(
        name: &str,
        stand_in: &StandIn,
        bytes: &crate::Buffer,
        count: usize,
    ) -> (Submitted, Option<Vec<OwnedFd>>) {
        let (buffer, offset) = bytes.device_range();
        let (acquire, release) = ([stand_in.hand(false)], [stand_in.hand(true)]);
        let (image, region) = (stand_in.image, [stand_in.region(offset)]);
        signalled(name, &stand_in.device, count, |ash, command| {
            // SAFETY: the command buffer is recording; the image and the buffer outlive the
            // submission.
            unsafe {
                ash.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().image_memory_barriers(&acquire),
                );
                let general = vk::ImageLayout::GENERAL;
                ash.cmd_copy_buffer_to_image(command, buffer, image, general, &region);
                ash.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().image_memory_barriers(&release),
                );
            }
        })
    }

    /// The commands `record` records into a command buffer of `device`'s, in a submission of its
    /// own that signals `count` binary semaphores, each exported as a sync file: the submission,
    /// and the sync files, `None` where the device's export answers `-1` for any of them.
    fn signalled(
        name: &str,
        device: &Device,
        count: usize,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> (Submitted, Option<Vec<OwnedFd>>) {
        let device = device.clone();
        let raw = device.raw();
        let ash = raw.device;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(raw.queue_family_index);
        // SAFETY: the device is live.
        let pool = unsafe { ash.create_command_pool(&pool_info, None) }.expect("a pool");
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is live.
        let command = unsafe { ash.allocate_command_buffers(&allocate) }.expect("a command")[0];
        // SAFETY: the command buffer is new.
        unsafe { ash.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()) }
            .expect("a begin");
        record(ash, command);
        // SAFETY: the command buffer is recording.
        unsafe { ash.end_command_buffer(command) }.expect("an end");
        let mut export = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
        let semaphores: Vec<vk::Semaphore> = (0..count)
            // SAFETY: the device is live.
            .map(|_| unsafe { ash.create_semaphore(&info, None) }.expect("a semaphore"))
            .collect();
        // SAFETY: the device is live.
        let fence =
            unsafe { ash.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("a fence");
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
        let signals: Vec<vk::SemaphoreSubmitInfo<'_>> = (semaphores.iter())
            .map(|&semaphore| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(semaphore)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .collect();
        let submit = [vk::SubmitInfo2::default()
            .command_buffer_infos(&commands)
            .signal_semaphore_infos(&signals)];
        device.with_present_queue(|queue| {
            // SAFETY: the command buffer is executable; the queue is held; each semaphore is
            // unsignalled.
            unsafe { ash.queue_submit2(queue, &submit, fence) }.expect("a submit")
        });
        let fds = ash::khr::external_semaphore_fd::Device::new(raw.instance, ash);
        let mut files = Vec::new();
        for &semaphore in &semaphores {
            let get = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
            // SAFETY: the semaphore's one signal is submitted, and depends on no other.
            let fd = unsafe { fds.get_semaphore_fd(&get) }
                .unwrap_or_else(|error| panic!("{name}: the other API's sync file: {error}"));
            if fd >= 0 {
                // SAFETY: the export made the fd, which is ours.
                files.push(unsafe { OwnedFd::from_raw_fd(fd) });
            }
        }
        let submitted = Submitted {
            device: device.clone(),
            pool,
            semaphores,
            fence,
        };
        let files = (files.len() == count).then_some(files);
        (submitted, files)
    }

    /// rt's read of the whole plane into `out`, committed and waited for.
    fn read(name: &str, queue: &CommandQueue, texture: &Texture, out: &crate::Buffer) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [SIDE[0], SIDE[1], 1],
            out,
            PACKED,
        ))
        .unwrap_or_else(|error| panic!("{name}: rt's read: {error}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}: rt's read");
    }

    /// The surface's waits for release points and its merges so far.
    fn counted(device: &Device) -> [u64; 2] {
        let metrics = device.counters().metrics();
        [
            metrics.surface_release_waits,
            metrics.surface_release_merges,
        ]
    }

    /// A one-plane dma-buf surface of the device's own `BGRA8Unorm` modifiers, made ready, and
    /// the stand-in that imports it.
    fn surface_and_stand_in(
        name: &str,
        instance: &crate::Instance,
        device: &Device,
    ) -> (Surface, StandIn) {
        let format = vk::Format::B8G8R8A8_UNORM;
        let asked = asked(&listed(device, format));
        let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        let planes = [plane(PixelFormat::BGRA8Unorm, SIDE, usage)];
        let mut spec = SurfaceSpec::new(ExportHandle::DmaBuf, &planes);
        spec.modifiers = &asked;
        let (surface, export) = (device.new_exported_surface(&spec))
            .unwrap_or_else(|error| panic!("{name}: the surface: {error}"));
        (surface.wait_until_ready())
            .unwrap_or_else(|error| panic!("{name}: the ready wait: {error}"));
        let modifier = export.modifier.expect("a dma-buf's modifier");
        let laid = export.planes.clone();
        let handle = (export.export.handle, export.export.size);
        let stand_in = StandIn::new(
            name,
            instance,
            device,
            (handle.0, handle.1, export.export.memory_type),
            (format, SIDE),
            (modifier, &laid),
        );
        (surface, stand_in)
    }

    /// A release point given to a surface is waited for by the acquire at the head of rt's next
    /// use of it, at every stage, and that use reads what the other API wrote before the point;
    /// two given before a use merge, and are waited for once.
    #[test]
    fn every_device_waits_for_a_release_point_at_its_next_use_of_the_surface() {
        each_device(Label::SurfaceRelease, |name, instance, device| {
            if !offers(&device) || !exports_sync_files(&device) {
                println!("surface-release: {name}: no dma-buf of a modifier, or no sync file");
                return;
            }
            if device.core().exports.sync_file.is_none() {
                let (surface, _stand_in) = surface_and_stand_in(name, instance, &device);
                let file = std::fs::File::open("/dev/null").expect("/dev/null");
                let answer = surface.wait_for_release(OwnedFd::from(file));
                assert!(
                    matches!(answer, Err(Error::Limit(Limit::NoSyncFile))),
                    "{name}: a device that imports no sync file: {answer:?}"
                );
                println!("surface-release: {name}: imports no sync file, Limit::NoSyncFile");
                return;
            }
            let (surface, stand_in) = surface_and_stand_in(name, instance, &device);
            let texture = &surface.planes()[0];
            let queue = device.new_command_queue(4).expect("a queue");
            let (_out_block, out) = shared(&device, LEN);
            let (_source_block, source) = shared(&stand_in.device, LEN);
            let len = LEN as usize;

            // One release point: the stand-in's write of picture 3 is what rt reads.
            let third = picture(3, SIDE);
            fill(&source, |bytes| bytes[..len].copy_from_slice(&third));
            let before = counted(&device);
            let (submitted, files) = write(name, &stand_in, &source, 1);
            let Some(files) = files else {
                submitted.finish();
                println!(
                    "surface-release: {name}: the device's export answered -1, no sync file to \
                     give"
                );
                return;
            };
            for file in files {
                (surface.wait_for_release(file))
                    .unwrap_or_else(|error| panic!("{name}: the release point: {error}"));
            }
            let recorded = lock(&device.core().work.release_waits).len();
            read(name, &queue, texture, &out);
            submitted.finish();
            assert_eq!(
                differ(&bytes_of(&out)[..len], &third, SIDE[0]),
                None,
                "{name}: rt reads what the other API wrote before its release point"
            );
            let after = counted(&device);
            assert_eq!(
                [after[0] - before[0], after[1] - before[1]],
                [1, 0],
                "{name}: one wait, no merge"
            );
            // The acquire that waited heads a submit info that waits for its semaphore at every
            // stage.
            let waited = lock(&device.core().work.release_waits)[recorded..].to_vec();
            assert_eq!(waited.len(), 1, "{name}: one acquire waited");
            let (command, semaphores) = &waited[0];
            let infos = lock(&device.core().work.waiting_infos).clone();
            let heads = (infos.iter()).any(|(first, waits)| {
                *first == Some(*command)
                    && (semaphores.iter()).all(|semaphore| {
                        waits.contains(&(*semaphore, vk::PipelineStageFlags2::ALL_COMMANDS))
                    })
            });
            assert!(
                heads,
                "{name}: the acquire heads a submit info that waits for its release point"
            );

            // Two release points before a use: merged, waited for once; the next use waits for
            // nothing.
            let fourth = picture(4, SIDE);
            fill(&source, |bytes| bytes[..len].copy_from_slice(&fourth));
            let before = counted(&device);
            let (submitted, files) = write(name, &stand_in, &source, 2);
            for file in files.expect("sync files, as the first write gave") {
                (surface.wait_for_release(file))
                    .unwrap_or_else(|error| panic!("{name}: a release point: {error}"));
            }
            read(name, &queue, texture, &out);
            submitted.finish();
            assert_eq!(
                differ(&bytes_of(&out)[..len], &fourth, SIDE[0]),
                None,
                "{name}: rt reads what the other API wrote before both release points"
            );
            let merged = counted(&device);
            assert_eq!(
                [merged[0] - before[0], merged[1] - before[1]],
                [1, 1],
                "{name}: two calls, one merge, one wait"
            );
            read(name, &queue, texture, &out);
            assert_eq!(
                counted(&device),
                merged,
                "{name}: the next use waits for nothing"
            );
            println!(
                "surface-release: {name}: picture 3 read after its release point, one wait; two \
                 points merged and waited for once; the next use waited for nothing"
            );
        });
    }

    /// A release point given to a surface whose plane the next command buffer only binds, through
    /// a view of it in a render pass that draws nothing, is waited for by that command buffer's acquire at every
    /// stage: what a segment hands over is what its commands bind, drawn with or not, listed at
    /// the commit (`crate::command`). A read after it reads what the other API wrote before the
    /// point, and waits for nothing.
    #[test]
    fn every_device_waits_for_a_release_point_where_its_only_use_is_a_bind() {
        each_device(Label::SurfaceReleaseBindOnly, |name, instance, device| {
            if !offers(&device)
                || !exports_sync_files(&device)
                || device.core().exports.sync_file.is_none()
            {
                println!(
                    "surface-release-bind-only: {name}: no dma-buf of a modifier, or no sync file"
                );
                return;
            }
            let (surface, stand_in) = surface_and_stand_in(name, instance, &device);
            let texture = &surface.planes()[0];
            // The plane, made with no index of its own, is bound through a view of it.
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let view = (texture.new_texture_view(
                PixelFormat::BGRA8Unorm,
                TextureType::Type2D,
                0..1,
                0..1,
                Some(first),
            ))
            .unwrap_or_else(|error| panic!("{name}: a view of the plane: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let (_out_block, out) = shared(&device, LEN);
            let (_source_block, source) = shared(&stand_in.device, LEN);
            let len = LEN as usize;
            let sixth = picture(6, SIDE);
            fill(&source, |bytes| bytes[..len].copy_from_slice(&sixth));
            let (submitted, files) = write(name, &stand_in, &source, 1);
            let Some(files) = files else {
                submitted.finish();
                println!(
                    "surface-release-bind-only: {name}: the device's export answered -1, no sync \
                     file to give"
                );
                return;
            };
            for file in files {
                (surface.wait_for_release(file))
                    .unwrap_or_else(|error| panic!("{name}: the release point: {error}"));
            }
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let target = (device.new_texture_for_views(&d)).expect("a render target");
            let before = counted(&device);
            let recorded = lock(&device.core().work.release_waits).len();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let c = &mut pass.color_attachments[0];
            c.texture = Some(target.clone());
            c.load_action = LoadAction::Clear;
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: the pass: {error}"));
            (encoder.set_fragment_texture(Some(&view), 0))
                .unwrap_or_else(|error| panic!("{name}: the bind: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(
                command_buffer.error(),
                None,
                "{name}: the bind's command buffer"
            );
            let after = counted(&device);
            assert_eq!(
                [after[0] - before[0], after[1] - before[1]],
                [1, 0],
                "{name}: the bind's command buffer waits once, with no merge"
            );
            let waited = lock(&device.core().work.release_waits)[recorded..].to_vec();
            assert_eq!(waited.len(), 1, "{name}: one acquire waited");
            let (command, semaphores) = &waited[0];
            let infos = lock(&device.core().work.waiting_infos).clone();
            let heads = (infos.iter()).any(|(first, waits)| {
                *first == Some(*command)
                    && (semaphores.iter()).all(|semaphore| {
                        waits.contains(&(*semaphore, vk::PipelineStageFlags2::ALL_COMMANDS))
                    })
            });
            assert!(
                heads,
                "{name}: the bind's acquire heads a submit info that waits for its release point"
            );
            read(name, &queue, texture, &out);
            submitted.finish();
            assert_eq!(
                differ(&bytes_of(&out)[..len], &sixth, SIDE[0]),
                None,
                "{name}: the read after reads what the other API wrote before its release point"
            );
            assert_eq!(
                counted(&device),
                after,
                "{name}: the read after waits for nothing"
            );
            println!(
                "surface-release-bind-only: {name}: a bind with no draw waited for the release \
                 point at its acquire; the read after read picture 6 and waited for nothing"
            );
        });
    }

    /// rt's use of a surface waits for nothing of the other API's unless a release point is
    /// given: it completes while the stand-in's queue is held on a timeline value the host has
    /// not yet signalled, which nothing exports. A file that is not a sync file is refused.
    #[test]
    fn every_device_uses_a_surface_given_no_release_point_without_waiting() {
        each_device(Label::SurfaceReleaseNone, |name, instance, device| {
            if !offers(&device) {
                println!("surface-release-none: {name}: no dma-buf of a modifier");
                return;
            }
            let (surface, stand_in) = surface_and_stand_in(name, instance, &device);
            let texture = &surface.planes()[0];
            let queue = device.new_command_queue(4).expect("a queue");
            let (_out_block, out) = shared(&device, LEN);
            let other = &stand_in.device;
            let ash = other.raw().device;
            let mut timeline = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut timeline);
            // SAFETY: the device is live; both are destroyed below, once the gate has passed.
            let (gate, fence) = unsafe {
                (
                    ash.create_semaphore(&info, None).expect("a timeline"),
                    (ash.create_fence(&vk::FenceCreateInfo::default(), None)).expect("a fence"),
                )
            };
            let wait = [vk::SemaphoreSubmitInfo::default()
                .semaphore(gate)
                .value(1)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let batch = [vk::SubmitInfo2::default().wait_semaphore_infos(&wait)];
            other.with_present_queue(|queue| {
                // SAFETY: the queue is held; the batch only waits, for a value the host signals
                // below.
                unsafe { ash.queue_submit2(queue, &batch, fence) }.expect("the gate")
            });
            let before = counted(&device);
            read(name, &queue, texture, &out);
            assert_eq!(
                counted(&device),
                before,
                "{name}: no wait without a release point"
            );
            let signal = vk::SemaphoreSignalInfo::default().semaphore(gate).value(1);
            // SAFETY: the timeline is live, at 0; the fence was submitted; nothing uses either
            // once it signals.
            unsafe {
                ash.signal_semaphore(&signal).expect("the gate's signal");
                ash.wait_for_fences(&[fence], true, u64::MAX)
                    .expect("the gate's pass");
                ash.destroy_fence(fence, None);
                ash.destroy_semaphore(gate, None);
            }
            if device.core().exports.sync_file.is_some() {
                let file = std::fs::File::open("/dev/null").expect("/dev/null");
                let answer = surface.wait_for_release(OwnedFd::from(file));
                assert!(
                    matches!(answer, Err(Error::Fd(_))),
                    "{name}: a file that is not a sync file: {answer:?}"
                );
            }
            println!(
                "surface-release-none: {name}: rt's read completed while the other API's queue \
                 was held; /dev/null refused"
            );
        });
    }

    /// The other API may access a surface once the completed handler of rt's command buffer
    /// that wrote it runs, with no fence of the runtime's: the part releases the surface at its
    /// end and the command buffer completes after that release, so the stand-in, started by the
    /// handler's word alone, reads rt's write exactly.
    #[test]
    fn every_device_hands_a_surface_over_by_the_time_its_writers_completed_handler_runs() {
        each_device(
            Label::SurfaceReleaseAtCompletion,
            |name, instance, device| {
                if !offers(&device) {
                    println!("surface-release-at-completion: {name}: no dma-buf of a modifier");
                    return;
                }
                let (surface, stand_in) = surface_and_stand_in(name, instance, &device);
                let texture = &surface.planes()[0];
                let queue = device.new_command_queue(4).expect("a queue");
                let (_source_block, source) = shared(&device, LEN);
                let (_out_block, out) = shared(&stand_in.device, LEN);
                let len = LEN as usize;
                let fifth = picture(5, SIDE);
                fill(&source, |bytes| bytes[..len].copy_from_slice(&fifth));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_buffer(
                    &source,
                    PACKED,
                    [SIDE[0], SIDE[1], 1],
                    texture,
                    TexturePlace::default(),
                ))
                .unwrap_or_else(|error| panic!("{name}: rt's write: {error}"));
                encoder.end_encoding();
                let (done, completed) = std::sync::mpsc::channel::<()>();
                (command_buffer.add_completed_handler(move |_| {
                    let _ = done.send(());
                }))
                .expect("a completed handler");
                command_buffer.commit().expect("a commit");
                (completed.recv_timeout(PATIENCE)).expect("rt's completed handler");
                stand_in.copy(name, &out, true);
                assert_eq!(command_buffer.error(), None, "{name}: rt's write");
                assert_eq!(
                    differ(&bytes_of(&out)[..len], &fifth, SIDE[0]),
                    None,
                    "{name}: the other API reads rt's write once rt's completed handler ran"
                );
                println!(
                "surface-release-at-completion: {name}: the stand-in, started from rt's completed \
                 handler, read picture 5 exactly"
            );
            },
        );
    }

    /// A release point whose import into a semaphore answers out of host memory once is imported
    /// again, into a new semaphore, after a free of the pool's idle allocations, as a recording of
    /// the runtime's own is made again: the next use waits for it and reads what the other API
    /// wrote before it, the device lives, and one retry counts in `Metrics::record_retries`.
    #[test]
    fn every_device_imports_a_release_point_again_after_its_import_failed_once() {
        each_device(
            Label::SurfaceReleaseImportRetry,
            |name, instance, device| {
                if !offers(&device)
                    || !exports_sync_files(&device)
                    || device.core().exports.sync_file.is_none()
                {
                    println!(
                    "surface-release-import-retry: {name}: no dma-buf of a modifier, or no sync \
                     file"
                );
                    return;
                }
                let (surface, stand_in) = surface_and_stand_in(name, instance, &device);
                let texture = &surface.planes()[0];
                let queue = device.new_command_queue(4).expect("a queue");
                let (_out_block, out) = shared(&device, LEN);
                let (_source_block, source) = shared(&stand_in.device, LEN);
                let len = LEN as usize;
                let sixth = picture(6, SIDE);
                fill(&source, |bytes| bytes[..len].copy_from_slice(&sixth));
                let (submitted, files) = write(name, &stand_in, &source, 1);
                let Some(files) = files else {
                    submitted.finish();
                    println!(
                    "surface-release-import-retry: {name}: the device's export answered -1, no \
                     sync file to give"
                );
                    return;
                };
                for file in files {
                    (surface.wait_for_release(file))
                        .unwrap_or_else(|error| panic!("{name}: the release point: {error}"));
                }
                let before = device.counters().metrics();
                device.core().fail_sync_file_imports.store(1, Relaxed);
                read(name, &queue, texture, &out);
                submitted.finish();
                let after = device.counters().metrics();
                assert_eq!(
                    device.core().fail_sync_file_imports.load(Relaxed),
                    0,
                    "{name}: the import's failure was taken"
                );
                assert_eq!(
                differ(&bytes_of(&out)[..len], &sixth, SIDE[0]),
                None,
                "{name}: rt reads what the other API wrote before its release point, imported again"
            );
                assert_eq!(
                    [
                        after.surface_release_waits - before.surface_release_waits,
                        after.record_retries - before.record_retries,
                    ],
                    [1, 1],
                    "{name}: one wait, one retry"
                );
                println!(
                "surface-release-import-retry: {name}: the import failed once and was made again; \
                 picture 6 read after its release point"
            );
            },
        );
    }

    /// On a lost device, a release point is answered with the device's loss, as the device's
    /// waits answer it (`Error::Vulkan` of the loss's call and result), and none is held: the
    /// call closes the file.
    #[test]
    fn every_device_answers_a_release_point_given_on_a_lost_device_with_the_loss() {
        each_device(Label::SurfaceReleaseLost, |name, instance, device| {
            if !offers(&device)
                || !exports_sync_files(&device)
                || device.core().exports.sync_file.is_none()
            {
                println!("surface-release-lost: {name}: no dma-buf of a modifier, or no sync file");
                return;
            }
            let (surface, stand_in) = surface_and_stand_in(name, instance, &device);
            let (_source_block, source) = shared(&stand_in.device, LEN);
            let (submitted, files) = write(name, &stand_in, &source, 1);
            submitted.finish();
            let Some(files) = files else {
                println!(
                    "surface-release-lost: {name}: the device's export answered -1, no sync file \
                     to give"
                );
                return;
            };
            device.report_loss(DeviceLoss {
                call: "vkQueuePresentKHR",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            });
            for file in files {
                let answer = surface.wait_for_release(file);
                assert!(
                    matches!(
                        &answer,
                        Err(Error::Vulkan { call, result })
                            if *call == "vkQueuePresentKHR"
                                && *result == vk::Result::ERROR_DEVICE_LOST
                    ),
                    "{name}: a release point on a lost device: {answer:?}"
                );
            }
            assert!(
                !surface.release_pending(),
                "{name}: a lost device holds no release point"
            );
            println!("surface-release-lost: {name}: answered with the loss; no release point held");
        });
    }

    /// Each release point given costs the kernel one call: the first, its merge with itself; a
    /// second, its merge with the pending one, which refuses a file that is not a sync file by
    /// itself, the pending one kept and waited for at the next use.
    #[test]
    fn every_device_holds_each_release_point_by_one_kernel_call() {
        each_device(Label::SurfaceReleaseMergeCalls, |name, instance, device| {
            if !offers(&device)
                || !exports_sync_files(&device)
                || device.core().exports.sync_file.is_none()
            {
                println!(
                    "surface-release-merge-calls: {name}: no dma-buf of a modifier, or no sync file"
                );
                return;
            }
            let (surface, stand_in) = surface_and_stand_in(name, instance, &device);
            let texture = &surface.planes()[0];
            let queue = device.new_command_queue(4).expect("a queue");
            let (_out_block, out) = shared(&device, LEN);
            let (_source_block, source) = shared(&stand_in.device, LEN);
            let len = LEN as usize;
            let seventh = picture(7, SIDE);
            fill(&source, |bytes| bytes[..len].copy_from_slice(&seventh));
            let (submitted, files) = write(name, &stand_in, &source, 2);
            let Some(files) = files else {
                submitted.finish();
                println!(
                    "surface-release-merge-calls: {name}: the device's export answered -1, no \
                     sync file to give"
                );
                return;
            };
            let calls = || crate::release::MERGE_CALLS.load(Relaxed);
            let mut asked = Vec::new();
            for file in files {
                let before = calls();
                (surface.wait_for_release(file))
                    .unwrap_or_else(|error| panic!("{name}: a release point: {error}"));
                asked.push(calls() - before);
            }
            let before = calls();
            let file = std::fs::File::open("/dev/null").expect("/dev/null");
            let answer = surface.wait_for_release(OwnedFd::from(file));
            asked.push(calls() - before);
            assert!(
                matches!(answer, Err(Error::Fd(_))),
                "{name}: a file that is not a sync file, one pending: {answer:?}"
            );
            assert_eq!(asked, [1, 1, 1], "{name}: one kernel call for each call");
            assert!(surface.release_pending(), "{name}: the pending one is kept");
            let waits = counted(&device);
            read(name, &queue, texture, &out);
            submitted.finish();
            assert_eq!(
                differ(&bytes_of(&out)[..len], &seventh, SIDE[0]),
                None,
                "{name}: rt reads what the other API wrote before both release points"
            );
            assert_eq!(
                counted(&device)[0] - waits[0],
                1,
                "{name}: the merged point is waited for once"
            );
            println!(
                "surface-release-merge-calls: {name}: one kernel call for each of three calls; \
                 /dev/null refused with one pending, which was kept and waited for once"
            );
        });
    }

    /// A copy-form surface's release point is waited for by the acquire of its block at the head
    /// of the next part that hands the block over, ahead of every read of the block's bytes (a
    /// copy-in into the plane's own image, where it takes one, among them): the next use reads
    /// what the other API wrote into the block before its release point. The
    /// surface is an opaque fd's at a pitch multiple of 4096, which no device's linear pitch for a
    /// 64-texel row of 4 bytes meets; a second device of the same physical device imports the
    /// block as a buffer. A device that takes another form has nothing here to check, and says so.
    #[test]
    fn every_device_waits_for_a_copy_form_surfaces_release_point_at_its_blocks_acquire() {
        each_device(Label::SurfaceReleaseCopyForm, |name, instance, device| {
            let handle = ExportHandle::OpaqueFd;
            if !device.core().exports.offers(handle)
                || !exports_sync_files(&device)
                || device.core().exports.sync_file.is_none()
            {
                println!("surface-release-copy-form: {name}: no opaque fd export, or no sync file");
                return;
            }
            let planes = [plane(
                PixelFormat::BGRA8Unorm,
                SIDE,
                TextureUsage::SHADER_READ,
            )];
            let mut spec = SurfaceSpec::new(handle, &planes);
            spec.pitch_multiple = 4096;
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: the surface: {error}"));
            if !matches!(export.form, SurfaceForm::Copy(_)) {
                println!(
                    "surface-release-copy-form: {name}: form {:?}, not the copy form",
                    export.form
                );
                return;
            }
            (surface.wait_until_ready())
                .unwrap_or_else(|error| panic!("{name}: the ready wait: {error}"));
            let (form, laid, total) = (export.form, export.planes[0], export.export.size);
            let physical = (devices_of_the_cfgs_kind(instance).into_iter())
                .map(|(_, physical)| physical)
                .find(|physical| physical.raw() == device.raw().physical_device)
                .expect("the device's physical device");
            let other_device = Device::new(&physical, Default::default())
                .unwrap_or_else(|error| panic!("{name}: the second device: {error}"));
            let other_queue = other_device.new_command_queue(4).expect("a queue");
            let imported = import(&other_device, handle, export);
            let other = Other {
                device: other_device,
                queue: other_queue,
                import: imported,
                external: handle.family(),
            };
            let eighth = picture(8, SIDE);
            let row = (SIDE[0] * 4) as usize;
            let (_theirs_block, theirs) = shared(&other.device, total);
            fill(&theirs, |bytes| {
                for (y, texels) in eighth.chunks(row).enumerate() {
                    let at = (laid.offset + y as u64 * laid.row_pitch) as usize;
                    bytes[at..at + row].copy_from_slice(texels);
                }
            });
            let family = other.device.raw().queue_family_index;
            let (from, offset) = theirs.device_range();
            let (block, len) = (other.import.buffer, other.import.len);
            let copy = [vk::BufferCopy {
                src_offset: offset,
                dst_offset: 0,
                size: len,
            }];
            let release = [transfer(block, family, other.external, true)];
            let (submitted, files) = signalled(name, &other.device, 1, |ash, command| {
                // SAFETY: the command buffer is recording; the import and the buffer outlive the
                // submission.
                unsafe {
                    ash.cmd_copy_buffer(command, from, block, &copy);
                    ash.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default().buffer_memory_barriers(&release),
                    );
                }
            });
            let Some(files) = files else {
                submitted.finish();
                println!(
                    "surface-release-copy-form: {name}: the device's export answered -1, no sync \
                     file to give"
                );
                return;
            };
            for file in files {
                (surface.wait_for_release(file))
                    .unwrap_or_else(|error| panic!("{name}: the release point: {error}"));
            }
            (surface.external_writes_done())
                .unwrap_or_else(|error| panic!("{name}: the writes' mark: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let (_out_block, out) = shared(&device, LEN);
            let before = counted(&device);
            let recorded = lock(&device.core().work.release_waits).len();
            read(name, &queue, &surface.planes()[0], &out);
            submitted.finish();
            let len = LEN as usize;
            assert_eq!(
                differ(&bytes_of(&out)[..len], &eighth, SIDE[0]),
                None,
                "{name}: rt reads what the other API wrote into the block before its release point"
            );
            let after = counted(&device);
            assert_eq!(
                [after[0] - before[0], after[1] - before[1]],
                [1, 0],
                "{name}: one wait, no merge"
            );
            let waited = lock(&device.core().work.release_waits)[recorded..].to_vec();
            assert_eq!(waited.len(), 1, "{name}: one acquire waited");
            let (command, semaphores) = &waited[0];
            let infos = lock(&device.core().work.waiting_infos).clone();
            let heads = (infos.iter()).any(|(first, waits)| {
                *first == Some(*command)
                    && (semaphores.iter()).all(|semaphore| {
                        waits.contains(&(*semaphore, vk::PipelineStageFlags2::ALL_COMMANDS))
                    })
            });
            assert!(
                heads,
                "{name}: the block's acquire heads a submit info that waits for its release point"
            );
            println!(
                "surface-release-copy-form: {name}: form {form:?}; picture 8 read after its \
                 release point, one wait at the block's acquire"
            );
            drop(other);
        });
    }
}

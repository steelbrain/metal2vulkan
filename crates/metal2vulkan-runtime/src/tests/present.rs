//! Presenting: a drawable's texture over a swapchain's image, the consumer's acquire of it, the
//! command buffer that presents it, and the swapchain's end.
//!
//! No test has a window. Where the instance offers `VK_EXT_headless_surface` (a surface with no
//! window system) and the device presents to it, one test presents through a real swapchain of
//! such a surface with `vkQueuePresentKHR`, under the layer, which holds each present's wait to a
//! signal already submitted and its image to the present layout; each test run prints which
//! surface it had (`M2V-SURFACE`). The other tests run on every device, as a present cannot be
//! read back: an image made as a swapchain makes its images stands in for one, a 2D
//! `B8G8R8A8_UNORM` image of one level and layer, optimal, of the usage a consumer's swapchain
//! asks (colour attachment, transfer source and destination, sampled), in the undefined layout,
//! with memory the test allocates and frees. A submission of the test's own on the
//! presenting queue stands in for the present: it waits on the command buffer's semaphore, as a
//! present does, copies the image out of the present layout, and leaves it in that layout, as the
//! presentation engine leaves an image it showed. The layer holds its wait to the rule a present's
//! is held to: a binary semaphore wait on a signal already submitted. Destroying the stand-in
//! image stands in for destroying the swapchain, under the same rule (every use complete).
//!
//! - Under a device cfg, on every device of the cfg's kind, under the validation layer, for a
//!   render-target drawable (home: the attachment layout) and a shader-read one (home:
//!   shader-read-only), each at an index: three frames of acquire, a pass, present and the stand-in present. The
//!   first clears, the second loads and stores what the first left (the move home after a present
//!   starts in the present layout and keeps the texels), the third clears again. The first and
//!   third present from the test's thread once `wait_until_scheduled` returns, beside a scheduled
//!   handler that sleeps, so a command buffer scheduled before its submission passed
//!   `vkQueueSubmit2` would have the stand-in wait on an unsubmitted signal, which the layer
//!   reports; the second presents from the command buffer's own scheduled handler. The stand-in
//!   reads each frame's texels in the present layout, which the layer checks against what the
//!   runtime recorded. A presenting command buffer is one submission. The swapchain goes as the
//!   guide says: its command buffers complete, its texture dropped, then the image destroyed,
//!   before the texture's views go.
//! - Encoders recorded before the drawable is acquired: two frames, each a pass that draws into a
//!   drawable not yet acquired, with an unrelated command buffer committed after the acquire in the
//!   first and before it in the second, whose pass is open across the acquire and loads the first's
//!   texels. The stand-in reads both frames' texels.
//! - A drawable over images with the input attachment usage, a consumer's swapchain's choice, is
//!   viewed as an attachment with that usage only on a device without the attachment feedback
//!   loop; one frame into it presents its clear.
//! - Where the device presents to a headless surface: twice as many frames as a real swapchain
//!   has images, each image's drawable acquired after a fenced acquire, cleared at the image's
//!   first acquire and loaded at a later one, its texels copied out and held to that clear, and
//!   presented with `vkQueuePresentKHR`, from the test's thread or the scheduled handler. The
//!   driver picks which image each acquire returns; more frames than images acquire some image
//!   twice whatever it picks. The swapchain is destroyed as the guide says, on a panic too, and a
//!   second is made on the surface.
//! - The presenting queue is the runtime's, under its lock: a command buffer committed while a
//!   stand-in present holds the queue is submitted only once the present lets the queue go, and
//!   the present's own wait, for a signal already submitted, ends meanwhile.
//! - One command buffer presents two drawables, each signalling a semaphore of its own; the same
//!   semaphore for both, and the same drawable twice, are refused.
//! - Two drawables are presented while a blit, a compute or a render encoder of the command buffer
//!   is open, as Metal takes `presentDrawable:` there; one dropped uncommitted leaves its drawable
//!   acquired.
//! - What a drawable's texture is not is refused: another descriptor, format or usage than the
//!   swapchain's images, an acquire or a present of a texture that is not a drawable's, a present
//!   of a drawable not acquired, a second acquire, and a second present; a command buffer dropped
//!   uncommitted leaves its drawable acquired, and the swapchain goes once a command buffer with
//!   commands committed after the acquire has completed.
//! - GPU-waited acquires (`CommandBuffer::acquire_drawable`): waits on a binary semaphore on the
//!   GPU without an upload, refuses invalid calls and rolls back uncommitted acquires, keeps the
//!   wait on an `OutOfMemory` withdrawal retry so the semaphore is unsignalled, and reports
//!   per-semaphore `binary_wait_submitted` across pre-acquire abandonment, two-acquire
//!   split-segment abandonment, injected pre-submit OOM device loss and post-loss commits.
//! - A commit that presents a drawable holds no handle of the device once another thread can
//!   complete the command buffer: a completed handler that drops the last handles while the commit
//!   is still in its call leaves the teardown to the reaper.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::buffer::BufferObject;
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{
        each_device, fill, finished, on_each_device, within, word, Arena, PATIENCE,
    };
    use crate::tests::draw::on_device as draws;
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        host_time, Buffer, BufferLayout, ClearColor, CommandBuffer, CommandBufferError,
        CommandBufferStatus, CommandQueue, Device, Error, IndexClass, Instance, LoadAction,
        PixelFormat, PrimitiveType, Refusal, RenderPassDescriptor, ScissorRect, StorageMode,
        StoreAction, Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use ash::prelude::VkResult;
    use ash::vk;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex, PoisonError};
    use std::thread;
    use std::time::Duration;

    /// The stand-in swapchain's image extent.
    const EXTENT: [u32; 2] = [8, 4];

    /// The usage a consumer's swapchain asks its images for.
    const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
        vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
            | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
            | vk::ImageUsageFlags::TRANSFER_DST.as_raw()
            | vk::ImageUsageFlags::SAMPLED.as_raw(),
    );

    /// A swapchain's create info, of `B8G8R8A8_UNORM` images of `usage`, as far as the runtime
    /// reads it: no surface is named.
    fn swapchain(usage: vk::ImageUsageFlags) -> vk::SwapchainCreateInfoKHR<'static> {
        vk::SwapchainCreateInfoKHR::default()
            .min_image_count(1)
            .image_format(vk::Format::B8G8R8A8_UNORM)
            .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .image_extent(vk::Extent2D {
                width: EXTENT[0],
                height: EXTENT[1],
            })
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
    }

    /// The drawable's descriptor: a Private `BGRA8Unorm` 2D texture of the swapchain's extent.
    fn descriptor(usage: TextureUsage) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(
            TextureType::Type2D,
            PixelFormat::BGRA8Unorm,
            EXTENT[0],
            EXTENT[1],
        );
        d.usage = usage;
        d.storage_mode = StorageMode::Private;
        d
    }

    /// An image made as a swapchain makes its images, of `info`, with memory of its own.
    struct StandIn {
        image: vk::Image,
        memory: vk::DeviceMemory,
    }

    impl StandIn {
        fn new(device: &Device, info: &vk::SwapchainCreateInfoKHR<'_>) -> StandIn {
            let raw = device.raw();
            let image_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(info.image_format)
                .extent(vk::Extent3D {
                    width: info.image_extent.width,
                    height: info.image_extent.height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(info.image_array_layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(info.image_usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: a valid create info on the live device; the image is bound once to memory
            // of a type its requirements allow, and destroyed by `destroy`.
            unsafe {
                let image = (raw.device.create_image(&image_info, None)).expect("an image");
                let needs = raw.device.get_image_memory_requirements(image);
                let types =
                    (raw.instance).get_physical_device_memory_properties(raw.physical_device);
                let allowed = |i: &u32| needs.memory_type_bits & (1 << i) != 0;
                let local = |i: &u32| {
                    types.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                };
                let index = (0..types.memory_type_count)
                    .find(|i| allowed(i) && local(i))
                    .or_else(|| (0..types.memory_type_count).find(allowed))
                    .expect("a memory type for the image");
                let allocate = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(index);
                let memory = (raw.device.allocate_memory(&allocate, None)).expect("memory");
                (raw.device.bind_image_memory(image, memory, 0)).expect("a bind");
                StandIn { image, memory }
            }
        }

        /// Destroys the image and frees its memory, as `vkDestroySwapchainKHR` destroys a
        /// swapchain's images.
        ///
        /// # Safety
        ///
        /// Every submission that used the image has completed, and nothing uses it again. Its
        /// texture's views may live on.
        unsafe fn destroy(self, device: &Device) {
            let raw = device.raw();
            // SAFETY: the caller's contract.
            unsafe {
                raw.device.destroy_image(self.image, None);
                raw.device.free_memory(self.memory, None);
            }
        }
    }

    /// The consumer's present, stood in for on the presenting queue: a submission that waits on
    /// `ready`, as a present does, copies `image`, a stand-in's, out of the present layout into
    /// `out`, and moves it back to that layout, as the presentation engine leaves an image it
    /// showed; its fence waited for. It panics in nothing, as a scheduled handler runs it.
    fn show(device: &Device, image: vk::Image, ready: vk::Semaphore, out: &Buffer) -> VkResult<()> {
        let raw = device.raw();
        let d = raw.device;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let barrier = |old, new, src: vk::PipelineStageFlags2, dst, access| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src)
                .dst_stage_mask(dst)
                .dst_access_mask(access)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)
        };
        // After the semaphore wait, which waits in every stage.
        let away = [barrier(
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        )];
        let back = [barrier(
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::PipelineStageFlags2::COPY,
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
        )];
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let (target, offset) = out.device_range();
        let copy = [vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: EXTENT[0],
                height: EXTENT[1],
                depth: 1,
            })];
        // SAFETY: the pool, the command buffer and the fence are this call's, used by this thread
        // alone and destroyed once the fence is waited for (left where the wait fails, which
        // fails the test); the image is a stand-in's, in the present layout once the submission's
        // wait is met; `out` holds the copy's bytes.
        unsafe {
            let pool_info =
                vk::CommandPoolCreateInfo::default().queue_family_index(raw.queue_family_index);
            let pool = d.create_command_pool(&pool_info, None)?;
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command = d.allocate_command_buffers(&allocate)?[0];
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(command, &begin)?;
            let dependency = vk::DependencyInfo::default().image_memory_barriers(&away);
            d.cmd_pipeline_barrier2(command, &dependency);
            d.cmd_copy_image_to_buffer(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                &copy,
            );
            let dependency = vk::DependencyInfo::default()
                .memory_barriers(&host)
                .image_memory_barriers(&back);
            d.cmd_pipeline_barrier2(command, &dependency);
            d.end_command_buffer(command)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(ready)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
            let submit = [vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .command_buffer_infos(&commands)];
            device.with_present_queue(|queue| d.queue_submit2(queue, &submit, fence))?;
            d.wait_for_fences(&[fence], true, PATIENCE.as_nanos() as u64)?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        Ok(())
    }

    /// The bytes of the image's texels as the stand-in present copied them into `out`.
    fn texels(out: &Buffer) -> Vec<u8> {
        bytes(out, (EXTENT[0] * EXTENT[1] * 4) as usize)
    }

    /// The first `len` bytes of `out`, a Shared buffer, once the copy into it is complete and
    /// visible to the host.
    fn bytes(out: &Buffer, len: usize) -> Vec<u8> {
        assert!(
            len as u64 <= out.length(),
            "{len} bytes of {}",
            out.length()
        );
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive and at least `len` bytes long, and the copy into it is
        // complete and visible to the host.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) }.to_vec()
    }

    /// A pass in `command_buffer` into `drawable` that clears it to `clear`, or loads it, and
    /// stores it.
    fn pass(command_buffer: &CommandBuffer, drawable: &Texture, clear: Option<ClearColor>) {
        let mut d = RenderPassDescriptor::default();
        let color = &mut d.color_attachments[0];
        color.texture = Some(drawable.clone());
        color.store_action = StoreAction::Store;
        match clear {
            Some(clear) => {
                color.load_action = LoadAction::Clear;
                color.clear_color = clear;
            }
            None => color.load_action = LoadAction::Load,
        }
        command_buffer
            .render_command_encoder(&d)
            .expect("a pass into the drawable")
            .end_encoding();
    }

    /// A binary semaphore of the device, which the caller destroys once every submission that
    /// signalled or waited on it has completed.
    fn semaphore(device: &Device) -> vk::Semaphore {
        let info = vk::SemaphoreCreateInfo::default();
        // SAFETY: a valid create info on the live device.
        unsafe { device.raw().device.create_semaphore(&info, None) }.expect("a binary semaphore")
    }

    /// Where a frame's present is made.
    #[derive(Clone, Copy, Debug)]
    enum Presenter {
        /// The test's thread, once `wait_until_scheduled` returns, while a scheduled handler that
        /// sleeps 100 ms first runs: under an order that schedules the command buffer before its
        /// submission and runs the handler before that, the present comes while the handler
        /// sleeps, before the signal is submitted, and the layer reports it.
        Thread,
        /// The command buffer's own scheduled handler.
        Handler,
    }

    /// What a frame presents through: the drawable over the stand-in, the consumer's semaphore,
    /// and the buffer the stand-in present copies the texels into.
    struct Presenting<'a> {
        name: &'a str,
        device: &'a Device,
        drawable: &'a Texture,
        image: vk::Image,
        ready: vk::Semaphore,
        out: &'a Buffer,
    }

    impl Presenting<'_> {
        /// One frame, the drawable acquired: a pass into it in `command_buffer` that clears it to
        /// `clear` or loads it, its present, and the stand-in present made `from` the test's
        /// thread or the command buffer's scheduled handler, all complete.
        fn frame(&self, command_buffer: CommandBuffer, clear: Option<ClearColor>, from: Presenter) {
            let name = self.name;
            pass(&command_buffer, self.drawable, clear);
            type Shown = Arc<Mutex<Option<(CommandBufferStatus, VkResult<()>)>>>;
            let shown: Shown = Arc::new(Mutex::new(None));
            let handler = {
                let shown = Arc::clone(&shown);
                let device = self.device.clone();
                let (image, ready, out) = (self.image, self.ready, self.out.clone());
                move |command_buffer: &CommandBuffer| {
                    let result = match from {
                        Presenter::Thread => {
                            thread::sleep(Duration::from_millis(100));
                            Ok(())
                        }
                        Presenter::Handler => show(&device, image, ready, &out),
                    };
                    let mut shown = shown.lock().unwrap_or_else(PoisonError::into_inner);
                    *shown = Some((command_buffer.status(), result));
                }
            };
            command_buffer
                .add_scheduled_handler(handler)
                .expect("a scheduled handler");
            // SAFETY: `ready` is a binary semaphore of the device, unsignalled with no signal or
            // wait pending (the last stand-in present waited on it and completed), and lives past
            // the command buffer.
            unsafe { command_buffer.present_drawable(self.drawable, self.ready) }
                .unwrap_or_else(|error| panic!("{name}: a present: {error}"));
            command_buffer.commit().expect("a commit");
            if let Presenter::Thread = from {
                command_buffer
                    .wait_until_scheduled()
                    .expect("a wait outside a handler");
                assert_ne!(
                    command_buffer.status(),
                    CommandBufferStatus::Error,
                    "{name}: the presenting command buffer is scheduled"
                );
                let shown = show(self.device, self.image, self.ready, self.out);
                assert_eq!(
                    shown,
                    Ok(()),
                    "{name}: the stand-in present from the thread"
                );
            }
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let shown = shown.lock().unwrap_or_else(PoisonError::into_inner).take();
            assert_eq!(
                shown,
                Some((CommandBufferStatus::Scheduled, Ok(()))),
                "{name} {from:?}: the scheduled handler ran, with the command buffer scheduled"
            );
        }
    }

    /// Three frames into each of a render-target drawable and a shader-read one: each texel the
    /// stand-in present reads is the frame's, the second frame's those the first left; a
    /// presenting command buffer is one submission and one pass, with three barriers (its
    /// upload's two, one that moves the image home and the upload's end, and its own end's, which
    /// moves the image to the present layout) where the pass renders at home, as it renders a
    /// shader-read drawable too under unified image layouts
    /// (`floor::Capabilities::unified_layouts`), and five where it moves the image to the
    /// attachment layout and back: the second frame, which loads and draws nothing, begins no
    /// rendering and moves none.
    /// The second frame presents from the command buffer's scheduled handler. The image is
    /// destroyed once the frames' command buffers completed and the texture is dropped, before
    /// its views go.
    #[test]
    fn every_device_renders_into_a_drawable_and_signals_its_present() {
        each_device(Label::Present, |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("a grant");
            let counters = device.counters();
            let ready = semaphore(&device);
            let mut arena = Arena::new(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let first = queue.command_buffer().expect("a command buffer");
            first
                .record_for_test(&[], |_, _| {})
                .expect("a command buffer's commands");
            first.commit().expect("a commit");
            finished(name, &first);
            let read_render = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let first_clear = ClearColor::new(0.2, 0.6, 0.0, 1.0);
            let third_clear = ClearColor::new(1.0, 0.0, 0.4, 1.0);
            // `BGRA8Unorm`'s bytes: blue, green, red, alpha.
            let first_texels = [0u8, 153, 51, 255].repeat(32);
            let third_texels = [102u8, 0, 255, 255].repeat(32);
            let moves = if device.core().capabilities.unified_layouts {
                0
            } else {
                2
            };
            for (usage, index, moves, kind) in [
                (TextureUsage::RENDER_TARGET, 4097, 0, "render-target"),
                (read_render, 4096, moves, "shader-read"),
            ] {
                let index = Some(index);
                let info = swapchain(USAGE);
                let stand_in = StandIn::new(&device, &info);
                let textures = counters.gauges().textures;
                // SAFETY: the stand-in is made with `info` on the device, in the undefined
                // layout, and is destroyed as a swapchain may be, below.
                let drawable = unsafe {
                    device.new_drawable_texture(&descriptor(usage), index, stand_in.image, &info)
                }
                .unwrap_or_else(|error| panic!("{name}: a drawable's texture: {error}"));
                assert_eq!(counters.gauges().textures, textures + 1, "{name}: counted");
                let out = arena.buffer();
                let presenting = Presenting {
                    name,
                    device: &device,
                    drawable: &drawable,
                    image: stand_in.image,
                    ready,
                    out: &out,
                };
                for (clear, expected, from) in [
                    (Some(first_clear), &first_texels, Presenter::Thread),
                    (None, &first_texels, Presenter::Handler),
                    (Some(third_clear), &third_texels, Presenter::Thread),
                ] {
                    // SAFETY: the stand-in is the test's, in the present layout (or undefined
                    // before the first frame), and nothing reads it.
                    unsafe { drawable.drawable_acquired() }
                        .unwrap_or_else(|error| panic!("{name}: an acquire: {error}"));
                    settled(&device);
                    let before = counters.metrics();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    presenting.frame(command_buffer, clear, from);
                    let after = counters.metrics();
                    let barriers = 3 + if clear.is_some() { moves } else { 0 };
                    assert_eq!(
                        (
                            after.submissions - before.submissions,
                            after.barriers - before.barriers,
                            after.passes - before.passes,
                        ),
                        (1, barriers, 1),
                        "{name} {kind} {from:?}: submissions, barriers, passes of a presenting \
                         command buffer"
                    );
                    assert_eq!(
                        &texels(&out),
                        expected,
                        "{name} {kind} {from:?}: the presented texels"
                    );
                }
                // The swapchain's end, as the guide orders it: every command buffer that used the
                // image has completed (each frame's, waited for), the texture is dropped, and the
                // image goes while its views may live on.
                drop(drawable);
                // SAFETY: every submission that used the image has completed, and nothing uses it
                // again.
                unsafe { stand_in.destroy(&device) };
                within("the drawable's views to go", || {
                    counters.gauges().textures == textures
                });
            }
            // SAFETY: every submission that signalled or waited on it has completed.
            unsafe { device.raw().device.destroy_semaphore(ready, None) };
            println!("{name}: three frames presented from each drawable, one from a handler");
        });
    }

    /// Encoders recorded into a drawable's texture before [`Texture::drawable_acquired`], for a
    /// render-target drawable and a shader-read one, two frames each. The move home of each
    /// acquire goes ahead of the pass recorded before it: carried in the first frame by an
    /// unrelated command buffer committed after the acquire, and in the second by the frame's own
    /// submission, its unrelated command buffer committed before the acquire. The first pass
    /// clears and draws the top half green. The second, open across the acquire, loads that and
    /// draws the right half blue: the texels the first present left are kept.
    #[test]
    fn every_device_runs_a_pass_recorded_before_its_drawable_was_acquired() {
        let Some(library) = draws::examples() else {
            return;
        };
        each_device(Label::PresentRecordedFirst, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 2)).expect("a grant");
            let ready = semaphore(&device);
            let mut arena = Arena::new(&device);
            let filled = arena.buffer();
            let mut buffers = draws::Buffers::new(&device);
            let (positions, colors) = draws::vertices(&device, &mut buffers);
            let format = PixelFormat::BGRA8Unorm;
            let d = draws::descriptor(&library, "colored_fragment", format);
            let state = draws::state(name, &device, &d);
            let queue = device.new_command_queue(4).expect("a queue");
            let unrelated = |value: u32| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, &filled, value);
                draws::run(name, &command_buffer);
                assert_eq!(word(&filled), value, "{name}: the unrelated fill");
            };
            // `BGRA8Unorm`'s bytes: blue, green, red, alpha.
            let (red, green, blue) = ([0u8, 0, 255, 255], [0u8, 255, 0, 255], [255u8, 0, 0, 255]);
            let half = EXTENT.map(|side| side as usize / 2);
            let shown = |second: bool| -> Vec<u8> {
                (0..EXTENT[1] as usize)
                    .flat_map(|y| (0..EXTENT[0] as usize).map(move |x| (x, y)))
                    .flat_map(|(x, y)| match (second && x >= half[0], y < half[1]) {
                        (true, _) => blue,
                        (false, true) => green,
                        (false, false) => red,
                    })
                    .collect()
            };
            let target = TextureUsage::RENDER_TARGET;
            for (usage, index) in [(target, 4096), (target | TextureUsage::SHADER_READ, 4097)] {
                let info = swapchain(USAGE);
                let stand_in = StandIn::new(&device, &info);
                let d = descriptor(usage);
                // SAFETY: the stand-in is made with `info` on the device, in the undefined
                // layout, and is destroyed as a swapchain may be, below.
                let drawable =
                    unsafe { device.new_drawable_texture(&d, Some(index), stand_in.image, &info) }
                        .unwrap_or_else(|error| panic!("{name}: a drawable's texture: {error}"));
                let out = arena.buffer();
                for second in [false, true] {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut d = RenderPassDescriptor::default();
                    let color = &mut d.color_attachments[0];
                    color.texture = Some(drawable.clone());
                    color.store_action = StoreAction::Store;
                    color.clear_color = ClearColor::new(1.0, 0.0, 0.0, 1.0);
                    color.load_action = match second {
                        true => LoadAction::Load,
                        false => LoadAction::Clear,
                    };
                    let mut encoder = (command_buffer.render_command_encoder(&d)).expect("a pass");
                    (encoder.set_render_pipeline_state(&state)).expect("a state");
                    (encoder.set_vertex_buffer(Some(&positions), 0, 0)).expect("positions");
                    (encoder.set_vertex_buffer(Some(&colors), 0, 1)).expect("colours");
                    // The fixture's vertices: the top half in green, then the whole in blue.
                    if second {
                        encoder.set_scissor_rect(ScissorRect {
                            x: half[0] as u64,
                            y: 0,
                            width: half[0] as u64,
                            height: u64::from(EXTENT[1]),
                        });
                    }
                    let first = if second { 3 } else { 0 };
                    (encoder.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0))
                        .expect("a draw");
                    let open = if second {
                        unrelated(2 * index + 1);
                        Some(encoder)
                    } else {
                        encoder.end_encoding();
                        None
                    };
                    // SAFETY: the stand-in is the test's, undefined before the first frame and in
                    // the present layout before the second, and nothing reads it; no command
                    // buffer that uses it was committed since it was last presented.
                    unsafe { drawable.drawable_acquired() }
                        .unwrap_or_else(|error| panic!("{name}: an acquire: {error}"));
                    match open {
                        Some(encoder) => encoder.end_encoding(),
                        None => unrelated(2 * index),
                    }
                    // SAFETY: `ready` is a binary semaphore of the device, unsignalled with no
                    // signal or wait pending, and lives past the command buffer.
                    unsafe { command_buffer.present_drawable(&drawable, ready) }
                        .unwrap_or_else(|error| panic!("{name}: a present: {error}"));
                    command_buffer.commit().expect("a commit");
                    (command_buffer.wait_until_scheduled()).expect("a wait outside a handler");
                    assert_ne!(
                        command_buffer.status(),
                        CommandBufferStatus::Error,
                        "{name}: the presenting command buffer is scheduled"
                    );
                    show(&device, stand_in.image, ready, &out).expect("the stand-in present");
                    finished(name, &command_buffer);
                    assert_eq!(command_buffer.error(), None, "{name}");
                    assert_eq!(
                        texels(&out),
                        shown(second),
                        "{name}: usage {usage:?}, the second frame {second}: the presented texels"
                    );
                }
                drop(drawable);
                // SAFETY: every submission that used the image has completed, and nothing uses it
                // again.
                unsafe { stand_in.destroy(&device) };
            }
            // SAFETY: every submission that signalled or waited on it has completed.
            unsafe { device.raw().device.destroy_semaphore(ready, None) };
            println!("{name}: two frames recorded before their acquires, into each drawable");
        });
    }

    /// A command buffer that presents ends its scheduling before its submission's calls, not as
    /// they return, when the GPU may have run it already: with the driver's `vkQueueSubmit2` made
    /// to return [`LATE`] after it took the work (`Stands::late_submits`), its kernel end is that
    /// long before a wait for its scheduling returns, and no later than its GPU start and end, the
    /// order an Apple M3 Max reports for each command buffer that presents (probe
    /// `command_buffer_time_order.m` in the conformance crate).
    #[test]
    fn every_device_ends_a_presenting_command_buffers_scheduling_before_the_gpu_ran_it() {
        /// The calls' late return: past any fill's own latency.
        const LATE: Duration = Duration::from_millis(100);
        each_device(Label::PresentKernelEnd, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let info = swapchain(USAGE);
            let stand_in = StandIn::new(&device, &info);
            let ready = semaphore(&device);
            let mut arena = Arena::new(&device);
            let out = arena.buffer();
            let queue = device.new_command_queue(4).expect("a queue");
            // SAFETY: the stand-in is made with `info` on the device, in the undefined layout,
            // and is destroyed as a swapchain may be, below.
            let drawable = unsafe {
                device.new_drawable_texture(
                    &descriptor(TextureUsage::RENDER_TARGET),
                    Some(4096),
                    stand_in.image,
                    &info,
                )
            }
            .unwrap_or_else(|error| panic!("{name}: a drawable's texture: {error}"));
            settled(&device);
            // SAFETY: the stand-in is the test's, in the undefined layout, and nothing reads it.
            unsafe { drawable.drawable_acquired() }.expect("an acquire");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let clear = ClearColor::new(0.2, 0.6, 0.0, 1.0);
            pass(&command_buffer, &drawable, Some(clear));
            // SAFETY: `ready` is a binary semaphore of the device, unsignalled with no signal or
            // wait pending, and lives past the command buffer.
            unsafe { command_buffer.present_drawable(&drawable, ready) }
                .unwrap_or_else(|error| panic!("{name}: a present: {error}"));
            let late = &device.core().stands.late_submits;
            late.store(LATE.as_millis() as u64, Ordering::Relaxed);
            command_buffer.commit().expect("a commit");
            command_buffer
                .wait_until_scheduled()
                .expect("a wait outside a handler");
            let scheduled = host_time();
            late.store(0, Ordering::Relaxed);
            show(&device, stand_in.image, ready, &out).expect("the stand-in present");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let kernel = (
                command_buffer.kernel_start_time(),
                command_buffer.kernel_end_time(),
            );
            let gpu = (
                command_buffer.gpu_start_time(),
                command_buffer.gpu_end_time(),
            );
            println!("{name}: a presenting command buffer: kernel {kernel:?}, GPU {gpu:?}, seen scheduled at {scheduled}");
            assert!(
                kernel.1 + LATE.as_nanos() as u64 <= scheduled,
                "{name}: scheduled at {}, before the calls that returned by {scheduled}",
                kernel.1
            );
            assert!(
                0 < kernel.0 && kernel.0 <= kernel.1 && kernel.1 <= gpu.0 && gpu.0 <= gpu.1,
                "{name}: kernel {kernel:?}, GPU {gpu:?}"
            );
            drop((command_buffer, drawable));
            // SAFETY: every submission that used the image or the semaphore has completed, and
            // nothing uses either again.
            unsafe {
                stand_in.destroy(&device);
                device.raw().device.destroy_semaphore(ready, None);
            }
        });
    }

    /// A drawable whose swapchain gives its images the input attachment usage, as a consumer's
    /// may, is viewed as an attachment with that usage only on a device without the attachment
    /// feedback loop, whose own inputs form reads it in place (`crate::render_pass`). On a device
    /// with the loop its attachment view takes the image's usage less the input attachment usage
    /// (`VkImageViewUsageCreateInfo`): no read goes through an input attachment there, and a
    /// driver may take an attachment view of that usage in the general layout, under
    /// `dynamicRenderingLocalRead`, as one a read may reach through an input attachment, and
    /// decompress its image as each rendering begins. A drawable over images without the usage
    /// takes it on neither. One frame into each drawable clears it, and its present shows the
    /// clear.
    #[test]
    fn every_device_views_a_drawable_as_an_input_attachment_only_without_the_loop() {
        each_device(Label::PresentInputViews, |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 2)
                .expect("a grant");
            let looped = device.core().capabilities.feedback_loop;
            let ready = semaphore(&device);
            let mut arena = Arena::new(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let clear = ClearColor::new(0.2, 0.6, 0.0, 1.0);
            // `BGRA8Unorm`'s bytes: blue, green, red, alpha.
            let cleared = [0u8, 153, 51, 255].repeat(32);
            let input = vk::ImageUsageFlags::INPUT_ATTACHMENT;
            for (usage, index, viewed) in [(USAGE | input, 4096, !looped), (USAGE, 4097, false)] {
                let info = swapchain(usage);
                let stand_in = StandIn::new(&device, &info);
                // SAFETY: the stand-in is made with `info` on the device, in the undefined
                // layout, and is destroyed as a swapchain may be, below.
                let drawable = unsafe {
                    device.new_drawable_texture(
                        &descriptor(TextureUsage::RENDER_TARGET),
                        Some(index),
                        stand_in.image,
                        &info,
                    )
                }
                .unwrap_or_else(|error| panic!("{name}: a drawable's texture: {error}"));
                let attachment = (drawable.attachment(0, 0, None, 1))
                    .unwrap_or_else(|error| panic!("{name}: the drawable's attachment: {error}"));
                assert_eq!(
                    attachment.input(),
                    viewed,
                    "{name}: over images of usage {:#x}, the attachment view's input usage",
                    usage.as_raw()
                );
                drop(attachment);
                let out = arena.buffer();
                let presenting = Presenting {
                    name,
                    device: &device,
                    drawable: &drawable,
                    image: stand_in.image,
                    ready,
                    out: &out,
                };
                // SAFETY: the stand-in is the test's, in the undefined layout, and nothing reads
                // it.
                unsafe { drawable.drawable_acquired() }
                    .unwrap_or_else(|error| panic!("{name}: an acquire: {error}"));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                presenting.frame(command_buffer, Some(clear), Presenter::Thread);
                assert_eq!(
                    texels(&out),
                    cleared,
                    "{name}: over images of usage {:#x}, the presented texels",
                    usage.as_raw()
                );
                println!(
                    "{name}: a drawable over images of usage {:#x}: its attachment view's \
                     input usage {viewed}, the feedback loop {looped}; its frame presented the \
                     clear",
                    usage.as_raw()
                );
                // The swapchain's end, as the guide orders it: the frame's command buffer has
                // completed, the texture is dropped, and the image goes while its views may live
                // on.
                drop(drawable);
                // SAFETY: every submission that used the image has completed, and nothing uses it
                // again.
                unsafe { stand_in.destroy(&device) };
            }
            // SAFETY: every submission that signalled or waited on it has completed.
            unsafe { device.raw().device.destroy_semaphore(ready, None) };
        });
    }

    /// The presenting queue is the runtime's own, under the lock of the runtime's submissions, on
    /// every device. Inside `Device::with_present_queue`, a stand-in present, a batch that waits
    /// on the semaphore of a presenting command buffer already scheduled, is submitted, and its
    /// fence, waited for inside the call, signals: a wait the call's contract allows ends while a
    /// submission of the runtime waits for the lock. A command buffer committed from another
    /// thread inside the call is held there: its submission asks for the lock, and 20 ms later
    /// the runtime has made no `vkQueueSubmit2` call since the commit. Once the call returns, the
    /// command buffer is submitted, its wait for the lock counted at least as long as the call
    /// held it after the ask, and completes within the tests' patience, its fill written.
    #[test]
    fn every_device_holds_its_submissions_behind_a_present_and_runs_them_after_it() {
        each_device(Label::PresentHoldsSubmissions, |name, _, device| {
            let counters = device.counters();
            let info = swapchain(USAGE);
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let queue = device.new_command_queue(4).expect("a queue");
            let stand_in = StandIn::new(&device, &info);
            let ready = semaphore(&device);
            // A colour render target, at an index of its own.
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            // SAFETY: the stand-in is made with `info` on the device, in the undefined layout,
            // and is destroyed as a swapchain may be, below.
            let drawable = unsafe {
                device.new_drawable_texture(
                    &descriptor(TextureUsage::RENDER_TARGET),
                    Some(4096),
                    stand_in.image,
                    &info,
                )
            }
            .unwrap_or_else(|error| panic!("{name}: a drawable's texture: {error}"));
            // SAFETY: the stand-in is the test's, in the undefined layout, and nothing reads it.
            unsafe { drawable.drawable_acquired() }.expect("an acquire");
            let presenting = queue.command_buffer().expect("a command buffer");
            pass(
                &presenting,
                &drawable,
                Some(ClearColor::new(0.2, 0.6, 0.0, 1.0)),
            );
            // SAFETY: `ready` is a binary semaphore of the device, unsignalled with no signal or
            // wait pending, and lives past the command buffer.
            unsafe { presenting.present_drawable(&drawable, ready) }
                .unwrap_or_else(|error| panic!("{name}: a present: {error}"));
            presenting.commit().expect("a commit");
            presenting
                .wait_until_scheduled()
                .expect("a wait outside a handler");
            assert_ne!(
                presenting.status(),
                CommandBufferStatus::Error,
                "{name}: the presenting command buffer is scheduled"
            );
            settled(&device);
            let held = queue.command_buffer().expect("a command buffer");
            fill(&held, &buffer, 7);
            let raw = device.raw();
            // SAFETY: the device is live; the fence is destroyed below, once waited for.
            let fence = unsafe {
                raw.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .expect("a fence");
            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(ready)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let shown = [vk::SubmitInfo2::default().wait_semaphore_infos(&waits)];
            let asking = || (device.core().work.asking).load(Ordering::SeqCst);
            let (before, asked, during, released) = device.with_present_queue(|presents| {
                // SAFETY: the queue is held for the call; the batch waits on a signal already
                // submitted, as the presenting command buffer is scheduled; the fence is
                // unsignalled with nothing pending.
                unsafe { raw.device.queue_submit2(presents, &shown, fence) }
                    .expect("the stand-in present");
                (device.core().work.asking).store(false, Ordering::SeqCst);
                let before = counters.metrics();
                let committing = {
                    let held = held.clone();
                    thread::spawn(move || held.commit())
                };
                within("the commit from another thread to return", || {
                    committing.is_finished()
                });
                (committing.join())
                    .expect("the committing thread")
                    .expect("a commit");
                within(
                    "the held command buffer's submission to ask for the lock",
                    asking,
                );
                let asked = host_time();
                thread::sleep(Duration::from_millis(20));
                // SAFETY: the fence was submitted.
                unsafe {
                    raw.device
                        .wait_for_fences(&[fence], true, PATIENCE.as_nanos() as u64)
                }
                .expect("the stand-in present's fence signals inside the call");
                let during = counters.metrics();
                (before, asked, during, host_time())
            });
            assert_eq!(
                during.submissions, before.submissions,
                "{name}: no vkQueueSubmit2 call of the runtime's while a present holds the queue"
            );
            finished(name, &held);
            assert_eq!(held.error(), None, "{name}");
            assert_eq!(word(&buffer), 7, "{name}: the held command buffer's fill");
            let after = counters.metrics();
            assert!(
                after.submissions > during.submissions,
                "{name}: the held command buffer is submitted once the present lets the queue go"
            );
            assert!(
                after.queue_lock_wait_max_nanos >= released - asked,
                "{name}: {} counted, the present held the queue {} past the submission's ask",
                after.queue_lock_wait_max_nanos,
                released - asked
            );
            finished(name, &presenting);
            assert_eq!(presenting.error(), None, "{name}");
            // The swapchain's end, as the guide orders it.
            drop((drawable, presenting, held));
            // SAFETY: every submission that used the image, the stand-in present's included, has
            // completed, and nothing uses it again; the fence was waited for.
            unsafe {
                stand_in.destroy(&device);
                raw.device.destroy_fence(fence, None);
                raw.device.destroy_semaphore(ready, None);
            }
            println!(
                "{name}: a submission held {} ns behind a present, then run",
                released - asked
            );
        });
    }

    /// A surface with no window system (`VK_EXT_headless_surface`), with the instance's surface
    /// calls and the device's swapchain calls.
    struct Headless {
        surface: vk::SurfaceKHR,
        surfaces: ash::khr::surface::Instance,
        swapchains: ash::khr::swapchain::Device,
    }

    /// A swapchain of a [`Headless`] surface, its create info, the pixel format its texture
    /// takes, and its images.
    struct Swapchain {
        swapchain: vk::SwapchainKHR,
        info: vk::SwapchainCreateInfoKHR<'static>,
        pixel_format: PixelFormat,
        images: Vec<vk::Image>,
    }

    impl Headless {
        /// Where `instance` enabled `VK_EXT_headless_surface` and the device's queue family
        /// presents to such a surface, one; else none.
        fn new(instance: &Instance, device: &Device) -> Option<Headless> {
            let enabled = (instance.extensions().iter())
                .any(|name| name.as_c_str() == ash::ext::headless_surface::NAME);
            if !enabled {
                return None;
            }
            let (entry, raw_instance) = instance.raw();
            let raw = device.raw();
            let headless = ash::ext::headless_surface::Instance::new(entry, raw_instance);
            let surfaces = ash::khr::surface::Instance::new(entry, raw_instance);
            let info = vk::HeadlessSurfaceCreateInfoEXT::default();
            // SAFETY: the instance enabled the extension; the surface is destroyed by `destroy`,
            // or below, before the instance goes.
            let surface = unsafe { headless.create_headless_surface(&info, None) }
                .expect("a headless surface");
            // SAFETY: the physical device, its queue family and the surface are live.
            let presents = unsafe {
                surfaces.get_physical_device_surface_support(
                    raw.physical_device,
                    raw.queue_family_index,
                    surface,
                )
            };
            if presents != Ok(true) {
                // SAFETY: nothing made from the surface.
                unsafe { surfaces.destroy_surface(surface, None) };
                return None;
            }
            let swapchains = ash::khr::swapchain::Device::new(raw_instance, raw.device);
            Some(Headless {
                surface,
                surfaces,
                swapchains,
            })
        }

        /// A FIFO swapchain of the surface's least image count, of `usage`, of `B8G8R8A8_UNORM`
        /// images where the surface offers them, else `R8G8B8A8_UNORM`, of the stand-in's extent
        /// within the surface's bounds.
        fn swapchain(&self, device: &Device, usage: vk::ImageUsageFlags) -> Swapchain {
            let physical = device.raw().physical_device;
            // SAFETY: the physical device and the surface are live.
            let (caps, formats, modes) = unsafe {
                let surfaces = &self.surfaces;
                (
                    surfaces.get_physical_device_surface_capabilities(physical, self.surface),
                    surfaces.get_physical_device_surface_formats(physical, self.surface),
                    surfaces.get_physical_device_surface_present_modes(physical, self.surface),
                )
            };
            let (caps, formats, modes) = (
                caps.expect("the surface's capabilities"),
                formats.expect("the surface's formats"),
                modes.expect("the surface's present modes"),
            );
            assert!(
                modes.contains(&vk::PresentModeKHR::FIFO),
                "FIFO is every surface's"
            );
            assert!(
                caps.supported_usage_flags.contains(usage),
                "the surface's images take usage {:#x}: {:#x}",
                usage.as_raw(),
                caps.supported_usage_flags.as_raw()
            );
            let (format, pixel_format) = [
                (vk::Format::B8G8R8A8_UNORM, PixelFormat::BGRA8Unorm),
                (vk::Format::R8G8B8A8_UNORM, PixelFormat::RGBA8Unorm),
            ]
            .into_iter()
            .find_map(|(format, pixel_format)| {
                let offered = formats.iter().find(|offered| offered.format == format);
                offered.map(|offered| (*offered, pixel_format))
            })
            .expect("an 8-bit UNORM format of the surface's");
            let extent = match caps.current_extent.width {
                u32::MAX => vk::Extent2D {
                    width: EXTENT[0]
                        .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: (EXTENT[1])
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                },
                _ => caps.current_extent,
            };
            let alpha = caps.supported_composite_alpha;
            let alpha = match alpha.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) {
                true => vk::CompositeAlphaFlagsKHR::OPAQUE,
                false => vk::CompositeAlphaFlagsKHR::from_raw(
                    alpha.as_raw() & alpha.as_raw().wrapping_neg(),
                ),
            };
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(caps.min_image_count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(usage)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(vk::PresentModeKHR::FIFO)
                .clipped(true);
            // SAFETY: a valid create info on the live device, of a surface no other swapchain
            // has; destroyed before the surface.
            let swapchain = unsafe { self.swapchains.create_swapchain(&info, None) }
                .expect("a swapchain of the headless surface");
            // SAFETY: the swapchain is live.
            let images = unsafe { self.swapchains.get_swapchain_images(swapchain) }
                .expect("the swapchain's images");
            Swapchain {
                swapchain,
                info,
                pixel_format,
                images,
            }
        }
    }

    impl Drop for Headless {
        /// The surface goes, once its swapchains have.
        fn drop(&mut self) {
            // SAFETY: every swapchain of the surface is destroyed: each is an [`InUse`]'s, which
            // borrows the surface, so it is dropped first, and destroys it.
            unsafe { self.surfaces.destroy_surface(self.surface, None) };
        }
    }

    /// A swapchain of a [`Headless`] surface in use: the drawables over its images, a semaphore
    /// for each, and the fence its acquires signal. Dropped, on a panic too, as the guide orders a
    /// swapchain's end: the presenting queue waited idle (the command buffers that used its
    /// images, and the presents, complete), the drawables dropped, then the swapchain, the
    /// semaphores and the fence destroyed, so a failing test leaves no object for the layer to
    /// report at the device's end.
    struct InUse<'a> {
        device: &'a Device,
        headless: &'a Headless,
        chain: Swapchain,
        drawables: Vec<Texture>,
        readies: Vec<vk::Semaphore>,
        fence: vk::Fence,
    }

    impl Drop for InUse<'_> {
        fn drop(&mut self) {
            let raw = self.device.raw();
            // SAFETY: the queue is held for the call.
            let idle = (self.device)
                .with_present_queue(|queue| unsafe { raw.device.queue_wait_idle(queue) });
            if idle.is_err() {
                // A lost device: its objects stay for the device's end.
                return;
            }
            self.drawables.clear();
            // SAFETY: every use of the swapchain's images, of the semaphores and of the fence has
            // completed (the queue is idle, and each acquire's fence was waited for before its
            // frame went on), and nothing uses them again.
            unsafe {
                (self.headless.swapchains).destroy_swapchain(self.chain.swapchain, None);
                for &ready in &self.readies {
                    raw.device.destroy_semaphore(ready, None);
                }
                raw.device.destroy_fence(self.fence, None);
            }
        }
    }

    /// The consumer's present of `swapchain`'s image `index`, waiting on `ready`, on the
    /// presenting queue: whether the swapchain is suboptimal, or the error.
    fn present(
        device: &Device,
        swapchains: &ash::khr::swapchain::Device,
        swapchain: vk::SwapchainKHR,
        index: u32,
        ready: vk::Semaphore,
    ) -> VkResult<bool> {
        let waits = [ready];
        let swapchain = [swapchain];
        let indices = [index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchain)
            .image_indices(&indices);
        // SAFETY: the queue is held for the call; the image is acquired, and the command buffer
        // that presents it is scheduled, so the wait is on a submitted signal.
        device.with_present_queue(|queue| unsafe { swapchains.queue_present(queue, &info) })
    }

    /// Where the instance offers a headless surface and the device presents to it, a real
    /// swapchain on it, for a render-target drawable and then a shader-read one at indices: twice
    /// as many frames as the swapchain has images, each of which acquires an image with a fence,
    /// acquires its drawable, renders into it (a clear the first time the image is acquired, a load
    /// after), copies its first texels out, presents the drawable, and presents the image with
    /// `vkQueuePresentKHR` waiting on the command buffer's semaphore, two of every three from the
    /// test's thread once `wait_until_scheduled` returns, beside a scheduled handler that sleeps,
    /// and every third from the command buffer's own scheduled handler. Each frame's texels are
    /// its image's first clear: a load reads what the image's last present showed, as presentation
    /// leaves an image's contents as they were. The driver picks which image each acquire returns,
    /// in an order the spec leaves to it, and may never return some of them, so no image is owed a
    /// second acquire; more frames than images acquire some image twice whatever the order, and
    /// the test holds that one was, so the load is tested on every device. The layer checks each
    /// present's wait (on a submitted signal) and its image's layout. Then the swapchain goes as
    /// the guide says ([`InUse`]), and a second swapchain is made on the surface. Elsewhere it says
    /// so, and the stand-in tests stand for it.
    #[test]
    fn every_device_presents_a_headless_swapchain() {
        let instance = crate::tests::validation::instance(&[ash::ext::headless_surface::NAME]);
        on_each_device(
            Label::PresentHeadless,
            &instance,
            |name, instance, device| {
                let Some(headless) = Headless::new(instance, &device) else {
                    println!(
                        "M2V-SURFACE {name}: none (stand-in image; the driver offers no headless \
                     surface)"
                    );
                    return;
                };
                println!("M2V-SURFACE {name}: VK_EXT_headless_surface");
                let counters = device.counters();
                let queue = device.new_command_queue(4).expect("a queue");
                let mut arena = Arena::new(&device);
                let raw = device.raw();
                let read_render = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
                let colour = vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST;
                // Each clear with its texel's codes: red, green, blue, alpha.
                let clears = [
                    (ClearColor::new(0.2, 0.6, 0.0, 1.0), [51u8, 153, 0, 255]),
                    (ClearColor::new(1.0, 0.0, 0.4, 1.0), [255, 0, 102, 255]),
                ];
                // Each drawable at an index of its own, a colour render target's among them.
                for (usage, image_usage, first, kind) in [
                    (TextureUsage::RENDER_TARGET, colour, 4096, "render-target"),
                    (
                        read_render,
                        colour | vk::ImageUsageFlags::SAMPLED,
                        8192,
                        "shader-read",
                    ),
                ] {
                    let chain = headless.swapchain(&device, image_usage);
                    // SAFETY: a valid create info on the live device; destroyed by the `InUse`.
                    let fence = unsafe {
                        raw.device
                            .create_fence(&vk::FenceCreateInfo::default(), None)
                    }
                    .expect("a fence");
                    let mut in_use = InUse {
                        device: &device,
                        headless: &headless,
                        chain,
                        drawables: Vec::new(),
                        readies: Vec::new(),
                        fence,
                    };
                    let count = in_use.chain.images.len() as u32;
                    device
                        .grant_indices(IndexClass::Texture, first, count)
                        .expect("a grant");
                    let textures = counters.gauges().textures;
                    let info = &in_use.chain.info;
                    let mut d = descriptor(usage);
                    d.pixel_format = in_use.chain.pixel_format;
                    d.width = info.image_extent.width;
                    d.height = info.image_extent.height;
                    let drawables: Vec<Texture> = (in_use.chain.images.iter().zip(0..))
                        .map(|(&image, at)| {
                            let index = Some(first + at);
                            // SAFETY: the image is one of the swapchain's, made with `info` on the
                            // device, not acquired; the swapchain goes as the guide says
                            // ([`InUse`]).
                            unsafe { device.new_drawable_texture(&d, index, image, info) }
                                .unwrap_or_else(|error| {
                                    panic!("{name}: a drawable's texture: {error}")
                                })
                        })
                        .collect();
                    in_use.drawables = drawables;
                    in_use.readies = (0..count).map(|_| semaphore(&device)).collect();
                    // The texels copied out of each frame's image: its first ones, at most the
                    // stand-in's extent, which fits an arena's buffer.
                    let (w, h) = (d.width.min(EXTENT[0]), d.height.min(EXTENT[1]));
                    let texel = |[r, g, b, a]: [u8; 4]| match d.pixel_format {
                        PixelFormat::BGRA8Unorm => [b, g, r, a],
                        _ => [r, g, b, a],
                    };
                    // More frames than images, so some image is acquired twice whichever images the
                    // driver's acquires return.
                    let frames = 2 * count;
                    let mut acquires = vec![0u32; in_use.drawables.len()];
                    for frame in 0..frames {
                        // SAFETY: the swapchain and the fence are live, the fence unsignalled; the
                        // wait has a bound.
                        let index = unsafe {
                            let acquired = headless.swapchains.acquire_next_image(
                                in_use.chain.swapchain,
                                PATIENCE.as_nanos() as u64,
                                vk::Semaphore::null(),
                                in_use.fence,
                            );
                            let (index, _) = acquired.expect("an acquire");
                            let waited =
                                (raw.device).wait_for_fences(&[in_use.fence], true, u64::MAX);
                            waited.expect("the acquire's fence");
                            (raw.device.reset_fences(&[in_use.fence])).expect("a reset");
                            index
                        };
                        let at = index as usize;
                        let (drawable, ready) = (&in_use.drawables[at], in_use.readies[at]);
                        // SAFETY: the image is acquired, and its fence waited for.
                        unsafe { drawable.drawable_acquired() }
                            .unwrap_or_else(|error| panic!("{name}: an acquire: {error}"));
                        // The image's first acquire clears it; a later one loads what its last
                        // present showed.
                        let (clear, codes) = clears[at % 2];
                        let loaded = acquires[at] > 0;
                        acquires[at] += 1;
                        let from = match frame % 3 {
                            1 => Presenter::Handler,
                            _ => Presenter::Thread,
                        };
                        let out = arena.buffer();
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        pass(&command_buffer, drawable, (!loaded).then_some(clear));
                        let mut blit =
                            (command_buffer.blit_command_encoder()).expect("a blit encoder");
                        let place = TexturePlace {
                            slice: 0,
                            level: 0,
                            origin: [0, 0, 0],
                        };
                        let layout = BufferLayout {
                            offset: 0,
                            bytes_per_row: u64::from(w) * 4,
                            bytes_per_image: 0,
                        };
                        (blit.copy_from_texture_to_buffer(
                            drawable,
                            place,
                            [w, h, 1],
                            &out,
                            layout,
                        ))
                        .unwrap_or_else(|error| {
                            panic!("{name}: a copy out of the drawable: {error}")
                        });
                        blit.end_encoding();
                        type Presented = Arc<Mutex<Option<(CommandBufferStatus, VkResult<bool>)>>>;
                        let presented: Presented = Arc::new(Mutex::new(None));
                        let handler = {
                            let presented = Arc::clone(&presented);
                            let device = device.clone();
                            let swapchains = headless.swapchains.clone();
                            let swapchain = in_use.chain.swapchain;
                            move |command_buffer: &CommandBuffer| {
                                let result = match from {
                                    Presenter::Thread => {
                                        thread::sleep(Duration::from_millis(100));
                                        Ok(false)
                                    }
                                    Presenter::Handler => {
                                        present(&device, &swapchains, swapchain, index, ready)
                                    }
                                };
                                let mut presented =
                                    presented.lock().unwrap_or_else(PoisonError::into_inner);
                                *presented = Some((command_buffer.status(), result));
                            }
                        };
                        command_buffer
                            .add_scheduled_handler(handler)
                            .expect("a scheduled handler");
                        // SAFETY: the image's semaphore is unsignalled with no signal or wait
                        // pending: its last present waited on it before the image was acquired again.
                        unsafe { command_buffer.present_drawable(drawable, ready) }
                            .unwrap_or_else(|error| panic!("{name}: a present: {error}"));
                        command_buffer.commit().expect("a commit");
                        if let Presenter::Thread = from {
                            command_buffer
                                .wait_until_scheduled()
                                .expect("a wait outside a handler");
                            assert_ne!(
                                command_buffer.status(),
                                CommandBufferStatus::Error,
                                "{name}: the presenting command buffer is scheduled"
                            );
                            let shown = present(
                                &device,
                                &headless.swapchains,
                                in_use.chain.swapchain,
                                index,
                                ready,
                            );
                            assert!(
                                shown.is_ok(),
                                "{name}: a present from the thread: {shown:?}"
                            );
                        }
                        finished(name, &command_buffer);
                        assert_eq!(command_buffer.error(), None, "{name}");
                        let presented = presented
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .take();
                        assert!(
                            matches!(presented, Some((CommandBufferStatus::Scheduled, Ok(_)))),
                            "{name} {from:?}: the scheduled handler ran, the command buffer \
                         scheduled: {presented:?}"
                        );
                        let what = match loaded {
                            true => "loaded as its last present showed it",
                            false => "cleared",
                        };
                        assert_eq!(
                            bytes(&out, (w * h * 4) as usize),
                            texel(codes).repeat((w * h) as usize),
                            "{name} {kind} frame {frame}: image {index}'s texels, {what}"
                        );
                    }
                    assert!(
                        acquires.iter().any(|&times| times > 1),
                        "{name} {kind}: an image acquired twice in {frames} frames: {acquires:?}"
                    );
                    // The swapchain's end ([`InUse`]): the presents complete, then the drawables,
                    // the swapchain, its semaphores and the fence go; the views may outlive it.
                    // SAFETY: the queue is held for the call; the runtime's work on it is complete.
                    device
                        .with_present_queue(|queue| unsafe { raw.device.queue_wait_idle(queue) })
                        .expect("the presents complete");
                    drop(in_use);
                    within("the drawables' views to go", || {
                        counters.gauges().textures == textures
                    });
                    let loads = frames - acquires.iter().filter(|&&times| times > 0).count() as u32;
                    println!(
                        "{name}: {frames} frames presented through a headless swapchain of {count} \
                     images, {kind}: acquires per image {acquires:?}, {loads} loads"
                    );
                }
            },
        );
    }

    /// One command buffer clears two drawables and presents both, each signalling a semaphore of
    /// its own, which each stand-in present waits on: each reads its own drawable's texels. A
    /// second drawable's present with the first's semaphore, and the first drawable's again, are
    /// refused.
    #[test]
    fn every_device_presents_two_drawables_from_one_command_buffer() {
        each_device(Label::PresentTwo, |name, _, device| {
            let counters = device.counters();
            let info = swapchain(USAGE);
            let mut arena = Arena::new(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let clears = [
                ClearColor::new(0.2, 0.6, 0.0, 1.0),
                ClearColor::new(1.0, 0.0, 0.4, 1.0),
            ];
            // `BGRA8Unorm`'s bytes: blue, green, red, alpha.
            let expected = [
                [0u8, 153, 51, 255].repeat(32),
                [102u8, 0, 255, 255].repeat(32),
            ];
            let stand_ins = [StandIn::new(&device, &info), StandIn::new(&device, &info)];
            let readies = [semaphore(&device), semaphore(&device)];
            let outs = [arena.buffer(), arena.buffer()];
            // Each a colour render target, at an index of its own.
            (device.grant_indices(IndexClass::Texture, 4096, 2)).expect("a grant");
            let next = std::cell::Cell::new(4096);
            let drawables = stand_ins.each_ref().map(|stand_in| {
                let index = next.replace(next.get() + 1);
                // SAFETY: the stand-in is made with `info` on the device, in the undefined
                // layout, and is destroyed as a swapchain may be, below.
                unsafe {
                    device.new_drawable_texture(
                        &descriptor(TextureUsage::RENDER_TARGET),
                        Some(index),
                        stand_in.image,
                        &info,
                    )
                }
                .unwrap_or_else(|error| panic!("{name}: a drawable's texture: {error}"))
            });
            let command_buffer = queue.command_buffer().expect("a command buffer");
            for (drawable, clear) in drawables.iter().zip(clears) {
                // SAFETY: the stand-in is the test's, in the undefined layout, and nothing reads
                // it.
                unsafe { drawable.drawable_acquired() }.expect("an acquire");
                pass(&command_buffer, drawable, Some(clear));
            }
            // SAFETY: each semaphore is a binary semaphore of the device, unsignalled with no
            // signal or wait pending, and lives past the command buffer; the refused presents
            // signal nothing.
            unsafe {
                command_buffer
                    .present_drawable(&drawables[0], readies[0])
                    .expect("a present");
                assert_eq!(
                    refusal(
                        name,
                        command_buffer.present_drawable(&drawables[0], readies[1])
                    ),
                    Refusal::DrawableNotAcquired,
                    "{name}: the same drawable twice"
                );
                assert_eq!(
                    refusal(
                        name,
                        command_buffer.present_drawable(&drawables[1], readies[0])
                    ),
                    Refusal::DrawableSemaphoreRepeated,
                    "{name}: another drawable with the same semaphore"
                );
                command_buffer
                    .present_drawable(&drawables[1], readies[1])
                    .expect("a second drawable's present");
            }
            command_buffer.commit().expect("a commit");
            command_buffer
                .wait_until_scheduled()
                .expect("a wait outside a handler");
            assert_ne!(
                command_buffer.status(),
                CommandBufferStatus::Error,
                "{name}: the presenting command buffer is scheduled"
            );
            let each = stand_ins.iter().zip(readies).zip(&outs).enumerate();
            for (at, ((stand_in, ready), out)) in each {
                let shown = show(&device, stand_in.image, ready, out);
                assert_eq!(shown, Ok(()), "{name}: drawable {at}'s stand-in present");
            }
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            for (at, (out, expected)) in outs.iter().zip(&expected).enumerate() {
                assert_eq!(&texels(out), expected, "{name}: drawable {at}'s texels");
            }
            // The swapchain's end, as the guide orders it.
            drop((drawables, command_buffer));
            for stand_in in stand_ins {
                // SAFETY: every submission that used the image has completed, and nothing uses
                // it again.
                unsafe { stand_in.destroy(&device) };
            }
            within("the drawables' views to go", || {
                counters.gauges().textures == 0
            });
            for ready in readies {
                // SAFETY: every submission that signalled or waited on it has completed.
                unsafe { device.raw().device.destroy_semaphore(ready, None) };
            }
            println!("{name}: two drawables presented from one command buffer");
        });
    }

    /// With a blit, a compute or a render encoder open, a command buffer presents drawables, as
    /// Metal's does (an Apple M3 Max, macOS 27.0.1, job 111699: `presentDrawable:`, its `atTime:`
    /// and its `afterMinimumDuration:` with each kind open returned and the command buffer
    /// completed with no error, plain and under Metal's debug layer). What is encoded after the
    /// present is presented too: the render encoder's pass is the second drawable's. A drawable
    /// again and a semaphore again are refused there as they are between encoders; and a command
    /// buffer dropped uncommitted after such a present leaves the drawable acquired.
    #[test]
    fn every_device_presents_drawables_with_an_encoder_open() {
        each_device(Label::PresentEncoderOpen, |name, _, device| {
            let counters = device.counters();
            let info = swapchain(USAGE);
            let mut arena = Arena::new(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let clears = [
                ClearColor::new(0.2, 0.6, 0.0, 1.0),
                ClearColor::new(1.0, 0.0, 0.4, 1.0),
            ];
            // `BGRA8Unorm`'s bytes: blue, green, red, alpha.
            let expected = [
                [0u8, 153, 51, 255].repeat(32),
                [102u8, 0, 255, 255].repeat(32),
            ];
            let stand_ins = [StandIn::new(&device, &info), StandIn::new(&device, &info)];
            let readies = [semaphore(&device), semaphore(&device)];
            let outs = [arena.buffer(), arena.buffer()];
            (device.grant_indices(IndexClass::Texture, 4096, 2)).expect("a grant");
            let next = std::cell::Cell::new(4096);
            let drawables = stand_ins.each_ref().map(|stand_in| {
                let index = next.replace(next.get() + 1);
                // SAFETY: the stand-in is made with `info` on the device, in the undefined
                // layout, and is destroyed as a swapchain may be, below.
                unsafe {
                    device.new_drawable_texture(
                        &descriptor(TextureUsage::RENDER_TARGET),
                        Some(index),
                        stand_in.image,
                        &info,
                    )
                }
                .unwrap_or_else(|error| panic!("{name}: a drawable's texture: {error}"))
            });
            for kind in ["blit", "compute", "render"] {
                for drawable in &drawables {
                    // SAFETY: the stand-in is the test's, in the undefined or the present layout,
                    // and nothing reads it.
                    unsafe { drawable.drawable_acquired() }.expect("an acquire");
                }
                let present = |command_buffer: &CommandBuffer, at: usize, ready: usize| {
                    // SAFETY: each semaphore is a binary semaphore of the device, unsignalled with
                    // no signal or wait pending, and lives past the command buffer; a refused
                    // present and one dropped uncommitted signal nothing.
                    unsafe { command_buffer.present_drawable(&drawables[at], readies[ready]) }
                };
                let dropped = queue.command_buffer().expect("a command buffer");
                let blit = dropped.blit_command_encoder().expect("an encoder");
                (present(&dropped, 0, 0))
                    .unwrap_or_else(|error| panic!("{name}: {kind}: a present: {error}"));
                blit.end_encoding();
                drop(dropped);

                let command_buffer = queue.command_buffer().expect("a command buffer");
                let presents = || {
                    (present(&command_buffer, 0, 0))
                        .unwrap_or_else(|error| panic!("{name}: {kind}: a present: {error}"));
                    assert_eq!(
                        refusal(name, present(&command_buffer, 0, 1)),
                        Refusal::DrawableNotAcquired,
                        "{name}: {kind}: the same drawable twice"
                    );
                    assert_eq!(
                        refusal(name, present(&command_buffer, 1, 0)),
                        Refusal::DrawableSemaphoreRepeated,
                        "{name}: {kind}: another drawable with the same semaphore"
                    );
                    (present(&command_buffer, 1, 1))
                        .unwrap_or_else(|error| panic!("{name}: {kind}: a present: {error}"));
                };
                pass(&command_buffer, &drawables[0], Some(clears[0]));
                match kind {
                    "blit" => {
                        pass(&command_buffer, &drawables[1], Some(clears[1]));
                        let encoder = command_buffer.blit_command_encoder().expect("an encoder");
                        presents();
                        encoder.end_encoding();
                    }
                    "compute" => {
                        pass(&command_buffer, &drawables[1], Some(clears[1]));
                        let encoder = (command_buffer
                            .compute_command_encoder(crate::DispatchType::Serial))
                        .expect("an encoder");
                        presents();
                        encoder.end_encoding();
                    }
                    _ => {
                        let mut d = RenderPassDescriptor::default();
                        d.color_attachments[0].texture = Some(drawables[1].clone());
                        d.color_attachments[0].load_action = LoadAction::Clear;
                        d.color_attachments[0].clear_color = clears[1];
                        d.color_attachments[0].store_action = StoreAction::Store;
                        let encoder = command_buffer.render_command_encoder(&d).expect("a pass");
                        presents();
                        encoder.end_encoding();
                    }
                }
                command_buffer.commit().expect("a commit");
                (command_buffer.wait_until_scheduled()).expect("a wait outside a handler");
                assert_ne!(
                    command_buffer.status(),
                    CommandBufferStatus::Error,
                    "{name}: {kind}: the presenting command buffer is scheduled"
                );
                for (at, stand_in) in stand_ins.iter().enumerate() {
                    let shown = show(&device, stand_in.image, readies[at], &outs[at]);
                    assert_eq!(shown, Ok(()), "{name}: {kind}: drawable {at}'s present");
                }
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: {kind}");
                for (at, (out, expected)) in outs.iter().zip(&expected).enumerate() {
                    assert_eq!(&texels(out), expected, "{name}: {kind}: drawable {at}");
                }
            }
            // The swapchain's end, as the guide orders it.
            drop(drawables);
            for stand_in in stand_ins {
                // SAFETY: every submission that used the image has completed, and nothing uses
                // it again.
                unsafe { stand_in.destroy(&device) };
            }
            within("the drawables' views to go", || {
                counters.gauges().textures == 0
            });
            for ready in readies {
                // SAFETY: every submission that signalled or waited on it has completed.
                unsafe { device.raw().device.destroy_semaphore(ready, None) };
            }
            println!("{name}: drawables presented with each encoder open");
        });
    }

    /// A presenting command buffer whose submission's call fails for want of memory twice
    /// (`Stands::fail_submits`) is never scheduled: its scheduled handler runs as it retires, the
    /// status then `Error`, its kernel end time 0, and it ends `OutOfMemory`, the device alive.
    /// Its semaphore is never signalled, so the consumer presents nothing; the drawable's image,
    /// moved home by the upload of the commit, is destroyed with no present.
    #[test]
    fn every_device_never_schedules_a_presenting_command_buffer_out_of_memory() {
        each_device(Label::PresentOutOfMemory, |name, _, device| {
            let counters = device.counters();
            let info = swapchain(USAGE);
            let queue = device.new_command_queue(4).expect("a queue");
            let stand_in = StandIn::new(&device, &info);
            let ready = semaphore(&device);
            // A colour render target, at an index of its own.
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            // SAFETY: the stand-in is made with `info` on the device, in the undefined layout,
            // and is destroyed as a swapchain may be, below.
            let drawable = unsafe {
                device.new_drawable_texture(
                    &descriptor(TextureUsage::RENDER_TARGET),
                    Some(4096),
                    stand_in.image,
                    &info,
                )
            }
            .unwrap_or_else(|error| panic!("{name}: a drawable's texture: {error}"));
            // SAFETY: the stand-in is the test's, in the undefined layout, and nothing reads it.
            unsafe { drawable.drawable_acquired() }.expect("an acquire");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            pass(
                &command_buffer,
                &drawable,
                Some(ClearColor::new(1.0, 0.0, 0.0, 1.0)),
            );
            let seen = Arc::new(Mutex::new(None));
            let handler = {
                let seen = Arc::clone(&seen);
                move |command_buffer: &CommandBuffer| {
                    let status = command_buffer.status();
                    *seen.lock().unwrap_or_else(PoisonError::into_inner) = Some(status);
                }
            };
            (command_buffer.add_scheduled_handler(handler)).expect("a scheduled handler");
            // SAFETY: `ready` is a binary semaphore of the device, unsignalled with no signal or
            // wait pending, and lives past the command buffer.
            unsafe { command_buffer.present_drawable(&drawable, ready) }.expect("a present");
            let before = counters.metrics();
            device
                .core()
                .stands
                .fail_submits
                .store(2, std::sync::atomic::Ordering::Relaxed);
            command_buffer.commit().expect("a commit");
            command_buffer
                .wait_until_scheduled()
                .expect("a wait outside a handler");
            finished(name, &command_buffer);
            assert_eq!(
                command_buffer.error(),
                Some(crate::CommandBufferError::OutOfMemory),
                "{name}: out of memory"
            );
            assert_eq!(
                *seen.lock().unwrap_or_else(PoisonError::into_inner),
                Some(CommandBufferStatus::Error),
                "{name}: the scheduled handler ran as it retired, never scheduled"
            );
            assert_eq!(
                command_buffer.kernel_end_time(),
                0,
                "{name}: never scheduled"
            );
            let after = counters.metrics();
            assert_eq!(
                after.command_buffers_out_of_memory - before.command_buffers_out_of_memory,
                1,
                "{name}: counted"
            );
            assert_eq!(device.loss(), None, "{name}: the device lives");
            // The consumer makes its swapchain again: the texture goes, then the image.
            drop((drawable, command_buffer));
            // SAFETY: every submission that used the image has completed, and nothing uses it
            // again.
            unsafe { stand_in.destroy(&device) };
            within("the drawable's views to go", || {
                counters.gauges().textures == 0
            });
            // SAFETY: nothing signalled or waited on it.
            unsafe { device.raw().device.destroy_semaphore(ready, None) };
            println!(
                "{name}: a presenting command buffer out of memory, never scheduled: \
                 submit_retries +{}, command_buffers_out_of_memory +{}",
                after.submit_retries - before.submit_retries,
                after.command_buffers_out_of_memory - before.command_buffers_out_of_memory
            );
        });
    }

    /// A refusal of `made`, which is to be refused.
    fn refusal(name: &str, made: Result<impl Sized, Error>) -> Refusal {
        match made {
            Err(Error::Refused(refusal)) => refusal,
            Err(error) => panic!("{name}: another error than a refusal: {error}"),
            Ok(_) => panic!("{name}: made, where it was to be refused"),
        }
    }

    /// Another descriptor, format or usage than the swapchain's images is refused, and so is an
    /// acquire or a present out of turn or of a texture that is not a drawable's; a command buffer
    /// dropped uncommitted leaves its drawable acquired. The image is destroyed once a command
    /// buffer with commands committed after the acquire has completed and the textures are
    /// dropped, before their views go.
    #[test]
    fn every_device_refuses_what_a_drawable_is_not() {
        each_device(Label::PresentRefusals, |name, _, device| {
            let counters = device.counters();
            let info = swapchain(USAGE);
            let stand_in = StandIn::new(&device, &info);
            let render = TextureUsage::RENDER_TARGET;
            let made = |d: &TextureDescriptor, index, info: &vk::SwapchainCreateInfoKHR<'_>| {
                // SAFETY: the stand-in is made with `USAGE`'s info on the device, in the undefined
                // layout, and outlives every texture over it.
                unsafe { device.new_drawable_texture(d, index, stand_in.image, info) }
            };
            let mut levels = descriptor(render);
            levels.mipmap_level_count = 2;
            let mut wide = descriptor(render);
            wide.width = EXTENT[0] * 2;
            let mut array = descriptor(render);
            array.texture_type = TextureType::Type2DArray;
            for (what, d, info) in [
                ("two levels", levels, info),
                ("another extent", wide, info),
                ("a 2D array", array, info),
                ("two layers", descriptor(render), info.image_array_layers(2)),
            ] {
                assert_eq!(
                    refusal(name, made(&d, None, &info)),
                    Refusal::DrawableDescriptor,
                    "{name}: {what}"
                );
            }
            let mut rgba = descriptor(render);
            rgba.pixel_format = PixelFormat::RGBA8Unorm;
            assert_eq!(
                refusal(name, made(&rgba, None, &info)),
                Refusal::DrawableFormat {
                    pixel_format: PixelFormat::RGBA8Unorm,
                    held: vk::Format::R8G8B8A8_UNORM.as_raw(),
                    swapchain: vk::Format::B8G8R8A8_UNORM.as_raw(),
                },
                "{name}: another format"
            );
            let transfer = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
            let attachment = info.image_usage(USAGE & !transfer);
            assert_eq!(
                refusal(name, made(&descriptor(render), None, &attachment)),
                Refusal::DrawableUsage {
                    missing: transfer.as_raw()
                },
                "{name}: no transfer usage"
            );
            let unsampled = info.image_usage(USAGE & !vk::ImageUsageFlags::SAMPLED);
            let read_render = TextureUsage::SHADER_READ | render;
            device
                .grant_indices(IndexClass::Texture, 4096, 2)
                .expect("a grant");
            assert_eq!(
                refusal(name, made(&descriptor(read_render), Some(4096), &unsampled)),
                Refusal::DrawableUsage {
                    missing: vk::ImageUsageFlags::SAMPLED.as_raw()
                },
                "{name}: shader-read usage over unsampled images"
            );
            assert_eq!(
                refusal(name, made(&descriptor(read_render), None, &info)),
                Refusal::TextureIndex { index: None },
                "{name}: shader-read usage without an index"
            );

            assert_eq!(
                refusal(name, made(&descriptor(render), None, &info)),
                Refusal::TextureIndex { index: None },
                "{name}: a colour render target without an index"
            );
            let drawable = made(&descriptor(render), Some(4097), &info)
                .unwrap_or_else(|error| panic!("{name}: a drawable's texture: {error}"));
            let plain = device
                .new_texture_for_views(&descriptor(render))
                .expect("a texture");
            let queue = device.new_command_queue(4).expect("a queue");
            let presenting = queue.command_buffer().expect("a command buffer");
            let no_semaphore = vk::Semaphore::null();
            // SAFETY: each present is refused, or its command buffer is dropped uncommitted: no
            // semaphore is signalled.
            unsafe {
                assert_eq!(
                    refusal(name, plain.drawable_acquired()),
                    Refusal::NotDrawable,
                    "{name}: an acquire of a texture that is not a drawable's"
                );
                assert_eq!(
                    refusal(name, presenting.present_drawable(&plain, no_semaphore)),
                    Refusal::NotDrawable,
                    "{name}: a present of a texture that is not a drawable's"
                );
                assert_eq!(
                    refusal(name, presenting.present_drawable(&drawable, no_semaphore)),
                    Refusal::DrawableNotAcquired,
                    "{name}: a present before the acquire"
                );
                drawable.drawable_acquired().expect("an acquire");
                assert_eq!(
                    refusal(name, drawable.drawable_acquired()),
                    Refusal::DrawableAcquired,
                    "{name}: a second acquire"
                );
                presenting
                    .present_drawable(&drawable, no_semaphore)
                    .expect("a present");
                let second = queue.command_buffer().expect("a command buffer");
                assert_eq!(
                    refusal(name, second.present_drawable(&drawable, no_semaphore)),
                    Refusal::DrawableNotAcquired,
                    "{name}: a second present"
                );
                drop(presenting);
                second
                    .present_drawable(&drawable, no_semaphore)
                    .expect("a present once the first command buffer is dropped uncommitted");
            }
            // The swapchain's end, as the guide orders it for a drawable acquired and not
            // presented: a command buffer with commands committed after the acquire completes, its
            // submission or an earlier one carrying the move home; the textures are dropped; the
            // image goes while their views may live on.
            let flush = queue.command_buffer().expect("a command buffer");
            flush
                .record_for_test(&[], |_, _| {})
                .expect("a command buffer's commands");
            flush.commit().expect("a commit");
            finished(name, &flush);
            drop((drawable, plain, flush));
            // SAFETY: every submission that used the image has completed, and nothing uses it
            // again.
            unsafe { stand_in.destroy(&device) };
            within("the textures' views to go", || {
                counters.gauges().textures == 0
            });
        });
    }

    /// `commit` gives up the handles of the drawables the command buffer acquired and presents
    /// with its own, before another thread can complete it. The commit is held just after it let
    /// the work lock go (`Work::commit_let_go`) until the completed handler, which owns the
    /// program's last handles, has dropped them: it counts one handle, its own, and the device is
    /// torn down on the reaper, the commit's thread running no part of it.
    #[test]
    fn every_device_commits_a_present_with_no_handle_left_in_the_call() {
        use crate::device::lock;
        use std::sync::atomic::AtomicUsize;
        use std::sync::mpsc;
        let instance = crate::tests::validation::instance(&[]);
        on_each_device(Label::PresentLastHandles, &instance, |name, _, device| {
            device.grant_indices(IndexClass::Texture, 4096, 1).unwrap();
            let (acquired, ready) = (semaphore(&device), semaphore(&device));
            let queue = device.new_command_queue(1).expect("a queue");
            let harness = AsyncHarness {
                name,
                device: &device,
            };
            let (stand_in, drawable) = harness.drawable(4096);
            harness.sem(acquired, false);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            // SAFETY: `acquired` is signalled just above, `ready` is unsignalled, and both live
            // until the completed handler destroys them.
            unsafe {
                (command_buffer.acquire_drawable(&drawable, acquired)).expect("an acquire");
                pass(
                    &command_buffer,
                    &drawable,
                    Some(ClearColor::new(0.0, 0.0, 0.0, 1.0)),
                );
                (command_buffer.present_drawable(&drawable, ready)).expect("a present");
            }
            drop(queue);
            let core = Arc::downgrade(device.core());
            let (gone, last) = mpsc::channel::<()>();
            let last = Mutex::new(last);
            *lock(&device.core().work.commit_let_go) = Some(Arc::new(move || {
                // What the commit does next: the submit thread takes the command buffer.
                if let Some(core) = core.upgrade() {
                    core.work.wake();
                }
                let _ = lock(&last).recv_timeout(PATIENCE);
            }));
            let handles = Arc::new(AtomicUsize::new(0));
            let seen = Arc::clone(&handles);
            command_buffer
                .add_completed_handler(move |_| {
                    drop(drawable);
                    seen.store(device.handles(), Ordering::SeqCst);
                    // SAFETY: the one submission that used the image and the semaphores has
                    // completed, and nothing uses them again.
                    unsafe {
                        stand_in.destroy(&device);
                        for semaphore in [acquired, ready] {
                            device.raw().device.destroy_semaphore(semaphore, None);
                        }
                    }
                    drop(device);
                    let _ = gone.send(());
                })
                .expect("a completed handler");
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(
                handles.load(Ordering::SeqCst),
                1,
                "{name}: the handler held the last handle"
            );
            assert!(
                instance.wait_until_devices_torn_down(PATIENCE),
                "{name}: torn down on the reaper"
            );
        });
    }

    /// Shared helpers for GPU binary-semaphore acquire tests (`CommandBuffer::acquire_drawable`).
    struct AsyncHarness<'a> {
        name: &'a str,
        device: &'a Device,
    }

    impl AsyncHarness<'_> {
        fn drawable(&self, index: u32) -> (StandIn, Texture) {
            let (info, desc) = (swapchain(USAGE), descriptor(TextureUsage::RENDER_TARGET));
            let s = StandIn::new(self.device, &info);
            // SAFETY: `s` matches `info` in the undefined layout; destroyed after completion.
            let t = unsafe {
                self.device
                    .new_drawable_texture(&desc, Some(index), s.image, &info)
            }
            .expect("drawable");
            (s, t)
        }

        /// Signals (`wait == false`) or waits on (`wait == true`, then idles the queue) `sem` on
        /// the presenting queue to stand in for `vkAcquireNextImageKHR` or check signal state.
        fn sem(&self, sem: vk::Semaphore, wait: bool) {
            let s = [vk::SemaphoreSubmitInfo::default()
                .semaphore(sem)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let (w, sig): (&[_], &[_]) = if wait { (&s, &[]) } else { (&[], &s) };
            let info = [vk::SubmitInfo2::default()
                .wait_semaphore_infos(w)
                .signal_semaphore_infos(sig)];
            let vk = &self.device.raw().device;
            self.device
                .with_present_queue(|q| {
                    // SAFETY: `sem` is a live binary semaphore; `q` is held under the queue lock.
                    unsafe {
                        vk.queue_submit2(q, &info, vk::Fence::null())?;
                        wait.then(|| vk.queue_wait_idle(q)).transpose()
                    }
                })
                .expect("binary semaphore submit");
        }

        fn commit(
            &self,
            q: &CommandQueue,
            tex: &Texture,
            [acq, ready]: [vk::Semaphore; 2],
            clear: Option<ClearColor>,
            fails: u32,
        ) -> CommandBuffer {
            self.sem(acq, false);
            let cb = q.command_buffer().unwrap();
            // SAFETY: `acq` signalled above, `ready` unsignalled; both live past retirement.
            unsafe {
                cb.acquire_drawable(tex, acq).unwrap();
                if clear.is_some() {
                    pass(&cb, tex, clear);
                }
                cb.present_drawable(tex, ready).unwrap();
            }
            if fails > 0 {
                self.device
                    .core()
                    .stands
                    .fail_submits
                    .store(fails, Ordering::Relaxed);
            }
            cb.commit().unwrap();
            cb
        }

        /// Asserts `cb.binary_wait_submitted(sem) == submitted` and proves `sem`'s Vulkan signal
        /// state under validation (leaving `sem` unsignalled).
        fn check(&self, cb: &CommandBuffer, sem: vk::Semaphore, submitted: bool) {
            assert_eq!(cb.binary_wait_submitted(sem), submitted, "{}", self.name);
            if submitted {
                self.sem(sem, false);
            }
            self.sem(sem, true);
        }

        fn abandon(&self, q: &CommandQueue, cb: &CommandBuffer, waits: &[(vk::Semaphore, bool)]) {
            q.abandon();
            finished(self.name, cb);
            assert_eq!(
                cb.error(),
                Some(CommandBufferError::NotRun),
                "{}",
                self.name
            );
            for &(sem, submitted) in waits {
                self.check(cb, sem, submitted);
            }
        }

        /// # Safety
        ///
        /// Every submission using `drawables` or `sems` has completed.
        unsafe fn cleanup(&self, drawables: Vec<(StandIn, Texture)>, sems: &[vk::Semaphore]) {
            for (s, t) in drawables {
                drop(t);
                // SAFETY: the caller's contract.
                unsafe { s.destroy(self.device) };
            }
            for &sem in sems {
                // SAFETY: the caller's contract.
                unsafe { self.device.raw().device.destroy_semaphore(sem, None) };
            }
            within("views", || self.device.counters().gauges().textures == 0);
        }
    }

    /// Acquiring a drawable through `CommandBuffer::acquire_drawable` waits on the acquire binary
    /// semaphore on the GPU without an upload, refuses invalid calls and rolls back uncommitted
    /// acquires, keeps the wait on an `OutOfMemory` withdrawal retry so the semaphore is
    /// unsignalled, and reports per-semaphore `binary_wait_submitted` accurately across pre-acquire
    /// and two-acquire split-segment abandonment.
    #[test]
    fn every_device_acquires_a_drawable_on_the_gpu_and_handles_oom() {
        each_device(Label::PresentAsyncAcquire, |name, _, device| {
            device.grant_indices(IndexClass::Texture, 4096, 4).unwrap();
            let h = AsyncHarness {
                name,
                device: &device,
            };
            let counters = device.counters();
            let [acq, acq2, extra, ready, ready2] = [(); 5].map(|_| semaphore(&device));
            let (mut arena, q) = (Arena::new(&device), device.new_command_queue(4).unwrap());
            let init = q.command_buffer().unwrap();
            init.record_for_test(&[], |_, _| {}).unwrap();
            init.commit().unwrap();
            finished(name, &init);

            let stages = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::TRANSFER;
            let d = h.drawable(4096);
            let plain = device
                .new_texture_for_views(&descriptor(TextureUsage::RENDER_TARGET))
                .unwrap();
            let probe = q.command_buffer().unwrap();
            // SAFETY: each acquire is refused, or `probe` drops uncommitted without submitting.
            unsafe {
                let r = |t, s| refusal(name, probe.acquire_drawable(t, s));
                assert_eq!(r(&plain, acq), Refusal::NotDrawable, "{name}");
                probe.acquire_drawable(&d.1, acq).unwrap();
                assert_eq!(r(&d.1, acq), Refusal::DrawableSemaphoreRepeated, "{name}");
                assert_eq!(r(&d.1, extra), Refusal::DrawableAcquired, "{name}");
                assert_eq!(
                    refusal(name, probe.present_drawable(&d.1, acq)),
                    Refusal::DrawableSemaphoreRepeated,
                    "{name}: present reuses acquire semaphore"
                );
                probe.present_drawable(&d.1, ready).unwrap();
                assert_eq!(
                    r(&d.1, ready),
                    Refusal::DrawableSemaphoreRepeated,
                    "{name}: acquire reuses present semaphore"
                );
            }
            assert!(!probe.binary_wait_submitted(acq) && !probe.binary_wait_submitted(extra));
            drop((probe, plain));

            // Cross-CB uncommitted rollback: dropping acquire before present (or reacquiring
            // between drops) must not let the stale present restore `Acquired`.
            {
                let a = q.command_buffer().unwrap();
                let b = q.command_buffer().unwrap();
                // SAFETY: neither command buffer is committed; semaphores live through cleanup.
                unsafe {
                    a.acquire_drawable(&d.1, acq).unwrap();
                    b.present_drawable(&d.1, ready).unwrap();
                }
                drop(a);
                drop(b);

                let a2 = q.command_buffer().unwrap();
                let b2 = q.command_buffer().unwrap();
                let c2 = q.command_buffer().unwrap();
                // SAFETY: uncommitted rollback checks only; semaphores live through cleanup.
                unsafe {
                    a2.acquire_drawable(&d.1, acq).unwrap();
                    b2.present_drawable(&d.1, ready).unwrap();
                }
                drop(a2);
                // SAFETY: uncommitted rollback check.
                unsafe { c2.acquire_drawable(&d.1, acq).unwrap() };
                drop(b2);
                // SAFETY: uncommitted rollback check; `c2`'s acquisition turn stays valid.
                unsafe { c2.present_drawable(&d.1, ready).unwrap() };
                drop(c2);

                let a3 = q.command_buffer().unwrap();
                let b3 = q.command_buffer().unwrap();
                // SAFETY: uncommitted rollback check, present dropped before acquire.
                unsafe {
                    a3.acquire_drawable(&d.1, acq).unwrap();
                    b3.present_drawable(&d.1, ready).unwrap();
                }
                drop(b3);
                drop(a3);
            }

            let out = arena.buffer();
            let p = Presenting {
                name,
                device: &device,
                drawable: &d.1,
                image: d.0.image,
                ready,
                out: &out,
            };
            let waits = || crate::device::lock(&device.core().work.waiting_infos);
            let has_acq = |w: &[(vk::Semaphore, _)]| w.contains(&(acq, stages));
            let c0 = ClearColor::new(0.2, 0.6, 0.0, 1.0);
            let px0 = [0u8, 153, 51, 255].repeat(32);
            for (clear, from) in [(Some(c0), Presenter::Thread), (None, Presenter::Handler)] {
                settled(&device);
                h.sem(acq, false);
                waits().clear();
                let before = counters.metrics();
                let cb = q.command_buffer().unwrap();
                // SAFETY: `acq` was signalled above for `d` and lives until retirement.
                unsafe { cb.acquire_drawable(&d.1, acq) }.unwrap();
                p.frame(cb.clone(), clear, from);
                let after = counters.metrics();
                // The acquire's, which reaches every later command, and the segment's end: the
                // pass moves nothing.
                let barriers = 2;
                assert!(cb.binary_wait_submitted(acq) && !cb.binary_wait_submitted(extra));
                assert_eq!(
                    (
                        after.upload_barriers,
                        after.submissions - before.submissions,
                        after.barriers - before.barriers
                    ),
                    (before.upload_barriers, 1, barriers),
                    "{name} {from:?}: upload barriers, submissions, barriers"
                );
                assert!(
                    waits().iter().any(|(c, w)| c.is_some() && has_acq(w)),
                    "{name}"
                );
                assert_eq!(texels(&out), px0, "{name} {from:?}");
            }

            // OOM withdrawal keeps `acq` on the empty retry submission so it is unsignalled.
            waits().clear();
            let oom = h.commit(&q, &d.1, [acq, ready], Some(c0), 2);
            oom.wait_until_scheduled().unwrap();
            finished(name, &oom);
            assert_eq!(oom.error(), Some(CommandBufferError::OutOfMemory), "{name}");
            assert!(
                waits()
                    .last()
                    .is_some_and(|(c, w)| c.is_none() && has_acq(w)),
                "{name}"
            );
            h.check(&oom, acq, true);
            assert!(!oom.binary_wait_submitted(extra), "{name}");
            drop(oom);

            let (gate, sig) = (
                device.new_shared_event().unwrap(),
                device.new_shared_event().unwrap(),
            );

            // Pre-acquire blocked abandonment leaves `acq` unsubmitted.
            let d_pre = h.drawable(4097);
            h.sem(acq, false);
            let q_pre = device.new_command_queue(4).unwrap();
            let cb = q_pre.command_buffer().unwrap();
            cb.encode_wait_for_event(gate.as_event(), 1).unwrap();
            // SAFETY: `acq` is signalled and `ready` is unsignalled; both live past completion.
            unsafe {
                cb.acquire_drawable(&d_pre.1, acq).unwrap();
                cb.present_drawable(&d_pre.1, ready).unwrap();
            }
            cb.commit().unwrap();
            h.abandon(&q_pre, &cb, &[(acq, false)]);
            drop(cb);

            // Two-acquire split-segment abandonment: segment 0 submits and consumes `acq` for A,
            // then segment 1 waits on `gate` with `acq2` for B and is abandoned (`NotRun`).
            let (d_a, d_b) = (h.drawable(4098), h.drawable(4099));
            h.sem(acq, false);
            h.sem(acq2, false);
            let q_split = device.new_command_queue(4).unwrap();
            let cb = q_split.command_buffer().unwrap();
            // SAFETY: `acq`/`acq2` signalled, `ready`/`ready2` unsignalled; all live past completion.
            unsafe {
                cb.acquire_drawable(&d_a.1, acq).unwrap();
                cb.encode_signal_event(sig.as_event(), 1).unwrap();
                cb.encode_wait_for_event(gate.as_event(), 1).unwrap();
                cb.acquire_drawable(&d_b.1, acq2).unwrap();
                cb.present_drawable(&d_a.1, ready).unwrap();
                cb.present_drawable(&d_b.1, ready2).unwrap();
            }
            cb.commit().unwrap();
            assert!(
                sig.wait_until_signaled_value(1, Duration::from_secs(5))
                    .unwrap(),
                "{name}"
            );
            h.abandon(&q_split, &cb, &[(acq, true), (acq2, false)]);
            assert!(!cb.binary_wait_submitted(extra), "{name}");
            drop(cb);

            // SAFETY: every submission that used the images and semaphores has completed.
            unsafe { h.cleanup(vec![d, d_pre, d_a, d_b], &[acq, acq2, extra, ready, ready2]) };
        });
    }

    /// Under injected pre-submit `ERROR_OUT_OF_DEVICE_MEMORY` failures across all three attempts
    /// (taken as a device loss while the test's real `VkDevice` stays live) or a commit made after
    /// a loss, no `vkQueueSubmit2` carrying the `acquire_drawable` binary wait succeeded, so
    /// `binary_wait_submitted` answers `false` and the semaphore stays signalled. (Unlike these
    /// pre-submit failures, a genuine driver `VK_ERROR_DEVICE_LOST` from `vkQueueSubmit2` leaves
    /// the semaphore potentially in use until `vkDeviceWaitIdle` or device teardown.)
    #[test]
    fn every_device_leaves_acquire_wait_unsubmitted_at_device_loss() {
        each_device(Label::PresentAsyncAcquireLoss, |name, _, device| {
            device.grant_indices(IndexClass::Texture, 4096, 2).unwrap();
            let h = AsyncHarness {
                name,
                device: &device,
            };
            let [acq, ready] = [(); 2].map(|_| semaphore(&device));
            let q = device.new_command_queue(4).unwrap();
            let (d_lost, d_after) = (h.drawable(4096), h.drawable(4097));

            // Three injected pre-submit OOM failures: initial, retry and withdrawn retry -> loss.
            let lost = h.commit(
                &q,
                &d_lost.1,
                [acq, ready],
                Some(ClearColor::new(0.1, 0.2, 0.3, 1.0)),
                3,
            );
            lost.wait_until_scheduled().unwrap();
            finished(name, &lost);
            assert!(
                matches!(lost.error(), Some(CommandBufferError::DeviceLost { .. })),
                "{name}: {:?}",
                lost.error()
            );
            assert!(device.loss().is_some(), "{name}: device lost");
            h.check(&lost, acq, false);

            // A command buffer committed after the loss also leaves its acquire wait unsubmitted.
            let after = h.commit(&q, &d_after.1, [acq, ready], None, 0);
            finished(name, &after);
            assert_eq!(
                after.error(),
                Some(CommandBufferError::DeviceLost { in_flight: false }),
                "{name}"
            );
            h.check(&after, acq, false);

            drop((lost, after));
            // SAFETY: every submission that used the images and semaphores has completed.
            unsafe { h.cleanup(vec![d_lost, d_after], &[acq, ready]) };
        });
    }
}

#[test]
fn segment_binary_waits_lower_into_staged_waits_and_split_submit_infos() {
    use ash::vk::{self, Handle};
    let acq = vk::Semaphore::from_raw(0x1234);
    let stages =
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags2::TRANSFER;
    let mk = |raw: Option<u64>, waits, seq| {
        let mut seg = crate::command::Segment::default();
        (seg.command, seg.binary_waits) = (raw.map(vk::CommandBuffer::from_raw), waits);
        crate::submit::stage(&seg, ((seq, 0), 0), &mut Vec::new())
    };
    let parts = [
        mk(Some(0x1111), Vec::new(), 0),
        mk(Some(0x5678), vec![(acq, stages)], 1),
    ];
    let w = &parts[1].waits[0];
    assert_eq!(parts[1].waits.len(), 1);
    assert_eq!(
        (w.semaphore, w.value, w.stage_mask.as_raw()),
        (acq, 0, stages.as_raw())
    );
    let merged = crate::submit::infos(&parts);
    assert_eq!(merged.len(), 2);
    assert!(merged[0].waits.is_empty());
    assert_eq!(merged[1].waits[0].semaphore, acq);

    // `submit::parts` retains a segment that carries only a binary wait (no commands or signals).
    let wait_only = mk(None, vec![(acq, stages)], 2);
    let progress = vk::Semaphore::from_raw(0x9999);
    let built = crate::submit::parts::<&[()], ()>(
        vec![wait_only],
        0,
        &[],
        (progress, 1),
        (&[], &[]),
        |_, _| None,
    );
    assert_eq!(built.len(), 1);
    assert_eq!(built[0].1.len(), 1);
    assert_eq!(built[0].1[0].waits[0].semaphore, acq);
}

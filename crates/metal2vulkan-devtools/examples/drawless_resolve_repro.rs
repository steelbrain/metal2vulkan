// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
//! A shader-free repro of a drawless colour resolve on Vulkan 1.3. Two identical pairs
//! of images start with four green samples and one magenta texel at each position.
//! Resolve the first by loading the samples and ending the rendering without a draw,
//! the second by `vkCmdResolveImage`. Both must read back green at every pixel.
//!
//! Run `cargo run -p metal2vulkan-devtools --example drawless_resolve_repro`. It uses
//! the first device and prints the number of green and unchanged texels in each case.
//! Exit 1 means a wrong pixel and 2 means the test could not run.

#[cfg(any(
    target_os = "android",
    target_os = "linux",
    target_os = "macos",
    windows
))]
fn main() -> std::process::ExitCode {
    match repro::run() {
        Ok(true) => std::process::ExitCode::SUCCESS,
        Ok(false) => std::process::ExitCode::FAILURE,
        Err(e) => {
            eprintln!("{e}");
            std::process::ExitCode::from(2)
        }
    }
}

#[cfg(not(any(
    target_os = "android",
    target_os = "linux",
    target_os = "macos",
    windows
)))]
fn main() -> std::process::ExitCode {
    eprintln!("drawless_resolve_repro requires Android, Linux, macOS or Windows");
    std::process::ExitCode::from(2)
}

#[cfg(any(
    target_os = "android",
    target_os = "linux",
    target_os = "macos",
    windows
))]
mod repro {
    use ash::vk;
    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
    const SIDE: u32 = 64;
    const BYTES: usize = (SIDE * SIDE * 4) as usize;
    const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
    const EXTENT: vk::Extent3D = vk::Extent3D {
        width: SIDE,
        height: SIDE,
        depth: 1,
    };
    const SOURCE: vk::ImageLayout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
    const DEST: vk::ImageLayout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
    const ATTACHED: vk::ImageLayout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
    fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(COLOR)
            .layer_count(1)
            .level_count(1)
    }
    fn layer() -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers::default()
            .aspect_mask(COLOR)
            .layer_count(1)
    }
    struct Gpu {
        device: ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
        command: vk::CommandBuffer,
    }
    impl Gpu {
        fn allocate(
            &self,
            needs: vk::MemoryRequirements,
            flags: vk::MemoryPropertyFlags,
        ) -> Result<vk::DeviceMemory> {
            let (index, _) = self
                .memory
                .memory_types_as_slice()
                .iter()
                .enumerate()
                .find(|(index, t)| {
                    needs.memory_type_bits & (1 << index) != 0 && t.property_flags.contains(flags)
                })
                .ok_or("no matching memory type")?;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(index as u32);
            // SAFETY: the resource supports this type and the memory lives to process exit.
            Ok(unsafe { self.device.allocate_memory(&info, None)? })
        }

        fn transition(&self, image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout) {
            let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let barrier = vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(range())
                .old_layout(from)
                .new_layout(to)
                .src_access_mask(access)
                .dst_access_mask(access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            // SAFETY: the only queue records outside a rendering and the range is the entire image.
            unsafe {
                self.device.cmd_pipeline_barrier(
                    self.command,
                    all,
                    all,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                )
            }
        }

        fn cleared(
            &self,
            samples: vk::SampleCountFlags,
            colour: [f32; 4],
            to: vk::ImageLayout,
        ) -> Result<vk::Image> {
            let info = vk::ImageCreateInfo::default()
                .format(FORMAT)
                .extent(EXTENT)
                .image_type(vk::ImageType::TYPE_2D)
                .array_layers(1)
                .mip_levels(1)
                .samples(samples)
                .usage(
                    vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                );
            let d = &self.device;
            // SAFETY: one or four samples of an optimal RGBA8 attachment, bound before use.
            // The image has its own allocation and needs no previous contents.
            unsafe {
                let image = d.create_image(&info, None)?;
                let memory = self.allocate(
                    d.get_image_memory_requirements(image),
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )?;
                d.bind_image_memory(image, memory, 0)?;
                self.transition(image, vk::ImageLayout::UNDEFINED, DEST);
                d.cmd_clear_color_image(
                    self.command,
                    image,
                    DEST,
                    &vk::ClearColorValue { float32: colour },
                    &[range()],
                );
                self.transition(image, DEST, to);
                Ok(image)
            }
        }

        fn view(&self, image: vk::Image) -> Result<vk::ImageView> {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .format(FORMAT)
                .view_type(vk::ImageViewType::TYPE_2D)
                .subresource_range(range());
            // SAFETY: the view takes the image's format and only level and layer.
            Ok(unsafe { self.device.create_image_view(&info, None)? })
        }

        fn record(&self, bytes: vk::Buffer, explicit: bool) -> Result<()> {
            let (src, dst) = if explicit {
                (SOURCE, DEST)
            } else {
                (ATTACHED, ATTACHED)
            };
            let a = self.cleared(vk::SampleCountFlags::TYPE_4, [0., 1., 0., 1.], src)?;
            let b = self.cleared(vk::SampleCountFlags::TYPE_1, [1., 0., 1., 1.], dst)?;
            let d = &self.device;
            let c = self.command;
            if explicit {
                let resolve = vk::ImageResolve::default()
                    .src_subresource(layer())
                    .dst_subresource(layer())
                    .extent(EXTENT);
                // SAFETY: the images have the same format and size and are in transfer layouts.
                unsafe { d.cmd_resolve_image(c, a, src, b, dst, &[resolve]) }
            } else {
                let colour = [vk::RenderingAttachmentInfo::default()
                    .image_view(self.view(a)?)
                    .image_layout(src)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                    .resolve_image_view(self.view(b)?)
                    .resolve_image_layout(dst)];
                let area = vk::Rect2D::default().extent(vk::Extent2D {
                    width: SIDE,
                    height: SIDE,
                });
                let info = vk::RenderingInfo::default()
                    .color_attachments(&colour)
                    .render_area(area)
                    .layer_count(1);
                // SAFETY: both views cover the area, in attachment layouts. No draw.
                unsafe {
                    d.cmd_begin_rendering(c, &info);
                    d.cmd_end_rendering(c);
                }
            }
            self.transition(b, dst, SOURCE);
            let copy = vk::BufferImageCopy::default()
                .buffer_offset(if explicit { BYTES as u64 } else { 0 })
                .image_extent(EXTENT)
                .image_subresource(layer());
            // SAFETY: each copy fills its own half of the readback buffer.
            unsafe { d.cmd_copy_image_to_buffer(c, b, SOURCE, bytes, &[copy]) }
            Ok(())
        }
    }

    pub(crate) fn run() -> Result<bool> {
        // SAFETY: the system loader and objects created through it live to process exit.
        let loader = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the application info lives through the call. Query the instance's first device.
        let (instance, physical, family, props) = unsafe {
            let instance = loader.create_instance(&info, None)?;
            let physical = *instance
                .enumerate_physical_devices()?
                .first()
                .ok_or("no device")?;
            let props = instance.get_physical_device_properties(physical);
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or("no graphics queue")?;
            (instance, physical, family as u32, props)
        };
        println!(
            "{} driver {:#010x}",
            props.device_name_as_c_str()?.to_string_lossy(),
            props.driver_version
        );
        if props.api_version < vk::API_VERSION_1_3 {
            return Err("needs Vulkan 1.3".into());
        }
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.])];
        let mut dynamic =
            vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut dynamic);
        // SAFETY: Vulkan 1.3 requires dynamic rendering. The primary records on its pool's queue.
        let (gpu, queue) = unsafe {
            let device = instance.create_device(physical, &info, None)?;
            let queue = device.get_device_queue(family, 0);
            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let command = device.allocate_command_buffers(&info)?[0];
            let memory = instance.get_physical_device_memory_properties(physical);
            (
                Gpu {
                    device,
                    memory,
                    command,
                },
                queue,
            )
        };
        let d = &gpu.device;
        let c = gpu.command;
        let info = vk::BufferCreateInfo::default()
            .size(2 * BYTES as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: bind coherent host memory covering both copies and begin the new command buffer.
        let (bytes, memory) = unsafe {
            let bytes = d.create_buffer(&info, None)?;
            let host =
                vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
            let memory = gpu.allocate(d.get_buffer_memory_requirements(bytes), host)?;
            d.bind_buffer_memory(bytes, memory, 0)?;
            d.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default())?;
            (bytes, memory)
        };
        gpu.record(bytes, false)?;
        gpu.record(bytes, true)?;
        let to_host = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        // SAFETY: the barrier makes both copies visible to the host. Read only after completion,
        // within the mapped range, while the allocation and loader live.
        let data = unsafe {
            d.cmd_pipeline_barrier(
                c,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[to_host],
                &[],
                &[],
            );
            d.end_command_buffer(c)?;
            let commands = [c];
            d.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&commands)],
                vk::Fence::null(),
            )?;
            d.queue_wait_idle(queue)?;
            let p = d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            std::slice::from_raw_parts(p.cast::<u8>(), 2 * BYTES)
        };
        let mut correct = true;
        for (name, result) in ["Load", "vkCmdResolveImage"]
            .into_iter()
            .zip(data.as_chunks::<BYTES>().0)
        {
            let count = |rgba: [u8; 4]| {
                result
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|p| **p == rgba)
                    .count()
            };
            let green = count([0, 255, 0, 255]);
            let unchanged = count([255, 0, 255, 255]);
            println!("{name}: {green}/{} green, {unchanged} unchanged", BYTES / 4);
            correct &= green == BYTES / 4;
        }
        Ok(correct)
    }
}

//! A minimal repro for `vkCmdCopyImage` of a multisample image's stencil that copies only part of
//! the region, on Linux and Windows, with no shader. It loads the system's Vulkan loader and takes
//! the first physical device the loader lists.
//!
//! For each depth and stencil format the device makes such images of, and each of 2, 4, 8 and 16
//! samples, it clears the stencil of one 64x64 image to 0x55 and of another to 0x11, copies the
//! whole stencil of the first into the second, resolves sample 0 of the second into a
//! single-sample image (`VK_RESOLVE_MODE_SAMPLE_ZERO_BIT`, in a rendering with no draw) and copies
//! that into a buffer. Every step stands between two full barriers. It prints a line a format and
//! count, the texels that hold 0x55 and the last column and row that do, and exits 1 where any
//! does not.
//!
//! On a UHD Graphics 630 under Intel's driver for Windows, 101.2140, the copy writes the top left
//! 32x64 texels at 2 samples, 32x32 at 4, 16x32 at 8 and 16x16 at 16, as if the region were not
//! scaled to the samples; an RTX 5080 Laptop GPU under NVIDIA 615.71.09 copies every texel.

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    Ok(match repro::main()? {
        true => std::process::ExitCode::SUCCESS,
        false => std::process::ExitCode::FAILURE,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("multisample_stencil_copy_repro runs on Linux and Windows alone");
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    const SIDE: u32 = 64;
    const TEXELS: usize = (SIDE * SIDE) as usize;
    const EXTENT: vk::Extent3D = vk::Extent3D {
        width: SIDE,
        height: SIDE,
        depth: 1,
    };
    const COPIED: u8 = 0x55;
    const BEFORE: u8 = 0x11;
    const STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;
    const SOURCE: vk::ImageLayout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
    const TARGET: vk::ImageLayout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
    const ATTACHED: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    struct Gpu {
        device: ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
        command: vk::CommandBuffer,
    }

    /// An image, all its aspects, and its memory.
    struct Image {
        image: vk::Image,
        format: vk::Format,
        aspects: vk::ImageAspectFlags,
    }

    fn described(format: vk::Format, samples: u32) -> vk::ImageCreateInfo<'static> {
        vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(EXTENT)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::from_raw(samples))
            .usage(
                vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            )
    }

    impl Gpu {
        fn allocate(
            &self,
            needs: vk::MemoryRequirements,
            want: vk::MemoryPropertyFlags,
        ) -> Result<vk::DeviceMemory> {
            let ty = (0u32..)
                .zip(self.memory.memory_types_as_slice())
                .find(|(i, ty)| {
                    needs.memory_type_bits >> i & 1 != 0 && ty.property_flags.contains(want)
                })
                .ok_or("no memory type")?
                .0;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(ty);
            // SAFETY: the type is one of the device's; the process's end frees the memory.
            Ok(unsafe { self.device.allocate_memory(&info, None)? })
        }

        fn image(&self, format: vk::Format, samples: u32) -> Result<Image> {
            let device = &self.device;
            // SAFETY: the device's image format query offers the image (`main`).
            let image = unsafe {
                let image = device.create_image(&described(format, samples), None)?;
                let needs = device.get_image_memory_requirements(image);
                let memory = self.allocate(needs, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                device.bind_image_memory(image, memory, 0)?;
                image
            };
            let aspects = match format {
                vk::Format::S8_UINT => STENCIL,
                _ => STENCIL | vk::ImageAspectFlags::DEPTH,
            };
            Ok(Image {
                image,
                format,
                aspects,
            })
        }

        /// A move of `of` between two layouts, behind and ahead of every command.
        fn to(&self, of: &Image, from: vk::ImageLayout, into: vk::ImageLayout) {
            let every = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let to = vk::ImageMemoryBarrier::default()
                .src_access_mask(every)
                .dst_access_mask(every)
                .old_layout(from)
                .new_layout(into)
                .image(of.image)
                .subresource_range(range(of));
            // SAFETY: the command buffer is recording, and the image is the device's.
            unsafe {
                let none = vk::DependencyFlags::empty();
                (self.device).cmd_pipeline_barrier(self.command, all, all, none, &[], &[], &[to]);
            }
        }

        /// Clears `of`, whose contents go, to a stencil of `value`, for a transfer.
        fn clear(&self, of: &Image, value: u8) {
            self.to(of, vk::ImageLayout::UNDEFINED, TARGET);
            let value = vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: u32::from(value),
            };
            // SAFETY: as in `to`; the image is in the layout.
            unsafe {
                self.device.cmd_clear_depth_stencil_image(
                    self.command,
                    of.image,
                    TARGET,
                    &value,
                    &[range(of)],
                );
            }
        }

        /// Sample 0 of each texel of `of`, in the attachment layout, into `bytes` by way of
        /// `single`.
        fn sample_zero(&self, of: &Image, single: &Image, bytes: vk::Buffer) -> Result<()> {
            let view = |of: &Image| {
                let info = vk::ImageViewCreateInfo::default()
                    .image(of.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(of.format)
                    .subresource_range(range(of));
                // SAFETY: the image is bound, of the format.
                unsafe { self.device.create_image_view(&info, None) }
            };
            let stencil = vk::RenderingAttachmentInfo::default()
                .image_view(view(of)?)
                .image_layout(ATTACHED)
                .resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
                .resolve_image_view(view(single)?)
                .resolve_image_layout(ATTACHED)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            let info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D::default().extent(EXTENT_2D))
                .layer_count(1)
                .stencil_attachment(&stencil);
            let whole = vk::BufferImageCopy::default()
                .image_subresource(layers())
                .image_extent(EXTENT);
            self.to(single, vk::ImageLayout::UNDEFINED, ATTACHED);
            // SAFETY: as in `to`; each image is in the layout its command names, and the buffer
            // holds the texels.
            unsafe {
                self.device.cmd_begin_rendering(self.command, &info);
                self.device.cmd_end_rendering(self.command);
                self.to(single, ATTACHED, SOURCE);
                (self.device).cmd_copy_image_to_buffer(
                    self.command,
                    single.image,
                    SOURCE,
                    bytes,
                    &[whole],
                );
            }
            Ok(())
        }
    }

    const EXTENT_2D: vk::Extent2D = vk::Extent2D {
        width: SIDE,
        height: SIDE,
    };

    fn range(of: &Image) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(of.aspects)
            .level_count(1)
            .layer_count(1)
    }

    fn layers() -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers::default()
            .aspect_mask(STENCIL)
            .layer_count(1)
    }

    /// Runs every format and sample count, and answers whether every copy wrote every texel.
    pub(crate) fn main() -> Result<bool> {
        // SAFETY: the loader is the system's Vulkan loader, kept for the process.
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the infos live through their calls, and what is made lives until the process
        // ends.
        let (instance, physical) = unsafe {
            let instance = entry.create_instance(&info, None)?;
            let physical = instance.enumerate_physical_devices()?;
            (instance, *physical.first().ok_or("no device")?)
        };
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        // SAFETY: `physical` is `instance`'s, and the chain lives through the call.
        unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
        let properties = properties.properties;
        println!(
            "device {} ({:04x}:{:04x}), driver {} {} ({:#x})",
            properties.device_name_as_c_str()?.to_string_lossy(),
            properties.vendor_id,
            properties.device_id,
            driver.driver_name_as_c_str()?.to_string_lossy(),
            driver.driver_info_as_c_str()?.to_string_lossy(),
            properties.driver_version,
        );
        // Queue family 0 is taken to run graphics.
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let mut thirteen = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut thirteen);
        // SAFETY: as above; Vulkan 1.3 requires the feature of every device.
        let (gpu, queue) = unsafe {
            let device = instance.create_device(physical, &info, None)?;
            let pool = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(device.create_command_pool(&pool, None)?)
                .command_buffer_count(1);
            let gpu = Gpu {
                command: device.allocate_command_buffers(&info)?[0],
                memory: instance.get_physical_device_memory_properties(physical),
                device,
            };
            let queue = gpu.device.get_device_queue(0, 0);
            (gpu, queue)
        };
        let device = &gpu.device;
        let info = vk::BufferCreateInfo::default()
            .size(TEXELS as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: as above.
        let (bytes, read) = unsafe {
            let bytes = device.create_buffer(&info, None)?;
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let memory = gpu.allocate(device.get_buffer_memory_requirements(bytes), host)?;
            device.bind_buffer_memory(bytes, memory, 0)?;
            let flags = vk::MemoryMapFlags::empty();
            let read = device.map_memory(memory, 0, vk::WHOLE_SIZE, flags)?;
            (bytes, read.cast::<u8>())
        };
        let (mut ran, mut whole) = (0, true);
        for (format, name) in [
            (vk::Format::S8_UINT, "S8_UINT"),
            (vk::Format::D24_UNORM_S8_UINT, "D24_UNORM_S8_UINT"),
            (vk::Format::D32_SFLOAT_S8_UINT, "D32_SFLOAT_S8_UINT"),
        ] {
            let ask = described(format, 1);
            // SAFETY: `physical` is `instance`'s.
            let offered = unsafe {
                instance.get_physical_device_image_format_properties(
                    physical,
                    format,
                    ask.image_type,
                    ask.tiling,
                    ask.usage,
                    ask.flags,
                )
            };
            let counts = offered.map_or(0, |offered| offered.sample_counts.as_raw());
            for samples in [2, 4, 8, 16].into_iter().filter(|n| counts & n != 0) {
                let (from, into) = (gpu.image(format, samples)?, gpu.image(format, samples)?);
                let single = gpu.image(format, 1)?;
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                let commands = [gpu.command];
                let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
                let region = vk::ImageCopy::default()
                    .src_subresource(layers())
                    .dst_subresource(layers())
                    .extent(EXTENT);
                let host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                // SAFETY: the command buffer is recorded and waited for before the next; each
                // image is in the layout its command names, and the region lies in both.
                unsafe {
                    device.begin_command_buffer(gpu.command, &begin)?;
                    gpu.clear(&from, COPIED);
                    gpu.clear(&into, BEFORE);
                    gpu.to(&from, TARGET, SOURCE);
                    gpu.to(&into, TARGET, TARGET);
                    let (from, to) = (from.image, into.image);
                    device.cmd_copy_image(gpu.command, from, SOURCE, to, TARGET, &[region]);
                    gpu.to(&into, TARGET, ATTACHED);
                    gpu.sample_zero(&into, &single, bytes)?;
                    device.cmd_pipeline_barrier(
                        gpu.command,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[host],
                        &[],
                        &[],
                    );
                    device.end_command_buffer(gpu.command)?;
                    device.queue_submit(queue, &submit, vk::Fence::null())?;
                    device.queue_wait_idle(queue)?;
                }
                // SAFETY: the buffer is mapped, holds the texels, and no work reaches it.
                let texels = unsafe { std::slice::from_raw_parts(read, TEXELS) };
                let copied = |i: &usize| texels[*i] == COPIED;
                let count = (0..TEXELS).filter(copied).count();
                let last = |axis: fn(usize) -> usize| (0..TEXELS).filter(copied).map(axis).max();
                println!(
                    "{name}, {samples} samples: {count} of {TEXELS} texels copied, the last column \
                     {:?} and row {:?}",
                    last(|i| i % SIDE as usize),
                    last(|i| i / SIDE as usize),
                );
                ran += 1;
                whole &= count == TEXELS;
            }
        }
        if ran == 0 {
            return Err("the device makes no such image".into());
        }
        Ok(whole)
    }
}

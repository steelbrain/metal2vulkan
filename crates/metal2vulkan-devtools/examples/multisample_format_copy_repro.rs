//! A minimal repro for a device lost at `vkCmdCopyImage` between two multisample images of
//! different formats of one size-compatible class, on Linux and Windows, with no shader. It loads
//! the system's Vulkan loader and takes the first physical device the loader lists. It may lose
//! the device or hang the GPU for the operating system's timeout on a driver with the fault.
//!
//! For each pair of formats and each of 2, 4, 8 and 16 samples, it clears one 64x64 image to
//! 0x55 in every byte and another to 0, copies the whole of the first into the second, resolves the
//! second into a single-sample image and copies that into a buffer. Every step stands between two
//! full barriers. The first pair is one format twice, the control. It prints each copy's name before
//! it is submitted and the texels that hold 0x55555555 after it, and exits 1 where any does not; a
//! lost device ends it with that error.
//!
//! On a UHD Graphics 630 under Intel's driver for Windows, 101.2140, programs that copied `R32_UINT`
//! samples into `R8G8B8A8_UNORM` and `B8G8R8A8_UNORM` images lost the device at the first such
//! copy, at 2 samples and at 4, where the copy between two images of one format was right. This
//! program itself has not run there.

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    Ok(match repro::main()? {
        true => std::process::ExitCode::SUCCESS,
        false => std::process::ExitCode::FAILURE,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("multisample_format_copy_repro runs on Linux and Windows alone");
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
    const COPIED: u32 = 0x5555_5555;
    const SOURCE: vk::ImageLayout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
    const TARGET: vk::ImageLayout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;

    /// The copies, each its source's format and its destination's, and their names.
    const PAIRS: [(vk::Format, vk::Format, &str); 3] = [
        (
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM,
            "R8G8B8A8_UNORM into R8G8B8A8_UNORM",
        ),
        (
            vk::Format::R32_UINT,
            vk::Format::R8G8B8A8_UNORM,
            "R32_UINT into R8G8B8A8_UNORM",
        ),
        (
            vk::Format::R32_UINT,
            vk::Format::B8G8R8A8_UNORM,
            "R32_UINT into B8G8R8A8_UNORM",
        ),
    ];

    struct Gpu {
        device: ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
        command: vk::CommandBuffer,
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
                    | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            )
    }

    fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    fn layers() -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1)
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

        fn image(&self, format: vk::Format, samples: u32) -> Result<vk::Image> {
            let device = &self.device;
            // SAFETY: the device's image format query offers the image (`main`).
            unsafe {
                let image = device.create_image(&described(format, samples), None)?;
                let needs = device.get_image_memory_requirements(image);
                let memory = self.allocate(needs, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                device.bind_image_memory(image, memory, 0)?;
                Ok(image)
            }
        }

        /// A move of `image` between two layouts, behind and ahead of every command.
        fn to(&self, image: vk::Image, from: vk::ImageLayout, into: vk::ImageLayout) {
            let every = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let to = vk::ImageMemoryBarrier::default()
                .src_access_mask(every)
                .dst_access_mask(every)
                .old_layout(from)
                .new_layout(into)
                .image(image)
                .subresource_range(range());
            // SAFETY: the command buffer is recording, and the image is the device's.
            unsafe {
                let none = vk::DependencyFlags::empty();
                (self.device).cmd_pipeline_barrier(self.command, all, all, none, &[], &[], &[to]);
            }
        }

        /// Clears `image` of `format`, whose contents go, to `byte` in every byte, for a transfer.
        fn clear(&self, image: vk::Image, format: vk::Format, byte: u8) {
            self.to(image, vk::ImageLayout::UNDEFINED, TARGET);
            let value = match format {
                vk::Format::R32_UINT => vk::ClearColorValue {
                    uint32: [u32::from_ne_bytes([byte; 4]); 4],
                },
                _ => vk::ClearColorValue {
                    float32: [f32::from(byte) / 255.0; 4],
                },
            };
            // SAFETY: as in `to`; the image is in the layout.
            unsafe {
                let (device, command) = (&self.device, self.command);
                device.cmd_clear_color_image(command, image, TARGET, &value, &[range()]);
            }
        }
    }

    /// Runs every pair of formats and sample count, and answers whether every copy wrote every
    /// texel.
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
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        // SAFETY: as above.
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
            .size(4 * TEXELS as u64)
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
            (bytes, read.cast::<u32>())
        };
        let counts = |format| {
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
            offered.map_or(0, |offered| offered.sample_counts.as_raw())
        };
        let (mut ran, mut whole) = (0, true);
        for (from_format, into_format, name) in PAIRS {
            let counts = counts(from_format) & counts(into_format);
            for samples in [2, 4, 8, 16].into_iter().filter(|n| counts & n != 0) {
                println!("{name}, {samples} samples:");
                let from = gpu.image(from_format, samples)?;
                let into = gpu.image(into_format, samples)?;
                let single = gpu.image(into_format, 1)?;
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                let commands = [gpu.command];
                let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
                let copy = vk::ImageCopy::default()
                    .src_subresource(layers())
                    .dst_subresource(layers())
                    .extent(EXTENT);
                let resolve = vk::ImageResolve::default()
                    .src_subresource(layers())
                    .dst_subresource(layers())
                    .extent(EXTENT);
                let texels = vk::BufferImageCopy::default()
                    .image_subresource(layers())
                    .image_extent(EXTENT);
                let host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                let command = gpu.command;
                // SAFETY: the command buffer is recorded and waited for before the next; each
                // image is in the layout its command names, each region lies in its images, and
                // the buffer holds the texels.
                unsafe {
                    device.begin_command_buffer(command, &begin)?;
                    gpu.clear(from, from_format, 0x55);
                    gpu.clear(into, into_format, 0);
                    gpu.to(from, TARGET, SOURCE);
                    gpu.to(into, TARGET, TARGET);
                    device.cmd_copy_image(command, from, SOURCE, into, TARGET, &[copy]);
                    gpu.to(into, TARGET, SOURCE);
                    gpu.to(single, vk::ImageLayout::UNDEFINED, TARGET);
                    device.cmd_resolve_image(command, into, SOURCE, single, TARGET, &[resolve]);
                    gpu.to(single, TARGET, SOURCE);
                    device.cmd_copy_image_to_buffer(command, single, SOURCE, bytes, &[texels]);
                    device.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[host],
                        &[],
                        &[],
                    );
                    device.end_command_buffer(command)?;
                    device.queue_submit(queue, &submit, vk::Fence::null())?;
                    device.queue_wait_idle(queue)?;
                }
                // SAFETY: the buffer is mapped, holds the texels, and no work reaches it.
                let texels = unsafe { std::slice::from_raw_parts(read, TEXELS) };
                let count = texels.iter().filter(|&&texel| texel == COPIED).count();
                println!("  {count} of {TEXELS} texels copied");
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

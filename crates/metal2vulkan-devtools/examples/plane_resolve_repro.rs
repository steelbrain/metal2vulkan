//! A minimal repro for `vkCmdResolveImage` into depth planes of a 3D image, on Linux and Windows,
//! with no shader. It loads the system's Vulkan loader and takes the first physical device the
//! loader lists.
//!
//! For each plane of a 32x32x4 `R8G8B8A8_UNORM` image it clears a 4-sample 2D image to a colour of
//! the plane's own and resolves it into that plane, first by `vkCmdResolveImage` with `dstOffset.z`
//! the plane, then by a rendering that draws nothing and resolves into a 2D view of the plane, then
//! by a resolve into a 2D image and a copy of that into the plane. Every step stands between two
//! full barriers. It prints the first byte of each plane beside the one expected, of planes that
//! hold one colour throughout, and exits 1 where a way left any plane wrong.
//!
//! On a UHD Graphics 630 under Intel's driver for Windows, 101.2140, `vkCmdResolveImage` wrote
//! every resolve into plane 0 and left the others as they were; the other two ways were right.

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    Ok(match repro::main()? {
        true => std::process::ExitCode::SUCCESS,
        false => std::process::ExitCode::FAILURE,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("plane_resolve_repro runs on Linux and Windows alone");
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    const SIDE: u32 = 32;
    const PLANES: u32 = 4;
    const TEXELS: usize = (SIDE * SIDE * PLANES) as usize;
    const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
    const EXTENT: vk::Extent3D = vk::Extent3D {
        width: SIDE,
        height: SIDE,
        depth: 1,
    };
    const SOURCE: vk::ImageLayout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
    const TARGET: vk::ImageLayout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
    const ATTACHED: vk::ImageLayout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;

    /// How a plane takes the samples.
    #[derive(Clone, Copy, PartialEq)]
    enum Way {
        Command,
        Rendering,
        Copy,
    }

    struct Gpu {
        device: ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
        command: vk::CommandBuffer,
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

        /// An image of `ty` and `samples`; a 3D one has [`PLANES`] planes, each viewed as a 2D one.
        fn image(&self, ty: vk::ImageType, samples: vk::SampleCountFlags) -> Result<vk::Image> {
            let (depth, flags) = match ty {
                vk::ImageType::TYPE_3D => (PLANES, vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE),
                _ => (1, vk::ImageCreateFlags::empty()),
            };
            let info = vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(ty)
                .format(FORMAT)
                .extent(vk::Extent3D { depth, ..EXTENT })
                .mip_levels(1)
                .array_layers(1)
                .samples(samples)
                .usage(
                    vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                );
            let device = &self.device;
            // SAFETY: Vulkan requires the format's use as an attachment, at 4 samples too.
            unsafe {
                let image = device.create_image(&info, None)?;
                let needs = device.get_image_memory_requirements(image);
                let memory = self.allocate(needs, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                device.bind_image_memory(image, memory, 0)?;
                Ok(image)
            }
        }

        /// A 2D view of `image`'s layer, or of its depth plane, `plane`.
        fn view(&self, image: vk::Image, plane: u32) -> Result<vk::ImageView> {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(FORMAT)
                .subresource_range(range().base_array_layer(plane));
            // SAFETY: the image is the device's, and a 3D one takes 2D views of its planes.
            Ok(unsafe { self.device.create_image_view(&info, None)? })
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

        /// Clears `image`, in the transfer layout, to `byte` in every byte.
        fn clear(&self, image: vk::Image, byte: u8) {
            let value = vk::ClearColorValue {
                float32: [f32::from(byte) / 255.0; 4],
            };
            // SAFETY: as in `to`; the image is in the layout.
            unsafe {
                let (device, command) = (&self.device, self.command);
                device.cmd_clear_color_image(command, image, TARGET, &value, &[range()]);
            }
        }

        /// Records `from`'s samples into `plane` of `into` by `way`: `from` to be read by a
        /// transfer and `into` to be written by one, before it and after it.
        fn resolve(&self, way: Way, from: vk::Image, into: vk::Image, plane: u32) -> Result<()> {
            let (device, command) = (&self.device, self.command);
            let place = vk::Offset3D {
                x: 0,
                y: 0,
                z: plane as i32,
            };
            let region = vk::ImageResolve::default()
                .src_subresource(layers())
                .dst_subresource(layers())
                .extent(EXTENT);
            // SAFETY: each image is in the layout its command names, each region lies in its
            // images, and the views and images live until the process ends.
            unsafe {
                match way {
                    Way::Command => {
                        let region = region.dst_offset(place);
                        device.cmd_resolve_image(command, from, SOURCE, into, TARGET, &[region]);
                    }
                    Way::Rendering => {
                        self.to(from, SOURCE, ATTACHED);
                        self.to(into, TARGET, ATTACHED);
                        let colors = [vk::RenderingAttachmentInfo::default()
                            .image_view(self.view(from, 0)?)
                            .image_layout(ATTACHED)
                            .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                            .resolve_image_view(self.view(into, plane)?)
                            .resolve_image_layout(ATTACHED)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE)];
                        let info = vk::RenderingInfo::default()
                            .render_area(vk::Rect2D {
                                offset: vk::Offset2D::default(),
                                extent: vk::Extent2D {
                                    width: SIDE,
                                    height: SIDE,
                                },
                            })
                            .layer_count(1)
                            .color_attachments(&colors);
                        device.cmd_begin_rendering(command, &info);
                        device.cmd_end_rendering(command);
                        self.to(from, ATTACHED, SOURCE);
                        self.to(into, ATTACHED, TARGET);
                    }
                    Way::Copy => {
                        let single =
                            self.image(vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1)?;
                        self.to(single, vk::ImageLayout::UNDEFINED, TARGET);
                        device.cmd_resolve_image(command, from, SOURCE, single, TARGET, &[region]);
                        self.to(single, TARGET, SOURCE);
                        let copy = vk::ImageCopy::default()
                            .src_subresource(layers())
                            .dst_subresource(layers())
                            .dst_offset(place)
                            .extent(EXTENT);
                        device.cmd_copy_image(command, single, SOURCE, into, TARGET, &[copy]);
                    }
                }
            }
            Ok(())
        }
    }

    /// Runs every way, and answers whether each left every plane right.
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
        let mut rendering = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        // Queue family 0 is taken to run graphics.
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut rendering);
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
        let mut right = true;
        for (name, way) in [
            ("vkCmdResolveImage", Way::Command),
            ("a rendering's resolve", Way::Rendering),
            ("a resolve into a 2D image and a copy", Way::Copy),
        ] {
            let samples = gpu.image(vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_4)?;
            let volume = gpu.image(vk::ImageType::TYPE_3D, vk::SampleCountFlags::TYPE_1)?;
            let command = gpu.command;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            let commands = [command];
            let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
            let texels = vk::BufferImageCopy::default()
                .image_subresource(layers())
                .image_extent(vk::Extent3D {
                    depth: PLANES,
                    ..EXTENT
                });
            let host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            // Plane `k` takes `0x11 * (k + 1)` in every byte.
            let bytes_of = |plane: u32| 0x11 * (plane as u8 + 1);
            // SAFETY: the command buffer is recorded and waited for before the next; each image is
            // in the layout its command names, and the buffer holds the texels.
            unsafe {
                device.begin_command_buffer(command, &begin)?;
                gpu.to(volume, vk::ImageLayout::UNDEFINED, TARGET);
                gpu.clear(volume, 0xee);
                gpu.to(samples, vk::ImageLayout::UNDEFINED, TARGET);
                for plane in 0..PLANES {
                    gpu.clear(samples, bytes_of(plane));
                    gpu.to(samples, TARGET, SOURCE);
                    gpu.to(volume, TARGET, TARGET);
                    gpu.resolve(way, samples, volume, plane)?;
                    gpu.to(samples, SOURCE, TARGET);
                }
                gpu.to(volume, TARGET, SOURCE);
                device.cmd_copy_image_to_buffer(command, volume, SOURCE, bytes, &[texels]);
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
            println!("{name}:");
            for (plane, texels) in (0..).zip(texels.chunks(TEXELS / PLANES as usize)) {
                let first = texels[0];
                let whole = texels.iter().all(|&texel| texel == first);
                let want = u32::from_ne_bytes([bytes_of(plane); 4]);
                println!(
                    "  plane {plane}: {first:#010x} throughout {whole}, expected {want:#010x}"
                );
                right &= whole && first == want;
            }
        }
        Ok(right)
    }
}

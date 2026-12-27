//! A minimal repro for a buffer and a linear image bound over the same device-local memory, one of
//! which the driver reads as compressed and the other not, on Linux and Windows, with no shader. It
//! loads the system's Vulkan loader and takes the first physical device the loader lists.
//!
//! ```text
//! alias_compression_repro [WIDTH HEIGHT]
//! ```
//!
//! For each kind of memory (the first device-local type; the same with
//! `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT`, where the device has the feature; and the
//! first device-local, host-visible type) it makes one allocation, the buffer that spans it and a
//! linear `R8G8B8A8_UNORM` image of 4032x3024 texels at its start, in `GENERAL`. A picture goes in
//! through the buffer (`vkCmdCopyBuffer`) or the image (`vkCmdCopyBufferToImage`) from host memory,
//! and comes out through either (`vkCmdCopyBuffer`, `vkCmdCopyImageToBuffer`) into host memory: a
//! slow gradient, one colour and noise, each of its own salt, in every direction. Every step is a
//! submission of its own, waited on with a fence, between two full barriers. The buffer and the
//! linear image in `GENERAL` are host-accessible aliases (Vulkan 1.4, "Memory Aliasing"), so each
//! reads what the other wrote. It prints the wrong texels of each and exits 1 where there are any.
//!
//! On an RTX 2080 under NVIDIA's Linux driver 620.85.02 memory made for capture and replay reads
//! wrong in most texels of a gradient and of one colour, and in none of noise, which no compression
//! takes; the other two kinds read right. A user's RTX 4070 Ti under the same driver is reported to
//! read ordinary memory wrong the same way; this program has not run there.

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    Ok(match repro::main()? {
        true => std::process::ExitCode::SUCCESS,
        false => std::process::ExitCode::FAILURE,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("alias_compression_repro runs on Linux and Windows alone");
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;
    const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
    const LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    const VISIBLE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_VISIBLE;
    const COHERENT: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_COHERENT;

    /// The pictures, and a texel of each at `x`, `y`.
    const PICTURES: [&str; 3] = ["gradient", "one colour", "noise"];

    fn texel(picture: usize, salt: u32, x: u32, y: u32) -> u32 {
        match picture {
            0 => 0xff00_0000 | (salt << 16) | ((y / 16) & 0xff) << 8 | ((x / 16) & 0xff),
            1 => 0xff20_4080 + salt * 0x01_0101,
            _ => {
                let mut hash = x.wrapping_mul(0x9e37_79b1)
                    ^ y.wrapping_mul(0x85eb_ca77)
                    ^ salt.wrapping_mul(0xc2b2_ae3d);
                hash = (hash ^ (hash >> 15)).wrapping_mul(0x2c1b_3c6d);
                hash = (hash ^ (hash >> 12)).wrapping_mul(0x297a_2d39);
                hash ^ (hash >> 15)
            }
        }
    }

    /// An allocation and the buffer that spans it.
    struct Memory {
        memory: vk::DeviceMemory,
        buffer: vk::Buffer,
    }

    struct Gpu {
        instance: ash::Instance,
        device: ash::Device,
        queue: vk::Queue,
        pool: vk::CommandPool,
        fence: vk::Fence,
        kinds: vk::PhysicalDeviceMemoryProperties,
        /// It has `bufferDeviceAddressCaptureReplay`.
        replays: bool,
    }

    impl Gpu {
        fn new(entry: &ash::Entry) -> Result<Gpu> {
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let info = vk::InstanceCreateInfo::default().application_info(&app);
            // SAFETY: the create info and the application info it points to live through the call.
            let instance = unsafe { entry.create_instance(&info, None)? };
            // SAFETY: `instance` is live.
            let physical = unsafe { instance.enumerate_physical_devices()? }
                .into_iter()
                .next()
                .ok_or("no device")?;
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            let mut reported = vk::PhysicalDeviceVulkan12Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut reported);
            // SAFETY: `physical` is one of `instance`'s, a device of Vulkan 1.3; the chained
            // structures live through the calls.
            let (families, kinds) = unsafe {
                instance.get_physical_device_properties2(physical, &mut properties);
                instance.get_physical_device_features2(physical, &mut features);
                (
                    instance.get_physical_device_queue_family_properties(physical),
                    instance.get_physical_device_memory_properties(physical),
                )
            };
            let properties = properties.properties;
            let replays = reported.buffer_device_address_capture_replay == vk::TRUE;
            println!(
                "device {} ({:04x}:{:04x}), driver {} {} ({:#x})",
                properties.device_name_as_c_str()?.to_string_lossy(),
                properties.vendor_id,
                properties.device_id,
                driver.driver_name_as_c_str()?.to_string_lossy(),
                driver.driver_info_as_c_str()?.to_string_lossy(),
                properties.driver_version,
            );
            let family = (0u32..)
                .zip(&families)
                .find(|(_, family)| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or("no graphics queue")?
                .0;
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.0])];
            let mut twelve = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .buffer_device_address_capture_replay(replays);
            let mut thirteen = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .push_next(&mut twelve)
                .push_next(&mut thirteen);
            let pool = vk::CommandPoolCreateInfo::default().queue_family_index(family);
            // SAFETY: every structure lives through its call; the device reports the features, and
            // the queue is one it was made with.
            unsafe {
                let device = instance.create_device(physical, &info, None)?;
                Ok(Gpu {
                    queue: device.get_device_queue(family, 0),
                    pool: device.create_command_pool(&pool, None)?,
                    fence: device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                    instance,
                    device,
                    kinds,
                    replays,
                })
            }
        }

        /// The first memory type of `bits` with `flags`.
        fn kind(&self, flags: vk::MemoryPropertyFlags, bits: u32) -> Option<u32> {
            (0u32..)
                .zip(self.kinds.memory_types_as_slice())
                .find(|(index, kind)| {
                    bits & (1 << index) != 0 && kind.property_flags.contains(flags)
                })
                .map(|(index, _)| index)
        }

        /// An allocation of `len` bytes of type `kind` made with device addresses and `flags`, and
        /// the buffer that spans it.
        fn allocate(&self, len: u64, kind: u32, flags: vk::MemoryAllocateFlags) -> Result<Memory> {
            let info = vk::BufferCreateInfo::default().size(len).usage(
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            );
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS | flags);
            // SAFETY: the infos live through their calls, the device enabled the flags' features,
            // and the memory is as long as the buffer's requirements and of a type they allow.
            unsafe {
                let buffer = self.device.create_buffer(&info, None)?;
                let needs = self.device.get_buffer_memory_requirements(buffer);
                if needs.memory_type_bits & (1 << kind) == 0 {
                    return Err("a buffer takes no memory of the type".into());
                }
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(kind)
                    .push_next(&mut flags);
                let memory = self.device.allocate_memory(&info, None)?;
                self.device.bind_buffer_memory(buffer, memory, 0)?;
                Ok(Memory { memory, buffer })
            }
        }

        fn free(&self, memory: Memory) {
            // SAFETY: every submission was waited on, so nothing uses either.
            unsafe {
                self.device.destroy_buffer(memory.buffer, None);
                self.device.free_memory(memory.memory, None);
            }
        }

        /// Host-visible memory of `texels` words, and them.
        fn host(&self, texels: usize) -> Result<(Memory, *mut u32)> {
            let kind = self
                .kind(VISIBLE | COHERENT, u32::MAX)
                .ok_or("no host-visible type")?;
            let len = 4 * texels as u64;
            let host = self.allocate(len, kind, vk::MemoryAllocateFlags::empty())?;
            // SAFETY: the memory is host-visible and mapped once, whole.
            let at = unsafe {
                let map = vk::MemoryMapFlags::empty();
                (self.device).map_memory(host.memory, 0, vk::WHOLE_SIZE, map)?
            };
            Ok((host, at.cast()))
        }

        /// Records with `record`, between two global barriers, submits and waits.
        fn submit(&self, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
            let device = &self.device;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1);
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: the pool, the queue and the fence are used on this thread alone, the command
            // buffer is waited on before it is freed, and `record`'s commands name live objects.
            unsafe {
                let buffers = device.allocate_command_buffers(&info)?;
                device.begin_command_buffer(buffers[0], &begin)?;
                self.barrier(buffers[0]);
                record(device, buffers[0]);
                self.barrier(buffers[0]);
                device.end_command_buffer(buffers[0])?;
                let submits = [vk::SubmitInfo::default().command_buffers(&buffers)];
                device.queue_submit(self.queue, &submits, self.fence)?;
                device.wait_for_fences(&[self.fence], true, 10_000_000_000)?;
                device.reset_fences(&[self.fence])?;
                device.free_command_buffers(self.pool, &buffers);
            }
            Ok(())
        }

        /// Every write before it, visible to every access after it, the host's included.
        fn barrier(&self, buffer: vk::CommandBuffer) {
            let all = vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST;
            let access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            let barriers = [vk::MemoryBarrier2::default()
                .src_stage_mask(all)
                .src_access_mask(access)
                .dst_stage_mask(all)
                .dst_access_mask(access)];
            let info = vk::DependencyInfo::default().memory_barriers(&barriers);
            // SAFETY: `buffer` is being recorded, and `info` lives through the call.
            unsafe { self.device.cmd_pipeline_barrier2(buffer, &info) };
        }

        /// The linear image of `size`, bound to nothing, its memory requirements, and its rows'
        /// pitch in texels.
        fn image(&self, size: [u32; 2]) -> Result<(vk::Image, vk::MemoryRequirements, u32)> {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(extent(size))
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::LINEAR)
                .usage(
                    vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::SAMPLED,
                )
                .initial_layout(vk::ImageLayout::PREINITIALIZED);
            let whole = vk::ImageSubresource {
                aspect_mask: COLOR,
                ..Default::default()
            };
            // SAFETY: the info is valid and lives through the call; the image is the device's and
            // linear.
            unsafe {
                let image = self.device.create_image(&info, None)?;
                let layout = self.device.get_image_subresource_layout(image, whole);
                if layout.offset != 0 {
                    return Err("a linear image whose first row is not at its start".into());
                }
                let needs = self.device.get_image_memory_requirements(image);
                Ok((image, needs, (layout.row_pitch / 4) as u32))
            }
        }

        /// Every picture in every direction over memory of `kind` made with `flags`: the wrong
        /// texels, all told.
        fn run(
            &self,
            size: [u32; 2],
            what: &str,
            kind: u32,
            flags: vk::MemoryAllocateFlags,
        ) -> Result<u64> {
            let device = &self.device;
            let (image, needs, pitch) = self.image(size)?;
            if needs.memory_type_bits & (1 << kind) == 0 {
                println!("{what}: a linear image takes no memory of type {kind}");
                // SAFETY: nothing uses the image.
                unsafe { device.destroy_image(image, None) };
                return Ok(0);
            }
            let both = self.allocate(needs.size.next_multiple_of(1 << 16), kind, flags)?;
            // SAFETY: the memory is longer than the image, of a type it takes, and its start is a
            // multiple of every alignment.
            unsafe { device.bind_image_memory(image, both.memory, 0)? };
            self.submit(|device, commands| {
                let barriers = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::PREINITIALIZED)
                    .new_layout(GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: COLOR,
                        level_count: 1,
                        layer_count: 1,
                        ..Default::default()
                    })];
                let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                // SAFETY: the image is bound, and `info` lives through the call.
                unsafe { device.cmd_pipeline_barrier2(commands, &info) };
            })?;
            let texels = pitch as usize * size[1] as usize;
            let (from, written) = self.host(texels)?;
            let (to, read) = self.host(texels)?;
            // SAFETY: each mapping holds `texels` words, reached through these alone, and only
            // while no submission runs.
            let (written, read) = unsafe {
                (
                    std::slice::from_raw_parts_mut(written, texels),
                    std::slice::from_raw_parts_mut(read, texels),
                )
            };
            let bytes = [vk::BufferCopy::default().size(4 * texels as u64)];
            let rows = [vk::BufferImageCopy::default()
                .buffer_row_length(pitch)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: COLOR,
                    layer_count: 1,
                    ..Default::default()
                })
                .image_extent(extent(size))];
            let (mut salt, mut sum) = (0, 0);
            for (picture, name) in PICTURES.into_iter().enumerate() {
                for [into, out] in [["buffer", "buffer"], ["buffer", "image"]]
                    .into_iter()
                    .chain([["image", "buffer"], ["image", "image"]])
                {
                    salt += 1;
                    for (row, y) in written.chunks_mut(pitch as usize).zip(0..) {
                        for (word, x) in row.iter_mut().zip(0..) {
                            *word = texel(picture, salt, x, y);
                        }
                    }
                    read.fill(0);
                    self.submit(|device, commands| {
                        // SAFETY: the buffers and the image are live and bound, the image in
                        // `GENERAL`, and the regions lie in each.
                        unsafe {
                            match into {
                                "buffer" => device.cmd_copy_buffer(
                                    commands,
                                    from.buffer,
                                    both.buffer,
                                    &bytes,
                                ),
                                _ => device.cmd_copy_buffer_to_image(
                                    commands,
                                    from.buffer,
                                    image,
                                    GENERAL,
                                    &rows,
                                ),
                            }
                        }
                    })?;
                    self.submit(|device, commands| {
                        // SAFETY: as above.
                        unsafe {
                            match out {
                                "buffer" => {
                                    device.cmd_copy_buffer(commands, both.buffer, to.buffer, &bytes)
                                }
                                _ => device.cmd_copy_image_to_buffer(
                                    commands, image, GENERAL, to.buffer, &rows,
                                ),
                            }
                        }
                    })?;
                    let wrong = (read.chunks(pitch as usize))
                        .zip(written.chunks(pitch as usize))
                        .flat_map(|(read, written)| read.iter().zip(written).take(size[0] as usize))
                        .filter(|(read, written)| read != written)
                        .count();
                    println!("{what}: {name}, {into} to {out}: {wrong} wrong texels");
                    sum += wrong as u64;
                }
            }
            // SAFETY: every submission was waited on.
            unsafe { device.destroy_image(image, None) };
            for memory in [both, from, to] {
                self.free(memory);
            }
            Ok(sum)
        }
    }

    impl Drop for Gpu {
        fn drop(&mut self) {
            // SAFETY: every submission was waited on, and nothing else of the device is used after.
            unsafe {
                self.device.destroy_fence(self.fence, None);
                self.device.destroy_command_pool(self.pool, None);
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }

    fn extent([width, height]: [u32; 2]) -> vk::Extent3D {
        vk::Extent3D {
            width,
            height,
            depth: 1,
        }
    }

    /// True where every texel read as it was written.
    pub(crate) fn main() -> Result<bool> {
        let mut args = std::env::args().skip(1);
        let mut number = |or: u32| args.next().map_or(Ok(or), |arg| arg.parse());
        let size = [number(4032)?, number(3024)?];
        // SAFETY: the loader is the system's Vulkan loader, loaded once and kept for the process.
        let entry = unsafe { ash::Entry::load()? };
        let gpu = Gpu::new(&entry)?;
        let none = vk::MemoryAllocateFlags::empty();
        let replay = vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
        let local = gpu.kind(LOCAL, u32::MAX).ok_or("no device-local type")?;
        let mut sum = gpu.run(size, "device-local memory", local, none)?;
        if gpu.replays {
            sum += gpu.run(size, "memory for capture and replay", local, replay)?;
        }
        if let Some(visible) = gpu.kind(LOCAL | VISIBLE | COHERENT, u32::MAX) {
            sum += gpu.run(size, "device-local, host-visible memory", visible, none)?;
        }
        println!("SUMMARY {sum} wrong texels");
        Ok(sum == 0)
    }
}

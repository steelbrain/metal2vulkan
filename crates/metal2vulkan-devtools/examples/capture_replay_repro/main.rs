//! A minimal repro for memory allocated with
//! `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` whose bytes a linear image reads wrong
//! where a buffer is bound over the same range and wrote them, on Linux; and, in its `makes` mode
//! (`makes.rs`), for a device that makes no buffer with the capture-replay flag where no address
//! was asked for, on Linux and Windows. It loads the system's Vulkan loader and takes the first
//! physical device the loader lists.
//!
//! ```text
//! capture_replay_repro [PASSES] [ITERATIONS]
//! capture_replay_repro makes [MAKES]
//! ```
//!
//! The first mode runs each cell of `CELLS` once a pass (default 1), the order turned each pass, for
//! `ITERATIONS` (default 800) on a device of its own. A cell names whether its allocations carry
//! the flag, where in a 16 MiB device-local allocation the 64x64 `R8G8B8A8_UNORM` linear image is
//! bound, and how the image starts (made `PREINITIALIZED`; made `UNDEFINED`; or as the first, with
//! a `GENERAL` to `GENERAL` barrier before the read). A buffer spans the allocation for its whole
//! life. Each iteration:
//!
//! 1. makes one 16 MiB device-local and one 16 MiB host-visible allocation, writes a pattern into
//!    the host one, and frees the oldest past six of each;
//! 2. copies 1 MiB of the pattern into the long-lived allocation at 4 MiB, and into the newest;
//! 3. binds an optimal image at the cell's offset, clears it and destroys it;
//! 4. binds the linear image there and moves it to `GENERAL`;
//! 5. fills the image's bytes with `0xa5` through the spanning buffer (`vkCmdFillBuffer`);
//! 6. copies the image out (`vkCmdCopyImageToBuffer`), and the same range through the buffer.
//!
//! Every step is a submission of its own, waited on with a fence, and a global memory barrier
//! stands between two steps. The buffer and the linear image in `GENERAL` are host-accessible
//! aliases (Vulkan 1.4, "Memory Aliasing"), so both copies read the fill. It counts the iterations
//! in which either did not, prints a line a cell and, for the cells with the flag and those without
//! it, a `SUMMARY` line, and exits 1 where a copy read anything else.
//!
//! Four processes at once meet the fault far more often than one. With the flag, four at once, on an
//! RTX 3090 under NVIDIA's Linux driver 620.85.02 the image's copy was wrong in 2,663 of 38,400
//! iterations, on every offset and start run, and under RADV (Mesa 26.3.2) in none of 201,600 on an
//! RX 7900 XTX, of 345,600 on a Radeon 780M and of 153,600 on an RX 550. Without the flag, and in the
//! buffer's copy, none was wrong on any.

#[cfg(any(target_os = "linux", windows))]
mod makes;

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    if args.next().is_some_and(|mode| mode == "makes") {
        let makes = args.next().map_or(Ok(64), |arg| arg.parse())?;
        return Ok(match makes::main(makes)? {
            true => std::process::ExitCode::SUCCESS,
            false => std::process::ExitCode::FAILURE,
        });
    }
    #[cfg(target_os = "linux")]
    return repro::main();
    #[cfg(windows)]
    {
        eprintln!("on Windows capture_replay_repro runs its `makes` mode alone");
        Ok(std::process::ExitCode::from(2))
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {
    eprintln!("capture_replay_repro runs on Linux and Windows alone");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
mod repro {
    use ash::vk;
    use std::collections::VecDeque;
    use std::error::Error;
    use std::process::ExitCode;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    /// An allocation's length.
    const LEN: u64 = 16 << 20;
    /// Where the pattern goes in the long-lived allocation, and its length.
    const DATA: u64 = 4 << 20;
    const PATTERN: u64 = 1 << 20;
    /// The linear image's side, and the bytes of its texels.
    const SIDE: u32 = 64;
    const BYTES: u64 = (SIDE * SIDE * 4) as u64;
    /// The allocations of each kind kept alive.
    const KEPT: usize = 6;
    const FILL: u8 = 0xa5;
    /// The device-local images cleared at the cell's offset, one an iteration in turn.
    const OPTIMAL: [(vk::Format, u32); 5] = [
        (vk::Format::R8G8B8A8_UNORM, 64),
        (vk::Format::R16G16B16A16_SFLOAT, 128),
        (vk::Format::R32_UINT, 256),
        (vk::Format::B8G8R8A8_UNORM, 32),
        (vk::Format::R32G32B32A32_SFLOAT, 64),
    ];

    /// How the linear image starts.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Start {
        Preinitialized,
        Undefined,
        BarrierBeforeRead,
    }

    /// Whether the allocations carry the flag, the linear image's offset, and its start.
    type Cell = (bool, u64, Start);

    /// Every start at each offset with the flag, and one start at each without.
    fn cells() -> Vec<Cell> {
        let offsets = [0, 0x1_0000, 0x2_0000, 0x20_0000];
        let starts = [
            Start::Preinitialized,
            Start::Undefined,
            Start::BarrierBeforeRead,
        ];
        let flagged = (offsets.iter()).flat_map(|&at| starts.map(|start| (true, at, start)));
        flagged
            .chain(offsets.map(|at| (false, at, Start::Preinitialized)))
            .collect()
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
        /// A device-local memory type, one that is not host-visible where the device has one, and a
        /// host-visible, host-coherent one.
        local: u32,
        host: u32,
    }

    impl Gpu {
        /// The device, printing its name and driver where `say`; `None` where it does not report
        /// `bufferDeviceAddressCaptureReplay`.
        fn new(entry: &ash::Entry, say: bool) -> Result<Option<Gpu>> {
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
            let (families, memory) = unsafe {
                instance.get_physical_device_properties2(physical, &mut properties);
                instance.get_physical_device_features2(physical, &mut features);
                (
                    instance.get_physical_device_queue_family_properties(physical),
                    instance.get_physical_device_memory_properties(physical),
                )
            };
            let properties = properties.properties;
            let replays = reported.buffer_device_address_capture_replay == vk::TRUE;
            if say {
                println!(
                    "device {} ({:04x}:{:04x}), driver {} {} ({:#x}), \
                     bufferDeviceAddressCaptureReplay {replays}",
                    properties.device_name_as_c_str()?.to_string_lossy(),
                    properties.vendor_id,
                    properties.device_id,
                    driver.driver_name_as_c_str()?.to_string_lossy(),
                    driver.driver_info_as_c_str()?.to_string_lossy(),
                    properties.driver_version,
                );
            }
            if !replays {
                // SAFETY: nothing of the instance is live.
                unsafe { instance.destroy_instance(None) };
                return Ok(None);
            }
            let family = (0u32..)
                .zip(&families)
                .find(|(_, family)| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or("no graphics queue")?
                .0;
            let find = |want: vk::MemoryPropertyFlags, not: vk::MemoryPropertyFlags| {
                (0u32..)
                    .zip(memory.memory_types_as_slice())
                    .find(|(_, ty)| {
                        ty.property_flags.contains(want) && !ty.property_flags.intersects(not)
                    })
                    .map(|(index, _)| index)
            };
            let (visible, coherent, local) = (
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            );
            let none = vk::MemoryPropertyFlags::empty();
            let host = find(visible | coherent, none).ok_or("no host-visible type")?;
            let local = (find(local, visible).or_else(|| find(local, none)))
                .ok_or("no device-local type")?;
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.0])];
            let mut twelve = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .buffer_device_address_capture_replay(true);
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
                Ok(Some(Gpu {
                    queue: device.get_device_queue(family, 0),
                    pool: device.create_command_pool(&pool, None)?,
                    fence: device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                    instance,
                    device,
                    local,
                    host,
                }))
            }
        }

        /// An allocation of [`LEN`] bytes of type `ty` made with device addresses and `flags`, and
        /// the buffer that spans it.
        fn allocate(&self, ty: u32, flags: vk::MemoryAllocateFlags) -> Result<Memory> {
            let info = vk::BufferCreateInfo::default().size(LEN).usage(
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
                assert!(needs.memory_type_bits & (1 << ty) != 0, "a buffer's type");
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(ty)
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

        /// Records `image`'s move from `old` to `new`.
        fn image_barrier(
            &self,
            buffer: vk::CommandBuffer,
            image: vk::Image,
            old: vk::ImageLayout,
            new: vk::ImageLayout,
        ) {
            let all = vk::PipelineStageFlags2::ALL_COMMANDS;
            let access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            let barriers = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(all)
                .src_access_mask(access)
                .dst_stage_mask(all)
                .dst_access_mask(access)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(RANGE)];
            let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            // SAFETY: `buffer` is being recorded, `image` is bound, and `info` lives through the
            // call.
            unsafe { self.device.cmd_pipeline_barrier2(buffer, &info) };
        }

        fn image(
            &self,
            (format, side): (vk::Format, u32),
            tiling: vk::ImageTiling,
            start: vk::ImageLayout,
        ) -> Result<(vk::Image, vk::MemoryRequirements)> {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(extent(side))
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(tiling)
                .usage(
                    vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::SAMPLED,
                )
                .initial_layout(start);
            // SAFETY: the info is valid and lives through the call; the image is the device's.
            unsafe {
                let image = self.device.create_image(&info, None)?;
                Ok((image, self.device.get_image_memory_requirements(image)))
            }
        }

        /// Runs a cell: the iterations whose image copy read other bytes than the fill, and whose
        /// buffer copy did.
        fn run(&self, (flag, at, start): Cell, iterations: u32) -> Result<(u32, u32)> {
            let device = &self.device;
            let flags = match flag {
                true => vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY,
                false => vk::MemoryAllocateFlags::empty(),
            };
            let none = vk::MemoryAllocateFlags::empty();
            let readback = self.allocate(self.host, none)?;
            // SAFETY: the memory is host-visible and mapped once.
            let read = unsafe {
                let map = vk::MemoryMapFlags::empty();
                device.map_memory(readback.memory, 0, vk::WHOLE_SIZE, map)?
            };
            let long = self.allocate(self.local, flags)?;
            let (mut locals, mut hosts) = (VecDeque::new(), VecDeque::new());
            let (mut image_wrong, mut buffer_wrong) = (0, 0);
            for iteration in 0..iterations {
                locals.push_back(self.allocate(self.local, flags)?);
                let host = self.allocate(self.host, flags)?;
                self.write_pattern(&host, iteration)?;
                hosts.push_back(host);
                for kept in [&mut locals, &mut hosts] {
                    if kept.len() > KEPT {
                        kept.pop_front().into_iter().for_each(|old| self.free(old));
                    }
                }
                let (Some(host), Some(newest)) = (hosts.back(), locals.back()) else {
                    unreachable!("one of each was just made")
                };
                self.submit(|device, commands| {
                    for (to, dst_offset) in [(long.buffer, DATA), (newest.buffer, 0x2_0000)] {
                        let region = vk::BufferCopy {
                            src_offset: 0,
                            dst_offset,
                            size: PATTERN,
                        };
                        // SAFETY: both buffers are live and longer than the region.
                        unsafe { device.cmd_copy_buffer(commands, host.buffer, to, &[region]) };
                    }
                })?;
                self.clear_an_optimal_image(&long, at, iteration)?;
                let (image, buffer) = self.fill_and_read(&long, at, start, (&readback, read))?;
                image_wrong += u32::from(image);
                buffer_wrong += u32::from(buffer);
            }
            locals.into_iter().chain(hosts).for_each(|m| self.free(m));
            self.free(long);
            self.free(readback);
            Ok((image_wrong, buffer_wrong))
        }

        /// Writes `iteration`'s pattern into the first bytes of `host`.
        fn write_pattern(&self, host: &Memory, iteration: u32) -> Result<()> {
            // SAFETY: the memory is host-visible and coherent, longer than the pattern, and used
            // by nothing yet.
            unsafe {
                let map = vk::MemoryMapFlags::empty();
                let at = (self.device).map_memory(host.memory, 0, vk::WHOLE_SIZE, map)?;
                let bytes = std::slice::from_raw_parts_mut(at.cast::<u8>(), PATTERN as usize);
                for (i, byte) in bytes.iter_mut().enumerate() {
                    *byte = match (i / 32) % 4 {
                        0 => [0x78, 0x00, 0x28, 0x2d, 0x2d, 0x2d, 0x05, 0x00][i % 8],
                        1 => (i as u32).wrapping_mul(iteration + 1) as u8,
                        2 => 0,
                        _ => 0x3f,
                    };
                }
                self.device.unmap_memory(host.memory);
            }
            Ok(())
        }

        /// Binds an optimal image at `at` in `long`, where it fits there below [`DATA`], or past
        /// the pattern, clears it and destroys it.
        fn clear_an_optimal_image(&self, long: &Memory, at: u64, iteration: u32) -> Result<()> {
            let kind = OPTIMAL[iteration as usize % OPTIMAL.len()];
            let start = vk::ImageLayout::UNDEFINED;
            let (image, needs) = self.image(kind, vk::ImageTiling::OPTIMAL, start)?;
            let fits = needs.memory_type_bits & (1 << self.local) != 0
                && at.is_multiple_of(needs.alignment)
                && (at + needs.size <= DATA || at >= DATA + PATTERN);
            if fits {
                // SAFETY: the image is unbound, and the range meets its requirements.
                unsafe { self.device.bind_image_memory(image, long.memory, at)? };
                let to = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                self.submit(|device, commands| {
                    self.image_barrier(commands, image, start, to);
                    let value = vk::ClearColorValue {
                        uint32: [iteration, 0x1234_5678, 0x3f80_0000, 0xffff_ffff],
                    };
                    // SAFETY: the image is bound and in the layout named.
                    unsafe { device.cmd_clear_color_image(commands, image, to, &value, &[RANGE]) };
                })?;
            }
            // SAFETY: the submission that used it was waited on.
            unsafe { self.device.destroy_image(image, None) };
            Ok(())
        }

        /// Binds the linear image at `at` in `long`, fills its bytes through the buffer, and reads
        /// them through both into `readback`, mapped at `read`: whether the image's copy read
        /// anything but the fill, and whether the buffer's did.
        fn fill_and_read(
            &self,
            long: &Memory,
            at: u64,
            start: Start,
            (readback, read): (&Memory, *mut std::ffi::c_void),
        ) -> Result<(bool, bool)> {
            let device = &self.device;
            let general = vk::ImageLayout::GENERAL;
            let from = match start {
                Start::Undefined => vk::ImageLayout::UNDEFINED,
                Start::Preinitialized | Start::BarrierBeforeRead => vk::ImageLayout::PREINITIALIZED,
            };
            let kind = (vk::Format::R8G8B8A8_UNORM, SIDE);
            let (image, needs) = self.image(kind, vk::ImageTiling::LINEAR, from)?;
            if needs.memory_type_bits & (1 << self.local) == 0
                || !at.is_multiple_of(needs.alignment)
            {
                return Err("the device binds no linear image at the cell's offset".into());
            }
            let subresource = vk::ImageSubresource {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                ..Default::default()
            };
            // SAFETY: the image is linear, unbound, and the range meets its requirements.
            let layout = unsafe {
                device.bind_image_memory(image, long.memory, at)?;
                device.get_image_subresource_layout(image, subresource)
            };
            // The bytes the image spans, rounded up to whole words.
            let span = (layout.offset + layout.size).next_multiple_of(4);
            // SAFETY: the readback's mapping is as long as it is, and no submission uses it.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(read.cast::<u8>(), (BYTES + span) as usize)
            };
            bytes.fill(!FILL);
            self.submit(|_, commands| self.image_barrier(commands, image, from, general))?;
            self.submit(|device, commands| {
                let word = u32::from_ne_bytes([FILL; 4]);
                // SAFETY: the range lies in the buffer, at a multiple of 4.
                unsafe { device.cmd_fill_buffer(commands, long.buffer, at, span, word) };
            })?;
            self.submit(|device, commands| {
                if start == Start::BarrierBeforeRead {
                    self.image_barrier(commands, image, general, general);
                }
                let texels = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        layer_count: 1,
                        ..Default::default()
                    })
                    .image_extent(extent(SIDE))];
                let range = [vk::BufferCopy {
                    src_offset: at,
                    dst_offset: BYTES,
                    size: span,
                }];
                // SAFETY: the image is bound and in `GENERAL`, and both regions lie in the
                // readback.
                unsafe {
                    device.cmd_copy_image_to_buffer(
                        commands,
                        image,
                        general,
                        readback.buffer,
                        &texels,
                    );
                    device.cmd_copy_buffer(commands, long.buffer, readback.buffer, &range);
                }
            })?;
            // SAFETY: every submission that used it was waited on.
            unsafe { device.destroy_image(image, None) };
            let (image, buffer) = bytes.split_at(BYTES as usize);
            Ok((
                image.iter().any(|&byte| byte != FILL),
                buffer.iter().any(|&byte| byte != FILL),
            ))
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

    const RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };

    fn extent(side: u32) -> vk::Extent3D {
        vk::Extent3D {
            width: side,
            height: side,
            depth: 1,
        }
    }

    pub(crate) fn main() -> Result<ExitCode> {
        let mut args = std::env::args().skip(1);
        let mut number = |or: u32| args.next().map_or(Ok(or), |arg| arg.parse());
        let (passes, iterations) = (number(1)?, number(800)?);
        // SAFETY: the loader is the system's Vulkan loader, loaded once and kept for the process.
        let entry = unsafe { ash::Entry::load()? };
        let cells = cells();
        // Per side of the flag, without it first: the iterations, and those whose image copy and
        // whose buffer copy read other bytes.
        let mut sums = [(0, 0, 0); 2];
        for pass in 0..passes as usize {
            for turn in 0..cells.len() {
                let cell = cells[(turn + 5 * pass) % cells.len()];
                let Some(gpu) = Gpu::new(&entry, pass + turn == 0)? else {
                    return Ok(ExitCode::SUCCESS);
                };
                let (image, buffer) = gpu.run(cell, iterations)?;
                let (flag, at, start) = cell;
                println!(
                    "pass {pass}: flag {flag}, image at {at:#x}, {start:?}: of {iterations} \
                     iterations, the image's copy wrong in {image}, the buffer's in {buffer}"
                );
                let sum = &mut sums[usize::from(flag)];
                *sum = (sum.0 + iterations, sum.1 + image, sum.2 + buffer);
            }
        }
        for (flag, (iterations, image, buffer)) in [false, true].into_iter().zip(sums) {
            println!(
                "SUMMARY flag {flag}: of {iterations} iterations, the image's copy wrong in \
                 {image}, the buffer's in {buffer}"
            );
        }
        let right = sums.iter().all(|&(_, image, buffer)| image + buffer == 0);
        Ok(if right {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        })
    }
}

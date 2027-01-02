//! The kernels that unpack ASTC, ETC2 and EAC blocks into plain texels (`OwnKernel::AstcUnpack`,
//! `OwnKernel::EtcUnpack`) alone, under a device cfg on every device of the cfg's kind, whether or
//! not it samples the formats itself: over buffers of a `VkDevice` of the test's own, with every
//! feature of Vulkan 1.0 to 1.3 the device has.
//!
//! - Every footprint of ASTC, LDR and `_sRGB`, and every ETC2 and EAC format: 8,192 blocks over two
//!   slices, of ASTC seven of eight valid blocks of any mode, some void-extent and error blocks, in a
//!   level whose last row and column of blocks lie partly past its edge. Every texel is the
//!   decoder's (`AstcDecode::unpacked`, `EtcDecode::unpacked`), whose values Metal's recorded reads
//!   hold.
//! - The GPU time of a level of 4096 x 4096 texels of three footprints of ASTC and of ETC2 and EAC,
//!   unpacked and copied into an image in pieces of 16 MiB of texels, and of the unpacking alone,
//!   printed, asserting nothing of it. Run it on one device with `--run-ignored only`.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::coded_blocks::Coded;
    use crate::tests::devices_of_the_cfgs_kind;
    use ash::vk;
    use metal2vulkan::bind::AstcDecode;
    use metal2vulkan::metal::PixelFormat;
    use metal2vulkan::pipeline::{own_kernel, OwnKernel, UnpackBlock};

    /// The most bytes of texels unpacked before they are copied.
    const PIECE: u32 = 16 << 20;

    /// `count` blocks for `decode` of a xorshift64*'s from `seed`.
    fn blocks_for(decode: Coded, seed: u64, count: usize) -> Vec<u8> {
        match decode {
            Coded::Astc(decode) => blocks_of(decode, seed, count),
            // As drawn: every block is valid, and some thousands meet every mode.
            Coded::Etc(decode) => {
                let mut next = numbers(seed);
                let words = count * decode.block_bytes() as usize / 8;
                (0..words).flat_map(|_| next().to_le_bytes()).collect()
            }
        }
    }

    /// The bytes of a block, and those of a texel the kernel writes.
    fn bytes_of(decode: Coded) -> [u32; 2] {
        [decode.block_bytes(), decode.texel_bytes()]
    }

    /// A `VkDevice` of the test's own, with the kernels' pipelines.
    struct Rig<'a> {
        memory: vk::PhysicalDeviceMemoryProperties,
        /// A timestamp's nanoseconds, 0 where the queue writes none.
        period: f64,
        device: ash::Device,
        queue: vk::Queue,
        commands: vk::CommandPool,
        queries: vk::QueryPool,
        layout: vk::PipelineLayout,
        kernels: Vec<(OwnKernel, vk::ShaderModule, vk::Pipeline)>,
        name: &'a str,
    }

    struct Held {
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        bytes: *mut u8,
        len: usize,
        address: u64,
    }

    /// A box of blocks from a level's first on, and where its texels go.
    #[derive(Clone, Copy)]
    struct Boxed {
        decode: Coded,
        blocks: u64,
        texels: u64,
        extent: [u32; 2],
        slices: u32,
    }

    /// An image shaders sample, which copies fill.
    struct Sampled {
        image: vk::Image,
        memory: vk::DeviceMemory,
    }

    impl<'a> Rig<'a> {
        /// # Safety
        ///
        /// `physical` is one of `instance`'s, a Vulkan 1.3 device, and `kernels` each one's SPIR-V
        /// for it.
        unsafe fn new(
            name: &'a str,
            instance: &ash::Instance,
            physical: vk::PhysicalDevice,
            kernels: &[(OwnKernel, Vec<u32>)],
        ) -> Result<Rig<'a>, vk::Result> {
            // SAFETY (every call below): the caller's contract; the device is live, and each handle
            // passed was made from it.
            unsafe {
                let families = instance.get_physical_device_queue_family_properties(physical);
                let family = (families.iter())
                    .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .expect("a compute queue family");
                let limits = instance.get_physical_device_properties(physical).limits;
                let period = match families[family].timestamp_valid_bits {
                    0 => 0.0,
                    _ => f64::from(limits.timestamp_period),
                };
                let priorities = [1.0];
                let queues = [vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family as u32)
                    .queue_priorities(&priorities)];
                let mut vulkan11 = vk::PhysicalDeviceVulkan11Features::default();
                let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut features = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut vulkan11)
                    .push_next(&mut vulkan12)
                    .push_next(&mut vulkan13);
                instance.get_physical_device_features2(physical, &mut features);
                let info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .push_next(&mut features);
                let device = instance.create_device(physical, &info, None)?;
                let info = vk::CommandPoolCreateInfo::default().queue_family_index(family as u32);
                let commands = device.create_command_pool(&info, None)?;
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2);
                let queries = device.create_query_pool(&info, None)?;
                let push = [vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    offset: 0,
                    size: UnpackBlock::BYTES,
                }];
                let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
                let layout = device.create_pipeline_layout(&info, None)?;
                let mut made = Vec::with_capacity(kernels.len());
                for (kernel, words) in kernels {
                    let info = vk::ShaderModuleCreateInfo::default().code(words);
                    let module = device.create_shader_module(&info, None)?;
                    let stage = vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main");
                    let info = [vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)];
                    let began = std::time::Instant::now();
                    let pipeline = device
                        .create_compute_pipelines(vk::PipelineCache::null(), &info, None)
                        .map_err(|(_, error)| error)?[0];
                    println!(
                        "{name}: {kernel:?}'s pipeline in {:.1} ms",
                        began.elapsed().as_secs_f64() * 1e3
                    );
                    made.push((*kernel, module, pipeline));
                }
                Ok(Rig {
                    memory: instance.get_physical_device_memory_properties(physical),
                    period,
                    queue: device.get_device_queue(family as u32, 0),
                    device,
                    commands,
                    queries,
                    layout,
                    kernels: made,
                    name,
                })
            }
        }

        /// The first memory type of `bits` with `flags`.
        fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
            let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
            let fits = |(i, ty): (usize, &vk::MemoryType)| {
                (bits >> i & 1 == 1 && ty.property_flags.contains(flags)).then_some(i as u32)
            };
            types.iter().enumerate().find_map(fits)
        }

        /// A buffer of `len` bytes in memory with `flags`, mapped where the host sees it.
        fn buffer(&self, len: usize, flags: vk::MemoryPropertyFlags) -> Held {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let info = vk::BufferCreateInfo::default()
                .size(len as u64)
                .usage(usage);
            let device = &self.device;
            // SAFETY (every call below): the device is live, and each handle is its own.
            unsafe {
                let buffer = device.create_buffer(&info, None).expect("a buffer");
                let needs = device.get_buffer_memory_requirements(buffer);
                let mut addressed = vk::MemoryAllocateFlagsInfo::default()
                    .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let ty = self.memory_type(needs.memory_type_bits, flags);
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(ty.expect("a memory type"))
                    .push_next(&mut addressed);
                let memory = device.allocate_memory(&info, None).expect("memory");
                device.bind_buffer_memory(buffer, memory, 0).expect("bound");
                let bytes = match flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                    true => device
                        .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                        .expect("mapped")
                        .cast(),
                    false => std::ptr::null_mut(),
                };
                let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
                Held {
                    buffer,
                    memory,
                    bytes,
                    len,
                    address: device.get_buffer_device_address(&info),
                }
            }
        }

        /// A buffer the host reads and writes.
        fn host(&self, len: usize) -> Held {
            let coherent =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            self.buffer(len, coherent)
        }

        /// A buffer in the device's own memory that holds `bytes`.
        fn local(&self, bytes: &[u8]) -> Held {
            let from = self.host(bytes.len());
            // SAFETY: the memory is mapped, of the bytes' length, and no work uses it.
            unsafe { std::ptr::copy(bytes.as_ptr(), from.bytes, from.len) };
            let to = self.buffer(bytes.len(), vk::MemoryPropertyFlags::DEVICE_LOCAL);
            self.ran(|cb| {
                let copy = [vk::BufferCopy::default().size(from.len as u64)];
                let read = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)];
                let (device, none) = (&self.device, vk::DependencyFlags::empty());
                let (transfer, compute) = (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                );
                // SAFETY: the command buffer records, and both buffers hold the bytes.
                unsafe {
                    device.cmd_copy_buffer(cb, from.buffer, to.buffer, &copy);
                    device.cmd_pipeline_barrier(cb, transfer, compute, none, &read, &[], &[]);
                };
            });
            self.drop_buffer(from);
            to
        }

        /// What `record` records, run to its end.
        fn ran(&self, record: impl FnOnce(vk::CommandBuffer)) {
            let device = &self.device;
            // SAFETY (every call below): the device is live, each handle is its own, and the work
            // ends before the command buffer is freed.
            unsafe {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.commands)
                    .command_buffer_count(1);
                let cbs = device.allocate_command_buffers(&info).expect("a buffer");
                let info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                device.begin_command_buffer(cbs[0], &info).expect("begun");
                record(cbs[0]);
                device.end_command_buffer(cbs[0]).expect("ended");
                let work = [vk::SubmitInfo::default().command_buffers(&cbs)];
                (device.queue_submit(self.queue, &work, vk::Fence::null()))
                    .unwrap_or_else(|error| panic!("{}: {error}", self.name));
                (device.queue_wait_idle(self.queue))
                    .unwrap_or_else(|error| panic!("{}: {error}", self.name));
                device.free_command_buffers(self.commands, &cbs);
            }
        }

        /// An image of `extent` texels of `bytes` bytes, of the usages the runtime gives an unpacked
        /// one: an `R8G8B8A8_SRGB` or an `R16_UNORM` one.
        fn sampled(&self, extent: [u32; 2], bytes: u32) -> Sampled {
            let (format, rendered) = match bytes {
                2 => (vk::Format::R16_UNORM, vk::ImageUsageFlags::empty()),
                _ => (
                    vk::Format::R8G8B8A8_SRGB,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                ),
            };
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: extent[0],
                    height: extent[1],
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | rendered,
                );
            let device = &self.device;
            // SAFETY (every call below): the device is live, and each handle is its own.
            unsafe {
                let image = device.create_image(&info, None).expect("an image");
                let needs = device.get_image_memory_requirements(image);
                let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
                let ty = self.memory_type(needs.memory_type_bits, local);
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(ty.expect("a memory type"));
                let memory = device.allocate_memory(&info, None).expect("memory");
                device.bind_image_memory(image, memory, 0).expect("bound");
                Sampled { image, memory }
            }
        }

        /// Records the unpacking of `of`, whose blocks and texels lie in tight rows and slices.
        fn dispatch(&self, cb: vk::CommandBuffer, of: Boxed) {
            let (device, decode) = (&self.device, of.decode);
            let [w, h] = of.extent;
            let ([width, height], [block, texel]) = (decode.block_extent(), bytes_of(decode));
            let count = [w.div_ceil(width), h.div_ceil(height)];
            let row = block * count[0];
            let srgb = matches!(decode, Coded::Astc(decode) if decode.srgb);
            let of_kernel = (self.kernels.iter()).find(|(kernel, ..)| *kernel == decode.kernel());
            let &(_, _, pipeline) = of_kernel.expect("the decode's kernel");
            let mut push = [0; UnpackBlock::BYTES as usize];
            let mut put = |at: u32, bytes: &[u8]| {
                push[at as usize..][..bytes.len()].copy_from_slice(bytes);
            };
            put(UnpackBlock::BLOCKS_AT, &of.blocks.to_le_bytes());
            put(UnpackBlock::TEXELS_AT, &of.texels.to_le_bytes());
            for (at, word) in [
                (UnpackBlock::ROW_AT, row),
                (UnpackBlock::SLICE_AT, row * count[1]),
                (UnpackBlock::TEXEL_ROW_AT, texel * w),
                (UnpackBlock::TEXEL_SLICE_AT, texel * w * h),
                (UnpackBlock::COUNT_AT, count[0]),
                (UnpackBlock::COUNT_AT + 4, count[1]),
                (UnpackBlock::EXTENT_AT, w),
                (UnpackBlock::EXTENT_AT + 4, h),
                (UnpackBlock::FOOTPRINT_AT, width),
                (UnpackBlock::FOOTPRINT_AT + 4, height),
                (UnpackBlock::SRGB_AT, u32::from(srgb)),
            ] {
                put(at, &word.to_le_bytes());
            }
            let group = UnpackBlock::GROUP;
            let [across, down] = count.map(|n| n.div_ceil(group));
            let stage = vk::ShaderStageFlags::COMPUTE;
            // SAFETY: the command buffer records, the pipeline is of the layout, and the addresses
            // are those of buffers that hold the blocks and the texels.
            unsafe {
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                device.cmd_push_constants(cb, self.layout, stage, 0, &push);
                device.cmd_dispatch(cb, across, down, of.slices);
            }
        }

        /// A barrier of memory between two stages and their accesses.
        fn barrier(
            &self,
            cb: vk::CommandBuffer,
            from: (vk::PipelineStageFlags, vk::AccessFlags),
            to: (vk::PipelineStageFlags, vk::AccessFlags),
        ) {
            let memory = [vk::MemoryBarrier::default()
                .src_access_mask(from.1)
                .dst_access_mask(to.1)];
            let none = vk::DependencyFlags::empty();
            // SAFETY: the command buffer records.
            unsafe {
                (self.device).cmd_pipeline_barrier(cb, from.0, to.0, none, &memory, &[], &[]);
            }
        }

        /// The nanoseconds of what `record` records.
        fn timed(&self, record: impl FnOnce(vk::CommandBuffer)) -> f64 {
            let device = &self.device;
            // SAFETY (every call below): the device is live, each handle is its own, and the work
            // that writes the two times has ended before they are read.
            unsafe {
                self.ran(|cb| {
                    device.cmd_reset_query_pool(cb, self.queries, 0, 2);
                    let begin = vk::PipelineStageFlags::TOP_OF_PIPE;
                    device.cmd_write_timestamp(cb, begin, self.queries, 0);
                    record(cb);
                    let end = vk::PipelineStageFlags::BOTTOM_OF_PIPE;
                    device.cmd_write_timestamp(cb, end, self.queries, 1);
                });
                let mut times = [0u64; 2];
                let flags = vk::QueryResultFlags::TYPE_64;
                (device.get_query_pool_results(self.queries, 0, &mut times, flags))
                    .expect("the times");
                times[1].saturating_sub(times[0]) as f64 * self.period
            }
        }

        /// Records the unpacking of `of`, one slice, in pieces of [`PIECE`] at most at its texels'
        /// address, the start of `passing`, each copied into `image` where one is given.
        fn unpack_in_pieces(
            &self,
            cb: vk::CommandBuffer,
            of: Boxed,
            passing: &Held,
            image: Option<&Sampled>,
        ) {
            let device = &self.device;
            let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
            let transfer = vk::PipelineStageFlags::TRANSFER;
            let written = (compute, vk::AccessFlags::SHADER_WRITE);
            let [w, h] = of.extent;
            let ([bw, bh], [block, texel]) = (of.decode.block_extent(), bytes_of(of.decode));
            let rows = PIECE / (texel * w * bh);
            let general = vk::ImageLayout::GENERAL;
            if let Some(Sampled { image, .. }) = image {
                let whole = [vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .new_layout(general)
                    .image(*image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    )];
                let none = vk::DependencyFlags::empty();
                // SAFETY: the command buffer records, and nothing uses the image before.
                unsafe {
                    device.cmd_pipeline_barrier(cb, compute, transfer, none, &[], &[], &whole);
                }
            }
            for first in (0..h.div_ceil(bh)).step_by(rows as usize) {
                let top = first * bh;
                let high = (rows * bh).min(h - top);
                let row = block * w.div_ceil(bw);
                let piece = Boxed {
                    blocks: of.blocks + u64::from(first) * u64::from(row),
                    extent: [w, high],
                    ..of
                };
                self.dispatch(cb, piece);
                let Some(Sampled { image, .. }) = image else {
                    self.barrier(cb, written, written);
                    continue;
                };
                self.barrier(cb, written, (transfer, vk::AccessFlags::TRANSFER_READ));
                let copy = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D {
                        x: 0,
                        y: top as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: high,
                        depth: 1,
                    });
                // SAFETY: the command buffer records, the piece's texels lie in the buffer, and its
                // rows in the image.
                unsafe {
                    device.cmd_copy_buffer_to_image(cb, passing.buffer, *image, general, &[copy]);
                }
                self.barrier(cb, (transfer, vk::AccessFlags::TRANSFER_READ), written);
            }
        }

        fn drop_buffer(&self, held: Held) {
            // SAFETY: the device is live, and no work that uses the buffer is pending.
            unsafe {
                self.device.destroy_buffer(held.buffer, None);
                self.device.free_memory(held.memory, None);
            }
        }

        fn drop_image(&self, held: Sampled) {
            // SAFETY: as [`Rig::drop_buffer`], of the image.
            unsafe {
                self.device.destroy_image(held.image, None);
                self.device.free_memory(held.memory, None);
            }
        }
    }

    impl Drop for Rig<'_> {
        fn drop(&mut self) {
            let device = &self.device;
            // SAFETY: no work is pending, and nothing made from the device outlives it.
            unsafe {
                for &(_, module, pipeline) in &self.kernels {
                    device.destroy_pipeline(pipeline, None);
                    device.destroy_shader_module(module, None);
                }
                device.destroy_pipeline_layout(self.layout, None);
                device.destroy_query_pool(self.queries, None);
                device.destroy_command_pool(self.commands, None);
                device.destroy_device(None);
            }
        }
    }

    /// Numbers of a xorshift64* from `seed`.
    fn numbers(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed | 1;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
    }

    /// `count` blocks of a xorshift64*'s from `seed` for `decode`: of each eight, one as it was
    /// drawn, one a void-extent block, and six drawn until one is no error block.
    fn blocks_of(decode: AstcDecode, seed: u64, count: usize) -> Vec<u8> {
        let mut next = numbers(seed);
        let (magenta, size) = ([0xFF, 0, 0xFF, 0xFF], [decode.width, decode.height, 1]);
        let mut out = Vec::with_capacity(16 * count);
        for i in 0..count {
            out.extend(loop {
                let (mut low, high) = (next(), next());
                if i % 8 == 1 {
                    low = low & !0xFFF | 0xDFC;
                }
                if i % 16 == 1 {
                    low |= ((1 << 52) - 1) << 12;
                }
                let block = (u128::from(high) << 64 | u128::from(low)).to_le_bytes();
                let texels = || decode.unpacked(&block, size);
                if i % 8 < 2 || texels().as_chunks::<4>().0.iter().any(|t| *t != magenta) {
                    break block;
                }
            });
        }
        out
    }

    /// `work` on a rig of every device of the cfg's kind.
    fn each_rig(work: impl Fn(&str, &Rig<'_>)) {
        let instance = crate::tests::validation::instance(&[]);
        let (_, vk_instance) = instance.raw();
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let mut asked: Vec<OwnKernel> = Vec::new();
        for kernel in PixelFormat::ALL.iter().filter_map(|&pf| Coded::of(pf)) {
            if !asked.contains(&kernel.kernel()) {
                asked.push(kernel.kernel());
            }
        }
        for (name, physical) in devices {
            let kernels: Vec<(OwnKernel, Vec<u32>)> = {
                let device = crate::Device::new(&physical, crate::DeviceOptions::default())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let profile = device.core().translator.profile();
                let made = asked.iter().map(|&kernel| {
                    let words = own_kernel(kernel, profile);
                    (
                        kernel,
                        words.unwrap_or_else(|error| panic!("{name}: {kernel:?}: {error}")),
                    )
                });
                made.collect()
            };
            // SAFETY: the physical device is the instance's, on the runtime's floor, and the words
            // are the kernels' for it.
            let rig = unsafe { Rig::new(&name, vk_instance, physical.raw(), &kernels) }
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            work(&name, &rig);
        }
    }

    #[test]
    fn every_device_unpacks_each_format_as_the_decoder_does() {
        each_rig(|name, rig| {
            let mut held = Vec::new();
            for (pf, decode) in PixelFormat::ALL
                .iter()
                .filter_map(|&pf| Coded::of(pf).map(|decode| (pf, decode)))
            {
                let ([width, height], [size, bytes]) = (decode.block_extent(), bytes_of(decode));
                let blocks = blocks_for(decode, 31 * pf as u64, 2 * 64 * 64);
                let extent = [64 * width - 3, 64 * height - 1];
                let from = rig.host(blocks.len());
                // SAFETY: the memory is mapped, of the blocks' length, and no work uses it.
                unsafe { std::ptr::copy(blocks.as_ptr(), from.bytes, from.len) };
                let texels = rig.host((2 * bytes * extent[0] * extent[1]) as usize);
                rig.ran(|cb| {
                    let of = Boxed {
                        decode,
                        blocks: from.address,
                        texels: texels.address,
                        extent,
                        slices: 2,
                    };
                    rig.dispatch(cb, of);
                    let written = (
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_WRITE,
                    );
                    let read = (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
                    rig.barrier(cb, written, read);
                });
                // SAFETY: the memory is mapped, of that length, and the work that wrote it is done.
                let got = unsafe { std::slice::from_raw_parts(texels.bytes, texels.len) };
                let want = decode.unpacked(&blocks, [extent[0], extent[1], 2]);
                let [size, bytes] = [size, bytes].map(|bytes| bytes as usize);
                let texel = |of: &[u8], i: usize| of[bytes * i..][..bytes].to_vec();
                let count = want.len() / bytes;
                let wrong = (0..count).filter(|&i| texel(got, i) != texel(&want, i));
                let wrong: Vec<usize> = wrong.collect();
                if let Some(&i) = wrong.first() {
                    let (x, y) = (i as u32 % extent[0], i as u32 / extent[0]);
                    let (z, y) = (y / extent[1], y % extent[1]);
                    let at = (z * 64 + y / height) * 64 + x / width;
                    let block = &blocks[size * at as usize..][..size];
                    panic!(
                        "{name}: {pf:?}: {} of {count} texels, the first ({x}, {y}) of slice {z}, \
                         block {block:02x?}: {:?} for {:?}",
                        wrong.len(),
                        texel(got, i),
                        texel(&want, i)
                    );
                }
                held.push(format!("{pf:?}"));
                rig.drop_buffer(texels);
                rig.drop_buffer(from);
            }
            assert_eq!(held.len(), 32 + 10, "{name}: {held:?}");
            println!("{name}: as the decoder: {}", held.join(" "));
        });
    }

    #[test]
    #[ignore = "prints GPU times; run it on one device with --run-ignored only"]
    fn time_the_unpacking_of_a_level() {
        const RUNS: usize = 15;
        each_rig(|name, rig| {
            for pf in [
                PixelFormat::ASTC4x4SRGB,
                PixelFormat::ASTC8x8SRGB,
                PixelFormat::ASTC8x8LDR,
                PixelFormat::ASTC12x12SRGB,
                PixelFormat::ETC2RGB8,
                PixelFormat::ETC2RGB8A1,
                PixelFormat::EACRGBA8,
                PixelFormat::EACR11Unorm,
                PixelFormat::EACRG11Snorm,
            ] {
                let decode = Coded::of(pf).expect("a format of blocks");
                let ([width, height], [size, bytes]) = (decode.block_extent(), bytes_of(decode));
                let extent = [4096_u32, 4096];
                let count = extent[0].div_ceil(width) * extent[1].div_ceil(height);
                // Blocks of every mode beside one another, and each of some valid ones alone, as an
                // ordinary picture has them nearly.
                let mixed = blocks_for(decode, 7, 4096);
                let one = |n: usize| &mixed[n * size as usize..][..size as usize];
                let ones = (2..7).map(|n| ("one block", one(n)));
                for (kind, some) in [("any mode", mixed.as_slice())].into_iter().chain(ones) {
                    let len = (size * count) as usize;
                    let blocks: Vec<u8> = some.iter().copied().cycle().take(len).collect();
                    let from = rig.local(&blocks);
                    let passing = PIECE as usize;
                    let passing = rig.buffer(passing, vk::MemoryPropertyFlags::DEVICE_LOCAL);
                    let image = rig.sampled(extent, bytes);
                    let of = Boxed {
                        decode,
                        blocks: from.address,
                        texels: passing.address,
                        extent,
                        slices: 1,
                    };
                    let times = |image: Option<&Sampled>| {
                        let mut times: Vec<f64> = (0..RUNS)
                            .map(|_| rig.timed(|cb| rig.unpack_in_pieces(cb, of, &passing, image)))
                            .collect();
                        times.sort_by(f64::total_cmp);
                        [times[RUNS / 2], times[0], times[RUNS - 1]].map(|t| t / 1e6 / 16.0)
                    };
                    let [alone, ..] = times(None);
                    let [whole, least, most] = times(Some(&image));
                    println!(
                        "{name}: {pf:?}, {kind}: {whole:.3} ms a megatexel ({least:.3} to \
                         {most:.3}), {alone:.3} without the copies"
                    );
                    rig.drop_image(image);
                    rig.drop_buffer(passing);
                    rig.drop_buffer(from);
                }
            }
        });
    }
}

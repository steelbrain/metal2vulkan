//! A minimal repro for bytes that draws read as words of a storage buffer and as texels of a linear
//! image over the same memory: two reads, for which Vulkan asks no barrier, and one of the two can
//! come out in another order. Linux alone: it loads the system's Vulkan loader and takes the first
//! physical device the loader lists. Its shaders are `shaders.rs`, SPIR-V words with their GLSL.
//!
//! ```text
//! words_beside_texels_repro
//! ```
//!
//! 1,024 words, each its own value, lie in host-visible, host-coherent memory at 256 places. At each a
//! storage buffer and a linear `R8G8B8A8_UNORM` image, rows 256 bytes apart, in the general layout,
//! are bound to them. Nothing writes them after the host did. `W` is a draw whose fragments read
//! words of the buffer, `V` one whose vertices fetch texels of the image, `F` one whose fragments
//! do; `|` ends the rendering and begins another, a barrier between them of the target's writes
//! alone, and `B` does the same with a barrier from shader reads to shader reads too. For each order
//! it prints how many of 2,560 command buffers read a wrong word, and how many texels were wrong,
//! and exits 1 where any was.
//!
//! Read at Mesa 26.3.2 (RADV), wrong command buffers and then wrong texels of 655,360, two runs or
//! three of each card:
//!
//! | | RX 550 | Radeon 780M | RX 7900 XTX |
//! |---|---|---|---|
//! | `WV` | 217 to 255; 520 to 824 | 106 to 147; 96 to 240 | 0; 896 to 1,088 |
//! | `VW` | 320; 0 | 119 to 129; 0 | 0; 0 |
//! | `W|V` | 0; 0 | 0; 2,000 to 2,560 | 0; 0 |
//! | `V|W` | 0; 0 | 110 to 130; 0 | 31 to 36; 0 |
//! | `FW` | 2,409 to 2,523 | 0 | 0 |
//! | `W`, `WF`, `WBV`, `VBW` | 0; 0 | 0; 0 | 0; 0 |
//!
//! lavapipe reads all right.

#[cfg(target_os = "linux")]
mod shaders;

#[cfg(target_os = "linux")]
fn main() -> std::process::ExitCode {
    match repro::run() {
        Ok(true) => std::process::ExitCode::SUCCESS,
        Ok(false) => std::process::ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::from(2)
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn main() -> std::process::ExitCode {
    eprintln!("words_beside_texels_repro runs on Linux alone");
    std::process::ExitCode::from(2)
}

#[cfg(target_os = "linux")]
mod repro {
    use super::shaders::{FULL_VERT, TEXELS_FRAG, TEXELS_VERT, WORDS_FRAG};
    use ash::vk;

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    /// The target's sides, the words of a place, the words from one row of the image to the next,
    /// the first word a fragment reads, the places, how far apart they lie, and the runs at each.
    const SIDE: u32 = 16;
    const WORDS: usize = 1024;
    const ROW: u32 = 64;
    const FIRST: usize = 470;
    const PLACES: usize = 256;
    const APART: u64 = 4096 + 256;
    const RUNS: usize = 10;
    const ORDERS: [&str; 9] = ["W", "WV", "VW", "FW", "WF", "W|V", "V|W", "WBV", "VBW"];

    const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    );
    const RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;

    struct Gpu {
        device: ash::Device,
        queue: vk::Queue,
        memory: vk::PhysicalDeviceMemoryProperties,
        pool: vk::CommandPool,
        command: vk::CommandBuffer,
        layout: vk::PipelineLayout,
    }

    impl Gpu {
        fn allocate(
            &self,
            size: u64,
            types: u32,
            want: vk::MemoryPropertyFlags,
        ) -> Result<vk::DeviceMemory> {
            let index = (self.memory.memory_types_as_slice().iter().enumerate())
                .position(|(i, t)| types & 1 << i != 0 && t.property_flags.contains(want))
                .ok_or("no memory type")?;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(index as u32);
            // SAFETY: the type is one the resources take, and the memory lives to process exit.
            Ok(unsafe { self.device.allocate_memory(&info, None)? })
        }

        fn buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<vk::Buffer> {
            let info = vk::BufferCreateInfo::default().size(size).usage(usage);
            // SAFETY: the info lives through the call.
            Ok(unsafe { self.device.create_buffer(&info, None)? })
        }

        fn image(
            &self,
            (width, format): (u32, vk::Format),
            linear: bool,
            usage: vk::ImageUsageFlags,
        ) -> Result<vk::Image> {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width,
                    height: SIDE,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage);
            let info = match linear {
                true => info
                    .tiling(vk::ImageTiling::LINEAR)
                    .initial_layout(vk::ImageLayout::PREINITIALIZED),
                false => info,
            };
            // SAFETY: the info lives through the call.
            Ok(unsafe { self.device.create_image(&info, None)? })
        }

        fn view(&self, image: vk::Image, format: vk::Format) -> Result<vk::ImageView> {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(RANGE);
            // SAFETY: the image has the format, one level and one layer.
            Ok(unsafe { self.device.create_image_view(&info, None)? })
        }

        /// A pipeline of triangles into the target, or of points that write no fragment where
        /// `fragment` is none.
        fn pipeline(&self, vertex: &[u32], fragment: Option<&[u32]>) -> Result<vk::Pipeline> {
            let mut stages = Vec::new();
            for (stage, code) in [
                (vk::ShaderStageFlags::VERTEX, Some(vertex)),
                (vk::ShaderStageFlags::FRAGMENT, fragment),
            ] {
                if let Some(code) = code {
                    let info = vk::ShaderModuleCreateInfo::default().code(code);
                    // SAFETY: the words are a valid module's.
                    let module = unsafe { self.device.create_shader_module(&info, None)? };
                    stages.push(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(stage)
                            .module(module)
                            .name(c"main"),
                    );
                }
            }
            let input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly =
                vk::PipelineInputAssemblyStateCreateInfo::default().topology(match fragment {
                    Some(_) => vk::PrimitiveTopology::TRIANGLE_LIST,
                    None => vk::PrimitiveTopology::POINT_LIST,
                });
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blends = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
            let states = [
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
            ];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
            let formats = [vk::Format::R32_UINT];
            let mut rendering =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(self.layout)
                .push_next(&mut rendering);
            // SAFETY: every structure the info points to lives through the call.
            let made = unsafe {
                (self.device).create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            };
            Ok(made.map_err(|(_, error)| error)?[0])
        }

        fn barrier(
            &self,
            from: (vk::PipelineStageFlags2, vk::AccessFlags2),
            to: (vk::PipelineStageFlags2, vk::AccessFlags2),
        ) {
            let barriers = [vk::MemoryBarrier2::default()
                .src_stage_mask(from.0)
                .src_access_mask(from.1)
                .dst_stage_mask(to.0)
                .dst_access_mask(to.1)];
            let info = vk::DependencyInfo::default().memory_barriers(&barriers);
            // SAFETY: the command buffer records outside a rendering.
            unsafe { (self.device).cmd_pipeline_barrier2(self.command, &info) };
        }

        fn to_general(&self, image: vk::Image, from: vk::ImageLayout) {
            let all = vk::PipelineStageFlags2::ALL_COMMANDS;
            let barriers = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(all)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(all)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .old_layout(from)
                .new_layout(GENERAL)
                .image(image)
                .subresource_range(RANGE)];
            let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            // SAFETY: as `barrier`; the image is bound and in the layout named.
            unsafe { (self.device).cmd_pipeline_barrier2(self.command, &info) };
        }

        fn begin(&self) -> Result<()> {
            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: the pool's one command buffer is idle.
            unsafe {
                (self.device).reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
                self.device.begin_command_buffer(self.command, &info)?;
            }
            Ok(())
        }

        fn run(&self) -> Result<()> {
            let commands = [self.command];
            let info = vk::SubmitInfo::default().command_buffers(&commands);
            // SAFETY: the command buffer records, and the queue is waited for.
            unsafe {
                self.device.end_command_buffer(self.command)?;
                (self.device).queue_submit(self.queue, &[info], vk::Fence::null())?;
                self.device.queue_wait_idle(self.queue)?;
            }
            Ok(())
        }
    }

    fn open() -> Result<(Gpu, vk::DescriptorSetLayout)> {
        // SAFETY: the system's loader, and the objects made through it, live to process exit; each
        // info, and what it points to, lives through its call.
        unsafe {
            let loader = ash::Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let info = vk::InstanceCreateInfo::default().application_info(&app);
            let instance = loader.create_instance(&info, None)?;
            let phys = *(instance.enumerate_physical_devices()?.first()).ok_or("no device")?;
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            instance.get_physical_device_properties2(phys, &mut props);
            let props = props.properties;
            println!(
                "device {}, driver {} {}",
                props.device_name_as_c_str()?.to_string_lossy(),
                driver.driver_name_as_c_str()?.to_string_lossy(),
                driver.driver_info_as_c_str()?.to_string_lossy()
            );
            if props.api_version < vk::API_VERSION_1_3 {
                return Err("the device is below Vulkan 1.3".into());
            }
            let family = (instance
                .get_physical_device_queue_family_properties(phys)
                .iter())
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .ok_or("no graphics queue")? as u32;
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.0])];
            let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .dynamic_rendering(true);
            let features =
                vk::PhysicalDeviceFeatures::default().vertex_pipeline_stores_and_atomics(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_features(&features)
                .push_next(&mut vulkan13);
            let device = instance.create_device(phys, &info, None)?;
            let queue = device.get_device_queue(family, 0);
            let info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
            let pool = device.create_command_pool(&info, None)?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let command = device.allocate_command_buffers(&info)?[0];
            let (vertex, fragment) = (vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT);
            let image = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
            let buffer = vk::DescriptorType::STORAGE_BUFFER;
            let bindings = [
                (image, vertex | fragment),
                (buffer, fragment),
                (buffer, vertex),
            ];
            let bindings: Vec<_> = (bindings.into_iter().zip(0..))
                .map(|((ty, stages), binding)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding)
                        .descriptor_type(ty)
                        .descriptor_count(1)
                        .stage_flags(stages)
                })
                .collect();
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let sets = [device.create_descriptor_set_layout(&info, None)?];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
            let layout = device.create_pipeline_layout(&info, None)?;
            let gpu = Gpu {
                queue,
                memory: instance.get_physical_device_memory_properties(phys),
                pool,
                command,
                layout,
                device,
            };
            Ok((gpu, sets[0]))
        }
    }

    pub(crate) fn run() -> Result<bool> {
        let (gpu, set_layout) = open()?;
        let d = &gpu.device;
        let texels = vk::Format::R8G8B8A8_UNORM;
        let rows = |image| {
            let whole = vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::COLOR);
            // SAFETY: a linear image of one level and layer.
            unsafe { d.get_image_subresource_layout(image, whole) }
        };
        // 16 texels wide where the driver puts such rows 256 bytes apart, else 64.
        let narrow = gpu.image((SIDE, texels), true, vk::ImageUsageFlags::SAMPLED)?;
        let width = match rows(narrow).row_pitch == u64::from(4 * ROW) {
            true => SIDE,
            false => ROW,
        };
        let mut places = Vec::new();
        for _ in 0..PLACES {
            places.push((
                gpu.buffer(4 * WORDS as u64, vk::BufferUsageFlags::STORAGE_BUFFER)?,
                gpu.image((width, texels), true, vk::ImageUsageFlags::SAMPLED)?,
            ));
        }
        let laid = rows(places[0].1);
        if laid.row_pitch != u64::from(4 * ROW) || laid.offset != 0 {
            return Err("the driver lays the image otherwise".into());
        }
        // SAFETY: both live; every place is made alike.
        let (of_buffer, of_image) = unsafe {
            (
                d.get_buffer_memory_requirements(places[0].0),
                d.get_image_memory_requirements(places[0].1),
            )
        };
        if !APART.is_multiple_of(of_buffer.alignment)
            || !APART.is_multiple_of(of_image.alignment)
            || of_image.size.max(of_buffer.size) > APART
        {
            return Err("the places do not fit".into());
        }
        let types = of_buffer.memory_type_bits & of_image.memory_type_bits;
        let shared = gpu.allocate(PLACES as u64 * APART, types, HOST)?;
        let value = |i: usize| (i as u32 + 1).wrapping_mul(0x9e37_79b1);
        let out = gpu.buffer(
            4096,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let target_format = vk::Format::R32_UINT;
        let target = gpu.image(
            (SIDE, target_format),
            false,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        // SAFETY: every resource is bound once, inside memory of a type it takes; the mapped ranges
        // are written and read while no work uses them.
        let read = unsafe {
            let mapped = d.map_memory(shared, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            for (at, &(buffer, image)) in places.iter().enumerate() {
                let at = at as u64 * APART;
                d.bind_buffer_memory(buffer, shared, at)?;
                d.bind_image_memory(image, shared, at)?;
                let words = mapped.cast::<u8>().add(at as usize).cast::<u32>();
                for i in 0..WORDS {
                    words.add(i).write(value(i));
                }
            }
            let needs = d.get_image_memory_requirements(target);
            let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            let memory = gpu.allocate(needs.size, needs.memory_type_bits, local)?;
            d.bind_image_memory(target, memory, 0)?;
            let needs = d.get_buffer_memory_requirements(out);
            let memory = gpu.allocate(needs.size, needs.memory_type_bits, HOST)?;
            d.bind_buffer_memory(out, memory, 0)?;
            (d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?).cast::<u32>()
        };
        let mut sets = Vec::new();
        gpu.begin()?;
        // SAFETY: each info lives through its call, and each set is written before its use.
        unsafe {
            let count = PLACES as u32;
            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(count),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(2 * count),
            ];
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(count)
                .pool_sizes(&sizes);
            let pool = d.create_descriptor_pool(&info, None)?;
            let sampler = d.create_sampler(&vk::SamplerCreateInfo::default(), None)?;
            for &(buffer, image) in &places {
                let layouts = [set_layout];
                let info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts);
                let set = d.allocate_descriptor_sets(&info)?[0];
                let images = [vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(gpu.view(image, texels)?)
                    .image_layout(GENERAL)];
                let whole = |buffer| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .range(vk::WHOLE_SIZE)]
                };
                let (words, outs) = (whole(buffer), whole(out));
                let write = |binding| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding)
                };
                let ty = vk::DescriptorType::STORAGE_BUFFER;
                let writes = [
                    (write(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER))
                        .image_info(&images),
                    write(1).descriptor_type(ty).buffer_info(&words),
                    write(2).descriptor_type(ty).buffer_info(&outs),
                ];
                d.update_descriptor_sets(&writes, &[]);
                gpu.to_general(image, vk::ImageLayout::PREINITIALIZED);
                sets.push(set);
            }
        }
        gpu.to_general(target, vk::ImageLayout::UNDEFINED);
        gpu.run()?;
        let words = gpu.pipeline(FULL_VERT, Some(WORDS_FRAG))?;
        let vertices = gpu.pipeline(TEXELS_VERT, None)?;
        let fragments = gpu.pipeline(FULL_VERT, Some(TEXELS_FRAG))?;
        let colors = [vk::RenderingAttachmentInfo::default()
            .image_view(gpu.view(target, target_format)?)
            .image_layout(GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D::default().extent(vk::Extent2D {
            width: SIDE,
            height: SIDE,
        });
        let rendering = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&colors);
        let viewport = vk::Viewport::default()
            .width(SIDE as f32)
            .height(SIDE as f32)
            .max_depth(1.0);
        let (all, bind) = (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::PipelineBindPoint::GRAPHICS,
        );
        let target_out = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
        let writes = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
        let shaders =
            vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        let reads = vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::SHADER_STORAGE_READ;
        let c = gpu.command;
        let pixels = (SIDE * SIDE) as usize;
        let texel_at = |i: usize| i / SIDE as usize * ROW as usize + i % SIDE as usize;
        let mut right = true;
        for order in ORDERS {
            let (mut wrong, mut wrong_texels) = (0, 0);
            for &set in &sets {
                for _ in 0..RUNS {
                    gpu.begin()?;
                    // SAFETY: the pipelines, the set, the target and the buffers live to process
                    // exit, and every draw records inside the rendering.
                    unsafe {
                        read.write_bytes(0, 1024);
                        d.cmd_bind_descriptor_sets(c, bind, gpu.layout, 0, &[set], &[]);
                        d.cmd_set_viewport(c, 0, &[viewport]);
                        d.cmd_set_scissor(c, 0, &[area]);
                        d.cmd_begin_rendering(c, &rendering);
                        for step in order.bytes() {
                            if matches!(step, b'|' | b'B') {
                                d.cmd_end_rendering(c);
                                let loads = writes | vk::AccessFlags2::COLOR_ATTACHMENT_READ;
                                gpu.barrier((target_out, writes), (target_out, loads));
                                if step == b'B' {
                                    gpu.barrier((shaders, reads), (shaders, reads));
                                }
                                d.cmd_begin_rendering(c, &rendering);
                                continue;
                            }
                            let pipeline = match step {
                                b'W' => words,
                                b'V' => vertices,
                                _ => fragments,
                            };
                            d.cmd_bind_pipeline(c, bind, pipeline);
                            d.cmd_set_rasterizer_discard_enable(c, step == b'V');
                            match step {
                                b'V' => d.cmd_draw(c, SIDE, SIDE, 0, 0),
                                _ => d.cmd_draw(c, 3, 1, 0, 0),
                            }
                        }
                        d.cmd_end_rendering(c);
                        let copies = vk::PipelineStageFlags2::COPY;
                        let from = vk::AccessFlags2::TRANSFER_READ;
                        gpu.barrier((target_out, writes), (copies, from));
                        let region = vk::BufferImageCopy::default()
                            .image_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .layer_count(1),
                            )
                            .image_extent(vk::Extent3D {
                                width: SIDE,
                                height: SIDE,
                                depth: 1,
                            });
                        d.cmd_copy_image_to_buffer(c, target, GENERAL, out, &[region]);
                        let host = vk::PipelineStageFlags2::HOST;
                        gpu.barrier(
                            (all, vk::AccessFlags2::MEMORY_WRITE),
                            (host, vk::AccessFlags2::HOST_READ),
                        );
                    }
                    gpu.run()?;
                    // The words the target holds, and behind them the texels the vertices stored.
                    // SAFETY: the buffer is mapped, holds 1,024 words, and no work uses it.
                    let got: Vec<u32> = (0..2 * pixels)
                        .map(|i| unsafe { read.add(i).read() })
                        .collect();
                    let last = |i: usize| match order.ends_with('F') {
                        true => value(texel_at(i)),
                        false => value(FIRST + i),
                    };
                    wrong += usize::from((0..pixels).any(|i| got[i] != last(i)));
                    if order.contains('V') {
                        let stored = |&i: &usize| got[pixels + i] != value(texel_at(i));
                        wrong_texels += (0..pixels).filter(stored).count();
                    }
                }
            }
            let runs = PLACES * RUNS;
            println!("{order:4} {wrong:5} of {runs} command buffers wrong, {wrong_texels} texels");
            right &= wrong == 0 && wrong_texels == 0;
        }
        Ok(right)
    }
}

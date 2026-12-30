//! A minimal repro for a blended draw that blends over what its target held before the unblended
//! draw ahead of it. Three draws cover the same pixels of a colour target of one sample with no
//! barrier between them: a blended one, an unblended one, a blended one. Vulkan orders the three at
//! each pixel, and asks for no barrier. Where the first still runs, the last can miss what the
//! second stored, at a few texels. The first may be of an earlier rendering, into another target;
//! and the second may be a driver's own, by which it clears a small target. Linux alone: it loads
//! the system's Vulkan loader. Its shaders are `shaders.rs`, SPIR-V words with their GLSL.
//!
//! ```text
//! lost_clear_repro [DEVICE] [STEPS]
//! ```
//!
//! Two `B8G8R8A8_UNORM` targets, made once. A step records one command buffer, waits for it, and
//! compares every texel of both with `source + clear * (1 - source alpha)`; the source's colour,
//! which the fragment samples, is another in each step. 4 ms pass between two steps, so that the
//! GPU stands at a low clock: with none between them hardly a texel is lost. The forms:
//!
//! - `clears`: a rendering into each target, `loadOp` `CLEAR` and one blended draw, a rectangle
//!   that leaves out the outermost texels. Clear and draw of the second follow the draw of the
//!   first;
//! - `clears, barrier`: an execution barrier between the two renderings, from colour attachment
//!   output to colour attachment output. They share no attachment, so Vulkan asks for none;
//! - `clears, first unblended`: the first rendering's draw stores its colour as it is;
//! - `draws`: a rendering into each target, each a clear, the rectangle, an unblended triangle over
//!   the whole target of the clear's colour, which a push constant holds, and the rectangle;
//! - `draws, ONE and ZERO`: the triangle blends by those factors, which stores the same.
//!
//! It prints how many of 200 steps left a wrong texel in either target, and exits 1 where any did.
//! Read at Mesa 26.3.2 (RADV) on a Radeon 780M, 100 steps each: `clears` loses texels of the second
//! target in every step at 8 and 16 texels a side and in 99 at 42x30, `draws` of the first target
//! in every step at each size; the others none. On lavapipe none does. In a C program of the same
//! draws the barrier left 2 of 32,000 steps wrong at 8 texels a side.
//!
//! The driver shades a draw whose fragment shader takes nothing that varies between fragments, as
//! the clear and the triangle here, 2x2 pixels at a time. With that turned off
//! (`RADV_DEBUG=novrsflatshading`) the C program lost none in either form, nor the triangle where
//! its fragment shader declares the coverage mask as an input it does not read, for which the
//! driver leaves the rate alone.
//!
//! The diagonal the rectangle's two triangles share matters in this program. The texels lost lie by
//! it, and it runs from the target's top left to its bottom right, as the viewport puts clip
//! space's up at the top; from the bottom left to the top right nothing is lost here. That is no
//! rule: another program lost texels with that other diagonal.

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
    eprintln!("lost_clear_repro runs on Linux alone");
    std::process::ExitCode::from(2)
}

#[cfg(target_os = "linux")]
mod repro {
    use super::shaders::{PLAIN_FRAG, RECTANGLE_VERT, SAMPLED_FRAG, WHOLE_VERT};
    use ash::vk;

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    const FORMAT: vk::Format = vk::Format::B8G8R8A8_UNORM;
    const SOURCE_FORMAT: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
    const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;
    const GRAPHICS: vk::PipelineBindPoint = vk::PipelineBindPoint::GRAPHICS;
    const CLEAR: [f32; 4] = [0.0, 0.125, 0.25, 1.0];
    const SOURCES: [[f32; 4]; 2] = [[0.5, 0.0, 0.0, 0.5], [0.0, 0.5, 0.25, 0.5]];
    const SIZES: [[u32; 2]; 3] = [[8, 8], [16, 16], [42, 30]];

    #[derive(Clone, Copy, PartialEq)]
    enum Form {
        Clears,
        ClearsBarrier,
        ClearsFirstUnblended,
        Draws,
        DrawsOneZero,
    }

    const FORMS: [(Form, &str); 5] = [
        (Form::Clears, "clears"),
        (Form::ClearsBarrier, "clears, barrier"),
        (Form::ClearsFirstUnblended, "clears, first unblended"),
        (Form::Draws, "draws"),
        (Form::DrawsOneZero, "draws, ONE and ZERO"),
    ];

    fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    struct Gpu {
        /// The loader, whose library the device's calls are in.
        _loader: ash::Entry,
        device: ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        command: vk::CommandBuffer,
        fence: vk::Fence,
        layout: vk::PipelineLayout,
    }

    /// The pipelines of one size of target.
    struct Pipelines {
        blended: vk::Pipeline,
        stored: vk::Pipeline,
        whole: vk::Pipeline,
        whole_one_zero: vk::Pipeline,
    }

    impl Gpu {
        fn allocate(
            &self,
            needs: vk::MemoryRequirements,
            size: u64,
            wanted: vk::MemoryPropertyFlags,
        ) -> Result<vk::DeviceMemory> {
            let types = self.memory.memory_types_as_slice();
            let index = (0u32..)
                .zip(types)
                .find(|(at, t)| {
                    needs.memory_type_bits >> at & 1 == 1 && t.property_flags.contains(wanted)
                })
                .ok_or("no such memory type")?
                .0;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(index);
            // SAFETY: the memory lives to the process's exit.
            Ok(unsafe { self.device.allocate_memory(&info, None)? })
        }

        /// A buffer the host sees, and its bytes.
        fn buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, *mut u8)> {
            let info = vk::BufferCreateInfo::default().size(size).usage(usage);
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            // SAFETY: a buffer of memory of its own, mapped once and to the process's exit.
            unsafe {
                let buffer = self.device.create_buffer(&info, None)?;
                let needs = self.device.get_buffer_memory_requirements(buffer);
                let memory = self.allocate(needs, needs.size, host)?;
                self.device.bind_buffer_memory(buffer, memory, 0)?;
                let whole = vk::WHOLE_SIZE;
                let bytes =
                    (self.device).map_memory(memory, 0, whole, vk::MemoryMapFlags::empty())?;
                Ok((buffer, bytes.cast()))
            }
        }

        fn image(
            &self,
            format: vk::Format,
            [width, height]: [u32; 2],
            usage: vk::ImageUsageFlags,
        ) -> Result<vk::Image> {
            let info = vk::ImageCreateInfo::default()
                .format(format)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .image_type(vk::ImageType::TYPE_2D)
                .array_layers(1)
                .mip_levels(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage);
            // SAFETY: the info is whole.
            Ok(unsafe { self.device.create_image(&info, None)? })
        }

        /// `image` bound to `memory` at `offset` and moved to the general layout, and its view.
        fn placed(
            &self,
            image: vk::Image,
            format: vk::Format,
            (memory, offset): (vk::DeviceMemory, u64),
        ) -> Result<vk::ImageView> {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .format(format)
                .view_type(vk::ImageViewType::TYPE_2D)
                .subresource_range(range());
            let all = vk::PipelineStageFlags2::ALL_COMMANDS;
            let moves = [vk::ImageMemoryBarrier2::default()
                .image(image)
                .subresource_range(range())
                .new_layout(GENERAL)
                .src_stage_mask(all)
                .dst_stage_mask(all)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            let moved = vk::DependencyInfo::default().image_memory_barriers(&moves);
            // SAFETY: the memory holds the image there, and is bound before the view is made.
            unsafe {
                self.device.bind_image_memory(image, memory, offset)?;
                let view = self.device.create_image_view(&info, None)?;
                self.begin()?;
                self.device.cmd_pipeline_barrier2(self.command, &moved);
                self.submit()?;
                Ok(view)
            }
        }

        fn begin(&self) -> Result<()> {
            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: the last submission was waited for.
            unsafe { self.device.begin_command_buffer(self.command, &info)? };
            Ok(())
        }

        fn submit(&self) -> Result<()> {
            let commands = [self.command];
            let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
            // SAFETY: the command buffer records, and what it uses lives to the process's exit.
            unsafe {
                self.device.end_command_buffer(self.command)?;
                self.device.queue_submit(self.queue, &submits, self.fence)?;
                self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
                self.device.reset_fences(&[self.fence])?;
            }
            Ok(())
        }

        fn barrier(&self, stages: vk::PipelineStageFlags2, writes: bool) {
            let mut every = vk::MemoryBarrier2::default()
                .src_stage_mask(stages)
                .dst_stage_mask(stages);
            if writes {
                every.src_access_mask = vk::AccessFlags2::MEMORY_WRITE;
                every.dst_access_mask =
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            }
            let every = [every];
            let info = vk::DependencyInfo::default().memory_barriers(&every);
            // SAFETY: the command buffer records outside a rendering.
            unsafe { self.device.cmd_pipeline_barrier2(self.command, &info) };
        }

        fn barrier_of_everything(&self) {
            self.barrier(vk::PipelineStageFlags2::ALL_COMMANDS, true);
        }

        /// A pipeline of `shaders` into a target of `size` that weighs the target by `under`, or
        /// stores its colour as it is.
        fn pipeline(
            &self,
            shaders: [&[u32]; 2],
            [width, height]: [u32; 2],
            under: Option<vk::BlendFactor>,
        ) -> Result<vk::Pipeline> {
            let mut modules = [vk::ShaderModule::null(); 2];
            for (module, code) in modules.iter_mut().zip(shaders) {
                let info = vk::ShaderModuleCreateInfo::default().code(code);
                // SAFETY: the words are a valid module's.
                *module = unsafe { self.device.create_shader_module(&info, None)? };
            }
            let stages = [
                (vk::ShaderStageFlags::VERTEX, modules[0]),
                (vk::ShaderStageFlags::FRAGMENT, modules[1]),
            ]
            .map(|(stage, module)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(c"main")
            });
            let input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            // Clip space's up at the top, for the rectangle's diagonal (the head says why).
            let viewports = [vk::Viewport {
                y: height as f32,
                width: width as f32,
                height: -(height as f32),
                max_depth: 1.0,
                ..Default::default()
            }];
            let scissors = [area([width, height])];
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewports)
                .scissors(&scissors);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let under_or_zero = under.unwrap_or(vk::BlendFactor::ZERO);
            let states = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(under.is_some())
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(under_or_zero)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(under_or_zero)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&states);
            let formats = [FORMAT];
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
                .layout(self.layout)
                .push_next(&mut rendering);
            let cache = vk::PipelineCache::null();
            // SAFETY: every state is given, and dynamic rendering is enabled.
            let made = unsafe { self.device.create_graphics_pipelines(cache, &[info], None) };
            Ok(made.map_err(|(_, error)| error)?[0])
        }

        fn draw(&self, pipeline: vk::Pipeline, set: vk::DescriptorSet, vertices: u32) {
            let (d, c) = (&self.device, self.command);
            // SAFETY: the command buffer records in a rendering of the pipeline's format; the set
            // and the pushed bytes are the layout's.
            unsafe {
                d.cmd_bind_pipeline(c, GRAPHICS, pipeline);
                d.cmd_bind_descriptor_sets(c, GRAPHICS, self.layout, 0, &[set], &[]);
                let color = CLEAR.map(f32::to_le_bytes);
                let stages = vk::ShaderStageFlags::FRAGMENT;
                d.cmd_push_constants(c, self.layout, stages, 0, color.as_flattened());
                d.cmd_draw(c, vertices, 1, 0, 0);
            }
        }

        /// The two renderings of `form`, whose last blended draws take their colour from `sets[0]`.
        fn record(
            &self,
            form: Form,
            (views, size): (&[vk::ImageView; 2], [u32; 2]),
            pipelines: &Pipelines,
            sets: [vk::DescriptorSet; 2],
        ) {
            for (at, &view) in views.iter().enumerate() {
                if at == 1 && form == Form::ClearsBarrier {
                    self.barrier(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, false);
                }
                let attachment = [vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue { float32: CLEAR },
                    })];
                let info = vk::RenderingInfo::default()
                    .render_area(area(size))
                    .layer_count(1)
                    .color_attachments(&attachment);
                // SAFETY: the view is of the rendering's size, in the layout it names.
                unsafe { self.device.cmd_begin_rendering(self.command, &info) };
                if let Form::Draws | Form::DrawsOneZero = form {
                    self.draw(pipelines.blended, sets[1], 6);
                    let whole = match form {
                        Form::Draws => pipelines.whole,
                        _ => pipelines.whole_one_zero,
                    };
                    self.draw(whole, sets[0], 3);
                }
                let stores = at == 0 && form == Form::ClearsFirstUnblended;
                let last = if stores {
                    pipelines.stored
                } else {
                    pipelines.blended
                };
                self.draw(last, sets[0], 6);
                // SAFETY: the rendering is open.
                unsafe { self.device.cmd_end_rendering(self.command) };
            }
            self.barrier_of_everything();
        }
    }

    fn area([width, height]: [u32; 2]) -> vk::Rect2D {
        vk::Rect2D::default().extent(vk::Extent2D { width, height })
    }

    fn device(index: usize) -> Result<Gpu> {
        // SAFETY: the system's loader lives as long as the `Gpu`, the objects made through it to
        // the process's exit, and the structures each call takes through the call.
        unsafe {
            let loader = ash::Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let info = vk::InstanceCreateInfo::default().application_info(&app);
            let instance = loader.create_instance(&info, None)?;
            let all = instance.enumerate_physical_devices()?;
            let physical = *all.get(index).ok_or("no such device")?;
            let properties = instance.get_physical_device_properties(physical);
            println!(
                "{} driver {:#010x}",
                properties.device_name_as_c_str()?.to_string_lossy(),
                properties.driver_version
            );
            let families = instance.get_physical_device_queue_family_properties(physical);
            let family = (0u32..)
                .zip(&families)
                .find(|(_, of)| of.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or("no graphics queue")?
                .0;
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.0])];
            let mut features = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .push_next(&mut features);
            let device = instance.create_device(physical, &info, None)?;
            let pool = vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(device.create_command_pool(&pool, None)?)
                .command_buffer_count(1);
            Ok(Gpu {
                _loader: loader,
                memory: instance.get_physical_device_memory_properties(physical),
                queue: device.get_device_queue(family, 0),
                command: device.allocate_command_buffers(&info)?[0],
                fence: device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                layout: vk::PipelineLayout::null(),
                device,
            })
        }
    }

    /// A set for each source's colour, with the rectangle's corners in `corners`, and their layout.
    fn sets(
        gpu: &Gpu,
        corners: vk::Buffer,
    ) -> Result<([vk::DescriptorSet; 2], vk::DescriptorSetLayout)> {
        let d = &gpu.device;
        let sampled = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let stored = vk::DescriptorType::STORAGE_BUFFER;
        let bindings = [
            (0, sampled, vk::ShaderStageFlags::FRAGMENT),
            (1, stored, vk::ShaderStageFlags::VERTEX),
        ]
        .map(|(binding, of, stages)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(of)
                .descriptor_count(1)
                .stage_flags(stages)
        });
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let sizes = [sampled, stored]
            .map(|of| vk::DescriptorPoolSize::default().ty(of).descriptor_count(2));
        let pool = vk::DescriptorPoolCreateInfo::default()
            .max_sets(2)
            .pool_sizes(&sizes);
        // SAFETY: every object is the device's and lives to the process's exit; the sets are
        // written before a command buffer binds them.
        unsafe {
            let layout = d.create_descriptor_set_layout(&info, None)?;
            let layouts = [layout; 2];
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(d.create_descriptor_pool(&pool, None)?)
                .set_layouts(&layouts);
            let sets = d.allocate_descriptor_sets(&info)?;
            let sampler = d.create_sampler(&vk::SamplerCreateInfo::default(), None)?;
            for (&set, color) in sets.iter().zip(SOURCES) {
                let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
                let image = gpu.image(SOURCE_FORMAT, [8, 8], usage)?;
                let needs = d.get_image_memory_requirements(image);
                let own = vk::MemoryPropertyFlags::DEVICE_LOCAL;
                let memory = gpu.allocate(needs, needs.size, own)?;
                let view = gpu.placed(image, SOURCE_FORMAT, (memory, 0))?;
                gpu.begin()?;
                let color = vk::ClearColorValue { float32: color };
                d.cmd_clear_color_image(gpu.command, image, GENERAL, &color, &[range()]);
                gpu.barrier_of_everything();
                gpu.submit()?;
                let images = [vk::DescriptorImageInfo {
                    sampler,
                    image_view: view,
                    image_layout: GENERAL,
                }];
                let buffers = [vk::DescriptorBufferInfo {
                    buffer: corners,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                }];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(sampled)
                        .image_info(&images),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(stored)
                        .buffer_info(&buffers),
                ];
                d.update_descriptor_sets(&writes, &[]);
            }
            Ok(([sets[0], sets[1]], layout))
        }
    }

    /// The texels of `bytes`, `B8G8R8A8_UNORM` of a target of `size`, that are not colour `source`
    /// over the clear within the rectangle, or the clear outside it: how many, and the first.
    fn wrong(
        bytes: &[u8],
        [width, height]: [u32; 2],
        (source, stores): ([f32; 4], bool),
    ) -> (usize, Option<[u32; 2]>) {
        let (mut count, mut first) = (0, None);
        for (at, texel) in (0u32..).zip(bytes.as_chunks::<4>().0) {
            let (x, y) = (at % width, at / width);
            let inside = (1..width - 1).contains(&x) && (1..height - 1).contains(&y);
            let got = [texel[2], texel[1], texel[0], texel[3]].map(|byte| f32::from(byte) / 255.0);
            let under = if stores { 0.0 } else { 1.0 - source[3] };
            let off = (0..4).any(|c| {
                let want = match inside {
                    true => source[c] + CLEAR[c] * under,
                    false => CLEAR[c],
                };
                (got[c] - want).abs() > 0.02
            });
            if off {
                count += 1;
                first.get_or_insert([x, y]);
            }
        }
        (count, first)
    }

    pub fn run() -> Result<bool> {
        let mut arguments = std::env::args().skip(1);
        let index = arguments.next().map_or(Ok(0), |at| at.parse())?;
        let steps: usize = arguments.next().map_or(Ok(200), |steps| steps.parse())?;
        let mut gpu = device(index)?;
        let (corner_buffer, corners) = gpu.buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let (sets, set_layout) = sets(&gpu, corner_buffer)?;
        let layouts = [set_layout];
        let pushed = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .size(16)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&pushed);
        // SAFETY: the set layout is the device's.
        gpu.layout = unsafe { gpu.device.create_pipeline_layout(&info, None)? };
        let gpu = &gpu;
        let mut right = true;
        for size in SIZES {
            let [width, height] = size;
            let bytes = u64::from(width * height * 4);
            // Texels whole: the rectangle's edges lie on theirs.
            let [x, y] = size.map(|side| 1.0 - 2.0 / side as f32);
            let rectangle = [-x, -y, x, y].map(f32::to_le_bytes);
            // SAFETY: the buffer holds 16 bytes, and nothing runs.
            unsafe { corners.copy_from(rectangle.as_flattened().as_ptr(), 16) };
            let (read_buffer, read) = gpu.buffer(2 * bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
            // The two targets in one block of memory, the second below the first.
            let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
            let targets = [
                gpu.image(FORMAT, size, usage)?,
                gpu.image(FORMAT, size, usage)?,
            ];
            // SAFETY: the image is the device's.
            let needs = unsafe { gpu.device.get_image_memory_requirements(targets[0]) };
            let apart = needs.size.next_multiple_of(needs.alignment);
            let own = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            let block = gpu.allocate(needs, 2 * apart, own)?;
            let views = [
                gpu.placed(targets[0], FORMAT, (block, apart))?,
                gpu.placed(targets[1], FORMAT, (block, 0))?,
            ];
            let over = Some(vk::BlendFactor::ONE_MINUS_SRC_ALPHA);
            let rectangle = [RECTANGLE_VERT, SAMPLED_FRAG];
            let whole = [WHOLE_VERT, PLAIN_FRAG];
            let pipelines = Pipelines {
                blended: gpu.pipeline(rectangle, size, over)?,
                stored: gpu.pipeline(rectangle, size, None)?,
                whole: gpu.pipeline(whole, size, None)?,
                whole_one_zero: gpu.pipeline(whole, size, Some(vk::BlendFactor::ZERO))?,
            };
            for (form, name) in FORMS {
                let (mut lost, mut shown) = ([0; 2], None);
                for step in 0..steps {
                    std::thread::sleep(std::time::Duration::from_millis(4));
                    let now = step % 2;
                    gpu.begin()?;
                    gpu.record(form, (&views, size), &pipelines, [sets[now], sets[1 - now]]);
                    gpu.submit()?;
                    gpu.begin()?;
                    for (at, target) in (0u64..).zip(targets) {
                        let copy = [vk::BufferImageCopy::default()
                            .buffer_offset(at * bytes)
                            .image_extent(vk::Extent3D {
                                width,
                                height,
                                depth: 1,
                            })
                            .image_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .layer_count(1),
                            )];
                        // SAFETY: the target is in the general layout and the buffer holds both.
                        unsafe {
                            gpu.device.cmd_copy_image_to_buffer(
                                gpu.command,
                                target,
                                GENERAL,
                                read_buffer,
                                &copy,
                            )
                        };
                    }
                    gpu.barrier_of_everything();
                    gpu.submit()?;
                    // SAFETY: the copy was waited for, and nothing writes the buffer meanwhile.
                    let texels = unsafe { std::slice::from_raw_parts(read, 2 * bytes as usize) };
                    for (at, texels) in texels.chunks(bytes as usize).enumerate() {
                        let stores = at == 0 && form == Form::ClearsFirstUnblended;
                        let (count, first) = wrong(texels, size, (SOURCES[now], stores));
                        lost[at] += usize::from(count > 0);
                        shown = shown.or(first.map(|texel| (at, texel)));
                    }
                }
                let texel = shown.map_or(String::new(), |(at, [x, y])| {
                    format!(", the first at ({x}, {y}) of target {at}")
                });
                println!(
                    "{width}x{height} {name}: wrong in {} and {} of {steps} steps{texel}",
                    lost[0], lost[1]
                );
                right &= lost == [0; 2];
            }
        }
        Ok(right)
    }
}

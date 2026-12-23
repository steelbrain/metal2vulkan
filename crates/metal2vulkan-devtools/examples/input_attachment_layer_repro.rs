//! A minimal repro for an input attachment read at layer 0 by the fragments of every layer, in a
//! layered framebuffer without multiview, on Linux and Windows. It loads the system's Vulkan
//! loader and runs on every physical device with `shaderOutputLayer` and `geometryShader`, which
//! a fragment function's `gl_Layer` takes.
//!
//! One subpass renders two layers. Its input attachment holds 1 in layer 0 and 2 in layer 1, and
//! one draw of two instances covers each layer by an instance of its own (`gl_Layer` =
//! `gl_InstanceIndex`). Each fragment writes what `subpassLoad` reads, and `gl_Layer` beside it.
//! Vulkan reads an input attachment "at the fragment's (xf, yf) framebuffer coordinates and layer"
//! (vkspec 1.4.366, `VkSubpassDescription`), so layer 0 should read 1 and layer 1 should read 2.
//! It prints each layer's wrong texels and exits 1 where there is one.
//!
//! llvmpipe under lavapipe (Mesa 26.2.4) reads 1 in both layers, with `gl_Layer` right in both. By
//! Mesa's source it reads at the view index, which is 0 without multiview
//! (`try_lower_input_load`,
//! src/gallium/frontends/lavapipe/lvp_nir_lower_input_attachments.c). An RTX 5080 Laptop GPU under
//! NVIDIA 615.71.09 reads both right.

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    Ok(match repro::main()? {
        true => std::process::ExitCode::SUCCESS,
        false => std::process::ExitCode::FAILURE,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("input_attachment_layer_repro runs on Linux and Windows alone");
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    const SIDE: u32 = 16;
    const LAYERS: u32 = 2;
    const TEXELS: usize = (SIDE * SIDE) as usize;
    /// What the input attachment holds, and what the draw writes.
    const HELD: vk::Format = vk::Format::R32_UINT;
    const WRITTEN: vk::Format = vk::Format::R32G32_UINT;
    const READ: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    const DRAWN: vk::ImageLayout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    const SOURCE: vk::ImageLayout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
    const TARGET: vk::ImageLayout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;

    /// ```glsl
    /// #version 460
    /// #extension GL_ARB_shader_viewport_layer_array : require
    /// void main() {
    ///     vec2 p = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0);
    ///     gl_Position = vec4(p, 0.0, 1.0);
    ///     gl_Layer = gl_InstanceIndex;
    /// }
    /// ```
    const LAYER_VERT: [u32; 253] = [
        0x07230203, 0x00010500, 0x0008000b, 0x0000002d, 0x00000000, 0x00020011, 0x00000001,
        0x00020011, 0x00000045, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
        0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0009000f, 0x00000000, 0x00000004,
        0x6e69616d, 0x00000000, 0x0000000c, 0x0000001f, 0x0000002a, 0x0000002b, 0x00040047,
        0x0000000c, 0x0000000b, 0x0000002a, 0x00030047, 0x0000001d, 0x00000002, 0x00050048,
        0x0000001d, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000001d, 0x00000001,
        0x0000000b, 0x00000001, 0x00050048, 0x0000001d, 0x00000002, 0x0000000b, 0x00000003,
        0x00050048, 0x0000001d, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000002a,
        0x0000000b, 0x00000009, 0x00040047, 0x0000002b, 0x0000000b, 0x0000002b, 0x00020013,
        0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
        0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007,
        0x00000007, 0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x00040020, 0x0000000b,
        0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b,
        0x0000000a, 0x0000000e, 0x00000001, 0x00020014, 0x0000000f, 0x0004002b, 0x00000006,
        0x00000011, 0x40400000, 0x0004002b, 0x00000006, 0x00000012, 0xbf800000, 0x0004002b,
        0x0000000a, 0x00000015, 0x00000002, 0x00040017, 0x00000019, 0x00000006, 0x00000004,
        0x00040015, 0x0000001a, 0x00000020, 0x00000000, 0x0004002b, 0x0000001a, 0x0000001b,
        0x00000001, 0x0004001c, 0x0000001c, 0x00000006, 0x0000001b, 0x0006001e, 0x0000001d,
        0x00000019, 0x00000006, 0x0000001c, 0x0000001c, 0x00040020, 0x0000001e, 0x00000003,
        0x0000001d, 0x0004003b, 0x0000001e, 0x0000001f, 0x00000003, 0x0004002b, 0x0000000a,
        0x00000020, 0x00000000, 0x0004002b, 0x00000006, 0x00000022, 0x00000000, 0x0004002b,
        0x00000006, 0x00000023, 0x3f800000, 0x00040020, 0x00000027, 0x00000003, 0x00000019,
        0x00040020, 0x00000029, 0x00000003, 0x0000000a, 0x0004003b, 0x00000029, 0x0000002a,
        0x00000003, 0x0004003b, 0x0000000b, 0x0000002b, 0x00000001, 0x00050036, 0x00000002,
        0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000008,
        0x00000009, 0x00000007, 0x0004003d, 0x0000000a, 0x0000000d, 0x0000000c, 0x000500aa,
        0x0000000f, 0x00000010, 0x0000000d, 0x0000000e, 0x000600a9, 0x00000006, 0x00000013,
        0x00000010, 0x00000011, 0x00000012, 0x0004003d, 0x0000000a, 0x00000014, 0x0000000c,
        0x000500aa, 0x0000000f, 0x00000016, 0x00000014, 0x00000015, 0x000600a9, 0x00000006,
        0x00000017, 0x00000016, 0x00000011, 0x00000012, 0x00050050, 0x00000007, 0x00000018,
        0x00000013, 0x00000017, 0x0003003e, 0x00000009, 0x00000018, 0x0004003d, 0x00000007,
        0x00000021, 0x00000009, 0x00050051, 0x00000006, 0x00000024, 0x00000021, 0x00000000,
        0x00050051, 0x00000006, 0x00000025, 0x00000021, 0x00000001, 0x00070050, 0x00000019,
        0x00000026, 0x00000024, 0x00000025, 0x00000022, 0x00000023, 0x00050041, 0x00000027,
        0x00000028, 0x0000001f, 0x00000020, 0x0003003e, 0x00000028, 0x00000026, 0x0004003d,
        0x0000000a, 0x0000002c, 0x0000002b, 0x0003003e, 0x0000002a, 0x0000002c, 0x000100fd,
        0x00010038,
    ];

    /// ```glsl
    /// #version 460
    /// layout(input_attachment_index = 0, set = 0, binding = 0) uniform usubpassInput before;
    /// layout(location = 0) out uvec2 color;
    /// void main() { color = uvec2(subpassLoad(before).r, gl_Layer); }
    /// ```
    const READ_FRAG: [u32; 165] = [
        0x07230203, 0x00010500, 0x0008000b, 0x0000001b, 0x00000000, 0x00020011, 0x00000001,
        0x00020011, 0x00000002, 0x00020011, 0x00000028, 0x0006000b, 0x00000001, 0x4c534c47,
        0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f,
        0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00000017,
        0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000,
        0x00040047, 0x0000000c, 0x00000021, 0x00000000, 0x00040047, 0x0000000c, 0x00000022,
        0x00000000, 0x00040047, 0x0000000c, 0x0000002b, 0x00000000, 0x00040047, 0x00000017,
        0x0000000b, 0x00000009, 0x00030047, 0x00000017, 0x0000000e, 0x00020013, 0x00000002,
        0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
        0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000003,
        0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00090019, 0x0000000a,
        0x00000006, 0x00000006, 0x00000000, 0x00000000, 0x00000000, 0x00000002, 0x00000000,
        0x00040020, 0x0000000b, 0x00000000, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c,
        0x00000000, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e,
        0x0000000f, 0x00000000, 0x00040017, 0x00000010, 0x0000000e, 0x00000002, 0x0005002c,
        0x00000010, 0x00000011, 0x0000000f, 0x0000000f, 0x00040017, 0x00000012, 0x00000006,
        0x00000004, 0x0004002b, 0x00000006, 0x00000014, 0x00000000, 0x00040020, 0x00000016,
        0x00000001, 0x0000000e, 0x0004003b, 0x00000016, 0x00000017, 0x00000001, 0x00050036,
        0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d,
        0x0000000a, 0x0000000d, 0x0000000c, 0x00060062, 0x00000012, 0x00000013, 0x0000000d,
        0x00000011, 0x00002000, 0x00050051, 0x00000006, 0x00000015, 0x00000013, 0x00000000,
        0x0004003d, 0x0000000e, 0x00000018, 0x00000017, 0x0004007c, 0x00000006, 0x00000019,
        0x00000018, 0x00050050, 0x00000007, 0x0000001a, 0x00000015, 0x00000019, 0x0003003e,
        0x00000009, 0x0000001a, 0x000100fd, 0x00010038,
    ];

    fn range(first: u32, count: u32) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .base_array_layer(first)
            .layer_count(count)
    }

    struct Gpu {
        device: ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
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

        /// An image of two layers and a view of both.
        fn layered(
            &self,
            format: vk::Format,
            usage: vk::ImageUsageFlags,
        ) -> Result<(vk::Image, vk::ImageView)> {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: SIDE,
                    height: SIDE,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(LAYERS)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage);
            // SAFETY: Vulkan requires each format's usage here of every device.
            unsafe {
                let image = self.device.create_image(&info, None)?;
                let needs = self.device.get_image_memory_requirements(image);
                let memory = self.allocate(needs, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                self.device.bind_image_memory(image, memory, 0)?;
                let info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                    .format(format)
                    .subresource_range(range(0, LAYERS));
                Ok((image, self.device.create_image_view(&info, None)?))
            }
        }

        /// One subpass that reads attachment 0 as its input and writes attachment 1.
        fn pass(&self) -> Result<vk::RenderPass> {
            let attachments = [
                vk::AttachmentDescription::default()
                    .format(HELD)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(READ)
                    .final_layout(READ),
                vk::AttachmentDescription::default()
                    .format(WRITTEN)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .final_layout(SOURCE),
            ];
            let input = [vk::AttachmentReference::default().layout(READ)];
            let color = [vk::AttachmentReference::default()
                .attachment(1)
                .layout(DRAWN)];
            let subpass = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .input_attachments(&input)
                .color_attachments(&color)];
            let after = [vk::SubpassDependency::default()
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            let info = vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpass)
                .dependencies(&after);
            // SAFETY: the infos live through the call.
            Ok(unsafe { self.device.create_render_pass(&info, None)? })
        }

        fn pipeline(
            &self,
            pass: vk::RenderPass,
            layout: vk::PipelineLayout,
        ) -> Result<vk::Pipeline> {
            let module = |code| {
                let info = vk::ShaderModuleCreateInfo::default().code(code);
                // SAFETY: the words are valid SPIR-V.
                unsafe { self.device.create_shader_module(&info, None) }
            };
            let stages = [
                (vk::ShaderStageFlags::VERTEX, module(&LAYER_VERT)?),
                (vk::ShaderStageFlags::FRAGMENT, module(&READ_FRAG)?),
            ]
            .map(|(stage, module)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(c"main")
            });
            let vertices = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewports = [vk::Viewport {
                width: SIDE as f32,
                height: SIDE as f32,
                max_depth: 1.0,
                ..Default::default()
            }];
            let scissors = [WHOLE];
            let area = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewports)
                .scissors(&scissors);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let masks = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&masks);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertices)
                .input_assembly_state(&assembly)
                .viewport_state(&area)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .color_blend_state(&blend)
                .layout(layout)
                .render_pass(pass);
            // SAFETY: the infos live through the call.
            let made = unsafe {
                (self.device).create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            };
            Ok(made.map_err(|(_, error)| error)?[0])
        }

        /// The pipeline's layout, and its set, which holds `view` as the input attachment.
        fn bound(&self, view: vk::ImageView) -> Result<(vk::PipelineLayout, vk::DescriptorSet)> {
            let device = &self.device;
            let ty = vk::DescriptorType::INPUT_ATTACHMENT;
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let sizes = [vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)];
            let image = [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(READ)];
            // SAFETY: the infos live through their calls, and the view is the device's.
            unsafe {
                let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
                let layouts = [device.create_descriptor_set_layout(&info, None)?];
                let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
                let layout = device.create_pipeline_layout(&info, None)?;
                let info = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes);
                let info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(device.create_descriptor_pool(&info, None)?)
                    .set_layouts(&layouts);
                let set = device.allocate_descriptor_sets(&info)?[0];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(ty)
                    .image_info(&image);
                device.update_descriptor_sets(&[write], &[]);
                Ok((layout, set))
            }
        }
    }

    const WHOLE: vk::Rect2D = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: SIDE,
            height: SIDE,
        },
    };

    /// Whether every texel of both layers reads its own on `physical`; none where it lacks a
    /// feature the shaders take.
    fn run(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Option<bool>> {
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        let mut twelve = vk::PhysicalDeviceVulkan12Features::default();
        let mut offered = vk::PhysicalDeviceFeatures2::default().push_next(&mut twelve);
        // SAFETY: `physical` is `instance`'s, of Vulkan 1.2 (`main`), and the chains live through
        // the calls.
        unsafe {
            instance.get_physical_device_properties2(physical, &mut properties);
            instance.get_physical_device_features2(physical, &mut offered);
        }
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
        let geometry = offered.features.geometry_shader == vk::TRUE;
        if !geometry || twelve.shader_output_layer != vk::TRUE {
            println!("  skipped: no geometryShader or no shaderOutputLayer");
            return Ok(None);
        }
        // Queue family 0 is taken to run graphics.
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let core = vk::PhysicalDeviceFeatures::default().geometry_shader(true);
        let mut twelve = vk::PhysicalDeviceVulkan12Features::default().shader_output_layer(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&core)
            .push_next(&mut twelve);
        // SAFETY: the device offers the features; what is made lives until the process ends.
        let gpu = unsafe {
            Gpu {
                device: instance.create_device(physical, &info, None)?,
                memory: instance.get_physical_device_memory_properties(physical),
            }
        };
        let device = &gpu.device;
        let (held, input) = gpu.layered(
            HELD,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::INPUT_ATTACHMENT,
        )?;
        let (written, color) = gpu.layered(
            WRITTEN,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let pass = gpu.pass()?;
        let (layout, set) = gpu.bound(input)?;
        let pipeline = gpu.pipeline(pass, layout)?;
        let views = [input, color];
        let framebuffer = vk::FramebufferCreateInfo::default()
            .render_pass(pass)
            .attachments(&views)
            .width(SIDE)
            .height(SIDE)
            .layers(LAYERS);
        let bytes = vk::BufferCreateInfo::default()
            .size(u64::from(LAYERS) * TEXELS as u64 * 8)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        let moved = |from, into, before, after| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(before)
                .dst_access_mask(after)
                .old_layout(from)
                .new_layout(into)
                .image(held)
                .subresource_range(range(0, LAYERS))
        };
        let (none, transfer) = (vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE);
        let filled = moved(vk::ImageLayout::UNDEFINED, TARGET, none, transfer);
        let input_read = vk::AccessFlags::INPUT_ATTACHMENT_READ;
        let readable = moved(TARGET, READ, transfer, input_read);
        let host = vk::MemoryBarrier::default()
            .src_access_mask(transfer)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        let whole = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(LAYERS),
            )
            .image_extent(vk::Extent3D {
                width: SIDE,
                height: SIDE,
                depth: 1,
            });
        // SAFETY: the infos live through their calls, each image is in the layout its command
        // names, the buffer holds both layers, and the queue is waited for before it is read.
        let words = unsafe {
            let framebuffer = device.create_framebuffer(&framebuffer, None)?;
            let bytes = device.create_buffer(&bytes, None)?;
            let coherent =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let memory = gpu.allocate(device.get_buffer_memory_requirements(bytes), coherent)?;
            device.bind_buffer_memory(bytes, memory, 0)?;
            let flags = vk::MemoryMapFlags::empty();
            let read = device.map_memory(memory, 0, vk::WHOLE_SIZE, flags)?;
            let pool = device.create_command_pool(&Default::default(), None)?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let command = device.allocate_command_buffers(&info)?[0];
            device.begin_command_buffer(command, &Default::default())?;
            let barrier = |from, to, memory: &[_], images: &[_]| {
                let none = vk::DependencyFlags::empty();
                device.cmd_pipeline_barrier(command, from, to, none, memory, &[], images);
            };
            let (top, copies) = (
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
            );
            barrier(top, copies, &[], &[filled]);
            for layer in 0..LAYERS {
                let value = vk::ClearColorValue {
                    uint32: [layer + 1, 0, 0, 0],
                };
                let one = [range(layer, 1)];
                device.cmd_clear_color_image(command, held, TARGET, &value, &one);
            }
            let fragment = vk::PipelineStageFlags::FRAGMENT_SHADER;
            barrier(copies, fragment, &[], &[readable]);
            let clears = [vk::ClearValue::default(); 2];
            let begin = vk::RenderPassBeginInfo::default()
                .render_pass(pass)
                .framebuffer(framebuffer)
                .render_area(WHOLE)
                .clear_values(&clears);
            let graphics = vk::PipelineBindPoint::GRAPHICS;
            device.cmd_begin_render_pass(command, &begin, vk::SubpassContents::INLINE);
            device.cmd_bind_pipeline(command, graphics, pipeline);
            device.cmd_bind_descriptor_sets(command, graphics, layout, 0, &[set], &[]);
            device.cmd_draw(command, 3, LAYERS, 0, 0);
            device.cmd_end_render_pass(command);
            device.cmd_copy_image_to_buffer(command, written, SOURCE, bytes, &[whole]);
            barrier(copies, vk::PipelineStageFlags::HOST, &[host], &[]);
            device.end_command_buffer(command)?;
            let commands = [command];
            let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
            let queue = device.get_device_queue(0, 0);
            device.queue_submit(queue, &submit, vk::Fence::null())?;
            device.queue_wait_idle(queue)?;
            std::slice::from_raw_parts(read.cast::<[u32; 2]>(), LAYERS as usize * TEXELS)
        };
        let mut right = true;
        for (layer, texels) in (0u32..).zip(words.as_chunks::<TEXELS>().0) {
            let wrong = (texels.iter())
                .filter(|&&texel| texel != [layer + 1, layer])
                .count();
            let [read, own] = texels[0];
            println!(
                "  layer {layer}: read {read}, held {}, gl_Layer {own}: {wrong} of {TEXELS} texels \
                 wrong",
                layer + 1
            );
            right &= wrong == 0;
        }
        Ok(Some(right))
    }

    /// Runs every device, and answers whether each read right.
    pub(crate) fn main() -> Result<bool> {
        // SAFETY: the loader is the system's Vulkan loader, kept for the process.
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the infos live through their calls.
        let (instance, devices) = unsafe {
            let instance = entry.create_instance(&info, None)?;
            let devices = instance.enumerate_physical_devices()?;
            (instance, devices)
        };
        let (mut ran, mut right) = (0, true);
        for physical in devices {
            // SAFETY: `physical` is `instance`'s.
            let properties = unsafe { instance.get_physical_device_properties(physical) };
            if properties.api_version < vk::API_VERSION_1_2 {
                continue;
            }
            if let Some(reads) = run(&instance, physical)? {
                ran += 1;
                right &= reads;
            }
        }
        if ran == 0 {
            return Err("no device runs it".into());
        }
        Ok(right)
    }
}

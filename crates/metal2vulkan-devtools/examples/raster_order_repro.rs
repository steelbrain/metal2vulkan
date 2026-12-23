//! A minimal repro for an input attachment read that its pipeline orders
//! (`VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT` of
//! `VK_EXT_rasterization_order_attachment_access`) and that misses what an earlier draw of the
//! subpass wrote through a pipeline without the flag. Android, Linux and Windows. It loads the
//! system's Vulkan loader and runs on every physical device that offers the extension's colour
//! feature.
//!
//! One subpass of a 48x48 `R32_SFLOAT` colour, its own input attachment, and an `R8G8B8A8_UNORM`
//! one no draw writes, both cleared to 0. 40 times over, three draws of the whole area add 1 by
//! blending, through a pipeline that reads nothing, and a fourth reads the colour at its own pixel
//! and writes it plus 1. So every texel ends at 160. The pass runs 20 times in each of three forms:
//!
//! - the reading pipeline alone has the flag, with no barrier. The flag's dependency has in its
//!   first scope the colour writes "by all previous fragments (as defined by primitive order)",
//!   whatever pipeline they came through, so this is all Vulkan asks;
//! - the same, with a by-region barrier before each read, from colour writes to input attachment
//!   reads, which the subpass's dependency on itself allows;
//! - both pipelines have the flag, with no barrier.
//!
//! Then a single colour and no blending. At each pixel a draw scissored to it writes 1 and
//! another reads it and writes it plus 1. The same three forms again, with and without a second
//! subpass that takes the colour as an input but records no draws. Every texel should be 2.
//!
//! It prints each form's wrong texels, of all its passes, and exits 1 where any form has one.
//! On an Adreno 840 at 512.842.3 the blended draws missed every texel with the reader's flag
//! alone. Under the scissor even a barrier before every read missed every texel in one subpass.
//! In two subpasses with the barrier every texel was right.

#[cfg(any(target_os = "android", target_os = "linux", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    Ok(match repro::main()? {
        true => std::process::ExitCode::SUCCESS,
        false => std::process::ExitCode::FAILURE,
    })
}

#[cfg(not(any(target_os = "android", target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("raster_order_repro runs on Android, Linux and Windows alone");
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "android", target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    // The shaders, as glslang 16.6.0 compiles them (`glslangValidator -V --target-env vulkan1.3`).

    /// ```glsl
    /// #version 450
    /// void main() {
    ///     vec2 p = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0);
    ///     gl_Position = vec4(p, 0.0, 1.0);
    /// }
    /// ```
    const WHOLE_VERT: [u32; 222] = [
        0x07230203, 0x00010600, 0x0008000b, 0x00000029, 0x00000000, 0x00020011, 0x00000001,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000,
        0x0000000c, 0x0000001f, 0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00030047,
        0x0000001d, 0x00000002, 0x00050048, 0x0000001d, 0x00000000, 0x0000000b, 0x00000000,
        0x00050048, 0x0000001d, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000001d,
        0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000001d, 0x00000003, 0x0000000b,
        0x00000004, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
        0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020,
        0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a, 0x00000020, 0x00000001,
        0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c,
        0x00000001, 0x0004002b, 0x0000000a, 0x0000000e, 0x00000001, 0x00020014, 0x0000000f,
        0x0004002b, 0x00000006, 0x00000011, 0x40400000, 0x0004002b, 0x00000006, 0x00000012,
        0xbf800000, 0x0004002b, 0x0000000a, 0x00000015, 0x00000002, 0x00040017, 0x00000019,
        0x00000006, 0x00000004, 0x00040015, 0x0000001a, 0x00000020, 0x00000000, 0x0004002b,
        0x0000001a, 0x0000001b, 0x00000001, 0x0004001c, 0x0000001c, 0x00000006, 0x0000001b,
        0x0006001e, 0x0000001d, 0x00000019, 0x00000006, 0x0000001c, 0x0000001c, 0x00040020,
        0x0000001e, 0x00000003, 0x0000001d, 0x0004003b, 0x0000001e, 0x0000001f, 0x00000003,
        0x0004002b, 0x0000000a, 0x00000020, 0x00000000, 0x0004002b, 0x00000006, 0x00000022,
        0x00000000, 0x0004002b, 0x00000006, 0x00000023, 0x3f800000, 0x00040020, 0x00000027,
        0x00000003, 0x00000019, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
        0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003d,
        0x0000000a, 0x0000000d, 0x0000000c, 0x000500aa, 0x0000000f, 0x00000010, 0x0000000d,
        0x0000000e, 0x000600a9, 0x00000006, 0x00000013, 0x00000010, 0x00000011, 0x00000012,
        0x0004003d, 0x0000000a, 0x00000014, 0x0000000c, 0x000500aa, 0x0000000f, 0x00000016,
        0x00000014, 0x00000015, 0x000600a9, 0x00000006, 0x00000017, 0x00000016, 0x00000011,
        0x00000012, 0x00050050, 0x00000007, 0x00000018, 0x00000013, 0x00000017, 0x0003003e,
        0x00000009, 0x00000018, 0x0004003d, 0x00000007, 0x00000021, 0x00000009, 0x00050051,
        0x00000006, 0x00000024, 0x00000021, 0x00000000, 0x00050051, 0x00000006, 0x00000025,
        0x00000021, 0x00000001, 0x00070050, 0x00000019, 0x00000026, 0x00000024, 0x00000025,
        0x00000022, 0x00000023, 0x00050041, 0x00000027, 0x00000028, 0x0000001f, 0x00000020,
        0x0003003e, 0x00000028, 0x00000026, 0x000100fd, 0x00010038,
    ];

    /// ```glsl
    /// #version 450
    /// layout(location = 0) out float color;
    /// void main() { color = 1.0; }
    /// ```
    const ONE_FRAG: [u32; 61] = [
        0x07230203, 0x00010600, 0x0008000b, 0x0000000a, 0x00000000, 0x00020011, 0x00000001,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0006000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000,
        0x00000008, 0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x00000008, 0x0000001e,
        0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
        0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000003, 0x00000006, 0x0004003b,
        0x00000007, 0x00000008, 0x00000003, 0x0004002b, 0x00000006, 0x00000009, 0x3f800000,
        0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
        0x0003003e, 0x00000008, 0x00000009, 0x000100fd, 0x00010038,
    ];

    /// ```glsl
    /// #version 450
    /// layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput before;
    /// layout(location = 0) out float color;
    /// void main() { color = subpassLoad(before).r + 1.0; }
    /// ```
    const READ_PLUS_ONE_FRAG: [u32; 141] = [
        0x07230203, 0x00010600, 0x0008000b, 0x00000018, 0x00000000, 0x00020011, 0x00000001,
        0x00020011, 0x00000028, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
        0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000004,
        0x6e69616d, 0x00000000, 0x00000008, 0x0000000b, 0x00030010, 0x00000004, 0x00000007,
        0x00040047, 0x00000008, 0x0000001e, 0x00000000, 0x00040047, 0x0000000b, 0x00000021,
        0x00000000, 0x00040047, 0x0000000b, 0x00000022, 0x00000000, 0x00040047, 0x0000000b,
        0x0000002b, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
        0x00030016, 0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000003, 0x00000006,
        0x0004003b, 0x00000007, 0x00000008, 0x00000003, 0x00090019, 0x00000009, 0x00000006,
        0x00000006, 0x00000000, 0x00000000, 0x00000000, 0x00000002, 0x00000000, 0x00040020,
        0x0000000a, 0x00000000, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000000,
        0x00040015, 0x0000000d, 0x00000020, 0x00000001, 0x0004002b, 0x0000000d, 0x0000000e,
        0x00000000, 0x00040017, 0x0000000f, 0x0000000d, 0x00000002, 0x0005002c, 0x0000000f,
        0x00000010, 0x0000000e, 0x0000000e, 0x00040017, 0x00000011, 0x00000006, 0x00000004,
        0x00040015, 0x00000013, 0x00000020, 0x00000000, 0x0004002b, 0x00000013, 0x00000014,
        0x00000000, 0x0004002b, 0x00000006, 0x00000016, 0x3f800000, 0x00050036, 0x00000002,
        0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000009,
        0x0000000c, 0x0000000b, 0x00050062, 0x00000011, 0x00000012, 0x0000000c, 0x00000010,
        0x00050051, 0x00000006, 0x00000015, 0x00000012, 0x00000000, 0x00050081, 0x00000006,
        0x00000017, 0x00000015, 0x00000016, 0x0003003e, 0x00000008, 0x00000017, 0x000100fd,
        0x00010038,
    ];

    const SIDE: u32 = 48;
    const TEXELS: usize = (SIDE * SIDE) as usize;
    const ROUNDS: u32 = 40;
    const PASSES: u32 = 20;
    const COLOR: vk::Format = vk::Format::R32_SFLOAT;
    const OTHER: vk::Format = vk::Format::R8G8B8A8_UNORM;
    const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;

    /// How the reads are ordered after the draws before them.
    #[derive(Clone, Copy, PartialEq)]
    enum Form {
        ReaderFlag,
        ReaderFlagAndBarrier,
        BothFlags,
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

        /// A colour attachment of `format`, with `usage` besides, and its view.
        fn color(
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
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | usage);
            // SAFETY: Vulkan requires `OTHER`'s uses of every device, and `run` checked `COLOR`'s.
            unsafe {
                let image = self.device.create_image(&info, None)?;
                let needs = self.device.get_image_memory_requirements(image);
                let memory = self.allocate(needs, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                self.device.bind_image_memory(image, memory, 0)?;
                let info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    );
                Ok((image, self.device.create_image_view(&info, None)?))
            }
        }

        /// The drawing subpass has a dependency on itself for the barrier. With `separate`
        /// the colour's last use, hence its store, is in the next subpass.
        fn pass(&self, count: usize, separate: bool) -> Result<vk::RenderPass> {
            let attachment = |format, layout| {
                vk::AttachmentDescription::default()
                    .format(format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .final_layout(layout)
            };
            let attachments = [attachment(COLOR, GENERAL), attachment(OTHER, GENERAL)];
            let refer = |attachment| {
                vk::AttachmentReference::default()
                    .attachment(attachment)
                    .layout(GENERAL)
            };
            let (colors, inputs) = ([refer(0), refer(1)], [refer(0)]);
            let drawing = vk::SubpassDescription::default()
                .flags(vk::SubpassDescriptionFlags::RASTERIZATION_ORDER_ATTACHMENT_COLOR_ACCESS_EXT)
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&colors[..count])
                .input_attachments(&inputs);
            let stores = vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .input_attachments(&inputs);
            let subpasses = [drawing, stores];
            let reads = vk::SubpassDependency::default()
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ)
                .dependency_flags(vk::DependencyFlags::BY_REGION);
            let dependencies = [
                reads,
                vk::SubpassDependency::default()
                    .src_subpass(u32::from(separate))
                    .dst_subpass(vk::SUBPASS_EXTERNAL)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                reads.dst_subpass(1),
            ];
            let info = vk::RenderPassCreateInfo::default()
                .attachments(&attachments[..count])
                .subpasses(&subpasses[..1 + usize::from(separate)])
                .dependencies(&dependencies[..2 + usize::from(separate)]);
            // SAFETY: the infos live through the call.
            Ok(unsafe { self.device.create_render_pass(&info, None)? })
        }

        /// A pipeline of the whole area with `fragment`, blending where `adds`, ordering its input
        /// reads where `flag`.
        fn pipeline(
            &self,
            (pass, layout, count): (vk::RenderPass, vk::PipelineLayout, usize),
            fragment: &[u32],
            adds: bool,
            flag: bool,
        ) -> Result<vk::Pipeline> {
            let module = |code| {
                let info = vk::ShaderModuleCreateInfo::default().code(code);
                // SAFETY: the words are valid SPIR-V.
                unsafe { self.device.create_shader_module(&info, None) }
            };
            let stages = [
                (vk::ShaderStageFlags::VERTEX, module(&WHOLE_VERT)?),
                (vk::ShaderStageFlags::FRAGMENT, module(fragment)?),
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
                ..vk::Viewport::default()
            }];
            let scissors = [AREA];
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewports)
                .scissors(&scissors);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let one = vk::BlendFactor::ONE;
            let blends = [
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(adds)
                    .src_color_blend_factor(one)
                    .dst_color_blend_factor(one)
                    .src_alpha_blend_factor(one)
                    .dst_alpha_blend_factor(one)
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
                vk::PipelineColorBlendAttachmentState::default(),
            ];
            let flags = match flag {
                true => {
                    vk::PipelineColorBlendStateCreateFlags::RASTERIZATION_ORDER_ATTACHMENT_ACCESS_EXT
                }
                false => vk::PipelineColorBlendStateCreateFlags::empty(),
            };
            let blend = vk::PipelineColorBlendStateCreateInfo::default()
                .flags(flags)
                .attachments(&blends[..count]);
            let dynamic = vk::PipelineDynamicStateCreateInfo::default()
                .dynamic_states(&[vk::DynamicState::SCISSOR]);
            let mut info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertices)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .color_blend_state(&blend)
                .layout(layout)
                .render_pass(pass);
            if count == 1 {
                info = info.dynamic_state(&dynamic);
            }
            // SAFETY: the infos live through the call.
            let made = unsafe {
                (self.device).create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            };
            Ok(made.map_err(|(_, error)| error)?[0])
        }
    }

    const AREA: vk::Rect2D = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: SIDE,
            height: SIDE,
        },
    };

    /// Runs the three forms on `physical`, and answers whether every texel was right; `None` where
    /// it lacks the extension's colour feature, or blending of `COLOR` apart from the other colour.
    fn run(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Option<bool>> {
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
        let name = ash::ext::rasterization_order_attachment_access::NAME;
        let mut order = vk::PhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT::default();
        // SAFETY: as above; the structure is asked only of a device that lists the extension.
        let (listed, blends) = unsafe {
            let features = instance.get_physical_device_features(physical);
            let listed = (instance
                .enumerate_device_extension_properties(physical)?
                .iter())
            .any(|e| e.extension_name_as_c_str() == Ok(name));
            if listed {
                let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut order);
                instance.get_physical_device_features2(physical, &mut features);
            }
            let format = instance.get_physical_device_format_properties(physical, COLOR);
            let blend = vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
            let blends = format.optimal_tiling_features.contains(blend);
            (listed, blends && features.independent_blend != 0)
        };
        if !listed || order.rasterization_order_color_attachment_access == 0 || !blends {
            println!("  no ordered colour reads (listed {listed}), or no blending ({blends})");
            return Ok(None);
        }
        let mut order = vk::PhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT::default()
            .rasterization_order_color_attachment_access(true);
        // Queue family 0 is taken to run graphics.
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let extensions = [name.as_ptr()];
        // The second colour is written by none.
        let features = vk::PhysicalDeviceFeatures::default().independent_blend(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&features)
            .enabled_extension_names(&extensions)
            .push_next(&mut order);
        // SAFETY: the device lists the extension and offers the feature.
        let gpu = unsafe {
            Gpu {
                memory: instance.get_physical_device_memory_properties(physical),
                device: instance.create_device(physical, &info, None)?,
            }
        };
        let mut right = true;
        for (name, scissored, separate) in [
            ("two colours, blended", false, false),
            ("one colour, one-pixel scissors", true, false),
            ("one colour, one-pixel scissors, second subpass", true, true),
        ] {
            println!("  {name}");
            right &= draw(&gpu, scissored, separate)?;
        }
        Ok(Some(right))
    }

    /// Draws each form with the same pipelines and framebuffer.
    fn draw(gpu: &Gpu, scissored: bool, separate: bool) -> Result<bool> {
        let device = &gpu.device;
        let used = vk::ImageUsageFlags::INPUT_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
        let (image, view) = gpu.color(COLOR, used)?;
        let mut views = vec![view];
        if !scissored {
            views.push(gpu.color(OTHER, vk::ImageUsageFlags::empty())?.1);
        }
        let pass = gpu.pass(views.len(), separate)?;
        let size = TEXELS as u64 * 4;
        // SAFETY: each info lives through its call, and what is made lives until the process ends.
        let (queue, command, framebuffer, set, layout, buffer, read) = unsafe {
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(device.create_command_pool(&info, None)?)
                .command_buffer_count(1);
            let command = device.allocate_command_buffers(&info)?[0];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(pass)
                .attachments(&views)
                .width(SIDE)
                .height(SIDE)
                .layers(1);
            let framebuffer = device.create_framebuffer(&info, None)?;
            let input = vk::DescriptorType::INPUT_ATTACHMENT;
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(input)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let sets = [device.create_descriptor_set_layout(&info, None)?];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
            let layout = device.create_pipeline_layout(&info, None)?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(input)
                .descriptor_count(1)];
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&sizes);
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(device.create_descriptor_pool(&info, None)?)
                .set_layouts(&sets);
            let set = device.allocate_descriptor_sets(&info)?[0];
            let images = [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(GENERAL)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(input)
                .image_info(&images);
            device.update_descriptor_sets(&[write], &[]);
            let info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::TRANSFER_DST);
            let buffer = device.create_buffer(&info, None)?;
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let memory = gpu.allocate(device.get_buffer_memory_requirements(buffer), host)?;
            device.bind_buffer_memory(buffer, memory, 0)?;
            let flags = vk::MemoryMapFlags::empty();
            let read = device.map_memory(memory, 0, vk::WHOLE_SIZE, flags)?;
            let queue = device.get_device_queue(0, 0);
            let read = read.cast::<f32>();
            (queue, command, framebuffer, set, layout, buffer, read)
        };
        let made = (pass, layout, views.len());
        let adding = gpu.pipeline(made, &ONE_FRAG, !scissored, false)?;
        let adding_flagged = gpu.pipeline(made, &ONE_FRAG, !scissored, true)?;
        let reading = gpu.pipeline(made, &READ_PLUS_ONE_FRAG, false, true)?;
        let (rounds, writes, want) = if scissored {
            (SIDE * SIDE, 1, 2.0)
        } else {
            (ROUNDS, 3, (4 * ROUNDS) as f32)
        };
        let mut right = true;
        for (form, name) in [
            (Form::ReaderFlag, "the reader's flag alone"),
            (
                Form::ReaderFlagAndBarrier,
                "the reader's flag, a barrier before each read",
            ),
            (Form::BothFlags, "both pipelines' flags"),
        ] {
            let adding = match form {
                Form::BothFlags => adding_flagged,
                _ => adding,
            };
            let mut wrong = 0;
            for _ in 0..PASSES {
                let clears = [vk::ClearValue::default(); 2];
                let begin = vk::RenderPassBeginInfo::default()
                    .render_pass(pass)
                    .framebuffer(framebuffer)
                    .render_area(AREA)
                    .clear_values(&clears);
                let graphics = vk::PipelineBindPoint::GRAPHICS;
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ);
                let host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                let copy = vk::BufferImageCopy::default()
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
                let once = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                let commands = [command];
                let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
                // SAFETY: the command buffer is recorded and waited for before the next; the
                // pass's end leaves the image in the layout the copy names, and the buffer holds
                // its texels.
                unsafe {
                    device.begin_command_buffer(command, &once)?;
                    device.cmd_begin_render_pass(command, &begin, vk::SubpassContents::INLINE);
                    device.cmd_bind_descriptor_sets(command, graphics, layout, 0, &[set], &[]);
                    for i in 0..rounds {
                        if scissored {
                            let pixel = vk::Rect2D {
                                offset: vk::Offset2D {
                                    x: (i % SIDE) as i32,
                                    y: (i / SIDE) as i32,
                                },
                                extent: vk::Extent2D {
                                    width: 1,
                                    height: 1,
                                },
                            };
                            device.cmd_set_scissor(command, 0, &[pixel]);
                        }
                        device.cmd_bind_pipeline(command, graphics, adding);
                        for _ in 0..writes {
                            device.cmd_draw(command, 3, 1, 0, 0);
                        }
                        if form == Form::ReaderFlagAndBarrier {
                            device.cmd_pipeline_barrier(
                                command,
                                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                                vk::PipelineStageFlags::FRAGMENT_SHADER,
                                vk::DependencyFlags::BY_REGION,
                                &[barrier],
                                &[],
                                &[],
                            );
                        }
                        device.cmd_bind_pipeline(command, graphics, reading);
                        device.cmd_draw(command, 3, 1, 0, 0);
                    }
                    if separate {
                        device.cmd_next_subpass(command, vk::SubpassContents::INLINE);
                    }
                    device.cmd_end_render_pass(command);
                    device.cmd_copy_image_to_buffer(command, image, GENERAL, buffer, &[copy]);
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
                wrong += texels.iter().filter(|texel| **texel != want).count();
            }
            let all = TEXELS * PASSES as usize;
            println!("  {name}: {wrong} of {all} texels are not {want}");
            right &= wrong == 0;
        }
        Ok(right)
    }

    /// Runs every device that offers the feature, and answers whether every texel was right.
    pub(crate) fn main() -> Result<bool> {
        // SAFETY: the loader is the system's Vulkan loader, kept for the process.
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the infos live through their calls, and what is made lives until the process
        // ends.
        let (instance, devices) = unsafe {
            let instance = entry.create_instance(&info, None)?;
            let devices = instance.enumerate_physical_devices()?;
            (instance, devices)
        };
        let mut right = Vec::new();
        for physical in devices {
            right.extend(run(&instance, physical)?);
        }
        if right.is_empty() {
            return Err("no device offers ordered colour reads".into());
        }
        Ok(right.iter().all(|right| *right))
    }
}

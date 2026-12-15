//! A minimal repro for graphics pipeline libraries (`VK_EXT_graphics_pipeline_library`): a
//! fragment shader library that demotes some lanes of each quad, and libraries whose fragment
//! stage reads a 256-byte push constant range. Linux alone: it loads the system's Vulkan loader
//! and takes the first physical device the loader lists. Its shaders are `shaders.rs`, each
//! module's SPIR-V words with the GLSL they were compiled from.
//!
//! ```text
//! pipeline_library_repro leak
//! pipeline_library_repro make plain|tess push_words|push_refs
//! ```
//!
//! `leak` draws one triangle over a 1-sample `R32G32B32A32_SFLOAT` framebuffer of 8x8 pixels,
//! cleared to -2, with each fragment shader of `FRAGMENTS`, twice: through a pipeline made whole,
//! and through a pipeline linked (without link-time optimization) from two libraries, a front
//! (vertex input interface and pre-rasterization shaders) and a back (fragment shader and
//! fragment output interface). Each shader demotes the odd columns
//! (`OpDemoteToHelperInvocation`), so every quad keeps two lanes; two of them first read
//! something that needs the quad (`interpolateAtOffset`, `dFdx`). It counts the demoted pixels
//! that hold anything but the clear value and the kept pixels that hold anything but their
//! expected value, and prints a `SUMMARY` line of both counts for each shader and form.
//!
//! `make FRONT FRAGMENT` makes a whole pipeline, then the two libraries and their link, of the
//! front `plain` (`quad.vert`) or `tess` (`quad.vert`, `tess.tesc` and `tess.tese` over a patch
//! list), and of `FRAGMENT.frag`, under a layout whose one push constant range is 256 bytes for
//! every graphics stage, printing a line before and after each create, and a `RESULT` line once
//! every create returned.
//!
//! On a Radeon 780M (1002:1900), AMD's open-source driver (AMDVLK) 2025.Q2.1 wrote all 32 demoted
//! pixels through the linked pipelines of `offset_demote.frag` and `deriv_demote.frag`, and none
//! through their whole pipelines or either form of `plain_demote.frag`; RADV (Mesa 26.3.2) on the
//! same card wrote none in either form. Every kept pixel held its value. Every `make` case
//! returned on both drivers.

#[cfg(target_os = "linux")]
mod shaders;

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    repro::main()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("pipeline_library_repro runs on Linux alone");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
mod repro {
    use ash::vk;
    use std::error::Error;
    use std::io::Write;

    const SIDE: u32 = 8;
    const CLEAR: f32 = -2.0;
    const TOLERANCE: f32 = 1e-3;
    const SHOWN: u32 = 2;
    /// The fragment shaders `leak` draws with, and each one's kept value at pixel (x, y): the
    /// window coordinate read at the offset (-0.25, -0.25), at the centre with its x derivative
    /// (1) in the third component, or at the centre.
    const FRAGMENTS: [(&str, Expect); 3] = [
        ("offset_demote.frag", Expect::Offset),
        ("deriv_demote.frag", Expect::Derivative),
        ("plain_demote.frag", Expect::Centre),
    ];

    #[derive(Clone, Copy)]
    enum Expect {
        Offset,
        Centre,
        Derivative,
    }

    impl Expect {
        fn at(self, x: u32, y: u32) -> [f32; 4] {
            let (x, y) = (x as f32, y as f32);
            match self {
                Expect::Offset => [x + 0.25, y + 0.25, 0.0, 1.0],
                Expect::Centre => [x + 0.5, y + 0.5, 0.0, 1.0],
                Expect::Derivative => [x + 0.5, y + 0.5, 1.0, 1.0],
            }
        }
    }

    fn find_type(
        mem: &vk::PhysicalDeviceMemoryProperties,
        bits: u32,
        want: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        (0..mem.memory_type_count).find(|&i| {
            bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(want)
        })
    }

    fn say(line: &str) {
        println!("{line}");
        let _ = std::io::stdout().flush();
    }

    struct Gpu {
        instance: ash::Instance,
        phys: vk::PhysicalDevice,
        device: ash::Device,
        family: u32,
        layout: vk::PipelineLayout,
        pass: vk::RenderPass,
        format: vk::Format,
    }

    impl Gpu {
        fn new(entry: &ash::Entry) -> Result<Gpu, Box<dyn Error>> {
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            // SAFETY: the create info and the application info it points to live through the call.
            let instance = unsafe {
                entry.create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )?
            };
            // SAFETY: `instance` is live.
            let phys = unsafe { instance.enumerate_physical_devices()? }
                .into_iter()
                .next()
                .ok_or("no device")?;
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut driver)
                .push_next(&mut gpl_props);
            // SAFETY: `phys` is one of `instance`'s; the chained structures live through the
            // call, and Vulkan 1.3 defines both (the extension's only where the device lists it,
            // which a device that lacks it leaves at its defaults).
            unsafe { instance.get_physical_device_properties2(phys, &mut props2) };
            let props = props2.properties;
            say(&format!(
                "device {} ({:04x}:{:04x}), driver {} {}, graphicsPipelineLibraryFastLinking {}, \
                 graphicsPipelineLibraryIndependentInterpolationDecoration {}",
                props.device_name_as_c_str()?.to_string_lossy(),
                props.vendor_id,
                props.device_id,
                driver.driver_name_as_c_str()?.to_string_lossy(),
                driver.driver_info_as_c_str()?.to_string_lossy(),
                gpl_props.graphics_pipeline_library_fast_linking,
                gpl_props.graphics_pipeline_library_independent_interpolation_decoration,
            ));
            let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut gpl)
                .push_next(&mut v13)
                .push_next(&mut v12);
            // SAFETY: as above.
            unsafe { instance.get_physical_device_features2(phys, &mut feats) };
            let core = feats.features;
            say(&format!(
                "graphicsPipelineLibrary {}, shaderDemoteToHelperInvocation {}, \
                 bufferDeviceAddress {}, tessellationShader {}, sampleRateShading {}",
                gpl.graphics_pipeline_library,
                v13.shader_demote_to_helper_invocation,
                v12.buffer_device_address,
                core.tessellation_shader,
                core.sample_rate_shading,
            ));
            if gpl.graphics_pipeline_library == vk::FALSE {
                return Err("no graphicsPipelineLibrary".into());
            }
            // SAFETY: `phys` is one of `instance`'s.
            let family = unsafe { instance.get_physical_device_queue_family_properties(phys) }
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or("no graphics queue")? as u32;
            let prio = [1.0f32];
            let qci = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&prio);
            let exts = [
                ash::khr::pipeline_library::NAME.as_ptr(),
                ash::ext::graphics_pipeline_library::NAME.as_ptr(),
            ];
            let mut gpl_on = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
                .graphics_pipeline_library(true);
            let mut v13_on = vk::PhysicalDeviceVulkan13Features::default()
                .shader_demote_to_helper_invocation(true);
            let mut v12_on =
                vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
            let core_on = vk::PhysicalDeviceFeatures::default()
                .tessellation_shader(true)
                .sample_rate_shading(true);
            let mut feats_on = vk::PhysicalDeviceFeatures2::default()
                .features(core_on)
                .push_next(&mut gpl_on)
                .push_next(&mut v13_on)
                .push_next(&mut v12_on);
            // SAFETY: `phys` is one of `instance`'s; every structure the create info points to
            // lives through the call.
            let device = unsafe {
                instance.create_device(
                    phys,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(std::slice::from_ref(&qci))
                        .enabled_extension_names(&exts)
                        .push_next(&mut feats_on),
                    None,
                )?
            };
            let pcr = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::ALL_GRAPHICS,
                offset: 0,
                size: 256,
            };
            // SAFETY: `device` is live, and the create info's range lives through the call.
            let layout = unsafe {
                device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .push_constant_ranges(std::slice::from_ref(&pcr)),
                    None,
                )?
            };
            let format = vk::Format::R32G32B32A32_SFLOAT;
            let att = vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let aref = vk::AttachmentReference {
                attachment: 0,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            };
            let subpass = vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(std::slice::from_ref(&aref));
            let dep = vk::SubpassDependency {
                src_subpass: 0,
                dst_subpass: vk::SUBPASS_EXTERNAL,
                src_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                dst_stage_mask: vk::PipelineStageFlags::TRANSFER,
                src_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                dependency_flags: vk::DependencyFlags::empty(),
            };
            // SAFETY: `device` is live, and everything the create info points to lives through
            // the call.
            let pass = unsafe {
                device.create_render_pass(
                    &vk::RenderPassCreateInfo::default()
                        .attachments(std::slice::from_ref(&att))
                        .subpasses(std::slice::from_ref(&subpass))
                        .dependencies(std::slice::from_ref(&dep)),
                    None,
                )?
            };
            Ok(Gpu {
                instance,
                phys,
                device,
                family,
                layout,
                pass,
                format,
            })
        }

        /// The module of the shader `name` (`shaders::MODULES`).
        fn module(&self, name: &str) -> Result<vk::ShaderModule, Box<dyn Error>> {
            let (_, words) = (crate::shaders::MODULES.iter())
                .find(|(file, _)| *file == name)
                .ok_or_else(|| format!("no shader {name}"))?;
            // SAFETY: `device` is live, and `words` is a valid SPIR-V module.
            Ok(unsafe {
                self.device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(words),
                    None,
                )?
            })
        }

        /// A pipeline of `pre` (the pre-rasterization stages) and `fragment`: whole where
        /// `subset` is empty, else the library of `subset`, taking only that subset's stages.
        fn create(
            &self,
            pre: &[(vk::ShaderStageFlags, vk::ShaderModule)],
            fragment: vk::ShaderModule,
            subset: vk::GraphicsPipelineLibraryFlagsEXT,
        ) -> Result<vk::Pipeline, vk::Result> {
            use vk::GraphicsPipelineLibraryFlagsEXT as L;
            let mut stages = Vec::new();
            if subset.is_empty() || subset.contains(L::PRE_RASTERIZATION_SHADERS) {
                for &(stage, module) in pre {
                    stages.push(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(stage)
                            .module(module)
                            .name(c"main"),
                    );
                }
            }
            if subset.is_empty() || subset.contains(L::FRAGMENT_SHADER) {
                stages.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(fragment)
                        .name(c"main"),
                );
            }
            let tess = pre.len() > 1;
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(if tess {
                vk::PrimitiveTopology::PATCH_LIST
            } else {
                vk::PrimitiveTopology::TRIANGLE_LIST
            });
            let ts = vk::PipelineTessellationStateCreateInfo::default().patch_control_points(3);
            let vp = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let dss = vk::PipelineDepthStencilStateCreateInfo::default();
            let cba = vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA);
            let cb = vk::PipelineColorBlendStateCreateInfo::default()
                .attachments(std::slice::from_ref(&cba));
            let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
            let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(subset);
            let mut info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .depth_stencil_state(&dss)
                .color_blend_state(&cb)
                .dynamic_state(&ds)
                .layout(self.layout)
                .render_pass(self.pass)
                .subpass(0);
            if tess {
                info = info.tessellation_state(&ts);
            }
            if !subset.is_empty() {
                info = info
                    .flags(vk::PipelineCreateFlags::LIBRARY_KHR)
                    .push_next(&mut library);
            }
            // SAFETY: `device` is live; every object `info` names is, and everything it points
            // to lives through the call.
            let made = unsafe {
                self.device.create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&info),
                    None,
                )
            }
            .map_err(|(_, e)| e)?;
            Ok(made[0])
        }

        /// The pipeline linked from `libraries`, without link-time optimization.
        fn link(&self, libraries: &[vk::Pipeline]) -> Result<vk::Pipeline, vk::Result> {
            let mut linked = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .push_next(&mut linked)
                .layout(self.layout)
                .render_pass(self.pass)
                .subpass(0);
            // SAFETY: as in `create`.
            let made = unsafe {
                self.device.create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&info),
                    None,
                )
            }
            .map_err(|(_, e)| e)?;
            Ok(made[0])
        }

        /// A front (vertex input interface, pre-rasterization shaders) and a back (fragment
        /// shader, fragment output interface) of `pre` and `fragment`, and their link, each
        /// create announced.
        fn linked(
            &self,
            pre: &[(vk::ShaderStageFlags, vk::ShaderModule)],
            fragment: vk::ShaderModule,
            what: &str,
        ) -> Result<vk::Pipeline, Box<dyn Error>> {
            use vk::GraphicsPipelineLibraryFlagsEXT as L;
            say(&format!("{what}: creating the front library"));
            let front = self.create(
                pre,
                fragment,
                L::VERTEX_INPUT_INTERFACE | L::PRE_RASTERIZATION_SHADERS,
            )?;
            say(&format!("{what}: creating the back library"));
            let back = self.create(
                pre,
                fragment,
                L::FRAGMENT_SHADER | L::FRAGMENT_OUTPUT_INTERFACE,
            )?;
            say(&format!("{what}: linking"));
            let linked = self.link(&[front, back])?;
            say(&format!("{what}: linked"));
            Ok(linked)
        }
    }

    fn leak(gpu: &Gpu) -> Result<(), Box<dyn Error>> {
        let device = &gpu.device;
        // SAFETY: the device was made with one queue of `family`.
        let queue = unsafe { device.get_device_queue(gpu.family, 0) };
        // SAFETY: `phys` is one of `instance`'s.
        let mem = unsafe { gpu.instance.get_physical_device_memory_properties(gpu.phys) };
        let out_len = u64::from(16 * SIDE * SIDE);
        // SAFETY: `device` is live. So for every call below on it and on what it made.
        let buf = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(out_len)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        // SAFETY: as above.
        let req = unsafe { device.get_buffer_memory_requirements(buf) };
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let bt = find_type(&mem, req.memory_type_bits, host).ok_or("no host-visible type")?;
        // SAFETY: as above.
        let bmem = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(bt),
                None,
            )?
        };
        // SAFETY: as above; `bmem` is of a type the buffer can use, and large enough.
        unsafe { device.bind_buffer_memory(buf, bmem, 0)? };
        // SAFETY: as above; `bmem` is host-visible and not mapped.
        let out =
            unsafe { device.map_memory(bmem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? }
                .cast::<[f32; 4]>();
        // SAFETY: as above.
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(gpu.format)
                    .extent(vk::Extent3D {
                        width: SIDE,
                        height: SIDE,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        // SAFETY: as above.
        let ireq = unsafe { device.get_image_memory_requirements(image) };
        let it = find_type(
            &mem,
            ireq.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|| {
            find_type(
                &mem,
                ireq.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
            )
        })
        .ok_or("no memory type for the image")?;
        // SAFETY: as above.
        let imem = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(ireq.size)
                    .memory_type_index(it),
                None,
            )?
        };
        // SAFETY: as above; `imem` is of a type the image can use, and large enough.
        unsafe { device.bind_image_memory(image, imem, 0)? };
        // SAFETY: as above.
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(gpu.format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        // SAFETY: as above.
        let fb = unsafe {
            device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(gpu.pass)
                    .attachments(std::slice::from_ref(&view))
                    .width(SIDE)
                    .height(SIDE)
                    .layers(1),
                None,
            )?
        };
        // SAFETY: as above.
        let cpool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(gpu.family),
                None,
            )?
        };
        // SAFETY: as above.
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cpool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?
        }[0];
        // SAFETY: as above.
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: SIDE,
                height: SIDE,
            },
        };
        let pre = [(vk::ShaderStageFlags::VERTEX, gpu.module("quad.vert")?)];
        let mut summary = Vec::new();
        for (name, expect) in FRAGMENTS {
            let fs = gpu.module(name)?;
            let whole = gpu.create(&pre, fs, vk::GraphicsPipelineLibraryFlagsEXT::empty())?;
            let linked = gpu.linked(&pre, fs, name)?;
            for (form, pipe) in [("whole", whole), ("linked", linked)] {
                for i in 0..(SIDE * SIDE) as usize {
                    // SAFETY: the mapping holds SIDE * SIDE texels of 16 bytes, and no
                    // submission is pending.
                    unsafe { out.add(i).write_volatile([-1.0; 4]) };
                }
                // SAFETY: as above; `cmd` is not pending (the fence below waited for it), and
                // every object recorded is live.
                unsafe {
                    device.begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )?;
                    let clear = vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [CLEAR; 4],
                        },
                    };
                    device.cmd_begin_render_pass(
                        cmd,
                        &vk::RenderPassBeginInfo::default()
                            .render_pass(gpu.pass)
                            .framebuffer(fb)
                            .render_area(area)
                            .clear_values(std::slice::from_ref(&clear)),
                        vk::SubpassContents::INLINE,
                    );
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                    device.cmd_set_viewport(
                        cmd,
                        0,
                        &[vk::Viewport {
                            x: 0.0,
                            y: 0.0,
                            width: SIDE as f32,
                            height: SIDE as f32,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }],
                    );
                    device.cmd_set_scissor(cmd, 0, &[area]);
                    let mut pc = [0u8; 8];
                    pc[0..4].copy_from_slice(&(SIDE as f32).to_ne_bytes());
                    pc[4..8].copy_from_slice(&(SIDE as f32).to_ne_bytes());
                    device.cmd_push_constants(
                        cmd,
                        gpu.layout,
                        vk::ShaderStageFlags::ALL_GRAPHICS,
                        0,
                        &pc,
                    );
                    device.cmd_draw(cmd, 3, 1, 0, 0);
                    device.cmd_end_render_pass(cmd);
                    device.cmd_copy_image_to_buffer(
                        cmd,
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buf,
                        &[vk::BufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                            image_extent: vk::Extent3D {
                                width: SIDE,
                                height: SIDE,
                                depth: 1,
                            },
                        }],
                    );
                    let barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                    device.end_command_buffer(cmd)?;
                    device.queue_submit(
                        queue,
                        &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))],
                        fence,
                    )?;
                    device.wait_for_fences(&[fence], true, u64::MAX)?;
                    device.reset_fences(&[fence])?;
                }
                let (mut written, mut wrong, mut shown) = (0, 0, 0);
                for py in 0..SIDE {
                    for px in 0..SIDE {
                        // SAFETY: as above; the submission is done, and its copy made visible
                        // to the host.
                        let g = unsafe { out.add((SIDE * py + px) as usize).read_volatile() };
                        let want = match px & 1 {
                            1 => [CLEAR; 4],
                            _ => expect.at(px, py),
                        };
                        let bad = g.iter().zip(want).any(|(g, w)| (g - w).abs() > TOLERANCE);
                        if !bad {
                            continue;
                        }
                        match px & 1 {
                            1 => written += 1,
                            _ => wrong += 1,
                        }
                        if shown < SHOWN {
                            shown += 1;
                            say(&format!(
                                "{name}, {form}: pixel ({px}, {py}): expected {want:?}, read {g:?}"
                            ));
                        }
                    }
                }
                let half = SIDE * SIDE / 2;
                let line = format!(
                    "{name}, {form}: {written} of {half} demoted pixels written, {wrong} of \
                     {half} kept pixels wrong"
                );
                say(&line);
                summary.push(line);
            }
        }
        say(&format!("SUMMARY {}", summary.join("; ")));
        Ok(())
    }

    fn make(gpu: &Gpu, front: &str, fragment: &str) -> Result<(), Box<dyn Error>> {
        let vertex = (vk::ShaderStageFlags::VERTEX, gpu.module("quad.vert")?);
        let pre = match front {
            "plain" => vec![vertex],
            "tess" => vec![
                vertex,
                (
                    vk::ShaderStageFlags::TESSELLATION_CONTROL,
                    gpu.module("tess.tesc")?,
                ),
                (
                    vk::ShaderStageFlags::TESSELLATION_EVALUATION,
                    gpu.module("tess.tese")?,
                ),
            ],
            _ => return Err(format!("no front {front}").into()),
        };
        let fs = gpu.module(&format!("{fragment}.frag"))?;
        let what = format!("make {front} {fragment}");
        say(&format!("{what}: creating the whole pipeline"));
        gpu.create(&pre, fs, vk::GraphicsPipelineLibraryFlagsEXT::empty())?;
        say(&format!("{what}: whole pipeline made"));
        gpu.linked(&pre, fs, &what)?;
        say(&format!("RESULT {what}: every create returned"));
        Ok(())
    }

    pub(crate) fn main() -> Result<(), Box<dyn Error>> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        // SAFETY: the loader is the system's Vulkan loader, loaded once and kept for the
        // process.
        let entry = unsafe { ash::Entry::load()? };
        let gpu = Gpu::new(&entry)?;
        match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            ["leak"] => leak(&gpu),
            ["make", front, fragment] => make(&gpu, front, fragment),
            _ => Err("usage: pipeline_library_repro leak | \
                      pipeline_library_repro make plain|tess push_words|push_refs"
                .into()),
        }
    }
}

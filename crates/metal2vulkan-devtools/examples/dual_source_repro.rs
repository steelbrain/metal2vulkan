// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
//! A repro of a blend by a second output (dual-source blending) at colour attachment 0 beside other
//! colour attachments, which the fragment shader does not write and whose write masks are empty.
//! Vulkan allows it: the shader's outputs lie at location 0 alone, below
//! `maxFragmentDualSrcAttachments`. One triangle over the target stores
//! `0.25 + 0.5 * (1 - 0.5)`, 0.5, at every texel, where a lost second output or destination leaves
//! another number.
//!
//! Each form is drawn into an `R8G8B8A8_UNORM`, an `A2B10G10R10_UNORM_PACK32` and an
//! `R16G16B16A16_UNORM` attachment 0:
//!
//! - alone, the pipeline and the rendering with that one attachment;
//! - beside an `R8G8B8A8_UNORM` attachment, and beside one of its own format;
//! - beside one whose location is `VK_ATTACHMENT_UNUSED` in the pipeline and the command buffer
//!   (dynamic rendering local read's), where the device has the feature;
//! - beside one whose write mask is full and whose writes `VK_EXT_color_write_enable` turns off in
//!   the pipeline, where the device has the feature;
//! - beside one at location 2, with none at 1;
//! - after a rendering with both attachments, in one of attachment 0 alone that loads it.
//!
//! Run `cargo run -p metal2vulkan-devtools --example dual_source_repro`, with a device's index
//! where it is not the first. It prints, for each, the texels that differ, those of even and of odd
//! columns apart, and one of them. Exit 1 means a wrong texel and 2 that the program could not run.

#[cfg(any(target_os = "linux", windows))]
fn main() -> std::process::ExitCode {
    match repro::run() {
        Ok(true) => std::process::ExitCode::SUCCESS,
        Ok(false) => std::process::ExitCode::FAILURE,
        Err(e) => {
            eprintln!("{e}");
            std::process::ExitCode::from(2)
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("dual_source_repro requires Linux or Windows");
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::ffi::CStr;

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    const SIDE: u32 = 16;
    const TEXELS: usize = (SIDE * SIDE) as usize;
    const PLAIN: vk::Format = vk::Format::R8G8B8A8_UNORM;
    const ATTACHED: vk::ImageLayout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    const EXTENT: vk::Extent3D = vk::Extent3D {
        width: SIDE,
        height: SIDE,
        depth: 1,
    };

    // One triangle over the whole target:
    //
    //     #version 450
    //     void main() {
    //         vec2 p = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0);
    //         gl_Position = vec4(p, 0.0, 1.0);
    //     }
    const VERTEX: &[u32] = &[
        0x07230203, 0x00010600, 0x0008000b, 0x00000029, 0x00000000, 0x00020011, 0x00000001,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000,
        0x0000000c, 0x0000001f, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004,
        0x6e69616d, 0x00000000, 0x00030005, 0x00000009, 0x00000070, 0x00060005, 0x0000000c,
        0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00060005, 0x0000001d, 0x505f6c67,
        0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000001d, 0x00000000, 0x505f6c67,
        0x7469736f, 0x006e6f69, 0x00070006, 0x0000001d, 0x00000001, 0x505f6c67, 0x746e696f,
        0x657a6953, 0x00000000, 0x00070006, 0x0000001d, 0x00000002, 0x435f6c67, 0x4470696c,
        0x61747369, 0x0065636e, 0x00070006, 0x0000001d, 0x00000003, 0x435f6c67, 0x446c6c75,
        0x61747369, 0x0065636e, 0x00030005, 0x0000001f, 0x00000000, 0x00040047, 0x0000000c,
        0x0000000b, 0x0000002a, 0x00030047, 0x0000001d, 0x00000002, 0x00050048, 0x0000001d,
        0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000001d, 0x00000001, 0x0000000b,
        0x00000001, 0x00050048, 0x0000001d, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
        0x0000001d, 0x00000003, 0x0000000b, 0x00000004, 0x00020013, 0x00000002, 0x00030021,
        0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
        0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015,
        0x0000000a, 0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a,
        0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e,
        0x00000001, 0x00020014, 0x0000000f, 0x0004002b, 0x00000006, 0x00000011, 0x40400000,
        0x0004002b, 0x00000006, 0x00000012, 0xbf800000, 0x0004002b, 0x0000000a, 0x00000015,
        0x00000002, 0x00040017, 0x00000019, 0x00000006, 0x00000004, 0x00040015, 0x0000001a,
        0x00000020, 0x00000000, 0x0004002b, 0x0000001a, 0x0000001b, 0x00000001, 0x0004001c,
        0x0000001c, 0x00000006, 0x0000001b, 0x0006001e, 0x0000001d, 0x00000019, 0x00000006,
        0x0000001c, 0x0000001c, 0x00040020, 0x0000001e, 0x00000003, 0x0000001d, 0x0004003b,
        0x0000001e, 0x0000001f, 0x00000003, 0x0004002b, 0x0000000a, 0x00000020, 0x00000000,
        0x0004002b, 0x00000006, 0x00000022, 0x00000000, 0x0004002b, 0x00000006, 0x00000023,
        0x3f800000, 0x00040020, 0x00000027, 0x00000003, 0x00000019, 0x00050036, 0x00000002,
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
        0x00000028, 0x0000001f, 0x00000020, 0x0003003e, 0x00000028, 0x00000026, 0x000100fd,
        0x00010038,
    ];

    // Two numbers, the second the destination's weight taken from one:
    //
    //     #version 450
    //     layout(location = 0, index = 0) out vec4 color;
    //     layout(location = 0, index = 1) out vec4 weight;
    //     void main() {
    //         color = vec4(0.25);
    //         weight = vec4(0.5);
    //     }
    const FRAGMENT: &[u32] = &[
        0x07230203, 0x00010600, 0x0008000b, 0x0000000f, 0x00000000, 0x00020011, 0x00000001,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000,
        0x00000009, 0x0000000c, 0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002,
        0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00040005, 0x00000009,
        0x6f6c6f63, 0x00000072, 0x00040005, 0x0000000c, 0x67696577, 0x00007468, 0x00040047,
        0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x00000009, 0x00000020, 0x00000000,
        0x00040047, 0x0000000c, 0x0000001e, 0x00000000, 0x00040047, 0x0000000c, 0x00000020,
        0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
        0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020,
        0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003,
        0x0004002b, 0x00000006, 0x0000000a, 0x3e800000, 0x0007002c, 0x00000007, 0x0000000b,
        0x0000000a, 0x0000000a, 0x0000000a, 0x0000000a, 0x0004003b, 0x00000008, 0x0000000c,
        0x00000003, 0x0004002b, 0x00000006, 0x0000000d, 0x3f000000, 0x0007002c, 0x00000007,
        0x0000000e, 0x0000000d, 0x0000000d, 0x0000000d, 0x0000000d, 0x00050036, 0x00000002,
        0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0003003e, 0x00000009,
        0x0000000b, 0x0003003e, 0x0000000c, 0x0000000e, 0x000100fd, 0x00010038,
    ];

    /// How the draw stands beside other attachments.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Form {
        Alone,
        BesidePlain,
        BesideItsOwnFormat,
        BesideUnusedLocation,
        BesideWritesOff,
        BesideAtTwo,
        AfterBoth,
    }

    const FORMS: [Form; 7] = [
        Form::Alone,
        Form::BesidePlain,
        Form::BesideItsOwnFormat,
        Form::BesideUnusedLocation,
        Form::BesideWritesOff,
        Form::BesideAtTwo,
        Form::AfterBoth,
    ];

    fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1)
            .level_count(1)
    }

    struct Gpu {
        device: ash::Device,
        locations: Option<ash::khr::dynamic_rendering_local_read::Device>,
        memory: vk::PhysicalDeviceMemoryProperties,
        command: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        stages: [vk::ShaderModule; 2],
    }

    impl Gpu {
        fn allocate(
            &self,
            needs: vk::MemoryRequirements,
            flags: vk::MemoryPropertyFlags,
        ) -> Result<vk::DeviceMemory> {
            let types = self.memory.memory_types_as_slice();
            let index = (0u32..)
                .zip(types)
                .find(|(at, t)| {
                    needs.memory_type_bits >> at & 1 == 1 && t.property_flags.contains(flags)
                })
                .ok_or("no matching memory type")?
                .0;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(index);
            // SAFETY: the resource takes the type, and the memory lives to the process's exit.
            Ok(unsafe { self.device.allocate_memory(&info, None)? })
        }

        fn barrier(&self) {
            let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let every = [vk::MemoryBarrier::default()
                .src_access_mask(access)
                .dst_access_mask(access)];
            let none = vk::DependencyFlags::empty();
            // SAFETY: the command buffer records outside a rendering.
            unsafe {
                (self.device).cmd_pipeline_barrier(self.command, all, all, none, &every, &[], &[]);
            }
        }

        fn moved(&self, image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout) {
            let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let moves = [vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(range())
                .old_layout(from)
                .new_layout(to)
                .src_access_mask(access)
                .dst_access_mask(access)];
            let none = vk::DependencyFlags::empty();
            // SAFETY: the command buffer records outside a rendering, and the range is the image.
            unsafe {
                (self.device).cmd_pipeline_barrier(self.command, all, all, none, &[], &[], &moves);
            }
        }

        fn target(&self, format: vk::Format) -> Result<(vk::Image, vk::ImageView)> {
            let info = vk::ImageCreateInfo::default()
                .format(format)
                .extent(EXTENT)
                .image_type(vk::ImageType::TYPE_2D)
                .array_layers(1)
                .mip_levels(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::COLOR_ATTACHMENT);
            let d = &self.device;
            // SAFETY: an image of its own memory, bound before its view is made.
            unsafe {
                let image = d.create_image(&info, None)?;
                let needs = d.get_image_memory_requirements(image);
                let memory = self.allocate(needs, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                d.bind_image_memory(image, memory, 0)?;
                self.moved(image, vk::ImageLayout::UNDEFINED, ATTACHED);
                let info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .format(format)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .subresource_range(range());
                Ok((image, d.create_image_view(&info, None)?))
            }
        }

        /// The pipeline of a rendering of `formats`, which blends attachment 0 by the second output
        /// and writes no other, by an empty mask or, where `writes_off`, by a full one whose writes
        /// are turned off, and names `locations` where there are some.
        fn pipeline(
            &self,
            formats: &[vk::Format],
            locations: Option<&[u32]>,
            writes_off: bool,
        ) -> Result<vk::Pipeline> {
            let [vertex, fragment] = self.stages;
            let stages = [
                (vk::ShaderStageFlags::VERTEX, vertex),
                (vk::ShaderStageFlags::FRAGMENT, fragment),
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
            let viewports = [vk::Viewport {
                width: SIDE as f32,
                height: SIDE as f32,
                max_depth: 1.0,
                ..Default::default()
            }];
            let scissors = [area()];
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewports)
                .scissors(&scissors);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blends: Vec<_> = (0..formats.len())
                .map(|at| match at {
                    0 => vk::PipelineColorBlendAttachmentState::default()
                        .blend_enable(true)
                        .src_color_blend_factor(vk::BlendFactor::ONE)
                        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC1_COLOR)
                        .src_alpha_blend_factor(vk::BlendFactor::ONE)
                        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC1_ALPHA)
                        .color_write_mask(vk::ColorComponentFlags::RGBA),
                    _ if writes_off => vk::PipelineColorBlendAttachmentState::default()
                        .color_write_mask(vk::ColorComponentFlags::RGBA),
                    _ => vk::PipelineColorBlendAttachmentState::default(),
                })
                .collect();
            let enables: Vec<vk::Bool32> = (0..formats.len()).map(|at| (at == 0).into()).collect();
            let mut enables =
                vk::PipelineColorWriteCreateInfoEXT::default().color_write_enables(&enables);
            let mut blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
            if writes_off {
                blend = blend.push_next(&mut enables);
            }
            let mut rendering =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(formats);
            let mut named = vk::RenderingAttachmentLocationInfoKHR::default();
            let mut info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .color_blend_state(&blend)
                .layout(self.layout)
                .push_next(&mut rendering);
            if let Some(locations) = locations {
                named = named.color_attachment_locations(locations);
                info = info.push_next(&mut named);
            }
            let cache = vk::PipelineCache::null();
            // SAFETY: every state is given, the modules are valid, and dynamic rendering is
            // enabled.
            let made = unsafe { (self.device).create_graphics_pipelines(cache, &[info], None) };
            Ok(made.map_err(|(_, e)| e)?[0])
        }

        /// The texels of an attachment of `format` that `form` draws into, copied to `bytes` at
        /// `offset`.
        fn record(
            &self,
            format: vk::Format,
            form: Form,
            (bytes, offset): (vk::Buffer, u64),
        ) -> Result<()> {
            let (d, c) = (&self.device, self.command);
            let (image, view) = self.target(format)?;
            let other = match form {
                Form::BesideItsOwnFormat => format,
                _ => PLAIN,
            };
            let (_, beside) = self.target(other)?;
            let attachment = |view: vk::ImageView, load: vk::AttachmentLoadOp| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(ATTACHED)
                    .load_op(load)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue { float32: [0.5; 4] },
                    })
            };
            let clear = vk::AttachmentLoadOp::CLEAR;
            let none = vk::RenderingAttachmentInfo::default();
            let both = [attachment(view, clear), attachment(beside, clear)];
            let (formats, attachments): (Vec<_>, Vec<_>) = match form {
                Form::Alone => (vec![format], vec![attachment(view, clear)]),
                Form::AfterBoth => (
                    vec![format],
                    vec![attachment(view, vk::AttachmentLoadOp::LOAD)],
                ),
                Form::BesideAtTwo => (
                    vec![format, vk::Format::UNDEFINED, other],
                    vec![both[0], none, both[1]],
                ),
                _ => (vec![format, other], both.to_vec()),
            };
            let unused = [0, vk::ATTACHMENT_UNUSED];
            let locations = (form == Form::BesideUnusedLocation).then_some(&unused[..]);
            let pipeline = self.pipeline(&formats, locations, form == Form::BesideWritesOff)?;
            let graphics = vk::PipelineBindPoint::GRAPHICS;
            let info = vk::RenderingInfo::default()
                .render_area(area())
                .layer_count(1);
            // SAFETY: the views are of the rendering's formats and size, in the layouts it names,
            // and the pipeline is of those formats; the copy lies in the buffer.
            unsafe {
                if form == Form::AfterBoth {
                    d.cmd_begin_rendering(c, &info.color_attachments(&both));
                    d.cmd_end_rendering(c);
                    self.barrier();
                }
                d.cmd_begin_rendering(c, &info.color_attachments(&attachments));
                d.cmd_bind_pipeline(c, graphics, pipeline);
                if let (Some(of), Some(locations)) = (&self.locations, locations) {
                    let info = vk::RenderingAttachmentLocationInfoKHR::default()
                        .color_attachment_locations(locations);
                    of.cmd_set_rendering_attachment_locations(c, &info);
                }
                d.cmd_draw(c, 3, 1, 0, 0);
                d.cmd_end_rendering(c);
                let source = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                self.moved(image, ATTACHED, source);
                let copy = vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_extent(EXTENT)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    );
                d.cmd_copy_image_to_buffer(c, image, source, bytes, &[copy]);
            }
            Ok(())
        }
    }

    fn area() -> vk::Rect2D {
        vk::Rect2D::default().extent(vk::Extent2D {
            width: SIDE,
            height: SIDE,
        })
    }

    /// The formats of attachment 0, the bytes of a texel, and its red channel.
    type Channel = fn(&[u8]) -> f64;
    const FORMATS: [(vk::Format, usize, Channel); 3] = [
        (PLAIN, 4, |t| f64::from(t[0]) / 255.0),
        (vk::Format::A2B10G10R10_UNORM_PACK32, 4, |t| {
            f64::from(u32::from_le_bytes([t[0], t[1], t[2], t[3]]) & 1023) / 1023.0
        }),
        (vk::Format::R16G16B16A16_UNORM, 8, |t| {
            f64::from(u16::from_le_bytes([t[0], t[1]])) / 65535.0
        }),
    ];

    pub fn run() -> Result<bool> {
        let index: usize = std::env::args().nth(1).map_or(Ok(0), |at| at.parse())?;
        // SAFETY: the system's loader, and objects made through it, live to the process's exit.
        let loader = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the application info lives through the call.
        let instance = unsafe { loader.create_instance(&info, None)? };
        // SAFETY: the instance's own devices.
        let (physical, properties, families) = unsafe {
            let all = instance.enumerate_physical_devices()?;
            let physical = *all.get(index).ok_or("no such device")?;
            let families = instance.get_physical_device_queue_family_properties(physical);
            let properties = instance.get_physical_device_properties(physical);
            (physical, properties, families)
        };
        println!(
            "{} driver {:#010x}",
            properties.device_name_as_c_str()?.to_string_lossy(),
            properties.driver_version
        );
        let family = (0u32..)
            .zip(&families)
            .find(|(_, of)| of.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .ok_or("no graphics queue")?
            .0;
        // SAFETY: the physical device is the instance's.
        let listed = unsafe { instance.enumerate_device_extension_properties(physical)? };
        let lists = |name: &CStr| {
            listed
                .iter()
                .any(|of| of.extension_name_as_c_str().is_ok_and(|n| n == name))
        };
        let names = [
            ash::khr::dynamic_rendering_local_read::NAME,
            ash::ext::color_write_enable::NAME,
        ];
        let [read, off] = names.map(lists);
        let names = [(read, names[0]), (off, names[1])]
            .into_iter()
            .filter_map(|(has, name)| has.then_some(name.as_ptr()))
            .collect::<Vec<_>>();
        let mut writes =
            vk::PhysicalDeviceColorWriteEnableFeaturesEXT::default().color_write_enable(true);
        let mut local = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default()
            .dynamic_rendering_local_read(true);
        let mut core = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let features = vk::PhysicalDeviceFeatures::default()
            .dual_src_blend(true)
            .independent_blend(true);
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&features)
            .enabled_extension_names(&names)
            .push_next(&mut core);
        if read {
            info = info.push_next(&mut local);
        }
        if off {
            info = info.push_next(&mut writes);
        }
        let (mut wrong, mut at) = (0, 0u64);
        // SAFETY: the device enables what the program uses, one thread records and submits, and
        // everything lives to the process's exit.
        unsafe {
            let device = instance.create_device(physical, &info, None)?;
            let queue = device.get_device_queue(family, 0);
            let pool = vk::CommandPoolCreateInfo::default().queue_family_index(family);
            let pool = device.create_command_pool(&pool, None)?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let command = device.allocate_command_buffers(&info)?[0];
            let module = |code: &'static [u32]| {
                device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
            };
            let stages = [module(VERTEX)?, module(FRAGMENT)?];
            let layout =
                device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)?;
            let gpu = Gpu {
                locations: read.then(|| {
                    ash::khr::dynamic_rendering_local_read::Device::new(&instance, &device)
                }),
                memory: instance.get_physical_device_memory_properties(physical),
                device,
                command,
                layout,
                stages,
            };
            let d = &gpu.device;
            let each = (TEXELS * 8) as u64;
            let info = vk::BufferCreateInfo::default()
                .size(each * (FORMATS.len() * FORMS.len()) as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_DST);
            let bytes = d.create_buffer(&info, None)?;
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let memory = gpu.allocate(d.get_buffer_memory_requirements(bytes), host)?;
            d.bind_buffer_memory(bytes, memory, 0)?;
            d.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
            let skipped = |form: Form| {
                form == Form::BesideUnusedLocation && !read || form == Form::BesideWritesOff && !off
            };
            for (format, ..) in FORMATS {
                for form in FORMS {
                    if !skipped(form) {
                        gpu.record(format, form, (bytes, at))?;
                    }
                    at += each;
                }
            }
            gpu.barrier();
            d.end_command_buffer(command)?;
            let commands = [command];
            let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
            d.queue_submit(queue, &submits, vk::Fence::null())?;
            d.queue_wait_idle(queue)?;
            let mapped = d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            let mut read = mapped.cast::<u8>().cast_const();
            for (format, size, channel) in FORMATS {
                let format = format.as_raw();
                for form in FORMS {
                    let texels = std::slice::from_raw_parts(read, TEXELS * size);
                    read = read.add(each as usize);
                    if skipped(form) {
                        println!("VkFormat {format} {form:?}: the device lacks the feature");
                        continue;
                    }
                    let (mut columns, mut first) = ([0; 2], None);
                    for (at, texel) in texels.chunks(size).enumerate() {
                        let value = channel(texel);
                        if (value - 0.5).abs() > 0.004 {
                            columns[at % 2] += 1;
                            first.get_or_insert(value);
                        }
                    }
                    let [even, odd] = columns;
                    wrong += even + odd;
                    let shown = first.map_or(String::new(), |v| format!(", one of them {v:.3}"));
                    println!(
                        "VkFormat {format} {form:?}: {even} wrong in even columns, {odd} in odd ones, of {TEXELS}{shown}"
                    );
                }
            }
        }
        Ok(wrong == 0)
    }
}

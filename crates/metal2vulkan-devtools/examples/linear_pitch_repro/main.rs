//! A minimal repro for an explicit `DRM_FORMAT_MOD_LINEAR` image whose row pitch the driver takes
//! and reports back but does not read at (`VK_EXT_image_drm_format_modifier`). Linux alone: it
//! loads the system's Vulkan loader and takes the first physical device the loader lists. Its
//! shaders are `shaders.rs`, SPIR-V words with the GLSL they were compiled from.
//!
//! ```text
//! linear_pitch_repro
//! ```
//!
//! For each case of `CASES` (a format and a width) at each height of `HEIGHTS` (4 and 7 rows), it
//! prints the row pitch the driver lays the format's `VK_IMAGE_TILING_LINEAR` image at, and its
//! `DRM_FORMAT_MOD_LINEAR` image made from a modifier list, then makes the explicit
//! `DRM_FORMAT_MOD_LINEAR` image (`VkImageDrmFormatModifierExplicitCreateInfoEXT`, one plane at
//! offset 0) at each pitch of `pitches`: the row rounded up to 64 and to 128 bytes, the driver's
//! own pitch, and that plus 64, 128, 256 and 512 bytes. A pitch the driver refuses is said so. For
//! one it takes, it reads the plane back (`vkGetImageSubresourceLayout`), binds host-visible,
//! host-coherent memory, writes every texel-sized slot of the memory with its own index (slot `t`
//! holds `t` in its first component, or its low byte where a component is one byte), then reads
//! every texel: by a copy to a buffer (`vkCmdCopyImageToBuffer`, rows packed), by two compute
//! shaders, one by `texelFetch`, one by `textureLod` through a nearest sampler at the texel's
//! centre, and, of an 8-bit normalized format, by two draws of one triangle over a viewport of the
//! image's size (dynamic rendering, no attachment), whose fragment shaders read the texel at their
//! own pixel, one by `texelFetch`, one by `texture` through the nearest sampler at the pixel's
//! centre, and store it. It compares each with the slot the texel lies at by the plane's pitch. A
//! wrong texel names the slot it came from, and so the pitch the device read rows at. A `SUMMARY`
//! line counts the layouts.
//!
//! On a Radeon RX 550 (1002:699f, POLARIS12, GFX8), RADV of Mesa 26.3.2, its 4-row layouts read 4
//! taken and read wrong, 46 taken and read right, 1 refused. The four wrong ones read rows at the
//! pitch in texels rounded up to 16, in the copy and both compute reads alike: `R16G16B16A16_UINT`
//! 1831x4 at 14,656 and 14,912 bytes (read 14,720 and 14,976 apart) and `R32G32B32A32_UINT` 1831x4
//! at 29,312 and 29,568 bytes (read 29,440 and 29,696 apart). Every 1-, 2- and 4-byte texel layout
//! read right at every pitch the driver took, in every read it ran (the two draws of
//! `R8G8B8A8_UNORM` and `B8G8R8A8_UNORM` among them); the driver refused `R32G32B32A32_UINT` at
//! 29,504 bytes.
//!
//! Its 7-row layouts read 29 taken and read wrong, 21 taken and read right, 1 refused. Every layout
//! whose pitch in texels times its 7 rows is no multiple of the larger of 64 texels and 256 bytes'
//! texels read wrong in every read, its rows at the next pitch at which that product is:
//! `B8G8R8A8_UNORM` 3662x7 at 14,656 and 14,720 bytes read 14,848 apart and at 14,912 and 14,976
//! read 15,104 apart; `B8G8R8A8_UNORM` 1831x7 at 7,360 read 7,424 apart; `R16G16B16A16_UINT` 1831x7
//! at 15,104 bytes, a multiple of 256, read 15,360 apart; `R16_UINT` 1831x7 at 3,712 read 3,840
//! apart; `R8_UINT` 1831x7 at 1,856 and 2,112 read wrong. Every layout whose product is such a
//! multiple read right (`B8G8R8A8_UNORM` 3662x7 at 14,848 and 15,104, `R8_UINT` 1831x7 at 2,048 and
//! 2,304). The same pitches at 4 rows read right where the product is a multiple. The driver
//! refused `R32G32B32A32_UINT` 1831x7 at 29,760 bytes.
//!
//! Over both heights the driver took 100 layouts: 33 read wrong and 67 right, and each one read
//! wrong exactly where the product of its pitch in texels and its rows is no multiple of
//! max(64, 256 / bpe) texels: 0 mismatches.

#[cfg(target_os = "linux")]
mod shaders;

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    repro::main()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("linear_pitch_repro runs on Linux alone");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
mod repro {
    use ash::vk;
    use std::error::Error;
    use std::io::Write;

    /// The rows of the images: each case is laid at each.
    const HEIGHTS: [u32; 2] = [4, 7];

    /// How the shaders read a format's texels.
    #[derive(Clone, Copy)]
    enum Read {
        /// As an unsigned integer format, each component this many bytes.
        Uint(u64),
        /// As an 8-bit normalized format of four components, in this order in memory: red first,
        /// or blue first (`bgra`).
        Unorm8 { bgra: bool },
    }

    /// A format the repro lays: its Vulkan name, its texel's bytes, and how the shaders read it.
    #[derive(Clone, Copy)]
    struct Format {
        format: vk::Format,
        name: &'static str,
        texel: u64,
        read: Read,
    }

    const fn format((format, name): (vk::Format, &'static str), texel: u64, read: Read) -> Format {
        Format {
            format,
            name,
            texel,
            read,
        }
    }

    /// The cases: each format at 1,831 texels wide, and `B8G8R8A8_UNORM` at 3,662 as well.
    const CASES: [(Format, u32); 8] = [
        (
            format((vk::Format::R8_UINT, "R8_UINT"), 1, Read::Uint(1)),
            1831,
        ),
        (
            format((vk::Format::R16_UINT, "R16_UINT"), 2, Read::Uint(2)),
            1831,
        ),
        (
            format(
                (vk::Format::R8G8B8A8_UINT, "R8G8B8A8_UINT"),
                4,
                Read::Uint(1),
            ),
            1831,
        ),
        (
            format(
                (vk::Format::R8G8B8A8_UNORM, "R8G8B8A8_UNORM"),
                4,
                Read::Unorm8 { bgra: false },
            ),
            1831,
        ),
        (
            format(
                (vk::Format::B8G8R8A8_UNORM, "B8G8R8A8_UNORM"),
                4,
                Read::Unorm8 { bgra: true },
            ),
            1831,
        ),
        (
            format(
                (vk::Format::B8G8R8A8_UNORM, "B8G8R8A8_UNORM"),
                4,
                Read::Unorm8 { bgra: true },
            ),
            3662,
        ),
        (
            format(
                (vk::Format::R16G16B16A16_UINT, "R16G16B16A16_UINT"),
                8,
                Read::Uint(2),
            ),
            1831,
        ),
        (
            format(
                (vk::Format::R32G32B32A32_UINT, "R32G32B32A32_UINT"),
                16,
                Read::Uint(4),
            ),
            1831,
        ),
    ];

    /// The usage of every image: sampled, and copied from.
    const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
        vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw(),
    );

    /// The bytes of memory slot `t` (bytes `t * texel` to `(t + 1) * texel`): `t` in its first
    /// component, then other words of it.
    fn slot(t: u64, texel: u64) -> Vec<u8> {
        let t = t as u32;
        match texel {
            1 => vec![t as u8],
            2 => (t as u16).to_le_bytes().to_vec(),
            _ => [t, !t, t ^ 0x5a5a_5a5a, t.wrapping_mul(2_654_435_761)]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .take(texel as usize)
                .collect(),
        }
    }

    /// The slot a texel's bytes name, where its first two or four bytes hold the whole index
    /// (texels of 2 bytes and more).
    fn named(bytes: &[u8], texel: u64) -> Option<u64> {
        match texel {
            1 => None,
            2 => Some(u64::from(u16::from_le_bytes([bytes[0], bytes[1]]))),
            _ => Some(u64::from(u32::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3],
            ]))),
        }
    }

    fn say(line: &str) {
        println!("{line}");
        let _ = std::io::stdout().flush();
    }

    fn find_type(
        memory: &vk::PhysicalDeviceMemoryProperties,
        bits: u32,
        want: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        (0..memory.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && memory.memory_types[i as usize]
                    .property_flags
                    .contains(want)
        })
    }

    const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    );

    /// The shader reads: by `texelFetch`, and by `textureLod` through the nearest sampler, in a
    /// compute shader; then, of an 8-bit normalized format, by `texelFetch` and by `texture`
    /// through the nearest sampler in a draw's fragment shader.
    const READS: [&str; 4] = ["fetch", "sample", "draw fetch", "draw sample"];

    /// The stages that read the image and write the storage buffer, and push the image's size.
    const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
        vk::ShaderStageFlags::COMPUTE.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
    );

    struct Gpu {
        instance: ash::Instance,
        phys: vk::PhysicalDevice,
        device: ash::Device,
        queue: vk::Queue,
        memory: vk::PhysicalDeviceMemoryProperties,
        pool: vk::CommandPool,
        sampler: vk::Sampler,
        set_layout: vk::DescriptorSetLayout,
        layout: vk::PipelineLayout,
        /// `fetch_u`, `sample_u`, `fetch_f` and `sample_f`, in that order.
        pipelines: Vec<vk::Pipeline>,
        /// The draws of `DRAW_FETCH_F` and `DRAW_SAMPLE_F`, in that order.
        draws: Vec<vk::Pipeline>,
        descriptors: vk::DescriptorPool,
    }

    /// A buffer with its memory, mapped.
    struct Mapped {
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        bytes: *mut u8,
        len: u64,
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
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            // SAFETY: `phys` is one of `instance`'s; Vulkan 1.3 defines the chained structure,
            // which lives through the call.
            unsafe { instance.get_physical_device_properties2(phys, &mut props2) };
            let props = props2.properties;
            say(&format!(
                "device {} ({:04x}:{:04x}), driver {} {}, Vulkan {}.{}",
                props.device_name_as_c_str()?.to_string_lossy(),
                props.vendor_id,
                props.device_id,
                driver.driver_name_as_c_str()?.to_string_lossy(),
                driver.driver_info_as_c_str()?.to_string_lossy(),
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
            ));
            if vk::api_version_minor(props.api_version) < 3 {
                return Err("the device is below Vulkan 1.3".into());
            }
            let modifiers = ash::ext::image_drm_format_modifier::NAME;
            // SAFETY: `phys` is one of `instance`'s.
            let listed = unsafe { instance.enumerate_device_extension_properties(phys)? }
                .iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == modifiers));
            if !listed {
                return Err("the device lists no VK_EXT_image_drm_format_modifier".into());
            }
            // SAFETY: `phys` is one of `instance`'s.
            let family = unsafe { instance.get_physical_device_queue_family_properties(phys) }
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or("no graphics queue")? as u32;
            let priority = [1.0f32];
            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priority);
            let extensions = [modifiers.as_ptr()];
            // The draws: dynamic rendering, and stores from fragment shaders.
            let mut vulkan13 =
                vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
            let features = vk::PhysicalDeviceFeatures::default().fragment_stores_and_atomics(true);
            // SAFETY: `phys` is one of `instance`'s; every structure the create info points to
            // lives through the call.
            let device = unsafe {
                instance.create_device(
                    phys,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(std::slice::from_ref(&queue_info))
                        .enabled_extension_names(&extensions)
                        .enabled_features(&features)
                        .push_next(&mut vulkan13),
                    None,
                )?
            };
            // SAFETY: the device was made with one queue of `family`.
            let queue = unsafe { device.get_device_queue(family, 0) };
            // SAFETY: `phys` is one of `instance`'s.
            let memory = unsafe { instance.get_physical_device_memory_properties(phys) };
            // SAFETY: `device` is live; the create infos live through each call.
            let pool = unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )?
            };
            // SAFETY: as above.
            let sampler = unsafe {
                device.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::NEAREST)
                        .min_filter(vk::Filter::NEAREST)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                    None,
                )?
            };
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(STAGES),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(STAGES),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(STAGES),
            ];
            // SAFETY: as above.
            let set_layout = unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )?
            };
            let range = vk::PushConstantRange {
                stage_flags: STAGES,
                offset: 0,
                size: 8,
            };
            // SAFETY: as above.
            let layout = unsafe {
                device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&set_layout))
                        .push_constant_ranges(std::slice::from_ref(&range)),
                    None,
                )?
            };
            let mut pipelines = Vec::new();
            for words in [
                super::shaders::FETCH_U,
                super::shaders::SAMPLE_U,
                super::shaders::FETCH_F,
                super::shaders::SAMPLE_F,
            ] {
                // SAFETY: as above; the words are a valid SPIR-V module for Vulkan 1.3.
                let module = unsafe {
                    device.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(words),
                        None,
                    )?
                };
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                // SAFETY: as above.
                let made = unsafe {
                    device.create_compute_pipelines(
                        vk::PipelineCache::null(),
                        &[vk::ComputePipelineCreateInfo::default()
                            .stage(stage)
                            .layout(layout)],
                        None,
                    )
                };
                // SAFETY: the create returned; nothing else holds the module.
                unsafe { device.destroy_shader_module(module, None) };
                pipelines.push(made.map_err(|(_, result)| result)?[0]);
            }
            let mut draws = Vec::new();
            for words in [super::shaders::DRAW_FETCH_F, super::shaders::DRAW_SAMPLE_F] {
                draws.push(draw_pipeline(&device, layout, words)?);
            }
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor_count: 4,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: 4,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 4,
                },
            ];
            // SAFETY: as above.
            let descriptors = unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(4)
                        .pool_sizes(&sizes)
                        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET),
                    None,
                )?
            };
            Ok(Gpu {
                instance,
                phys,
                device,
                queue,
                memory,
                pool,
                sampler,
                set_layout,
                layout,
                pipelines,
                draws,
                descriptors,
            })
        }

        /// Whether the device offers the explicit `DRM_FORMAT_MOD_LINEAR` image of `format` at
        /// `width` by `height` for the repro's usage.
        fn offered(&self, format: vk::Format, (width, height): (u32, u32)) -> bool {
            let mut modifier = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
                .drm_format_modifier(0)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let info = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(format)
                .ty(vk::ImageType::TYPE_2D)
                .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                .usage(USAGE)
                .push_next(&mut modifier);
            let mut properties = vk::ImageFormatProperties2::default();
            // SAFETY: `phys` is one of the instance's; the chained structures live through the
            // call, and the device lists the modifier extension.
            let answer = unsafe {
                self.instance.get_physical_device_image_format_properties2(
                    self.phys,
                    &info,
                    &mut properties,
                )
            };
            answer.is_ok()
                && properties.image_format_properties.max_extent.width >= width
                && properties.image_format_properties.max_extent.height >= height
        }

        /// The image info of `format` at `width` by `height`, of `tiling`.
        fn info<'a>(
            format: vk::Format,
            (width, height): (u32, u32),
            tiling: vk::ImageTiling,
        ) -> vk::ImageCreateInfo<'a> {
            vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(tiling)
                .usage(USAGE)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::PREINITIALIZED)
        }

        /// The plane of `image`, of `aspect`.
        fn plane(&self, image: vk::Image, aspect: vk::ImageAspectFlags) -> vk::SubresourceLayout {
            let subresource = vk::ImageSubresource {
                aspect_mask: aspect,
                mip_level: 0,
                array_layer: 0,
            };
            // SAFETY: the image is the device's, of one level and one layer, and `aspect` is its
            // one plane.
            unsafe { self.device.get_image_subresource_layout(image, subresource) }
        }

        /// The row pitch the driver lays `format` at `width` by `height` at: its
        /// `VK_IMAGE_TILING_LINEAR` image's, and its `DRM_FORMAT_MOD_LINEAR` image's from a
        /// modifier list, `None` for one it does not make.
        fn own_pitches(
            &self,
            format: vk::Format,
            extent: (u32, u32),
        ) -> (Option<u64>, Option<u64>) {
            let linear = Self::info(format, extent, vk::ImageTiling::LINEAR);
            // SAFETY: the create info is complete.
            let linear = unsafe { self.device.create_image(&linear, None) }
                .ok()
                .map(|image| {
                    let pitch = self.plane(image, vk::ImageAspectFlags::COLOR).row_pitch;
                    // SAFETY: nothing holds the image, bound to nothing.
                    unsafe { self.device.destroy_image(image, None) };
                    pitch
                });
            let modifiers = [0u64];
            let mut list = vk::ImageDrmFormatModifierListCreateInfoEXT::default()
                .drm_format_modifiers(&modifiers);
            let listed = Self::info(format, extent, vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                .push_next(&mut list);
            // SAFETY: the create info and its chain live through the call.
            let listed = unsafe { self.device.create_image(&listed, None) }
                .ok()
                .map(|image| {
                    let pitch = self
                        .plane(image, vk::ImageAspectFlags::MEMORY_PLANE_0_EXT)
                        .row_pitch;
                    // SAFETY: nothing holds the image, bound to nothing.
                    unsafe { self.device.destroy_image(image, None) };
                    pitch
                });
            (linear, listed)
        }

        fn mapped(&self, len: u64, usage: vk::BufferUsageFlags) -> Result<Mapped, Box<dyn Error>> {
            let device = &self.device;
            // SAFETY: `device` is live; the create info lives through the call.
            let buffer = unsafe {
                device.create_buffer(
                    &vk::BufferCreateInfo::default().size(len).usage(usage),
                    None,
                )?
            };
            // SAFETY: the buffer is the device's.
            let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
            let ty = find_type(&self.memory, needs.memory_type_bits, HOST)
                .ok_or("no host-visible, host-coherent type for a buffer")?;
            // SAFETY: as above.
            let memory = unsafe {
                device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(needs.size)
                        .memory_type_index(ty),
                    None,
                )?
            };
            // SAFETY: the memory is the device's, unbound, of the buffer's type and size.
            unsafe { device.bind_buffer_memory(buffer, memory, 0)? };
            // SAFETY: the memory is host-visible and not mapped.
            let bytes = unsafe { device.map_memory(memory, 0, len, vk::MemoryMapFlags::empty())? };
            Ok(Mapped {
                buffer,
                memory,
                bytes: bytes.cast(),
                len,
            })
        }

        fn free(&self, mapped: Mapped) {
            // SAFETY: the device is idle; nothing else holds them.
            unsafe {
                self.device.unmap_memory(mapped.memory);
                self.device.destroy_buffer(mapped.buffer, None);
                self.device.free_memory(mapped.memory, None);
            }
        }

        /// A descriptor set of `view`, the sampler and `out`.
        fn set(
            &self,
            view: vk::ImageView,
            out: &Mapped,
        ) -> Result<vk::DescriptorSet, Box<dyn Error>> {
            // SAFETY: the pool holds four sets, given back after each layout.
            let set = unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.descriptors)
                        .set_layouts(std::slice::from_ref(&self.set_layout)),
                )?
            }[0];
            let image_info = vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: view,
                image_layout: vk::ImageLayout::GENERAL,
            };
            let sampler_info = vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: vk::ImageView::null(),
                image_layout: vk::ImageLayout::UNDEFINED,
            };
            let buffer_info = vk::DescriptorBufferInfo {
                buffer: out.buffer,
                offset: 0,
                range: out.len,
            };
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&image_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&sampler_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&buffer_info)),
            ];
            // SAFETY: the set, view, sampler and buffer are live and unused by any submission.
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
            Ok(set)
        }
    }

    /// A draw's pipeline of `DRAW_VERT` and the fragment shader `words`, of `layout`, for dynamic
    /// rendering with no attachment: one triangle list, no culling, one sample, its viewport and
    /// scissor set at the draw.
    fn draw_pipeline(
        device: &ash::Device,
        layout: vk::PipelineLayout,
        words: &[u32],
    ) -> Result<vk::Pipeline, Box<dyn Error>> {
        let mut modules = Vec::new();
        for code in [super::shaders::DRAW_VERT, words] {
            // SAFETY: `device` is live; the words are a valid SPIR-V module for Vulkan 1.3.
            let module = unsafe {
                device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
            };
            match module {
                Ok(module) => modules.push(module),
                Err(result) => {
                    for &made in &modules {
                        // SAFETY: nothing else holds the modules made so far.
                        unsafe { device.destroy_shader_module(made, None) };
                    }
                    return Err(result.into());
                }
            }
        }
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(modules[0])
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(modules[1])
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend = vk::PipelineColorBlendStateCreateInfo::default();
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);
        // SAFETY: every structure the create info points to lives through the call; the device
        // was made with dynamic rendering.
        let made =
            unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
        for module in modules {
            // SAFETY: the create returned; nothing else holds the modules.
            unsafe { device.destroy_shader_module(module, None) };
        }
        Ok(made.map_err(|(_, result)| result)?[0])
    }

    /// The pitches the repro asks for a row of `row` bytes of texels of `texel` bytes, where the
    /// driver's own pitch is `own`: whole texels, each at least the row, in order.
    fn pitches(row: u64, texel: u64, own: u64) -> Vec<u64> {
        let mut pitches: Vec<u64> = [
            row.next_multiple_of(64),
            row.next_multiple_of(128),
            own,
            own + 64,
            own + 128,
            own + 256,
            own + 512,
        ]
        .into_iter()
        .filter(|&p| p >= row && p % texel == 0)
        .collect();
        pitches.sort_unstable();
        pitches.dedup();
        pitches
    }

    /// How the texels read by `got` differ from the slots they lie at by `pitch`, the image
    /// `width` texels of `texel` bytes wide and `height` rows: `None` where all are right, else
    /// the count and the first.
    fn wrong(
        got: impl Fn(u64, u64) -> Vec<u8>,
        (width, height, texel, pitch): (u32, u32, u64, u64),
    ) -> Option<String> {
        let mut count = 0u64;
        let mut first = None;
        for y in 0..u64::from(height) {
            for x in 0..u64::from(width) {
                let t = (y * pitch + x * texel) / texel;
                let want = slot(t, texel);
                let read = got(x, y);
                if read != want {
                    count += 1;
                    first.get_or_insert((x, y, read));
                }
            }
        }
        let (x, y, read) = first?;
        let from = match named(&read, texel) {
            Some(t) if y > 0 && t * texel >= x * texel && (t * texel - x * texel) % y == 0 => {
                format!(
                    ", which holds slot {t} (byte {}): rows read {} bytes apart",
                    t * texel,
                    (t * texel - x * texel) / y
                )
            }
            Some(t) => format!(", which holds slot {t} (byte {})", t * texel),
            None => String::new(),
        };
        let all = u64::from(width) * u64::from(height);
        Some(format!(
            "WRONG: {count} of {all} texels, the first at ({x}, {y}){from}"
        ))
    }

    /// The bytes in memory order of the texel a shader wrote as `words`, of format `f`.
    fn shader_bytes(f: Format, words: &[u32]) -> Vec<u8> {
        match f.read {
            Read::Uint(component) => words[..(f.texel / component) as usize]
                .iter()
                .flat_map(|w| w.to_le_bytes()[..component as usize].to_vec())
                .collect(),
            Read::Unorm8 { bgra: false } => words.iter().map(|&w| w as u8).collect(),
            Read::Unorm8 { bgra: true } => [words[2], words[1], words[0], words[3]]
                .iter()
                .map(|&w| w as u8)
                .collect(),
        }
    }

    /// The explicit image of `case` at `pitch`: made, filled, copied, fetched and sampled, and
    /// compared. `Ok(None)` where the driver refuses its plane.
    fn layout(
        gpu: &Gpu,
        (f, width, height): (Format, u32, u32),
        pitch: u64,
    ) -> Result<Option<bool>, Box<dyn Error>> {
        let device = &gpu.device;
        let planes = [vk::SubresourceLayout {
            offset: 0,
            size: 0,
            row_pitch: pitch,
            array_pitch: 0,
            depth_pitch: 0,
        }];
        let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(0)
            .plane_layouts(&planes);
        let info = Gpu::info(
            f.format,
            (width, height),
            vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
        )
        .push_next(&mut explicit);
        let what = format!("{} {width}x{height} at pitch {pitch}", f.name);
        // SAFETY: the create info and its chain live through the call; the device offers the
        // modifier's image for the format and usage.
        let image = match unsafe { device.create_image(&info, None) } {
            Ok(image) => image,
            Err(vk::Result::ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT) => {
                say(&format!(
                    "  {what}: refused (VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT)"
                ));
                return Ok(None);
            }
            Err(result) => return Err(format!("{what}: vkCreateImage: {result:?}").into()),
        };
        let laid = gpu.plane(image, vk::ImageAspectFlags::MEMORY_PLANE_0_EXT);
        // SAFETY: the image is the device's.
        let needs = unsafe { device.get_image_memory_requirements(image) };
        let ty = find_type(&gpu.memory, needs.memory_type_bits, HOST)
            .ok_or("no host-visible, host-coherent type for the linear image")?;
        let len = needs
            .size
            .max(laid.offset + laid.row_pitch * u64::from(height));
        // SAFETY: `device` is live; the allocate info lives through the call.
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(len)
                    .memory_type_index(ty),
                None,
            )?
        };
        // SAFETY: the memory is unbound, of a type the image takes, at least its size.
        unsafe { device.bind_image_memory(image, memory, 0)? };
        // SAFETY: the memory is host-visible and not mapped.
        let bytes: *mut u8 =
            unsafe { device.map_memory(memory, 0, len, vk::MemoryMapFlags::empty())? }.cast();
        for t in 0..len / f.texel {
            let s = slot(t, f.texel);
            // SAFETY: slot `t` lies within the mapping of `len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    s.as_ptr(),
                    bytes.add((t * f.texel) as usize),
                    s.len(),
                )
            };
        }
        let texels = u64::from(width) * u64::from(height);
        let copied = gpu.mapped(texels * f.texel, vk::BufferUsageFlags::TRANSFER_DST)?;
        // The compute shaders' reads, and of an 8-bit normalized format the draws' too.
        let reads = match f.read {
            Read::Uint(_) => 2,
            Read::Unorm8 { .. } => READS.len(),
        };
        let mut outs = Vec::new();
        for _ in &READS[..reads] {
            outs.push(gpu.mapped(texels * 16, vk::BufferUsageFlags::STORAGE_BUFFER)?);
        }
        // SAFETY: the image is bound and was made with sampled usage.
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(f.format)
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
        let mut sets = Vec::new();
        for out in &outs {
            sets.push(gpu.set(view, out)?);
        }
        let pipelines = match f.read {
            Read::Uint(_) => [gpu.pipelines[0], gpu.pipelines[1]],
            Read::Unorm8 { .. } => [gpu.pipelines[2], gpu.pipelines[3]],
        };
        // SAFETY: the pool is the device's.
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(gpu.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?
        }[0];
        let color = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: every handle recorded is live through the submission, which is waited on
        // below; the host's writes precede the submission.
        unsafe {
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            // The host's bytes, kept: the image leaves the preinitialized layout for the general
            // one, in which a linear image's memory is host-accessible.
            let to_general = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::PREINITIALIZED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(color);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_general],
            );
            device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::GENERAL,
                copied.buffer,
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
                        width,
                        height,
                        depth: 1,
                    },
                }],
            );
            let mut size = [0u8; 8];
            size[0..4].copy_from_slice(&width.to_ne_bytes());
            size[4..8].copy_from_slice(&height.to_ne_bytes());
            for (pipeline, &set) in pipelines.iter().zip(&sets) {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, *pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    gpu.layout,
                    0,
                    &[set],
                    &[],
                );
                device.cmd_push_constants(cmd, gpu.layout, STAGES, 0, &size);
                device.cmd_dispatch(cmd, (texels as u32).div_ceil(64), 1, 1);
            }
            if reads > 2 {
                let area = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                };
                let rendering = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1);
                device.cmd_begin_rendering(cmd, &rendering);
                let viewport = vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: width as f32,
                    height: height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                device.cmd_set_viewport(cmd, 0, &[viewport]);
                device.cmd_set_scissor(cmd, 0, &[area]);
                for (pipeline, &set) in gpu.draws.iter().zip(&sets[2..]) {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *pipeline);
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        gpu.layout,
                        0,
                        &[set],
                        &[],
                    );
                    device.cmd_push_constants(cmd, gpu.layout, STAGES, 0, &size);
                    device.cmd_draw(cmd, 3, 1, 0, 0);
                }
                device.cmd_end_rendering(cmd);
            }
            let to_host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[to_host],
                &[],
                &[],
            );
            device.end_command_buffer(cmd)?;
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            device.queue_submit(
                gpu.queue,
                &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))],
                fence,
            )?;
            device.wait_for_fences(&[fence], true, u64::MAX)?;
            device.destroy_fence(fence, None);
        }
        let shape = (width, height, f.texel, laid.row_pitch);
        let copy = wrong(
            |x, y| {
                let at = ((y * u64::from(width) + x) * f.texel) as usize;
                // SAFETY: the copy's rows are packed in the mapping, done and visible to the
                // host.
                unsafe { std::slice::from_raw_parts(copied.bytes.add(at), f.texel as usize) }
                    .to_vec()
            },
            shape,
        );
        let mut said = vec![format!("copy {}", copy.as_deref().unwrap_or("right"))];
        let mut right = copy.is_none();
        for (read, out) in READS.iter().zip(&outs) {
            let shader = wrong(
                |x, y| {
                    let at = ((y * u64::from(width) + x) * 16) as usize;
                    // SAFETY: the shader's texels are packed in the mapping, done and visible
                    // to the host.
                    let words =
                        unsafe { std::slice::from_raw_parts(out.bytes.add(at).cast::<u32>(), 4) };
                    shader_bytes(f, words)
                },
                shape,
            );
            right &= shader.is_none();
            said.push(format!("{read} {}", shader.as_deref().unwrap_or("right")));
        }
        say(&format!(
            "  {what}: laid at {}, pitch {}; {}",
            laid.offset,
            laid.row_pitch,
            said.join("; ")
        ));
        // SAFETY: the submission is done; nothing else holds these.
        unsafe {
            device.free_command_buffers(gpu.pool, &[cmd]);
            device.free_descriptor_sets(gpu.descriptors, &sets)?;
            device.destroy_image_view(view, None);
            device.unmap_memory(memory);
            device.destroy_image(image, None);
            device.free_memory(memory, None);
        }
        gpu.free(copied);
        for out in outs {
            gpu.free(out);
        }
        Ok(Some(right))
    }

    pub(crate) fn main() -> Result<(), Box<dyn Error>> {
        // SAFETY: the loader is the system's Vulkan loader, loaded once and kept for the
        // process.
        let entry = unsafe { ash::Entry::load()? };
        let gpu = Gpu::new(&entry)?;
        let (mut right, mut wrong, mut refused) = (0, 0, 0);
        for height in HEIGHTS {
            for (f, width) in CASES {
                let row = u64::from(width) * f.texel;
                if !gpu.offered(f.format, (width, height)) {
                    say(&format!(
                        "{} {width}x{height}: the modifier's image not offered",
                        f.name
                    ));
                    continue;
                }
                let (linear, listed) = gpu.own_pitches(f.format, (width, height));
                let shown =
                    |pitch: Option<u64>| pitch.map_or("none".to_string(), |p| p.to_string());
                say(&format!(
                    "{} {width}x{height}, row {row} bytes: the driver's own pitch {} (LINEAR \
                     tiling), {} (DRM_FORMAT_MOD_LINEAR from a list)",
                    f.name,
                    shown(linear),
                    shown(listed)
                ));
                let own = listed.or(linear).unwrap_or(row.next_multiple_of(256));
                for pitch in pitches(row, f.texel, own) {
                    match layout(&gpu, (f, width, height), pitch)? {
                        None => refused += 1,
                        Some(true) => right += 1,
                        Some(false) => wrong += 1,
                    }
                }
            }
        }
        say(&format!(
            "SUMMARY {wrong} layouts taken and read wrong, {right} taken and read right, {refused} \
             refused"
        ));
        // SAFETY: the device is idle; nothing else holds these.
        unsafe {
            gpu.device.destroy_descriptor_pool(gpu.descriptors, None);
            for &pipeline in gpu.pipelines.iter().chain(&gpu.draws) {
                gpu.device.destroy_pipeline(pipeline, None);
            }
            gpu.device.destroy_pipeline_layout(gpu.layout, None);
            gpu.device
                .destroy_descriptor_set_layout(gpu.set_layout, None);
            gpu.device.destroy_sampler(gpu.sampler, None);
            gpu.device.destroy_command_pool(gpu.pool, None);
            gpu.device.destroy_device(None);
            gpu.instance.destroy_instance(None);
        }
        Ok(())
    }
}

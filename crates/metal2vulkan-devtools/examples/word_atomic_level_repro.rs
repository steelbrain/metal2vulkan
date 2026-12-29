//! A minimal repro for 64-bit image atomics through a view of a level or a layer other than the
//! first. Linux and Windows. It loads the system's Vulkan loader and takes each physical device with
//! `shaderImageInt64Atomics` in turn.
//!
//! It clears a 16x16 `R64_UINT` image of two levels and two layers to 0, makes a 2D storage view of
//! one level of one layer, and lets 8x8 invocations each give the texel of its own place a number of
//! its own by `imageAtomicMax`. Then it copies every level and layer out and prints which of them
//! holds the numbers. It does so for each level and layer, on an image of its own. Every step stands
//! between two full barriers.
//!
//! Mesa's Intel driver computes such an atomic's address in the shader, from the image's address, its
//! pitches and the view's first layer, and leaves the view's level out: at 26.2.6 on an Iris Xe the
//! numbers for level 1 land in level 0 of the same layer.
//!
//! It exits 0 where every number was in its place on every device, 1 where one was not, and 2 where
//! it could not try.

#[cfg(any(target_os = "linux", windows))]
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

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("word_atomic_level_repro runs on Linux and Windows alone");
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    /// The shader, as glslang compiles it (`glslangValidator -V --target-env vulkan1.3`), without its
    /// names.
    ///
    /// ```glsl
    /// #version 460
    /// #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
    /// #extension GL_EXT_shader_image_int64 : require
    /// #extension GL_EXT_shader_atomic_int64 : require
    /// layout(local_size_x = 1) in;
    /// layout(set = 0, binding = 0, r64ui) uniform u64image2D texels;
    ///
    /// void main() {
    ///     ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    ///     imageAtomicMax(texels, at, uint64_t(8 * at.y + at.x + 1));
    /// }
    /// ```
    const UPDATE: [u32; 236] = [
        0x07230203, 0x00010600, 0x0008000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001,
        0x00020011, 0x0000000b, 0x00020011, 0x0000000c, 0x00020011, 0x00001398, 0x0008000a,
        0x5f565053, 0x5f545845, 0x64616873, 0x695f7265, 0x6567616d, 0x746e695f, 0x00003436,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0007000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000,
        0x0000000d, 0x00000015, 0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001,
        0x00000001, 0x00040047, 0x0000000d, 0x0000000b, 0x0000001c, 0x00040047, 0x00000015,
        0x00000021, 0x00000000, 0x00040047, 0x00000015, 0x00000022, 0x00000000, 0x00020013,
        0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020,
        0x00000001, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008,
        0x00000007, 0x00000007, 0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x00040017,
        0x0000000b, 0x0000000a, 0x00000003, 0x00040020, 0x0000000c, 0x00000001, 0x0000000b,
        0x0004003b, 0x0000000c, 0x0000000d, 0x00000001, 0x00040017, 0x0000000e, 0x0000000a,
        0x00000002, 0x00040015, 0x00000012, 0x00000040, 0x00000000, 0x00090019, 0x00000013,
        0x00000012, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000002, 0x00000028,
        0x00040020, 0x00000014, 0x00000000, 0x00000013, 0x0004003b, 0x00000014, 0x00000015,
        0x00000000, 0x0004002b, 0x00000006, 0x00000017, 0x00000008, 0x0004002b, 0x0000000a,
        0x00000018, 0x00000001, 0x00040020, 0x00000019, 0x00000007, 0x00000006, 0x0004002b,
        0x0000000a, 0x0000001d, 0x00000000, 0x0004002b, 0x00000006, 0x00000021, 0x00000001,
        0x00040015, 0x00000023, 0x00000040, 0x00000001, 0x00040020, 0x00000026, 0x0000000b,
        0x00000012, 0x0006002c, 0x0000000b, 0x00000029, 0x00000018, 0x00000018, 0x00000018,
        0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
        0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003d, 0x0000000b, 0x0000000f,
        0x0000000d, 0x0007004f, 0x0000000e, 0x00000010, 0x0000000f, 0x0000000f, 0x00000000,
        0x00000001, 0x0004007c, 0x00000007, 0x00000011, 0x00000010, 0x0003003e, 0x00000009,
        0x00000011, 0x0004003d, 0x00000007, 0x00000016, 0x00000009, 0x00050041, 0x00000019,
        0x0000001a, 0x00000009, 0x00000018, 0x0004003d, 0x00000006, 0x0000001b, 0x0000001a,
        0x00050084, 0x00000006, 0x0000001c, 0x00000017, 0x0000001b, 0x00050041, 0x00000019,
        0x0000001e, 0x00000009, 0x0000001d, 0x0004003d, 0x00000006, 0x0000001f, 0x0000001e,
        0x00050080, 0x00000006, 0x00000020, 0x0000001c, 0x0000001f, 0x00050080, 0x00000006,
        0x00000022, 0x00000020, 0x00000021, 0x00040072, 0x00000023, 0x00000024, 0x00000022,
        0x0004007c, 0x00000012, 0x00000025, 0x00000024, 0x0006003c, 0x00000026, 0x00000027,
        0x00000015, 0x00000016, 0x0000001d, 0x000700ef, 0x00000012, 0x00000028, 0x00000027,
        0x00000018, 0x0000001d, 0x00000025, 0x000100fd, 0x00010038,
    ];

    const FORMAT: vk::Format = vk::Format::R64_UINT;
    const SIDE: u32 = 16;
    const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;
    /// Each level and layer, in the order the buffer holds them.
    const PLACES: [(u32, u32); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
    /// The texels the buffer holds for a place: as many as a level 0 has.
    const TEXELS: usize = (SIDE * SIDE) as usize;

    struct Gpu {
        device: ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
        command: vk::CommandBuffer,
        queue: vk::Queue,
        set_layout: vk::DescriptorSetLayout,
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
    }

    fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(2)
            .layer_count(2)
    }

    /// What is made on a device lives until the process ends.
    fn gpu(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Gpu> {
        let mut texels = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
            .shader_image_int64_atomics(true);
        let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        // Queue family 0 is taken to run compute.
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let extensions = [ash::ext::shader_image_atomic_int64::NAME.as_ptr()];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .enabled_features(&features)
            .push_next(&mut texels);
        // SAFETY: the device lists the extension and the features, the infos live through their
        // calls, and the module's words are a valid shader's.
        unsafe {
            let device = instance.create_device(physical, &info, None)?;
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let set_layout = device.create_descriptor_set_layout(&info, None)?;
            let layouts = [set_layout];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let layout = device.create_pipeline_layout(&info, None)?;
            let info = vk::ShaderModuleCreateInfo::default().code(&UPDATE);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(device.create_shader_module(&info, None)?)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let none = vk::PipelineCache::null();
            let pipeline = (device.create_compute_pipelines(none, &info, None))
                .map_err(|(_, error)| error)?[0];
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = device.create_command_pool(&info, None)?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            Ok(Gpu {
                command: device.allocate_command_buffers(&info)?[0],
                queue: device.get_device_queue(0, 0),
                memory: instance.get_physical_device_memory_properties(physical),
                device,
                set_layout,
                layout,
                pipeline,
            })
        }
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
            // SAFETY: the type is one of the device's.
            Ok(unsafe { self.device.allocate_memory(&info, None)? })
        }

        fn image(&self) -> Result<vk::Image> {
            let usage = vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST;
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(FORMAT)
                .extent(vk::Extent3D {
                    width: SIDE,
                    height: SIDE,
                    depth: 1,
                })
                .mip_levels(2)
                .array_layers(2)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage);
            // SAFETY: a device with the feature stores the format, and the memory is of a type the
            // image can use.
            unsafe {
                let image = self.device.create_image(&info, None)?;
                let needs = self.device.get_image_memory_requirements(image);
                let memory = self.allocate(needs, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                self.device.bind_image_memory(image, memory, 0)?;
                Ok(image)
            }
        }

        /// A set that holds the 2D view of `image`'s `level` and `layer` alone.
        fn set(&self, image: vk::Image, (level, layer): (u32, u32)) -> Result<vk::DescriptorSet> {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(FORMAT)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: level,
                    level_count: 1,
                    base_array_layer: layer,
                    layer_count: 1,
                });
            let device = &self.device;
            // SAFETY: the image holds the range, and the set is not in use while it is written.
            unsafe {
                let view = device.create_image_view(&info, None)?;
                let sizes = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)];
                let info = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes);
                let layouts = [self.set_layout];
                let info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(device.create_descriptor_pool(&info, None)?)
                    .set_layouts(&layouts);
                let set = device.allocate_descriptor_sets(&info)?[0];
                let images = [vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(GENERAL)];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&images);
                device.update_descriptor_sets(&[write], &[]);
                Ok(set)
            }
        }

        /// A move of `image` between two layouts, behind and ahead of every command.
        fn to(&self, image: vk::Image, from: vk::ImageLayout) {
            let every = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let to = vk::ImageMemoryBarrier::default()
                .src_access_mask(every)
                .dst_access_mask(every)
                .old_layout(from)
                .new_layout(GENERAL)
                .image(image)
                .subresource_range(range());
            // SAFETY: the command buffer is recording, and the image is the device's.
            unsafe {
                let none = vk::DependencyFlags::empty();
                (self.device).cmd_pipeline_barrier(self.command, all, all, none, &[], &[], &[to]);
            }
        }

        /// Runs the shader over `place` of an image of zeros, and returns every place's texels.
        fn texels(&self, place: (u32, u32)) -> Result<Vec<u64>> {
            let device = &self.device;
            let count = PLACES.len() * TEXELS;
            let info = vk::BufferCreateInfo::default()
                .size(8 * count as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_DST);
            let image = self.image()?;
            let sets = [self.set(image, place)?];
            let copies: Vec<_> = (0u64..)
                .zip(PLACES)
                .map(|(i, (level, layer))| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(8 * i * TEXELS as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: level,
                            base_array_layer: layer,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: SIDE >> level,
                            height: SIDE >> level,
                            depth: 1,
                        })
                })
                .collect();
            let host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            // SAFETY: the command buffer is recorded and waited for before its next use, the image
            // is in the general layout for each command, the buffer holds the texels of every place,
            // and is mapped and read after the work's end.
            unsafe {
                let bytes = device.create_buffer(&info, None)?;
                let flags =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                let memory = self.allocate(device.get_buffer_memory_requirements(bytes), flags)?;
                device.bind_buffer_memory(bytes, memory, 0)?;
                let flags = vk::MemoryMapFlags::empty();
                let read = device.map_memory(memory, 0, vk::WHOLE_SIZE, flags)?;
                read.write_bytes(0, 8 * count);

                let command = self.command;
                device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
                self.to(image, vk::ImageLayout::UNDEFINED);
                let zero = vk::ClearColorValue::default();
                device.cmd_clear_color_image(command, image, GENERAL, &zero, &[range()]);
                self.to(image, GENERAL);
                let compute = vk::PipelineBindPoint::COMPUTE;
                device.cmd_bind_pipeline(command, compute, self.pipeline);
                device.cmd_bind_descriptor_sets(command, compute, self.layout, 0, &sets, &[]);
                device.cmd_dispatch(command, 8, 8, 1);
                self.to(image, GENERAL);
                device.cmd_copy_image_to_buffer(command, image, GENERAL, bytes, &copies);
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
                let commands = [command];
                let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
                device.queue_submit(self.queue, &submit, vk::Fence::null())?;
                device.queue_wait_idle(self.queue)?;
                Ok(std::slice::from_raw_parts(read.cast::<u64>(), count).to_vec())
            }
        }
    }

    /// Runs every place on every device with the feature, and answers whether each held its numbers
    /// and no other place did.
    pub(crate) fn run() -> Result<bool> {
        // SAFETY: the loader is the system's Vulkan loader, kept for the process.
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the infos live through their calls, and the instance until the process ends.
        let (instance, devices) = unsafe {
            let instance = entry.create_instance(&info, None)?;
            let devices = instance.enumerate_physical_devices()?;
            (instance, devices)
        };
        let (mut right, mut tried) = (true, false);
        for physical in devices {
            let mut texels = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut texels);
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            // SAFETY: `physical` is `instance`'s, and the chains live through the calls.
            unsafe {
                instance.get_physical_device_features2(physical, &mut features);
                instance.get_physical_device_properties2(physical, &mut properties);
            }
            let long = features.features.shader_int64 == vk::TRUE;
            let properties = properties.properties;
            let name = properties.device_name_as_c_str()?.to_string_lossy();
            println!(
                "device {name}, driver {} {}",
                driver.driver_name_as_c_str()?.to_string_lossy(),
                driver.driver_info_as_c_str()?.to_string_lossy(),
            );
            if !long || texels.shader_image_int64_atomics == vk::FALSE {
                println!("  no 64-bit image atomics");
                continue;
            }
            tried = true;
            let gpu = gpu(&instance, physical)?;
            for place in PLACES {
                let texels = gpu.texels(place)?;
                let mut found = Vec::new();
                for (at, held) in PLACES.into_iter().zip(texels.chunks(TEXELS)) {
                    let row = (SIDE >> at.0) as usize;
                    let number = |x: usize, y: usize| (8 * y + x + 1) as u64;
                    let all = (0..64).all(|i| held[i / 8 * row + i % 8] == number(i % 8, i / 8));
                    if all {
                        found.push(at);
                    } else if held.iter().any(|&texel| texel != 0) {
                        println!("  level {} layer {}: other texels", at.0, at.1);
                        right = false;
                    }
                }
                let good = found == [place];
                right &= good;
                let (level, layer) = place;
                let verdict = if good { "right" } else { "WRONG" };
                println!("  view of level {level}, layer {layer}: written {found:?}: {verdict}");
            }
        }
        match tried {
            true => Ok(right),
            false => Err("no device has 64-bit image atomics".into()),
        }
    }
}

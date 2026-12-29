//! A minimal repro for a compiler that ends the process on a loop which only adds up a 64-bit
//! counter. Linux and Windows. It loads the system's Vulkan loader and makes two compute pipelines on
//! each physical device with `shaderInt64`; it runs neither.
//!
//! Both shaders add the numbers below a count read from a buffer. The first keeps the low 32 bits of
//! the sum, the second bits 5 to 36. A driver that makes both ends each device's lines with "both
//! made". NVIDIA's 615.71.09 on an RTX 5080 Laptop GPU makes the first and ends the process in the
//! second's `vkCreateComputePipelines`, with an illegal instruction in its compiler's library, so the
//! last line printed names the pipeline. Its 620.85.02 on an RTX 2080 makes both.
//!
//! It exits 0 where every device made both, and 2 where it could not try.

#[cfg(any(target_os = "linux", windows))]
fn main() -> std::process::ExitCode {
    match repro::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::from(2)
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("counter_sum_repro runs on Linux and Windows alone");
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    // The shaders, as glslang compiles them (`glslangValidator -V --target-env vulkan1.3`), without
    // their names.

    /// ```glsl
    /// #version 460
    /// #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
    /// layout(local_size_x = 1) in;
    /// layout(set = 0, binding = 0) buffer Words { uint count; uint result; };
    ///
    /// void main() {
    ///     uint64_t n = uint64_t(count);
    ///     uint64_t s = 0ul;
    ///     for (uint64_t i = 0ul; i < n; ++i)
    ///         s += i;
    ///     result = uint(s >> 5);
    /// }
    /// ```
    const SUM: [u32; 261] = [
        0x07230203, 0x00010600, 0x0008000b, 0x0000002f, 0x00000000, 0x00020011, 0x00000001,
        0x00020011, 0x0000000b, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
        0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000004,
        0x6e69616d, 0x00000000, 0x0000000c, 0x00060010, 0x00000004, 0x00000011, 0x00000001,
        0x00000001, 0x00000001, 0x00030047, 0x0000000a, 0x00000002, 0x00050048, 0x0000000a,
        0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000a, 0x00000001, 0x00000023,
        0x00000004, 0x00040047, 0x0000000c, 0x00000021, 0x00000000, 0x00040047, 0x0000000c,
        0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
        0x00040015, 0x00000006, 0x00000040, 0x00000000, 0x00040020, 0x00000007, 0x00000007,
        0x00000006, 0x00040015, 0x00000009, 0x00000020, 0x00000000, 0x0004001e, 0x0000000a,
        0x00000009, 0x00000009, 0x00040020, 0x0000000b, 0x0000000c, 0x0000000a, 0x0004003b,
        0x0000000b, 0x0000000c, 0x0000000c, 0x00040015, 0x0000000d, 0x00000020, 0x00000001,
        0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x0000000c,
        0x00000009, 0x0005002b, 0x00000006, 0x00000014, 0x00000000, 0x00000000, 0x00020014,
        0x0000001d, 0x00040015, 0x00000023, 0x00000040, 0x00000001, 0x0005002b, 0x00000023,
        0x00000024, 0x00000001, 0x00000000, 0x0004002b, 0x0000000d, 0x00000026, 0x00000001,
        0x0004002b, 0x0000000d, 0x00000028, 0x00000005, 0x00040017, 0x0000002c, 0x00000009,
        0x00000003, 0x0004002b, 0x00000009, 0x0000002d, 0x00000001, 0x0006002c, 0x0000002c,
        0x0000002e, 0x0000002d, 0x0000002d, 0x0000002d, 0x00050036, 0x00000002, 0x00000004,
        0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000007, 0x00000008,
        0x00000007, 0x0004003b, 0x00000007, 0x00000013, 0x00000007, 0x0004003b, 0x00000007,
        0x00000015, 0x00000007, 0x00050041, 0x0000000f, 0x00000010, 0x0000000c, 0x0000000e,
        0x0004003d, 0x00000009, 0x00000011, 0x00000010, 0x00040071, 0x00000006, 0x00000012,
        0x00000011, 0x0003003e, 0x00000008, 0x00000012, 0x0003003e, 0x00000013, 0x00000014,
        0x0003003e, 0x00000015, 0x00000014, 0x000200f9, 0x00000016, 0x000200f8, 0x00000016,
        0x000400f6, 0x00000018, 0x00000019, 0x00000000, 0x000200f9, 0x0000001a, 0x000200f8,
        0x0000001a, 0x0004003d, 0x00000006, 0x0000001b, 0x00000015, 0x0004003d, 0x00000006,
        0x0000001c, 0x00000008, 0x000500b0, 0x0000001d, 0x0000001e, 0x0000001b, 0x0000001c,
        0x000400fa, 0x0000001e, 0x00000017, 0x00000018, 0x000200f8, 0x00000017, 0x0004003d,
        0x00000006, 0x0000001f, 0x00000015, 0x0004003d, 0x00000006, 0x00000020, 0x00000013,
        0x00050080, 0x00000006, 0x00000021, 0x00000020, 0x0000001f, 0x0003003e, 0x00000013,
        0x00000021, 0x000200f9, 0x00000019, 0x000200f8, 0x00000019, 0x0004003d, 0x00000006,
        0x00000022, 0x00000015, 0x00050080, 0x00000006, 0x00000025, 0x00000022, 0x00000024,
        0x0003003e, 0x00000015, 0x00000025, 0x000200f9, 0x00000016, 0x000200f8, 0x00000018,
        0x0004003d, 0x00000006, 0x00000027, 0x00000013, 0x000500c2, 0x00000006, 0x00000029,
        0x00000027, 0x00000028, 0x00040071, 0x00000009, 0x0000002a, 0x00000029, 0x00050041,
        0x0000000f, 0x0000002b, 0x0000000c, 0x00000026, 0x0003003e, 0x0000002b, 0x0000002a,
        0x000100fd, 0x00010038,
    ];

    /// [`SUM`] with `result = uint(s);` for its last line.
    const LOW: [u32; 252] = [
        0x07230203, 0x00010600, 0x0008000b, 0x0000002d, 0x00000000, 0x00020011, 0x00000001,
        0x00020011, 0x0000000b, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
        0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000004,
        0x6e69616d, 0x00000000, 0x0000000c, 0x00060010, 0x00000004, 0x00000011, 0x00000001,
        0x00000001, 0x00000001, 0x00030047, 0x0000000a, 0x00000002, 0x00050048, 0x0000000a,
        0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000a, 0x00000001, 0x00000023,
        0x00000004, 0x00040047, 0x0000000c, 0x00000021, 0x00000000, 0x00040047, 0x0000000c,
        0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
        0x00040015, 0x00000006, 0x00000040, 0x00000000, 0x00040020, 0x00000007, 0x00000007,
        0x00000006, 0x00040015, 0x00000009, 0x00000020, 0x00000000, 0x0004001e, 0x0000000a,
        0x00000009, 0x00000009, 0x00040020, 0x0000000b, 0x0000000c, 0x0000000a, 0x0004003b,
        0x0000000b, 0x0000000c, 0x0000000c, 0x00040015, 0x0000000d, 0x00000020, 0x00000001,
        0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x0000000c,
        0x00000009, 0x0005002b, 0x00000006, 0x00000014, 0x00000000, 0x00000000, 0x00020014,
        0x0000001d, 0x00040015, 0x00000023, 0x00000040, 0x00000001, 0x0005002b, 0x00000023,
        0x00000024, 0x00000001, 0x00000000, 0x0004002b, 0x0000000d, 0x00000026, 0x00000001,
        0x00040017, 0x0000002a, 0x00000009, 0x00000003, 0x0004002b, 0x00000009, 0x0000002b,
        0x00000001, 0x0006002c, 0x0000002a, 0x0000002c, 0x0000002b, 0x0000002b, 0x0000002b,
        0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
        0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000007, 0x00000013,
        0x00000007, 0x0004003b, 0x00000007, 0x00000015, 0x00000007, 0x00050041, 0x0000000f,
        0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000009, 0x00000011, 0x00000010,
        0x00040071, 0x00000006, 0x00000012, 0x00000011, 0x0003003e, 0x00000008, 0x00000012,
        0x0003003e, 0x00000013, 0x00000014, 0x0003003e, 0x00000015, 0x00000014, 0x000200f9,
        0x00000016, 0x000200f8, 0x00000016, 0x000400f6, 0x00000018, 0x00000019, 0x00000000,
        0x000200f9, 0x0000001a, 0x000200f8, 0x0000001a, 0x0004003d, 0x00000006, 0x0000001b,
        0x00000015, 0x0004003d, 0x00000006, 0x0000001c, 0x00000008, 0x000500b0, 0x0000001d,
        0x0000001e, 0x0000001b, 0x0000001c, 0x000400fa, 0x0000001e, 0x00000017, 0x00000018,
        0x000200f8, 0x00000017, 0x0004003d, 0x00000006, 0x0000001f, 0x00000015, 0x0004003d,
        0x00000006, 0x00000020, 0x00000013, 0x00050080, 0x00000006, 0x00000021, 0x00000020,
        0x0000001f, 0x0003003e, 0x00000013, 0x00000021, 0x000200f9, 0x00000019, 0x000200f8,
        0x00000019, 0x0004003d, 0x00000006, 0x00000022, 0x00000015, 0x00050080, 0x00000006,
        0x00000025, 0x00000022, 0x00000024, 0x0003003e, 0x00000015, 0x00000025, 0x000200f9,
        0x00000016, 0x000200f8, 0x00000018, 0x0004003d, 0x00000006, 0x00000027, 0x00000013,
        0x00040071, 0x00000009, 0x00000028, 0x00000027, 0x00050041, 0x0000000f, 0x00000029,
        0x0000000c, 0x00000026, 0x0003003e, 0x00000029, 0x00000028, 0x000100fd, 0x00010038,
    ];

    /// Makes both pipelines on each device with `shaderInt64`.
    pub fn run() -> Result<(), Box<dyn Error>> {
        // SAFETY: the library is the system's Vulkan loader.
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: `info` and what it points to live through the call.
        let instance = unsafe { entry.create_instance(&info, None)? };
        let mut tried = 0;
        // SAFETY: the instance lives to the process's end, as all made from it does.
        for card in unsafe { instance.enumerate_physical_devices()? } {
            // SAFETY: `card` is one of the instance's.
            let (properties, features) = unsafe {
                (
                    instance.get_physical_device_properties(card),
                    instance.get_physical_device_features(card),
                )
            };
            if properties.api_version < vk::API_VERSION_1_3 || features.shader_int64 == vk::FALSE {
                continue;
            }
            tried += 1;
            let name = properties.device_name_as_c_str()?.to_string_lossy();
            println!("{name}, driver version {:#x}", properties.driver_version);
            // SAFETY: `card` is one of the instance's.
            unsafe { pipelines(&instance, card)? };
            println!("  both made");
        }
        match tried {
            0 => Err("no device of Vulkan 1.3 with shaderInt64".into()),
            _ => Ok(()),
        }
    }

    /// Makes the pipeline of [`LOW`], then that of [`SUM`].
    ///
    /// # Safety
    ///
    /// `card` is a physical device of `instance`, of Vulkan 1.3 and with `shaderInt64`.
    unsafe fn pipelines(
        instance: &ash::Instance,
        card: vk::PhysicalDevice,
    ) -> Result<(), Box<dyn Error>> {
        // SAFETY: the caller's contract; each structure lives through the call that reads it, and
        // the modules are valid SPIR-V whose one buffer the layout declares.
        unsafe {
            let families = instance.get_physical_device_queue_family_properties(card);
            let family = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or("no compute queue")?;
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family as u32)
                .queue_priorities(&[1.0])];
            let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_features(&features);
            let device = instance.create_device(card, &info, None)?;
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let sets = [device.create_descriptor_set_layout(&info, None)?];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
            let layout = device.create_pipeline_layout(&info, None)?;
            for (what, code) in [("the low 32 bits", &LOW[..]), ("bits 5 to 36", &SUM[..])] {
                println!("  the pipeline that keeps {what} of the sum");
                let info = vk::ShaderModuleCreateInfo::default().code(code);
                let module = device.create_shader_module(&info, None)?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let info = vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout);
                let cache = vk::PipelineCache::null();
                let made = device.create_compute_pipelines(cache, &[info], None);
                for pipeline in made.map_err(|(_, error)| error)? {
                    device.destroy_pipeline(pipeline, None);
                }
                device.destroy_shader_module(module, None);
            }
            device.destroy_pipeline_layout(layout, None);
            device.destroy_descriptor_set_layout(sets[0], None);
            device.destroy_device(None);
        }
        Ok(())
    }
}

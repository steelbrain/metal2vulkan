//! A minimal repro for a fault of Mesa's compiler with the largest number an integer can be, on Linux
//! and Windows. It loads the system's Vulkan loader and takes the first physical device the loader
//! lists. The shader is `shader.rs`, SPIR-V words with the GLSL that says the same.
//!
//! `nir_unsigned_upper_bound` (`nir_range_analysis.c`) says how large an integer can be, and the pass
//! `nir_opt_uub` drops the masks and folds the comparisons that decides. The bound of a product by a
//! constant `C` is taken as the largest multiple of `C` below 2^32, though the product wraps. 16
//! threads each write `(key * 2654435761 >> 28) + 6 & 15`: that multiple is `C` itself, so the shifted
//! number is held to be at most 9 and the mask is dropped, which 5 of the words need. The Intel and
//! Radeon drivers call the pass from 26.2.0 on; mended in 26.2.7 and 26.3.1.
//!
//! It prints each thread's word that is wrong and exits 1 where any is.
//!
//! Products by this constant, of other keys, read wrong on an Iris Xe of RPL-P under Mesa 26.2.6; this
//! program has not run there.

mod shader;

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    Ok(match repro::main()? {
        0 => std::process::ExitCode::SUCCESS,
        _ => std::process::ExitCode::FAILURE,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!(
        "integer_bounds_repro runs its {} words on Linux and Windows alone",
        shader::SHADER.len()
    );
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    use super::shader::SHADER;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    /// Where the shader's buffer holds the threads' words, and its length.
    const PLACES: usize = 1;
    const WORDS: usize = 17;

    /// What thread `i` writes.
    fn right(i: usize) -> u32 {
        let i = i as u32;
        let key = i << 27 | i << 12 | i;
        ((key.wrapping_mul(2_654_435_761) >> 28) + 6) & 15
    }

    /// The words that differ.
    pub(super) fn main() -> Result<usize> {
        let words = run()?;
        let mut wrong = 0;
        for (i, &got) in words.iter().skip(PLACES).enumerate() {
            let want = right(i);
            if got != want {
                println!("thread {i}: {got}, not {want}");
                wrong += 1;
            }
        }
        println!("{wrong} of {} words wrong", WORDS - PLACES);
        Ok(wrong)
    }

    /// The buffer's words after one group of the shader.
    fn run() -> Result<Vec<u32>> {
        // SAFETY: the loader is the system's; every handle below is the instance's or its device's,
        // and lives until the process ends; the words are a valid module, the map holds as many
        // words as are written and read, and nothing runs where they are.
        unsafe {
            let entry = ash::Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
            let info = vk::InstanceCreateInfo::default().application_info(&app);
            let instance = entry.create_instance(&info, None)?;
            let physical = *(instance.enumerate_physical_devices()?.first()).ok_or("no device")?;
            let properties = instance.get_physical_device_properties(physical);
            println!(
                "{}, driver version {:#x}",
                properties.device_name_as_c_str()?.to_string_lossy(),
                properties.driver_version,
            );
            let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
            let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
            let device = instance.create_device(physical, &info, None)?;

            let info = vk::BufferCreateInfo::default()
                .size(WORDS as u64 * 4)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
            let buffer = device.create_buffer(&info, None)?;
            let needs = device.get_buffer_memory_requirements(buffer);
            let want =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let memory = instance.get_physical_device_memory_properties(physical);
            let (ty, _) = (0u32..)
                .zip(memory.memory_types_as_slice())
                .find(|(i, ty)| {
                    needs.memory_type_bits >> i & 1 != 0 && ty.property_flags.contains(want)
                })
                .ok_or("no host-visible, host-coherent memory")?;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(ty);
            let memory = device.allocate_memory(&info, None)?;
            device.bind_buffer_memory(buffer, memory, 0)?;
            let map = device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            let words = std::slice::from_raw_parts_mut(map.cast::<u32>(), WORDS);
            words.fill(0);

            let stage = vk::ShaderStageFlags::COMPUTE;
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(stage)];
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let sets = [device.create_descriptor_set_layout(&info, None)?];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
            let layout = device.create_pipeline_layout(&info, None)?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)];
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&sizes);
            let pool = device.create_descriptor_pool(&info, None)?;
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&sets);
            let set = device.allocate_descriptor_sets(&info)?;
            let whole = [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .range(vk::WHOLE_SIZE)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set[0])
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&whole);
            device.update_descriptor_sets(&[write], &[]);

            let info = vk::ShaderModuleCreateInfo::default().code(SHADER);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(device.create_shader_module(&info, None)?)
                .name(c"main");
            let info = (vk::ComputePipelineCreateInfo::default().stage(stage)).layout(layout);
            let pipeline = device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(_, error)| error)?[0];

            let info = vk::CommandPoolCreateInfo::default();
            let pool = device.create_command_pool(&info, None)?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let commands = device.allocate_command_buffers(&info)?;
            let command = commands[0];
            device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
            let compute = vk::PipelineBindPoint::COMPUTE;
            device.cmd_bind_pipeline(command, compute, pipeline);
            device.cmd_bind_descriptor_sets(command, compute, layout, 0, &set, &[]);
            device.cmd_dispatch(command, 1, 1, 1);
            let written = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &written,
                &[],
                &[],
            );
            device.end_command_buffer(command)?;
            let info = vk::SubmitInfo::default().command_buffers(&commands);
            let queue = device.get_device_queue(0, 0);
            device.queue_submit(queue, &[info], vk::Fence::null())?;
            device.queue_wait_idle(queue)?;
            Ok(words.to_vec())
        }
    }
}

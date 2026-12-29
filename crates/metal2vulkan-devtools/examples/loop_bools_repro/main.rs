//! A minimal repro for two faults of Mesa's Intel compiler with a `bool` that a loop carries, on
//! Linux and Windows. It loads the system's Vulkan loader and takes the first physical device the
//! loader lists. The two shaders are `shaders.rs`, SPIR-V words with the GLSL that says the same.
//!
//! 16 threads take three turns of a loop, thread `i` with the flags `a`, bit 0 of `i`, and `b`, the
//! bit above it. In a turn each writes a digit for `a` before the turn, works the flags out anew,
//! and writes a digit for the flag after it. It prints each thread's digits and exits 1 where any
//! is wrong.
//!
//! - `ONE_FLAG`: `a` is a condition, is worked out anew and is a condition again.
//!   `brw_opt_cse_defs` drops the second comparison as the first one's repeat and does not look
//!   whether the register was written between, so the second goes by the old flag
//!   (<https://gitlab.freedesktop.org/mesa/mesa/-/issues/17463>, by others).
//! - `TWO_FLAGS`: `c = !a && b; b = a && b; a = !c`. For the `not` of an `and`, `or` or `xor` the
//!   compiler (`nir_op_inot` in `brw_from_nir.cpp`) reads the inner instruction's sources again at
//!   the place of the `not`, by when the register of `b` holds its new value.
//!
//! On an Iris Xe of RPL-P under Mesa 26.2.6 each differs in 4 of 32 words.

mod shaders;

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
        "loop_bools_repro runs its {} words on Linux and Windows alone",
        shaders::ONE_FLAG.len() + shaders::TWO_FLAGS.len()
    );
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    const THREADS: usize = 16;
    const TURNS: u32 = 3;
    /// Where the shaders' buffer holds what, in words, and its length.
    const FIRST: usize = 1;
    const BEFORE: usize = 17;
    const AFTER: usize = 33;
    const HELD: usize = 49;
    const LOST: usize = 50;
    const OTHER: usize = 51;
    const WORDS: usize = 67;

    /// What thread `i` writes: a digit a turn, 1 where the flag holds and else 2, of `a` before it
    /// and of the flag the shader shows behind it.
    fn right(two: bool, i: usize) -> [u32; 2] {
        let (mut a, mut b) = (i & 1 != 0, i >> 1 & 1 != 0);
        let digit = |of: u32, flag: bool| of * 10 + if flag { 1 } else { 2 };
        let [mut before, mut after] = [0; 2];
        for _ in 0..TURNS {
            before = digit(before, a);
            if two {
                (a, b) = (a || !b, a && b);
                after = digit(after, b);
            } else {
                a = a && b;
                after = digit(after, a);
            }
        }
        [before, after]
    }

    /// The words that differ.
    pub(super) fn main() -> Result<usize> {
        let mut wrong = 0;
        for (name, code, two) in [
            ("one flag", super::shaders::ONE_FLAG, false),
            ("two flags", super::shaders::TWO_FLAGS, true),
        ] {
            let words = run(code)?;
            let mut bad = 0;
            for i in 0..THREADS {
                let (got, want) = ([words[BEFORE + i], words[AFTER + i]], right(two, i));
                bad += (0..2).filter(|&k| got[k] != want[k]).count();
                if got != want {
                    println!("{name}, thread {i}: {got:?}, not {want:?}");
                }
            }
            println!("{name}: {bad} of {} words differ", 2 * THREADS);
            wrong += bad;
        }
        Ok(wrong)
    }

    /// The buffer's words after one group of `code`.
    fn run(code: &[u32]) -> Result<Vec<u32>> {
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
            (words[0], words[HELD], words[LOST]) = (TURNS, 1, 2);
            for i in 0..THREADS {
                words[FIRST + i] = i as u32 & 1;
                words[OTHER + i] = i as u32 >> 1 & 1;
            }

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

            let info = vk::ShaderModuleCreateInfo::default().code(code);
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

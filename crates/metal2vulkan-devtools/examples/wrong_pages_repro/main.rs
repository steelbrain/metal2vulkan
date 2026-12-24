//! A minimal repro for a GPU whose shaders now and then read another 4 KiB page's bytes for a page,
//! on Linux and Windows. It loads the system's Vulkan loader and takes the first physical
//! device the loader lists. The shader is `shaders.rs`, SPIR-V words with the GLSL that says the
//! same.
//!
//! 256 buffers of 1 MiB, each in an allocation of its own of host-visible, host-cached memory, are
//! filled once, before any work: a word names its buffer, its page and its place in the page.
//! Then eight threads share one queue, each with 32 of the buffers. A turn reads one of them by
//! its device address in four submissions of four dispatches, each submission between two full
//! barriers and waited for by its thread. An invocation compares one page and writes only what it
//! found wrong, so nothing at all is written while every page is right. Before the turns, each
//! buffer is read once against words it does not hold, and every page must be reported.
//!
//! `wrong_pages_repro [SECONDS [free | chain]]`: 300 seconds and `free` where not
//! given. In `free` a thread submits as soon as it can, so other threads' submissions wait on the
//! queue while one runs. In `chain` each submission waits on one timeline semaphore for the one
//! submitted before it. It prints a line a wrong page, with the page whose words it got, then the
//! pages read and the wrong ones, and exits 1 where any is wrong.
//!
//! On a UHD Graphics 630 with Intel's driver for Windows 31.0.101.2140 a C program of these reads in
//! `free` met a wrong page in 52 turns of 4,805 million pages, and in `chain` in none of 3,623
//! million, at a quarter of the pages a second. This program itself has not run there. The cause is
//! not known. `free` can lose the device there and leave the machine without a picture: one of these
//! reads, with binary semaphores, ended in `VK_ERROR_DEVICE_LOST` after 280 s.

mod shaders;

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error + Send + Sync>> {
    Ok(match repro::main()? {
        0 => std::process::ExitCode::SUCCESS,
        _ => std::process::ExitCode::FAILURE,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!(
        "wrong_pages_repro runs its {} words on Linux and Windows alone",
        shaders::READ.len()
    );
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

    const THREADS: u32 = 8;
    /// The buffers read, the pages of one, and the words of a page.
    const PIECES: u32 = 256;
    const PAGES: u32 = 256;
    const PAGE: u32 = 1024;
    const BYTES: u64 = PAGES as u64 * PAGE as u64 * 4;
    /// The submissions of a turn, the dispatches of one, and the words a dispatch reports a page
    /// in: the wrong loads of 16 bytes, the first wrong word, its load and the dispatch.
    const SUBMISSIONS: u32 = 4;
    const DISPATCHES: u32 = 4;
    const REPORT: u32 = 4;
    const RESULTS: usize = (SUBMISSIONS * DISPATCHES * PAGES * REPORT) as usize;
    /// Four bits every word has.
    const MARK: u32 = 10;

    /// The word at `at` of `piece`: 10 bits of the piece, 4 of [`MARK`], 8 of the page and 10 of the
    /// place in it.
    fn word(piece: u32, at: u32) -> u32 {
        (piece + 1) << 22 | MARK << 18 | at
    }

    struct Gpu {
        /// The loader's library, which every call goes through.
        _entry: ash::Entry,
        device: ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
        /// The queue, and the submissions it was given.
        queue: Mutex<(vk::Queue, u64)>,
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        /// In `chain`, a timeline semaphore whose value is the submissions that have ended.
        ended: Option<vk::Semaphore>,
    }

    /// A buffer the processor writes and reads: its device address and its first word.
    struct Mapped {
        at: u64,
        words: *mut u32,
    }

    struct Recorder {
        pool: vk::CommandPool,
        command: vk::CommandBuffer,
        fence: vk::Fence,
    }

    #[repr(C)]
    struct Push {
        at: u64,
        wrong: u64,
        base: u32,
        by: u32,
        tag: u32,
        none: u32,
    }

    impl Gpu {
        fn mapped(&self, bytes: u64) -> Result<Mapped> {
            type Flags = vk::MemoryPropertyFlags;
            let want = Flags::HOST_VISIBLE | Flags::HOST_COHERENT | Flags::HOST_CACHED;
            let usage =
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let info = vk::BufferCreateInfo::default().size(bytes).usage(usage);
            // SAFETY: the device is alive, and the type is one it lists for the buffer; the
            // process's end frees both.
            unsafe {
                let buffer = self.device.create_buffer(&info, None)?;
                let needs = self.device.get_buffer_memory_requirements(buffer);
                let ty = (0u32..)
                    .zip(self.memory.memory_types_as_slice())
                    .find(|(i, ty)| {
                        needs.memory_type_bits >> i & 1 != 0 && ty.property_flags.contains(want)
                    })
                    .ok_or("no host-visible, host-coherent, host-cached memory")?
                    .0;
                let mut addressed = vk::MemoryAllocateFlagsInfo::default()
                    .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(ty)
                    .push_next(&mut addressed);
                let memory = self.device.allocate_memory(&info, None)?;
                self.device.bind_buffer_memory(buffer, memory, 0)?;
                let flags = vk::MemoryMapFlags::empty();
                let words = (self.device).map_memory(memory, 0, vk::WHOLE_SIZE, flags)?;
                let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
                Ok(Mapped {
                    at: self.device.get_buffer_device_address(&info),
                    words: words.cast(),
                })
            }
        }

        fn recorder(&self) -> Result<Recorder> {
            // SAFETY: the device is alive; family 0 is the queue's.
            unsafe {
                let info = vk::CommandPoolCreateInfo::default();
                let pool = self.device.create_command_pool(&info, None)?;
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1);
                let command = self.device.allocate_command_buffers(&info)?[0];
                let info = vk::FenceCreateInfo::default();
                let fence = self.device.create_fence(&info, None)?;
                Ok(Recorder {
                    pool,
                    command,
                    fence,
                })
            }
        }

        fn barrier(&self, command: vk::CommandBuffer) {
            type Access = vk::AccessFlags;
            let into = Access::MEMORY_READ | Access::MEMORY_WRITE | Access::HOST_READ;
            let all = vk::MemoryBarrier::default()
                .src_access_mask(Access::MEMORY_WRITE | Access::HOST_WRITE)
                .dst_access_mask(into | Access::HOST_WRITE);
            let stages = vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST;
            let none = vk::DependencyFlags::empty();
            // SAFETY: the command buffer is recording.
            unsafe {
                (self.device).cmd_pipeline_barrier(command, stages, stages, none, &[all], &[], &[]);
            }
        }

        /// One submission of [`DISPATCHES`] reads of the piece at `at` against the words from
        /// `base`, which report into `wrong`, waited for.
        fn read(&self, with: &Recorder, at: u64, base: u32, wrong: u64) -> Result<()> {
            let (device, command) = (&self.device, with.command);
            // SAFETY: no submission of the pool's command buffer runs, as each is waited for here;
            // the piece and the results live to the process's end.
            unsafe {
                device.reset_command_pool(with.pool, vk::CommandPoolResetFlags::empty())?;
                let once = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
                let info = vk::CommandBufferBeginInfo::default().flags(once);
                device.begin_command_buffer(command, &info)?;
                self.barrier(command);
                let compute = vk::PipelineBindPoint::COMPUTE;
                device.cmd_bind_pipeline(command, compute, self.pipeline);
                for dispatch in 0..DISPATCHES {
                    let push = Push {
                        at,
                        wrong: wrong + u64::from(dispatch * PAGES * REPORT * 4),
                        base,
                        by: 1,
                        tag: dispatch + 1,
                        none: 0,
                    };
                    let bytes = std::slice::from_raw_parts(
                        (&raw const push).cast::<u8>(),
                        std::mem::size_of::<Push>(),
                    );
                    let stage = vk::ShaderStageFlags::COMPUTE;
                    device.cmd_push_constants(command, self.layout, stage, 0, bytes);
                    device.cmd_dispatch(command, PAGES / 8, 1, 1);
                }
                self.barrier(command);
                device.end_command_buffer(command)?;
                self.submit(with)?;
                device.wait_for_fences(&[with.fence], true, u64::MAX)?;
                device.reset_fences(&[with.fence])?;
            }
            Ok(())
        }

        fn submit(&self, with: &Recorder) -> Result<()> {
            let mut queue = self.queue.lock().map_err(|_| "a thread failed")?;
            let (before, own) = ([queue.1], [queue.1 + 1]);
            let mut values = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&before)
                .signal_semaphore_values(&own);
            let (commands, ended) = ([with.command], self.ended.map(|ended| [ended]));
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let mut info = vk::SubmitInfo::default().command_buffers(&commands);
            if let Some(ended) = &ended {
                info = info
                    .wait_semaphores(ended)
                    .wait_dst_stage_mask(&stages)
                    .signal_semaphores(ended)
                    .push_next(&mut values);
            }
            // SAFETY: the command buffer is executable, and the fence unsignalled; the queue's
            // lock is held.
            unsafe { (self.device).queue_submit(queue.0, &[info], with.fence)? };
            queue.1 += 1;
            Ok(())
        }

        /// One thread's turns over `pieces`, the first numbered `first`, until `end`: the pages it
        /// read and those it read wrong.
        fn turns(&self, first: u32, pieces: &[u64], end: Instant) -> Result<(u64, u64)> {
            let with = self.recorder()?;
            let results = self.mapped(RESULTS as u64 * 4)?;
            // SAFETY: the map holds as many words, and no submission of this thread's runs where
            // they are read or written.
            let reports = || unsafe { std::slice::from_raw_parts_mut(results.words, RESULTS) };
            let page_reports = REPORT as usize;
            reports().fill(0);
            for (piece, &at) in (first..).zip(pieces) {
                self.read(&with, at, word(piece, 0) ^ 1 << 18, results.at)?;
                let told = (reports().chunks_exact(page_reports))
                    .filter(|report| report[0] != 0)
                    .count();
                if told != (DISPATCHES * PAGES) as usize {
                    return Err(format!("{told} pages of piece {piece} are reported").into());
                }
                reports().fill(0);
            }
            let (mut read, mut wrong) = (0, 0);
            for (piece, &at) in (first..).zip(pieces).cycle() {
                if Instant::now() >= end {
                    break;
                }
                for submission in 0..SUBMISSIONS {
                    let into = u64::from(submission * DISPATCHES * PAGES * REPORT * 4);
                    self.read(&with, at, word(piece, 0), results.at + into)?;
                }
                read += u64::from(SUBMISSIONS * DISPATCHES * PAGES);
                for (at, report) in reports().chunks_exact_mut(page_reports).enumerate() {
                    if report[0] == 0 {
                        continue;
                    }
                    wrong += 1;
                    let (dispatch, page) = (at as u32 / PAGES, at as u32 % PAGES);
                    let got = report[1];
                    let of = if got >> 18 & 15 == MARK && (1..=PIECES).contains(&(got >> 22)) {
                        format!("page {} of piece {}", got >> 10 & 255, (got >> 22) - 1)
                    } else {
                        format!("no piece: {got:#010x}")
                    };
                    println!(
                        "piece {piece}, dispatch {dispatch}: page {page} is wrong in {} of 256 \
                         loads, from load {}, and holds words of {of}",
                        report[0], report[2]
                    );
                    report.fill(0);
                }
            }
            Ok((read, wrong))
        }
    }

    /// The pages read wrong.
    pub(super) fn main() -> Result<u64> {
        let mut arguments = std::env::args().skip(1);
        let seconds = arguments.next().map_or(Ok(300), |s| s.parse::<u64>())?;
        let order = arguments.next().unwrap_or_else(|| "free".to_string());
        if !["free", "chain"].contains(&order.as_str()) {
            return Err(format!("no order {order}: free or chain").into());
        }
        // SAFETY: the loader is the system's; every handle below is the instance's or its
        // device's, and lives until the process ends; the words are a valid module.
        let gpu = unsafe {
            let entry = ash::Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
            let info = vk::InstanceCreateInfo::default().application_info(&app);
            let instance = entry.create_instance(&info, None)?;
            let physical = *(instance.enumerate_physical_devices()?.first()).ok_or("no device")?;
            let properties = instance.get_physical_device_properties(physical);
            println!(
                "{}, driver version {:#x}: {seconds} s, {order}",
                properties.device_name_as_c_str()?.to_string_lossy(),
                properties.driver_version,
            );
            let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
            let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .timeline_semaphore(true);
            let info = (vk::DeviceCreateInfo::default().queue_create_infos(&queues))
                .push_next(&mut vulkan12);
            let device = instance.create_device(physical, &info, None)?;
            let ranges = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<Push>() as u32,
            }];
            let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
            let layout = device.create_pipeline_layout(&info, None)?;
            let info = vk::ShaderModuleCreateInfo::default().code(super::shaders::READ);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(device.create_shader_module(&info, None)?)
                .name(c"main");
            let info = (vk::ComputePipelineCreateInfo::default().stage(stage)).layout(layout);
            let pipeline = device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(_, error)| error)?[0];
            let mut counts =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut counts);
            let ended = device.create_semaphore(&info, None)?;
            Gpu {
                _entry: entry,
                memory: instance.get_physical_device_memory_properties(physical),
                queue: Mutex::new((device.get_device_queue(0, 0), 0)),
                device,
                layout,
                pipeline,
                ended: (order == "chain").then_some(ended),
            }
        };
        let mut pieces = Vec::new();
        for piece in 0..PIECES {
            let mapped = gpu.mapped(BYTES)?;
            for at in 0..PAGES * PAGE {
                // SAFETY: the map holds as many words, and nothing was submitted yet.
                unsafe { mapped.words.add(at as usize).write(word(piece, at)) };
            }
            pieces.push(mapped.at);
        }
        let end = Instant::now() + Duration::from_secs(seconds);
        let share = PIECES / THREADS;
        let (mut read, mut wrong) = (0, 0);
        std::thread::scope(|scope| {
            let threads: Vec<_> = ((0..).step_by(share as usize))
                .zip(pieces.chunks_exact(share as usize))
                .map(|(first, pieces)| {
                    let gpu = &gpu;
                    scope.spawn(move || gpu.turns(first, pieces, end))
                })
                .collect();
            for thread in threads {
                let (turns, bad) = thread.join().map_err(|_| "a thread panicked")??;
                read += turns;
                wrong += bad;
            }
            Ok::<(), Box<dyn Error + Send + Sync>>(())
        })?;
        println!("{order}: {read} pages read, {wrong} wrong");
        Ok(wrong)
    }
}

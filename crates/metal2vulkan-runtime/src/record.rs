//! Recording: a command pool and the command buffers allocated from it, recycled from one Metal
//! command buffer (or upload) to the next once its work has completed.

use crate::command::DeviceLoss;
use crate::complete;
use crate::counters::{Counters, Metric};
use crate::device::{lock, Core};
use crate::error::Error;
use crate::hazard::Hazards;
use crate::reaper::{Free, Job};
use crate::submit::short_of_memory;
use crate::times::{self, Pair};
use ash::vk;
use std::sync::Mutex;
use std::time::Instant;

/// The most idle pools the device keeps; one given back past them is destroyed.
pub(crate) const IDLE_MAX: usize = 64;

/// The most idle pools that keep their memory through the reset that idles them; past them, the
/// reset releases it (except that a primary-only pool keeps its memory and replaces one
/// secondary-bearing warm pool when none of the warm pools is primary-only). The most recorders
/// idle at once in steady play of three recorded streams
/// were 36 (every one the play on an RTX 5080 made, idle at each frame's end), 31 (RX 7900 XTX) and
/// 28 (Iris Xe), outside the moments a play's work drained; 48 is the most and a third.
pub(crate) const WARM: usize = 48;

/// A command pool, its primary and secondary command buffers and the hazard sets of the Metal
/// command buffer recording with it. The first `used` primaries and `secondary_used` secondaries
/// are recording, recorded or spent by a failed begin. The pool reset recycles both kinds.
pub(crate) struct Recorder {
    pool: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
    used: usize,
    secondary: Vec<vk::CommandBuffer>,
    secondary_used: usize,
    pub(crate) hazards: Hazards,
}

impl Recorder {
    /// The next command buffer, begun for one submission. One whose begin fails is spent until a
    /// reset of the pool puts every command buffer of it in its initial state: Vulkan 1.4
    /// (section 6.4) states no state for a command buffer whose `vkBeginCommandBuffer` failed, so
    /// it is not begun again before that reset.
    pub(crate) fn next(&mut self, device: &ash::Device) -> Result<vk::CommandBuffer, Error> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        self.start(device, vk::CommandBufferLevel::PRIMARY, &begin)
    }

    /// A drawing subpass, allocated and reset with its primary.
    pub(crate) fn secondary(
        &mut self,
        device: &ash::Device,
        inheritance: &vk::CommandBufferInheritanceInfo<'_>,
    ) -> Result<vk::CommandBuffer, Error> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(
                vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                    | vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
            )
            .inheritance_info(inheritance);
        self.start(device, vk::CommandBufferLevel::SECONDARY, &begin)
    }

    fn start(
        &mut self,
        device: &ash::Device,
        level: vk::CommandBufferLevel,
        begin: &vk::CommandBufferBeginInfo<'_>,
    ) -> Result<vk::CommandBuffer, Error> {
        let (buffers, used) = if level == vk::CommandBufferLevel::PRIMARY {
            (&mut self.buffers, &mut self.used)
        } else {
            (&mut self.secondary, &mut self.secondary_used)
        };
        if *used == buffers.len() {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(level)
                .command_buffer_count(1);
            // SAFETY: the pool is this recorder's, used by one thread at a time.
            let buffer = unsafe { device.allocate_command_buffers(&info) }
                .map_err(Error::vulkan("vkAllocateCommandBuffers"))?[0];
            buffers.push(buffer);
        }
        let buffer = buffers[*used];
        // A failed begin must not reuse an invalid buffer before the pool is reset.
        *used += 1;
        // SAFETY: the buffer is in its initial state: allocated now or reset with its pool.
        unsafe { device.begin_command_buffer(buffer, begin) }
            .map_err(Error::vulkan("vkBeginCommandBuffer"))?;
        Ok(buffer)
    }

    /// For the device tests: how many secondary command buffers this recorder currently holds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn secondary_len(&self) -> usize {
        self.secondary.len()
    }
}

/// The next command buffer of `recorder`, begun ([`Recorder::next`]), for a command buffer of
/// the runtime's own on the submit thread: an upload's (`crate::submit::Upload`), or the moves a
/// segment's checks found owed (`crate::alias::stage`). For the device tests, the begin fails as
/// `vkBeginCommandBuffer` out of device memory in place of the driver's calls while
/// `Core::fail_record_begins` takes one.
pub(crate) fn next_own(core: &Core, recorder: &mut Recorder) -> Result<vk::CommandBuffer, Error> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if fails(&core.fail_record_begins) {
        return Err(Error::Vulkan {
            call: "vkBeginCommandBuffer",
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        });
    }
    recorder.next(&core.device)
}

/// Ends `command`, recording, a command buffer of the runtime's own on the submit thread
/// ([`next_own`]). A failed end leaves it invalid (Vulkan 1.4, `vkEndCommandBuffer`): only a reset
/// of its pool makes it usable again. For the device tests, the end fails out of device memory in
/// place of the driver's call while `Core::fail_record_ends` takes one.
pub(crate) fn end_own(core: &Core, command: vk::CommandBuffer) -> Result<(), vk::Result> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if fails(&core.fail_record_ends) {
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    // SAFETY: the command buffer is recording, and only the submit thread has it.
    unsafe { core.device.end_command_buffer(command) }
}

/// A secondary command buffer of `recorder` ([`Recorder::secondary`]), begun for a transient
/// resolve's draws. For the device tests, the begin fails out of device memory in place of the
/// driver's calls while `Core::fail_secondary_begins` takes one.
pub(crate) fn next_secondary(
    core: &Core,
    recorder: &mut Recorder,
    inheritance: &vk::CommandBufferInheritanceInfo<'_>,
) -> Result<vk::CommandBuffer, Error> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if fails(&core.fail_secondary_begins) {
        return Err(Error::Vulkan {
            call: "vkBeginCommandBuffer",
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        });
    }
    recorder.secondary(&core.device, inheritance)
}

/// Ends `secondary`, recording ([`next_secondary`]). For the device tests, the end fails out of
/// device memory in place of the driver's call while `Core::fail_secondary_ends` takes one.
pub(crate) fn end_secondary(core: &Core, secondary: vk::CommandBuffer) -> Result<(), vk::Result> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if fails(&core.fail_secondary_ends) {
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    // SAFETY: the command buffer is recording, and only its encoder has it, which ends it once.
    unsafe { core.device.end_command_buffer(secondary) }
}

/// Runs `record`, a recording of the runtime's own on the submit thread that begins and ends its
/// command buffer ([`next_own`], [`end_own`]): an upload's begin, a hand-over of memory another
/// API shares, the moves of heap textures from undefined that a withdrawn command buffer made.
/// Where a Vulkan call of it answers out of host or device memory, the block-maker thread frees
/// every idle allocation now, as ahead of a submission's retry (`Pool::free_idle_now`, waiting at
/// most [`complete::LOSS_POLL`] for it), and `record` runs once more ([`Metric::RecordRetries`]),
/// from a new begin: a run that fails leaves its command buffer unused, a recorder it took given
/// back or holding it spent (a command buffer whose end failed is invalid, Vulkan 1.4,
/// `vkEndCommandBuffer`), and counts nothing of what it recorded. What the runtime marked before
/// the recording (a texture's move, a making owed) is not undone: the second run records the same
/// commands. A failure of that run, or any other failed result, is the loss of its call. The
/// caller holds no work lock: the block-maker thread's pass that answers the free takes it, so
/// under it the free could only wait out its deadline (the moves a segment's checks find owed,
/// which `crate::alias::stage` records under it, are therefore not made again).
pub(crate) fn retried<T>(
    core: &Core,
    mut record: impl FnMut() -> Result<T, Error>,
) -> Result<T, DeviceLoss> {
    let recorded = match record() {
        Err(Error::Vulkan { result, .. }) if short_of_memory(result) => {
            core.counters.count(Metric::RecordRetries);
            (core.pool).free_idle_now(Instant::now() + complete::LOSS_POLL);
            record()
        }
        recorded => recorded,
    };
    recorded.map_err(|error| match error {
        Error::Vulkan { call, result } => DeviceLoss::of(call)(result),
        error => unreachable!("a recording fails only in a Vulkan call: {error}"),
    })
}

/// For the device tests: whether `left`, a count of recording calls still to fail, takes one.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn fails(left: &std::sync::atomic::AtomicU32) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    (left.try_update(Relaxed, Relaxed, |left| left.checked_sub(1))).is_ok()
}

/// What a barrier orders, and what it makes earlier writes visible to.
#[derive(Clone, Copy)]
pub(crate) enum Reach {
    /// Within a segment: the dispatches after it after the dispatches before it, their shader
    /// reads and writes seeing the earlier shader writes, and where `indirect` (the dispatch that
    /// follows it reads its arguments from a buffer), their indirect argument reads too. The
    /// other commands a segment records that read or write memory, blit copies and render
    /// passes, order themselves against every command before and after them with barriers of
    /// their own, a pass's after it owed where it moves no attachment and recorded as
    /// [`Reach::Commands`] whatever reach pays it (`Building::owe_pass`), so it orders the
    /// segment's commands as [`Reach::Commands`] would.
    Dispatches { indirect: bool },
    /// Every later command, in this submission and every later one on the queue.
    Commands,
    /// Every later command, and the host once it has waited for the work.
    Host,
}

impl Reach {
    /// Whether the barrier orders indirect argument reads after the writes before it.
    pub(crate) fn reaches_indirect(self) -> bool {
        match self {
            Reach::Dispatches { indirect } => indirect,
            Reach::Commands | Reach::Host => true,
        }
    }
}

/// Records one global memory barrier: the writes earlier in submission order are made visible
/// to what `reach` names, and the commands it names wait for the earlier ones. It is the only
/// barrier the runtime records for buffers: none names a buffer or a range. The caller counts it
/// where it is part of the queues' work.
pub(crate) fn barrier(device: &ash::Device, buffer: vk::CommandBuffer, reach: Reach) {
    let barrier = [memory_barrier(reach)];
    let dependency = vk::DependencyInfo::default().memory_barriers(&barrier);
    // SAFETY: the buffer is recording.
    unsafe { device.cmd_pipeline_barrier2(buffer, &dependency) };
}

/// The global memory barrier [`barrier`] records for `reach`, for a caller that records it with
/// image barriers of its own in one command.
pub(crate) fn memory_barrier(reach: Reach) -> vk::MemoryBarrier2<'static> {
    let (source, written, stages, accesses) = match reach {
        Reach::Dispatches { indirect: false } => (
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        ),
        Reach::Dispatches { indirect: true } => (
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT,
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::INDIRECT_COMMAND_READ,
        ),
        Reach::Commands => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
        Reach::Host => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::MEMORY_READ
                | vk::AccessFlags2::MEMORY_WRITE
                | vk::AccessFlags2::HOST_READ
                | vk::AccessFlags2::HOST_WRITE,
        ),
    };
    vk::MemoryBarrier2::default()
        .src_stage_mask(source)
        .src_access_mask(written)
        .dst_stage_mask(stages)
        .dst_access_mask(accesses)
}

/// Ends a segment's command buffer after its one barrier: a later command buffer's commands run
/// after this one's, as Metal orders the command buffers of a queue, and where `host` (the segment
/// wrote Shared memory, or signals an event) the barrier also reaches the host, so Shared memory
/// reads the GPU's writes once the command buffer completes or the host sees the event. The
/// barrier also makes the image moves `images`: a presenting command buffer's drawables' moves to
/// the present layout. Where `stamp` is given (the command buffer's last segment), its end
/// timestamp is the last command, after the barrier. A segment begins with no barrier: the one
/// ending each earlier segment, upload and fill covers it.
pub(crate) fn end(
    device: &ash::Device,
    buffer: vk::CommandBuffer,
    host: bool,
    images: &[vk::ImageMemoryBarrier2<'_>],
    stamp: Option<Pair>,
    counters: &Counters,
) -> Result<(), Error> {
    let barrier = [memory_barrier(match host {
        true => Reach::Host,
        false => Reach::Commands,
    })];
    let dependency = vk::DependencyInfo::default()
        .memory_barriers(&barrier)
        .image_memory_barriers(images);
    // SAFETY: the buffer is recording, outside any rendering; each image is the device's, in the
    // layout its move names.
    unsafe { device.cmd_pipeline_barrier2(buffer, &dependency) };
    counters.count(Metric::SegmentEndBarriers);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if host {
        counters.reach_host();
    }
    if let Some(pair) = stamp {
        times::write_end(device, buffer, pair.pool, pair.first);
    }
    // SAFETY: the buffer is recording.
    unsafe { device.end_command_buffer(buffer) }.map_err(Error::vulkan("vkEndCommandBuffer"))
}

/// The device's idle recorders: those whose pools kept their memory at the reset that idled them,
/// at most [`WARM`], taken first, and the rest, whose pools released it, at most [`IDLE_MAX`] in
/// all.
pub(crate) struct Recorders {
    family: u32,
    idle: Mutex<Idle>,
    /// For the device tests: the command pool resets begun ([`resets`](Self::resets)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    resets: std::sync::atomic::AtomicU64,
    /// For the device tests: the recorders made ([`made`](Self::made)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    made: std::sync::atomic::AtomicU64,
    /// For the device tests: the recorders taken, idle or made ([`taken`](Self::taken)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    taken: std::sync::atomic::AtomicU64,
}

/// The idle recorders, by whether their pools kept their memory.
#[derive(Default)]
struct Idle {
    warm: Vec<Recorder>,
    cold: Vec<Recorder>,
}

impl Recorders {
    pub(crate) fn new(family: u32) -> Recorders {
        Recorders {
            family,
            idle: Mutex::new(Idle::default()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            resets: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            made: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            taken: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// An idle recorder, one whose pool kept its memory first, or a new one. Prefers a pool that
    /// already holds secondary command buffers so primary-only pools stay available for
    /// [`take_primary`](Self::take_primary).
    pub(crate) fn take(&self, device: &ash::Device) -> Result<Recorder, Error> {
        self.take_matching(device, false)
    }

    /// An idle recorder for primary-only recordings (uploads, hand-overs, alias moves, tiled
    /// fills, copy-ins) that never allocate secondary command buffers: takes only a pool with no
    /// cached secondaries so resetting it does not walk secondary buffers left by render command
    /// buffers.
    pub(crate) fn take_primary(&self, device: &ash::Device) -> Result<Recorder, Error> {
        self.take_matching(device, true)
    }

    fn take_matching(&self, device: &ash::Device, primary_only: bool) -> Result<Recorder, Error> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (self.taken).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let pop_matching = |list: &mut Vec<Recorder>, want_plain: bool| {
            list.iter()
                .rposition(|r| r.secondary.is_empty() == want_plain)
                .map(|i| list.remove(i))
        };
        let popped = {
            let mut idle = lock(&self.idle);
            if primary_only {
                pop_matching(&mut idle.warm, true).or_else(|| pop_matching(&mut idle.cold, true))
            } else {
                pop_matching(&mut idle.warm, false)
                    .or_else(|| idle.warm.pop())
                    .or_else(|| pop_matching(&mut idle.cold, false))
                    .or_else(|| idle.cold.pop())
            }
        };
        if let Some(recorder) = popped {
            return Ok(recorder);
        }
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(self.family);
        // SAFETY: the device is live.
        let pool = unsafe { device.create_command_pool(&info, None) }
            .map_err(Error::vulkan("vkCreateCommandPool"))?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (self.made).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Recorder {
            pool,
            buffers: Vec::new(),
            used: 0,
            secondary: Vec::new(),
            secondary_used: 0,
            hazards: Hazards::default(),
        })
    }

    /// Takes back a recorder whose work has completed, or that never submitted: its pool is reset
    /// for the next one, or, past [`IDLE_MAX`], given to the reaper to destroy.
    ///
    /// While fewer than [`WARM`] idle recorders kept their memory (or the returning recorder holds
    /// no secondary command buffers and none of the warm idle recorders is primary-only), the reset
    /// keeps the pool's memory for its next command buffer, and the recorder its hazard table:
    /// releasing the memory at every reset made the UHD Graphics 630's Windows driver take about
    /// 170 us more per command buffer (a burst of 2,000 command buffers 19.6 ms against 360 ms).
    /// Past them, which only a burst reaches, the reset releases the pool's memory to the driver
    /// (`VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT`) and the recorder drops its hazard table, so
    /// the burst's recorders hold neither while idle. The reset runs outside the lock, after a read
    /// of the count that another thread's give-back can pass meanwhile: a recorder whose reset kept
    /// its memory then goes among the released ones, and holds it until its next use.
    pub(crate) fn give_back(&self, core: &Core, mut recorder: Recorder) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (self.resets).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let plain = recorder.secondary.is_empty();
        let warm = {
            let idle = lock(&self.idle);
            idle.warm.len() < WARM || (plain && !idle.warm.iter().any(|r| r.secondary.is_empty()))
        };
        let flags = match warm {
            true => vk::CommandPoolResetFlags::empty(),
            false => vk::CommandPoolResetFlags::RELEASE_RESOURCES,
        };
        // SAFETY: no command buffer of the pool is pending. A failed reset (a lost device) leaves
        // the pool to be destroyed.
        let reset = unsafe { core.device.reset_command_pool(recorder.pool, flags) };
        recorder.used = 0;
        recorder.secondary_used = 0;
        // Reuse at most one secondary per cached primary. A single command buffer can
        // contain arbitrarily many render encoders. Its burst need not stay in an idle pool.
        let keep = recorder.buffers.len();
        if reset.is_ok() && recorder.secondary.len() > keep {
            // SAFETY: the pool has just been reset and no recording refers to these buffers.
            unsafe {
                core.device
                    .free_command_buffers(recorder.pool, &recorder.secondary[keep..])
            };
            recorder.secondary.truncate(keep);
        }
        match warm {
            true => recorder.hazards.clear(),
            false => recorder.hazards = Hazards::default(),
        }
        let mut idle = lock(&self.idle);
        if reset.is_err() {
            drop(idle);
            core.reaper
                .give(Job::Free(Free::CommandPool(recorder.pool)));
            return;
        }
        let full = idle.warm.len() + idle.cold.len() >= IDLE_MAX;
        if warm && idle.warm.len() < WARM && !full {
            idle.warm.push(recorder);
        } else if warm
            && plain
            && !idle.warm.is_empty()
            && !idle.warm.iter().any(|r| r.secondary.is_empty())
        {
            // Keep at least one warm primary-only pool so `take_primary()` does not thrash
            // creating and reaping pools when secondary-bearing pools fill the warm cache.
            let evicted = idle.warm.remove(0);
            idle.warm.push(recorder);
            drop(idle);
            core.reaper.give(Job::Free(Free::CommandPool(evicted.pool)));
        } else if full {
            drop(idle);
            core.reaper
                .give(Job::Free(Free::CommandPool(recorder.pool)));
        } else {
            idle.cold.push(recorder);
        }
    }

    /// For the device tests: how many command pool resets ([`give_back`](Self::give_back)) began.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn resets(&self) -> u64 {
        (self.resets).load(std::sync::atomic::Ordering::SeqCst)
    }

    /// For the device tests: how many recorders [`take`](Self::take) made.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn made(&self) -> u64 {
        (self.made).load(std::sync::atomic::Ordering::SeqCst)
    }

    /// For the device tests: how many times [`take`](Self::take) was called.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn taken(&self) -> u64 {
        (self.taken).load(std::sync::atomic::Ordering::SeqCst)
    }

    /// For the device tests: the idle recorders whose pools kept their memory at the reset that
    /// idled them, and those whose pools released it, each with how many of them hold a hazard
    /// table.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn idle(&self) -> [(usize, usize); 2] {
        let idle = lock(&self.idle);
        let tables = |recorders: &[Recorder]| {
            let tables = recorders.iter().filter(|r| r.hazards.holds_table()).count();
            (recorders.len(), tables)
        };
        [tables(&idle.warm), tables(&idle.cold)]
    }

    /// For the device tests: the primary and the secondary command buffers each idle recorder
    /// holds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn idle_buffers(&self) -> Vec<[usize; 2]> {
        let idle = lock(&self.idle);
        (idle.warm.iter().chain(&idle.cold))
            .map(|recorder| [recorder.buffers.len(), recorder.secondary.len()])
            .collect()
    }

    /// At teardown: destroys every idle recorder.
    pub(crate) fn destroy_all(&mut self, device: &ash::Device) {
        let idle = self
            .idle
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for recorder in idle.warm.drain(..).chain(idle.cold.drain(..)) {
            // SAFETY: the device is idle; destroying the pool frees its command buffers.
            unsafe { device.destroy_command_pool(recorder.pool, None) };
        }
    }
}

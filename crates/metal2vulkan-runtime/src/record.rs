//! Recording: a command pool and the command buffers allocated from it, recycled from one Metal
//! command buffer (or upload) to the next once its work has completed.

use crate::command::DeviceLoss;
use crate::counters::{Counters, Gauge, Metric};
use crate::device::{lock, Core};
use crate::error::Error;
use crate::hazard::Hazards;
use crate::memory::{Due, Wake};
use crate::reaper::{Free, Job};
use crate::submit::short_of_memory;
use crate::times::{self, Pair};
use ash::vk;
use std::sync::Mutex;

/// The most idle pools the device keeps; one given back past them is destroyed.
pub(crate) const IDLE_MAX: usize = 64;

/// The most idle pools that keep their memory through the reset that idles them; past them, the
/// reset releases it. The most recorders idle at once in steady play of three recorded streams
/// were 36 (every one the play on an RTX 5080 made, idle at each frame's end), 31 (RX 7900 XTX) and
/// 28 (Iris Xe), outside the moments a play's work drained; 48 is the most and a third.
pub(crate) const WARM: usize = 48;

/// The most command buffers a quiet device's idle recorders keep past the first of each pool,
/// over all of them, in the recorders the next takes reach first; the driver's memory behind the
/// rest goes back ([`Recorders::cut_idle`]). So the first frame after a quiet second makes none
/// anew where its command buffers record no more than 32 segments past one each and the frame
/// before was like it. The runtime's README (Memory blocks and buffers) has the measurement.
pub(crate) const QUIET_SPARE: usize = 32;

/// The window of the watch over the warm recorders ([`Recorders::due`]), in nanoseconds of
/// [`host_time`](crate::host_time): 10 seconds. One that no take reached through a window releases
/// its pools' memory, so 10 to 20 seconds after its last use, but for what a first command buffer
/// takes to begin. The price is its next use's, where the driver allocates the rest of that memory
/// again, for each command buffer: once in a window at most, and never for a program that pauses for
/// less. The runtime's README (Memory blocks and buffers) has the measurement.
pub(crate) const WATCH_NANOS: u64 = 10_000_000_000;

/// A command pool and the command buffers of it, one level's. The first `used` are recording,
/// recorded or spent by a failed begin; the pool's reset recycles them all.
struct Buffers {
    pool: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
    used: usize,
    /// How many command buffers freed since the pool's last trim no allocation took the place of:
    /// Mesa's drivers keep each whole on the pool's own list for its next allocation.
    freed: usize,
}

impl Buffers {
    /// A pool of queue family `family`, whose command buffers live from one reset to the next.
    fn new(device: &ash::Device, family: u32) -> Result<Buffers, Error> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(family);
        // SAFETY: the device is live.
        let pool = unsafe { device.create_command_pool(&info, None) }
            .map_err(Error::vulkan("vkCreateCommandPool"))?;
        Ok(Buffers {
            pool,
            buffers: Vec::new(),
            used: 0,
            freed: 0,
        })
    }

    /// The next command buffer, of `level`, begun as `begin` says.
    fn start(
        &mut self,
        core: &Core,
        level: vk::CommandBufferLevel,
        begin: &vk::CommandBufferBeginInfo<'_>,
    ) -> Result<vk::CommandBuffer, Error> {
        let device = &core.device;
        if self.used == self.buffers.len() {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(level)
                .command_buffer_count(1);
            // SAFETY: the pool is one recorder's, used by one thread at a time.
            let buffer = unsafe { device.allocate_command_buffers(&info) }
                .map_err(Error::vulkan("vkAllocateCommandBuffers"))?[0];
            self.buffers.push(buffer);
            core.counters.rise(Gauge::RecorderCommandBuffers);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            if self.freed == 0 {
                (core.recorders.anew).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            self.freed = self.freed.saturating_sub(1);
        }
        let buffer = self.buffers[self.used];
        // A failed begin must not reuse an invalid buffer before the pool is reset.
        self.used += 1;
        // SAFETY: the buffer is in its initial state: allocated now or reset with its pool.
        unsafe { device.begin_command_buffer(buffer, begin) }
            .map_err(Error::vulkan("vkBeginCommandBuffer"))?;
        Ok(buffer)
    }

    /// Resets the pool. After a failed reset (a lost device) the pool is only to be destroyed.
    ///
    /// # Safety
    ///
    /// No command buffer of the pool is pending.
    unsafe fn reset(
        &mut self,
        device: &ash::Device,
        flags: vk::CommandPoolResetFlags,
    ) -> Result<(), vk::Result> {
        self.used = 0;
        // SAFETY: the caller's.
        unsafe { device.reset_command_pool(self.pool, flags) }
    }

    /// Begins and ends the pool's first command buffer, and resets the pool with what memory that
    /// took kept. A driver allocates the memory commands are recorded into at the first begin of a
    /// pool that has none, and NVIDIA's (620.85.02) holds one lock for that and for every
    /// `vkAllocateMemory` and `vkFreeMemory` of the process: a recording that begins such a pool
    /// waits for the whole of another thread's call. After a begin of its own the pool holds the
    /// least the driver gives one, and its next begin waits for nothing.
    ///
    /// # Safety
    ///
    /// As [`reset`](Self::reset), and the pool was reset and nothing recorded from it since.
    unsafe fn ready(&mut self, core: &Core) -> Result<(), Error> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (core.pool).meet(|at| matches!(at, crate::memory::GateAt::Ready));
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let first = self.start(core, vk::CommandBufferLevel::PRIMARY, &begin)?;
        // SAFETY: recording, and this thread alone has it.
        unsafe { core.device.end_command_buffer(first) }
            .map_err(Error::vulkan("vkEndCommandBuffer"))?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (core.recorders.readied).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // SAFETY: the caller's.
        unsafe { self.reset(&core.device, vk::CommandPoolResetFlags::empty()) }
            .map_err(Error::vulkan("vkResetCommandPool"))
    }

    /// Frees the command buffers past the first `keep`. The memory behind them stays with the
    /// pool where the driver keeps it for the next allocation, until a [`cut`](Self::cut).
    ///
    /// # Safety
    ///
    /// The pool was reset, and nothing was recorded from it since.
    unsafe fn keep(&mut self, core: &Core, keep: usize) {
        if let Some(over @ 1..) = self.buffers.len().checked_sub(keep) {
            // SAFETY: the caller's: no recording refers to these.
            unsafe { (core.device).free_command_buffers(self.pool, &self.buffers[keep..]) };
            self.buffers.truncate(keep);
            self.freed += over;
            (core.counters).fall_by(Gauge::RecorderCommandBuffers, over as u64);
        }
    }

    /// The command buffers past the first whose memory the driver may hold: those of the pool, and
    /// those freed and not trimmed.
    fn spare(&self) -> usize {
        self.buffers.len().saturating_sub(1) + self.freed
    }

    /// Gives the driver's memory behind `over` of the [`spare`](Self::spare) ones back, or behind
    /// all of them where they are fewer, and returns how many `over` still lacks: the freed ones
    /// first, then the last of the pool's. A trim gives back all that is freed, and Vulkan 1.4
    /// (`vkTrimCommandPool`) says it may be expensive, so it runs only where something was.
    ///
    /// # Safety
    ///
    /// As [`keep`](Self::keep)'s.
    unsafe fn cut(&mut self, core: &Core, over: usize) -> usize {
        let left = over.saturating_sub(self.spare());
        let free = (over - left).saturating_sub(self.freed);
        if over > 0 && self.spare() > 0 {
            // SAFETY: the caller's.
            unsafe {
                self.keep(core, self.buffers.len() - free);
                (core.device).trim_command_pool(self.pool, vk::CommandPoolTrimFlags::empty());
            }
            self.freed = 0;
        }
        left
    }
}

/// The command buffers of the Metal command buffer recording with it, and its hazard sets. The
/// secondaries lie in a pool of their own, made with the first of them: a driver's reset of a pool
/// may walk every command buffer allocated from it, and an upload that takes the recorder next
/// records no secondary. The box keeps a recorder small, which each take and give-back moves.
pub(crate) struct Recorder {
    primaries: Buffers,
    secondaries: Option<Box<Buffers>>,
    pub(crate) hazards: Hazards,
}

impl Recorder {
    /// The next command buffer, begun for one submission. One whose begin fails is spent until a
    /// reset of the pool puts every command buffer of it in its initial state: Vulkan 1.4
    /// (section 6.4) states no state for a command buffer whose `vkBeginCommandBuffer` failed, so
    /// it is not begun again before that reset.
    pub(crate) fn next(&mut self, core: &Core) -> Result<vk::CommandBuffer, Error> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        (self.primaries).start(core, vk::CommandBufferLevel::PRIMARY, &begin)
    }

    /// A drawing subpass, of the recorder's pool of secondaries, made where the recorder has none
    /// yet.
    pub(crate) fn secondary(
        &mut self,
        core: &Core,
        inheritance: &vk::CommandBufferInheritanceInfo<'_>,
    ) -> Result<vk::CommandBuffer, Error> {
        let secondaries = match &mut self.secondaries {
            Some(secondaries) => secondaries,
            none => none.insert(Box::new(Buffers::new(&core.device, core.recorders.family)?)),
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(
                vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                    | vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
            )
            .inheritance_info(inheritance);
        secondaries.start(core, vk::CommandBufferLevel::SECONDARY, &begin)
    }

    /// The command buffers it holds, primaries and secondaries.
    fn held(&self) -> u64 {
        let secondaries = (self.secondaries.as_ref()).map_or(0, |s| s.buffers.len());
        (self.primaries.buffers.len() + secondaries) as u64
    }

    /// The command buffers past the first of each of its pools whose memory the driver may hold.
    fn spare(&self) -> usize {
        self.primaries.spare() + (self.secondaries.as_ref()).map_or(0, |s| s.spare())
    }

    /// Its command pools: the primaries', and the secondaries' where it has one.
    fn pools(&self) -> impl Iterator<Item = vk::CommandPool> + '_ {
        (std::iter::once(&self.primaries).chain(self.secondaries.as_deref()))
            .map(|buffers| buffers.pool)
    }
}

/// The next command buffer of `recorder`, begun ([`Recorder::next`]), for a command buffer of
/// the runtime's own on the submit thread: an upload's (`crate::submit::Upload`), or the moves a
/// segment's checks found owed (`crate::alias::stage`). For the device tests, the begin fails as
/// `vkBeginCommandBuffer` out of device memory in place of the driver's calls while
/// `Stands::fail_record_begins` takes one.
pub(crate) fn next_own(core: &Core, recorder: &mut Recorder) -> Result<vk::CommandBuffer, Error> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if fails(&core.stands.fail_record_begins) {
        return Err(Error::Vulkan {
            call: "vkBeginCommandBuffer",
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        });
    }
    recorder.next(core)
}

/// [`next_own`] of `recorder`, taken here where there is none yet, for the command buffer the
/// submit thread puts ahead of a segment it stages. A failure loses the device.
pub(crate) fn staged(
    core: &Core,
    recorder: &mut Option<Recorder>,
) -> Result<vk::CommandBuffer, DeviceLoss> {
    let command = match recorder {
        Some(recorder) => next_own(core, recorder),
        None => {
            (core.recorders.take(core)).and_then(|taken| next_own(core, recorder.insert(taken)))
        }
    };
    command.map_err(|error| match error {
        Error::Vulkan { call, result } => DeviceLoss::of(call)(result),
        error => unreachable!("a recorder fails only in a Vulkan call: {error}"),
    })
}

/// Ends `command`, recording, a command buffer of the runtime's own on the submit thread
/// ([`next_own`]). A failed end leaves it invalid (Vulkan 1.4, `vkEndCommandBuffer`): only a reset
/// of its pool makes it usable again. For the device tests, the end fails out of device memory in
/// place of the driver's call while `Stands::fail_record_ends` takes one.
pub(crate) fn end_own(core: &Core, command: vk::CommandBuffer) -> Result<(), vk::Result> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if fails(&core.stands.fail_record_ends) {
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    // SAFETY: the command buffer is recording, and only the submit thread has it.
    unsafe { core.device.end_command_buffer(command) }
}

/// A secondary command buffer of `recorder` ([`Recorder::secondary`]), begun for a transient
/// resolve's draws. For the device tests, the begin fails out of device memory in place of the
/// driver's calls while `Stands::fail_secondary_begins` takes one.
pub(crate) fn next_secondary(
    core: &Core,
    recorder: &mut Recorder,
    inheritance: &vk::CommandBufferInheritanceInfo<'_>,
) -> Result<vk::CommandBuffer, Error> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if fails(&core.stands.fail_secondary_begins) {
        return Err(Error::Vulkan {
            call: "vkBeginCommandBuffer",
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        });
    }
    recorder.secondary(core, inheritance)
}

/// Ends `secondary`, recording ([`next_secondary`]). For the device tests, the end fails out of
/// device memory in place of the driver's call while `Stands::fail_secondary_ends` takes one.
pub(crate) fn end_secondary(core: &Core, secondary: vk::CommandBuffer) -> Result<(), vk::Result> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if fails(&core.stands.fail_secondary_ends) {
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    // SAFETY: the command buffer is recording, and only its encoder has it, which ends it once.
    unsafe { core.device.end_command_buffer(secondary) }
}

/// Runs `record`, a recording of the runtime's own on the submit thread that begins and ends its
/// command buffer ([`next_own`], [`end_own`]): an upload's begin, a hand-over of memory another
/// API shares, the moves of heap textures from undefined that a withdrawn command buffer made.
/// Where a Vulkan call of it answers out of host or device memory, this thread frees every idle
/// allocation now, as ahead of a submission's retry (`crate::memory::free_ahead_of_retry`), and
/// `record` runs once more ([`Metric::RecordRetries`]),
/// from a new begin: a run that fails leaves its command buffer unused, a recorder it took given
/// back or holding it spent (a command buffer whose end failed is invalid, Vulkan 1.4,
/// `vkEndCommandBuffer`), and counts nothing of what it recorded. What the runtime marked before
/// the recording (a texture's move, a making owed) is not undone: the second run records the same
/// commands. A failure of that run, or any other failed result, is the loss of its call. The
/// caller holds no work lock, which that free takes (the moves a segment's checks find owed, which
/// `crate::alias::stage` records under it, are therefore not made again).
pub(crate) fn retried<T>(
    core: &Core,
    mut record: impl FnMut() -> Result<T, Error>,
) -> Result<T, DeviceLoss> {
    let recorded = match record() {
        Err(Error::Vulkan { result, .. }) if short_of_memory(result) => {
            core.counters.count(Metric::RecordRetries);
            crate::memory::free_ahead_of_retry(core);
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
    /// reads and writes seeing the earlier shader writes, uniform reads (`Core::constant_views`)
    /// among them, which Vulkan's shader read access leaves out, and where `indirect` (the
    /// dispatch that follows it reads its arguments from a buffer), their indirect argument reads
    /// too. The other commands a segment records that read or write memory, blit copies and render
    /// passes, order themselves against every command before and after them with barriers of
    /// their own, a pass's after it owed where it moves no attachment and recorded as
    /// [`Reach::Commands`] whatever reach pays it (`Building::owe_pass`), so it orders the
    /// segment's commands as [`Reach::Commands`] would.
    Dispatches { indirect: bool },
    /// Every later command, in this submission and every later one on the queue.
    Commands,
    /// Every later command, and the host once it has waited for the work.
    Host,
    /// The task stages and the indirect reads of later mesh draws, which wait for every earlier
    /// command and see the writes an earlier barrier made available (`crate::unordered`).
    Tasks,
}

impl Reach {
    /// Whether the barrier orders indirect argument reads after the writes before it.
    pub(crate) fn reaches_indirect(self) -> bool {
        match self {
            Reach::Dispatches { indirect } => indirect,
            Reach::Commands | Reach::Host => true,
            // It makes no write available.
            Reach::Tasks => false,
        }
    }
}

/// What a global barrier that reaches every later command makes the earlier writes visible to.
/// `MEMORY_READ` holds the indirect argument reads (vkspec 1.4.366, 7.1.3, Access Types); they are
/// named beside it because ANV (Mesa 26.2.6) generates the draws of several multi-draws in one place
/// and ends that place at a barrier that names `INDIRECT_COMMAND_READ` alone: past one of
/// `MEMORY_READ`, a multi-draw reads the arguments and the count from before the writes.
pub(crate) const EVERY_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::MEMORY_READ.as_raw()
        | vk::AccessFlags2::MEMORY_WRITE.as_raw()
        | vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw(),
);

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

/// Whether one of `barriers` has later colour writes wait for every earlier one: an image barrier's
/// stages are those of every image.
pub(crate) fn colors_wait(barriers: &[vk::ImageMemoryBarrier2<'_>]) -> bool {
    let colors = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
        | vk::PipelineStageFlags2::ALL_GRAPHICS
        | vk::PipelineStageFlags2::ALL_COMMANDS;
    (barriers.iter()).any(|barrier| {
        barrier.src_stage_mask.intersects(colors) && barrier.dst_stage_mask.intersects(colors)
    })
}

/// Has the colour writes of every later rendering in `buffer` wait for those of every earlier one,
/// and makes nothing visible: for a driver whose renderings that share nothing meet all the same
/// ([`DriverBug::UnblendedBetweenBlends`](crate::floor::DriverBug::UnblendedBetweenBlends)).
pub(crate) fn colors_after_colors(device: &ash::Device, buffer: vk::CommandBuffer) {
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
    let dependency = vk::DependencyInfo::default().memory_barriers(&barrier);
    // SAFETY: the buffer records outside any rendering (the caller's word).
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
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::UNIFORM_READ
                | vk::AccessFlags2::SHADER_WRITE,
        ),
        Reach::Dispatches { indirect: true } => (
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT,
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::UNIFORM_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::INDIRECT_COMMAND_READ,
        ),
        // The earlier writes are available already, by the barrier that ended their command buffer
        // (`crate::unordered`).
        Reach::Tasks => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TASK_SHADER_EXT | vk::PipelineStageFlags2::DRAW_INDIRECT,
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::UNIFORM_READ
                | vk::AccessFlags2::INDIRECT_COMMAND_READ,
        ),
        Reach::Commands => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            EVERY_ACCESS,
        ),
        Reach::Host => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
            EVERY_ACCESS | vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE,
        ),
    };
    vk::MemoryBarrier2::default()
        .src_stage_mask(source)
        .src_access_mask(written)
        .dst_stage_mask(stages)
        .dst_access_mask(accesses)
}

/// Ends a segment's command buffer after its one barrier: a later command buffer's commands run
/// after this one's, as Metal orders the command buffers of a queue. With `reach` it orders every
/// write of memory, and [`Reach::Host`] (the segment wrote Shared memory, or signals an event) also
/// reaches the host, so Shared memory reads the GPU's writes once the command buffer completes or
/// the host sees the event; it then also makes the image moves `images`: a presenting command
/// buffer's drawables' moves to the present layout. With none, `images` are the barriers that order
/// everything the segment left unordered (`crate::unordered`), one or more, each of every command
/// on both its sides. Where `stamp` is given (the command buffer's last segment), its end
/// timestamp is the last command, after the barrier. A segment begins with no barrier: the one
/// ending each earlier segment, upload and fill covers it.
pub(crate) fn end(
    device: &ash::Device,
    buffer: vk::CommandBuffer,
    reach: Option<Reach>,
    images: &[vk::ImageMemoryBarrier2<'_>],
    stamp: Option<Pair>,
    counters: &Counters,
) -> Result<(), vk::Result> {
    debug_assert!(reach.is_some() || !images.is_empty(), "an end orders");
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if matches!(reach, Some(Reach::Host)) {
        counters.reach_host();
    }
    let memory = reach.map(memory_barrier);
    let dependency = vk::DependencyInfo::default()
        .memory_barriers(memory.as_slice())
        .image_memory_barriers(images);
    // SAFETY: the buffer is recording, outside any rendering; each image is the device's, in the
    // layout its move names.
    unsafe { device.cmd_pipeline_barrier2(buffer, &dependency) };
    counters.count(Metric::SegmentEndBarriers);
    if let Some(pair) = stamp {
        times::write_end(device, buffer, pair.pool, pair.first);
    }
    // SAFETY: the buffer is recording.
    unsafe { device.end_command_buffer(buffer) }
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
    /// For the device tests: the resets of a recorder's pool of secondaries
    /// ([`secondary_resets`](Self::secondary_resets)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    secondary_resets: std::sync::atomic::AtomicU64,
    /// For the device tests: the recorders made ([`made`](Self::made)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    made: std::sync::atomic::AtomicU64,
    /// For the device tests: the recorders taken, idle or made ([`taken`](Self::taken)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    taken: std::sync::atomic::AtomicU64,
    /// For the device tests: the released pools begun once ([`readied`](Self::readied)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    readied: std::sync::atomic::AtomicU64,
    /// For the device tests: the command buffers allocated from a pool that had none freed since
    /// its last trim ([`anew`](Self::anew)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    anew: std::sync::atomic::AtomicU64,
}

/// Hands `recorder`'s command pools to the reaper to destroy, its command buffers with them.
fn retire(core: &Core, recorder: Recorder) {
    (core.counters).fall_by(Gauge::RecorderCommandBuffers, recorder.held());
    for pool in recorder.pools() {
        core.reaper.give(Job::Free(Free::CommandPool(pool)));
    }
}

/// The idle recorders, by whether their pools kept their memory, each list in the order they went
/// idle: a take has the last.
#[derive(Default)]
struct Idle {
    warm: Vec<Recorder>,
    cold: Vec<Recorder>,
    /// When the window of the watch began ([`Recorders::due`]), on the idle rule's clock
    /// (`crate::memory::Pool::clock`): at the block-maker thread's first look that found one warm.
    watched: Option<u64>,
    /// The fewest warm since then: no take reached so many of `warm`, from its first.
    unreached: usize,
}

impl Idle {
    /// How many command buffers past the first of each pool are over [`QUIET_SPARE`].
    fn over(&self) -> usize {
        let spare = (self.warm.iter().chain(&self.cold)).map(Recorder::spare);
        spare.sum::<usize>().saturating_sub(QUIET_SPARE)
    }

    /// When the pools of the warm recorder that takes reach last are to release their memory, at
    /// `now`: once no take has reached it through a window of [`WATCH_NANOS`]. A window begins as
    /// the one before it ends. `None` where none is warm.
    fn due(&mut self, now: u64) -> Option<Due> {
        if let Some(from) = self.watched {
            let until = from.saturating_add(WATCH_NANOS);
            if now < until {
                return Some(Due::At(until));
            }
            if self.unreached > 0 {
                return Some(Due::Now);
            }
        }
        let warm = !self.warm.is_empty();
        self.watched = warm.then_some(now);
        self.unreached = self.warm.len();
        warm.then(|| Due::At(now.saturating_add(WATCH_NANOS)))
    }
}

impl Recorders {
    pub(crate) fn new(family: u32) -> Recorders {
        Recorders {
            family,
            idle: Mutex::new(Idle::default()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            resets: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            secondary_resets: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            made: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            taken: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            anew: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            readied: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// An idle recorder, one whose pool kept its memory first, or a new one.
    pub(crate) fn take(&self, core: &Core) -> Result<Recorder, Error> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (self.taken).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let popped = {
            let mut idle = lock(&self.idle);
            let popped = idle.warm.pop().or_else(|| idle.cold.pop());
            idle.unreached = idle.unreached.min(idle.warm.len());
            popped
        };
        if let Some(recorder) = popped {
            (core.counters).fall_by(Gauge::IdleRecorderCommandBuffers, recorder.held());
            return Ok(recorder);
        }
        let primaries = Buffers::new(&core.device, self.family)?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (self.made).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Recorder {
            primaries,
            secondaries: None,
            hazards: Hazards::default(),
        })
    }

    /// Takes back a recorder whose work has completed, or that never submitted: its pool is reset
    /// for the next one, or, past [`IDLE_MAX`], given to the reaper to destroy.
    ///
    /// While fewer than [`WARM`] idle recorders kept their memory, the reset keeps the pool's
    /// memory for its next command buffer, and the recorder its hazard table: releasing the
    /// memory at every reset made the UHD Graphics 630's Windows driver take about 170 us more per
    /// command buffer (a burst of 2,000 command buffers 19.6 ms against 360 ms). Past them, which
    /// only a burst reaches, the reset releases the pool's memory to the driver
    /// (`VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT`) and the recorder drops its hazard table, so
    /// the burst's recorders hold neither while idle. The reset runs outside the lock, after a read
    /// of the count that another thread's give-back can pass meanwhile: a recorder whose reset kept
    /// its memory then goes among the released ones, and holds it until its next use.
    ///
    /// One that comes back on a device already quiet (a command buffer dropped uncommitted, or one
    /// whose handlers ran on past the quiet time) wakes the block-maker thread to cut it
    /// ([`cut_idle`](Self::cut_idle)). The first warm one wakes it too where it does not watch them
    /// yet ([`due`](Self::due)).
    pub(crate) fn give_back(&self, core: &Core, mut recorder: Recorder) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (self.resets).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let warm = lock(&self.idle).warm.len() < WARM;
        let flags = match warm {
            true => vk::CommandPoolResetFlags::empty(),
            false => vk::CommandPoolResetFlags::RELEASE_RESOURCES,
        };
        // SAFETY: no command buffer of the recorder is pending.
        let mut reset = unsafe { recorder.primaries.reset(&core.device, flags) };
        // The secondaries' pool where one was recorded, or where it is to release its memory.
        if let Some(secondaries) = &mut recorder.secondaries {
            if reset.is_ok() && (secondaries.used > 0 || !warm) {
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                (self.secondary_resets).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                // SAFETY: as above.
                reset = unsafe { secondaries.reset(&core.device, flags) };
                if reset.is_ok() {
                    // Reuse at most one secondary per cached primary. A single command buffer can
                    // contain arbitrarily many render encoders. Its burst need not stay in an idle
                    // pool.
                    // SAFETY: the pool has just been reset.
                    unsafe { secondaries.keep(core, recorder.primaries.buffers.len()) };
                }
            }
        }
        match warm {
            // No write of the command buffers before is one of the next's.
            true => recorder.hazards.restart(true),
            false => recorder.hazards = Hazards::default(),
        }
        if reset.is_err() {
            return retire(core, recorder);
        }
        if !warm {
            core.counters.count(Metric::RecorderReleases);
        }
        match self.put(core, recorder, warm, None) {
            true => core.pool.nudge(),
            false => core.pool.idled(),
        }
    }

    /// Puts `recorder`, reset, among the idle ones, those whose pools kept their memory where
    /// `warm` and there is room there, as the last of its list or, where it was cut, at its place
    /// `at`; past [`IDLE_MAX`] it goes to the reaper. Whether one is warm and the block-maker
    /// thread does not watch them.
    fn put(&self, core: &Core, recorder: Recorder, warm: bool, at: Option<usize>) -> bool {
        let mut idle = lock(&self.idle);
        if idle.warm.len() + idle.cold.len() >= IDLE_MAX {
            drop(idle);
            retire(core, recorder);
            return false;
        }
        // Under the lock, so the take that finds it falls the gauge after this.
        (core.counters).rise_by(Gauge::IdleRecorderCommandBuffers, recorder.held());
        let list = match warm && idle.warm.len() < WARM {
            true => &mut idle.warm,
            false => &mut idle.cold,
        };
        // Takes and give-backs meanwhile were at the list's end.
        list.insert(at.map_or(list.len(), |at| at.min(list.len())), recorder);
        !idle.warm.is_empty() && idle.watched.is_none()
    }

    /// Whether the idle recorders hold more than [`QUIET_SPARE`] command buffers past the first of
    /// each pool, those freed and still with the driver counted.
    pub(crate) fn over_bound(&self) -> bool {
        lock(&self.idle).over() > 0
    }

    /// One pass of the quiet device's cut, on the block-maker thread (`crate::memory`'s
    /// `idle_step`), where the idle recorders are [over their bound](Self::over_bound): the one a
    /// take would reach last of those that hold any command buffer past a pool's first gives up
    /// what is over, as far as it has it; nothing where a take meanwhile left them within it. The
    /// driver's calls run outside the lock, the recorder out of the idle ones meanwhile, so a take
    /// waits for none of them, and it goes back to its place, so the next frame takes the
    /// recorders the one before used, with their command buffers. Each keeps its hazard table.
    pub(crate) fn cut_idle(&self, core: &Core) {
        let (mut recorder, warm, at, over) = {
            let mut idle = lock(&self.idle);
            let over = idle.over();
            if over == 0 {
                return;
            }
            let last = |recorders: &[Recorder]| recorders.iter().position(|r| r.spare() > 0);
            let (recorder, warm, at) = match last(&idle.cold) {
                Some(at) => (idle.cold.remove(at), false, at),
                None => {
                    let Some(at) = last(&idle.warm) else {
                        return;
                    };
                    (idle.warm.remove(at), true, at)
                }
            };
            (core.counters).fall_by(Gauge::IdleRecorderCommandBuffers, recorder.held());
            (recorder, warm, at, over)
        };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (core.pool).meet(|at| matches!(at, crate::memory::GateAt::Cut));
        // SAFETY: an idle recorder's pools were reset as it was given back, and only its taker
        // records from them.
        unsafe {
            let left = match &mut recorder.secondaries {
                Some(secondaries) => secondaries.cut(core, over),
                None => over,
            };
            recorder.primaries.cut(core, left);
        }
        self.put(core, recorder, warm, Some(at));
    }

    /// In a pass of the idle rule on the block-maker thread (`crate::memory`'s `idle_step`):
    /// whether an idle recorder's pools are to release their memory
    /// ([`release_idle`](Self::release_idle)), or when the next look at them is (`Err`), in use and
    /// on a quiet device alike. `None` where no time brings it.
    pub(crate) fn due(&self, core: &Core) -> Option<Result<(), Wake>> {
        let mut idle = lock(&self.idle);
        idle.due(core.pool.clock()).map(|due| match due {
            Due::Now => Ok(()),
            due => Err(Wake::of(due)),
        })
    }

    /// Where one is [due](Self::due): the pools of the warm recorder that takes reach last release
    /// their memory (`VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT`), and it goes among the released
    /// ones, its hazard table dropped as theirs are. It keeps its command buffers, so its next use
    /// makes none anew. A trim gives back what stands behind freed command buffers alone: Mesa's
    /// KosmicKrisp (26.3.2, by its source) keeps the memory that commands are encoded into with the
    /// pool, at the most it ever needed, and lets it go at this reset or with the pool. The driver's
    /// calls run as [`cut_idle`](Self::cut_idle)'s do.
    ///
    /// The first command buffer of its primaries is then begun and ended once ([`Buffers::ready`]), so
    /// the recorder's next use begins without the driver's allocator. A take meanwhile has another
    /// idle recorder, or makes one.
    pub(crate) fn release_idle(&self, core: &Core) {
        let mut recorder = {
            let mut idle = lock(&self.idle);
            if idle.due(core.pool.clock()) != Some(Due::Now) {
                return;
            }
            let recorder = idle.warm.remove(0);
            idle.unreached = idle.unreached.saturating_sub(1);
            (core.counters).fall_by(Gauge::IdleRecorderCommandBuffers, recorder.held());
            recorder
        };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (core.pool).meet(|at| matches!(at, crate::memory::GateAt::Cut));
        let release = vk::CommandPoolResetFlags::RELEASE_RESOURCES;
        // SAFETY: an idle recorder's command buffers are not pending, and only its taker records
        // from its pools.
        let mut reset = unsafe { recorder.primaries.reset(&core.device, release) };
        if let (Ok(()), Some(secondaries)) = (reset, &mut recorder.secondaries) {
            // SAFETY: as above.
            reset = unsafe { secondaries.reset(&core.device, release) };
        }
        recorder.hazards = Hazards::default();
        // SAFETY: as above.
        let ready = reset.is_ok() && unsafe { recorder.primaries.ready(core) }.is_ok();
        match ready {
            true => {
                core.counters.count(Metric::RecorderReleases);
                self.put(core, recorder, false, None);
            }
            false => retire(core, recorder),
        }
    }

    /// For the device tests: how many command pool resets ([`give_back`](Self::give_back)) began.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn resets(&self) -> u64 {
        (self.resets).load(std::sync::atomic::Ordering::SeqCst)
    }

    /// For the device tests: how many times [`give_back`](Self::give_back) reset a recorder's pool
    /// of secondaries.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn secondary_resets(&self) -> u64 {
        (self.secondary_resets).load(std::sync::atomic::Ordering::SeqCst)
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

    /// For the device tests: how many command buffers were allocated from a pool that had none
    /// freed since its last trim, so made anew by the driver.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn anew(&self) -> u64 {
        (self.anew).load(std::sync::atomic::Ordering::SeqCst)
    }

    /// For the device tests: how many pools were begun once behind the release of their memory
    /// ([`Buffers::ready`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn readied(&self) -> u64 {
        (self.readied).load(std::sync::atomic::Ordering::SeqCst)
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
            .map(|recorder| {
                let secondaries = (recorder.secondaries.as_ref()).map_or(0, |s| s.buffers.len());
                [recorder.primaries.buffers.len(), secondaries]
            })
            .collect()
    }

    /// At teardown: destroys every idle recorder.
    pub(crate) fn destroy_all(&mut self, device: &ash::Device, counters: &Counters) {
        let idle = self
            .idle
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for recorder in idle.warm.drain(..).chain(idle.cold.drain(..)) {
            counters.fall_by(Gauge::IdleRecorderCommandBuffers, recorder.held());
            counters.fall_by(Gauge::RecorderCommandBuffers, recorder.held());
            for pool in recorder.pools() {
                // SAFETY: the device is idle; destroying the pool frees its command buffers.
                unsafe { device.destroy_command_pool(pool, None) };
            }
        }
    }
}

//! What an import of host memory waits for before its pages go back to the consumer: a submission
//! begun after the import was made, with a command buffer in it, that has completed.
//!
//! A driver may give an import to the GPU beside the calls that make it. Intel's driver for
//! Windows (101.2140, on a UHD Graphics 630) does: where an import no submission has followed is
//! freed and its pages are unmapped within some tens of microseconds of its making, while other
//! work is in flight or before the queue's first submission, the device is lost, though Vulkan
//! makes the pages the application's again as `vkFreeMemory` returns ("the application must ensure
//! that the imported memory range remains valid and accessible for the lifetime of the imported
//! memory object"). The loss shows late: the driver signals the fence of a submission the lost
//! device never ran, as Vulkan lets it, and `vkQueueSubmit2` answers `VK_ERROR_DEVICE_LOST` only
//! after that. Neither `vkFreeMemory`, nor `vkDeviceWaitIdle`, nor a `vkQueueSubmit2` with no
//! command buffer waits for the import there, and nor does a submission that has returned and not
//! completed. A completed one with a command buffer does, whether or not it uses the import (one
//! barrier in it is enough: no loss in 14,712 imports, where a completed submission with no
//! command buffer lost the device in 9 runs of 10; job 110591). No Vulkan query tells such a
//! driver from another, so every device keeps the one rule, and no clock is in it.
//!
//! So each making of such an import has a number, and each submission that is the first to follow
//! a making is a step that settles every making before it, once it completes. An import a command
//! buffer used is settled by that command buffer's own submission at the latest, which retired
//! before the import was given back: it waits for nothing. One no submission followed takes a
//! submission of the runtime's own, of one command buffer that holds one barrier
//! ([`Metrics::import_settles`](crate::Metrics::import_settles)), made as the block-maker thread
//! first meets the import given back; imports given back together share it. The thread waits for
//! neither: it looks again each millisecond (`crate::memory::run`), and submits again then where
//! the submission failed for want of memory.
//!
//! The same submission asks a device that has completed nothing for a while whether it is lost
//! ([`Settle::ask`]), from the completion thread.

use ash::vk;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

use crate::command::DeviceLoss;
use crate::counters::Metric;
use crate::device::{lock, Core};
use crate::error::Error;
use crate::submit::short_of_memory;

/// The submissions of the runtime's own that a wait with no deadline, the teardown's, makes where
/// each fails for want of memory, a millisecond apart.
const TRIES: u32 = 100;

/// The makings of host memory's imports, and the submissions that settle them.
#[derive(Default)]
pub(crate) struct Settle {
    /// The imports of host memory made.
    makings: AtomicU64,
    /// The makings the last step follows. Written under [`steps`](Self::steps)'s lock.
    followed: AtomicU64,
    steps: Mutex<Steps>,
}

/// The steps not yet seen to complete, in the order they were submitted.
#[derive(Default)]
struct Steps {
    /// The makings whose step completed.
    settled: u64,
    /// Each step: the makings it follows, more than the step before it, and what tells that it
    /// completed. At most one a submission in flight, as each new one drops those completed.
    pending: VecDeque<(u64, Step)>,
    /// What the runtime's own submissions take, from the first of them.
    own: Option<Own>,
    /// The imports given back unsettled and not yet freed, and their bytes.
    held: (u64, u64),
}

/// A submission that follows a making.
#[derive(Clone, Copy)]
enum Step {
    /// One of the device's work: this progress value completes with it.
    Work(u64),
    /// One of the runtime's own for this: this value of [`Own::timeline`].
    Own(u64),
}

/// The runtime's own submission: its command buffer, recorded once and submitted as often as it
/// is asked, and the timeline each submission of it signals the next value of.
struct Own {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    timeline: vk::Semaphore,
    last: u64,
}

impl Settle {
    /// An import of host memory was made: its number, from 1.
    pub(crate) fn made(&self) -> u64 {
        self.makings.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// The makings before now, read before a submission's call.
    pub(crate) fn makings(&self) -> u64 {
        self.makings.load(Ordering::SeqCst)
    }

    /// A submission of the device's work returned, whose call began after `makings` were read;
    /// `value` is the progress value signalled after a command buffer of it, None where it holds
    /// none. Called under the queue's lock. A submission that follows no new making costs two
    /// loads.
    pub(crate) fn submitted(&self, core: &Core, makings: u64, value: impl FnOnce() -> Option<u64>) {
        if makings <= self.followed.load(Ordering::Relaxed) {
            return;
        }
        if let Some(value) = value() {
            let mut steps = lock(&self.steps);
            steps.advance(core);
            steps.pending.push_back((makings, Step::Work(value)));
            self.followed.store(makings, Ordering::Relaxed);
        }
    }

    /// An import of `bytes` whose making had the number `made` is given back: true where it is not
    /// settled, and so held and counted ([`Metrics::imports_held`](crate::Metrics::imports_held))
    /// until [`let_go`](Self::let_go).
    pub(crate) fn hold(&self, core: &Core, made: u64, bytes: u64) -> bool {
        let mut steps = lock(&self.steps);
        steps.advance(core);
        if made <= steps.settled {
            return false;
        }
        steps.held.0 += 1;
        steps.held.1 += bytes;
        core.counters.import_held(steps.held.0, steps.held.1);
        true
    }

    /// An import held, of `bytes`, is freed.
    pub(crate) fn let_go(&self, bytes: u64) {
        let mut steps = lock(&self.steps);
        steps.held.0 -= 1;
        steps.held.1 -= bytes;
    }

    /// Whether the import whose making had the number `made` is settled, or never will be: a
    /// device that is lost, or that takes no submission of the runtime's own, gives the pages back
    /// at once. Where no submission followed the making, one of the runtime's own does now, or, where
    /// another thread is submitting or it fails for want of memory, as the caller asks again. Waits
    /// for nothing.
    pub(crate) fn over(&self, core: &Core, made: u64) -> bool {
        {
            let mut steps = lock(&self.steps);
            steps.advance(core);
            if made <= steps.settled {
                return true;
            }
        }
        if core.work.lock().loss().is_some() {
            return true;
        }
        if made <= self.followed.load(Ordering::Relaxed) {
            return false;
        }
        // Tried alone: a submission may hold the queue while it waits for this thread's frees.
        let queue = match core.queue.try_lock() {
            Ok(queue) => queue,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        (self.submit(core, *queue, Metric::ImportSettles)).is_err_and(|error| !short(&error))
    }

    /// As [`over`](Self::over), waiting on the calling thread until it is, up to `deadline`: for
    /// the imports left as the device stops or goes. False at the deadline; with none, true too
    /// once [`TRIES`] submissions failed for want of memory.
    pub(crate) fn now(&self, core: &Core, made: u64, deadline: Option<Instant>) -> bool {
        let mut tries = 0;
        loop {
            if self.over(core, made) {
                return true;
            }
            let step = match self.step(core, made) {
                Some(step) => Ok(step),
                None => self.submit(core, *lock(&core.queue), Metric::ImportSettles),
            };
            match step {
                Ok((timeline, value)) => return core.wait_timeline(timeline, value, deadline),
                Err(error) if !short(&error) => return true,
                Err(_) => tries += 1,
            }
            match deadline {
                Some(deadline) if Instant::now() >= deadline => return false,
                None if tries == TRIES => return true,
                _ => std::thread::sleep(Duration::from_millis(1)),
            }
        }
    }

    /// The step submitted that settles the making numbered `made`, as the timeline and the value
    /// that complete with it.
    fn step(&self, core: &Core, made: u64) -> Option<(vk::Semaphore, u64)> {
        let steps = lock(&self.steps);
        let after = steps.pending.iter().find(|(makings, _)| *makings >= made);
        match after?.1 {
            Step::Work(value) => Some((core.done.progress, value)),
            Step::Own(value) => steps.own.as_ref().map(|own| (own.timeline, value)),
        }
    }

    /// Asks a device that has completed nothing for a while whether it is lost, by the runtime's own
    /// submission ([`Metrics::loss_asks`](crate::Metrics::loss_asks)), one command buffer that does
    /// no work: the loss its call answers. A submission with none might not ask: every loss seen of
    /// a driver that tells it to a later submission alone came at one with a command buffer. Where another thread holds the queue, that one's call asks. Waits for nothing.
    pub(crate) fn ask(&self, core: &Core) -> Option<DeviceLoss> {
        let queue = match core.queue.try_lock() {
            Ok(queue) => queue,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        // For the device tests: the loss a driver tells this call alone (`Stands::lose_asks`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if core.stands.lose_asks.load(Ordering::Relaxed) {
            return Some(DeviceLoss::of("vkQueueSubmit2")(
                vk::Result::ERROR_DEVICE_LOST,
            ));
        }
        match self.submit(core, *queue, Metric::LossAsks) {
            Err(Error::Vulkan { call, result }) if result == vk::Result::ERROR_DEVICE_LOST => {
                Some(DeviceLoss::of(call)(result))
            }
            _ => None,
        }
    }

    /// Submits the runtime's own command buffer to the queue, which the caller holds, a step that
    /// follows every making so far, counted as `cause`: the timeline and the value it signals as it
    /// completes.
    fn submit(
        &self,
        core: &Core,
        queue: vk::Queue,
        cause: Metric,
    ) -> Result<(vk::Semaphore, u64), Error> {
        let mut steps = lock(&self.steps);
        let makings = self.makings();
        if steps.own.is_none() {
            steps.own = Some(Own::new(core)?);
        }
        let Some(own) = steps.own.as_mut() else {
            unreachable!("made above");
        };
        let (timeline, value) = (own.timeline, own.last + 1);
        // Never empty: a completed `vkQueueSubmit2` with no command buffer settles nothing on the
        // driver the module names (job 110591).
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(own.command)];
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(timeline)
            .value(value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let info = vk::SubmitInfo2::default()
            .command_buffer_infos(&commands)
            .signal_semaphore_infos(&signals);
        // SAFETY: the queue is held; the command buffer is executable and made for simultaneous
        // use; the value is above every value the timeline was given, all under this lock.
        unsafe { crate::submit::queue_submit2(core, queue, &[info]) }
            .map_err(Error::vulkan("vkQueueSubmit2"))?;
        core.counters.count(cause);
        own.last = value;
        steps.pending.push_back((makings, Step::Own(value)));
        self.followed.store(makings, Ordering::Relaxed);
        Ok((timeline, value))
    }

    /// Destroys what the runtime's own submissions took, at the device's teardown, the device idle.
    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        let steps = (self.steps.get_mut()).unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(own) = steps.own.take() {
            // SAFETY: the device is idle, and nothing submits or reads any more.
            unsafe {
                device.destroy_semaphore(own.timeline, None);
                device.destroy_command_pool(own.pool, None);
            }
        }
    }
}

/// Whether the runtime's own submission, or what it takes, failed for want of memory.
fn short(error: &Error) -> bool {
    matches!(error, Error::Vulkan { result, .. } if short_of_memory(*result))
}

impl Steps {
    /// Drops the oldest steps that completed.
    fn advance(&mut self, core: &Core) {
        while let Some(&(makings, step)) = self.pending.front() {
            let reached = match (step, &self.own) {
                (Step::Work(value), _) => core.done.completed() >= value,
                (Step::Own(value), Some(own)) => {
                    // SAFETY: the timeline is live: it goes with the device.
                    match unsafe { core.device.get_semaphore_counter_value(own.timeline) } {
                        Ok(counter) => counter >= value,
                        Err(result) => result == vk::Result::ERROR_DEVICE_LOST,
                    }
                }
                (Step::Own(_), None) => true,
            };
            if !reached {
                return;
            }
            self.settled = makings;
            self.pending.pop_front();
        }
    }
}

impl Own {
    fn new(core: &Core) -> Result<Own, Error> {
        let device = &core.device;
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(core.family);
        // SAFETY: the device is live.
        let pool = unsafe { device.create_command_pool(&info, None) }
            .map_err(Error::vulkan("vkCreateCommandPool"))?;
        let made = record(device, pool)
            .and_then(|command| Ok((command, crate::complete::timeline(device)?)));
        match made {
            Ok((command, timeline)) => Ok(Own {
                pool,
                command,
                timeline,
                last: 0,
            }),
            Err(error) => {
                // SAFETY: nothing was submitted from the pool.
                unsafe { device.destroy_command_pool(pool, None) };
                Err(error)
            }
        }
    }
}

/// One barrier between everything before it and everything after it. The submission carries a
/// command buffer because one without any settles nothing (the module's text), and the command
/// buffer a command so no driver has cause to pass over it.
fn record(device: &ash::Device, pool: vk::CommandPool) -> Result<vk::CommandBuffer, Error> {
    let info = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is this thread's.
    let command = unsafe { device.allocate_command_buffers(&info) }
        .map_err(Error::vulkan("vkAllocateCommandBuffers"))?[0];
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
    let all = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    let barrier = vk::DependencyInfo::default().memory_barriers(&all);
    // SAFETY: the command buffer is new, and synchronization2 is the floor's.
    unsafe {
        (device.begin_command_buffer(command, &begin))
            .map_err(Error::vulkan("vkBeginCommandBuffer"))?;
        device.cmd_pipeline_barrier2(command, &barrier);
        (device.end_command_buffer(command)).map_err(Error::vulkan("vkEndCommandBuffer"))?;
    }
    Ok(command)
}

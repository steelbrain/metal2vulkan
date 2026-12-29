//! A lost device's fault report (`VK_EXT_device_fault`): read once, at the device's first loss of
//! the runtime's own, where device creation enabled the extension, each of its addresses placed
//! among the runtime's own ranges a shader reaches by device address ([`Spans`]): the live ones
//! and the last [`FREED`] freed, noted as each is made and freed. With it, each queue's last
//! [`RECENT`] command buffers committed ([`Recent`]), each with the pipeline states its encoders
//! set ([`Binds`]) and how it retired: written as each state is set and as each command buffer
//! commits and retires. Nothing is read beside the work. A lost device's [`LossTiming`] is the
//! completion thread's (`crate::complete`), with the failing call's time, the frees in flight, the
//! ranges freed from [`TRAIL`] before the last completion on, the command buffers in flight with
//! the pipelines each holds and how each was made, and the last pipelines destroyed, read at the
//! loss.

use crate::command::{CommandBufferError, DeviceLoss};
use crate::device::{lock, Core};
use crate::memory::{AllocationId, BlockId, MemoryClass};
use ash::vk;
use metal2vulkan::cache::{Hash256, SEMANTICS_VERSION};
use metal2vulkan::pipeline::KernelBuffers;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Mutex;

/// The freed ranges a device keeps for its fault report ([`Spans`]), the oldest dropped first.
pub(crate) const FREED: usize = 1024;

/// How far back from the last completion before a loss its timing names the ranges freed
/// ([`LossTiming::freed`]): 1 s, in nanoseconds.
pub(crate) const TRAIL: u64 = 1_000_000_000;

/// The command buffers in flight a loss names ([`LossTiming::unfinished`]): the oldest this many.
pub(crate) const UNFINISHED: usize = 64;

/// The most recently made pipelines [`LossTiming`]'s line names of each command buffer in flight,
/// and the calls it names of each pipeline.
const NAMED: usize = 4;

/// The kernels in flight [`LossTiming`]'s line names: the first this many.
const KERNELS_NAMED: usize = 32;

/// The command buffers each queue keeps for its device's fault report ([`Recent`]): its last
/// committed.
pub(crate) const RECENT: usize = 8;

/// The pipeline states a command buffer keeps of those its encoders set ([`Binds`]): this many
/// first, and this many last after them.
pub(crate) const BINDS_KEPT: usize = 4;

/// What the driver reported of a lost device's fault ([`DeviceLoss::fault`]), as it gave it:
/// `vkGetDeviceFaultInfoEXT`'s description, addresses and vendor records, with each address placed
/// among the runtime's own ranges ([`places`](Self::places)). The consumer, which is told of every
/// allocation's mapping and unmapping ([`BlockMappings`](crate::BlockMappings)) and holds its own
/// blocks and buffers, places them among those.
///
/// Metal's counterpart is a command buffer's `MTLCommandBufferErrorPageFault`, which names no
/// address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceFault {
    /// The driver's description, empty where it gave none.
    pub description: String,
    /// The memory accesses it reported (each address of a kind that is no instruction pointer),
    /// in its order.
    pub accesses: Vec<FaultAddress>,
    /// The instruction pointers it reported (`INSTRUCTION_POINTER_UNKNOWN`, `_INVALID` and
    /// `_FAULT`), in its order.
    pub instructions: Vec<FaultAddress>,
    /// The vendor's records (`VkDeviceFaultVendorInfoEXT`): each one's description, code and data.
    pub vendor: Vec<(String, u64, u64)>,
    /// Each address of [`accesses`](Self::accesses), then of
    /// [`instructions`](Self::instructions), in their order, placed among the runtime's own ranges
    /// as the report was read. Empty in a fault the consumer reports.
    pub places: Vec<FaultPlace>,
    /// Each queue's last 8 command buffers committed as the report was read, of the queues then
    /// live, in commit order: which ran before the loss, whether each retired, and the pipeline
    /// states each set. Empty in a fault the consumer reports.
    /// [`Device::recent_command_buffers`](crate::Device::recent_command_buffers) reads the same
    /// record on any device, at any time.
    pub recent: Vec<RecentCommandBuffer>,
}

/// One of a queue's last 8 command buffers committed, as a lost device's fault report names it
/// ([`DeviceFault::recent`]) and
/// [`Device::recent_command_buffers`](crate::Device::recent_command_buffers) reads it, by the tags
/// the consumer gave it and the states it set
/// ([`CommandBuffer::set_tag`](crate::CommandBuffer::set_tag),
/// [`ComputePipelineState::set_tag`](crate::ComputePipelineState::set_tag),
/// [`RenderPipelineState::set_tag`](crate::RenderPipelineState::set_tag)). A command buffer
/// committed after the loss, which ends at once, or ended before it ran, is not among them. Its
/// `Display` is one line.
///
/// No Metal counterpart: Metal's `MTLCommandBufferErrorPageFault` names no command buffer but
/// the one that reports it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecentCommandBuffer {
    /// Its queue's number: the device's queues are numbered from 1 in the order made.
    pub queue: u64,
    /// Its tag ([`CommandBuffer::set_tag`](crate::CommandBuffer::set_tag)), 0 where none was
    /// given.
    pub tag: u64,
    /// The host time of its commit ([`host_time`](crate::host_time)).
    pub committed: u64,
    /// Whether it had retired as the report was read: it completed, or ended with an error
    /// ([`error`](Self::error)), and its handlers were to run.
    pub retired: bool,
    /// The error it ended with, as its [`CommandBuffer::error`](crate::CommandBuffer::error)
    /// answers it, where it had retired with one; None where it completed or had not retired.
    pub error: Option<CommandBufferError>,
    /// How many pipeline states its encoders set: each call that set a state other than the one
    /// its encoder had, a compute or a render one; the same state set again is none.
    pub binds: u64,
    /// The first states set, at most 4, in their order.
    pub first: Vec<BoundState>,
    /// The last states set after those, at most 4, in their order: as many as were set past the
    /// first 4, up to 4.
    pub last: Vec<BoundState>,
    /// The host time the report was read ([`host_time`](crate::host_time)), which its `Display`
    /// counts the commit's age back from.
    pub at: u64,
}

/// When a device's first loss came, against the last time the completion thread saw the GPU
/// complete the device's work before it, as
/// [`Device::loss_timing`](crate::Device::loss_timing) reads it: how long the GPU had gone without
/// a completion the runtime saw, and how many command buffers were then still in flight; how long
/// the failing call was inside the driver, where the runtime timed it, and whether a free of the
/// runtime's ran beside it; the frees in flight; the ranges freed from a second before that last
/// completion on; the command buffers in flight at the loss, each with how far the GPU had come in
/// it, the pipelines it holds and how the driver made them; and when the last pipelines were
/// destroyed: read once, at the loss, on every device, with or without a fault report
/// ([`DeviceLoss::fault`]). Its `Display` is one line.
///
/// No Metal counterpart: Metal reports a fault by the error of each command buffer it ends
/// (`MTLCommandBufferError`'s `PageFault`, `Timeout`, ...), with no time of the fault and no
/// record of the last completion before it.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LossTiming {
    /// The host time the runtime learned of the loss ([`host_time`](crate::host_time)): its
    /// own Vulkan call's failure, or the consumer's report
    /// ([`Device::report_loss`](crate::Device::report_loss)).
    pub at: u64,
    /// Who met the loss: a driver may give no timestamps of the command buffers in flight
    /// ([`GpuProgress::Refused`]) once a call of its own reported the loss, so a loss the submit
    /// thread met may have none.
    pub met_by: LossMetBy,
    /// The host time the completion thread last saw work of the device's complete before the
    /// loss: a command buffer, a part of one, or the runtime's own uploads and copies, as a host
    /// wait confirmed the progress value they signal. None where it saw none.
    pub last_completion: Option<u64>,
    /// The command buffers still in flight just after that completion: each submitted, whole or
    /// in part, and not yet seen complete. 0 where the completion thread saw none.
    pub in_flight: u64,
    /// How long the failing call was inside the driver, from the call to its failure, in
    /// nanoseconds of [`host_time`](crate::host_time), where the runtime timed it: a
    /// `vkQueueSubmit2` of the submit thread's, by the two clock reads around each such call
    /// ([`Metrics::submit_call_nanos`](crate::Metrics::submit_call_nanos)), and the completion
    /// thread's wait on the GPU (a `vkWaitSemaphores` of no timeout), from a clock read before
    /// each such wait to one at its failure. None for the runtime's other calls (its reads of the
    /// GPU's progress that do not wait, its recordings) and for a loss the consumer reports.
    pub call_nanos: Option<u64>,
    /// For a failing `vkQueueSubmit2`, whether a free of the runtime's ran beside it: the call
    /// entered the driver while one of the runtime's paced `vkFreeMemory` calls was inside it, or
    /// one began before the call returned, as
    /// [`Metrics::submissions_during_frees`](crate::Metrics::submissions_during_frees) counts it.
    /// None for every other call.
    pub call_met_free: Option<bool>,
    /// The memory pool's frees in flight as the loss came
    /// ([`Gauges::frees_in_flight`](crate::Gauges::frees_in_flight), read then).
    pub frees_in_flight: u64,
    /// The runtime's own ranges a shader reaches by device address that were freed from one second
    /// before [`last_completion`](Self::last_completion) on (before the loss, where it is None),
    /// oldest first, among the last 1,024 freed the device keeps: those a fault
    /// report places its addresses among ([`FaultPlace`]), read at the loss, on every device.
    pub freed: Vec<FaultRange>,
    /// The command buffers in flight at the loss, oldest first, at most the oldest 64: each
    /// submitted, whole or in part, by a `vkQueueSubmit2` that succeeded, and not yet seen
    /// complete. Those of the failing `vkQueueSubmit2` itself are not among them: where they were
    /// committed [`DeviceFault::recent`] names them. However many finished ones came after it on
    /// its queue, one still in flight is here.
    pub unfinished: Vec<UnfinishedCommandBuffer>,
    /// The host times of the last 8 `vkDestroyPipeline` calls of the consumer's pipelines and
    /// their libraries before the loss, oldest first, each read as the call began.
    pub pipelines_destroyed: Vec<u64>,
}

/// Who met a device's first loss ([`LossTiming::met_by`]).
///
/// No Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossMetBy {
    /// The runtime's submit thread, whose `vkQueueSubmit2` failed.
    SubmitThread,
    /// The runtime's completion thread, by the GPU's progress as the driver answers it, or by the
    /// submission it asks a device with that completes nothing
    /// ([`Metrics::loss_asks`](crate::Metrics::loss_asks)).
    CompletionThread,
    /// The consumer, which reported it ([`Device::report_loss`](crate::Device::report_loss)).
    Consumer,
}

/// "the submit thread met the loss", "the completion thread met the loss" or "the consumer reported
/// the loss".
impl fmt::Display for LossMetBy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            LossMetBy::SubmitThread => "the submit thread met the loss",
            LossMetBy::CompletionThread => "the completion thread met the loss",
            LossMetBy::Consumer => "the consumer reported the loss",
        })
    }
}

/// A command buffer in flight at a loss ([`LossTiming::unfinished`]).
///
/// No Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnfinishedCommandBuffer {
    /// Its tag ([`CommandBuffer::set_tag`](crate::CommandBuffer::set_tag)), 0 where none was given.
    pub tag: u64,
    /// The number of its queue, as [`RecentCommandBuffer::queue`] names it.
    pub queue: u64,
    /// The host time it was committed ([`host_time`](crate::host_time)).
    pub committed: u64,
    /// How far the GPU had come in it, read at the loss with no wait.
    pub progress: GpuProgress,
    /// The pipelines it holds: of each render pipeline state its encoders set, in the order first
    /// set, then of each compute pipeline state, then of each variant of a kernel its dispatches
    /// ran.
    pub pipelines: Vec<HeldPipeline>,
}

/// How far the GPU had come in a command buffer in flight at a loss
/// ([`UnfinishedCommandBuffer::progress`]), by the two timestamps every command buffer writes for its
/// GPU times: one as its first commands begin
/// ([`gpu_start_time`](crate::CommandBuffer::gpu_start_time)), one once every command of it and of
/// the queue before it has completed ([`gpu_end_time`](crate::CommandBuffer::gpu_end_time)). They
/// say which are written, as the driver tells at the loss, and no more: the GPU begins a command
/// buffer while the ones before it still run, so several can be [`Begun`](Self::Begun), and what a
/// lost device wrote last may not have reached memory.
///
/// No Metal counterpart: Metal's nearest is the status of a failed command buffer's own encoders
/// (`MTLCommandEncoderErrorState`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuProgress {
    /// Neither is written: the GPU had not begun it.
    NotBegun,
    /// The first alone: the GPU had begun it and not ended it.
    Begun,
    /// The last: the GPU had ended it, and the runtime had not yet seen it complete.
    Ended,
    /// The driver gave no timestamps: its answer to the read. A driver may refuse every call on a
    /// device it knows lost.
    Refused(vk::Result),
    /// It writes none: it has no work for the GPU, or found no timestamps free
    /// ([`Metrics::untimed_command_buffers`](crate::Metrics::untimed_command_buffers)).
    Untimed,
}

/// "not begun", "begun and not ended", "ended", "the driver gave no timestamps
/// (ERROR_DEVICE_LOST)" or "without timestamps".
impl fmt::Display for GpuProgress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuProgress::NotBegun => f.write_str("not begun"),
            GpuProgress::Begun => f.write_str("begun and not ended"),
            GpuProgress::Ended => f.write_str("ended"),
            GpuProgress::Refused(result) => {
                write!(f, "the driver gave no timestamps ({result:?})")
            }
            GpuProgress::Untimed => f.write_str("without timestamps"),
        }
    }
}

/// The pipelines of one state a command buffer in flight at a loss holds
/// ([`UnfinishedCommandBuffer::pipelines`]).
///
/// No Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldPipeline {
    /// The state, by its kind and tag: tag 0 also for the state the runtime made of the
    /// consumer's for a pass or for its draws. None for a variant of a kernel, which no state of
    /// the consumer's names.
    pub state: Option<BoundState>,
    /// The [`FunctionInfo::air_hash`](metal2vulkan::library::FunctionInfo::air_hash) of its
    /// functions, as [`SlowPipeline::functions`](crate::SlowPipeline::functions) gives them.
    pub functions: [Option<Hash256>; 3],
    /// How its kernel uses its buffers: None for a render state's.
    pub kernel: Option<HeldKernel>,
    /// The driver calls that made its pipelines, in the order they returned, the last 16 of each
    /// translated module of a kernel and of a render state. States of one content share them.
    pub creations: Vec<PipelineCreation>,
}

/// How the kernel of a compute pipeline a command buffer in flight at a loss holds uses its buffers
/// ([`HeldPipeline::kernel`]): what the translator counted as it compiled the kernel, kept with the
/// state and in the cache directory, so a dispatch does nothing for it. Its `Display` is one short
/// text, with no name and no part of the kernel's code.
///
/// No Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldKernel {
    /// The counts of its buffers, as its pipeline states them
    /// ([`ComputePipeline::buffers`](metal2vulkan::pipeline::ComputePipeline::buffers)).
    pub buffers: KernelBuffers,
    /// Whether its buffers are bound as descriptors, each with a range the device checks; else
    /// the kernel reaches each by its device address.
    pub bound: bool,
}

/// "7 buffers bound, 4 read only, 3 written, 1 loaded again after a store" ("by address" for
/// "bound"), then ", and memory by loaded pointers" where the kernel uses some.
impl fmt::Display for HeldKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let KernelBuffers {
            read_only,
            written,
            reloaded,
            loaded_pointers,
            ..
        } = self.buffers;
        write!(
            f,
            "{} buffers {}, {read_only} read only, {written} written, {reloaded} loaded again \
             after a store",
            read_only + written,
            if self.bound { "bound" } else { "by address" },
        )?;
        match loaded_pointers {
            true => f.write_str(", and memory by loaded pointers"),
            false => Ok(()),
        }
    }
}

/// One `vkCreateComputePipelines` or `vkCreateGraphicsPipelines` call that made a pipeline
/// ([`HeldPipeline::creations`]).
///
/// No Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineCreation {
    /// What the call made.
    pub part: PipelinePart,
    /// The host time the call began ([`host_time`](crate::host_time)).
    pub began: u64,
    /// The call's length, in nanoseconds.
    pub nanos: u64,
    /// The device's other such calls the driver was already running as it began, as
    /// [`SlowPipeline::in_flight`](crate::SlowPipeline::in_flight) counts them.
    pub in_flight: u32,
    /// Whether the driver took it from the pipeline cache the call named, as
    /// [`SlowPipeline::cache_hit`](crate::SlowPipeline::cache_hit) says it: false for one compiled
    /// cold.
    pub cache_hit: Option<bool>,
    /// The name of the thread that made the call; None for one without a name.
    pub thread: Option<String>,
}

/// What a driver call that made a pipeline made ([`PipelineCreation::part`]).
///
/// No Metal counterpart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelinePart {
    /// A whole pipeline, from its shaders.
    Whole,
    /// A pipeline library: the front or the back of a render pipeline
    /// (`VK_EXT_graphics_pipeline_library`).
    Library,
    /// A pipeline linked from two libraries.
    Link,
}

/// A content's functions, how its kernel uses its buffers, and the driver calls that made its
/// pipelines ([`HeldPipeline`]).
pub(crate) type Held = (
    [Option<Hash256>; 3],
    Option<HeldKernel>,
    Vec<PipelineCreation>,
);

/// "the completion thread last saw a completion 2.345 s before the loss, with 0 command buffers in
/// flight then" (or "the completion thread saw no completion before the loss"); then "; the submit
/// thread met the loss" ([`LossMetBy`]); then "; the failing call returned it after 0.000125 s in
/// the driver, while a free of the runtime's ran" (", while no free of the runtime's ran", nothing
/// for a call other than a `vkQueueSubmit2`) or "; the runtime did not time the failing call"; then
/// "; 1 frees in flight at the loss"; then "; 2 ranges freed from 1 s before the last completion
/// on, oldest first: import [0x10000, +0x10000) made 0.250 s before, freed 0.120 s before with 0
/// command buffers in flight; ..." (each range as a fault report names it, its ages counted back
/// from the loss) or "; no range freed from 1 s before the last completion on" (", from 1 s before
/// the loss on" where it saw none); then "; 1 command buffers in flight at the loss, oldest first:
/// 0x13 of queue 2, committed 1.234 s before, begun and not ended ([`GpuProgress`]), 3 pipelines,
/// last made: render 0x2a (link 1.300 s before in 0.000020 s, from the cache, beside 0 others, on
/// worker-1; ...)" (each command buffer's 4 most recently made pipelines, each with its last 4
/// calls, the latest first; "compiled" for one the cache did not answer, nothing where the driver
/// does not say) or "; no command buffer in flight at the loss"; then, where those command buffers
/// hold a kernel, "; 2 kernels in flight, of translator 0.2.0/2606: compute 0x7 [7 buffers bound, 4
/// read only, 3 written, 1 loaded again after a store], a kernel's variant [...]" (the first 32,
/// each once: [`HeldKernel`]; the translator's version, then its `SEMANTICS_VERSION`); then "; the
/// last pipelines destroyed 0.500 s, 0.200 s before" or "; no pipeline destroyed".
impl fmt::Display for LossTiming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.last_completion {
            Some(last) => write!(
                f,
                "the completion thread last saw a completion {:.3} s before the loss, with {} \
                 command buffers in flight then",
                self.at.saturating_sub(last) as f64 / 1e9,
                self.in_flight
            )?,
            None => f.write_str("the completion thread saw no completion before the loss")?,
        }
        write!(f, "; {}", self.met_by)?;
        match self.call_nanos {
            Some(nanos) => write!(
                f,
                "; the failing call returned it after {:.6} s in the driver",
                nanos as f64 / 1e9
            )?,
            None => f.write_str("; the runtime did not time the failing call")?,
        }
        match self.call_met_free {
            Some(true) => f.write_str(", while a free of the runtime's ran")?,
            Some(false) => f.write_str(", while no free of the runtime's ran")?,
            None => {}
        }
        write!(f, "; {} frees in flight at the loss", self.frees_in_flight)?;
        let from = match self.last_completion {
            Some(_) => "last completion",
            None => "loss",
        };
        let window = TRAIL as f64 / 1e9;
        if self.freed.is_empty() {
            write!(f, "; no range freed from {window} s before the {from} on")?;
        } else {
            write!(
                f,
                "; {} ranges freed from {window} s before the {from} on, oldest first: ",
                self.freed.len()
            )?;
        }
        for (n, span) in self.freed.iter().enumerate() {
            if n > 0 {
                f.write_str("; ")?;
            }
            name(f, span, self.at)?;
        }
        if self.unfinished.is_empty() {
            f.write_str("; no command buffer in flight at the loss")?;
        } else {
            write!(
                f,
                "; {} command buffers in flight at the loss, oldest first: ",
                self.unfinished.len()
            )?;
        }
        for (n, cb) in self.unfinished.iter().enumerate() {
            if n > 0 {
                f.write_str("; ")?;
            }
            cb.name(f, self.at)?;
        }
        kernels(f, &self.unfinished)?;
        if self.pipelines_destroyed.is_empty() {
            return f.write_str("; no pipeline destroyed");
        }
        f.write_str("; the last pipelines destroyed ")?;
        for (n, &at) in self.pipelines_destroyed.iter().enumerate() {
            if n > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{:.3} s", ago(self.at, at))?;
        }
        f.write_str(" before")
    }
}

/// The kernels `unfinished` holds, for [`LossTiming`]'s line: each once, by its state, its function
/// and how it uses its buffers, in the order the command buffers name them. A variant of a kernel
/// named already is that kernel again.
fn kernels(f: &mut fmt::Formatter<'_>, unfinished: &[UnfinishedCommandBuffer]) -> fmt::Result {
    let mut named: Vec<(&HeldPipeline, HeldKernel)> = Vec::new();
    for held in unfinished.iter().flat_map(|cb| &cb.pipelines) {
        let Some(kernel) = held.kernel else { continue };
        let same = |&(other, of): &(&HeldPipeline, HeldKernel)| {
            of == kernel
                && other.functions == held.functions
                && (held.state.is_none() || other.state == held.state)
        };
        if !named.iter().any(same) {
            named.push((held, kernel));
        }
    }
    if named.is_empty() {
        return Ok(());
    }
    write!(
        f,
        "; {} kernels in flight, of translator {}/{SEMANTICS_VERSION}: ",
        named.len(),
        env!("CARGO_PKG_VERSION")
    )?;
    for (n, (held, kernel)) in named.iter().take(KERNELS_NAMED).enumerate() {
        f.write_str(if n == 0 { "" } else { ", " })?;
        match held.state {
            Some(state) => write!(f, "{state}")?,
            None => f.write_str("a kernel's variant")?,
        }
        write!(f, " [{kernel}]")?;
    }
    match named.len().saturating_sub(KERNELS_NAMED) {
        0 => Ok(()),
        more => write!(f, ", and {more} more"),
    }
}

/// The seconds from `then` to `at`, 0 where it is not before it.
fn ago(at: u64, then: u64) -> f64 {
    at.saturating_sub(then) as f64 / 1e9
}

impl UnfinishedCommandBuffer {
    /// Its part of [`LossTiming`]'s line, its ages counted back from `at`.
    fn name(&self, f: &mut fmt::Formatter<'_>, at: u64) -> fmt::Result {
        write!(
            f,
            "{:#x} of queue {}, committed {:.3} s before, {}, {} pipelines",
            self.tag,
            self.queue,
            ago(at, self.committed),
            self.progress,
            self.pipelines.len()
        )?;
        let mut newest: Vec<_> = (self.pipelines.iter())
            .filter_map(|held| Some((held.creations.iter().map(|made| made.began).max()?, held)))
            .collect();
        newest.sort_by_key(|&(began, _)| std::cmp::Reverse(began));
        for (n, (_, held)) in newest.into_iter().take(NAMED).enumerate() {
            f.write_str(if n == 0 { ", last made: " } else { ", " })?;
            match held.state {
                Some(state) => write!(f, "{state} (")?,
                None => f.write_str("a kernel's variant (")?,
            }
            for (n, made) in held.creations.iter().rev().take(NAMED).enumerate() {
                if n > 0 {
                    f.write_str("; ")?;
                }
                made.name(f, at)?;
            }
            f.write_str(")")?;
        }
        Ok(())
    }
}

impl PipelineCreation {
    /// Its part of [`LossTiming`]'s line, its age counted back from `at`.
    fn name(&self, f: &mut fmt::Formatter<'_>, at: u64) -> fmt::Result {
        let part = match self.part {
            PipelinePart::Whole => "whole",
            PipelinePart::Library => "library",
            PipelinePart::Link => "link",
        };
        let from = match self.cache_hit {
            Some(true) => ", from the cache",
            Some(false) => ", compiled",
            None => "",
        };
        write!(
            f,
            "{part} {:.3} s before in {:.6} s{from}, beside {} others, on {}",
            ago(at, self.began),
            self.nanos as f64 / 1e9,
            self.in_flight,
            self.thread.as_deref().unwrap_or("a thread without a name")
        )
    }
}

/// A failing call as the runtime timed it, which a lost device's timing names
/// ([`LossTiming::call_nanos`], [`LossTiming::call_met_free`]).
#[derive(Clone, Copy)]
pub(crate) struct Timed {
    /// Its time inside the driver.
    pub(crate) nanos: u64,
    /// For a `vkQueueSubmit2`, whether a free of the runtime's ran beside it.
    pub(crate) met_free: Option<bool>,
}

/// A pipeline state a command buffer's encoder set ([`RecentCommandBuffer`]), by its tag
/// ([`ComputePipelineState::set_tag`](crate::ComputePipelineState::set_tag),
/// [`RenderPipelineState::set_tag`](crate::RenderPipelineState::set_tag)), 0 where none was
/// given.
///
/// No Metal counterpart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundState {
    /// A compute pipeline state (`setComputePipelineState:`).
    Compute(u64),
    /// A render pipeline state, a mesh one among them (`setRenderPipelineState:`).
    Render(u64),
}

impl fmt::Display for BoundState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoundState::Compute(tag) => write!(f, "compute {tag:#x}"),
            BoundState::Render(tag) => write!(f, "render {tag:#x}"),
        }
    }
}

/// How it retired: "completed", "ended" with its error by its `Debug`, or "not retired".
impl fmt::Display for RecentCommandBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ago = self.at.saturating_sub(self.committed) as f64 / 1e9;
        write!(
            f,
            "command buffer {:#x} of queue {}, committed {ago:.3} s before, ",
            self.tag, self.queue
        )?;
        match (self.retired, self.error) {
            (false, _) => f.write_str("not retired")?,
            (true, None) => f.write_str("completed")?,
            (true, Some(error)) => write!(f, "ended {error:?}")?,
        }
        write!(f, "; {} pipeline states set", self.binds)?;
        for (name, states) in [("first", &self.first), ("last", &self.last)] {
            for (n, state) in states.iter().enumerate() {
                match n {
                    0 => write!(f, "; {name} {state}")?,
                    _ => write!(f, ", {state}")?,
                }
            }
        }
        Ok(())
    }
}

/// The pipeline states a command buffer's encoders set, kept in the command buffer itself (not
/// in what its encoders move as they open and close, whose every move would copy it): how many,
/// the first [`BINDS_KEPT`], and the last [`BINDS_KEPT`] after them, each by its tag and whether it
/// is a render state. Written only by the encoder that holds the command buffer's recording, one
/// at a time, and read at its commit, after its last encoder ended: plain loads and stores, with
/// no lock and no allocation.
#[derive(Default)]
pub(crate) struct Binds {
    /// How many were set, shifted left by `2 * BINDS_KEPT`; below it, bit `i` set: `first[i]` is
    /// a render state, and bit `BINDS_KEPT + i`: `last[i]` is.
    head: AtomicU64,
    first: [AtomicU64; BINDS_KEPT],
    /// The states set past the first [`BINDS_KEPT`], the `n`-th of them at `n % BINDS_KEPT`.
    last: [AtomicU64; BINDS_KEPT],
}

/// The bits of [`Binds::head`] below its count.
const KINDS: u32 = 2 * BINDS_KEPT as u32;

impl Binds {
    /// An encoder set the state tagged `tag`, a render one where `render`.
    pub(crate) fn set(&self, tag: u64, render: bool) {
        let head = self.head.load(Relaxed);
        let (count, kept) = (head >> KINDS, BINDS_KEPT as u64);
        let (word, bit) = match count < kept {
            true => (&self.first[count as usize], count),
            false => {
                let at = (count - kept) % kept;
                (&self.last[at as usize], kept + at)
            }
        };
        word.store(tag, Relaxed);
        let kinds = (head & !(1 << bit)) | (u64::from(render) << bit);
        self.head.store(
            (kinds & ((1 << KINDS) - 1)) | ((count + 1) << KINDS),
            Relaxed,
        );
    }
}

/// A queue's last [`RECENT`] command buffers committed, each as its commit wrote it into a slot,
/// the `n`-th commit into slot `n % RECENT`, with its retirement and its error marked there in one
/// word ([`Slot::retired`]). Commits write under
/// the device's work lock, and a lost device's fault report reads under it ([`recent`]), so no
/// slot it reads is half written; a retirement marks its slot from the completion thread.
#[derive(Default)]
pub(crate) struct Recent {
    /// The commits written so far.
    written: AtomicU64,
    slots: [Slot; RECENT],
}

/// One command buffer's record in a queue's [`Recent`]: [`Binds`] and the rest it was committed
/// with, as words.
#[derive(Default)]
struct Slot {
    /// Its mark: its commit's place among the queue's commits written, from 1; 0 while empty.
    mark: AtomicU64,
    tag: AtomicU64,
    committed: AtomicU64,
    count: AtomicU64,
    render: AtomicU64,
    first: [AtomicU64; BINDS_KEPT],
    last: [AtomicU64; BINDS_KEPT],
    /// The mark of the last command buffer of this slot that retired, shifted left by
    /// [`ERROR_BITS`], with the code of the error it ended with below ([`code`]): this one's,
    /// once it has. A queue's command buffers retire in its order, so an earlier one's never comes
    /// after.
    retired: AtomicU64,
}

/// The bits of [`Slot::retired`] below its mark: a retirement's error's [`code`].
const ERROR_BITS: u32 = 3;

/// A retirement's error as [`Slot::retired`] keeps it below the mark: 0 where it completed. Every
/// error has its own code, so a new [`CommandBufferError`] has none until it is given one here
/// and in [`error`].
fn code(error: Option<CommandBufferError>) -> u64 {
    match error {
        None => 0,
        Some(CommandBufferError::DeviceLost { in_flight: false }) => 1,
        Some(CommandBufferError::DeviceLost { in_flight: true }) => 2,
        Some(CommandBufferError::NotRun) => 3,
        Some(CommandBufferError::InvalidResource) => 4,
        Some(CommandBufferError::OutOfMemory) => 5,
    }
}

/// The error of a retirement's [`code`]: None for 0, which is a completion, and for the codes
/// [`code`] gives none.
fn error(code: u64) -> Option<CommandBufferError> {
    match code {
        1 => Some(CommandBufferError::DeviceLost { in_flight: false }),
        2 => Some(CommandBufferError::DeviceLost { in_flight: true }),
        3 => Some(CommandBufferError::NotRun),
        4 => Some(CommandBufferError::InvalidResource),
        5 => Some(CommandBufferError::OutOfMemory),
        _ => None,
    }
}

impl Recent {
    /// Under the device's work lock: a command buffer tagged `tag` that set `binds` committed at
    /// host time `at`. Answers its mark, for its retirement ([`retired`](Self::retired)).
    pub(crate) fn committed(&self, tag: u64, at: u64, binds: &Binds) -> u64 {
        let mark = self.written.load(Relaxed) + 1;
        self.written.store(mark, Relaxed);
        let slot = &self.slots[(mark % RECENT as u64) as usize];
        slot.mark.store(mark, Relaxed);
        slot.tag.store(tag, Relaxed);
        slot.committed.store(at, Relaxed);
        let head = binds.head.load(Relaxed);
        slot.count.store(head >> KINDS, Relaxed);
        slot.render.store(head & ((1 << KINDS) - 1), Relaxed);
        for (word, from) in
            (slot.first.iter().zip(&binds.first)).chain(slot.last.iter().zip(&binds.last))
        {
            word.store(from.load(Relaxed), Relaxed);
        }
        mark
    }

    /// The command buffer of `mark` retired, with the `error` it ended with, None where it
    /// completed; 0, the mark of one never written, marks nothing.
    pub(crate) fn retired(&self, mark: u64, error: Option<CommandBufferError>) {
        if mark != 0 {
            let word = (mark << ERROR_BITS) | code(error);
            (self.slots[(mark % RECENT as u64) as usize].retired).store(word, Relaxed);
        }
    }

    /// Under the device's work lock: its command buffers, of queue `queue`, as at host time `at`,
    /// each with its mark.
    pub(crate) fn read(&self, queue: u64, at: u64, into: &mut Vec<(u64, RecentCommandBuffer)>) {
        for slot in &self.slots {
            let mark = slot.mark.load(Relaxed);
            if mark == 0 {
                continue;
            }
            let binds = slot.count.load(Relaxed);
            let render = slot.render.load(Relaxed);
            let state = |words: &[AtomicU64; BINDS_KEPT], bit: usize, n: usize| {
                let tag = words[n].load(Relaxed);
                match (render >> (bit + n)) & 1 {
                    1 => BoundState::Render(tag),
                    _ => BoundState::Compute(tag),
                }
            };
            let kept = BINDS_KEPT as u64;
            let first = (0..binds.min(kept) as usize)
                .map(|n| state(&slot.first, 0, n))
                .collect();
            // The states past the first, oldest first: the `n`-th of them in `last[n % kept]`.
            let past = binds.saturating_sub(kept);
            let last = (past.saturating_sub(kept)..past)
                .map(|n| state(&slot.last, BINDS_KEPT, (n % kept) as usize))
                .collect();
            let word = slot.retired.load(Relaxed);
            let retired = word >> ERROR_BITS == mark;
            let cb = RecentCommandBuffer {
                queue,
                tag: slot.tag.load(Relaxed),
                committed: slot.committed.load(Relaxed),
                retired,
                error: error(word & ((1 << ERROR_BITS) - 1)).filter(|_| retired),
                binds,
                first,
                last,
                at,
            };
            into.push((mark, cb));
        }
    }
}

/// Each live queue's last [`RECENT`] command buffers committed, in commit order, read under the
/// device's work lock: what a lost device's fault report names ([`DeviceFault::recent`]) and
/// [`Device::recent_command_buffers`](crate::Device::recent_command_buffers) answers.
pub(crate) fn recent(core: &Core) -> Vec<RecentCommandBuffer> {
    let work = core.work.lock();
    let at = crate::host_time();
    let mut recent = Vec::new();
    for queue in work.queues() {
        queue.recent.read(queue.number, at, &mut recent);
    }
    drop(work);
    // A queue's own by their marks where two commits read one host time.
    recent.sort_by_key(|(mark, cb)| (cb.committed, cb.queue, *mark));
    recent.into_iter().map(|(_, cb)| cb).collect()
}

/// Where one of the driver's addresses lies among the runtime's own ranges a shader reaches by
/// device address: the pool's allocations, the parameter ring's blocks, imports, exports,
/// imports over several dma-bufs and indirect command buffers' preprocess
/// regions, live, or among the last 1,024 freed. Its `Display` is one line. Images, which Vulkan
/// gives no device address, and the zero source and staging memory, which only copies reach, are
/// not among them.
///
/// No Metal counterpart: Metal reports no fault address.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultPlace {
    /// The address, as reported.
    pub address: u64,
    /// Its precision, at least 1: the bytes placed are the address rounded down to a multiple of
    /// it, this many.
    pub precision: u64,
    /// The host time of the read ([`host_time`](crate::host_time)).
    pub at: u64,
    /// The ranges that meet those bytes: the live ones by address, then the freed ones, newest
    /// first.
    pub holders: Vec<FaultRange>,
    /// The nearest range, live or freed, wholly below those bytes.
    pub below: Option<FaultRange>,
    /// The nearest range, live or freed, wholly above them.
    pub above: Option<FaultRange>,
}

/// One of the runtime's own ranges with a device address ([`FaultPlace`]).
///
/// No Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultRange {
    /// What it is.
    pub kind: RangeKind,
    /// The device address of its first byte.
    pub address: u64,
    /// Its bytes.
    pub len: u64,
    /// The host time it was made ([`host_time`](crate::host_time)).
    pub made: u64,
    /// Its free, where it was freed.
    pub freed: Option<RangeFreed>,
}

/// A [`FaultRange`]'s free.
///
/// No Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeFreed {
    /// The host time of the free ([`host_time`](crate::host_time)).
    pub at: u64,
    /// The command buffers committed and not retired at the free.
    pub in_flight: u64,
    /// For an allocation of the pool, the place in the device's commit order, from 1, of the last
    /// command buffer its free waited for: the last that may reach a resource past what it was
    /// given, of those committed when the allocation went idle. None where there was none yet, and
    /// for every other kind.
    pub waited_for: Option<u64>,
}

/// What a [`FaultRange`] is.
///
/// No Metal counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeKind {
    /// An allocation of the pool, of its class ([`AllocationInfo`](crate::AllocationInfo)).
    Allocation(AllocationId, MemoryClass),
    /// An imported block's allocation of its own.
    Import,
    /// An exported block's allocation of its own, by the block's number
    /// ([`BlockInfo::id`](crate::BlockInfo::id)).
    Export(BlockId),
    /// An import over several dma-bufs: its sparse buffer, on Unix.
    Sparse,
    /// A block of the parameter ring.
    RingBlock,
    /// The table of the texture buffers' swizzles.
    TexelSwizzles,
    /// The table of the levels of the textures functions reach through handles.
    HandleLevels,
    /// The table of the 64-bit views of the textures functions update through handles.
    HandleWords,
    /// A region of an indirect command buffer's execution's preprocess memory.
    Preprocess,
}

impl fmt::Display for RangeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RangeKind::Allocation(id, class) => write!(f, "{class:?} pool allocation {}", id.get()),
            RangeKind::Import => f.write_str("import"),
            RangeKind::Export(block) => write!(f, "export block {}", block.get()),
            RangeKind::Sparse => f.write_str("import over dma-bufs"),
            RangeKind::RingBlock => f.write_str("parameter ring block"),
            RangeKind::TexelSwizzles => f.write_str("texture buffer swizzle table"),
            RangeKind::HandleLevels => f.write_str("texture level table"),
            RangeKind::HandleWords => f.write_str("texture 64-bit view table"),
            RangeKind::Preprocess => f.write_str("preprocess region"),
        }
    }
}

impl FaultPlace {
    /// The bytes placed: `low..high`.
    fn bytes(&self) -> (u64, u64) {
        let low = self.address - self.address % self.precision;
        (low, low.saturating_add(self.precision))
    }

    /// `span`, its ages counted back from the read.
    fn name(&self, f: &mut fmt::Formatter<'_>, span: &FaultRange) -> fmt::Result {
        name(f, span, self.at)
    }
}

/// `span`, its ages counted back from the host time `from`: "import [0x10000, +0x10000) made
/// 0.250 s before, freed 0.120 s before with 0 command buffers in flight", with ", after
/// progress 7" where its free waited for a submission, or ", live".
fn name(f: &mut fmt::Formatter<'_>, span: &FaultRange, from: u64) -> fmt::Result {
    let ago = |at: u64| from.saturating_sub(at) as f64 / 1e9;
    write!(
        f,
        "{} [{:#x}, +{:#x}) made {:.3} s before",
        span.kind,
        span.address,
        span.len,
        ago(span.made)
    )?;
    let Some(freed) = span.freed else {
        return f.write_str(", live");
    };
    write!(
        f,
        ", freed {:.3} s before with {} command buffers in flight",
        ago(freed.at),
        freed.in_flight
    )?;
    match freed.waited_for {
        Some(place) => write!(f, ", after command buffer {place} retired"),
        None => Ok(()),
    }
}

impl fmt::Display for FaultPlace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (low, high) = self.bytes();
        write!(f, "{:#x}", self.address)?;
        if self.holders.is_empty() {
            f.write_str(": in none of the runtime's ranges")?;
        }
        for (n, span) in self.holders.iter().enumerate() {
            f.write_str(if n == 0 { ": in " } else { "; in " })?;
            self.name(f, span)?;
        }
        if let Some(span) = &self.below {
            f.write_str("; nearest below: ")?;
            self.name(f, span)?;
            let end = span.address + span.len;
            write!(f, ", its end {:#x} bytes below", low - end)?;
        }
        if let Some(span) = &self.above {
            f.write_str("; nearest above: ")?;
            self.name(f, span)?;
            write!(f, ", {:#x} bytes above", span.address - high)?;
        }
        Ok(())
    }
}

/// The device's own ranges a shader reaches by device address, by the `VkBuffer` that spans each,
/// and the last [`FREED`] freed, oldest first: noted as each is made and freed, and read at a loss
/// ([`report`]) and for the buffer that indices a command's record names lie in
/// ([`Pool::reached`](crate::memory::Pool::reached)).
#[derive(Default)]
pub(crate) struct Spans(Mutex<Book>);

#[derive(Default)]
struct Book {
    live: HashMap<vk::Buffer, FaultRange>,
    freed: VecDeque<FaultRange>,
}

impl Spans {
    /// The buffer, its address and its length of each imported and exported block not freed yet.
    pub(crate) fn own(&self) -> Vec<(vk::Buffer, u64, u64)> {
        let book = lock(&self.0);
        let own = |kind| {
            matches!(
                kind,
                RangeKind::Import | RangeKind::Export(_) | RangeKind::Sparse
            )
        };
        (book.live.iter())
            .filter(|(_, span)| own(span.kind))
            .map(|(&buffer, span)| (buffer, span.address, span.len))
            .collect()
    }

    /// `buffer`'s range, `len` bytes at `address`, was made. A block of no buffer (an opaque
    /// handle's surface allocation, which holds only the surface's plane images) has no device
    /// address, and is not noted.
    pub(crate) fn made(&self, buffer: vk::Buffer, address: u64, len: u64, kind: RangeKind) {
        if buffer == vk::Buffer::null() {
            return;
        }
        let made = crate::host_time();
        let span = FaultRange {
            kind,
            address,
            len,
            made,
            freed: None,
        };
        lock(&self.0).live.insert(buffer, span);
    }

    /// `buffer`'s range is freed now, with `in_flight` command buffers committed and not retired,
    /// after the command buffer committed at place `waited_for`. A buffer not noted is skipped.
    pub(crate) fn freed(&self, buffer: vk::Buffer, in_flight: u64, waited_for: Option<u64>) {
        let at = crate::host_time();
        let mut book = lock(&self.0);
        let Some(mut span) = book.live.remove(&buffer) else {
            return;
        };
        span.freed = Some(RangeFreed {
            at,
            in_flight,
            waited_for,
        });
        if book.freed.len() == FREED {
            book.freed.pop_front();
        }
        book.freed.push_back(span);
    }

    /// `address` placed, at the host time `at`.
    pub(crate) fn place(&self, address: &FaultAddress, at: u64) -> FaultPlace {
        let mut place = FaultPlace {
            address: address.address,
            precision: address.precision.max(1),
            at,
            holders: Vec::new(),
            below: None,
            above: None,
        };
        let (low, high) = place.bytes();
        let book = lock(&self.0);
        let all = || book.live.values().chain(book.freed.iter().rev());
        let meets = |span: &&FaultRange| span.address < high && low < span.address + span.len;
        let mut live: Vec<FaultRange> = book.live.values().filter(meets).copied().collect();
        live.sort_unstable_by_key(|span| span.address);
        place.holders = (live.into_iter())
            .chain(book.freed.iter().rev().filter(meets).copied())
            .collect();
        place.below = (all().filter(|span| span.address + span.len <= low))
            .min_by_key(|span| low - (span.address + span.len))
            .copied();
        place.above = (all().filter(|span| span.address >= high))
            .min_by_key(|span| span.address - high)
            .copied();
        place
    }

    /// The freed ranges kept whose free came at host time `since` or later, oldest first: read
    /// once, at a loss ([`LossTiming::freed`]).
    pub(crate) fn freed_since(&self, since: u64) -> Vec<FaultRange> {
        let book = lock(&self.0);
        (book.freed.iter())
            .filter(|span| span.freed.is_some_and(|freed| freed.at >= since))
            .copied()
            .collect()
    }

    /// For the device tests: the ranges not freed, the first made first.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn live(&self) -> Vec<FaultRange> {
        let mut live: Vec<FaultRange> = lock(&self.0).live.values().copied().collect();
        live.sort_by_key(|span| span.made);
        live
    }

    /// For the tests: the freed ranges kept, oldest first.
    #[cfg(test)]
    pub(crate) fn freed_kept(&self) -> Vec<FaultRange> {
        lock(&self.0).freed.iter().copied().collect()
    }
}

/// One address the driver reported (`VkDeviceFaultAddressInfoEXT`).
///
/// No Metal counterpart: Metal reports no fault address.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct FaultAddress {
    /// `addressType`.
    pub kind: vk::DeviceFaultAddressTypeEXT,
    /// `reportedAddress`, a GPU virtual address.
    pub address: u64,
    /// `addressPrecision`, a power of two: the address lies in the `precision` bytes from
    /// `address` rounded down to a multiple of it.
    pub precision: u64,
}

/// The kind by its Vulkan name, then the address and the precision in hex: ash's
/// `DeviceFaultAddressTypeEXT` has no `Debug` of its own without ash's `debug` feature.
impl fmt::Debug for FaultAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const KINDS: [&str; 7] = [
            "NONE",
            "READ_INVALID",
            "WRITE_INVALID",
            "EXECUTE_INVALID",
            "INSTRUCTION_POINTER_UNKNOWN",
            "INSTRUCTION_POINTER_INVALID",
            "INSTRUCTION_POINTER_FAULT",
        ];
        let raw = self.kind.as_raw();
        match usize::try_from(raw).ok().and_then(|at| KINDS.get(at)) {
            Some(name) => f.write_str(name)?,
            None => write!(f, "kind {raw}")?,
        }
        write!(f, " {:#x} precision {:#x}", self.address, self.precision)
    }
}

/// `loss`, a loss the runtime met itself, with its [`fault`](DeviceLoss::fault) set: the
/// device's report where `loss` is the device's first and its result is `ERROR_DEVICE_LOST`, None
/// otherwise. Only then is the device lost, as `vkGetDeviceFaultInfoEXT` requires
/// (`VUID-vkGetDeviceFaultInfoEXT-device-07336`), so a loss the consumer reports
/// ([`Device::report_loss`](crate::Device::report_loss)), which may name a device that is not
/// lost, comes here only once it is the device's first already, and reads nothing.
pub(crate) fn report(core: &Core, mut loss: DeviceLoss) -> DeviceLoss {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    (core.pool).meet(|at| matches!(at, crate::memory::GateAt::LossReport));
    let first = !core.work.lock().lost();
    // For the device tests: a live device's stand-in for a lost one has no report to read.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let first = first
        && ![&core.stands.lost_answers, &core.stands.lose_asks]
            .iter()
            .any(|stand| stand.load(std::sync::atomic::Ordering::SeqCst));
    loss.fault = (first && loss.result == vk::Result::ERROR_DEVICE_LOST)
        .then(|| read(core))
        .flatten()
        .map(Box::new);
    loss
}

/// The lost device's report: its counts, then its records. None where device creation did not
/// enable the extension or a read failed.
fn read(core: &Core) -> Option<DeviceFault> {
    let get = core.fault.as_ref()?.fp().get_device_fault_info_ext;
    let device = core.device.handle();
    let mut counts = vk::DeviceFaultCountsEXT::default();
    // SAFETY: the device is lost (`report`), and `counts` lives through the call.
    unsafe { get(device, &mut counts, std::ptr::null_mut()) }
        .result()
        .ok()?;
    let mut addresses =
        vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
    let mut vendor =
        vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
    counts.vendor_binary_size = 0;
    let mut info = vk::DeviceFaultInfoEXT {
        p_address_infos: addresses.as_mut_ptr(),
        p_vendor_infos: vendor.as_mut_ptr(),
        ..Default::default()
    };
    // SAFETY: as above; the arrays hold the counts the first call answered, and no vendor binary
    // is asked for.
    match unsafe { get(device, &mut counts, &mut info) } {
        vk::Result::SUCCESS | vk::Result::INCOMPLETE => {}
        _ => return None,
    }
    addresses.truncate(counts.address_info_count as usize);
    vendor.truncate(counts.vendor_info_count as usize);
    let text = |chars: &[std::ffi::c_char]| {
        let bytes: Vec<u8> = (chars.iter().map(|&c| c as u8))
            .take_while(|&b| b != 0)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let (accesses, instructions) = split(&addresses);
    let at = crate::host_time();
    let places = (accesses.iter().chain(&instructions))
        .map(|address| core.spans.place(address, at))
        .collect();
    let recent = recent(core);
    Some(DeviceFault {
        description: text(&info.description),
        accesses,
        instructions,
        vendor: (vendor.iter())
            .map(|v| {
                (
                    text(&v.description),
                    v.vendor_fault_code,
                    v.vendor_fault_data,
                )
            })
            .collect(),
        places,
        recent,
    })
}

/// The driver's addresses, as reported, apart: the accesses, then the instruction pointers.
pub(crate) fn split(
    addresses: &[vk::DeviceFaultAddressInfoEXT],
) -> (Vec<FaultAddress>, Vec<FaultAddress>) {
    let all = addresses.iter().map(|info| FaultAddress {
        kind: info.address_type,
        address: info.reported_address,
        precision: info.address_precision,
    });
    all.partition(|at| {
        !matches!(
            at.kind,
            vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_UNKNOWN
                | vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_INVALID
                | vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_FAULT
        )
    })
}

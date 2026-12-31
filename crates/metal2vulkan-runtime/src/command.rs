//! Command buffers: recorded at once into segments that event waits and signals split, and their
//! states from creation to retirement.

use crate::agreed::Late;
use crate::alias::{Aliased, Marks, Placement, Touch, Use};
use crate::beside::Beside;
use crate::blit::CopyRun;
use crate::bound::{Likeness, Size};
use crate::buffer::{Buffer, BufferInner, BufferObject};
use crate::capture::{self, ByAddress};
use crate::coherence::{self, Ranges};
use crate::command_states::Uncommitted;
use crate::complete::{self, Completion};
use crate::counters::{home_moves, Counters, Metric, Stage, Tally};
use crate::declared::{Apart, Declared};
use crate::deferred::{self, Deferred};
use crate::device::{lock, Core, Device};
use crate::dynamic::Dynamic;
use crate::either::Either;
use crate::error::{Error, Refusal, TiledSourceCause};
use crate::event::{Event, EventInner};
use crate::fault::{Binds, DeviceFault};
use crate::fence::Fences;
use crate::handed::{Handed, Noted};
use crate::hazard::{Access, Hazards, Marked};
use crate::indirect::{IndirectCommandBuffer, IndirectCommandType};
use crate::joined::{OpenPass, Uses};
use crate::kept::{empty, Before, ByKind, Handle, Lent, Uncounted, KEPT_BOUND};
use crate::later::Later;
use crate::loops::Loops;
use crate::memory::{Block, BlockId};
use crate::over::{self, Outside, Overs, Reached, Span, Through};
use crate::pipeline::{Compiled, ComputePipelineState, Listed, PUSH_STAGES};
use crate::queue::QueueInner;
use crate::record::{self, Reach, Recorder};
use crate::render::RenderPipelineState;
use crate::render_encoder::{Chosen, InlineBarriers};
use crate::ring::{Placed, Reserved, Writes};
use crate::sampler::SamplerState;
use crate::texture::{Attachment, Image, Texture, TextureInner, TextureObject};
use crate::times::{self, Pair, Times};
use crate::unordered::Unordered;
use crate::unsubmitted::{Since, UnsubmittedCause};
use crate::visibility::{Queries, Query};
use ash::vk;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

/// `MTLCommandBuffer`.
///
/// Each call records at once; there is no replay log. Event waits and signals split it into
/// segments, one `VkCommandBuffer` each where it records commands, submitted with the semaphore
/// operations between them. The submit thread holds a segment whose waits are not yet met, and its
/// queue's later command buffers behind it, while the segments before it run: an event the held
/// part waits for can be signalled by the part before it. Each segment's commands end with one
/// barrier that makes their writes visible to every later command and to the host.
///
/// Its GPU times come from two timestamps, written where its first commands begin and as the last
/// command of its last segment, after the copies back of the images its commands wrote and its end
/// barrier, so they span all the GPU work done for it; read once it completes. Their pair of
/// queries comes from the device's timestamp pools at its first record and goes back as they are
/// read, or as it drops. A command buffer with no commands, or whose last segment has none,
/// records a `VkCommandBuffer` for them.
/// Where every pair is taken and the device makes no new pool, or where it was made so
/// ([`CommandQueue::untimed_command_buffer`](crate::CommandQueue::untimed_command_buffer)), it runs
/// untimed, its GPU times 0
/// ([`Metrics::untimed_command_buffers`](crate::Metrics::untimed_command_buffers)).
///
/// A cheap handle: clones share one command buffer. It holds the device until it is committed and
/// nothing of it after, so a command buffer held forever on an event does not keep the device
/// alive: teardown ends it with [`CommandBufferError::NotRun`].
#[derive(Clone)]
pub struct CommandBuffer {
    inner: Arc<CbInner>,
}

/// `MTLCommandBufferStatus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandBufferStatus {
    /// `MTLCommandBufferStatusNotEnqueued`.
    NotEnqueued,
    /// `MTLCommandBufferStatusEnqueued`.
    Enqueued,
    /// `MTLCommandBufferStatusCommitted`: also while the submit thread holds a later segment.
    Committed,
    /// `MTLCommandBufferStatusScheduled`: the last segment is in a submission: passed to
    /// `vkQueueSubmit2`, or held, in a group or not yet staged, every wait of its met, while its
    /// queue has no room on the device's `VkQueue`, which goes with no other call. GPU room is no
    /// dependency of Metal's. A command buffer that presents a drawable
    /// ([`CommandBuffer::present_drawable`]) is never held: it is scheduled once its submission
    /// has passed `vkQueueSubmit2`. One that waits for an event's value, an [`Event`]'s or a
    /// [`SharedEvent`](crate::SharedEvent)'s, is scheduled so too, while its commands wait on the
    /// GPU for the signaller's: MTLCommandBuffer.h describes the status as "All dependencies have been resolved
    /// and the command buffer has been scheduled for execution", and `encodeWaitForEvent:value:`
    /// as a command that "pauses execution of this command buffer until the specified event
    /// reaches a given value", so execution pauses after scheduling. What differs: the M3 Max
    /// holds a command buffer that waits for a shared event's value not yet reached at
    /// `Committed`, with no scheduled handler run, and its queue's next one with it; it does not
    /// for an `MTLEvent`. Documented Metal states no such hold, and rt keeps none but one: a wait
    /// for a signal its queue holds for room is met once that signal is staged, so the waiter
    /// reads `Committed` for as long as the signaller's queue takes to reach it, as the M3 Max
    /// holds one until the value is reached.
    Scheduled,
    /// `MTLCommandBufferStatusCompleted`.
    Completed,
    /// `MTLCommandBufferStatusError`, with [`CommandBuffer::error`].
    Error,
}

/// No Metal counterpart: an execution of an indirect command buffer's commands that was refused as it
/// was recorded, behind its call, which had answered `Ok`
/// ([`CommandBuffer::take_refused_executions`]).
#[derive(Debug)]
#[non_exhaustive]
pub struct RefusedExecution {
    /// The `commandTypes` of its indirect command buffer
    /// ([`IndirectCommandBufferDescriptor::command_types`](crate::IndirectCommandBufferDescriptor::command_types)):
    /// of draws, of mesh draws or of dispatches alone, as one buffer holds one of the three.
    pub command_types: IndirectCommandType,
    /// Why, as the call would have answered it.
    pub error: Error,
}

/// `MTLCommandBufferError`, the part this runtime reports.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandBufferError {
    /// The `VkDevice` was lost, or a submission failed other than for want of memory
    /// ([`OutOfMemory`](Self::OutOfMemory)), which the runtime takes as a loss. With one device, a
    /// fault anywhere ends every queue's work. `in_flight`: some of the command
    /// buffer had passed `vkQueueSubmit2` (Metal's hang or victim); false for one held or not yet
    /// submitted, and for every commit after the loss. [`Device::loss`] names the Vulkan call and
    /// result that lost it.
    DeviceLost {
        /// Whether part of the command buffer had been submitted.
        in_flight: bool,
    },
    /// Ended without its held part running: by [`CommandQueue::abandon`](crate::CommandQueue::abandon),
    /// by [`Device::quiesce`], or at teardown. Segments before the held one may have run.
    NotRun,
    /// `MTLCommandBufferErrorInvalidResource`: a command used a texture of `Memoryless` storage
    /// as plain Metal fails the command buffer for (probes `memoryless_uses.m`,
    /// `memoryless_more.m` and `memoryless_bind.m` in the conformance crate, an Apple M3 Max,
    /// macOS 27.0.1, and the header of `memoryless_late_store_action.m`): a blit that reads or
    /// writes one, mipmaps of one of more than one level, a draw or a dispatch whose function
    /// uses a texture slot that holds one, or an encoder's `use_resource` of one, each of which
    /// answers `Ok` and records nothing; and a render pass that resolves into one, which runs.
    /// The rest of the command buffer runs, where Metal documents nothing of what a failed
    /// command buffer ran.
    InvalidResource,
    /// `MTLCommandBufferErrorOutOfMemory`: the `vkQueueSubmit2` of a part of its submission
    /// answered out of host or device memory twice, the second time after a wait for the work
    /// submitted before it and a free of the pool's idle allocations
    /// ([`Metrics::submit_retries`](crate::Metrics::submit_retries)). Vulkan leaves every resource
    /// and synchronization primitive such a call names as it was, and the device lives
    /// ([`Device::loss`] stays `None`). The command buffer, and every other command buffer of the
    /// guest's in that part or a later part of the same submission, never runs: none of its
    /// commands, its timestamps (its GPU times stay 0) or its signals. An event signal it holds
    /// is withdrawn, so the event keeps its value and a waiter waits for a later signal; a
    /// drawable it presents stays acquired, as for [`NotRun`](Self::NotRun)
    /// ([`CommandBuffer::present_drawable`]). Any binary acquire semaphore wait
    /// ([`CommandBuffer::acquire_drawable`]) stays on the withdrawn submission so the retry
    /// unsignals it ([`CommandBuffer::binary_wait_submitted`] answers `true` for that semaphore
    /// once the retry's `vkQueueSubmit2` succeeds). Segments of it in an earlier part, or an
    /// earlier submission, ran. What the runtime submits for the command buffers runs all the same, in
    /// order: their uploads, the Managed copy-ins they take, the moves of heap textures from
    /// undefined that their commands owe, and the progress each later command buffer retires
    /// behind ([`Metrics::command_buffers_out_of_memory`](crate::Metrics::command_buffers_out_of_memory)).
    /// A texture or buffer the command buffer was to write keeps the bytes it held, but for a
    /// heap texture whose move from undefined it owed, whose bytes are undefined. Where that
    /// call of the runtime's work fails, or recording the moves it makes in the command
    /// buffers' stead fails (twice for want of memory, or once otherwise), the device is lost and
    /// they end [`DeviceLost`](Self::DeviceLost) instead.
    OutOfMemory,
}

/// The cause of a device's first loss ([`Device::loss`]): the Vulkan call that failed and what it
/// returned.
///
/// Metal's counterpart is the code and description of `MTLCommandBuffer.error`, whose
/// `MTLCommandBufferError` codes name a cause, such as `OutOfMemory`, `PageFault` or `Timeout`.
/// The runtime reports every loss as [`CommandBufferError::DeviceLost`]; this names the call and
/// result behind it. `call` is `vkQueueSubmit2` for a failed submission, `vkEndCommandBuffer`,
/// `vkCreateCommandPool`, `vkAllocateCommandBuffers` or `vkBeginCommandBuffer` for a command buffer
/// of the runtime's own that a submission could not record, and `vkGetSemaphoreCounterValue` or
/// `vkWaitSemaphores` for the completion thread's read of the GPU's progress. Each takes any
/// failed result as a loss, an out-of-memory one included, but two. A `vkQueueSubmit2` that
/// answers out of memory is retried and then ends the guest's command buffers
/// [`CommandBufferError::OutOfMemory`] with the device alive: it is a loss only where the call of
/// the runtime's own work that follows fails too. A recording of the runtime's own that answers
/// out of memory (an upload begun for copies, a hand-over of memory another API shares, the moves
/// of heap textures from undefined that a withdrawn command buffer made) is made again once from a
/// new begin, after a free of the pool's idle allocations
/// ([`Metrics::record_retries`](crate::Metrics::record_retries)): it is a loss where that second
/// recording fails too. Two are not made again, each a loss at its first failure, where Metal
/// would end one command buffer `OutOfMemory` (the runtime's known gaps): the `vkEndCommandBuffer`
/// of an upload, whose commands earlier calls recorded, and the recording of the moves a segment's
/// checks find owed as it is staged, which runs under the work lock that the free of idle
/// allocations needs. `call` can also be the consumer's own
/// Vulkan call on the device, such as `vkQueuePresentKHR`, whose loss the consumer reports with a
/// `DeviceLoss` it makes of that call's name and result ([`Device::report_loss`]).
///
/// Metal reports a page fault (`MTLCommandBufferErrorPageFault`) with no address; `fault` carries
/// the device's driver's report of the fault as given, where it gave one. Placing its addresses is
/// the consumer's: it holds the allocations' mappings ([`BlockMappings`](crate::BlockMappings)),
/// its blocks and its buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceLoss {
    /// The Vulkan command, such as `vkQueueSubmit2`.
    pub call: &'static str,
    /// What it returned; `ERROR_DEVICE_LOST` too for a `vkGetSemaphoreCounterValue` whose value no
    /// submission of the runtime's was given to signal, which only a lost device's driver answers.
    pub result: vk::Result,
    /// The device's fault report (`vkGetDeviceFaultInfoEXT`), which the runtime reads once, at
    /// the device's first loss, where that loss's result is `ERROR_DEVICE_LOST` and device
    /// creation enabled `VK_EXT_device_fault` (where the device lists it), a loss of the runtime's
    /// own: None otherwise, or where the read failed. A loss the consumer reports
    /// ([`Device::report_loss`]) carries the fault the consumer gives. Boxed, as a loss is the
    /// `Err` of many calls.
    pub fault: Option<Box<DeviceFault>>,
}

impl DeviceLoss {
    /// The loss a failed Vulkan `call` names, for `map_err`.
    pub(crate) fn of(call: &'static str) -> impl FnOnce(vk::Result) -> DeviceLoss {
        move |result| DeviceLoss {
            call,
            result,
            fault: None,
        }
    }
}

/// A scheduled or completed handler.
pub(crate) type Handler = Box<dyn FnOnce(&CommandBuffer) + Send>;

/// [`CbInner::end`] of one whose end the consumer was told the GPU passed. No submission is given
/// this progress value.
pub(crate) const END_SEEN: u64 = u64::MAX;

/// The command buffer itself: what its handles, its queue's FIFO and the completion thread hold.
pub(crate) struct CbInner {
    pub(crate) queue: Arc<QueueInner>,
    /// Its tag ([`CommandBuffer::set_tag`]), read at its commit.
    tag: AtomicU64,
    /// The pipeline states its encoders set, for the fault report (`crate::fault::Recent`).
    binds: Binds,
    /// The progress value its last segment's submission signals, stored as the completion side takes
    /// the whole of it in flight (`crate::complete::DoneState::fly`); 0 before, and for one that
    /// ended with an error; [`END_SEEN`] once [`CommandBuffer::reached_end`] answered true by it.
    pub(crate) end: AtomicU64,
    state: Mutex<CbState>,
    /// A scheduled wait can also end at retirement if scheduling was skipped.
    scheduled: Condvar,
    /// Completion waits include handlers and recycling.
    finished: Condvar,
    /// The errors of the executions of dispatches left (`crate::deferred`) that were refused as
    /// they were recorded, in order, until [`CommandBuffer::take_refused_executions`] takes them:
    /// made at the first, so one with none allocates nothing and takes no lock for them.
    refused_executions: OnceLock<Box<Mutex<Vec<RefusedExecution>>>>,
}

pub(crate) struct CbState {
    status: CommandBufferStatus,
    error: Option<CommandBufferError>,
    /// The handlers have run: waits for completion return.
    finished: bool,
    /// Scheduled, and its scheduled handlers have returned (or it has none): waits for
    /// scheduling return.
    scheduled_ran: bool,
    /// Until commit: its handlers, which it takes while an encoder holds `building` too.
    handlers: Option<Handlers>,
    /// The drawables presented while an encoder held `building`, which its end adds to what that
    /// presents ([`CommandBuffer::close_encoder`]).
    presents: Vec<Presented>,
    /// The consumer's semaphores its drawables' acquires wait on and its presents signal.
    drawable_semaphores: Vec<vk::Semaphore>,
    /// Until commit: what is recorded, and the device, boxed once at the command buffer's making,
    /// so that an encoder's open and close move its box alone.
    pub(crate) building: Option<Box<Building>>,
    /// Ended while enqueued and not yet committed (an abandon, a loss or a quiesce): the commit
    /// ends it with this error, behind its queue's work held or in flight.
    ended: Option<CommandBufferError>,
    times: Times,
    /// An encoder holds `building`.
    encoding: bool,
    /// Its commands are ended ([`Building::finish`]) by a commit that failed after their end, at
    /// a quiesce or at its copy-in's making: no encoder call records into `building`, and a
    /// commit again submits it as it is.
    sealed: bool,
    /// Threads waiting on each condition, counted under the same lock as the condition.
    /// No notification is needed where no thread waits.
    schedule_waiters: usize,
    completion_waiters: usize,
    /// Its mark in its queue's record for the fault report (`crate::fault::Recent`), from its
    /// commit; 0 for one not written there.
    recent: u64,
    /// Binary acquire semaphores ([`CommandBuffer::acquire_drawable`]) whose segment was submitted
    /// by a `vkQueueSubmit2` that returned `VK_SUCCESS`.
    submitted_binary_waits: Vec<vk::Semaphore>,
    /// For the device tests: how many of its pair's queries its retirement reset
    /// ([`CommandBuffer::queries_reset`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    queries_reset: Option<u32>,
    /// For the device tests: calls to notify_all, independent of spurious wakes.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    notifications: usize,
}

impl CbState {
    /// Notify all threads waiting on this condition, still under the state lock.
    fn notify(&mut self, condition: &Condvar) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            self.notifications += 1;
        }
        condition.notify_all();
    }

    /// Its handlers, while it is not committed, whether or not an encoder is open. Err:
    /// [`Refusal::Committed`].
    fn uncommitted(&mut self) -> Result<&mut Handlers, Error> {
        let recorded = self.encoding || (self.building.is_some() && !self.sealed);
        (self.handlers.as_mut())
            .filter(|_| recorded)
            .ok_or(Error::Refused(Refusal::Committed))
    }

    /// What is being recorded. Err: [`Refusal::Committed`]; [`Refusal::EncoderOpen`].
    fn open(&mut self) -> Result<&mut Building, Error> {
        if self.encoding {
            return Err(Error::Refused(Refusal::EncoderOpen));
        }
        if self.sealed {
            return Err(Error::Refused(Refusal::Committed));
        }
        self.building
            .as_deref_mut()
            .ok_or(Error::Refused(Refusal::Committed))
    }
}

/// Why a barrier is owed before the next command ([`Building::owe`]), in the order a dispatch's
/// barrier that has several causes is counted by: an owed barrier a dispatch pays is counted in
/// its source's bucket where the dispatch has no dependency of its own on the sets
/// ([`Metrics::dispatch_hazard_barriers`](crate::Metrics::dispatch_hazard_barriers)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Owed {
    /// An encoder that wrote ended.
    EncoderEnd,
    /// A render pass ended with no attachment to move home ([`Building::owe_pass`]).
    PassEnd,
    /// A dispatch wrote through an address outside its resources.
    Unbound,
    /// A dispatch over a Private arena records a piece after its first.
    ArenaPiece,
    /// A memory barrier was asked for, or a concurrent encoder began after commands that touched
    /// anything.
    Other,
}

impl Owed {
    /// The bucket a dispatch's barrier that pays it is counted in, where the dispatch has no
    /// dependency of its own.
    pub(crate) fn metric(self) -> Metric {
        match self {
            Owed::EncoderEnd => Metric::DispatchEncoderEndBarriers,
            Owed::PassEnd => Metric::DispatchPassEndBarriers,
            Owed::Unbound => Metric::DispatchUnboundBarriers,
            Owed::ArenaPiece => Metric::DispatchArenaPieceBarriers,
            Owed::Other => Metric::DispatchOtherBarriers,
        }
    }
}

/// A drawable a command buffer presents, with the consumer's semaphore its end signals and the
/// drawable's acquisition generation.
type Presented = (Texture, vk::Semaphore, u64);

/// What a command buffer records until its commit; an open encoder holds it.
pub(crate) struct Building {
    pub(crate) device: Device,
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) buffer_lends: usize,
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) last_draw_push: Option<Range<usize>>,
    /// For the device tests: what the command buffer recorded of the attachment feedback loop's
    /// enable, its draws and its renderings' ends, in order ([`LoopEvent`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) loop_log: Vec<LoopEvent>,
    /// For the device tests: the draws recorded through what the last draw found
    /// (`RenderCommandEncoder::draw_again`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) draws_again: u64,
    /// A command recorded may read through something other than its bound slots
    /// ([`CommandBuffer::reads_unbound`]).
    reads_unbound: bool,
    /// The rendering the last render encoder's end left open, which the next command ends
    /// ([`settle_pass`](Self::settle_pass)).
    pub(crate) open_pass: Option<OpenPass>,
    /// A rendering may be open or images may wait in the feedback layout, with no render encoder
    /// open: what the next command settles ([`settle_pass`](Self::settle_pass)).
    pub(crate) unsettled: bool,
    /// The copies recorded ahead of the current segment's commands ([`Segment::ahead`]), none
    /// while it has none.
    pub(crate) ahead: Option<CopyRun>,
    /// What the current segment's commands reach of buffers' bytes, the ranges in
    /// [`ByKind::ranges`](crate::kept::ByKind::ranges).
    uses: Uses,
    gpu: Box<Gpu>,
    /// The first failed end of a command buffer of it, a pass's secondary or a segment's own. One
    /// so ended is executed and submitted nowhere, so the commit answers it, and every commit
    /// after.
    end_error: Option<vk::Result>,
    /// Whether the first command buffer began: the pair was taken, and where one was, the start
    /// timestamp recorded.
    started: bool,
    /// Whether it asks for a pair as it begins: not one made untimed
    /// ([`CommandQueue::untimed_command_buffer`](crate::CommandQueue::untimed_command_buffer)).
    timed: bool,
    /// Its pair of timestamp queries, from its first record; None before it and where it runs
    /// untimed.
    stamps: Option<Pair>,
    /// A barrier owed before the next command, by the first of its causes in [`Owed`]'s order: an
    /// encoder that wrote ended, a memory barrier was asked for, a dispatch wrote through an
    /// address outside its resources, or a render pass ended. The segment's own end barrier pays
    /// it too. With it, whether it reaches every later command ([`Reach::Commands`]), whatever the
    /// command that pays it names ([`owe_all`](Self::owe_all)).
    owed: Option<(Owed, bool)>,
    /// The next dispatch may write either of two textures over the same bytes
    /// (`crate::alias::turns`): its own barrier names every write of memory. Taken as it places
    /// that barrier, or none ([`takes_turn`](Self::takes_turn)).
    turns: bool,
    /// What the current segment's commands wrote since the last barrier that ordered every
    /// earlier command before every later one ([`order`](Self::order)).
    unordered: Unordered,
    /// The images its passes left in the feedback layout: none once a command buffer ends
    /// ([`close`](Self::close)).
    loops: Loops,
    /// What its draws read as words and as texels of the same bytes, on a driver that mixes the two
    /// up (`crate::beside`).
    beside: Beside,
    /// The compute pipeline bound in the current segment's command buffer
    /// ([`bind_compute`](Self::bind_compute)).
    pub(crate) bound: Option<vk::Pipeline>,
    /// The size of set 0 in that pipeline's layout, and whether set 1 is bound at the compute bind
    /// point with the layout of that size.
    sized: Option<Size>,
    arrays: bool,
    /// The set of set 0 written last, and whether the current segment's command buffer has it
    /// bound at the compute bind point (`crate::bound`).
    views: crate::bound::Held,
    /// What the open encoder's last command left for its next.
    pub(crate) again: Again,
    /// The graphics pipeline bound in the current segment's command buffer.
    drawn: Option<vk::Pipeline>,
    /// The attachment feedback loop's enable the current segment's command buffer holds as dynamic
    /// state (`vkCmdSetAttachmentFeedbackLoopEnableEXT`): `None` before its first set, and after
    /// a bind of a graphics pipeline that holds it static (the runtime's own), which leaves it
    /// unset (Vulkan's dynamic state) ([`loop_needed`](Self::loop_needed)).
    looped: Option<vk::ImageAspectFlags>,
    /// Whether the current segment's command buffer has set 2, the second-plane array, bound at
    /// the compute and at the graphics bind point ([`bind_planes`](Self::bind_planes)).
    planes: [bool; 2],
    /// The push constant bytes the current segment's command buffer holds.
    pushed: Pushed,
    /// The current segment wrote memory the host may read: its end barrier reaches the host.
    host_written: bool,
    /// The vertex buffers bound in the current segment's command buffer: binding, buffer, offset
    /// and the stride bound as dynamic state, `None` where the binding holds none: it was bound
    /// without one, or a pipeline whose strides are static was bound since, which leaves the
    /// dynamic strides undefined (Vulkan's dynamic state). Vulkan keeps a binding across
    /// renderings and pipeline binds of one command buffer.
    vertex: Vec<(u32, vk::Buffer, u64, Option<u64>)>,
    /// A binding of `vertex` may hold a stride.
    strided: bool,
    /// How often `vertex` changed: while it stands, the bindings an encoder's last draw bound are
    /// the ones held ([`LastDraw::vertex`]).
    vertex_changes: u64,
    /// What the open render encoder's last draw left.
    pub(crate) last_draw: LastDraw,
    /// The index buffer bound in the current segment's command buffer: buffer, offset and type.
    /// Vulkan keeps it across renderings and pipeline binds of one command buffer.
    index: Option<(vk::Buffer, u64, vk::IndexType)>,
    /// The index buffer bound with a restart index set after it, and that index
    /// (`vkCmdSetPrimitiveRestartIndexEXT`), which the next bind takes away: held while `index` is
    /// none, so that a draw that restarts at its type's all ones binds its buffer again and looks
    /// at nothing more than it does where no index is ever set.
    restarting: Option<((vk::Buffer, u64, vk::IndexType), u32)>,
    /// Whether the current segment's command buffer bound an index buffer, for a draw or for an
    /// execution ([`first_index`](Self::first_index)).
    indexed: bool,
    /// For the device tests: each restart index set, in order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    restarts: Vec<u32>,
    /// The last index buffer kept, by its object's address, which the recording keeps, and the
    /// segment it was noted for ([`Building::keep_index`]).
    index_kept: Option<(usize, usize)>,
    /// What the recording counted, added to the device's counters once, as it commits or drops, so
    /// that neither a command nor an encoder's end writes a counter the device's threads share.
    tally: Tally,
    /// The drawables acquired by [`CommandBuffer::acquire_drawable`], each with whether it came
    /// from a committed present (`from_present`) and its acquisition generation, for rollback if
    /// the command buffer drops uncommitted.
    acquires: Vec<(Texture, bool, u64)>,
    /// The drawables it presents, each with the consumer's semaphore its end signals and the
    /// acquisition generation it matched ([`CommandBuffer::present_drawable`]).
    presents: Vec<Presented>,
    /// The shadow the last encoder in this segment left up to date at the levels
    /// of a bit mask, alongside its heap placement key where placed on a heap.
    /// Its attachment keeps the image, shadow and placement alive.
    pub(crate) shadow_levels: Option<(vk::Image, u32, Option<usize>)>,
    /// What its commands did to the heap placements with links they touched (`crate::alias`),
    /// from the first such touch.
    marks: Option<Box<Marks>>,
    /// What its commands wrote of Managed buffers' device copies under textures in images of their
    /// own since it last signalled an event (`crate::over::ManagedOvers`).
    device_writes: Vec<over::DeviceWrite>,
    /// Counts each such write and each segment: while it stands, a command that uses such a
    /// texture as the one before it did has nothing to look for ([`managed_use`](Self::managed_use)).
    pub(crate) managed_turn: u32,
    /// The number of the current segment's first command that uses heap placements
    /// ([`number`](Self::number)); 0 until it has one.
    segment: u64,
    /// The number of the current segment's next such command, one number for the commands between
    /// two barriers known to reach every command ([`reached`](Self::reached)); 0 until the first.
    number: u64,
    /// A command of that number, or of one before it since the last such barrier, writes a heap
    /// texture.
    texture_written: bool,
    /// A look (`crate::hazard::HeapIds::look`) the device's commands were in at the current
    /// segment's first command, or before it: while they are in it still, each heap placement the
    /// segment's commands used kept their number ([`open`](Self::open)).
    segment_look: Option<u32>,
    /// So of the commands since the last barrier known to reach every command
    /// ([`reached`](Self::reached)).
    number_look: Option<u32>,
    /// From its first execution or copy of commands that set their own pipeline states until its
    /// commit ends the recording (`crate::command_states`).
    uncommitted: Option<Arc<Uncommitted>>,
    /// Its queue's address, which numbers the queue, and its command buffer's, from its first
    /// encoder on.
    queue: usize,
    owner: usize,
    /// The indirect command buffers its commands use, until its commit, whose upload writes what
    /// the CPU set of their commands (`crate::encoded`).
    commands: Vec<IndirectCommandBuffer>,
    /// The buffers of draws whose pipeline states a function of it may choose, or that it executed
    /// with chosen ones (`crate::render_encoder`).
    pub(crate) chosen: Vec<Chosen>,
    /// The executions of indirect command buffers its commit records, in order
    /// (`crate::deferred`).
    deferred: VecDeque<Deferred>,
}

/// For the device tests: one thing a command buffer recorded that bears on the attachment feedback
/// loop's enable ([`Building::loop_log`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoopEvent {
    /// A command buffer of the segments began: it holds no enable.
    Begin,
    /// `vkCmdSetAttachmentFeedbackLoopEnableEXT` with these aspects, as their bits
    /// (`VkImageAspectFlags`), which `Debug` formats where ash's flags have none.
    Set(u32),
    /// A draw, with whether it reads an attachment through the loop as the encoder decided, and
    /// whether the elements its push bytes name hold an attachment in the feedback layout.
    Draw { decided: bool, named: bool },
    /// The end of a rendering an encoder began.
    End,
}

/// What an encoder's last dispatch or draw left, for its next of the same state, bindings and
/// declarations to find rather than do again. An encoder opens with none of it, and drops what it
/// may no longer say where it finds the facts of its next command again.
#[derive(Default)]
pub(crate) struct Again {
    /// The hazard sets as the dispatch's marks left them (`crate::encoder`'s `dispatch_hazards`).
    pub(crate) marked: Option<Marked>,
    /// Where the command's writes left what its segment keeps for textures over a buffer
    /// ([`Building::overs_after_again`]): the segment, and the state of its [`over::Overs`]
    /// ([`over::Overs::changes()`]).
    pub(crate) overs: Option<(usize, u64)>,
    /// The buffer slots (bit `i` slot `i`) that hold another buffer since the dispatch both are of.
    pub(crate) moved: u32,
    /// What is known of the dispatch's descriptors beside those the held set of set 0 begins with
    /// ([`Building::bind_views`]).
    pub(crate) views: Likeness,
}

/// The push constant bytes a command buffer holds, from offset 0, as its pushes left them.
///
/// Every pipeline, compute and graphics, has the device's one layout and its one push range of
/// [`PUSH_STAGES`], so a push stays across pipeline binds and both
/// bind points until the next one: a dispatch or a draw whose push bytes are already there
/// records none, as a Metal argument set once stays bound for the commands after it.
#[derive(Default)]
pub(crate) struct Pushed {
    bytes: Vec<u8>,
    last_len: usize,
    /// How often the bytes held changed.
    changes: u64,
}

impl Pushed {
    /// Whether `push`, written from offset 0, changes the bytes held; they are `push` from now,
    /// with the held bytes past its end kept.
    pub(crate) fn needed(&mut self, push: &[u8]) -> bool {
        if self.bytes.get(..push.len()) == Some(push) {
            return false;
        }
        self.write_prefix(push);
        true
    }

    /// The smallest word-aligned interval to push for a draw of the same length as the last
    /// push. A change of length records the full prefix.
    pub(crate) fn draw_range(&mut self, push: &[u8]) -> Option<Range<usize>> {
        if self.last_len != push.len() {
            self.write_prefix(push);
            return Some(0..push.len());
        }
        // The sixteens that are alike at each end, and what follows the last whole one: most draws
        // that fill their push bytes again change few words of them, or none.
        let (held, held_rest) = self.bytes[..push.len()].as_chunks::<16>();
        let (new, new_rest) = push.as_chunks::<16>();
        let mut sixteens = held.iter().zip(new);
        let first = sixteens.position(|(held, new)| held != new);
        let first = first.unwrap_or(new.len());
        // Of the ones after the first that differs.
        let last = sixteens.rposition(|(held, new)| held != new);
        let end = match (held_rest == new_rest, last) {
            (false, _) => push.len(),
            (true, Some(last)) => (first + last + 2) * 16,
            (true, None) => (first + 1).min(new.len()) * 16,
        };
        self.draw_range_in(push, first * 16..end)
    }

    /// [`draw_range`](Self::draw_range) of a `push` as long as the last one that differs from the
    /// bytes held only within `moved`, whole words of it.
    fn draw_range_in(&mut self, push: &[u8], moved: Range<usize>) -> Option<Range<usize>> {
        if moved.is_empty() {
            return None;
        }
        let from = moved.start;
        // One address, as a draw's one moved offset leaves.
        if let (8, Some(held), Some(new)) = (
            moved.len(),
            self.bytes[from..].first_chunk_mut::<8>(),
            push[from..].first_chunk::<8>(),
        ) {
            let changed = u64::from_le_bytes(*held) ^ u64::from_le_bytes(*new);
            if changed == 0 {
                return None;
            }
            *held = *new;
            self.changes += 1;
            let first = from + if changed as u32 == 0 { 4 } else { 0 };
            let end = from + if changed >> 32 == 0 { 4 } else { 8 };
            return Some(first..end);
        }
        let mut words = self.bytes[moved.clone()]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(push[moved].as_chunks::<4>().0);
        let first = from + words.clone().position(|(held, new)| held != new)? * 4;
        let end = from + (words.rposition(|(held, new)| held != new).unwrap() + 1) * 4;
        self.bytes[first..end].copy_from_slice(&push[first..end]);
        self.changes += 1;
        Some(first..end)
    }

    /// The bytes held are undefined from now: the next push records its own whole.
    fn lost(&mut self) {
        self.bytes.clear();
        self.last_len = 0;
        self.changes += 1;
    }

    fn write_prefix(&mut self, push: &[u8]) {
        if self.bytes.len() < push.len() {
            self.bytes.resize(push.len(), 0);
        }
        self.bytes[..push.len()].copy_from_slice(push);
        self.last_len = push.len();
        self.changes += 1;
    }
}

/// What a render encoder's last draw left, which its next draw need not work out again. The
/// command buffer's recording holds it, in its box, rather than the encoder, which moves whole at its
/// making; each encoder's open clears it.
#[derive(Default)]
pub(crate) struct LastDraw {
    /// The count of changes of the bytes pushed ([`Pushed`]) its push left, none where the
    /// encoder's push bytes were filled since.
    pub(crate) push: Option<u64>,
    /// The bytes of the encoder's push bytes patched since that push, where it left a count.
    moved: Range<usize>,
    /// The count of changes of the vertex bindings held ([`Building::vertex_held`]) it left, none
    /// where the encoder's vertex buffers changed since.
    pub(crate) vertex: Option<u64>,
    /// The `VkPipeline` it took of the encoder's pipeline state's content, and what it was taken
    /// for: the topology, whether the words twin runs, and whether the pass is of the own inputs
    /// form. None where the content or the encoder's raster state changed since.
    pub(crate) pipeline: Option<((vk::PrimitiveTopology, bool, bool), vk::Pipeline)>,
    /// Whether the `VkPipeline` a draw took last takes the line width as dynamic state
    /// (`crate::render::RenderCompiled::takes_line_width`).
    pub(crate) line_width: bool,
}

impl LastDraw {
    /// Bytes `at..at + len` of the encoder's push bytes changed, whole words.
    pub(crate) fn pushes(&mut self, at: usize, len: usize) {
        self.moved = match self.moved.end {
            0 => at..at + len,
            _ => self.moved.start.min(at)..self.moved.end.max(at + len),
        };
    }
}

/// What a command buffer notes of the commands recorded so far ([`Building::standing`]).
#[cfg(m2v_draws_checked)]
#[derive(PartialEq)]
pub(crate) struct Standing {
    pub(crate) reached: (bool, bool, bool),
    pub(crate) written: (bool, bool, usize),
    pub(crate) bound: (Option<vk::Pipeline>, Option<vk::ImageAspectFlags>),
    pub(crate) planes: [bool; 2],
    pub(crate) index: Option<(vk::Buffer, u64, vk::IndexType)>,
    pub(crate) vertex: Vec<(u32, vk::Buffer, u64, Option<u64>)>,
    pub(crate) unordered: crate::unordered::Standing,
    pub(crate) loops: Vec<(vk::Image, bool, bool)>,
    pub(crate) dynamic: crate::dynamic::Held,
    pub(crate) numbers: (u64, u64),
    pub(crate) kept: [usize; 11],
    pub(crate) overs: Option<(bool, bool, usize)>,
}

/// What the GPU uses of a command buffer: the recorder, the segments, and what they keep until it
/// retires. One allocation that moves whole: from its queue to a command buffer made, through the
/// submit and completion threads, and back at the retirement, emptied ([`Gpu::clear`]), for the
/// next one made. The thread that makes a command buffer allocates none of it, so the thread that
/// retires one frees nothing the making thread allocated; only a queue's first command buffers,
/// one per command buffer it holds at once, allocate one.
#[derive(Default)]
pub(crate) struct Gpu {
    pub(crate) recorder: Option<Recorder>,
    pub(crate) segments: Vec<Segment>,
    /// The buffers, textures, sampler states and pipeline states the encoders bound, declared or
    /// copied, the blocks of the heaps they use and what their passes began through, once each,
    /// kept until the command buffer retires: a buffer's block and device copy with it, and a
    /// texture's and a sampler's elements of set 1 stay theirs while work may read them
    /// (`crate::kept`).
    pub(crate) kept: ByKind,
    /// The dynamic state its current `VkCommandBuffer` holds, as its render encoders recorded it.
    pub(crate) dynamic: Dynamic,
    /// What the commands wrote into the parameter ring.
    pub(crate) ring: Writes,
    /// The textures over a Managed buffer's device copy in an image of their own whose images its
    /// commands use, each once: the submit thread looks for the copies in each owes
    /// (`crate::over::ManagedOvers`). A kernel's slot that takes a texture's rows uses no image
    /// (`crate::texture::TexelRows`), so a texture bound for a dispatch is marked at the dispatch that
    /// uses its image ([`Building::imaged_managed`]); a texture that has no rows, at its
    /// binding, as every other command's is.
    /// Each with whether the first of those commands is a render pass or a blit that writes it whole
    /// ([`Building::cleared_managed`]).
    pub(crate) managed_imaged: Vec<(Arc<TextureInner>, bool)>,
    /// It has nothing for the GPU ([`is_empty`](Self::is_empty)) and took a Managed buffer's
    /// copy-in (`crate::capture`), which is then its submission: set by the submit thread as its
    /// group goes. The copy's GPU run is the runtime's own, so its stages count none ([`retire`]).
    pub(crate) copy_in_only: bool,
    /// The images of released textures whose copies back the commands make, and those of heap
    /// textures a `useHeap:` found not yet moved ([`Building::reads_unmoved`]), kept until the
    /// command buffer retires.
    pub(crate) images: Vec<Arc<Image>>,
    /// The depth images whose making's clear to 0 its passes clear past, each in a rendering of its
    /// own (`TextureInner::clears_depth_apart`): of a texture it keeps.
    pub(crate) depths_cleared: Vec<Arc<Image>>,
    /// The fences its encoders wait on and update: the submit thread orders it after another
    /// queue's command buffer it holds that updates one it waits on (`crate::fence`).
    pub(crate) fences: Fences,
    /// Its executions of indirect command buffers' layouts and preprocess regions, each region
    /// given back to the device's pool as it retires (`crate::indirect`).
    pub(crate) executed: Vec<crate::indirect::Executed>,
    /// The occlusion queries of its render encoders' visibility results, from pools of its own,
    /// each given back to the device as it retires (`crate::visibility`).
    pub(crate) queries: Queries,
    /// The sets of set 0 its dispatches bound their kernels' storage buffers through, taken in
    /// runs from the device's shared pools and given back as it retires (`crate::bound`).
    pub(crate) sets: crate::bound::Sets,
    /// The sets of set 3 its passes read their colour attachments in place through, taken
    /// likewise (`crate::bound`, `crate::render_pass`).
    pub(crate) input_sets: crate::bound::Sets,
    /// What it holds of Shared memory, where the device's Shared type is not host-coherent:
    /// what its commands may write and, from its commit, what they reach (`crate::coherence`),
    /// boxed from its make. `None` where the type is host-coherent.
    pub(crate) coherence: Option<Box<coherence::Recorded>>,
    /// A command used a texture of `Memoryless` storage as plain Metal fails the command buffer
    /// for, and recorded nothing: it retires with [`CommandBufferError::InvalidResource`]
    /// ([`Building::invalid_resource`]).
    pub(crate) invalid_resource: bool,
    /// One of its commands may reach a resource past the objects it keeps ([`Gpu::kept`]), one no
    /// encoder call named, through an address or a resource ID that memory holds
    /// ([`Building::reaches_unbound`]). A release waits for every such command buffer
    /// committed before it, and for no other (`crate::reaching`): what a command buffer keeps
    /// is not released before it retires.
    pub(crate) unbound: bool,
    /// The synchronizes its commands end in, not recorded: their Vulkan command buffer is open, held
    /// here and by no segment while it records, and from its commit by its last segment until the
    /// submit thread ends it (`crate::agreed`). Boxed, so that a command buffer without one moves and
    /// clears one word.
    pub(crate) late: Option<Box<Late>>,
    /// A command of it may write through something other than its bound slots
    /// ([`CommandBuffer::writes_unbound`]), so any Managed buffer's device copy (`crate::agreed`).
    pub(crate) writes_unbound: bool,
    /// What its segments recorded behind its commit used (`crate::later`), each its own: they go
    /// back with it.
    pub(crate) parts: Vec<Gpu>,
}

/// What a retired command buffer gives back to its device once its handlers returned.
struct Used {
    recorder: Option<Recorder>,
    ring: Writes,
    queries: Queries,
    sets: crate::bound::Sets,
    input_sets: crate::bound::Sets,
    parts: Vec<Used>,
}

impl Used {
    fn give_back(self, core: &Core) {
        if let Some(recorder) = self.recorder {
            core.recorders.give_back(core, recorder);
        }
        self.ring.give_back(core);
        self.queries.give_back(core);
        self.sets.give_back(core, &core.buffer_sets);
        self.input_sets.give_back(core, &core.input_sets);
        for part in self.parts {
            part.give_back(core);
        }
    }
}

/// The most segments a record keeps room for past its command buffer.
const SEGMENTS_KEPT: usize = 4;

/// The most executions of indirect command buffers, likewise.
const EXECUTIONS_KEPT: usize = 16;

/// What [`KEPT_BOUND`] counts of a record beside [`Gpu::kept`]: itself, its segments, its
/// executions and its lists of the textures over a Managed buffer and of images.
const _: () = assert!(
    size_of::<Gpu>() - size_of::<ByKind>()
        + SEGMENTS_KEPT * size_of::<Segment>()
        + EXECUTIONS_KEPT * size_of::<crate::indirect::Executed>()
        + KEPT_BOUND * size_of::<(Arc<TextureInner>, bool)>()
        + KEPT_BOUND * size_of::<Arc<Image>>()
        <= 10 << 10
);

impl Gpu {
    /// Empties the record for its queue's next command buffer: releases what it keeps, each list
    /// keeping its room within a bound, and answers what goes back to the device.
    fn clear(&mut self) -> Used {
        let Gpu {
            recorder,
            segments,
            kept,
            dynamic: _,
            ring,
            managed_imaged,
            copy_in_only,
            images,
            depths_cleared,
            fences,
            executed,
            queries,
            sets,
            input_sets,
            coherence,
            invalid_resource,
            unbound,
            late,
            writes_unbound,
            // Taken as it retires, before this ([`retire`]).
            parts: _,
        } = self;
        empty(segments, SEGMENTS_KEPT);
        empty(managed_imaged, KEPT_BOUND);
        empty(images, KEPT_BOUND);
        empty(depths_cleared, KEPT_BOUND);
        fences.clear();
        empty(executed, EXECUTIONS_KEPT);
        kept.clear();
        *copy_in_only = false;
        *coherence = None;
        *invalid_resource = false;
        *unbound = false;
        *late = None;
        *writes_unbound = false;
        Used {
            recorder: recorder.take(),
            ring: std::mem::take(ring),
            queries: std::mem::take(queries),
            sets: std::mem::take(sets),
            input_sets: std::mem::take(input_sets),
            parts: Vec::new(),
        }
    }

    /// What it and its [`parts`](Self::parts) reach of Shared memory.
    pub(crate) fn reaches(&self) -> impl Iterator<Item = &Arc<Ranges>> {
        std::iter::once(self)
            .chain(&self.parts)
            .filter_map(|gpu| gpu.coherence.as_ref()?.reach.as_ref())
    }

    /// Puts the segments of `part`, recorded behind the commit, in the place of segment `at`, left
    /// for them (`crate::later`), and keeps the rest of it until this retires. With none, the segment
    /// stays, empty.
    pub(crate) fn fill_later(&mut self, at: usize, part: Option<Box<Gpu>>) {
        self.segments[at].later = None;
        let Some(mut part) = part else {
            return;
        };
        self.segments.splice(at..=at, part.segments.drain(..));
        self.managed_imaged.append(&mut part.managed_imaged);
        self.depths_cleared.append(&mut part.depths_cleared);
        self.invalid_resource |= part.invalid_resource;
        self.writes_unbound |= part.writes_unbound;
        self.parts.push(*part);
    }

    /// Nothing for the GPU: no segment holds commands, a wait or a signal. Such a command buffer
    /// records no timestamps, and takes no submission unless a copy-in waits for it
    /// (`crate::capture`): the copy-in is then its submission.
    pub(crate) fn is_empty(&self) -> bool {
        (self.segments.iter()).all(|segment| {
            segment.command.is_none()
                && segment.waits.is_empty()
                && segment.binary_waits.is_empty()
                && segment.signals.is_empty()
                && segment.binary.is_empty()
                && segment.later.is_none()
        })
    }

    /// Its last segment signals the consumer's semaphores: the command buffer presents drawables
    /// ([`CommandBuffer::present_drawable`]), and is scheduled once its submission has passed
    /// `vkQueueSubmit2`.
    pub(crate) fn presents(&self) -> bool {
        (self.segments.last()).is_some_and(|segment| !segment.binary.is_empty())
    }
}

/// The most indirect dispatches in one Vulkan command buffer: past them the segment goes on in its
/// next ([`Segment::before`]). Vulkan states no such limit. Intel's driver for Windows keeps the
/// indirect dispatches of a command buffer in a block of 64 KiB, and writes past its end without
/// asking whether there is room, which ends the process: on a UHD Graphics 630 at 101.2140 the
/// 2,724th did, and the 1,361st in a command buffer that holds a direct dispatch too. The bound is
/// the same on every device (the runtime's README, Queues, command buffers and events).
pub(crate) const INDIRECT_DISPATCHES: u32 = 1_024;

/// The most multi-draws whose counts a buffer holds (`vkCmdDrawIndirectCount`) in one Vulkan command
/// buffer: past them the pass goes on in the next segment's. That driver keeps those in a block of
/// their own, and ended the process at the 410th. The bound is the same on every device that draws
/// an execution's commands over their records.
pub(crate) const COUNTED_DRAWS: u32 = 256;

/// One submission's part of a command buffer: its waits, its commands and its signals.
#[derive(Default)]
pub(crate) struct Segment {
    pub(crate) waits: Vec<(Arc<EventInner>, u64)>,
    /// Consumer binary acquire semaphores waited on before this segment's commands
    /// ([`CommandBuffer::acquire_drawable`]), each with its wait stage mask.
    pub(crate) binary_waits: Vec<(vk::Semaphore, vk::PipelineStageFlags2)>,
    pub(crate) command: Option<vk::CommandBuffer>,
    /// The Vulkan command buffers of its commands before those of `command`, in order, each ended
    /// at its [`INDIRECT_DISPATCHES`]th indirect dispatch: they go right ahead of `command` in its
    /// submission, with it or not at all. None ends with a barrier: a barrier in `command` orders
    /// the commands of these too, as Vulkan's submission order runs over them all.
    pub(crate) before: Vec<vk::CommandBuffer>,
    /// The indirect dispatches in `command`.
    indirect_dispatches: u32,
    /// The multi-draws in `command` whose counts a buffer holds.
    counted_draws: u32,
    /// The copies between buffers whose order among its commands does not matter, in a command
    /// buffer that goes right ahead of `before` and `command` in its submission, with them or not
    /// at all (`crate::joined`).
    pub(crate) ahead: Option<vk::CommandBuffer>,
    /// At most one per event, the highest value.
    pub(crate) signals: Vec<(Arc<EventInner>, u64)>,
    /// The consumer's binary semaphores it signals after its commands: of the last segment of a
    /// command buffer that presents drawables ([`CommandBuffer::present_drawable`]).
    pub(crate) binary: Vec<vk::Semaphore>,
    /// What its commands did to textures over a buffer in an image of their own; once it ends,
    /// what the submit thread needs of that (`crate::over`).
    pub(crate) overs: Overs,
    /// The textures over a Managed buffer's device copy in an image of their own that its
    /// commands wrote, each with whether its copy back is owed, no later command of the command
    /// buffer, before it next signals an event, having taken it: its submission settles them
    /// (`crate::over::ManagedOvers`).
    pub(crate) managed_wrote: Vec<(Arc<TextureInner>, bool)>,
    /// The Managed buffers with textures over their device copies that its commands reach, each
    /// with whether one writes it: the upload that leads its submission takes the copies back owed
    /// to them by writes submitted before it, and each texture over one written owes its copy in
    /// from the next submission (`crate::over::ManagedOvers`).
    pub(crate) managed_reached: Vec<(Arc<BufferInner>, bool)>,
    /// The textures over a Managed buffer's device copy in an image of their own that its commands
    /// use as an earlier command buffer left them, each with whether the first use writes it whole:
    /// where an earlier segment of its group wrote bytes such an image lacks, its copy in goes
    /// ahead of the segment (`crate::submit::Batch::owed`).
    pub(crate) managed_leans: Vec<(Arc<TextureInner>, bool)>,
    /// Those that hold what its commands wrote of their bytes, as it ends.
    pub(crate) managed_current: Vec<over::Current>,
    /// What its commands use of memory another API shares (`crate::handed`), listed at the
    /// commit from what its encoder calls noted (`Building::list_handed`): the
    /// `vkQueueSubmit2` part that carries it acquires each from the other API's queue family at
    /// its start and releases it to that family at its end, before its signals
    /// (`crate::submit::Part`).
    pub(crate) handed: Vec<Handed>,
    /// It goes on with the encoder of the segment before it, which a check of a heap placement
    /// ended ([`Building::aliases`]): the encoder's bindings, noted for that one, are its too.
    continues: bool,
    /// The checks at its head and its writes of heap placements with links (`crate::alias`),
    /// where it has any: staged, a command buffer of moves leads it where the checks find one
    /// owed.
    pub(crate) aliased: Option<Box<Aliased>>,
    /// The tiled textures its command buffer first kept in it or in a later segment, with no
    /// event wait between: staged, a command buffer of the fills those owe leads it, of those no
    /// submission took first (`crate::tiled`).
    pub(crate) fills: Vec<Arc<TextureInner>>,
    /// The calls recorded in it with their function's plain pipeline and its words twin: staged,
    /// each is left the one to run (`crate::either`).
    pub(crate) either: Vec<Either>,
    /// Its commands are still to be recorded, once the submit thread reaches it (`crate::later`).
    pub(crate) later: Option<Box<Later>>,
}

#[derive(Default)]
pub(crate) struct Handlers {
    pub(crate) scheduled: Vec<Handler>,
    /// Run only once the last segment reaches the device queue.
    pub(crate) submitted: Vec<Handler>,
    pub(crate) completed: Vec<Handler>,
}

impl Handlers {
    /// Whether its retirement runs any of the program's code: a handler, or the drop of a submitted
    /// one it never runs.
    pub(crate) fn any(&self) -> bool {
        !(self.completed.is_empty() && self.scheduled.is_empty() && self.submitted.is_empty())
    }
}

/// A committed command buffer on its way through the submit thread.
pub(crate) struct Pending {
    /// Its place in the device's commit order.
    pub(crate) seq: u64,
    /// The first segment not yet submitted.
    pub(crate) next: usize,
    /// The progress value of the last submission with a segment of it; 0 before the first.
    pub(crate) value: u64,
    pub(crate) gpu: Box<Gpu>,
    pub(crate) handlers: Handlers,
    /// Its pair of timestamp queries, where it took one.
    pub(crate) stamps: Option<Pair>,
    /// The first segment its submission withdrew (`submit::withdraw`): it and each after it were
    /// staged, but none of their commands went to the GPU. None where no submission withdrew it.
    pub(crate) withdrawn: Option<usize>,
    /// The error it retires with, where it ended before all of it was submitted: the first of an
    /// abandon's, a withdrawal's, a loss's and a stop's.
    pub(crate) error: Option<CommandBufferError>,
    /// Scheduled while its queue held it, not staged, for room (`WorkState::hold`), numbered in
    /// the order of those holds: its staging schedules it no more.
    pub(crate) held: Option<u64>,
    /// Its next segment is being recorded by a thread that gave up its place as the submit thread for
    /// it (`submit::hand_over`).
    pub(crate) out: bool,
    /// The host time at its commit ([`host_time`](crate::host_time)).
    pub(crate) committed: u64,
    /// What names the cause of its wait to be scheduled, set as it is committed
    /// ([`WorkState::commit`](crate::submit::WorkState::commit)).
    pub(crate) since: Since,
    /// What the indirect command buffers it executes or copies know it by, until it is staged,
    /// where what was committed by its commit did not let it run (`crate::command_states`).
    pub(crate) uncommitted: Option<Arc<Uncommitted>>,
}

/// How many events' values the commands behind `segments` wait for.
pub(crate) fn waits(segments: &[Segment]) -> u32 {
    segments
        .iter()
        .map(|segment| segment.waits.len() as u32)
        .sum()
}

impl Pending {
    /// Its place in the commit order where it may reach past what it keeps, which releases made
    /// after its commit wait for ([`crate::reaching`]).
    pub(crate) fn reaches(&self) -> Option<u64> {
        self.gpu.unbound.then_some(self.seq)
    }

    /// Whether a segment of it is in the group it finished in, or in one before: each is, but for
    /// one that ended with none staged.
    pub(crate) fn ran(&self) -> bool {
        self.error.is_none() || self.next > 0
    }

    /// Its submission withdrew it from its segment `first` on: it ends `OutOfMemory`, counted,
    /// where it has not ended already.
    pub(crate) fn out_of_memory(&mut self, first: usize, counters: &Counters) {
        self.withdrawn = Some(first);
        if self.error.is_none() {
            self.error = Some(CommandBufferError::OutOfMemory);
            counters.count(Metric::CommandBuffersOutOfMemory);
        }
    }

    /// How many of its pair's two queries the segments it has passed to the GPU write, the start
    /// first, none where it runs untimed: the start in the first segment with commands, the end
    /// in the last segment, which its commit gave commands unless the command buffer has nothing
    /// for the GPU. A segment is passed once the submit thread stages it into its queue's group,
    /// which goes before any later one. That group's submission sends every segment staged in it
    /// but where it withdraws a command buffer (`submit::withdraw`), which ends `OutOfMemory`
    /// with none of that submission's segments of it sent, their timestamps' writes among them. An
    /// earlier submission's segments ran: the start counts where one of those holds it. So its
    /// retirement resets each query a submission wrote and no other (`times::reset`). At a loss the
    /// command buffer ends `DeviceLost`, its timestamps never read. So the completion thread reads,
    /// with no wait, only queries of a submission it saw complete (`readback::timestamps`), which
    /// wrote both unless the device cancelled it.
    pub(crate) fn stamps_written(&self) -> u32 {
        if self.stamps.is_none() {
            return 0;
        }
        let segments = &self.gpu.segments;
        let sent = self.withdrawn.unwrap_or(self.next);
        let start = (segments[..sent].iter()).any(|segment| segment.command.is_some());
        let end = sent == segments.len()
            && segments
                .last()
                .is_some_and(|segment| segment.command.is_some());
        u32::from(start) + u32::from(end)
    }
}

impl CommandBuffer {
    /// A new command buffer of `queue`, which counted it live, recorded into `gpu`, empty, the
    /// record of a retired one where the queue had one.
    pub(crate) fn new(
        queue: Arc<QueueInner>,
        device: Device,
        mut gpu: Box<Gpu>,
        timed: bool,
    ) -> CommandBuffer {
        let look = device.core().heap_ids.look();
        let number = Arc::as_ptr(&queue) as usize;
        gpu.segments.push(Segment::default());
        gpu.coherence = (device.core().coherence.as_ref()).map(coherence::Coherence::recording);
        CommandBuffer {
            inner: Arc::new(CbInner {
                queue,
                tag: AtomicU64::new(0),
                binds: Binds::default(),
                end: AtomicU64::new(0),
                state: Mutex::new(CbState {
                    status: CommandBufferStatus::NotEnqueued,
                    error: None,
                    finished: false,
                    scheduled_ran: false,
                    handlers: Some(Handlers::default()),
                    presents: Vec::new(),
                    drawable_semaphores: Vec::new(),
                    building: Some(Box::new(Building {
                        device,
                        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                        buffer_lends: 0,
                        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                        last_draw_push: None,
                        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                        loop_log: Vec::new(),
                        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                        draws_again: 0,
                        reads_unbound: false,
                        open_pass: None,
                        unsettled: false,
                        ahead: None,
                        uses: Uses::default(),
                        gpu,
                        end_error: None,
                        started: false,
                        timed,
                        stamps: None,
                        owed: None,
                        turns: false,
                        unordered: Unordered::default(),
                        loops: Loops::default(),
                        beside: Beside::default(),
                        bound: None,
                        sized: None,
                        arrays: false,
                        views: crate::bound::Held::default(),
                        again: Again::default(),
                        drawn: None,
                        looped: None,
                        planes: [false; 2],
                        pushed: Pushed::default(),
                        host_written: false,
                        vertex: Vec::new(),
                        strided: false,
                        vertex_changes: 0,
                        last_draw: LastDraw::default(),
                        index: None,
                        restarting: None,
                        indexed: false,
                        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                        restarts: Vec::new(),
                        index_kept: None,
                        tally: Tally::default(),
                        acquires: Vec::new(),
                        presents: Vec::new(),
                        shadow_levels: None,
                        marks: None,
                        device_writes: Vec::new(),
                        managed_turn: 0,
                        segment: 0,
                        number: 0,
                        texture_written: false,
                        segment_look: look,
                        number_look: look,
                        uncommitted: None,
                        queue: number,
                        owner: 0,
                        commands: Vec::new(),
                        chosen: Vec::new(),
                        deferred: VecDeque::new(),
                    })),
                    ended: None,
                    times: Times::default(),
                    encoding: false,
                    sealed: false,
                    schedule_waiters: 0,
                    completion_waiters: 0,
                    recent: 0,
                    submitted_binary_waits: Vec::new(),
                    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                    queries_reset: None,
                    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                    notifications: 0,
                }),
                scheduled: Condvar::new(),
                finished: Condvar::new(),
                refused_executions: OnceLock::new(),
            }),
        }
    }

    /// One of the runtime's own, recorded into `gpu` (`QueueInner::aside`): no timestamps are
    /// taken for it, nor is it counted as one without.
    pub(crate) fn aside(queue: Arc<QueueInner>, device: Device, gpu: Box<Gpu>) -> CommandBuffer {
        let made = CommandBuffer::new(queue, device, gpu, false);
        if let Some(building) = &mut made.state().building {
            building.started = true;
        }
        made
    }

    /// Ends the commands of one of the runtime's own ([`aside`](Self::aside)) and answers what they
    /// hold, or `None` for none.
    ///
    /// Err: [`Error::Vulkan`] where they do not end.
    pub(crate) fn finish_aside(self, core: &Core) -> Result<Option<Box<Gpu>>, Error> {
        let taken = self.state().building.take();
        let Some(mut building) = taken else {
            return Ok(None);
        };
        building.reach();
        let ended = building.finish();
        if ended.is_err() || building.gpu.is_empty() {
            // Its drop gives back what it took.
            self.state().building = Some(building);
            return ended.map(|()| None);
        }
        building.list_handed();
        building.wrote_named();
        core.counters.add(&mut building.tally);
        core.submit_calls.committed(building.gpu.recorder.is_some());
        Ok(Some(building.gpu))
    }

    fn state(&self) -> MutexGuard<'_, CbState> {
        lock(&self.inner.state)
    }

    /// Its recording broke off, of `error`, past the call that found it: the commit answers a
    /// Vulkan error of it.
    pub(crate) fn fails(&self, error: &Error) {
        if let Some(building) = &mut self.state().building {
            building.fails(error);
        }
    }

    /// Runs `f` on what is being recorded. Err: [`Refusal::Committed`];
    /// [`Refusal::EncoderOpen`].
    pub(crate) fn building<R>(
        &self,
        f: impl FnOnce(&mut Building) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let mut state = self.state();
        f(state.open()?)
    }

    /// Names Managed `buffers` as a command that reads their device copies does, and records no
    /// more: the commit takes their ranges named, and the submission makes the copies back owed to
    /// them first ([`Device::settle_managed_copies`](crate::Device::settle_managed_copies)).
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    pub(crate) fn read_managed(&self, buffers: &[Buffer]) -> Result<(), Error> {
        self.building(|building| {
            building.open_segment()?;
            for buffer in buffers {
                building.keep(buffer);
                // The command buffer wrote none of their textures, so none of the copies are its
                // own to make.
                building.managed_reach(buffer, Access::Read, &mut Vec::new());
            }
            Ok(())
        })
    }

    /// Takes what is being recorded for an encoder, until [`close_encoder`](Self::close_encoder).
    /// Err: [`Refusal::Committed`]; [`Refusal::EncoderOpen`].
    pub(crate) fn open_encoder(&self) -> Result<Box<Building>, Error> {
        let mut state = self.state();
        state.open()?;
        state.encoding = true;
        let mut building = (state.building.take()).expect("an open command buffer is recording");
        building.again = Again::default();
        building.last_draw = LastDraw::default();
        building.owner = Arc::as_ptr(&self.inner) as usize;
        Ok(building)
    }

    /// Gives back what an encoder recorded into. It presents the drawables presented meanwhile.
    pub(crate) fn close_encoder(&self, mut building: Box<Building>) {
        let mut state = self.state();
        if !state.presents.is_empty() {
            for presented in state.presents.drain(..) {
                building.present(presented);
            }
        }
        state.building = Some(building);
        state.encoding = false;
    }

    /// The device, while the command buffer is not committed. Err: [`Refusal::Committed`].
    pub(crate) fn device(&self) -> Result<Device, Error> {
        self.building(|building| Ok(building.device.clone()))
    }

    /// `encodeSignalEvent:value:`: the event takes `value` once the commands before it complete,
    /// unless a value at least as high is already submitted or set.
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::OtherDevice`] for another device's event.
    pub fn encode_signal_event(&self, event: &Event, value: u64) -> Result<(), Error> {
        self.building(|building| {
            building.check(event)?;
            building.signal(event.inner(), value);
            Ok(())
        })
    }

    /// `encodeWaitForEvent:value:`: the commands after it run once the event reaches `value`.
    ///
    /// The submit thread holds this segment, and its queue behind it, until the host's value
    /// reaches `value` or a signal of at least `value` is submitted. No semaphore wait is
    /// submitted: every queue's command buffers go to the device's one `VkQueue`, so the signal's
    /// submission is earlier in its submission order, and the barrier ending each segment orders
    /// every later command after the signaller's. Other queues go on.
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::OtherDevice`] for another device's event;
    /// [`Error::Vulkan`] where ending the segment's commands fails.
    pub fn encode_wait_for_event(&self, event: &Event, value: u64) -> Result<(), Error> {
        self.building(|building| {
            building.check(event)?;
            building.wait(event.inner(), value)
        })
    }

    /// `presentDrawable:`, the part of it that is the runtime's: once every command of the command
    /// buffer has run, wherever it was encoded, the drawable's image is in the present layout and
    /// `ready`, the consumer's binary semaphore, is signalled, in the submission of the command
    /// buffer's last commands, which goes to the driver at once rather than waiting in a group.
    /// The command buffer is scheduled ([`CommandBufferStatus::Scheduled`], its scheduled
    /// handlers, [`wait_until_scheduled`](Self::wait_until_scheduled)) once that submission has
    /// passed `vkQueueSubmit2`, so from then a present that waits on `ready` waits on a submitted
    /// signal, as Vulkan requires. The consumer presents the image itself, on the presenting queue
    /// ([`Device::with_present_queue`](crate::Device::with_present_queue)), from its own thread
    /// once `wait_until_scheduled` returns with the status not [`CommandBufferStatus::Error`]. A
    /// present from the command buffer's own scheduled handler is valid too, but the handler runs
    /// on the submit thread, whose later submissions wait while a present blocks. Metal presents
    /// the drawable itself once the command buffer is scheduled; the present, its pacing and the
    /// window stay the consumer's here.
    ///
    /// It may be called while an encoder of the command buffer is open, which goes on encoding, its
    /// commands presented too: an Apple M3 Max (macOS 27.0.1) takes `presentDrawable:`, its
    /// `atTime:` and its `afterMinimumDuration:` with a blit, a compute or a render encoder open,
    /// plain and under Metal's debug layer.
    ///
    /// A command buffer may present several drawables, each signalling a semaphore of its own. The
    /// drawable is presented at the commit: from then it is the presentation engine's, until the
    /// consumer acquires it again ([`Texture::drawable_acquired`] or
    /// [`acquire_drawable`](Self::acquire_drawable)). A command buffer dropped
    /// uncommitted leaves it acquired. One that ends without running
    /// ([`CommandBufferError::NotRun`], [`CommandBufferError::DeviceLost`]) before its submission,
    /// or that its submission withdrew for want of memory ([`CommandBufferError::OutOfMemory`]),
    /// is never scheduled and signals nothing: its status goes to [`CommandBufferStatus::Error`],
    /// its scheduled handlers run as it retires, and the image stays acquired, in its home layout
    /// or not yet moved there; the consumer presents nothing and makes its swapchain again.
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::OtherDevice`] for
    /// another device's texture; [`Refusal::NotDrawable`] for a texture not over a swapchain's
    /// image; [`Refusal::DrawableNotAcquired`] for a drawable not acquired since its last
    /// present, or one a command buffer already presents, this one included;
    /// [`Refusal::DrawableSemaphoreRepeated`] for a `ready` the command buffer signals already.
    ///
    /// # Safety
    ///
    /// - `ready` is a binary semaphore of this device. When the command buffer's submission is
    ///   made it is unsignalled, with no signal or wait pending (the last present that waited on
    ///   it has done its wait); it lives until the command buffer completes, and only the
    ///   consumer's present waits on its signal.
    /// - Where `drawable` was acquired via [`acquire_drawable`](Self::acquire_drawable) on another
    ///   command buffer, that acquire's ordering and completion requirements apply.
    /// - `drawable`'s swapchain stays alive until this command buffer and the consumer's present
    ///   have completed.
    ///
    /// These are Vulkan's rules on a swapchain image and binary semaphore signal, which the
    /// runtime cannot check.
    pub unsafe fn present_drawable(
        &self,
        drawable: &Texture,
        ready: vk::Semaphore,
    ) -> Result<(), Error> {
        // Its recording, an open encoder's too, keeps the device until its commit.
        let core = (self.inner.queue.core()).ok_or(Error::Refused(Refusal::Committed))?;
        let mut state = self.state();
        state.uncommitted()?;
        if !drawable.is_of(&core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if state.drawable_semaphores.contains(&ready) {
            return Err(Error::Refused(Refusal::DrawableSemaphoreRepeated));
        }
        let presented = (drawable.clone(), ready, drawable.present_turn()?);
        state.drawable_semaphores.push(ready);
        match state.building.as_mut() {
            Some(building) => building.present(presented),
            // An encoder is open.
            None => state.presents.push(presented),
        }
        Ok(())
    }

    /// No Metal counterpart: the GPU-waited form of `CAMetalLayer`'s `nextDrawable`, for a
    /// drawable's texture ([`Device::new_drawable_texture`](crate::Device::new_drawable_texture))
    /// whose swapchain image the consumer acquired with a binary semaphore
    /// (`vkAcquireNextImageKHR`) rather than a CPU fence ([`Texture::drawable_acquired`]).
    ///
    /// Waits on `wait` at `COLOR_ATTACHMENT_OUTPUT | TRANSFER` in the current segment (earlier
    /// segments do not stall on it), moves the image from `UNDEFINED` (first acquire) or
    /// `PRESENT_SRC_KHR` (after a committed present, keeping its texels) to its home layout
    /// ([`Metrics::other_barriers`](crate::Metrics::other_barriers)), and keeps `drawable` until
    /// retirement. Dropping this command buffer uncommitted restores `drawable`'s prior turn. On
    /// [`CommandBufferError::OutOfMemory`] withdrawal, the empty retry keeps `wait` so it is still
    /// unsignalled; read [`binary_wait_submitted`](Self::binary_wait_submitted) after completion.
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::EncoderOpen`]; [`Refusal::OtherDevice`] for
    /// another device's texture; [`Refusal::NotDrawable`] for a texture not over a swapchain's
    /// image; [`Refusal::DrawableAcquired`] for a drawable acquired and not presented since;
    /// [`Refusal::DrawableSemaphoreRepeated`] for a `wait` this command buffer already uses for a
    /// drawable's acquire or present; [`Error::Vulkan`] where beginning or ending a segment's
    /// command buffer fails.
    ///
    /// # Safety
    ///
    /// - `wait` is a binary semaphore of this device, signalled (or with a pending signal from
    ///   `vkAcquireNextImageKHR`) for `drawable`'s swapchain image when this segment is submitted,
    ///   with no other wait pending on it. Keep `wait` alive and do not reuse or destroy it until
    ///   the GPU finishes the wait ([`wait_until_completed`](Self::wait_until_completed),
    ///   `vkQueueWaitIdle` or `vkDeviceWaitIdle`); see
    ///   [`binary_wait_submitted`](Self::binary_wait_submitted) for failure and device-loss rules.
    /// - The consumer acquired `drawable`'s image since its texture was made or last presented,
    ///   and its swapchain stays alive until every command buffer that acquired, encoded into or
    ///   presented it, and each present of its image, have completed.
    /// - Any other command buffer that uses or presents `drawable` must be committed after this
    ///   command buffer (ordered after it on the GPU) and must not run if this command buffer is
    ///   dropped uncommitted, abandoned, withdrawn ([`CommandBufferError::OutOfMemory`]) or lost
    ///   before running; host copies ([`Texture::replace_region`], [`Texture::get_bytes`]) do not
    ///   wait for this acquire and must not run until this command buffer completes.
    ///
    /// These are Vulkan's rules on a swapchain image and binary semaphore wait, which the runtime
    /// cannot check.
    pub unsafe fn acquire_drawable(
        &self,
        drawable: &Texture,
        wait: vk::Semaphore,
    ) -> Result<(), Error> {
        let stage =
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags2::TRANSFER;
        let mut state = self.state();
        let repeated = state.drawable_semaphores.contains(&wait);
        let building = state.open()?;
        if !drawable.is_of(building.device.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if repeated {
            return Err(Error::Refused(Refusal::DrawableSemaphoreRepeated));
        }
        let (from_present, generation) = drawable.turn_acquire()?;
        let command = building
            .current()
            .inspect_err(|_| drawable.unacquire(from_present, generation))?;
        let barrier = [drawable.acquire_barrier(from_present)];
        let dependency = vk::DependencyInfo::default().image_memory_barriers(&barrier);
        // SAFETY: `command` records outside a render pass; `drawable` is kept below until
        // retirement, and `from_present` matches its layout by the caller's contract.
        unsafe {
            building
                .device
                .core()
                .device
                .cmd_pipeline_barrier2(command, &dependency);
        }
        building.tally.count(Metric::OtherBarriers);
        building.keep_texture(drawable);
        building.last().binary_waits.push((wait, stage));
        building
            .acquires
            .push((drawable.clone(), from_present, generation));
        state.drawable_semaphores.push(wait);
        Ok(())
    }

    /// No Metal counterpart: reports per semaphore whether `wait`, registered by
    /// [`acquire_drawable`](Self::acquire_drawable), was included in a segment submitted by a
    /// `vkQueueSubmit2` returning `VK_SUCCESS` (including an empty
    /// [`CommandBufferError::OutOfMemory`] withdrawal retry). Answers `false` if uncommitted or
    /// unregistered.
    ///
    /// Read after [`wait_until_completed`](Self::wait_until_completed) (on a presenting command
    /// buffer, [`wait_until_scheduled`](Self::wait_until_scheduled) also observes submission,
    /// whereas a non-presenting one may be scheduled before `vkQueueSubmit2` runs):
    ///
    /// - `true`: `vkQueueSubmit2` accepted `wait`; GPU completion
    ///   ([`wait_until_completed`](Self::wait_until_completed), `vkQueueWaitIdle` or
    ///   `vkDeviceWaitIdle`) is still required before reusing or destroying `wait`.
    /// - `false`: no succeeding `vkQueueSubmit2` took `wait` (uncommitted, abandoned, OOM retry
    ///   exhaustion or post-loss commit). Neither a completed `vkAcquireNextImageKHR` signal nor
    ///   `vkDeviceWaitIdle` unsignals `wait`: submit a consuming wait and await completion to
    ///   reuse it, or destroy it only after the pending signal completes (or after
    ///   `vkDeviceWaitIdle` or device teardown).
    /// - Genuine `VK_ERROR_DEVICE_LOST` from `vkQueueSubmit2` also answers `false`, yet Vulkan
    ///   treats `wait` as potentially in use until `vkDeviceWaitIdle` or device teardown.
    pub fn binary_wait_submitted(&self, wait: vk::Semaphore) -> bool {
        self.state().submitted_binary_waits.contains(&wait)
    }

    /// `addScheduledHandler:`: runs once the command buffer is scheduled, or for one that ends
    /// without running once it ends. One that presents a drawable
    /// ([`present_drawable`](Self::present_drawable)) is scheduled once its submission has passed
    /// `vkQueueSubmit2`. In the handler the command buffer's status is
    /// [`CommandBufferStatus::Scheduled`] and its kernel times are set, and it runs before the
    /// command buffer's completed handlers. It holds no submission back, so the command buffer's
    /// work may already run on the GPU, as on Metal. A queue's scheduled and completed handlers run one at a
    /// time, in the order their command buffers are scheduled and complete, and one that does not
    /// return holds back its own queue's alone.
    ///
    /// It may make every call a program makes elsewhere, as a completed one may, a commit and an
    /// upload among them, as on Metal. It may wait for what another queue does. What it cannot wait
    /// for is what its own queue does only once it returned, a completion of its queue's or a later
    /// handler: Metal's wait never returns, the runtime's own is [`Refusal::WaitOnOwnThread`], and
    /// one outside the runtime, on a lock or a semaphore, never returns either.
    /// [`Device::quiesce`](crate::Device::quiesce) answers false in it, and a device whose last
    /// handle drops in it ends once the handler returns, as in a completed handler.
    ///
    /// It may be added while an encoder of the command buffer is open, as every handler and
    /// [`enqueue`](Self::enqueue) may: an Apple M3 Max (macOS 27.0.1) takes a scheduled and a
    /// completed handler with a blit, a compute or a render encoder open, and an `enqueue` with a
    /// blit encoder open, plain and under Metal's debug layer, and runs them as it runs those added
    /// before the encoder.
    ///
    /// Err: [`Refusal::Committed`].
    pub fn add_scheduled_handler(
        &self,
        handler: impl FnOnce(&CommandBuffer) + Send + 'static,
    ) -> Result<(), Error> {
        let mut state = self.state();
        state.uncommitted()?.scheduled.push(Box::new(handler));
        Ok(())
    }

    /// Runs on the submit thread, as soon as the last segment has passed `vkQueueSubmit2`.
    /// A consumer can then commit a read on another queue, in the handler or elsewhere. All queues
    /// submit to the device's one Vulkan queue and each segment ends with a global barrier.
    /// A scheduled buffer can still be held for room. This hook has no Metal counterpart.
    ///
    /// Handlers run in registration order, before the command buffer's completed handlers, with no
    /// runtime lock held, and behind no other handler: one of the queue's that stays holds back none
    /// of them. So the command buffer's own scheduled handlers may run before them, beside them or
    /// after them, and its status may still read [`CommandBufferStatus::Committed`]. A buffer with
    /// no GPU work runs them as the submit thread reaches it, or as the group its queue holds goes.
    /// A buffer that ends before submission, including one abandoned partway through, drops
    /// them uncalled before the completed handlers run. Submission does not imply completion
    /// or success.
    ///
    /// Nothing of any queue of the device is submitted before the handler returns, so it does
    /// little: it signals, it wakes a thread, it commits. It may commit to any queue. It waits for
    /// nothing: a call of the device's that would wait, here for another queue's work too, is
    /// [`Refusal::WaitOnOwnThread`], and one that has nothing to wait for answers as elsewhere. An
    /// upload, or a commit that takes one, waits only where the uploads not yet submitted are full.
    /// A wait outside the runtime for what a submission brings never returns.
    /// [`Device::quiesce`](crate::Device::quiesce) answers false in it, and a device whose last
    /// handle drops in it ends once the handler returns.
    ///
    /// Err: [`Refusal::Committed`].
    pub fn add_submitted_handler(
        &self,
        handler: impl FnOnce(&CommandBuffer) + Send + 'static,
    ) -> Result<(), Error> {
        let mut state = self.state();
        state.uncommitted()?.submitted.push(Box::new(handler));
        Ok(())
    }

    /// `addCompletedHandler:`: runs once the command buffer has
    /// completed or ended, after its scheduled and any submitted handlers, one at a time with every
    /// scheduled and completed handler of its queue, in the queue's order. A wait of the runtime's in one for what has not
    /// yet completed is [`Refusal::WaitOnOwnThread`], whichever queue's it is, and one already met
    /// answers at once. The runtime cannot see a lock or a semaphore of the program's own: a handler
    /// that waits there for a later handler of its own queue, or for the completion of a command
    /// buffer of it, never returns, as on Metal, and holds back that queue alone. Every other
    /// queue's handlers run on, up to 63 queues held so at once (the runtime's README, Queues,
    /// command buffers and events).
    ///
    /// Err: [`Refusal::Committed`].
    pub fn add_completed_handler(
        &self,
        handler: impl FnOnce(&CommandBuffer) + Send + 'static,
    ) -> Result<(), Error> {
        let mut state = self.state();
        state.uncommitted()?.completed.push(Box::new(handler));
        Ok(())
    }

    /// `enqueue`: takes the command buffer's place in its queue now; the queue's later command
    /// buffers wait behind it until it is committed. A second call changes nothing.
    ///
    /// One dropped with no commit keeps that place, as Metal keeps it (an Apple M3 Max, macOS
    /// 27.0.1, probe `enqueued_then_released.m` in the conformance crate), where Metal's
    /// validation layer stops the program ("MTLCommandBuffer is in an invalid status when being
    /// destroyed"): the command buffers behind it wait until
    /// [`CommandQueue::abandon`](crate::CommandQueue::abandon), or the device's teardown, ends
    /// them with [`CommandBufferError::NotRun`]. It keeps nothing else, the device included.
    ///
    /// Err: [`Refusal::Committed`]; [`Error::Quiesced`].
    pub fn enqueue(&self) -> Result<(), Error> {
        self.state().uncommitted()?;
        // Its recording, an open encoder's too, keeps the device until its commit.
        let core = (self.inner.queue.core()).ok_or(Error::Refused(Refusal::Committed))?;
        let mut work = core.work.lock();
        if work.closed() {
            return Err(Error::Quiesced);
        }
        let mut state = self.state();
        state.uncommitted()?;
        if state.status == CommandBufferStatus::NotEnqueued {
            work.enqueue(&self.inner);
            state.status = CommandBufferStatus::Enqueued;
        }
        Ok(())
    }

    /// No Metal counterpart: whether a command recorded so far may read memory through something
    /// other than its bound slots: a dispatch or a draw of a state whose functions may read
    /// through an argument buffer, an address, a resource ID or an indirect command buffer, or an
    /// execution of an indirect command buffer's commands. True once the command buffer is
    /// committed, and while an encoder is open.
    pub fn reads_unbound(&self) -> bool {
        self.state()
            .building
            .as_ref()
            .is_none_or(|building| building.reads_unbound)
    }

    /// No Metal counterpart: whether a command recorded so far may write memory through something
    /// other than its bound slots, as [`reads_unbound`](Self::reads_unbound) says for reads. True
    /// once the command buffer is committed, and while an encoder is open.
    pub fn writes_unbound(&self) -> bool {
        self.state()
            .building
            .as_ref()
            .is_none_or(|building| building.gpu.writes_unbound)
    }

    /// No Metal counterpart: whether a command recorded so far may write block `id`, on every
    /// device, whether or not its Shared memory is host-coherent. A command writes the block of
    /// each Shared buffer it writes, of the Shared buffer under each texture over one it writes,
    /// and, on a device with unified memory, which places a Shared heap's textures in its block,
    /// of the heap under each such texture it writes: as a blit's destination, a binding its
    /// function's interface writes, a resource declared with `use_resource` for writing, a render
    /// pass's attachment or resolve target, a visibility result buffer or a synchronize's bytes.
    /// A block a command names with `use_heap`, of either class, counts as written whole, and
    /// every block does where a command may write through something other than its bound slots
    /// ([`writes_unbound`](Self::writes_unbound)). A Private buffer's block, a Managed buffer's
    /// device copy and a block only read count for nothing. True once the command buffer is
    /// committed, and while an encoder is open.
    pub fn wrote_block(&self, id: BlockId) -> bool {
        let state = self.state();
        let Some(building) = state.building.as_ref() else {
            return true;
        };
        if building.gpu.writes_unbound {
            return true;
        }
        if (building.gpu.kept.blocks.iter()).any(|b| b.memory.id == id) {
            return true;
        }
        building.gpu.kept.wrote_blocks.contains(id.0)
    }

    /// No Metal counterpart: declares that the command buffer's commands may read block `heap`
    /// through no binding or declaration that names its bytes, and write none of it. The command
    /// buffer keeps the block until it retires, as `use_heap` keeps a heap's. On a device whose
    /// Shared memory is not host-coherent, each submission that carries the command buffer flushes
    /// the whole block first, where it is Shared memory of the device's own (not an import), and
    /// its completion flushes and invalidates none of it (the crate's README, Shared memory's
    /// coherence); on any other device it only keeps the block. Unlike `use_heap`, which counts
    /// its block as written, it orders no hazard and moves no heap texture an alias's write left
    /// stale, and it is the command buffer's, made outside any encoder; unlike `use_resource` with
    /// a read, it names a block, not a resource.
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::EncoderOpen`]; [`Error::NoSuchBlock`].
    pub fn declare_read_block(&self, heap: BlockId) -> Result<(), Error> {
        self.building(|building| {
            let block = building.device.block(heap)?;
            building.keep_read_block(&block);
            Ok(())
        })
    }

    /// Keeps `refused`, an execution of dispatches left (`crate::deferred`).
    pub(crate) fn refused_execution(&self, refused: RefusedExecution) {
        self.inner.refused_execution(refused);
    }

    /// No Metal counterpart: each execution of an indirect command buffer's commands that was
    /// refused as it was recorded behind its call, with what its commands held by then, and why: of
    /// dispatches at the commit
    /// ([`Metrics::indirect_deferred_executions`](crate::Metrics::indirect_deferred_executions)), and
    /// of commands that only the GPU could name once it had written them
    /// ([`Metrics::indirect_state_trips`](crate::Metrics::indirect_state_trips)). The call had answered
    /// `Ok`. The error is what the call would have answered of the same commands
    /// ([`execute_commands_in_buffer`](crate::ComputeCommandEncoder::execute_commands_in_buffer)):
    /// what Metal refuses ([`Error::Refused`]), what the runtime or the device does not run
    /// ([`Error::Unsupported`], [`Error::Limit`]), or what the translator refuses
    /// ([`Error::Translation`]). None of such an execution's commands runs, and everything else of
    /// the command buffer does: it completes, and its own error is not of them.
    ///
    /// Read on any thread, once the command buffer has completed: those refused at the commit are
    /// there as [`commit`](Self::commit) returns, ahead of the others, which come as the GPU goes on.
    /// Each is answered once, so a second call answers none. A consumer that never calls it loses
    /// nothing else: the command buffer runs, completes and is given back the same. The command
    /// buffer holds the errors, at most one for each such execution, until the call takes them or
    /// its last handle goes. The metrics count them too
    /// ([`Metrics::indirect_refused_executions`](crate::Metrics::indirect_refused_executions),
    /// [`Metrics::indirect_unsupported_executions`](crate::Metrics::indirect_unsupported_executions)).
    pub fn take_refused_executions(&self) -> Vec<RefusedExecution> {
        (self.inner.refused_executions.get())
            .map_or_else(Vec::new, |errors| std::mem::take(&mut *lock(errors)))
    }

    /// No Metal counterpart: the tiled textures made with their bytes to come
    /// ([`Device::new_tiled_texture`](crate::Device::new_tiled_texture)) that its encoders name so
    /// far and that were never given any, each once, itself or a view of it: those
    /// [`CommandBuffer::commit`] refuses it for. The consumer names their bytes
    /// ([`Texture::set_tiled_source`]) and commits.
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::EncoderOpen`].
    pub fn tiled_textures_without_source(&self) -> Result<Vec<Texture>, Error> {
        self.building(|building| {
            let mut unfed: Vec<Texture> = Vec::new();
            for texture in building.unfed() {
                if !unfed.iter().any(|listed| listed.fed_with(texture)) {
                    unfed.push(Texture::again(texture, &building.device));
                }
            }
            Ok(unfed)
        })
    }

    /// `commit`: hands the command buffer to the submit thread and returns. Where nothing is held,
    /// submission follows the device's commit order, and whatever is ready goes in one
    /// `vkQueueSubmit2`. A commit after a loss ends at once with
    /// [`CommandBufferError::DeviceLost`].
    ///
    /// Its commands end before it takes the device's work lock. A commit refused after their end
    /// ([`Error::Quiesced`], or what making its copy-in or its upload of the commands the CPU encoded
    /// ([`IndirectRenderCommand`](crate::IndirectRenderCommand)), or recording an execution it left of
    /// dispatches encoded since
    /// ([`Metrics::indirect_deferred_executions`](crate::Metrics::indirect_deferred_executions)),
    /// returns) leaves it refusing encoder calls as a committed command buffer does, and a commit
    /// again submits it as it is.
    ///
    /// Such an execution that is refused for what the program encoded fails no commit: it is
    /// dropped, the rest runs, and [`take_refused_executions`](Self::take_refused_executions)
    /// answers its error. One that fails otherwise does ([`Error::Vulkan`], [`Error::Limit`] of the
    /// memory's limits, and [`Error::StageUnfilled`], after whose fill the commit is made again).
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::EncoderOpen`]; [`Refusal::TiledTextureSource`] while
    /// a tiled texture its encoders name was never given bytes
    /// ([`Device::new_tiled_texture`](crate::Device::new_tiled_texture)), which leaves it as it
    /// was: it encodes on, and a commit after the naming goes; [`Error::Quiesced`];
    /// [`Error::Vulkan`] where ending the last segment's commands fails.
    pub fn commit(&self) -> Result<(), Error> {
        // Out of its state until it is committed or sealed: an encoder call or a second commit
        // meanwhile is refused as one after the commit is.
        let (mut building, sealed) = {
            let mut state = self.state();
            if state.encoding {
                return Err(Error::Refused(Refusal::EncoderOpen));
            }
            if (state.building.as_ref()).is_some_and(|building| building.unfed().next().is_some()) {
                return Err(Error::Refused(Refusal::TiledTextureSource {
                    cause: TiledSourceCause::Never,
                }));
            }
            let building = (state.building.take()).ok_or(Error::Refused(Refusal::Committed))?;
            (building, state.sealed)
        };
        // Its commands end here, off the work lock, whose number in the commit order their end
        // does not take; a sealed one's ended already.
        let deferred = !building.deferred.is_empty();
        if !sealed {
            match deferred {
                true => building.resume(),
                false => building.reach(),
            }
            if let Err(error) = building.finish() {
                self.state().building = Some(building);
                return Err(error);
            }
        }
        // The executions it left are recorded with what their commands hold now.
        if deferred {
            let ended = building.ends_failed();
            let (recorded, ran) = deferred::record(self, building);
            building = recorded;
            if let Err(error) = ended.and(ran) {
                self.seal(building);
                return Err(error);
            }
            building.reach();
        }
        if deferred || !sealed {
            building.list_handed();
        }
        // The core, not a handle: the command buffer gives its handle up before another thread
        // can complete it, so a handler that drops the consumer's last handle ends the device on
        // the reaper, never in this call.
        let core = Arc::clone(building.device.core());
        // What the CPU set of indirect command buffers' commands goes in this commit's upload.
        if let Some(indirect) = &core.indirect {
            match indirect.encoded.upload(&core) {
                Ok(()) | Err(Error::Quiesced) => {}
                Err(error) => {
                    self.seal(building);
                    return Err(error);
                }
            }
        }
        let began = crate::host_time();
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (core.work.counting).store(true, std::sync::atomic::Ordering::SeqCst);
        let work = core.work.lock();
        core.counters
            .commit_lock_wait(crate::host_time().saturating_sub(began));
        if work.closed() {
            drop(work);
            self.seal(building);
            return Err(Error::Quiesced);
        }
        // With commands or none, it captures the ranges named and not yet taken of the Managed
        // buffers its encoders name, at its number in the commit order (`crate::capture`). A
        // commit that fails after its capture leaves the copy-in at that number.
        let mut work = match work.lost() {
            true => work,
            false => {
                building.wrote_named();
                let names = capture::Names::of(&building.gpu.kept);
                let by_address = match (building.gpu.writes_unbound, building.gpu.unbound) {
                    (true, _) => ByAddress::Writes,
                    (false, true) => ByAddress::Reads,
                    (false, false) => ByAddress::Nothing,
                };
                match core.work.capture(&core, work, &names, by_address) {
                    Ok(work) => work,
                    Err(error) => {
                        self.seal(building);
                        return Err(error);
                    }
                }
            }
        };
        let mut state = self.state();
        (building.device.core().counters).add(&mut building.tally);
        let Building {
            device,
            gpu,
            started,
            stamps,
            presents,
            acquires,
            uncommitted,
            ..
        } = *building;
        if started && stamps.is_none() {
            self.inner.queue.unmeasured();
        }
        let handlers = (state.handlers.take()).expect("a command buffer not yet committed");
        state.times.kernel_start = times::host_time();
        // Its drawables are presented: the presentation engine's once it has run.
        for (drawable, _, generation) in &presents {
            drawable.presented(*generation);
        }
        let seq = work.seq();
        // What is given back from now waits for this command buffer where it may reach past what
        // it keeps (`crate::reaching`).
        core.pool
            .committed(seq, gpu.unbound, state.times.kernel_start);
        core.submit_calls.committed(gpu.recorder.is_some());
        let pending = Pending {
            seq,
            next: 0,
            value: 0,
            gpu,
            handlers,
            stamps,
            withdrawn: None,
            error: state.ended,
            held: None,
            out: false,
            committed: state.times.kernel_start,
            since: Since::default(),
            uncommitted,
        };
        state.status = CommandBufferStatus::Committed;
        // Where the Shared type is not host-coherent, what it may write is settled before the host
        // sees its progress (`crate::coherence`).
        if let Some(coherence) = &core.coherence {
            for reach in pending.gpu.reaches() {
                coherence.committed(reach, Arc::as_ptr(&self.inner) as usize);
            }
        }
        // One that runs: written into its queue's record for the fault report, under the work
        // lock the report reads under.
        if !work.lost() && pending.error.is_none() {
            let tag = self.inner.tag.load(Relaxed);
            let at = state.times.kernel_start;
            state.recent = (self.inner.queue.recent).committed(tag, at, &self.inner.binds);
        }
        drop(state);
        // The textures' handles of the device go while the command buffer's own lives, so none of
        // them is the last; the command buffer keeps the textures without one.
        drop((presents, acquires));
        // Where it is the last handle, the device ends below, once no lock is held.
        let last = device.release();
        // One ended while enqueued retires behind its queue's work held or in flight. On a lost
        // device the submit thread ends it, as it ends everything it holds. It takes it under the
        // lock that found the device not closed, so ahead of any stop: a stopped submit thread
        // ends what it holds before it stops the completion thread, which retires it.
        work.commit(&self.inner, pending);
        core.work.wake(work);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        crate::encoded::at(&core.work.commit_let_go);
        drop(core);
        drop(last);
        Ok(())
    }

    /// No Metal counterpart: commits it with none of its commands, for a consumer whose
    /// [`commit`](Self::commit) failed. It ends with [`CommandBufferError::NotRun`] in its place in
    /// its queue, the one it was enqueued at or the queue's end, behind the work before it: its
    /// scheduled and its completed handlers run there, the waits for it return, and it gives its
    /// place up, so that nothing behind it waits for a commit that does not come. It signals none of
    /// its events, and the drawables it presents stay acquired, as of one dropped uncommitted. The
    /// queue's other command buffers are left alone, which
    /// [`abandon`](crate::CommandQueue::abandon) does not do. A place at the queue's end is taken as
    /// it is called, so another command buffer committed since the failed commit is ahead of it.
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::EncoderOpen`]; [`Error::Quiesced`], which leaves it as
    /// it was.
    pub fn give_up(&self) -> Result<(), Error> {
        let building = {
            let mut state = self.state();
            if state.encoding {
                return Err(Error::Refused(Refusal::EncoderOpen));
            }
            (state.building.take()).ok_or(Error::Refused(Refusal::Committed))?
        };
        let core = Arc::clone(building.device.core());
        let mut work = core.work.lock();
        if work.closed() {
            drop(work);
            self.state().building = Some(building);
            return Err(Error::Quiesced);
        }
        // What its drop would give back, but for its place, which its retirement does.
        let (device, gpu, used, stamps, dropped) = building.emptied();
        let mut state = self.state();
        let handlers = (state.handlers.take()).expect("a command buffer not yet committed");
        state.times.kernel_start = times::host_time();
        let seq = work.seq();
        core.pool.committed(seq, false, state.times.kernel_start);
        core.submit_calls.committed(false);
        let pending = Pending {
            seq,
            next: 0,
            value: 0,
            gpu,
            handlers,
            stamps: None,
            withdrawn: None,
            error: Some(state.ended.unwrap_or(CommandBufferError::NotRun)),
            held: None,
            out: false,
            committed: state.times.kernel_start,
            since: Since::default(),
            uncommitted: None,
        };
        state.status = CommandBufferStatus::Committed;
        drop(state);
        let last = device.release();
        work.commit(&self.inner, pending);
        core.work.wake(work);
        if dropped {
            core.pool.nudge();
        }
        used.give_back(&core);
        if let Some(pair) = stamps {
            core.stamps.give_back(pair);
        }
        drop(core);
        drop(last);
        Ok(())
    }

    /// A commit that failed after its commands ended: `building` goes back to its state, sealed
    /// ([`CbState::sealed`]), for its drop to give back or a commit again to submit.
    fn seal(&self, building: Box<Building>) {
        let mut state = self.state();
        state.building = Some(building);
        state.sealed = true;
    }

    /// `waitUntilScheduled`: returns once the command buffer is scheduled and its scheduled
    /// handlers ([`add_scheduled_handler`](Self::add_scheduled_handler)) have returned, or once it
    /// has completed or ended. Apple's page for the method names both events, the second being
    /// that "The command buffer invokes all the completion handlers your app submits with
    /// addScheduledHandler(_:)". Its status reads [`CommandBufferStatus::Scheduled`] inside its
    /// scheduled handlers, before this returns. It sends nothing: a command buffer held in a group
    /// or for room is scheduled already, and one that presents a drawable
    /// ([`present_drawable`](Self::present_drawable)) is scheduled once its submission has passed
    /// `vkQueueSubmit2`. In a scheduled or a completed handler of another queue, or a listener, it
    /// waits as elsewhere.
    ///
    /// Err: [`Refusal::WaitOnOwnThread`] in a handler of its own queue where its scheduled handlers
    /// have not run, its own among them: they run once that handler returned, and Metal's call
    /// never returns; and there in any submitted handler of the device's.
    pub fn wait_until_scheduled(&self) -> Result<(), Error> {
        let ran = |state: &CbState| {
            let status = state.status;
            state.scheduled_ran
                || matches!(
                    status,
                    CommandBufferStatus::Completed | CommandBufferStatus::Error
                )
        };
        if ran(&self.state()) {
            return Ok(());
        }
        if complete::inside_one_of(&self.inner.queue) || self.on_submit_thread() {
            return Err(Error::Refused(Refusal::WaitOnOwnThread));
        }
        complete::waits_inside();
        let mut state = self.state();
        while !ran(&state) {
            state.schedule_waiters += 1;
            state = self
                .inner
                .scheduled
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            state.schedule_waiters -= 1;
        }
        Ok(())
    }

    /// `waitUntilCompleted`: returns once the command buffer has completed or ended and its
    /// handlers have run. A command buffer held in a group goes at once, as
    /// [`CommandQueue::send_now`](crate::CommandQueue::send_now) sends it. In a handler of its own
    /// queue: at once for one completed or ended, its own handler's command buffer among them,
    /// where Metal's call never returns (Metal's wait is for the command buffer's completion
    /// handlers too, the one it is called from among them); so in a submitted handler of any queue
    /// of the device's. Elsewhere, a scheduled or a completed handler of another queue
    /// and a listener included, it waits for the command buffer's completed handlers to return, as
    /// Metal's does: on an Apple M3 Max (macOS 27.0.1), a thread that held a lock across the commit
    /// and `waitUntilCompleted`, with the command buffer's completed handler taking that lock, did
    /// not return within 10 s, and the same program without the handler's lock ended in 15 to 69
    /// ms. A handler of its queue that runs before them and waits for a lock this call's thread
    /// holds never lets the call return.
    ///
    /// Err: [`Refusal::WaitOnOwnThread`] in a handler of its own queue, or a submitted handler of
    /// the device's, for one not yet completed or ended, which it is once that handler returned.
    pub fn wait_until_completed(&self) -> Result<(), Error> {
        if complete::inside_one_of(&self.inner.queue) || self.on_submit_thread() {
            return match self.status() {
                CommandBufferStatus::Completed | CommandBufferStatus::Error => Ok(()),
                _ => Err(Error::Refused(Refusal::WaitOnOwnThread)),
            };
        }
        self.send();
        if self.state().finished {
            return Ok(());
        }
        complete::waits_inside();
        let mut state = self.state();
        while !state.finished {
            state.completion_waiters += 1;
            state = self
                .inner
                .finished
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            state.completion_waiters -= 1;
        }
        Ok(())
    }

    /// Whether this thread is its device's submit thread, in a submitted handler.
    fn on_submit_thread(&self) -> bool {
        (self.inner.queue.core()).is_some_and(|core| crate::device::on_submit_thread(&core))
    }

    /// Before a host wait for it: where the command buffer is committed and not yet submitted,
    /// its group goes at once (`Work::send`).
    pub(crate) fn send(&self) {
        if !matches!(
            self.status(),
            CommandBufferStatus::Committed | CommandBufferStatus::Scheduled
        ) {
            return;
        }
        if let Some(core) = self.inner.queue.core() {
            core.work.send(&self.inner);
        }
    }

    /// Its queue.
    pub(crate) fn queue(&self) -> &Arc<QueueInner> {
        &self.inner.queue
    }

    /// No Metal counterpart: the consumer's tag for the command buffer, which a lost device's fault
    /// report names it by ([`DeviceFault::recent`](crate::DeviceFault::recent)), read at its
    /// commit; 0 until given. Metal's nearest is `label`, a string that names a command buffer
    /// to tools. A tag changes no behaviour: it is only reported. Clones share it.
    pub fn set_tag(&self, tag: u64) {
        self.inner.tag.store(tag, Relaxed);
    }

    /// No Metal counterpart: the tag [`CommandBuffer::set_tag`] last gave the command buffer, or
    /// any of its clones, 0 until given. Metal's nearest is reading `label`. A read changes
    /// nothing.
    pub fn tag(&self) -> u64 {
        self.inner.tag.load(Relaxed)
    }

    /// Its open encoder set the pipeline state tagged `tag`, a render one where `render`
    /// (`crate::fault::Binds`).
    pub(crate) fn bound(&self, tag: u64, render: bool) {
        self.inner.binds.set(tag, render);
    }

    /// Whether the command buffer is `queue`'s.
    pub(crate) fn is_of(&self, queue: &QueueInner) -> bool {
        self.inner.queue.is(queue)
    }

    /// The threads still waiting on this buffer and the notifications made to date.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn wait_counts(&self) -> (usize, usize) {
        let state = self.state();
        (
            state.schedule_waiters + state.completion_waiters,
            state.notifications,
        )
    }

    /// `status`.
    pub fn status(&self) -> CommandBufferStatus {
        self.state().status
    }

    /// Whether the GPU has passed the command buffer's end, which can be before its status reads
    /// completed: that waits for the completion thread, which may still be inside a handler of an
    /// earlier command buffer. True once every segment of it was submitted and the last one's
    /// submission completed, and once it is [`Completed`](CommandBufferStatus::Completed) or ended
    /// with an error; it stays true. False while any of it is not submitted: before its commit,
    /// behind an event it waits for, or held in its queue. One with nothing for the GPU ends where
    /// the work ahead of it in its queue does, and answers as its status does where none is in
    /// flight, as every one does once its device is lost. It waits for nothing, sends nothing and
    /// runs no handler; any thread may ask, inside a handler too. A call that answers false may ask
    /// the driver once, by a host wait of no time.
    ///
    /// Once it answers true, the host may read what the command buffer's commands wrote to Shared
    /// memory, its copies back included, with the same limit as at its completion: where the device's
    /// Shared memory is not host-coherent, a write through an address alone, with no binding and no
    /// `use_resource` declaration of its buffer, is not covered. There the first call that finds the
    /// end passed flushes and invalidates what the command buffer may write, as its completion does,
    /// and no call returns true before that is done.
    ///
    /// No Metal counterpart: Metal shows a command buffer's end by `MTLCommandBufferStatusCompleted`
    /// alone. It is for a host that answers a guest's fence before the completed handlers run.
    pub fn reached_end(&self) -> bool {
        let inner = &*self.inner;
        let end = inner.end.load(Ordering::Acquire);
        let ended = [CommandBufferStatus::Completed, CommandBufferStatus::Error];
        if end == END_SEEN || ended.contains(&self.status()) {
            return true;
        }
        let Some(core) = inner.queue.core() else {
            return false;
        };
        if end == 0 || !core.done.passed(&core, end) {
            return false;
        }
        match &core.coherence {
            Some(coherence) => coherence.end_seen(&core, inner),
            None => inner.end.store(END_SEEN, Ordering::Release),
        }
        true
    }

    /// `error`: set when [`status`](Self::status) is [`CommandBufferStatus::Error`].
    pub fn error(&self) -> Option<CommandBufferError> {
        self.state().error
    }

    /// `kernelStartTime`, in nanoseconds of [`host_time`](crate::host_time) where Metal gives
    /// seconds: the host time at the commit, or the kernel end time of its queue's command buffer
    /// before it where that is later, since Metal begins scheduling a queue's command buffer once
    /// the one before it is scheduled. 0 until [`kernel_end_time`](Self::kernel_end_time) is set:
    /// Metal shows neither before both, one that waits for an event included.
    pub fn kernel_start_time(&self) -> u64 {
        let times = &self.state().times;
        match times.kernel_end {
            0 => 0,
            _ => times.kernel_start,
        }
    }

    /// `kernelEndTime`, in nanoseconds of [`host_time`](crate::host_time) where Metal gives
    /// seconds: the host time at which it was scheduled, its last segment joining a submission, or
    /// for one that presents a drawable, just before the `vkQueueSubmit2` calls that schedule it; 0
    /// before then, and for one that ended without being scheduled. Where it has GPU times, never
    /// later than its [`gpu_end_time`](Self::gpu_end_time), nor than its
    /// [`gpu_start_time`](Self::gpu_start_time) but where an event's wait or signal, or a texture
    /// placed over heap memory they used, parts its commands: the first of those may run before
    /// the last are scheduled, as an Apple M3 Max runs the ones before an event's wait.
    pub fn kernel_end_time(&self) -> u64 {
        self.state().times.kernel_end
    }

    /// `GPUStartTime`, in nanoseconds of [`host_time`](crate::host_time) where Metal gives seconds:
    /// the timestamp written where its first commands began, placed on the host clock by the
    /// device's last pairing of its clock with the host's, never later than the completion the
    /// runtime observed and never earlier than [`kernel_start_time`](Self::kernel_start_time),
    /// before which none of its work goes to the GPU, nor than
    /// [`kernel_end_time`](Self::kernel_end_time) where nothing parts its commands. A device with
    /// clock calibration pairs by reading both clocks together (`vkGetCalibratedTimestampsKHR`, or
    /// the EXT's, as the device starts and again at a completion once 100 ms have passed since the
    /// last). A device without it pairs by the completion: the latest end timestamp of the command
    /// buffers the runtime saw complete together, at the host time it saw them, taken at the first
    /// completion and again at a completion once 100 ms have passed. Where Metal reports the moment
    /// the GPU began, such a device reports one later by up to the time the runtime took to see a
    /// completion. On either, two command buffers of one queue whose completions the runtime saw
    /// apart can be reported overlapping, or a later one starting before an earlier one's end or
    /// start, though the GPU ran them in turn, by up to the difference of two completions'
    /// latencies without clock calibration, and by up to the calibration's error with it (the
    /// runtime's known gaps). 0 until it completes; for one that ended with an error, its run's
    /// times where the GPU ran it, as Metal reports them for such a command buffer, and 0 where no
    /// timestamp was read (the device lost, out of memory, or it ended before its work was
    /// submitted). One whose segments hold no commands, no event wait and no event signal writes no
    /// timestamp: where it completed or ended
    /// [`InvalidResource`](CommandBufferError::InvalidResource), its start and end are one time,
    /// the latest GPU end of its queue's command buffers before it, or its kernel end where that is
    /// later, as Metal reports for a command buffer that does no work.
    pub fn gpu_start_time(&self) -> u64 {
        self.state().times.gpu_start
    }

    /// `GPUEndTime`, in nanoseconds of [`host_time`](crate::host_time) where Metal gives seconds:
    /// the timestamp written as the last command of its last segment, after the copies back of the
    /// images its commands wrote to their buffers and its end barrier (with the moves of the
    /// drawables it presents), so that from [`gpu_start_time`](Self::gpu_start_time) it spans all
    /// the GPU work done for it. Placed on the host clock by the device's last pairing as
    /// [`gpu_start_time`](Self::gpu_start_time) is, with its differences from Metal's, and never
    /// later than the completion the runtime observed nor earlier than
    /// [`kernel_end_time`](Self::kernel_end_time); their difference is the two timestamps' own span
    /// on every device, but for a span longer than the host time from the earliest its kernel times
    /// let it begin to that completion, which no run between the two takes on the host's clock: its
    /// end is the completion. The uploads and copy-ins the runtime submits ahead of it are not in
    /// it ([`Metrics::runtime_command_buffers`](crate::Metrics::runtime_command_buffers)).
    /// 0 until it completes; for one that ended with an error, its run's end where the GPU ran it,
    /// and 0 where no timestamp was read, as [`gpu_start_time`](Self::gpu_start_time); its start
    /// time for one that writes no timestamp.
    pub fn gpu_end_time(&self) -> u64 {
        self.state().times.gpu_end
    }

    /// For the device tests: how many of its pair of timestamp queries its retirement reset
    /// (`times::recycle`); `None` before it retires, or where it took no pair.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn queries_reset(&self) -> Option<u32> {
        self.state().queries_reset
    }

    /// For the device tests: the timestamp queries of a command buffer still recorded into; `None`
    /// before its first command, or where the device has none free.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stamps_for_test(&self) -> Option<Pair> {
        self.state().open().expect("an open command buffer").stamps
    }

    /// For the device tests: the address of each buffer a commit now would look up among the
    /// Managed ranges named (`crate::capture::Names::addresses`), in the order it looks them up.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn capture_lookups(&self) -> Vec<usize> {
        let mut state = self.state();
        let open = state.open().expect("an open command buffer");
        capture::Names::of(&open.gpu.kept).addresses().collect()
    }

    /// For the device tests: whether the next barrier orders every write of memory, and not
    /// renderings' of images alone ([`Building::wrote_memory`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn orders_memory(&self) -> bool {
        self.building(|building| {
            building.settle_pass();
            Ok(building.unordered.is_memory())
        })
        .expect("a command buffer that records")
    }

    /// For the device tests: whether a stage before the fragments, a kernel or a copy still has to
    /// wait for a rendering the fragment stages wait for already (`crate::unordered`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn waits(&self) -> bool {
        self.building(|building| {
            building.settle_pass();
            Ok(building.unordered.waits())
        })
        .expect("a command buffer that records")
    }

    /// For the device tests: records commands into the current segment with `f`, and keeps each
    /// buffer's block until the command buffer retires. The command buffer is to dispatch nothing
    /// after them: a barrier between dispatches orders only the dispatches before it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn record_for_test(
        &self,
        buffers: &[&crate::Buffer],
        f: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), Error> {
        self.building(|building| {
            let command = building.command(Reach::Commands)?;
            // What a test records may write anything the host reads.
            building.wrote_host();
            f(&building.device.core().device, command);
            for buffer in buffers {
                building.keep(buffer);
                building.wrote_buffer(*buffer);
            }
            Ok(())
        })
    }

    /// For the device tests: the device's metrics with what this command buffer counted so far
    /// among them, which otherwise joins them as it commits.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn metrics_for_test(&self) -> crate::Metrics {
        self.building(|building| {
            let counters = &building.device.core().counters;
            counters.add(&mut building.tally);
            Ok(counters.metrics())
        })
        .expect("a command buffer that records")
    }

    /// For the device tests: whether it holds Shared memory's coherence state as it records
    /// (`crate::coherence`), which only a device whose Shared type is not host-coherent builds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn holds_coherence_for_test(&self) -> Result<bool, Error> {
        self.building(|building| Ok(building.gpu.coherence.is_some()))
    }

    /// For the device tests: how many dynamic states its current `VkCommandBuffer` holds
    /// ([`Dynamic::held`]), with no encoder open.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn dynamic_held_for_test(&self) -> usize {
        let mut state = self.state();
        let building = state.open().expect("no encoder open");
        building.gpu.dynamic.held()
    }

    /// For the device tests: each line width it recorded, in order, with no encoder open.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn line_widths_for_test(&self) -> Vec<f32> {
        let mut state = self.state();
        let building = state.open().expect("no encoder open");
        building.gpu.dynamic.line_widths.clone()
    }

    /// For the device tests: each restart index it recorded, in order, with no encoder open.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn restarts_for_test(&self) -> Vec<u32> {
        let mut state = self.state();
        let building = state.open().expect("no encoder open");
        building.restarts.clone()
    }

    /// For the device tests: whether its current `VkCommandBuffer` holds depth bias enabled, none
    /// where it holds neither, with no encoder open.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn depth_biased_for_test(&self) -> Option<bool> {
        let mut state = self.state();
        let building = state.open().expect("no encoder open");
        building.gpu.dynamic.biased
    }

    /// For the device tests: what it recorded of the attachment feedback loop's enable, its draws
    /// and its renderings' ends so far, in order, that of one left open among them
    /// (`crate::joined`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn loop_log_for_test(&self) -> Vec<LoopEvent> {
        self.building(|building| {
            building.settle_pass();
            Ok(building.loop_log.clone())
        })
        .expect("a command buffer that records")
    }

    /// For the device tests: the draws it recorded so far through what the last one left
    /// (`RenderCommandEncoder::draw_again`), with no encoder open.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn draws_again_for_test(&self) -> u64 {
        (self.building(|building| Ok(building.draws_again))).expect("a command buffer that records")
    }

    /// For the device tests: the Vulkan command buffers its commands so far are in, with no encoder
    /// open.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn vulkan_command_buffers_for_test(&self) -> usize {
        let held = |segment: &Segment| segment.before.len() + segment.command.iter().len();
        (self.building(|building| Ok(building.gpu.segments.iter().map(held).sum())))
            .expect("a command buffer that records")
    }

    /// For the device tests: whether its commands so far may read, and may reach for any use, what
    /// no bound slot names, with no encoder open.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn unbound_for_test(&self) -> [bool; 2] {
        self.building(|building| Ok([building.reads_unbound, building.gpu.unbound]))
            .expect("a command buffer that records")
    }

    /// For the device tests: what its commands so far counted ([`Tally::counts`]), with no encoder
    /// open.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn counts_for_test(&self) -> Vec<(usize, u64)> {
        (self.building(|building| Ok(building.tally.counts())))
            .expect("a command buffer that records")
    }

    /// For the device tests: the number its last segment began with ([`Building::numbers`]), with no
    /// encoder open.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn segment_number_for_test(&self) -> u64 {
        (self.building(|building| Ok(building.numbers()[0])))
            .expect("a command buffer that records")
    }

    /// For the device tests: what each of its segments lists so far for its hand-over of memory
    /// another API shares ([`Segment::handed`]), in order: none before its commit lists them.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn handed_for_test(&self) -> Vec<usize> {
        let state = self.state();
        let building = (state.building.as_deref()).expect("a command buffer not yet committed");
        (building.gpu.segments.iter())
            .map(|segment| segment.handed.len())
            .collect()
    }

    /// For the device tests: the notes its encoder calls made so far of memory another API
    /// shares, which its commit lists and clears ([`ByKind::handed`](crate::kept::ByKind::handed)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn notes_for_test(&self) -> usize {
        let state = self.state();
        let building = (state.building.as_deref()).expect("a command buffer not yet committed");
        building.gpu.kept.handed.len()
    }

    /// For the device tests: whether a command of it so far left a mark of a heap placement
    /// (`crate::alias::Marks`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn has_alias_marks_for_test(&self) -> bool {
        let state = self.state();
        let building = state
            .building
            .as_deref()
            .expect("a command buffer not yet committed");
        building.marks.is_some()
    }

    /// For the device tests: the checks of heap placements at the head of each of its segments
    /// so far (`crate::alias`), in order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn alias_checks_for_test(&self) -> Vec<usize> {
        let state = self.state();
        let building = (state.building.as_deref()).expect("a command buffer not yet committed");
        (building.gpu.segments.iter())
            .map(|segment| segment.aliased.as_ref().map_or(0, |part| part.checks()))
            .collect()
    }

    /// For the device tests: what each of its segments so far notes of its writes for the textures
    /// over a buffer (`Overs::standing`), in order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn overs_for_test(&self) -> Vec<(bool, bool, usize)> {
        let state = self.state();
        let building = (state.building.as_deref()).expect("a command buffer not yet committed");
        (building.gpu.segments.iter())
            .map(|segment| segment.overs.standing())
            .collect()
    }

    /// For the device tests: how many heap placements its commands so far marked (`crate::alias`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn alias_marks_for_test(&self) -> usize {
        let state = self.state();
        let building = (state.building.as_deref()).expect("a command buffer not yet committed");
        building.marks.as_ref().map_or(0, |marks| marks.count())
    }

    /// For the device tests: how many resources in memory another API shares each of its segments
    /// so far hands over (`crate::handed`), in order, listed as its commit lists them.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn handed_over_for_test(&self) -> Vec<usize> {
        let mut state = self.state();
        let building = (state.building.as_deref_mut()).expect("a command buffer not yet committed");
        building.list_handed();
        (building.gpu.segments.iter())
            .map(|segment| segment.handed.len())
            .collect()
    }

    /// For the device tests: keeps `textures` and `states` until the command buffer retires, as
    /// an encoder that binds them does.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn keep_for_test(
        &self,
        textures: &[&Texture],
        states: &[&SamplerState],
    ) -> Result<(), Error> {
        self.building(|building| {
            for texture in textures {
                building.keep_texture(texture);
            }
            for state in states {
                // SAFETY: the borrow is let go at once, unused.
                let _ = unsafe { building.lend_sampler(state) };
            }
            Ok(())
        })
    }
}

impl Building {
    /// Err: [`Refusal::OtherDevice`] for another device's event.
    fn check(&self, event: &Event) -> Result<(), Error> {
        if event.inner().is_of(self.device.core()) {
            Ok(())
        } else {
            Err(Error::Refused(Refusal::OtherDevice))
        }
    }

    pub(crate) fn last(&mut self) -> &mut Segment {
        let segments = &mut self.gpu.segments;
        let last = segments.len() - 1;
        &mut segments[last]
    }

    /// At commit, ahead of its capture: where a command may write through something other than its
    /// bound slots, it may write each Managed buffer the encoders named, whose device copy notes it
    /// ([`wrote_buffer`](Self::wrote_buffer)). Metal's contract has a resource written through an
    /// address declared by `useResource:`, which names it.
    fn wrote_named(&self) {
        let kept = &self.gpu.kept;
        if !self.gpu.writes_unbound || kept.managed.is_empty() {
            return;
        }
        let over = kept.textures.iter().filter_map(TextureObject::over_buffer);
        for buffer in kept.buffers.iter().chain(over) {
            if let Some(copy) = buffer.held().1 {
                copy.note_written();
            }
        }
    }

    /// At commit, before its commands end: what it reaches of Shared memory, where the Shared type
    /// is not host-coherent; no command is recorded after it but its end's (`crate::coherence`).
    fn reach(&mut self) {
        let gpu = &mut self.gpu;
        if let Some(held) = &mut gpu.coherence {
            let reach = Ranges::of(&gpu.kept, held, gpu.writes_unbound);
            held.reach = reach.map(Arc::new);
        }
    }

    /// At commit: ends the last segment with the end timestamp as its last command, after the
    /// copies back of the images its commands wrote and its end barrier (`close`), so the
    /// command buffer's two timestamps span all the GPU work done for it; a command buffer begun
    /// for it where the segment has none. Nothing where the command buffer has nothing for the
    /// GPU, and no timestamp where it runs untimed.
    /// A command buffer that presents drawables records the moves of their images to the present
    /// layout in its last segment's end barrier, a command buffer begun for them where the
    /// segment has none, and the segment signals their semaphores.
    fn finish(&mut self) -> Result<(), Error> {
        self.ends_failed()?;
        // The synchronizes it ends in go into the open command buffer of its last segment as the
        // submit thread ends it (`close`), but ahead of the moves of drawables it presents.
        if let Some(late) = &self.gpu.late {
            let command = late.command;
            match self.presents.is_empty() {
                true => self.last().command = Some(command),
                false => self.resume(),
            }
        }
        if self.nothing_for_gpu() {
            return Ok(());
        }
        if self.last().command.is_none() {
            if self.started && self.stamps.is_none() && self.presents.is_empty() {
                return self.close(&[], None);
            }
            self.begin()?;
        }
        let moves: Vec<vk::ImageMemoryBarrier2<'static>> = (self.presents.iter())
            .map(|(drawable, _, _)| drawable.present_barrier())
            .collect();
        let ready: Vec<vk::Semaphore> = self.presents.iter().map(|&(_, ready, _)| ready).collect();
        self.last().binary = ready;
        let end = self.stamps;
        self.close(&moves, end)
    }

    /// Err: the first failed end of a command buffer of it ([`end_error`](Self::end_error)).
    fn ends_failed(&self) -> Result<(), Error> {
        match self.end_error {
            None => Ok(()),
            Some(result) => Err(Error::Vulkan {
                call: "vkEndCommandBuffer",
                result,
            }),
        }
    }

    /// Nothing for the GPU: no segment holds commands, a wait or a signal, and no drawable is
    /// presented.
    fn nothing_for_gpu(&self) -> bool {
        self.gpu.is_empty() && self.presents.is_empty()
    }

    /// Begins the last segment's command buffer. The command buffer's first takes its pair of
    /// timestamp queries from the device's pools and begins with the start timestamp, or, where
    /// it gets none or asks for none, counts it untimed.
    fn begin(&mut self) -> Result<vk::CommandBuffer, Error> {
        let command = self.next_command()?;
        if !self.started {
            self.started = true;
            let core = self.device.core();
            self.stamps = (self.timed)
                .then(|| core.stamps.take(&core.device, &core.counters))
                .flatten();
            match self.stamps {
                Some(pair) => times::write_start(&core.device, command, pair.pool, pair.first),
                None => self.tally.count(Metric::UntimedCommandBuffers),
            }
        }
        self.start_primary(command);
        Ok(command)
    }

    /// `command`, begun, is the last segment's command buffer: nothing is owed or bound in it yet.
    fn start_primary(&mut self, command: vk::CommandBuffer) {
        self.last().command = Some(command);
        // The barrier that ended the command buffer before it ordered every earlier command.
        self.unordered.begin();
        self.forget_bindings();
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.loop_log.push(LoopEvent::Begin);
    }

    /// The recorder's next command buffer, begun, the recorder taken where the recording has none
    /// yet.
    pub(crate) fn next_command(&mut self) -> Result<vk::CommandBuffer, Error> {
        let core = self.device.core();
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            let ordering = Ordering::Relaxed;
            let fail = |left: u32| left.checked_sub(1);
            if core
                .stands
                .fail_begins
                .try_update(ordering, ordering, fail)
                .is_ok()
            {
                return Err(Error::Vulkan {
                    call: "vkBeginCommandBuffer",
                    result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                });
            }
        }
        let recorder = match self.gpu.recorder.take() {
            Some(recorder) => recorder,
            None => {
                let recorder = core.recorders.take(core)?;
                core.submit_calls.records();
                recorder
            }
        };
        self.gpu.recorder.insert(recorder).next(core)
    }

    /// The pair of timestamp queries of the command buffer, while its last segment is the first
    /// with commands.
    pub(crate) fn first_stamps(&mut self) -> Option<&mut Pair> {
        let earlier = self.gpu.segments.len() - 1;
        let first = (self.gpu.segments[..earlier].iter()).all(|segment| segment.command.is_none());
        self.stamps.as_mut().filter(|_| first)
    }

    /// What the current segment's commands reach, and what the recording keeps.
    pub(crate) fn uses(&mut self) -> (&mut Uses, &mut ByKind) {
        (&mut self.uses, &mut self.gpu.kept)
    }

    /// Whether a command so far may have reached a buffer the recording does not keep.
    pub(crate) fn reaches_past_kept(&self) -> bool {
        self.reads_unbound
            || self.gpu.unbound
            || self.gpu.writes_unbound
            || !self.commands.is_empty()
    }

    /// Start a compatible secondary for a render pass with optional stores. Allocation
    /// failure simply leaves the caller recording inline with the usual stores.
    pub(crate) fn secondary(
        &mut self,
        inheritance: &vk::CommandBufferInheritanceInfo<'_>,
    ) -> Result<Option<vk::CommandBuffer>, Error> {
        let recorder = self.gpu.recorder.as_mut().expect("a primary is recording");
        match record::next_secondary(self.device.core(), recorder, inheritance) {
            Ok(secondary) => {
                self.forget_bindings();
                Ok(Some(secondary))
            }
            Err(Error::Vulkan { result, .. }) if crate::submit::short_of_memory(result) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Return the segment's primary and whether it can execute this secondary. The primary's
    /// bindings are undefined across vkCmdExecuteCommands.
    pub(crate) fn end_secondary(
        &mut self,
        secondary: vk::CommandBuffer,
    ) -> (vk::CommandBuffer, bool) {
        let primary = self.last().command.expect("a secondary has a primary");
        self.forget_bindings();
        let ready = match record::end_secondary(self.device.core(), secondary) {
            Ok(()) => true,
            Err(result) => {
                self.end_error.get_or_insert(result);
                false
            }
        };
        (primary, ready)
    }

    fn forget_bindings(&mut self) {
        self.bound = None;
        self.sized = None;
        self.arrays = false;
        self.views.unbound();
        self.drawn = None;
        self.looped = None;
        self.planes = [false; 2];
        self.pushes_lost();
        self.vertex.clear();
        self.strided = false;
        self.vertex_changes += 1;
        self.index = None;
        self.restarting = None;
        self.indexed = false;
        self.gpu.dynamic.forget();
    }

    /// Ends the last segment's commands, if it has any, `moves` in its end barrier and `end`, the
    /// command buffer's end timestamp where it is the last segment, after that barrier.
    ///
    /// Err: [`Error::Vulkan`] where the end fails, which the commit answers too
    /// ([`end_error`](Self::end_error)).
    ///
    /// One with synchronizes to come at its end stays open: the submit thread ends it
    /// ([`Late::end`]).
    fn close(
        &mut self,
        moves: &[vk::ImageMemoryBarrier2<'static>],
        end: Option<Pair>,
    ) -> Result<(), Error> {
        // The images left in the feedback layout go home in the end barrier. None is a drawable's,
        // whose move it may hold too: a swapchain's image is never in that layout.
        let homes = match self.loops.wait() {
            true => self.loops.home(),
            false => Vec::new(),
        };
        let all;
        let moves = match homes.is_empty() {
            true => moves,
            false => {
                all = [moves, homes.as_slice()].concat();
                all.as_slice()
            }
        };
        self.settle_pass();
        debug_assert!(
            !self.loops.unread(),
            "an image left in the feedback layout as its command buffer ends"
        );
        let core = Arc::clone(self.device.core());
        match self.last().command {
            Some(command) => {
                self.end_ahead()?;
                // The images commands wrote go back to their buffers first (`crate::over`).
                let back = self.last().overs.end();
                if !back.is_empty() {
                    // SAFETY: the command buffer records outside any render pass and keeps each
                    // texture, which holds its buffer, until it retires; each image is in its
                    // home layout between commands.
                    unsafe {
                        over::record_side(
                            &core.device,
                            command,
                            &back,
                            false,
                            Metric::OtherBarriers,
                            &core.counters,
                        )
                    };
                    self.host_written |= back.iter().any(|copy| copy.shared);
                }
                // Its end barrier pays what is owed and starts the hazard sets again.
                self.owed = None;
                if let Some(recorder) = &mut self.gpu.recorder {
                    recorder.hazards.restart(true);
                }
                if let Some(late) = &mut self.gpu.late {
                    let mut named = InlineBarriers::new();
                    let nothing = self.unordered.barriers(&[], &mut named) && named.is_empty();
                    late.behind = !back.is_empty() || !nothing;
                    late.end = end;
                    return Ok(());
                }
                // The host reads what the segment wrote to Shared memory once the command buffer
                // completes, and may read after an event the segment signals.
                let host = self.host_written || !self.last().signals.is_empty();
                self.host_written = false;
                // A segment that wrote renderings' images alone names those (`crate::unordered`). A
                // move to the present layout makes no later command wait, so a barrier with one
                // orders memory; so does one with nothing to name, as a later command still runs
                // after this segment's reads.
                let mut named = InlineBarriers::new();
                let alone = !host
                    && back.is_empty()
                    && moves.is_empty()
                    && self.unordered.barriers(moves, &mut named)
                    && !named.is_empty();
                let (reach, images) = match alone {
                    true => (None, named.as_slice()),
                    false if host => (Some(Reach::Host), moves),
                    false => (Some(Reach::Commands), moves),
                };
                let ended = record::end(&core.device, command, reach, images, end, &core.counters);
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                let ended = {
                    core.stands.segment_ends.fetch_add(1, Ordering::SeqCst);
                    match record::fails(&core.stands.fail_segment_ends) {
                        true => Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
                        false => ended,
                    }
                };
                ended.map_err(|result| self.unended(result))
            }
            None => Ok(()),
        }
    }

    /// Its recording broke off, of `error`, past the call that found it
    /// ([`CommandBuffer::fails`]).
    pub(crate) fn fails(&mut self, error: &Error) {
        let result = match error {
            Error::Vulkan { result, .. } => *result,
            _ => vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        };
        self.end_error.get_or_insert(result);
    }

    /// The end of a command buffer of the last segment failed with `result`: what the commit
    /// answers. The segment holds none of its command buffers any more, so nothing records into
    /// them or ends them again; what a program still encodes goes into others.
    pub(crate) fn unended(&mut self, result: vk::Result) -> Error {
        self.end_error.get_or_insert(result);
        let last = self.last();
        (last.command, last.ahead) = (None, None);
        last.before.clear();
        Error::vulkan("vkEndCommandBuffer")(result)
    }

    /// Presents `presented` at the command buffer's end, and keeps its drawable.
    fn present(&mut self, presented: Presented) {
        self.keep_texture(&presented.0);
        self.presents.push(presented);
    }

    /// Starts a new segment after the last one. What it hands over is listed at the commit
    /// ([`list_handed`](Self::list_handed)).
    fn split(&mut self) -> Result<(), Error> {
        self.resume();
        // A render encoder's pass begins in the next one, for what its attachments ask of a heap:
        // it finds there no image an earlier pass left in the feedback layout.
        if self.loops.passing() {
            self.loops_home();
        }
        self.close(&[], None)?;
        self.advance_segment();
        Ok(())
    }

    /// Starts a new segment after the last one, whose command buffer ended, with nothing of what
    /// that one's commands left ([`split`](Self::split)).
    fn advance_segment(&mut self) {
        // Another queue's work that the signal let go may write those bytes, or read them, before
        // the next segment's: its submission takes what it owes.
        if !self.last().signals.is_empty() {
            self.device_writes.clear();
        }
        self.gpu.segments.push(Segment::default());
        self.begins_segment();
    }

    /// The last segment is another than the one recorded into before, which ended: nothing noted
    /// of that one's commands is this one's.
    fn begins_segment(&mut self) {
        self.shadow_levels = None;
        (self.segment, self.number) = (0, 0);
        self.texture_written = false;
        self.segment_look = self.number_look;
        self.managed_turn = self.managed_turn.wrapping_add(1);
        self.uses = Uses::default();
        self.gpu.kept.ranges.clear();
    }

    /// The rendering of `pass` ended in the last segment, and goes on in a new one, whose command
    /// buffer is `next`, begun: the last segment ends here. What the rendering's attachments and
    /// resolve textures owe the buffers under them goes over to the new one (`crate::over`), which
    /// writes them again, and so does their use of heap placements.
    ///
    /// Err: [`Error::Vulkan`] where the last segment's end fails, which the commit answers too; the
    /// new segment has `next` all the same.
    pub(crate) fn resume_rendering(
        &mut self,
        pass: &crate::pass::Pass,
        next: vk::CommandBuffer,
    ) -> Result<(), Error> {
        let overs = self.last().overs.resume_pass(pass);
        let ended = self.close(&[], None);
        // A command buffer whose end failed is unusable too, so the rendering goes on in `next`.
        self.advance_segment();
        self.last().continues = true;
        self.last().overs = overs;
        self.open()?;
        self.start_primary(next);
        // The rendering's draws are commands nothing lists: a copy between two buffers may not go
        // ahead of them (`crate::joined::Uses`).
        self.uses.counted();
        // An attachment nothing meets yet may meet a texture placed after the draws to come.
        self.heap_uses_moved(crate::render_encoder::attachment_places(pass));
        ended
    }

    /// Ends the segment here and leaves one empty after it, whose place it answers, for commands
    /// [`enter`](Self::enter) records; the next command goes in a segment after both, all three of
    /// one encoder.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    pub(crate) fn leaves_segment(&mut self) -> Result<usize, Error> {
        // The command buffer's first commands write its start timestamp, ahead of the segment left.
        self.current()?;
        self.split()?;
        self.last().continues = true;
        let left = self.gpu.segments.len() - 1;
        self.split()?;
        self.last().continues = true;
        Ok(left)
    }

    /// Leaves one empty after the segment [`leaves_segment`](Self::leaves_segment) left, before any
    /// command goes behind it: its place is the next.
    ///
    /// Err: as [`leaves_segment`](Self::leaves_segment).
    pub(crate) fn leaves_another(&mut self) -> Result<(), Error> {
        self.split()?;
        self.last().continues = true;
        Ok(())
    }

    /// Ends the segment here, where it has commands and executions were left, for them to be
    /// recorded ahead of the next command, which goes in a new one.
    ///
    /// Err: [`Error::Vulkan`] where its commands cannot end.
    pub(crate) fn ends_for_deferred(&mut self) -> Result<(), Error> {
        self.settle_pass();
        self.resume();
        let last = self.last();
        if last.command.is_some() || last.ahead.is_some() {
            self.split()?;
            self.last().continues = true;
        }
        Ok(())
    }

    /// Records into segment `at`, left empty, from here on, until [`leave`](Self::leave) takes the
    /// segments after it back, which this answers. No command buffer records: that of the last
    /// segment ended, or never began.
    pub(crate) fn enter(&mut self, at: usize) -> Vec<Segment> {
        debug_assert!(self.gpu.late.is_none() && self.ahead.is_none());
        let after = self.gpu.segments.split_off(at + 1);
        self.counts_waits();
        self.begins_segment();
        after
    }

    /// Ends the commands recorded since [`enter`](Self::enter), which answered `after`. Where they
    /// failed, by `ran`, the segment is empty again.
    ///
    /// Err: `ran`'s; [`Error::Vulkan`] where they cannot end.
    pub(crate) fn leave(
        &mut self,
        after: Vec<Segment>,
        ran: Result<(), Error>,
    ) -> Result<(), Error> {
        let ended = match ran {
            Ok(()) => self.close(&[], None),
            Err(error) => {
                *self.last() = Segment {
                    continues: true,
                    ..Segment::default()
                };
                self.owed = None;
                self.hazards().restart(true);
                Err(error)
            }
        };
        self.gpu.segments.extend(after);
        self.counts_waits();
        self.begins_segment();
        self.forget_bindings();
        ended
    }

    /// Leaves segment `at`, empty ([`leaves_segment`](Self::leaves_segment)), for what `later` records
    /// once the submit thread reaches it (`crate::later`).
    pub(crate) fn leave_later(&mut self, at: usize, later: Later) {
        self.gpu.segments[at].later = Some(Box::new(later));
    }

    /// Leaves `execution` for the commit, in the order of the segments left.
    pub(crate) fn defer(&mut self, execution: Deferred) {
        let at = (self.deferred).partition_point(|left| left.segment < execution.segment);
        self.deferred.insert(at, execution);
    }

    /// Takes the first of the executions left.
    pub(crate) fn next_deferred(&mut self) -> Option<Deferred> {
        self.deferred.pop_front()
    }

    /// Whether an execution of `commands` was left.
    pub(crate) fn defers(&self, commands: &IndirectCommandBuffer) -> bool {
        (self.deferred.iter()).any(|left| left.execution.commands.is(commands))
    }

    /// Lists what each segment hands over of memory another API shares ([`Segment::handed`])
    /// from what its encoder calls noted ([`ByKind::handed`](crate::kept::ByKind::handed)), once
    /// its commands end at its commit, off the work lock. In order: a segment after one that
    /// signals takes that one's list first, as a resource kept after the signal is kept for the
    /// command that split, and so does one that goes on with the encoder of the one before it
    /// ([`Segment::continues`]); then each resource noted in it, a surface's plane with each living
    /// plane of the surface (`crate::handed::Noted::keep`). The notes go; none is read past here. A
    /// command buffer that noted none pays one length test.
    fn list_handed(&mut self) {
        let Gpu { segments, kept, .. } = &mut *self.gpu;
        if kept.handed.is_empty() {
            return;
        }
        let mut next = 0;
        for at in 0..segments.len() {
            let (before, from) = segments.split_at_mut(at);
            let segment = &mut from[0];
            if let Some(last) =
                (before.last()).filter(|last| segment.continues || !last.signals.is_empty())
            {
                segment.handed.clone_from(&last.handed);
            }
            while let Some((noted, _)) = kept.handed.get(next).filter(|(_, of)| *of == at) {
                noted.keep(&mut segment.handed);
                next += 1;
            }
        }
        kept.handed.clear();
    }

    /// Notes `noted`, a plane's image or a block in memory another API shares, for the current
    /// segment's hand-over ([`Segment::handed`]), once a segment: a pointer that takes no count,
    /// among the recording's notes ([`ByKind::handed`](crate::kept::ByKind::handed)), which the
    /// commit lists ([`list_handed`](Self::list_handed)). No lock and no count; no allocation once
    /// the notes' room, which they keep from one recording to the next, holds them.
    ///
    /// Hold, then note: the command buffer keeps what holds the image (a texture it keeps) or the
    /// block (a texture or a buffer over it, or the block itself, that it keeps) until it retires
    /// or drops, past the note's last use, at its commit; its retirement or drop clears the note.
    fn note_handed(&mut self, noted: Noted) {
        let segment = self.gpu.segments.len() - 1;
        let notes = &mut self.gpu.kept.handed;
        let known = (notes.iter().rev())
            .take_while(|(_, at)| *at == segment)
            .any(|(kept, _)| kept.is(&noted));
        if !known {
            notes.push((noted, segment));
        }
    }

    fn wait(&mut self, event: &Arc<EventInner>, value: u64) -> Result<(), Error> {
        self.resume();
        let last = self.last();
        if last.command.is_some() || !last.signals.is_empty() {
            self.split()?;
        }
        self.last().waits.push((Arc::clone(event), value));
        self.counts_waits();
        // Another queue's commands, or the host's writes, may run before it is over.
        self.marks = None;
        Ok(())
    }

    fn signal(&mut self, event: &Arc<EventInner>, value: u64) {
        let signals = &mut self.last().signals;
        match signals
            .iter_mut()
            .find(|(signalled, _)| Arc::ptr_eq(signalled, event))
        {
            Some((_, highest)) => *highest = (*highest).max(value),
            None => signals.push((Arc::clone(event), value)),
        }
    }

    /// The current segment's command buffer, with the barrier owed recorded first, reaching what
    /// the caller records next (`reach`): a dispatch's, counted as its barrier
    /// ([`Metrics::dispatch_hazard_barriers`](crate::Metrics::dispatch_hazard_barriers)) in its
    /// cause's bucket ([`Owed::metric`]), after which the hazard sets start again. Commands after a
    /// signal go in a new segment.
    pub(crate) fn command(&mut self, reach: Reach) -> Result<vk::CommandBuffer, Error> {
        let command = self.current()?;
        if let Some(owed) = self.owed() {
            let arguments = self.barrier(command, reach, owed.metric());
            self.hazards().restart(arguments);
        }
        self.wrote_memory();
        Ok(command)
    }

    /// [`command`](Self::command) for an indirect dispatch, which the caller records next, with
    /// room for it ([`room_for_indirect`](Self::room_for_indirect)).
    pub(crate) fn indirect_command(&mut self) -> Result<vk::CommandBuffer, Error> {
        self.room_for_indirect(1)?;
        let command = self.command(Reach::Dispatches { indirect: true })?;
        self.last().indirect_dispatches += 1;
        Ok(command)
    }

    /// Room for `more` indirect dispatches in the current segment's Vulkan command buffer, at most
    /// [`INDIRECT_DISPATCHES`] in all: where it has none, the segment goes on in its next. What is
    /// owed, and what the segment's commands marked, stays: only what the Vulkan command buffer had
    /// bound is lost.
    ///
    /// Err: [`Error::Vulkan`] where the next cannot begin, with the current one still recording, or
    /// where the current one's end fails, which the commit answers too.
    pub(crate) fn room_for_indirect(&mut self, more: u32) -> Result<(), Error> {
        match self.last().indirect_dispatches + more > INDIRECT_DISPATCHES {
            true => self.go_on(more),
            false => Ok(()),
        }
    }

    /// Counts a multi-draw whose count a buffer holds in the current segment's Vulkan command
    /// buffer, which the caller records.
    pub(crate) fn count_counted_draw(&mut self) {
        self.last().counted_draws += 1;
    }

    /// Whether the current segment's Vulkan command buffer has room for `draws` more multi-draws
    /// whose counts a buffer holds, at most [`COUNTED_DRAWS`] in all, or outside a rendering, where
    /// the segment ends at no cost to a pass, only where it holds half of them or fewer.
    pub(crate) fn has_room_for_counted(&mut self, draws: u32, rendering: bool) -> bool {
        let held = self.last().counted_draws;
        held + draws <= COUNTED_DRAWS && (rendering || held <= COUNTED_DRAWS / 2)
    }

    #[cold]
    #[inline(never)]
    fn go_on(&mut self, more: u32) -> Result<(), Error> {
        // A segment that signals ends here, and the next one's is empty.
        let command = self.current()?;
        if self.last().indirect_dispatches + more <= INDIRECT_DISPATCHES {
            return Ok(());
        }
        let next = self.next_command()?;
        // SAFETY: the command buffer is the segment's, recording outside any render pass.
        unsafe { self.device.core().device.end_command_buffer(command) }
            .map_err(|result| self.unended(result))?;
        let last = self.last();
        last.before.push(command);
        last.command = Some(next);
        (last.indirect_dispatches, last.counted_draws) = (0, 0);
        self.forget_bindings();
        Ok(())
    }

    /// The barrier owed before the next command, by the first of its causes; `None` where none
    /// is.
    pub(crate) fn owed(&self) -> Option<Owed> {
        self.owed.map(|(cause, _)| cause)
    }

    /// The current segment's command buffer, for commands that record a barrier of their own
    /// first that orders every earlier command before every later one and makes their writes
    /// visible to them: it pays what is owed, and the hazard sets start again.
    pub(crate) fn ordered_command(&mut self) -> Result<vk::CommandBuffer, Error> {
        let command = self.paying_command()?;
        self.wrote_memory();
        Ok(command)
    }

    /// [`ordered_command`](Self::ordered_command), for commands whose barrier is
    /// [`order`](Self::order)'s.
    pub(crate) fn paying_command(&mut self) -> Result<vk::CommandBuffer, Error> {
        let command = self.current()?;
        self.owed = None;
        self.hazards().restart(true);
        Ok(command)
    }

    /// Makes the current segment the next command's, a new one where the last signals, and
    /// begins its command buffer where it has none, what is owed left owed: called before a
    /// command marks what it does in its segment ([`managed_reach`],
    /// [`wrote_texture_managed`]), so the marks are those of the segment that runs it, and a
    /// command buffer that cannot begin fails the command before it marks or takes anything.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    ///
    /// [`managed_reach`]: Self::managed_reach
    /// [`wrote_texture_managed`]: Self::wrote_texture_managed
    pub(crate) fn open_segment(&mut self) -> Result<(), Error> {
        if self.opens_command_buffer() {
            self.open()?;
            self.current()?;
        }
        Ok(())
    }

    /// Makes the current segment the next command's, a new one where the last signals, with no
    /// command buffer begun: before the command asks whether it looks at the heap placements it
    /// uses ([`aliased`](Self::aliased)) and marks them, so they keep the number of the segment
    /// that runs it, and once it looks and ended a segment for it. Where the command opens a
    /// command buffer, the look the device's commands are in is its segment's: read later, it may
    /// be one that began on another thread behind the command's own question.
    ///
    /// Err: [`Error::Vulkan`] where the segment that signals cannot end.
    pub(crate) fn open(&mut self) -> Result<(), Error> {
        if self.opens_command_buffer() {
            // Behind synchronizes not recorded the segment goes on, and keeps its look.
            if self.gpu.late.is_some() {
                self.resume();
                if self.last().signals.is_empty() {
                    return Ok(());
                }
            }
            self.segment_look = self.device.core().heap_ids.look();
            self.number_look = self.segment_look;
            if !self.last().signals.is_empty() {
                self.split()?;
            }
        }
        Ok(())
    }

    /// The current segment's command buffer, begun where it has none, with what is owed left for
    /// the caller to pay ([`owed`](Self::owed)): a dispatch counts its barrier by all of its
    /// causes, and takes the command buffer it records into from [`command`](Self::command).
    /// Commands after a signal go in a new segment. A rendering left open ends first
    /// (`crate::joined`).
    pub(crate) fn current(&mut self) -> Result<vk::CommandBuffer, Error> {
        self.settle_pass();
        if !self.last().signals.is_empty() {
            self.split()?;
        }
        self.uses.counted();
        if let Some(command) = self.last().command {
            return Ok(command);
        }
        match self.gpu.late {
            Some(_) => Ok(self.resumed()),
            None => self.begin(),
        }
    }

    /// Records the synchronizes the current segment ends in so far, as commands follow them, and
    /// gives the segment its command buffer back; nothing where there are none.
    fn resume(&mut self) {
        if self.gpu.late.is_some() {
            self.resumed();
        }
    }

    /// [`resume`](Self::resume), answering the segment's command buffer.
    #[cold]
    #[inline(never)]
    fn resumed(&mut self) -> vk::CommandBuffer {
        let late = (self.gpu.late.take()).expect("synchronizes not recorded");
        // Its own command buffer, not the next command's (`paying_command`): where the segment
        // signals, that one is a new segment's, and the copies would run behind the signal.
        let command = late.command;
        self.last().command = Some(command);
        self.owed = None;
        self.hazards().restart(true);
        let core = Arc::clone(self.device.core());
        self.order(command, &[], Metric::BlitBarriers);
        for (buffer, _) in &late.buffers {
            // SAFETY: the command buffer records outside any render pass and keeps the buffer until
            // it retires.
            unsafe { buffer.copy_back(&core.device, command, 0, buffer.length()) };
        }
        // SAFETY: the command buffer records outside any render pass; no image moves.
        unsafe { crate::blit::close(&core, self, command, &[], None) };
        command
    }

    /// `synchronizeResource:` of the whole of `buffer`, a Managed buffer with a device copy and no
    /// texture over it in an image of its own: its copy waits for the command buffer's next command,
    /// which records it first ([`resume`](Self::resume)), or for its submission, which records it
    /// where something may have written the device copy since the last (`crate::agreed`).
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    pub(crate) fn synchronize(&mut self, buffer: &Buffer) -> Result<(), Error> {
        self.settle_pass();
        // Behind others the segment's command buffer is open, out of its place.
        if self.gpu.late.is_none() || !self.last().signals.is_empty() {
            self.open_segment()?;
        }
        let object = BufferObject::object(buffer);
        let address = <Buffer as Handle>::address_of(object);
        let named = self.gpu.kept.managed.contains(&address);
        self.keep(buffer);
        self.brings_back(buffer, 0, buffer.length());
        if self.gpu.late.is_none() {
            let command = (self.last().command.take()).expect("an open segment records");
            self.gpu.late = Some(Box::new(Late::new(command)));
        }
        let late = self.gpu.late.as_mut().expect("just made");
        if !(late.buffers.iter()).any(|(kept, _)| Arc::ptr_eq(kept, object)) {
            late.buffers.push((Arc::clone(object), named));
        }
        Ok(())
    }

    /// The bytes `[start, start + length)` of `buffer`, a Managed buffer with a device copy, are to
    /// be copied from it into the block of the consumer's bytes, which the host reads
    /// (`crate::coherence`).
    pub(crate) fn brings_back(&mut self, buffer: &Buffer, start: u64, length: u64) {
        let memory = &buffer.held().0.memory;
        self.wrote_host();
        self.note_wrote_shared(Some(memory.id));
        if let Some(held) = self.coherence() {
            held.wrote(coherence::Range::of_block(
                memory,
                buffer.offset() + start,
                length,
                held.atom,
            ));
        }
    }

    /// Records a barrier into `command`, the current segment's, reaching what the caller records
    /// next (`reach`), counted in `cause`, one of the barrier causes, and pays what is owed. The
    /// caller starts the hazard sets again where it has not, with whether the barrier reached
    /// indirect argument reads, which this answers ([`Hazards::restart`]). One that reaches every
    /// later command is [`order`](Self::order)'s.
    pub(crate) fn barrier(
        &mut self,
        command: vk::CommandBuffer,
        reach: Reach,
        cause: Metric,
    ) -> bool {
        // One owed after a render pass or a release reaches every later command, whatever the
        // caller names, and so does the first behind a turn between two textures over the same
        // bytes ([`Unordered::turn`]).
        let reach = match self.owed {
            Some((_, true)) => Reach::Commands,
            _ if self.unordered.turned() => Reach::Commands,
            _ => reach,
        };
        match reach {
            Reach::Commands => {
                self.order(command, &[], cause);
            }
            reach => {
                record::barrier(&self.device.core().device, command, reach);
                self.tally.count(cause);
            }
        }
        let arguments = reach.reaches_indirect();
        if self.owed.is_some() && !arguments {
            self.hazards().paid();
        }
        self.owed = None;
        arguments
    }

    /// Whether the dispatch that places its barrier next may write either of two textures over the
    /// same bytes (`crate::alias::turns`), asked once.
    #[inline(always)]
    pub(crate) fn takes_turn(&mut self) -> bool {
        let turns = self.turns;
        self.turns = false;
        turns
    }

    /// Orders every earlier command before every later one, their writes visible to them, and
    /// makes `moves`, layout changes of images, in one barrier into `command`, the current
    /// segment's, outside any rendering, counted in `cause`, one of the barrier causes. The
    /// barrier names every write of memory only where the commands since the last such one may
    /// have written more than renderings' images (`crate::unordered`), which is the answer; none is
    /// recorded where nothing is unordered and nothing moves.
    pub(crate) fn order(
        &mut self,
        command: vk::CommandBuffer,
        moves: &[vk::ImageMemoryBarrier2<'static>],
        cause: Metric,
    ) -> bool {
        if moves.is_empty() && self.unordered.is_ordered() {
            return false;
        }
        let mut images = InlineBarriers::new();
        let named = self.unordered.barriers(moves, &mut images);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if self.unordered.turned() {
            self.device.core().counters.turned();
        }
        self.unordered.clear();
        self.record_order(command, moves, named.then_some(&images), cause)
    }

    /// [`order`](Self::order), before a rendering and nothing else: where no draw of it so far
    /// reads what an earlier pass wrote before its fragments (`early`), the fragment stages alone
    /// wait (`Unordered::fragment_barriers`), and a later draw that does calls for `order` first
    /// (`Unordered::waits`).
    pub(crate) fn order_rendering(
        &mut self,
        command: vk::CommandBuffer,
        moves: &[vk::ImageMemoryBarrier2<'static>],
        cause: Metric,
        early: bool,
    ) -> bool {
        if moves.is_empty() && self.unordered.is_ordered() {
            return false;
        }
        let mut images = InlineBarriers::new();
        match !early && self.unordered.fragment_barriers(moves, &mut images) {
            true => self.record_order(command, moves, Some(&images), cause),
            false => self.order(command, moves, cause),
        }
    }

    /// Before a rendering in `command`, the current segment's, that shares nothing with the ones
    /// before it: its colour writes wait for theirs, by a barrier that makes nothing visible, so
    /// what is unordered stays so ([`record::colors_after_colors`]).
    pub(crate) fn order_colors(&mut self, command: vk::CommandBuffer) {
        record::colors_after_colors(&self.device.core().device, command);
        self.tally.count(Metric::PassStartBarriers);
        self.unordered.colors_wait();
    }

    /// Before the first mesh draw of a command buffer, outside any rendering of `command`, the
    /// current segment's: the barrier its task stage waits at, where none of all memory was
    /// recorded there yet (`crate::unordered`). What is unordered stays so.
    pub(crate) fn join_tasks(&mut self, command: vk::CommandBuffer) {
        if !self.unordered.joined() {
            record::barrier(&self.device.core().device, command, Reach::Tasks);
            self.tally.count(Metric::OtherBarriers);
            self.unordered.join();
        }
    }

    /// Records the barrier of [`order`](Self::order): `images`, or, where `None`, every write of
    /// memory and `moves`.
    fn record_order(
        &mut self,
        command: vk::CommandBuffer,
        moves: &[vk::ImageMemoryBarrier2<'static>],
        images: Option<&InlineBarriers>,
        cause: Metric,
    ) -> bool {
        let memory = [record::memory_barrier(Reach::Commands)];
        let dependency = match images {
            Some(images) if images.is_empty() => return false,
            Some(images) => vk::DependencyInfo::default().image_memory_barriers(images.as_slice()),
            None => vk::DependencyInfo::default()
                .memory_barriers(&memory)
                .image_memory_barriers(moves),
        };
        // SAFETY: the command buffer records outside any rendering (the caller's word) and keeps
        // each texture it uses until it retires; each image is in the layout its move leaves.
        unsafe { (self.device.core().device).cmd_pipeline_barrier2(command, &dependency) };
        self.tally.count(cause);
        if images.is_none_or(|images| record::colors_wait(images.as_slice())) {
            self.unordered.colors_wait();
        }
        if images.is_none() {
            self.unordered.join();
        }
        images.is_none()
    }

    /// The one function that notes a write of memory the runtime records itself outside the pass's
    /// rendering and closes with no barrier of its own: visibility results' copies and sums, a
    /// resolve's copy into a buffer's bytes, a pass's resolves recorded with no rendering, a
    /// stand-in's copy, a two-plane attachment's store, loads drawn or copied ahead of the
    /// rendering, and an execution's preprocess. The next barrier then orders every write of memory
    /// ([`order`](Self::order)). Called after the write and before the next. A dispatch, and any
    /// other command whose command buffer [`command`](Self::command) gives, is noted there.
    /// `tests::pass_barriers` holds the list: a function that records such a write and is not in it
    /// fails the test.
    pub(crate) fn wrote_memory(&mut self) {
        self.unordered.memory();
    }

    /// What the current segment's commands left for its next barrier ([`order`](Self::order)).
    pub(crate) fn unordered(&mut self) -> &mut Unordered {
        &mut self.unordered
    }

    /// Whether the next command, whose uses of heap placements with links are `uses`, needs a
    /// segment of its own: a check it adds would go at the head of the current one, ahead of a use
    /// there of the bytes the check's move may write (`crate::alias`).
    pub(crate) fn needs_alias_split(&mut self, uses: &[(&Arc<Placement>, Use)]) -> bool {
        self.number();
        let kept = self.looked(self.segment_look).then_some(self.segment);
        let marks = self.marks.get_or_insert_with(Box::default);
        self.gpu
            .segments
            .last()
            .is_some_and(|segment| segment.command.is_some())
            && marks.splits(uses, kept)
    }

    /// A command's uses of heap placements with links, `uses` (`crate::alias`), before it is
    /// recorded outside a rendering: its marks, the checks it adds at its segment's head, a segment
    /// ended first where one must be ([`needs_alias_split`](Self::needs_alias_split)), and the
    /// moves owed in place, which the caller records before the command
    /// ([`record_moves`](Self::record_moves)). The caller opened the command's segment
    /// ([`open`](Self::open)). A render encoder ends its rendering for the segment's end and begins
    /// it again in the next, and marks its draw's uses itself ([`alias_marks`](Self::alias_marks)).
    ///
    /// Err: [`Error::Vulkan`] where the segment cannot end.
    fn aliases(
        &mut self,
        uses: &[(&Arc<Placement>, Use)],
    ) -> Result<Vec<vk::ImageMemoryBarrier2<'static>>, Error> {
        if self.needs_alias_split(uses) {
            self.split()?;
            self.last().continues = true;
            self.open()?;
        }
        Ok(self.alias_marks(uses))
    }

    /// The textures in block `heap` not yet moved from the undefined layout they are made in
    /// ([`crate::alias::unmoved`]), each of which a `useHeap:` of the block's heaps reads. The
    /// program may release such a texture before the segment is staged, so the command buffer keeps
    /// the image of each a check is added for, which that check's move names, until it retires; one
    /// that needs none is named by an earlier command, which keeps its texture, or by an earlier
    /// `useHeap:`, or holds another's bytes.
    pub(crate) fn reads_unmoved(&mut self, heap: BlockId) -> Vec<Arc<Placement>> {
        let unmoved = crate::alias::unmoved(self.device.core(), heap);
        let marks = self.marks.as_deref();
        let checked = (unmoved.iter())
            .filter(|(place, _)| marks.is_none_or(|marks| marks.checks(place, Use::Heap)));
        self.gpu
            .images
            .extend(checked.map(|(_, image)| Arc::clone(image)));
        unmoved.into_iter().map(|(place, _)| place).collect()
    }

    /// A `useHeap:` of the heaps in block `heap` outside a rendering: a read of each texture there
    /// not yet moved ([`reads_unmoved`](Self::reads_unmoved)). It moves nothing in place: its checks
    /// lead the segment, a new one past a signal.
    ///
    /// Err: as [`aliases`](Self::aliases).
    pub(crate) fn declare_heap(&mut self, heap: BlockId) -> Result<(), Error> {
        let unmoved = self.reads_unmoved(heap);
        if !unmoved.is_empty() {
            self.open()?;
            let uses: Vec<_> = unmoved.iter().map(|place| (place, Use::Heap)).collect();
            self.aliases(&uses)?;
        }
        Ok(())
    }

    /// The marks and the checks of a command's uses of heap placements with links, `uses`, in the
    /// segment being recorded, and the moves owed in place ([`aliases`](Self::aliases), which ends
    /// a segment first where one must end).
    pub(crate) fn alias_marks(
        &mut self,
        uses: &[(&Arc<Placement>, Use)],
    ) -> Vec<vk::ImageMemoryBarrier2<'static>> {
        let segment = (self.gpu.segments.last_mut()).expect("a command buffer holds a segment");
        let part = segment.aliased.get_or_insert_with(Box::default);
        let marks = self.marks.get_or_insert_with(Box::default);
        let moves = marks.used(uses, part);
        if self.shadow_levels.is_some_and(|(_, _, pk)| {
            pk.is_some_and(|k| {
                !moves.is_empty()
                    || uses.iter().any(|(place, how)| {
                        matches!(how, Use::Beside | Use::Write) && place.key() != k
                    })
            })
        }) {
            self.shadow_levels = None;
        }
        moves
    }

    /// The number the current segment's next command that uses heap placements gives them
    /// (`crate::alias::Placement::used_by`), above that of every command before the last barrier
    /// known to reach every command ([`reached`](Self::reached)).
    pub(crate) fn number(&mut self) -> u64 {
        if self.number == 0 {
            self.number = self.device.core().heap_ids.number();
            self.segment = self.number;
        }
        self.number
    }

    /// For the device tests: the numbers of [`numbers`](Self::numbers), 0 where none was taken yet,
    /// and how many heap placements the command buffer notes a use of.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn aliases_for_test(&self) -> ([u64; 2], usize) {
        let marks = self.marks.as_ref().map_or(0, |marks| marks.count());
        ([self.segment, self.number], marks)
    }

    /// For the device tests: how many buffers its command buffer keeps.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn buffers_kept_for_test(&self) -> usize {
        self.gpu.kept.buffers.len()
    }

    /// The number the current segment began with, and its next command's ([`number`](Self::number)).
    pub(crate) fn numbers(&mut self) -> [u64; 2] {
        let number = self.number();
        [self.segment, number]
    }

    /// Whether each command from the time the device's commands were in the look `since` until now
    /// looked at the heap placements it used, as they are in it still.
    fn looked(&self, since: Option<u32>) -> bool {
        since.is_some() && since == self.device.core().heap_ids.look()
    }

    /// The commands from the next on are behind a barrier that reaches every command
    /// ([`Reach::Commands`]), recorded already or before the next command: they take a number
    /// above those before it.
    pub(crate) fn reached(&mut self) {
        if self.number != 0 {
            self.number = self.device.core().heap_ids.number();
            self.texture_written = false;
        }
    }

    /// [`reached`](Self::reached), by a command that looks at the heap placements it uses: from it
    /// on, each has.
    fn reached_looking(&mut self) {
        self.reached();
        self.number_look = self.device.core().heap_ids.look();
    }

    /// Of the next command's uses `uses` of resources, the ones of heap placements with links
    /// (`crate::alias::uses`), each heap placement among them keeping the command's number.
    #[inline(always)]
    pub(crate) fn heap_uses<'a, T: Into<Touch>>(
        &mut self,
        uses: impl Iterator<Item = (Option<&'a Arc<Placement>>, T)>,
    ) -> Vec<(&'a Arc<Placement>, Use)> {
        let number = self.number();
        crate::alias::uses(uses, number, &mut self.texture_written)
    }

    /// The heap placements among a command's uses `uses` keep the number it takes past a barrier
    /// or a segment's end found owed after [`heap_uses`](Self::heap_uses). True where one is a
    /// texture the command writes.
    pub(crate) fn heap_uses_moved<'a, T: Into<Touch>>(
        &mut self,
        uses: impl Iterator<Item = (Option<&'a Arc<Placement>>, T)>,
    ) -> bool {
        let number = self.number();
        let mut texture = false;
        for (place, touch) in uses {
            if let Some(place) = place {
                texture |= place.used_by(number, touch.into().writes());
            }
        }
        self.texture_written |= texture;
        texture
    }

    /// Whether the command whose uses of heap placements with links are `uses`, the next, needs a
    /// barrier that reaches every command before it (`crate::alias::takes_over`). Where it does,
    /// the caller records or owes one, and the command's uses take the number past it.
    pub(crate) fn takes_over(&mut self, uses: &[(&Arc<Placement>, Use)]) -> bool {
        let number = self.number();
        let since = self.looked(self.number_look).then_some(number);
        if since.is_some() && !self.texture_written {
            return false;
        }
        let over = crate::alias::takes_over(uses, since);
        if over {
            self.reached_looking();
            // The barrier it needs is one of every write of memory.
            self.unordered.memory();
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            self.device.core().counters.took_over();
        }
        over
    }

    /// A pass clears `image`'s depth past its making's clear to 0, in a rendering of its own
    /// (`TextureInner::clears_depth_apart`); nothing where that clear is behind it.
    pub(crate) fn clears_depth(&mut self, image: Option<&Arc<Image>>) {
        self.gpu.depths_cleared.extend(image.cloned());
    }

    /// Whether a heap placement of the device takes part (`crate::alias`): while none does, a
    /// command's uses look at no placement.
    pub(crate) fn aliased(&self) -> bool {
        self.device.core().heap_ids.any_linked()
    }

    /// [`aliases`](Self::aliases) and [`record_moves`](Self::record_moves) for a command outside a
    /// rendering, of the resources it touches, `uses`: nothing where none is a heap placement
    /// with links.
    pub(crate) fn places<'a, I, T>(&mut self, uses: impl Fn() -> I) -> Result<(), Error>
    where
        I: Iterator<Item = (Option<&'a Arc<Placement>>, T)>,
        T: Into<Touch>,
    {
        self.places_past(&mut Apart::default(), &[], |_| uses())
    }

    /// [`places`](Self::places) for a command that touches the encoder's declarations `declared`
    /// too, which `uses` gives beside its own resources where it takes them: it looks at them
    /// only where `apart` answers so ([`Apart::looks`]).
    pub(crate) fn places_past<'a, I, T>(
        &mut self,
        apart: &mut Apart,
        declared: &'a [Declared],
        uses: impl Fn(&'a [Declared]) -> I,
    ) -> Result<(), Error>
    where
        I: Iterator<Item = (Option<&'a Arc<Placement>>, T)>,
        T: Into<Touch>,
    {
        if matches!(self.owed, Some((_, true))) && self.unordered.is_memory() {
            self.reached_looking();
        }
        let number = self.number();
        let looked = match apart.looks(declared, self) {
            true => declared,
            false => &[],
        };
        let linked = self.heap_uses(uses(looked));
        if linked.is_empty() {
            return Ok(());
        }
        self.turns = crate::alias::turns(&linked);
        let moves = self.aliases(&linked)?;
        // A buffer's write over a texture's: the barrier before it, which the two writes owe,
        // reaches every command (`crate::alias::takes_over`).
        if self.takes_over(&linked) {
            self.owe_all(Owed::Other);
        }
        // Behind that barrier, or in the next segment, the command's uses take its number there.
        if self.number() != number {
            self.heap_uses_moved(uses(declared));
        }
        let copies = self.overs_taken(&linked, &moves);
        self.record_overs(copies)?;
        self.record_moves(&moves)
    }

    /// The copies back of textures over heap buffers that go ahead of `moves`, those a command
    /// whose uses of heap placements with links are `uses` owes in place
    /// ([`alias_marks`](Self::alias_marks)): of those whose bytes a texture it writes takes
    /// ([`Overs::taken`]). The caller records them ([`record_overs`](Self::record_overs)).
    pub(crate) fn overs_taken(
        &mut self,
        uses: &[(&Arc<Placement>, Use)],
        moves: &[vk::ImageMemoryBarrier2<'static>],
    ) -> over::Copies {
        if moves.is_empty() || !self.overs_ahead() {
            return over::Copies::default();
        }
        let taken = (uses.iter())
            .filter(|(_, how)| *how == Use::Write)
            .filter_map(|(place, _)| place.texture_span());
        self.last().overs.taken(taken)
    }

    /// Records `moves` ([`aliases`](Self::aliases)) before the next command, outside a rendering.
    pub(crate) fn record_moves(
        &mut self,
        moves: &[vk::ImageMemoryBarrier2<'static>],
    ) -> Result<(), Error> {
        if moves.is_empty() {
            return Ok(());
        }
        let command = self.ordered_command()?;
        let device = &self.device.core().device;
        let tally = &mut self.tally;
        // SAFETY: the command buffer records outside any rendering and keeps each texture it uses
        // until it retires.
        unsafe {
            crate::alias::record(
                device,
                command,
                moves,
                Metric::OtherBarriers,
                &mut |metric| tally.count(metric),
            )
        };
        self.unordered.clear();
        Ok(())
    }

    /// Records `moves`, layout changes of images outside a rendering, before the next command, in
    /// one barrier that orders every earlier command before them and every later one after, which
    /// pays what is owed. Nothing where there are none.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    pub(crate) fn move_images(
        &mut self,
        moves: &[vk::ImageMemoryBarrier2<'static>],
    ) -> Result<(), Error> {
        if moves.is_empty() {
            return Ok(());
        }
        let command = self.paying_command()?;
        self.order(command, moves, Metric::OtherBarriers);
        self.count_by(Metric::HomeMoves, home_moves(moves));
        Ok(())
    }

    /// Whether each of its draws says what it reads (`crate::beside`).
    pub(crate) fn looks_beside(&self) -> bool {
        self.beside.looks()
    }

    /// A draw may read `texels` of a linear image over a buffer from here on (`crate::beside`).
    pub(crate) fn holds_beside(&mut self, texels: Span) {
        let kept = &self.gpu.kept.buffers;
        let over = |lines: Span| kept.iter().any(|buffer| lines.meets(buffer.span()));
        self.beside.hold(texels, over);
    }

    /// Whether a draw that reads `words` of buffers, and texels of linear images over others, needs
    /// no barrier for it and leaves nothing to note (`crate::beside`).
    #[inline]
    pub(crate) fn apart_beside(&self, words: impl Iterator<Item = Span>) -> bool {
        self.beside.apart(words)
    }

    /// A draw reads `texels` of linear images over buffers and `words` of buffers: whether a
    /// barrier goes before it (`crate::beside`).
    pub(crate) fn reads_beside(
        &mut self,
        texels: impl Iterator<Item = Span>,
        words: impl Iterator<Item = Span> + Clone,
    ) -> bool {
        !self.beside.apart(words.clone()) && self.beside.read(texels, words)
    }

    /// The images its passes left in the feedback layout.
    pub(crate) fn loops(&mut self) -> &mut Loops {
        &mut self.loops
    }

    /// [`loops`](Self::loops), to look at.
    pub(crate) fn loops_held(&self) -> &Loops {
        &self.loops
    }

    /// Before a command that may reach them there: the images its passes left in the feedback
    /// layout go home, in one barrier that orders every earlier command before every later one,
    /// which pays what is owed.
    #[cold]
    #[inline(never)]
    pub(crate) fn loops_home(&mut self) {
        let homes = self.loops.home();
        // Every one was left there by a pass of this command buffer (`close`).
        let command = (self.last().command).expect("an image left in the command buffer recording");
        self.owed = None;
        self.hazards().restart(true);
        self.order(command, &homes, Metric::OtherBarriers);
    }

    /// The fences the encoders wait on and update.
    pub(crate) fn fences(&mut self) -> &mut Fences {
        &mut self.gpu.fences
    }

    /// What it notes of the commands recorded so far, for a build that checks its draws
    /// (`crate::render_encoder::checked`).
    #[cfg(m2v_draws_checked)]
    pub(crate) fn standing(&self) -> Standing {
        Standing {
            reached: (
                self.reads_unbound,
                self.gpu.unbound,
                self.gpu.writes_unbound,
            ),
            written: (
                self.host_written,
                self.texture_written,
                self.device_writes.len(),
            ),
            bound: (self.bound, self.looped),
            planes: self.planes,
            index: self.index,
            vertex: self.vertex.clone(),
            unordered: self.unordered.standing(),
            loops: self.loops.standing(),
            dynamic: self.gpu.dynamic.standing(),
            numbers: (self.segment, self.number),
            kept: self.gpu.kept.counts(),
            overs: (self.gpu.segments.last()).map(|segment| segment.overs.standing()),
        }
    }

    /// A dispatch wrote memory the host may read: the segment's end barrier reaches the host.
    pub(crate) fn wrote_host(&mut self) {
        self.host_written = true;
    }

    /// For the device tests: whether [`wrote_host`](Self::wrote_host) was called since the last
    /// barrier that reaches the host.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn wrote_host_for_test(&self) -> bool {
        self.host_written
    }

    /// For the device tests: whether a command recorded so far counts block `id` as written
    /// ([`CommandBuffer::wrote_block`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn wrote_block_for_test(&self, id: BlockId) -> bool {
        self.gpu.kept.wrote_blocks.contains(id.0)
    }

    /// For the device tests: records what its commands reach of Shared memory into `held` from here
    /// on, as on a device whose Shared type is not host-coherent. It is not to be committed.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_coherence_for_test(&mut self, held: Box<coherence::Recorded>) {
        self.gpu.coherence = Some(held);
    }

    /// For the device tests: what the commands recorded so far reach of Shared memory, as a commit
    /// now would find it ([`reach`](Self::reach)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn reach_for_test(&mut self) -> Option<Arc<Ranges>> {
        self.reach();
        self.coherence()?.reach.take()
    }

    /// What it holds of Shared memory, where the device's Shared type is not host-coherent: a
    /// range its commands may write, named there, is settled before the host sees its progress,
    /// widened to the atom it holds (`crate::coherence`). `None` where the type is host-coherent,
    /// and no range is named.
    pub(crate) fn coherence(&mut self) -> Option<&mut coherence::Recorded> {
        self.gpu.coherence.as_deref_mut()
    }

    /// The hazard sets, once the command buffer records: they live with its recorder.
    pub(crate) fn hazards(&mut self) -> &mut Hazards {
        &mut self
            .gpu
            .recorder
            .as_mut()
            .expect("a command buffer that records has a recorder")
            .hazards
    }

    /// Owes a barrier before the next command, for `cause`, kept with the first of the causes
    /// owed in [`Owed`]'s order. The hazard sets start again where it is paid, which orders
    /// everything before it: the command that pays it reads them first, to count it by what that
    /// command depends on.
    pub(crate) fn owe(&mut self, cause: Owed) {
        self.owed = Some((self.owed).map_or((cause, false), |(owed, all)| (owed.min(cause), all)));
    }

    /// [`owe`](Self::owe), of a barrier that reaches every later command.
    fn owe_all(&mut self, cause: Owed) {
        self.owe(cause);
        self.owed = self.owed().map(|cause| (cause, true));
    }

    /// A render pass ended with no attachment to move home: the barrier that orders it before
    /// later commands is owed, recorded first by the segment's next command, reaching every later
    /// command, or paid by the segment's end barrier where none follows. A command buffer that
    /// ends with a pass records one barrier after it, its end's. What the pass wrote is noted
    /// already ([`unordered`](Self::unordered)).
    pub(crate) fn owe_pass(&mut self) {
        self.owe_all(Owed::PassEnd);
    }

    /// Whether the next command opens a command buffer of the segments: the last segment has
    /// none begun, or a signal ends it first. Every command before it is then in a command buffer
    /// that ended on the queue, whose end barrier orders it before every later command
    /// (`record::end`), as it does for a copy-in (`crate::capture`).
    pub(crate) fn opens_command_buffer(&mut self) -> bool {
        let last = self.last();
        last.command.is_none() || !last.signals.is_empty()
    }

    /// Owes a barrier where anything was read or written since the last one.
    pub(crate) fn owe_if_touched(&mut self) {
        if self
            .gpu
            .recorder
            .as_ref()
            .is_some_and(|recorder| recorder.hazards.touched())
        {
            self.owe(Owed::Other);
        }
    }

    /// Binds the compute pipeline `pipeline` into `command`, the current segment's command
    /// buffer, where another or none is bound there, and set 1 before the first of them that reads
    /// it (`arrays`, `crate::pipeline::reads_arrays`), where it stays bound across the pipelines
    /// after it. Sets bound with a layout whose set 0 has another `size` do not serve a pipeline
    /// (Vulkan's pipeline layout compatibility: a set is compatible where every set before it is),
    /// so behind a pipeline of another size each set is bound again, before the next pipeline or
    /// dispatch that reads it. Every compute pipeline a command buffer binds, a program's or the
    /// runtime's own, is bound here.
    ///
    /// # Safety
    ///
    /// `command` is the current segment's, recording outside any render pass; `pipeline` is a
    /// compute pipeline of `core`'s layout of `size` ([`Core::kernel_layout`]), which the command
    /// buffer keeps until it retires.
    pub(crate) unsafe fn bind_compute(
        &mut self,
        core: &Core,
        command: vk::CommandBuffer,
        (pipeline, size, arrays): (vk::Pipeline, Size, bool),
    ) {
        if self.bound == Some(pipeline) {
            // One pipeline is of one size.
            debug_assert_eq!(self.sized, Some(size));
            return;
        }
        // SAFETY: by the caller; the layout and set 1 are the device's, set 1 of that layout and
        // update-after-bind.
        unsafe {
            if self.sized != Some(size) {
                self.sized = Some(size);
                self.arrays = false;
                self.views.unbound();
                self.planes[0] = false;
            }
            if arrays && !self.arrays {
                core.device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    core.kernel_layout(size, false),
                    1,
                    &[core.arrays.set()],
                    &[],
                );
                self.arrays = true;
            }
            core.device
                .cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline);
        }
        self.bound = Some(pipeline);
    }

    /// Binds set 2, the second-plane array, into `command`, the current segment's command buffer,
    /// at `point`, the compute or the graphics bind point, where the segment has not bound it
    /// there: before the segment's first pipeline at that point that reads it
    /// (`crate::pipeline::reads_second_planes`), where it stays bound across the pipelines after
    /// it. Set 2 is made here where no texture made it yet (`Arrays::plane_set_made`), and bound
    /// with the device's second layout (`Core::planes_layout`), at the compute bind point the one of
    /// the bound pipeline's size, whose sets 0 and 1 and push range are the first's: Vulkan's
    /// pipeline layout compatibility then keeps it bound across the binds of sets 0 and 1 and the
    /// pushes recorded with the first, and keeps those across it.
    ///
    /// Whether it bound set 2 now, which may leave a higher set bound before it unbound.
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool or set for it.
    ///
    /// # Safety
    ///
    /// `command` is the current segment's, recording; `point` is compute or graphics.
    pub(crate) unsafe fn bind_planes(
        &mut self,
        core: &Core,
        command: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
    ) -> Result<bool, Error> {
        let at = usize::from(point == vk::PipelineBindPoint::GRAPHICS);
        if self.planes[at] {
            return Ok(false);
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if record::fails(&core.stands.fail_plane_binds) {
            return Err(Error::Vulkan {
                call: "vkCreateDescriptorPool",
                result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            });
        }
        // SAFETY: the device is the set's.
        let set = unsafe { core.arrays.plane_set_made(&core.device, &core.counters) }?;
        // Neither is `None` where a pipeline reads set 2: one is made only beside the second
        // layout (`crate::pipeline::reads_second_planes`), which the device makes exactly where
        // set 2 has a layout.
        let (Some(layout), Some(set)) = (core.planes_layout, set) else {
            return Ok(false);
        };
        let layout = match self.sized {
            Some(size) if point == vk::PipelineBindPoint::COMPUTE => core.kernel_layout(size, true),
            _ => layout,
        };
        // SAFETY: by the caller; the layout and set 2 are the device's, set 2 of that layout and
        // update-after-bind.
        unsafe {
            (core.device).cmd_bind_descriptor_sets(command, point, layout, 2, &[set], &[]);
        }
        self.planes[at] = true;
        Ok(true)
    }

    /// The next set of set 3, the input attachments, of the command buffer's runs from the
    /// device's pools (`crate::bound`), which it keeps until it retires: no pending work names it.
    /// Its bindings are partially bound, so those its pass does not write name nothing its draws
    /// use, and no binding of it is nulled.
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool.
    pub(crate) fn input_set(&mut self, core: &Core) -> Result<vk::DescriptorSet, Error> {
        (self
            .gpu
            .input_sets
            .take(core, (&core.input_sets, Size::Whole)))
        .map(|(set, _)| set)
    }

    /// The dynamic state the current command buffer holds.
    pub(crate) fn dynamic(&mut self) -> &mut Dynamic {
        &mut self.gpu.dynamic
    }

    /// The lists of what the recording keeps, and what its render encoders take in turn.
    pub(crate) fn gpu_kept(&mut self) -> &mut ByKind {
        &mut self.gpu.kept
    }

    /// Binds a set of set 0 whose first bindings hold `descriptors` into `command`, the current
    /// segment's command buffer, at the compute bind point: the set written last where it begins
    /// with them, else a new one of the command buffer's, written (`crate::bound`). Counted as
    /// a bound dispatch, and as a set written or held. What [`Again::views`] knows of them
    /// beside the last call's is not compared, and it knows them the last call's from now.
    ///
    /// # Safety
    ///
    /// `command` is the current segment's, recording outside any render pass; every buffer a
    /// descriptor names is kept by the command buffer until it retires.
    pub(crate) unsafe fn bind_views(
        &mut self,
        core: &Core,
        command: vk::CommandBuffer,
        descriptors: &[crate::bound::Descriptor],
    ) -> Result<(), Error> {
        let like = self.again.views;
        // The bound pipeline's.
        let size = self.sized.unwrap_or(Size::Whole);
        // SAFETY: by the caller; the sets are the command buffer's.
        let written = unsafe {
            self.views.bind(
                core,
                (command, &mut self.gpu.sets),
                (descriptors, size, like),
            )
        }?;
        self.again.views = Likeness::Same;
        self.tally.count(Metric::BoundDispatches);
        self.tally.count(match written {
            true => Metric::BufferSetsWritten,
            false => Metric::BufferSetsHeld,
        });
        Ok(())
    }

    /// Whether the graphics pipeline `pipeline` needs binding in the current command buffer, and
    /// whether it is the command buffer's first, before which set 1 is bound at the graphics bind
    /// point; it is bound from now.
    ///
    /// A pipeline whose vertex binding strides are static (`strides` false) leaves every binding
    /// without a dynamic stride once bound, and one whose attachment feedback loop's enable is
    /// static (`looped` false: the runtime's own) leaves the enable unset. A draw's that takes no
    /// line width as dynamic state ([`LastDraw::line_width`]) leaves the width unset; the runtime's
    /// own takes none, whatever the last draw's took, and its caller says so.
    pub(crate) fn bind_graphics(
        &mut self,
        pipeline: vk::Pipeline,
        (strides, looped): (bool, bool),
    ) -> (bool, bool) {
        let first = self.drawn.is_none();
        let needed = self.drawn != Some(pipeline);
        self.drawn = Some(pipeline);
        if needed && !strides {
            self.forget_strides();
        }
        if needed && !looped {
            self.looped = None;
        }
        if needed && !self.last_draw.line_width {
            self.gpu.dynamic.line_width = None;
        }
        (needed, first)
    }

    /// Whether the attachment feedback loop's enable needs recording as `aspects` before a draw in
    /// the current command buffer: it holds other aspects, or none since its begin or a bind of a
    /// pipeline that holds the enable static. It holds `aspects` from now. So the enable is
    /// recorded before the command buffer's first draw (`VUID-vkCmdDraw-None-08877`) and after
    /// that only where it changes.
    pub(crate) fn loop_needed(&mut self, aspects: vk::ImageAspectFlags) -> bool {
        let needed = self.looped != Some(aspects);
        self.looped = Some(aspects);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if needed {
            self.loop_log.push(LoopEvent::Set(aspects.as_raw()));
        }
        needed
    }

    /// For the device tests: the attachment feedback loop's enable the current command buffer
    /// holds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn loop_held(&self) -> Option<vk::ImageAspectFlags> {
        self.looped
    }

    /// Whether the attachment feedback loop's enable needs recording as none before the
    /// rendering ends: it holds the colour aspect. It holds none from then, so the next rendering
    /// whose draw reads an attachment through the loop records the colour aspect again, a change,
    /// as every draw of a rendering that sets it does: a driver that settles a rendering's form at
    /// a change of the enable sees it in each rendering that reads through the loop.
    pub(crate) fn loop_ends(&mut self) -> bool {
        let needed = self.looped == Some(vk::ImageAspectFlags::COLOR)
            && self.loop_needed(vk::ImageAspectFlags::NONE);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.loop_log.push(LoopEvent::End);
        needed
    }

    /// The runtime's own graphics pipeline `pipeline` is bound in the current command buffer
    /// outside a render encoder (a sample copy's draw, `crate::blit::samples`): a draw after it
    /// binds its own pipeline again, and its vertex buffers with their strides, which the bind of
    /// a pipeline whose strides are static leaves undefined. Set 1 stays as it was bound: the own
    /// pipeline is of the device's layout, and its bind disturbs no set, so a command buffer whose
    /// first graphics pipeline it is still binds set 1 at its first draw.
    pub(crate) fn own_graphics_bound(&mut self, pipeline: vk::Pipeline) {
        if self.drawn.is_some() {
            self.drawn = Some(pipeline);
        }
        self.forget_strides();
        self.looped = None;
        self.gpu.dynamic.forget();
    }

    /// Every vertex binding the command buffer holds, as bound with no dynamic stride: nothing
    /// changes where none has one, as in a program whose vertex descriptors hold their strides.
    fn forget_strides(&mut self) {
        if !self.strided {
            return;
        }
        self.strided = false;
        for (.., stride) in &mut self.vertex {
            *stride = None;
        }
        self.vertex_changes += 1;
    }

    /// Whether vertex buffer `binding` needs binding to `buffer` at `offset`, with `stride` as
    /// dynamic state where it is one, in the current command buffer: it holds another binding
    /// there, or none, or another stride or none where one is asked. It is bound so from now.
    pub(crate) fn vertex_needed(
        &mut self,
        binding: u32,
        buffer: vk::Buffer,
        offset: u64,
        stride: Option<u64>,
    ) -> bool {
        let needed = match self.vertex.iter_mut().find(|(held, ..)| *held == binding) {
            Some((_, held, at, kept))
                if (*held, *at) == (buffer, offset) && (stride.is_none() || *kept == stride) =>
            {
                false
            }
            Some((_, held, at, kept)) => {
                (*held, *at, *kept) = (buffer, offset, stride);
                true
            }
            None => {
                self.vertex.push((binding, buffer, offset, stride));
                true
            }
        };
        self.strided |= stride.is_some();
        self.vertex_changes += u64::from(needed);
        needed
    }

    /// Whether the command buffer holds every vertex binding the encoder's last draw bound, the
    /// encoder's own unchanged since ([`LastDraw::vertex`]).
    pub(crate) fn vertex_held(&self) -> bool {
        self.last_draw.vertex == Some(self.vertex_changes)
    }

    /// The command buffer holds every vertex binding of the draw being recorded.
    pub(crate) fn vertex_bound(&mut self) {
        self.last_draw.vertex = Some(self.vertex_changes);
    }

    /// Whether the index buffer needs binding to `index`, a buffer, its offset and its type, in the
    /// current command buffer: it holds another, or none. It is bound so from now.
    pub(crate) fn index_needed(&mut self, index: (vk::Buffer, u64, vk::IndexType)) -> bool {
        let needed = self.index != Some(index);
        self.index = Some(index);
        self.indexed = true;
        needed
    }

    /// Whether the current command buffer has bound no index buffer yet. It has from now.
    pub(crate) fn first_index(&mut self) -> bool {
        let first = !self.indexed;
        self.indexed = true;
        first
    }

    /// Whether a draw whose strips restart at index `at` of `index`, a buffer, its offset and its
    /// type, needs the buffer bound, and whether it needs `at` set after that: the current command
    /// buffer holds another, or none. It holds both from now.
    pub(crate) fn restart_needed(
        &mut self,
        index: (vk::Buffer, u64, vk::IndexType),
        at: u32,
    ) -> [bool; 2] {
        let held = self.restarting.filter(|_| self.index.is_none());
        self.index = None;
        self.indexed = true;
        self.restarting = Some((index, at));
        let bind = held.is_none_or(|(held, _)| held != index);
        let set = bind || held.is_none_or(|(_, held)| held != at);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if set {
            self.restarts.push(at);
        }
        [bind, set]
    }

    /// Whether `push`, the push bytes of a dispatch or a draw from offset 0, needs recording in
    /// the current command buffer: its push bytes do not already begin with it. They do from now.
    pub(crate) fn push_needed(&mut self, push: &[u8]) -> bool {
        let needed = self.pushed.needed(push);
        self.tally.count(match needed {
            true => Metric::Pushes,
            false => Metric::PushesHeld,
        });
        needed
    }

    /// Records the draw's changed push interval and keeps the bytes for this command buffer.
    /// Where no push came since the encoder's last draw, whose bytes `push` holds but for those
    /// moved since ([`LastDraw`]), it looks at no other byte.
    ///
    /// SAFETY: `command` is recording and `push` fits the layout's push range, in whole words.
    #[inline(always)]
    pub(crate) unsafe fn push_draw(
        &mut self,
        core: &Core,
        command: vk::CommandBuffer,
        push: &[u8],
    ) {
        if push.is_empty() {
            return;
        }
        // Nothing moved since the last draw, and nothing else pushed.
        let last = &self.last_draw;
        if last.push == Some(self.pushed.changes) && last.moved.is_empty() {
            self.tally.count(Metric::PushesHeld);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            {
                self.last_draw_push = None;
            }
            return;
        }
        // SAFETY: the caller's.
        unsafe { self.push_moved(core, command, push) }
    }

    /// [`push_draw`](Self::push_draw) where the bytes may have moved.
    ///
    /// SAFETY: as [`push_draw`](Self::push_draw)'s.
    unsafe fn push_moved(&mut self, core: &Core, command: vk::CommandBuffer, push: &[u8]) {
        let last = &mut self.last_draw;
        let range = match last.push == Some(self.pushed.changes) {
            true => self.pushed.draw_range_in(push, last.moved.clone()),
            false => self.pushed.draw_range(push),
        };
        (last.push, last.moved) = (Some(self.pushed.changes), 0..0);
        self.tally.count(match range {
            Some(_) => Metric::Pushes,
            None => Metric::PushesHeld,
        });
        let changed = range.map(|range| (range.start as u32, &push[range]));
        if let Some((offset, bytes)) = changed {
            // SAFETY: the caller provides the command and the layout's whole-word push bytes.
            unsafe {
                core.device
                    .cmd_push_constants(command, core.layout, PUSH_STAGES, offset, bytes)
            };
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            self.last_draw_push = changed.map(|(offset, bytes)| {
                let start = offset as usize;
                start..start + bytes.len()
            });
        }
    }

    /// Counts one more of `metric`, added to the device's counters once the command buffer commits.
    pub(crate) fn count(&mut self, metric: Metric) {
        self.tally.count(metric);
    }

    /// Counts `n` more of `metric`, added to the device's counters once the command buffer commits.
    pub(crate) fn count_by(&mut self, metric: Metric, n: u64) {
        self.tally.count_by(metric, n);
    }

    /// For the device tests: how many of `metric` its commands so far counted.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn counted_for_test(&self, metric: Metric) -> u64 {
        let counts = self.tally.counts();
        (counts.iter().find(|(at, _)| *at == metric as usize)).map_or(0, |(_, count)| *count)
    }

    /// An encoder of `before`'s command buffer goes on in this one
    /// (`RenderCommandEncoder::continue_in`): the fences `before` waits on and updates and the
    /// blocks it keeps are this one's too, and, where the encoder's tables hold bytes in `before`'s
    /// part of the ring (`bytes`), that part is held until both retired.
    ///
    /// No pattern names what is left behind here: what a command marks on its command buffer is
    /// marked again by the encoder's calls there (`render_encoder::pass_cut`). Its test is the
    /// conformance suite's replay of every case with each pass cut (`cut_work`).
    pub(crate) fn carry(&mut self, before: &mut Building, bytes: bool) {
        self.gpu.fences.carry(&before.gpu.fences);
        for block in before.gpu.kept.blocks.iter() {
            self.keep_block(block);
        }
        for block in before.gpu.kept.read_blocks.iter() {
            self.keep_read_block(block);
        }
        if bytes {
            before.gpu.ring.share(&mut self.gpu.ring);
        }
    }

    /// Whether a command used a texture of `Memoryless` storage
    /// ([`invalid_resource`](Self::invalid_resource)).
    pub(crate) fn invalid(&self) -> bool {
        self.gpu.invalid_resource
    }

    /// A command used a texture of `Memoryless` storage as plain Metal fails the command buffer
    /// for: the command records nothing, and the command buffer retires with
    /// [`CommandBufferError::InvalidResource`] where nothing else ended it.
    pub(crate) fn invalid_resource(&mut self) {
        self.gpu.invalid_resource = true;
    }

    /// A command recorded may reach a resource past what the command buffer keeps
    /// ([`Gpu::unbound`]): every release from its commit waits for it to retire. Two kinds do:
    /// - a dispatch or a draw of a pipeline state whose functions may reach a resource through
    ///   something other than their bound slots, for any use
    ///   (`PipelineInterface::reaches_unbound_handles`): an argument buffer's resources, an address
    ///   stored in a buffer, a resource ID, an indirect command buffer, ray tracing, a call the
    ///   translator cannot see into, or a fact the interface does not state;
    /// - an execution of an indirect command buffer's commands, whose records name buffers by
    ///   address and states the runtime resolves, which no encoder call named.
    pub(crate) fn reaches_unbound(&mut self) {
        self.gpu.unbound = true;
    }

    /// Commands recorded behind its commit may reach anything, for any use: what they take no
    /// command so far names.
    pub(crate) fn reaches_anything(&mut self) {
        self.reaches_unbound();
        self.note_reads_unbound();
        self.note_writes_unbound();
    }

    /// Copies `bytes` into the parameter ring, returning their address.
    pub(crate) fn write_ring(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        Ok(self.write_ring_placed(bytes)?.address)
    }

    /// Copies `bytes` into the parameter ring, returning where they lie.
    pub(crate) fn write_ring_placed(&mut self, bytes: &[u8]) -> Result<Placed, Error> {
        self.tally.count(Metric::RingWrites);
        self.gpu.ring.write(self.device.core(), bytes)
    }

    /// Takes `len` bytes of the parameter ring that the command buffer writes before it commits
    /// ([`crate::ring::Writes::reserve`]).
    pub(crate) fn reserve_ring(&mut self, len: u64) -> Result<Reserved, Error> {
        self.tally.count(Metric::RingWrites);
        self.gpu.ring.reserve(self.device.core(), len)
    }

    /// Takes the ring's bytes of `command`, a call's indirect command, twice
    /// ([`Either::new`]).
    pub(crate) fn either(&mut self, command: &[u32], count: usize) -> Result<Either, Error> {
        let len = Either::bytes(command);
        let commands = self.reserve_ring(len)?;
        Ok(Either::new(commands, command, count))
    }

    /// The current segment recorded a call with both of its pipelines, `either`, which its
    /// submission settles.
    pub(crate) fn keep_either(&mut self, either: Either) {
        self.last().either.push(either);
    }

    /// Copies `bytes`, a compute encoder's `set_bytes` copy, into the parameter ring
    /// ([`crate::ring::Writes::write_constant`]), returning where they lie.
    pub(crate) fn write_ring_constant(&mut self, bytes: &[u8]) -> Result<Placed, Error> {
        self.tally.count(Metric::RingWrites);
        self.gpu.ring.write_constant(self.device.core(), bytes)
    }

    /// Keeps `buffer`, with its block and its device copy where it has one, until the command
    /// buffer retires. A block another API shares is handed over by the current segment's
    /// submission part too ([`Segment::handed`]). A call of its own: a draw makes it once for its
    /// index buffer, and inlined there it costs each later draw a few instructions.
    #[inline(never)]
    pub(crate) fn keep(&mut self, buffer: &Buffer) {
        self.keep_object(BufferObject::object(buffer));
    }

    /// [`keep`](Self::keep) of a buffer itself, which another recording keeps.
    #[inline(always)]
    pub(crate) fn keep_object(&mut self, buffer: &Arc<BufferInner>) {
        let before = self.gpu.kept.buffers.hold_asked(buffer);
        self.kept_before(buffer, before);
        // SAFETY: hold, then note: the list keeps `buffer` now, which holds its block, until the
        // command buffer retires or drops.
        unsafe { self.hand_block(buffer.held().0) };
    }

    /// `buffer` is kept whole, as `before` says it was: named where this is its first use, and
    /// nothing looked at where it notes the recording, as every buffer kept whole does.
    #[inline(always)]
    fn kept_before(&mut self, buffer: &Arc<BufferInner>, before: Before) {
        match before {
            Before::Noted => {}
            Before::Kept => self.kept_whole(buffer),
            Before::Not => self.name_managed(buffer),
        }
    }

    /// `buffer`, which the command buffer keeps and which does not note it, is reached whole from
    /// here on, where ranged accesses alone kept it so far ([`keep_ranged`](Self::keep_ranged)).
    #[inline(never)]
    fn kept_whole(&mut self, buffer: &Arc<BufferInner>) {
        let whole = (self.coherence())
            .is_some_and(|held| held.whole_buffer(<Buffer as Handle>::address_of(buffer)));
        if whole {
            self.gpu.kept.buffers.note(buffer);
        }
    }

    /// Keeps `buffer` as [`keep`](Self::keep) does, where the command reaches only an explicit
    /// byte span of it (`read_buffer_span` or `wrote_buffer_span`): a later non-ranged keep
    /// promotes it back to whole-buffer coherence (`crate::coherence`), which finds that the buffer
    /// does not note the recording ([`Kept::hold_apart`](crate::kept::Kept::hold_apart)). Where the
    /// device's Shared type is host-coherent it is [`keep`](Self::keep).
    pub(crate) fn keep_ranged(&mut self, buffer: &Buffer) {
        let object = BufferObject::object(buffer);
        if self.gpu.coherence.is_none() || !object.is_shared() {
            return self.keep(buffer);
        }
        if self.gpu.kept.buffers.hold_apart(object) {
            if let Some(held) = self.coherence() {
                held.ranged_buffer(<Buffer as Handle>::address_of(object));
            }
        }
        // SAFETY: hold, then note: the list keeps `buffer` now, which holds its block, until the
        // command buffer retires or drops.
        unsafe { self.hand_block(object.held().0) };
    }

    /// Keeps `buffer`, a draw's index buffer, as [`keep`](Self::keep) does: once for the draws of a
    /// segment that read the same one after another.
    pub(crate) fn keep_index(&mut self, buffer: &Buffer) {
        let kept = (<Buffer as Handle>::address(buffer), self.gpu.segments.len());
        if self.index_kept != Some(kept) {
            self.keep(buffer);
            self.index_kept = Some(kept);
        }
    }

    /// Lists `buffer`, kept now for the first time by itself or through a texture over it, among
    /// those the commit looks up for ranges named (`ByKind::managed`) where it is a Managed buffer
    /// with a device copy.
    fn name_managed(&mut self, buffer: &Arc<BufferInner>) {
        if buffer.held().1.is_some() {
            (self.gpu.kept.managed).push(<Buffer as Handle>::address_of(buffer));
        }
    }

    /// Notes `block` for the current segment's hand-over where another API shares it
    /// ([`Segment::handed`], [`note_handed`](Self::note_handed)).
    ///
    /// # Safety
    ///
    /// Hold, then note: the command buffer keeps what holds `block` until it retires or drops.
    unsafe fn hand_block(&mut self, block: &Arc<Block>) {
        if block.memory.handed_family().is_some() {
            // SAFETY: the caller's.
            self.note_handed(Noted::Block(unsafe { Uncounted::of(block) }));
        }
    }

    /// Keeps `buffer` as [`keep`](Self::keep) does, and lends it for a binding slot: no count
    /// changes but at the recording's first use of it.
    ///
    /// # Safety
    ///
    /// The borrow is used only until the command buffer commits: in an encoder's tables.
    pub(crate) unsafe fn lend_buffer(&mut self, buffer: &Buffer) -> Lent<Buffer> {
        // SAFETY: the caller's.
        unsafe { self.lend_buffer_object(BufferObject::object(buffer)) }
    }

    /// [`lend_buffer`](Self::lend_buffer) of a buffer itself, which another recording keeps.
    ///
    /// # Safety
    ///
    /// As [`lend_buffer`](Self::lend_buffer).
    #[inline(always)]
    pub(crate) unsafe fn lend_buffer_object(&mut self, buffer: &Arc<BufferInner>) -> Lent<Buffer> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            self.buffer_lends += 1;
        }
        // SAFETY: the caller uses the borrow only before the commit, and the lists are cleared
        // only once the command buffer retired.
        let (lent, before) = unsafe { self.gpu.kept.buffers.keep_asked(buffer) };
        self.kept_before(buffer, before);
        // SAFETY: hold, then note: the list keeps `buffer` now, which holds its block, until the
        // command buffer retires or drops.
        unsafe { self.hand_block(buffer.held().0) };
        lent
    }

    /// Keeps what a pass began through (`crate::render_pass`) until the command buffer retires.
    pub(crate) fn keep_render_pass(&mut self, held: &Arc<crate::render_pass::BegunHeld>) {
        self.gpu.kept.render_passes.hold(held);
    }

    /// Keeps an execution's layout and preprocess region until the command buffer retires.
    pub(crate) fn keep_executed(&mut self, executed: crate::indirect::Executed) {
        self.gpu.executed.push(executed);
    }

    /// The next occlusion query, from the command buffer's own pools (`crate::visibility`).
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool.
    pub(crate) fn take_query(&mut self) -> Result<Query, Error> {
        self.gpu.queries.take(self.device.core())
    }

    /// A new recording or the execution of indirect commands or a secondary leaves the push
    /// bytes undefined. The next draw pushes its own again.
    pub(crate) fn pushes_lost(&mut self) {
        self.pushed.lost();
    }

    /// The execution of indirect commands leaves the push bytes and the index buffer undefined:
    /// the next draw records its own again.
    pub(crate) fn executed_commands(&mut self) {
        self.pushes_lost();
        self.index = None;
        self.restarting = None;
    }

    /// Keeps `block` until the command buffer retires, handed over by the current segment's
    /// submission part where another API shares it ([`Segment::handed`]).
    pub(crate) fn keep_block(&mut self, block: &Arc<Block>) {
        self.gpu.kept.blocks.hold(block);
        // SAFETY: hold, then note: the command buffer's blocks keep `block` now, until it retires
        // or drops.
        unsafe { self.hand_block(block) };
    }

    /// Keeps `commands`, which its commands use: their records until the command buffer retires,
    /// and the buffer itself until it commits, so that what the CPU set of its commands goes in
    /// that commit's upload though the program dropped its last handle (`crate::encoded`).
    pub(crate) fn keep_commands(&mut self, commands: &IndirectCommandBuffer) {
        self.keep_block(commands.block());
        if !(self.commands.last()).is_some_and(|kept| kept.is(commands)) {
            self.commands.push(commands.clone());
        }
    }

    /// Keeps `block`, which the commands may read and write none of, until the command buffer
    /// retires ([`CommandBuffer::declare_read_block`]).
    pub(crate) fn keep_read_block(&mut self, block: &Arc<Block>) {
        self.gpu.kept.read_blocks.hold(block);
        // SAFETY: hold, then note: the command buffer's read blocks keep `block` now, until it
        // retires or drops.
        unsafe { self.hand_block(block) };
    }

    /// What the commands it executes or copies, whose states the CPU sets, are held to until it
    /// commits.
    pub(crate) fn uncommitted(&mut self) -> &Arc<Uncommitted> {
        let (own, gpu) = ((self.queue, self.owner), &mut self.gpu);
        let core = self.device.core();
        (self.uncommitted).get_or_insert_with(|| {
            let uncommitted = Uncommitted::new(Arc::downgrade(core), own, waits(&gpu.segments));
            gpu.kept.running = Some(Arc::clone(&uncommitted.running));
            uncommitted
        })
    }

    /// The commands recorded from here on wait for what the segments so far do.
    fn counts_waits(&self) {
        if let Some(uncommitted) = &self.uncommitted {
            uncommitted.waits_for(waits(&self.gpu.segments));
        }
    }

    /// A command recorded may read through something other than its bound slots.
    pub(crate) fn note_reads_unbound(&mut self) {
        self.reads_unbound = true;
    }

    /// A command recorded may write through something other than its bound slots.
    pub(crate) fn note_writes_unbound(&mut self) {
        self.gpu.writes_unbound = true;
    }

    /// A command recorded may write Shared memory of `block`; nothing for `None`
    /// ([`ByKind::wrote_blocks`](crate::kept::ByKind::wrote_blocks)).
    pub(crate) fn note_wrote_shared(&mut self, block: Option<BlockId>) {
        if let Some(id) = block {
            self.gpu.kept.wrote_blocks.insert(id.0);
        }
    }

    /// A command recorded may read `len` bytes at `offset` of `buffer`, recording that span
    /// for submission coherence where the device's Shared type is not host-coherent
    /// (`crate::coherence`).
    pub(crate) fn read_buffer_span(&mut self, buffer: &impl BufferObject, offset: u64, len: u64) {
        if let Some(held) = self.coherence() {
            let range = buffer.shared_span(offset, len, held.atom);
            held.read_span(<Buffer as Handle>::address_of(buffer.object()), range);
        }
    }

    /// A command recorded may write `buffer`: a Managed buffer's device copy notes it
    /// ([`DeviceCopy::note_written`](crate::buffer::DeviceCopy::note_written)); where it is Shared,
    /// its block ([`CommandBuffer::wrote_block`]) does, and its range where the device's Shared type
    /// is not host-coherent (`crate::coherence`). A buffer with neither takes nothing: it has no
    /// such range either.
    pub(crate) fn wrote_buffer(&mut self, buffer: &impl BufferObject) {
        if self.notes_written(buffer) {
            if let Some(held) = self.coherence() {
                held.wrote(buffer.shared_range(held.atom));
            }
        }
    }

    /// As [`wrote_buffer`](Self::wrote_buffer), narrowed to `len` bytes at `offset` of `buffer`.
    pub(crate) fn wrote_buffer_span(&mut self, buffer: &impl BufferObject, offset: u64, len: u64) {
        if self.notes_written(buffer) {
            self.wrote_more(buffer, offset, len);
        }
    }

    /// `len` more bytes at `offset` of `buffer` may be written, by a command that joins the one
    /// [`wrote_buffer_span`](Self::wrote_buffer_span) named: their range alone is new.
    pub(crate) fn wrote_more(&mut self, buffer: &impl BufferObject, offset: u64, len: u64) {
        if let Some(held) = self.coherence() {
            let atom = held.atom;
            let range = buffer.shared_span(offset, len, atom);
            held.wrote_span(
                <Buffer as Handle>::address_of(buffer.object()),
                range,
                || buffer.shared_range(atom),
            );
        }
    }

    /// The device copy of `buffer`, or its block where it is Shared, notes that a command may write
    /// it: whether it is Shared.
    fn notes_written(&mut self, buffer: &impl BufferObject) -> bool {
        if let Some(copy) = buffer.held().1 {
            copy.note_written();
        }
        let block = buffer.shared_block();
        if let Some(id) = block {
            self.gpu.kept.wrote_blocks.insert(id.0);
        }
        block.is_some()
    }

    /// A command recorded may write `texture`: where it lies over a Managed buffer, the buffer's
    /// device copy notes it, as in [`wrote_buffer`](Self::wrote_buffer); where it lies over a
    /// Shared buffer or in a Shared heap's block, that block ([`CommandBuffer::wrote_block`]), and its range where the device's
    /// Shared type is not host-coherent (`TextureObject::shared_range`, `crate::coherence`). A
    /// texture with no Shared block takes nothing: it has no such range either.
    pub(crate) fn wrote_texture(&mut self, texture: &impl TextureObject) {
        // The chroma plane a function's write of it stores into lies elsewhere in the same buffer.
        if let Some(plane) = texture.object().stored_plane() {
            self.wrote_texture(plane);
        }
        if let Some(copy) = texture.over_buffer().and_then(|over| over.held().1) {
            copy.note_written();
        }
        let Some(id) = texture.shared_block() else {
            return;
        };
        self.gpu.kept.wrote_blocks.insert(id.0);
        if let Some(held) = self.coherence() {
            held.wrote(texture.shared_range(held.atom));
        }
    }

    /// Keeps `variant`, a kernel's variant past its cells that a dispatch runs, until the command
    /// buffer retires: one count at the recording's first dispatch of it, none at a later one.
    pub(crate) fn hold_variant(&mut self, variant: &Arc<Listed>) {
        self.gpu.kept.variants.hold(variant);
    }

    /// Keeps the texture's view of `attachment`, which a pass renders through, until the command
    /// buffer retires: one count at the recording's first pass through it, none at a later one.
    /// A texture evicts only a view no command buffer keeps (`crate::texture::AttachmentView`), and
    /// never one that stays with it, whose texture, which the caller keeps, keeps it.
    pub(crate) fn hold_attachment_view(&mut self, attachment: &Attachment) {
        if let (Some(view), false) = (&attachment.held, attachment.stays) {
            self.gpu.kept.attachment_views.hold(view);
        }
    }

    /// Keeps `content`, a kernel's variant that a dispatch runs, until the command buffer
    /// retires: its state keeps only its last two (`PipelineInner::variant`).
    pub(crate) fn hold_content(&mut self, content: &Arc<Compiled>) {
        self.gpu.kept.contents.hold(content);
    }

    /// Keeps `state` until the command buffer retires, and lends it to the encoder that set it.
    ///
    /// # Safety
    ///
    /// As [`lend_buffer`](Self::lend_buffer).
    pub(crate) unsafe fn lend_pipeline(
        &mut self,
        state: &ComputePipelineState,
    ) -> Lent<ComputePipelineState> {
        // SAFETY: as `lend_buffer`.
        unsafe { self.gpu.kept.pipelines.keep(state) }
    }

    /// Keeps `state` until the command buffer retires, and lends it to the encoder that set it.
    ///
    /// # Safety
    ///
    /// As [`lend_buffer`](Self::lend_buffer).
    pub(crate) unsafe fn lend_render_pipeline(
        &mut self,
        state: &RenderPipelineState,
    ) -> Lent<RenderPipelineState> {
        // SAFETY: as `lend_buffer`.
        unsafe { self.gpu.kept.render_pipelines.keep(state) }
    }

    /// Keeps `texture` until the command buffer retires, as Metal's command buffer retains every
    /// object its encoders bind: each object once, a view apart from its parent. What of it lies
    /// in memory another API shares is noted for the current segment too, whose `vkQueueSubmit2`
    /// part hands it over ([`Segment::handed`]), with no count and no lock.
    pub(crate) fn keep_texture(&mut self, texture: &Texture) {
        // SAFETY: the borrow ends here, before the commit.
        let _: Lent<Texture> = unsafe { self.hold_texture(TextureObject::object(texture)) };
        self.imaged_managed(texture);
    }

    /// The tiled textures its encoders name that were never given bytes
    /// ([`Device::new_tiled_texture`](crate::Device::new_tiled_texture)).
    fn unfed(&self) -> impl Iterator<Item = &Arc<TextureInner>> {
        let named = self.gpu.segments.iter().flat_map(|segment| &segment.fills);
        named.filter(|texture| texture.unfed())
    }

    /// Keeps `texture` as [`keep_texture`](Self::keep_texture) does and lends it, by one lookup of
    /// what the command buffer keeps, but for its image's Managed copies in: a texture with rows,
    /// bound to a compute encoder's slot, is marked by the dispatch that uses its image, a slot
    /// that takes its rows using none ([`imaged_managed`](Self::imaged_managed)).
    ///
    /// # Safety
    ///
    /// As [`lend_buffer`](Self::lend_buffer).
    #[inline(always)]
    unsafe fn hold_texture(&mut self, texture: &Arc<TextureInner>) -> Lent<Texture> {
        // SAFETY: the caller uses the borrow only before the commit, and the lists are cleared
        // only once the command buffer retired.
        let (lent, before) = unsafe { self.gpu.kept.textures.keep_asked(texture) };
        if before == Before::Not {
            // A tiled texture takes a fill it owes ahead of every command since the last event wait,
            // as the submit thread stages the segment that wait opened, where no submission took it
            // first (`crate::tiled`).
            if texture.tiled() {
                let segments = &mut self.gpu.segments;
                let opened = (segments.iter()).rposition(|segment| !segment.waits.is_empty());
                (segments[opened.unwrap_or(0)].fills).push(Arc::clone(texture));
            }
            if let Some(buffer) = texture.over_buffer() {
                self.name_managed(buffer);
            }
        }
        if let Some(image) = texture.handed_image() {
            // SAFETY: hold, then note: the list keeps `texture` now, which holds its image, until
            // the command buffer retires or drops.
            self.note_handed(Noted::Image(unsafe { Uncounted::of(image) }));
        }
        if let Some(block) = texture.handed_block() {
            // SAFETY: hold, then note: the list keeps `texture` now, which holds the buffer it
            // lies over and so its block, until the command buffer retires or drops.
            self.note_handed(Noted::Block(unsafe { Uncounted::of(block) }));
        }
        lent
    }

    /// Keeps `texture` as [`keep_texture`](Self::keep_texture) does, and lends it for a binding
    /// slot.
    ///
    /// # Safety
    ///
    /// As [`lend_buffer`](Self::lend_buffer).
    pub(crate) unsafe fn lend_texture(&mut self, texture: &Texture) -> Lent<Texture> {
        // SAFETY: the caller's.
        unsafe { self.lend_texture_object(TextureObject::object(texture)) }
    }

    /// [`lend_texture`](Self::lend_texture) of a texture itself, which another recording keeps.
    ///
    /// # Safety
    ///
    /// As [`lend_buffer`](Self::lend_buffer).
    #[inline(always)]
    pub(crate) unsafe fn lend_texture_object(
        &mut self,
        texture: &Arc<TextureInner>,
    ) -> Lent<Texture> {
        // SAFETY: the caller's.
        let lent = unsafe { self.hold_texture(texture) };
        self.imaged_managed(texture);
        lent
    }

    /// Lends `texture` for a compute encoder's slot, as [`lend_texture`](Self::lend_texture)
    /// does, but for a texture with rows ([`TextureObject::texel_rows`]), which the dispatches that use
    /// its image mark ([`imaged_managed`](Self::imaged_managed)).
    ///
    /// # Safety
    ///
    /// As [`lend_buffer`](Self::lend_buffer).
    pub(crate) unsafe fn lend_slot_texture(&mut self, texture: &Texture) -> Lent<Texture> {
        // SAFETY: the caller's.
        let lent = unsafe { self.hold_texture(TextureObject::object(texture)) };
        if texture.texel_rows().is_none() {
            self.imaged_managed(texture);
        }
        lent
    }

    /// A command uses `texture`'s image: where it is over a Managed buffer's device copy in an
    /// image of its own, the submission that takes the command buffer makes the copy in an event
    /// owes it (`crate::over::ManagedOvers`), once a command buffer. A texture over a surface's two
    /// planes uses its second plane's image too, which owes its own.
    pub(crate) fn imaged_managed(&mut self, texture: &impl TextureObject) {
        if texture.over_buffer().is_none() {
            return;
        }
        self.uses_managed(texture, false);
        if let Some(plane) = texture.object().plane_texture() {
            self.uses_managed(plane, false);
        }
    }

    /// [`imaged_managed`](Self::imaged_managed) of a render pass whose load, or a blit whose copy,
    /// writes the texture's one level and slice whole, ahead of its other marks of it: where no
    /// command of the command buffer used it before, the copy in owed is not made, as the write
    /// overwrites it.
    pub(crate) fn cleared_managed(&mut self, texture: &impl TextureObject) {
        self.uses_managed(texture, true);
    }

    fn uses_managed(&mut self, texture: &impl TextureObject, whole: bool) {
        if texture.managed_over().is_none() {
            return;
        }
        let imaged = &mut self.gpu.managed_imaged;
        if !imaged.iter().any(|(kept, _)| kept.id() == texture.id()) {
            imaged.push((Arc::clone(texture.object()), whole));
        }
    }

    /// Whether the commands track what they write for textures over a buffer in an image of
    /// their own (`crate::over`): while any lives.
    pub(crate) fn copies_over(&self) -> bool {
        self.device.core().copied_overs.load(Ordering::Relaxed) > 0
    }

    /// Before a command that reaches `reached`, `unbound` where it reaches memory through an
    /// address outside its resources: records the copies its textures over a buffer in an image
    /// of their own need first (`crate::over`), in the segment the command goes in, which the
    /// caller opened ([`open`](Self::open)), ordered as a blit's copy is.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    pub(crate) fn overs_before<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
        unbound: bool,
    ) -> Result<(), Error> {
        let outside = match unbound {
            true => Outside::Anything,
            false => Outside::Nothing,
        };
        let copies = self.overs_owed(reached, outside);
        self.record_overs(copies)
    }

    /// [`overs_before`](Self::overs_before) for a render pass's begin, which reaches no memory
    /// outside its resources: of the copies in it records, those into an image `whole` names, an
    /// attachment the pass's load writes whole, counted
    /// ([`Metrics::over_copies_before_clears`](crate::Metrics::over_copies_before_clears)), which
    /// `Reached::Whole` leaves none of.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    pub(crate) fn overs_before_pass<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
        whole: impl Fn(vk::Image) -> bool,
    ) -> Result<(), Error> {
        let copies = self.overs_owed(reached, Outside::Nothing);
        for copy in copies.into.iter().filter(|copy| whole(copy.image)) {
            self.tally.count(Metric::OverCopiesBeforeClears);
            self.tally
                .count_by(Metric::OverCopyBytesBeforeClears, copy.bytes);
        }
        self.record_overs(copies)
    }

    /// The copies a command that reaches `reached`, and memory through addresses outside its
    /// resources as `outside` says, needs first (`crate::over`), in the current segment, which
    /// the caller records ([`record_overs`](Self::record_overs)): a draw's, which ends its pass's
    /// rendering to record them. None while no texture over a buffer in an image of its own
    /// lives.
    pub(crate) fn overs_owed<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
        outside: Outside,
    ) -> over::Copies {
        if !self.copies_over() {
            return over::Copies::default();
        }
        self.last().overs.before(reached, outside)
    }

    /// Whether a command that reaches `reached`, and memory outside its resources as `outside`
    /// says, owes none of the copies [`overs_owed`](Self::overs_owed) answers ([`Overs::stands`]).
    pub(crate) fn overs_stand<'a>(
        &self,
        reached: impl Iterator<Item = (Reached<'a>, Access)>,
        outside: Outside,
    ) -> bool {
        (self.gpu.segments.last()).is_some_and(|segment| segment.overs.stands(reached, outside))
    }

    /// While it is the same, a command that owed no copy of textures over buffers owes none: the
    /// current segment, and what its commands did to them ([`Overs::changes`]).
    pub(crate) fn overs_turn(&self) -> Option<(usize, u64)> {
        let segments = &self.gpu.segments;
        (segments.last()).map(|segment| (segments.len(), segment.overs.changes()))
    }

    /// Whether a texture over a buffer in an image of its own that the current segment used has
    /// its image ahead of its buffer ([`Overs::ahead`]): while none has, a command's reads of
    /// buffers owe no copy.
    pub(crate) fn overs_ahead(&self) -> bool {
        (self.gpu.segments.last()).is_some_and(|segment| segment.overs.ahead())
    }

    /// Records `copies`, ordered as a blit's copy is; nothing where there are none.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    pub(crate) fn record_overs(&mut self, copies: over::Copies) -> Result<(), Error> {
        if copies.is_empty() {
            return Ok(());
        }
        let command = self.ordered_command()?;
        let core = Arc::clone(self.device.core());
        // SAFETY: the command buffer records outside any render pass and keeps each texture,
        // which holds its buffer, until it retires; between commands each image is in its home
        // layout, or in the one its copy names (`OverCopy::layout`).
        let host = unsafe { over::record(&core.device, command, &copies, &core.counters) };
        self.unordered.clear();
        self.host_written |= host;
        Ok(())
    }

    /// Before a command that reaches a Managed buffer's device copy or a texture over one: records
    /// the copies back and then the copies in that it takes first
    /// ([`managed_before`](Self::managed_before)), ordered as a blit's copy is, and keeps the
    /// images of the copies back until the command buffer retires. A texture copied in is the
    /// command's, which the command buffer keeps.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    pub(crate) fn managed_sides(&mut self, sides: over::Sides) -> Result<(), Error> {
        if sides.is_empty() {
            return Ok(());
        }
        let command = self.ordered_command()?;
        let core = Arc::clone(self.device.core());
        // SAFETY: the command buffer records outside any render pass and keeps each image, and each
        // buffer through its texture or below, until it retires; between commands each image is in
        // its home layout, or in the one its copy names (`OverCopy::layout`).
        unsafe { sides.record(&core, command) };
        self.unordered.clear();
        self.gpu
            .images
            .extend(sides.backs.into_iter().map(|(_, _, image)| image));
        Ok(())
    }

    /// A command reaches `buffer`'s device copy as `access` does: where it is a Managed buffer with
    /// textures over it in images of their own, each owes its copy in after a write
    /// ([`device_written`](Self::device_written), the caller's once the command's own uses are
    /// looked at), and the copies back owed by this command buffer's writes of them
    /// since it last signalled an event, taken, into `backs`, for the command's own commands to
    /// make first; the upload that leads the segment's submission takes those owed by other
    /// writes submitted before it (`crate::over::ManagedOvers`). A write from before a signal is
    /// one of those: another queue's reader or writer the signal let go comes between, and takes
    /// the copy back where it goes first.
    pub(crate) fn managed_reach(
        &mut self,
        buffer: &impl BufferObject,
        access: Access,
        backs: &mut Vec<over::Back>,
    ) {
        let Some(overs) = buffer.managed_overs() else {
            return;
        };
        let mut own = Vec::new();
        let since =
            (self.gpu.segments.iter_mut().rev()).take_while(|segment| segment.signals.is_empty());
        for segment in since {
            for (texture, owes) in &mut segment.managed_wrote {
                let over = texture
                    .managed_over()
                    .is_some_and(|over| over.id() == buffer.id());
                if *owes && over {
                    *owes = false;
                    own.push(texture.id());
                }
            }
        }
        self.own_backs(overs, buffer.id(), &own, backs);
        let reached = &mut self.last().managed_reached;
        match (reached.iter_mut()).find(|(kept, _)| kept.id() == buffer.id()) {
            Some((_, written)) => *written |= access.writes(),
            None => reached.push((Arc::clone(buffer.object()), access.writes())),
        }
    }

    /// Takes the copies back of the textures `own` over buffer `buffer`, whose entries are `overs`,
    /// into `backs`: each writes its range of the device copy, which its own image holds.
    fn own_backs(
        &mut self,
        overs: &over::ManagedOvers,
        buffer: u32,
        own: &[u32],
        backs: &mut Vec<over::Back>,
    ) {
        if own.is_empty() {
            return;
        }
        let from = backs.len();
        overs.own_backs(own, backs);
        for (texture, copy, _) in &backs[from..] {
            self.device_wrote(buffer, copy.range, Some(*texture));
        }
    }

    /// The bytes `range` of buffer `buffer`'s device copy are written, by the copy back of
    /// texture `by` or by a command: each other texture over them in an image of its own lacks
    /// them until it takes its copy in ([`managed_use`](Self::managed_use)).
    fn device_wrote(&mut self, buffer: u32, range: (u64, u64), by: Option<u32>) {
        self.managed_turn = self.managed_turn.wrapping_add(1);
        self.last().managed_current.retain(|kept| {
            kept.buffer != buffer || Some(kept.texture) == by || !over::meets(kept.range, range)
        });
        let writes = &mut self.device_writes;
        match (writes.iter_mut()).find(|write| write.buffer == buffer && write.range == range) {
            Some(write) => {
                write.current.clear();
                write.current.extend(by);
            }
            None => writes.push(over::DeviceWrite {
                buffer,
                range,
                current: by.into_iter().collect(),
            }),
        }
    }

    /// A command writes `buffer`, a Managed one, in its device copy: each texture over it in an
    /// image of its own takes its copy in at its next use in the command buffer before it signals
    /// an event, or in a submission after this one's.
    pub(crate) fn device_written(&mut self, buffer: &impl BufferObject) {
        if buffer.managed_overs().is_some() {
            self.device_wrote(buffer.id(), (0, buffer.length()), None);
        }
    }

    /// A command uses the image of `texture`, whose one level and slice it writes `whole` before
    /// anything reads it: where the texture is over a Managed buffer's device copy in an image of
    /// its own, the copies back of the other textures over its bytes that the command buffer wrote
    /// go first, and then, where the command buffer wrote its bytes of the device copy since its
    /// image last held them, its copy in, but for one written whole. A texture with bytes the
    /// command buffer did not write holds them as the command buffers before left them: the copy in owed
    /// goes ahead of the segment, or in its upload (`crate::command::Segment::managed_leans`).
    pub(crate) fn managed_use(
        &mut self,
        texture: &impl TextureObject,
        whole: bool,
        sides: &mut over::Sides,
    ) {
        let (Some(buffer), Some((_, copy))) = (texture.managed_over(), texture.copied_over())
        else {
            return;
        };
        let (id, over, range) = (texture.id(), buffer.id(), copy.range);
        let mut own = Vec::new();
        let since =
            (self.gpu.segments.iter_mut().rev()).take_while(|segment| segment.signals.is_empty());
        for (other, owes) in since.flat_map(|segment| &mut segment.managed_wrote) {
            let meets = *owes
                && other.id() != id
                && (other.managed_over()).is_some_and(|under| under.id() == over)
                && (other.copied_over()).is_some_and(|(_, copy)| over::meets(copy.range, range));
            if meets {
                *owes = false;
                own.push(other.id());
            }
        }
        self.own_backs(buffer.over_entries(), over, &own, &mut sides.backs);
        let (mut covered, mut lacks) = (false, false);
        let writes = (self.device_writes.iter_mut())
            .filter(|write| write.buffer == over && over::meets(write.range, range));
        for write in writes {
            covered |= write.range.0 <= range.0 && range.1 <= write.range.1;
            if !write.current.contains(&id) {
                lacks = true;
                write.current.push(id);
            }
        }
        if lacks && !whole {
            sides.into.push(copy);
        }
        let segment = self.last();
        if (lacks || whole) && !(segment.managed_current.iter()).any(|kept| kept.texture == id) {
            segment.managed_current.push(over::Current {
                texture: id,
                buffer: over,
                range,
            });
        }
        if !covered && !(segment.managed_leans.iter()).any(|(kept, _)| kept.id() == id) {
            (segment.managed_leans).push((Arc::clone(texture.object()), whole));
        }
    }

    /// Before a command that reaches `through`: marks what it does to Managed buffers' device copies
    /// and to the textures over them in images of their own (`crate::over::ManagedOvers`), and
    /// answers the copies it takes first ([`managed_sides`](Self::managed_sides)). Its reaches and
    /// its uses go before its writes: a texture it writes owes its copy back past the one it takes
    /// here, and one it reads beside a buffer it writes takes the bytes from before. The buffers it
    /// writes go before the textures: the image of one it writes holds the newest texels, in whatever
    /// order they are bound or declared.
    pub(crate) fn managed_before<'a>(
        &mut self,
        through: impl Iterator<Item = (Through<'a>, Access)> + Clone,
    ) -> over::Sides {
        let mut sides = over::Sides::default();
        for (through, access) in through.clone() {
            if let Some(buffer) = through.device_copy() {
                self.managed_reach(buffer, access, &mut sides.backs);
            }
        }
        for (through, _) in through.clone() {
            let (texture, whole) = match through {
                Through::Texture(texture) => (texture, false),
                Through::Whole(texture) => (texture, true),
                Through::Buffer(_) | Through::Rows(_) => continue,
            };
            self.managed_use(texture, whole, &mut sides);
            if let Some(plane) = texture.plane_texture() {
                self.managed_use(plane, whole, &mut sides);
            }
        }
        let written = through.filter(|(_, access)| access.writes());
        for (through, _) in written.clone() {
            if let Some(buffer) = through.device_copy() {
                self.device_written(buffer);
            }
        }
        for (through, _) in written {
            if let Through::Texture(texture) | Through::Whole(texture) = through {
                self.wrote_texture_managed(texture);
            }
        }
        sides
    }

    /// A command recorded may write what it reaches of `through` with an access that writes: each
    /// buffer ([`wrote_buffer`](Self::wrote_buffer)) and texture
    /// ([`wrote_texture`](Self::wrote_texture)).
    pub(crate) fn wrote_through<'a>(
        &mut self,
        through: impl Iterator<Item = (Through<'a>, Access)>,
    ) {
        for (through, _) in through.filter(|(_, access)| access.writes()) {
            self.wrote(through);
        }
    }

    /// [`wrote_through`](Self::wrote_through) of one thing a command writes: nothing for one that
    /// reaches neither a device copy nor Shared memory.
    pub(crate) fn wrote(&mut self, through: Through<'_>) {
        match through {
            Through::Buffer(buffer) => self.wrote_buffer(buffer),
            Through::Texture(texture) | Through::Whole(texture) | Through::Rows(texture) => {
                self.wrote_texture(texture)
            }
        }
    }

    /// A command writes `texture`: where it is over a Managed buffer's device copy in an image of
    /// its own, it owes its copy back to the later commands of the command buffer that reach the
    /// buffer before it signals an event, and from the segment's submission, where none of them
    /// took it, to the readers submitted after (`crate::over::ManagedOvers`). So does the chroma
    /// plane a function's write of it stores into (`TextureInner::stored_plane`).
    pub(crate) fn wrote_texture_managed(&mut self, texture: &impl TextureObject) {
        if let Some(plane) = texture.object().stored_plane() {
            self.wrote_texture_managed(plane);
        }
        let (Some(buffer), Some((_, copy))) = (texture.managed_over(), texture.copied_over())
        else {
            return;
        };
        let (id, over) = (texture.id(), buffer.id());
        self.managed_turn = self.managed_turn.wrapping_add(1);
        // Its image holds the newest texels, whatever a command wrote under them while it was a
        // pass's attachment; every other texture over them lacks them. So does the command that
        // writes both: the submission's later command buffers find them in the image, not in the
        // bytes it wrote under them.
        let mut under = false;
        for write in (self.device_writes.iter_mut()).filter(|write| write.buffer == over) {
            under |= over::meets(write.range, copy.range);
            if !write.current.contains(&id) {
                write.current.push(id);
            }
        }
        let segment = self.last();
        segment.managed_current.retain(|kept| {
            kept.buffer != over || kept.texture == id || !over::meets(kept.range, copy.range)
        });
        if under && !(segment.managed_current.iter()).any(|kept| kept.texture == id) {
            segment.managed_current.push(over::Current {
                texture: id,
                buffer: over,
                range: copy.range,
            });
        }
        let wrote = &mut segment.managed_wrote;
        match wrote.iter_mut().find(|(kept, _)| kept.id() == id) {
            Some((_, owes)) => *owes = true,
            None => wrote.push((Arc::clone(texture.object()), true)),
        }
    }

    /// After a command that reached `reached` (what it writes is what counts), `unbound` where it
    /// wrote through an address outside its resources (`crate::over`); a command recorded while
    /// no texture over a buffer in an image of its own lived is untracked.
    pub(crate) fn overs_after<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
        unbound: bool,
    ) {
        match self.copies_over() {
            true => self.last().overs.after(reached, unbound),
            false => self.last().overs.untracked(),
        }
    }

    /// [`overs_after`](Self::overs_after) for the attachments and resolve textures the open pass
    /// writes as such ([`Overs::attached`]).
    pub(crate) fn overs_attached<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
    ) {
        match self.copies_over() {
            true => self.last().overs.attached(reached),
            false => self.last().overs.untracked(),
        }
    }

    /// At a memory barrier of the open pass, and at its end ([`Overs::attachments_ordered`]).
    pub(crate) fn overs_attachments_ordered(&mut self) {
        self.last().overs.attachments_ordered();
    }

    /// After a command recorded while no texture over a buffer in an image of its own lives
    /// ([`copies_over`](Self::copies_over)): the segment's writes are untracked.
    #[inline]
    pub(crate) fn overs_untracked(&mut self) {
        self.last().overs.untracked();
    }

    /// [`overs_after`](Self::overs_after) for a command an encoder may record again unchanged:
    /// where [`Again::overs`] holds, the encoder's last command wrote the same, and no command
    /// since looked at what the segment wrote or added to it: the writes are there already and
    /// nothing walks them.
    // Inlined: with `RenderCommandEncoder::overs_after`, which says why.
    #[inline(always)]
    pub(crate) fn overs_after_again<'a, R>(&mut self, reached: impl FnOnce() -> R, unbound: bool)
    where
        R: IntoIterator<Item = (Reached<'a>, Access)>,
    {
        if !self.copies_over() {
            return self.last().overs.untracked();
        }
        let (segment, left) = (self.gpu.segments.len(), self.again.overs);
        let overs = &self.last().overs;
        if left == Some((segment, overs.changes())) {
            #[cfg(debug_assertions)]
            assert!(
                overs.holds(reached().into_iter(), unbound),
                "a command's writes over buffers, left by its last run"
            );
            return;
        }
        self.overs_after_anew(reached(), unbound);
    }

    /// Ahead of [`overs_after_again`](Self::overs_after_again) for a command that differs from the
    /// encoder's last in the buffers of some slots, with `reached` those it holds there: where
    /// [`Again::overs`] holds, their writes are all it adds to the last one's.
    pub(crate) fn overs_moved<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
    ) {
        if !self.copies_over() {
            return;
        }
        let (segment, left) = (self.gpu.segments.len(), self.again.overs);
        let overs = &mut self.last().overs;
        if left == Some((segment, overs.changes())) {
            overs.after(reached, false);
            let changes = overs.changes();
            self.again.overs = Some((segment, changes));
        }
    }

    /// [`overs_after`](Self::overs_after), and what it left, for the encoder's next command
    /// ([`overs_after_again`](Self::overs_after_again)).
    #[inline(never)]
    fn overs_after_anew<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
        unbound: bool,
    ) {
        let segment = self.gpu.segments.len();
        let overs = &mut self.last().overs;
        overs.after(reached, unbound);
        let changes = overs.changes();
        self.again.overs = Some((segment, changes));
    }

    /// Keeps `state` until the command buffer retires, and lends it for a binding slot.
    ///
    /// # Safety
    ///
    /// As [`lend_buffer`](Self::lend_buffer).
    pub(crate) unsafe fn lend_sampler(&mut self, state: &SamplerState) -> Lent<SamplerState> {
        // SAFETY: as `lend_buffer`.
        unsafe { self.gpu.kept.samplers.keep(state) }
    }

    /// Keeps `state` as it samples with the LOD clamps `lod_min_clamp` and `lod_max_clamp`
    /// ([`SamplerState::with_lod_clamps`]: the state, or its variant of those clamps) until the
    /// command buffer retires, and lends it for a binding slot.
    ///
    /// Err: as [`SamplerState::with_lod_clamps`].
    ///
    /// # Safety
    ///
    /// As [`lend_buffer`](Self::lend_buffer).
    pub(crate) unsafe fn lend_clamped_sampler(
        &mut self,
        state: &SamplerState,
        lod_min_clamp: f32,
        lod_max_clamp: f32,
    ) -> Result<Lent<SamplerState>, Error> {
        let kept = &mut self.gpu.kept.samplers;
        // SAFETY: as `lend_buffer`.
        state.with_lod_clamps(lod_min_clamp, lod_max_clamp, |bound| unsafe {
            kept.keep_object(bound)
        })
    }
}

impl CbInner {
    /// Keeps `error`, which refused an execution recorded behind its call.
    pub(crate) fn refused_execution(&self, refused: RefusedExecution) {
        lock(self.refused_executions.get_or_init(Box::default)).push(refused);
    }

    /// Its tag ([`CommandBuffer::set_tag`]).
    pub(crate) fn tag(&self) -> u64 {
        self.tag.load(Relaxed)
    }

    /// The last segment joined a submission at `now`: passed to `vkQueueSubmit2` at once, or held
    /// in its queue's group; or for one that presents a drawable, went in the calls begun at `now`,
    /// which returned. With `told`, the completion side makes its status `Scheduled` and runs its
    /// scheduled handlers in its queue's line ([`run_scheduled`]), and a wait for its scheduling
    /// waits for that. `cause` answers what it waited for since its commit, asked only where no
    /// command buffer has waited longer.
    pub(crate) fn scheduled(&self, now: u64, told: bool, cause: impl FnOnce() -> UnsubmittedCause) {
        let mut state = lock(&self.state);
        if !told {
            state.status = CommandBufferStatus::Scheduled;
            state.scheduled_ran = true;
        }
        // Its kernel start is still the host time at its commit.
        let committed = state.times.kernel_start;
        (self.queue.counters).stage(Stage::CommitToScheduled, now.saturating_sub(committed));
        (self.queue.counters).unsubmitted_for(committed, now, cause);
        let before = self.queue.last_scheduled.fetch_max(now, Relaxed);
        state.times.kernel_start = state.times.kernel_start.max(before);
        state.times.kernel_end = now;
        if state.scheduled_ran && state.schedule_waiters > 0 {
            state.notify(&self.scheduled);
        }
    }

    /// Ended while enqueued and not committed: the commit ends it with `error`.
    pub(crate) fn end_uncommitted(&self, error: CommandBufferError) {
        lock(&self.state).ended = Some(error);
    }

    /// Records `waits` from a segment of this command buffer after a `vkQueueSubmit2` that
    /// returned `VK_SUCCESS`.
    pub(crate) fn record_submitted_binary_waits(&self, waits: &[vk::Semaphore]) {
        lock(&self.state)
            .submitted_binary_waits
            .extend_from_slice(waits);
    }

    /// Its kernel start ([`CommandBuffer::kernel_start_time`]), here before its kernel end is set
    /// too: the host time at its commit, raised as it is scheduled to the time its queue's command
    /// buffer before it was, before any of its work goes to the GPU; and its kernel end
    /// ([`CommandBuffer::kernel_end_time`]), before its last segment goes. So its GPU times are
    /// placed no earlier than each allows (`complete::Retiree::earliest_start`). Final before the
    /// completion thread learns of its submission.
    pub(crate) fn kernel_times(&self) -> (u64, u64) {
        let times = &lock(&self.state).times;
        (times.kernel_start, times.kernel_end)
    }
}

thread_local! {
    /// Whether this thread runs scheduled handlers ([`run_scheduled`]).
    static IN_SCHEDULED_HANDLER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is inside a scheduled handler.
pub(crate) fn in_scheduled_handler() -> bool {
    IN_SCHEDULED_HANDLER.get()
}

/// On the completion side, in the command buffer's place in its queue's line
/// (`crate::complete`), with no lock of the runtime's held where there are `handlers`: tells a
/// command buffer scheduled and runs its scheduled `handlers`. A wait for its scheduling returns
/// behind that ([`Returned::release`]).
pub(crate) fn run_scheduled(inner: Arc<CbInner>, handlers: Vec<Handler>) -> Returned {
    lock(&inner.state).status = CommandBufferStatus::Scheduled;
    let before = IN_SCHEDULED_HANDLER.replace(true);
    run_handlers(Arc::clone(&inner), handlers);
    IN_SCHEDULED_HANDLER.set(before);
    Returned::Scheduled(inner)
}

/// A command buffer whose scheduled, or whose completed, handlers returned.
#[must_use = "a wait for the command buffer returns once it is released"]
pub(crate) enum Returned {
    Scheduled(Arc<CbInner>),
    Completed(Arc<CbInner>),
}

impl Returned {
    /// Lets the waits for what returned return ([`CommandBuffer::wait_until_scheduled`],
    /// [`CommandBuffer::wait_until_completed`]). On the completion side, under
    /// `complete::Done::rounds`, which the caller holds until the queue's line ended or goes on: what
    /// the program commits once its wait returned finds no line of the handlers the wait was for.
    pub(crate) fn release(self) {
        match self {
            Returned::Scheduled(inner) => {
                let mut state = lock(&inner.state);
                state.scheduled_ran = true;
                if state.schedule_waiters > 0 {
                    state.notify(&inner.scheduled);
                }
            }
            Returned::Completed(inner) => {
                let mut state = lock(&inner.state);
                state.finished = true;
                if state.completion_waiters > 0 {
                    state.notify(&inner.finished);
                }
            }
        }
    }
}

/// Runs `handlers` of a command buffer, in their order: its scheduled ones ([`run_scheduled`]), or
/// its submitted ones, on the submit thread, once its last segment has passed `vkQueueSubmit2`.
pub(crate) fn run_handlers(inner: Arc<CbInner>, handlers: impl IntoIterator<Item = Handler>) {
    let handle = CommandBuffer { inner };
    for handler in handlers {
        run_handler(|| handler(&handle));
    }
}

/// Runs a handler or a listener of the consumer's. A panic of it ends here, its message written by
/// the process's panic hook as it began: the thread goes on with the next one and with what is
/// due after it, so no command buffer behind it stays unsubmitted or unretired.
pub(crate) fn run_handler(handler: impl FnOnce()) {
    drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        handler,
    )));
}

/// On the completion side, in the command buffer's place in its queue's line: retires one that
/// completed (`error` None), with its GPU times where they were read (`completion`), or ended,
/// giving up its blocks and its place in the queue. What is left of it is [`Retired::hand_over`]'s,
/// which the caller runs next, on this thread.
pub(crate) fn retire(
    core: &Core,
    inner: Arc<CbInner>,
    mut gpu: Box<Gpu>,
    handlers: Handlers,
    error: Option<CommandBufferError>,
    stamps: Option<(Pair, u32)>,
    completion: Completion<'_>,
) -> Retired {
    let Completion {
        gpu_times,
        gpu_run,
        round,
        spans,
        expects,
    } = completion;
    // A command that used a memoryless texture fails it, as plain Metal fails it, where nothing
    // else ended it.
    let error = error.or(gpu
        .invalid_resource
        .then_some(CommandBufferError::InvalidResource));
    // Before its status tells the host that it completed: what a function encoded of commands goes
    // at their reset once no such command buffer runs (`crate::command_states`), and a program may
    // reset them as it reads the status.
    gpu.kept.running = None;
    for part in &mut gpu.parts {
        part.kept.running = None;
    }
    // Where its retirement begins, the step before its handlers (`Round::steps`): one clock read.
    let retiring = times::host_time();
    // Its own GPU run, by its timestamps, sets what its queue expects of the next
    // (`QueueInner::expected_run`, which bounds the groups `submit.rs` joins), now or as its
    // submission's last retires (`Completion::expects`).
    if let (true, Some(run)) = (expects, gpu_run) {
        inner.queue.ran(run);
    }
    // The GPU's writes to Shared memory are the host's before anything tells it the command buffer
    // completed: its status, a wait for it, its handlers (`crate::coherence`). Settled while it
    // still keeps every block they lie in; what it held of Shared memory goes here, so a `None`
    // is tested once.
    if let Some(coherence) = &core.coherence {
        for reach in gpu.reaches() {
            coherence.settle(core, coherence::Point::Retirement, &reach.written);
            coherence.retired(reach);
        }
    }
    core.pool.ended();
    let stages = {
        let mut state = lock(&inner.state);
        // One whose timestamps were read has the times they place, as Metal reports the run of a
        // command buffer that ended with an error after the GPU ran it as well as one that
        // completed. One with nothing for the GPU that completed, or that ended
        // `InvalidResource`, an error decided as it was encoded that leaves it to its queue's
        // order, has the times Metal reports for a command buffer that does no work: its start
        // and end equal, at its queue's previous command buffer's end or its own kernel end,
        // whichever is later; Metal reported positive, ordered times for every command buffer
        // measured to end with an error. Any other that ended with an error with no timestamp
        // read (`NotRun`, `DeviceLost`, `OutOfMemory`) has GPU times of 0, `MTLCommandBuffer.h`'s
        // answer for one that "has not started".
        let placed = matches!(error, None | Some(CommandBufferError::InvalidResource));
        let gpu_times = gpu_times.or_else(|| {
            (placed && gpu.is_empty()).then(|| {
                let at = (inner.queue.last_end.load(Relaxed)).max(state.times.kernel_end);
                (at, at)
            })
        });
        if let Some((start, end)) = gpu_times {
            state.times.gpu_start = start;
            state.times.gpu_end = end;
            inner.queue.last_end.fetch_max(end, Relaxed);
        }
        // Its stages are those of the times it reports, an error's included. One whose
        // submission was a copy-in it took counts no stages: the copy's GPU run is the runtime's
        // own (`Metrics::runtime_command_buffers`), and its handlers wait for that run,
        // not for a GPU end of its own.
        let stages = (gpu_times.filter(|_| !gpu.copy_in_only))
            .map(|(start, end)| (state.times.kernel_end, start, end));
        state.status = match error {
            Some(_) => CommandBufferStatus::Error,
            None => CommandBufferStatus::Completed,
        };
        state.error = error;
        inner.queue.recent.retired(state.recent, error);
        // A buffer that ended without being scheduled releases its scheduled waits here.
        if !state.scheduled_ran && state.schedule_waiters > 0 {
            state.notify(&inner.scheduled);
        }
        stages
    };
    let mut used = gpu.clear();
    for mut part in gpu.parts.drain(..) {
        used.parts.push(part.clear());
        inner.queue.release(Box::new(part));
    }
    inner.queue.release(gpu);
    // Its stages from its scheduling on, by the times it already holds and the host time its
    // handlers begin (`Metrics::scheduled_to_gpu_start` and the two after it): the part of the
    // first under the spans retired before it, and the steps of the last.
    if let Some((scheduled, start, end)) = stages {
        let counters = &core.counters;
        counters.stage(Stage::ScheduledToGpuStart, start.saturating_sub(scheduled));
        let behind = spans.covered(scheduled, start);
        counters.count_by(Metric::ScheduledToGpuStartBehindNanos, behind);
        counters.stage(Stage::GpuRun, end.saturating_sub(start));
        let handled = times::host_time();
        let span = handled.saturating_sub(end);
        counters.stage(Stage::GpuEndToHandler, span);
        counters.handler_steps(span, round.steps(end, retiring, handled));
    }
    Retired {
        inner,
        used,
        handlers,
        stamps,
    }
}

/// A command buffer retired ([`retire`]) whose handlers have not run.
pub(crate) struct Retired {
    inner: Arc<CbInner>,
    used: Used,
    handlers: Handlers,
    stamps: Option<(Pair, u32)>,
}

impl Retired {
    /// Whether it has handlers ([`Handlers::any`]).
    pub(crate) fn calls(&self) -> bool {
        self.handlers.any()
    }

    /// Its queue.
    pub(crate) fn queue(&self) -> &Arc<QueueInner> {
        &self.inner.queue
    }

    /// With no lock of the runtime's held where it has handlers ([`Handlers::any`]): runs them,
    /// then gives back its pair of timestamp queries (`stamps`) with those of them a submission
    /// wrote reset, its ring chunks, its occlusion queries' pools and its sets; a wait for its
    /// completion returns after that ([`Returned::release`]), before the handlers of any later
    /// command buffer of its queue. Answers its recorder, which goes back at the round's end
    /// (`complete::Recycle`), and what to release.
    pub(crate) fn hand_over(self, core: &Core) -> (Option<Recorder>, Returned) {
        let Retired {
            inner,
            mut used,
            handlers,
            stamps,
        } = self;
        // On an early end, release the consumer's uncalled handlers before announcing the end
        // to its completed handlers. They may use a channel the submitted handler held open.
        drop(handlers.submitted);
        let handle = CommandBuffer { inner };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let (scheduled, completed, mut at) =
            (handlers.scheduled.len(), handlers.completed.len(), 0);
        for handler in handlers.scheduled.into_iter().chain(handlers.completed) {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            {
                at += 1;
                core.done.enter(format!(
                    "retiring a command buffer: its handler {at} of {scheduled} scheduled and \
                 {completed} completed ones"
                ));
            }
            run_handler(|| handler(&handle));
        }
        // What it used goes back once its own handlers returned, so they waited for none of it, and
        // before a wait for its completion returns, so the waiter's next commit takes it again. But its
        // recorder goes back at the round's end (`complete::Recycle`): the reset of a long one's command
        // pool frees what the driver held of it, which its wait and the next command buffer's handlers
        // would stand behind.
        let recorder = used.recorder.take();
        used.give_back(core);
        if let Some((pair, written)) = stamps {
            times::recycle(core, pair, written);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            {
                lock(&handle.inner.state).queries_reset = Some(written);
            }
        }
        (recorder, Returned::Completed(Arc::clone(&handle.inner)))
    }
}

impl Building {
    /// Takes back what it recorded, none of which goes to the GPU: the device, its record emptied, what
    /// goes back to the device ([`Used::give_back`]) with its pair of timestamp queries, which no
    /// submission wrote, and whether the block-maker thread is to be woken
    /// (`SubmitCalls::dropped`).
    fn emptied(self: Box<Self>) -> (Device, Box<Gpu>, Used, Option<Pair>, bool) {
        let Building {
            device,
            mut gpu,
            stamps,
            acquires,
            presents,
            mut tally,
            ..
        } = *self;
        // Undo uncommitted presents first so a drawable both acquired and presented on this
        // command buffer returns to its pre-acquire turn below; any other presented drawable
        // stays acquired for another present.
        for (drawable, _, generation) in &presents {
            drawable.unpresent(*generation);
        }
        for (drawable, from_present, generation) in acquires.iter().rev() {
            drawable.unacquire(*from_present, *generation);
        }
        let core = device.core();
        core.counters.add(&mut tally);
        let dropped = gpu.recorder.is_some() && core.submit_calls.dropped();
        let used = gpu.clear();
        (device, gpu, used, stamps, dropped)
    }
}

impl Drop for CbInner {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        // A command buffer never committed gives back its recorder, its pair of timestamp
        // queries, which no submission wrote, so they stay reset, its occlusion queries' pools,
        // and its place in the queue; a committed one did so when it retired.
        if let Some(building) = state.building.take() {
            let (device, gpu, used, stamps, dropped) = building.emptied();
            let core = device.core();
            if dropped {
                core.pool.nudge();
            }
            used.give_back(core);
            if let Some(pair) = stamps {
                core.stamps.give_back(pair);
            }
            self.queue.release(gpu);
        }
    }
}
